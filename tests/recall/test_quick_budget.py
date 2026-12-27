"""recall_quick answers inside a budget, and the server stops reloading the whole index on every other seat's write.

On 2026-12-19 recall_quick took 183 to 210 s of wall time while its own freshness refresh took 3 to 5 s. Stack samples
of a server during such a call showed the event loop thread inside a whole-index load (TranscriptIndex.load, SQLite
read page by page), started because another seat had written to the shared store. These rows pin the fix:

- every tool runs on one index owner thread, so the event loop never blocks on a load;
- recall_quick has a call budget: past it, a labelled PARTIAL answer instead of a hang, and a second call while one is
  still running gets that label at once;
- a loaded index is reused while younger than RELOAD_MIN_AGE_S whatever other seats write, and reloads at once only
  when this server wrote (save, build, a journal write) or the caller asks fresh.

Nothing here reads a real store: the index, its stamp and its load are stand-ins, so the rows are fast and exact.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from pathlib import Path

import pytest

import synapt.recall.server as srv


class _FakeIndex:
    chunks: list = []


@pytest.fixture
def store(tmp_path, monkeypatch):
    """A stand-in store: a stamp a test can move, and a load that is slow and counted."""
    state = {"stamp": 1, "loads": 0, "load_s": 0.0, "data": tmp_path}
    srv._index_executor().submit(lambda: None).result()  # a slow load left by an earlier row finishes first
    monkeypatch.delenv("RECALL_RELOAD_MIN_AGE_S", raising=False)
    monkeypatch.setattr(srv, "project_index_dir", lambda *a, **k: tmp_path)
    monkeypatch.setattr(srv, "project_data_dir", lambda *a, **k: tmp_path)  # the slow-lookup record lands here
    monkeypatch.setattr(srv, "_index_cache_stamp", lambda d: (("index.db", 1, state["stamp"]),))
    monkeypatch.setattr(srv, "_held_dbs", lambda idx: [])
    monkeypatch.setattr(srv, "_cache_token", lambda *a, **k: None)
    monkeypatch.setattr(srv, "_adopt_post_load_stamp", lambda stamp, post: post)

    def load(directory, use_embeddings=False):
        time.sleep(state["load_s"])
        state["loads"] += 1
        return _FakeIndex()

    monkeypatch.setattr(srv.TranscriptIndex, "load", staticmethod(load))
    for name, value in {
        "_cached_index": None, "_cached_mtime": None, "_cached_dir": None, "_cached_has_embeddings": False,
        "_cached_token": None, "_cached_loaded_at": None, "_reload_requested": False,
        "_quick_running_since": None, "_index_loading_since": None, "_quick_late": {}, "_write_generation": 0,
    }.items():
        monkeypatch.setattr(srv, name, value)
    return state


def _server():
    mcp = srv.ValidatingFastMCP("test-quick-budget")
    srv.register_tools(mcp)
    return mcp


def _quick_impl_through_the_index(monkeypatch, extra_s: float = 0.0):
    """recall_quick's body reduced to what the fix is about: fetch the index, then answer."""

    def impl(query, semantic_fallback=True, detect_contradictions=True):
        srv._get_index(use_embeddings=False)
        time.sleep(extra_s)
        return f"answer for {query}"

    monkeypatch.setattr(srv, "_recall_quick_impl", impl)


def _text(result) -> str:
    """The tool's text, whatever shape this FastMCP version returns it in."""
    if isinstance(result, tuple):
        result = result[0]
    if isinstance(result, list):
        return "".join(getattr(c, "text", str(c)) for c in result)
    return str(result)


def test_a_slow_quick_returns_a_labelled_partial_inside_its_budget(store, monkeypatch):
    monkeypatch.setenv("RECALL_QUICK_BUDGET_S", "0.3")
    store["load_s"] = 1.5
    _quick_impl_through_the_index(monkeypatch)
    mcp = _server()

    async def go():
        t0 = time.monotonic()
        out = await mcp.call_tool("recall_quick", {"query": "x"})
        return time.monotonic() - t0, _text(out)

    wall, text = asyncio.run(go())
    assert wall < 0.3 + 0.5, wall
    assert text.startswith("PARTIAL:"), text
    assert "index is loading" in text, text


def test_a_fast_quick_returns_its_answer(store, monkeypatch):
    monkeypatch.setenv("RECALL_QUICK_BUDGET_S", "2")
    _quick_impl_through_the_index(monkeypatch)
    text = _text(asyncio.run(_server().call_tool("recall_quick", {"query": "billing"})))
    assert "answer for billing" in text and "PARTIAL" not in text, text


def test_a_second_quick_while_one_runs_is_answered_at_once(store, monkeypatch):
    monkeypatch.setenv("RECALL_QUICK_BUDGET_S", "0.3")
    store["load_s"] = 2.0
    _quick_impl_through_the_index(monkeypatch)
    mcp = _server()

    async def go():
        first = asyncio.ensure_future(mcp.call_tool("recall_quick", {"query": "a"}))
        await asyncio.sleep(0.05)
        t0 = time.monotonic()
        second = _text(await mcp.call_tool("recall_quick", {"query": "b"}))
        second_wall = time.monotonic() - t0
        await first
        return second_wall, second

    wall, text = asyncio.run(go())
    assert wall < 0.2, wall  # not a full budget behind the first
    assert text.startswith("PARTIAL:"), text


def test_the_event_loop_keeps_running_during_a_load(store, monkeypatch):
    """A slow index load no longer freezes the server: a loop task keeps ticking while recall_search waits."""
    store["load_s"] = 1.0
    monkeypatch.setattr(srv, "_recall_search_impl", None, raising=False)

    def search() -> str:
        srv._get_index(use_embeddings=False)
        return "ok"

    mcp = srv.ValidatingFastMCP("test-quick-budget-loop")
    mcp.add_tool(srv._on_index_thread(search), name="slow_search")

    async def go():
        ticks = 0

        async def tick():
            nonlocal ticks
            while True:
                await asyncio.sleep(0.05)
                ticks += 1

        t = asyncio.ensure_future(tick())
        await mcp.call_tool("slow_search", {})
        t.cancel()
        return ticks

    assert asyncio.run(go()) >= 10


def test_proof_row_writes_during_calls_stay_under_budget_and_load_once(store, monkeypatch):
    """The head's proof row: another seat keeps writing (the stamp moves) while recall_quick is called again and
    again. Every call stays inside the budget, and the index loads ONCE, not once per write."""
    monkeypatch.setenv("RECALL_QUICK_BUDGET_S", "1.0")
    store["load_s"] = 0.3
    _quick_impl_through_the_index(monkeypatch)
    mcp = _server()
    stop = threading.Event()

    def writer():
        while not stop.is_set():
            store["stamp"] += 1
            time.sleep(0.02)

    w = threading.Thread(target=writer, daemon=True)
    w.start()

    async def go():
        walls = []
        for i in range(8):
            t0 = time.monotonic()
            await mcp.call_tool("recall_quick", {"query": f"q{i}"})
            walls.append(time.monotonic() - t0)
            await asyncio.sleep(0.1)
        return walls

    try:
        walls = asyncio.run(go())
    finally:
        stop.set()
        w.join()
    print(f"PROOF ROW: loads={store['loads']} stamp_moves={store['stamp'] - 1} walls={[round(x, 3) for x in walls]}")
    assert max(walls) < 1.0 + 0.5, walls
    assert store["loads"] == 1, store


# -- the freshness rule: three reload triggers, and the control --------------------------------------------------


def _loaded(store):
    srv._get_index(use_embeddings=False)
    assert store["loads"] == 1


def test_control_another_seats_write_alone_does_not_reload_a_young_index(store):
    _loaded(store)
    store["stamp"] += 1
    srv._get_index(use_embeddings=False)
    assert store["loads"] == 1


def test_trigger_an_index_older_than_the_limit_reloads(store, monkeypatch):
    _loaded(store)
    store["stamp"] += 1
    monkeypatch.setattr(srv, "_cached_loaded_at", time.monotonic() - srv._reload_min_age_seconds() - 1)
    srv._get_index(use_embeddings=False)
    assert store["loads"] == 2


def test_trigger_this_servers_own_write_reloads(store):
    _loaded(store)
    store["stamp"] += 1
    srv._note_own_write()
    srv._get_index(use_embeddings=False)
    assert store["loads"] == 2


def test_trigger_fresh_true_reloads(store, monkeypatch):
    monkeypatch.setenv("RECALL_QUICK_BUDGET_S", "2")
    _quick_impl_through_the_index(monkeypatch)
    _loaded(store)
    store["stamp"] += 1
    asyncio.run(_server().call_tool("recall_quick", {"query": "x", "fresh": True}))
    assert store["loads"] == 2


def test_the_age_limit_is_read_from_the_environment_and_refuses_nonsense(monkeypatch):
    monkeypatch.setenv("RECALL_RELOAD_MIN_AGE_S", "0")
    assert srv._reload_min_age_seconds() == 0
    for bad in ("-1", "inf", "nan", "soon"):
        monkeypatch.setenv("RECALL_RELOAD_MIN_AGE_S", bad)
        with pytest.raises(ValueError):
            srv._reload_min_age_seconds()


@pytest.mark.parametrize("action,marks", [("read", False), ("write", True)])
def test_a_journal_write_marks_and_a_read_does_not(store, monkeypatch, action, marks):
    monkeypatch.setattr(srv, "_reload_requested", False)
    wrapped = srv._marks_write(lambda action="read": "ok", read_actions=frozenset({"read", "list", "pending"}))
    wrapped(action=action)
    assert srv._reload_requested is marks


def test_an_omitted_journal_action_is_a_read(store, monkeypatch):
    monkeypatch.setattr(srv, "_reload_requested", False)
    wrapped = srv._marks_write(lambda action="read": "ok", read_actions=frozenset({"read", "list", "pending"}))
    wrapped()
    assert srv._reload_requested is False


# -- every tool that writes the index marks the write (a correction must be searchable at once) --------------------


def _registered_names() -> set[str]:
    mcp = _server()
    return {t.name for t in asyncio.run(mcp.list_tools())}


def test_every_registered_tool_is_classified_as_writer_or_reader():
    writes, reads = srv.TOOLS_THAT_WRITE_THE_INDEX, srv.TOOLS_THAT_ONLY_READ_THE_INDEX
    assert not (writes & reads)
    assert writes | reads == _registered_names()


def _writer_stub(store, name):
    def stub(action: str = "write", dry_run: bool = False) -> str:
        store["stamp"] += 1  # the tool wrote the store
        return "ok"

    stub.__name__ = stub.__qualname__ = name  # FastMCP names a tool after its function
    return stub


@pytest.mark.parametrize("tool", sorted(srv.TOOLS_THAT_WRITE_THE_INDEX - {"recall_journal", "recall_contradict"}))
def test_a_write_through_each_writer_tool_reloads_the_next_quick(store, monkeypatch, tool):
    monkeypatch.setenv("RECALL_QUICK_BUDGET_S", "2")
    _quick_impl_through_the_index(monkeypatch)
    monkeypatch.setattr(srv, tool, _writer_stub(store, tool))
    mcp = _server()

    async def go():
        await mcp.call_tool("recall_quick", {"query": "before"})
        await mcp.call_tool(tool, {})
        await mcp.call_tool("recall_quick", {"query": "after"})

    asyncio.run(go())
    assert store["loads"] == 2, (tool, store)


@pytest.mark.parametrize("tool,args,loads", [
    ("recall_contradict", {"action": "list"}, 1),
    ("recall_contradict", {"action": "resolve"}, 2),
    ("recall_journal", {"action": "read"}, 1),
    ("recall_journal", {"action": "write"}, 2),
    ("recall_enrich", {"dry_run": True}, 1),
    ("recall_consolidate", {"dry_run": True}, 1),
])
def test_read_actions_and_dry_runs_do_not_mark_a_write(store, monkeypatch, tool, args, loads):
    monkeypatch.setenv("RECALL_QUICK_BUDGET_S", "2")
    _quick_impl_through_the_index(monkeypatch)
    monkeypatch.setattr(srv, tool, _writer_stub(store, tool))
    mcp = _server()

    async def go():
        await mcp.call_tool("recall_quick", {"query": "before"})
        await mcp.call_tool(tool, args)
        await mcp.call_tool("recall_quick", {"query": "after"})

    asyncio.run(go())
    assert store["loads"] == loads, (tool, args, store)


def test_the_build_jobs_cache_drop_runs_on_the_owner_thread(monkeypatch, tmp_path):
    """The build job runs on its own thread; the cached index's connections belong to the owner thread."""
    import synapt.recall.cli as cli

    seen = []
    monkeypatch.setattr(srv, "_invalidate_cache", lambda: seen.append(threading.current_thread().name))
    monkeypatch.setattr(srv, "_index_file_snapshot", lambda project: {})
    monkeypatch.setattr(srv, "_write_build_receipt", lambda project, receipt: None)
    monkeypatch.setattr(cli, "_archive_and_build", lambda *a, **k: None)
    receipt = {"build_id": "b1"}
    t = threading.Thread(target=srv._run_build_job, args=(tmp_path, receipt, True), name="build-job")
    t.start()
    t.join()
    assert receipt["state"] == "completed", receipt
    assert seen and seen[0].startswith("recall-index"), seen


def test_a_timeout_raised_inside_the_lookup_is_an_error_not_the_budget_label(store, monkeypatch):
    """A TimeoutError the lookup itself raises (a socket, a lock, a provider call) is a failure to report. On Python
    3.11 and later asyncio.TimeoutError is the builtin TimeoutError, so a handler that catches it for the budget also
    catches this one and tells the caller the budget ran out, with no results and an invitation to ask again."""
    monkeypatch.setenv("RECALL_QUICK_BUDGET_S", "5")

    def impl(query, semantic_fallback=True, detect_contradictions=True):
        raise TimeoutError("socket timed out inside the lookup")

    monkeypatch.setattr(srv, "_recall_quick_impl", impl)
    mcp = _server()

    async def go():
        t0 = time.monotonic()
        try:
            out = _text(await mcp.call_tool("recall_quick", {"query": "x"}))
            raised = None
        except Exception as exc:  # noqa: BLE001 - FastMCP wraps the tool's own error
            out, raised = "", str(exc)
        await asyncio.sleep(0)  # the done callback that clears the running marker runs on the next loop turn
        return time.monotonic() - t0, out, raised

    wall, out, raised = asyncio.run(go())
    assert raised is not None, f"no error came back; the caller was told: {out!r}"
    # The door shows the kind, not the text: a TimeoutError of a library can quote a proxy address.
    assert raised == f"Error executing tool recall_quick: TimeoutError ({srv.DOOR_HINT})", raised
    assert "PARTIAL" not in raised and "PARTIAL" not in out, (out, raised)
    assert wall < 1.0, wall  # an error is immediate, not a wait for the budget
    assert srv._quick_running_since is None  # and the next call is not turned away as 'a lookup is still running'


def test_a_slow_lookup_with_no_index_load_still_gets_the_partial_label(store, monkeypatch):
    """The control for the row above: a lookup that is merely slow, and raises nothing, is the budget's case."""
    monkeypatch.setenv("RECALL_QUICK_BUDGET_S", "0.3")

    def impl(query, semantic_fallback=True, detect_contradictions=True):
        time.sleep(1.2)
        return "late answer"

    monkeypatch.setattr(srv, "_recall_quick_impl", impl)
    mcp = _server()

    async def go():
        t0 = time.monotonic()
        out = _text(await mcp.call_tool("recall_quick", {"query": "x"}))
        return time.monotonic() - t0, out

    wall, text = asyncio.run(go())
    assert wall < 0.3 + 0.5, wall
    assert text.startswith("PARTIAL:"), text
    assert "a lookup is still running" in text, text


# A lookup that finishes after its caller had the PARTIAL label keeps its answer for the same question asked again.

def _slow_impl(seconds, calls):
    def impl(query, semantic_fallback=True, detect_contradictions=True):
        calls.append(query)
        time.sleep(seconds)
        return f"full answer for {query}"
    return impl


def _ask(mcp, args):
    async def go():
        return _text(await mcp.call_tool("recall_quick", args))
    return asyncio.run(go())


def _drain():
    srv._index_executor().submit(lambda: None).result()


async def _settle(limit=5.0):
    """Wait for the running lookup itself to finish (its done callback included), not a fixed sleep:
    a fixed sleep failed on a slow CI runner."""
    deadline = time.monotonic() + limit
    while srv._quick_running_since is not None and time.monotonic() < deadline:
        await asyncio.sleep(0.02)
    assert srv._quick_running_since is None, "the lookup did not finish within the limit"


def test_a_late_answer_comes_back_to_the_same_question_asked_again(store, monkeypatch, caplog):
    monkeypatch.setenv("RECALL_QUICK_BUDGET_S", "0.2")
    calls = []
    monkeypatch.setattr(srv, "_recall_quick_impl", _slow_impl(0.6, calls))
    mcp = _server()

    async def both():
        first = _text(await mcp.call_tool("recall_quick", {"query": "slow question"}))
        await _settle()  # the lookup finishes while this loop runs, after its caller left
        t0 = time.monotonic()
        second = _text(await mcp.call_tool("recall_quick", {"query": "slow question"}))
        return first, second, time.monotonic() - t0

    with caplog.at_level(logging.WARNING, logger="synapt.recall"):
        first, second, wall = asyncio.run(both())
    assert first.startswith("PARTIAL:"), first
    assert "full answer for slow question" in second, second
    assert "finished" in second and "PARTIAL" not in second, second
    assert wall < 0.5, wall          # served from the kept answer, no second lookup (well under the 0.6 s lookup)
    assert calls == ["slow question"], calls
    assert any("recall_quick lookup took" in r.getMessage() and "kept" in r.getMessage() for r in caplog.records)


def test_a_late_answer_is_served_once(store, monkeypatch):
    monkeypatch.setenv("RECALL_QUICK_BUDGET_S", "0.2")
    calls = []
    monkeypatch.setattr(srv, "_recall_quick_impl", _slow_impl(0.4, calls))
    mcp = _server()

    async def three():
        await mcp.call_tool("recall_quick", {"query": "q"})
        await _settle()
        second = _text(await mcp.call_tool("recall_quick", {"query": "q"}))
        third = _text(await mcp.call_tool("recall_quick", {"query": "q"}))
        await _settle()
        return second, third

    second, third = asyncio.run(three())
    _drain()
    assert "full answer for q" in second and "finished" in second, second
    assert third.startswith("PARTIAL:"), third   # a new lookup, not the same kept answer twice
    assert calls == ["q", "q"], calls


def test_a_late_answer_is_not_given_to_a_different_question(store, monkeypatch):
    monkeypatch.setenv("RECALL_QUICK_BUDGET_S", "0.2")
    calls = []
    monkeypatch.setattr(srv, "_recall_quick_impl", _slow_impl(0.4, calls))
    mcp = _server()

    async def go():
        await mcp.call_tool("recall_quick", {"query": "first"})
        await _settle()
        other = _text(await mcp.call_tool("recall_quick", {"query": "second"}))
        await _settle()
        back = _text(await mcp.call_tool("recall_quick", {"query": "first"}))
        return other, back

    other, back = asyncio.run(go())
    _drain()
    assert other.startswith("PARTIAL:") and "first" not in other, other
    assert "full answer for first" in back, back  # the kept answer waited for its own question


def test_a_fresh_call_does_not_take_the_kept_answer(store, monkeypatch):
    monkeypatch.setenv("RECALL_QUICK_BUDGET_S", "0.2")
    calls = []
    monkeypatch.setattr(srv, "_recall_quick_impl", _slow_impl(0.4, calls))
    mcp = _server()

    async def go():
        await mcp.call_tool("recall_quick", {"query": "q"})
        await _settle()
        out = _text(await mcp.call_tool("recall_quick", {"query": "q", "fresh": True}))
        await _settle()
        return out

    out = asyncio.run(go())
    _drain()
    assert out.startswith("PARTIAL:"), out
    assert calls == ["q", "q"], calls


def test_a_kept_answer_expires(store, monkeypatch):
    monkeypatch.setenv("RECALL_QUICK_BUDGET_S", "0.2")
    monkeypatch.setenv("RECALL_QUICK_LATE_KEEP_S", "0.1")
    calls = []
    monkeypatch.setattr(srv, "_recall_quick_impl", _slow_impl(0.4, calls))
    mcp = _server()

    async def go():
        await mcp.call_tool("recall_quick", {"query": "q"})
        await _settle()
        await asyncio.sleep(0.3)   # now past the 0.1 s keep
        out = _text(await mcp.call_tool("recall_quick", {"query": "q"}))
        await _settle()
        return out

    out = asyncio.run(go())
    _drain()
    assert out.startswith("PARTIAL:"), out
    assert calls == ["q", "q"], calls


def test_a_late_failure_is_not_kept(store, monkeypatch):
    monkeypatch.setenv("RECALL_QUICK_BUDGET_S", "0.2")
    calls = []

    def impl(query, semantic_fallback=True, detect_contradictions=True):
        calls.append(query)
        time.sleep(0.4)
        raise RuntimeError("store went away")

    monkeypatch.setattr(srv, "_recall_quick_impl", impl)
    mcp = _server()

    async def go():
        await mcp.call_tool("recall_quick", {"query": "q"})
        await _settle()
        return dict(srv._quick_late)

    assert asyncio.run(go()) == {}


def test_an_answer_inside_the_budget_is_not_kept(store, monkeypatch):
    """The control: a caller who got its answer leaves nothing behind."""
    monkeypatch.setenv("RECALL_QUICK_BUDGET_S", "2")
    calls = []
    monkeypatch.setattr(srv, "_recall_quick_impl", _slow_impl(0.05, calls))
    mcp = _server()
    out = _ask(mcp, {"query": "q"})
    assert "full answer for q" in out and "finished" not in out, out
    assert srv._quick_late == {}


def test_late_keep_env_is_parsed(monkeypatch):
    monkeypatch.delenv("RECALL_QUICK_LATE_KEEP_S", raising=False)
    assert srv._quick_late_keep_seconds() == srv.DEFAULT_QUICK_LATE_KEEP_S
    monkeypatch.setenv("RECALL_QUICK_LATE_KEEP_S", "0")
    assert srv._quick_late_keep_seconds() == 0
    for bad in ("-1", "inf", "nan"):
        monkeypatch.setenv("RECALL_QUICK_LATE_KEEP_S", bad)
        with pytest.raises(ValueError):
            srv._quick_late_keep_seconds()


def test_kept_answers_are_bounded_oldest_first(store, monkeypatch):
    monkeypatch.setenv("RECALL_QUICK_BUDGET_S", "0.05")
    monkeypatch.setattr(srv, "QUICK_LATE_MAX", 2)
    calls = []
    monkeypatch.setattr(srv, "_recall_quick_impl", _slow_impl(0.15, calls))
    mcp = _server()

    async def go():
        for q in ("a", "b", "c"):
            await mcp.call_tool("recall_quick", {"query": q})
            deadline = time.monotonic() + 5.0  # wait for the lookup itself, not a fixed sleep (slow runners)
            while srv._quick_running_since is not None and time.monotonic() < deadline:
                await asyncio.sleep(0.02)
            assert srv._quick_running_since is None, q
        return list(k for k in srv._quick_late)

    keys = asyncio.run(go())
    assert [dict(k)["query"] for k in keys] == ["'b'", "'c'"], keys


def test_a_kept_answer_is_not_served_after_this_servers_own_write(store, monkeypatch):
    """A write by this server (a save, a correction) between the late answer and the next asking voids it."""
    monkeypatch.setenv("RECALL_QUICK_BUDGET_S", "0.2")
    calls = []
    monkeypatch.setattr(srv, "_recall_quick_impl", _slow_impl(0.4, calls))
    mcp = _server()

    async def go():
        await mcp.call_tool("recall_quick", {"query": "q"})
        await _settle()            # the late answer is kept
        srv._note_own_write()
        out = _text(await mcp.call_tool("recall_quick", {"query": "q"}))
        await _settle()
        return out

    out = asyncio.run(go())
    _drain()
    assert out.startswith("PARTIAL:") and "finished" not in out, out
    assert calls == ["q", "q"], calls       # a new lookup ran


def test_a_lookup_spanning_this_servers_own_write_keeps_nothing(store, monkeypatch, caplog):
    """Nothing is kept, and the slow-lookup log line does not say it was."""
    monkeypatch.setenv("RECALL_QUICK_BUDGET_S", "0.2")
    calls = []
    monkeypatch.setattr(srv, "_recall_quick_impl", _slow_impl(0.5, calls))
    mcp = _server()

    async def go():
        await mcp.call_tool("recall_quick", {"query": "q"})   # PARTIAL at 0.2 s, lookup still running
        srv._note_own_write()                                  # the write lands while it runs
        await _settle()                               # it finishes after the write
        return dict(srv._quick_late)

    with caplog.at_level(logging.WARNING, logger="synapt.recall"):
        kept = asyncio.run(go())
    assert kept == {}
    lines = [r.getMessage() for r in caplog.records if "recall_quick lookup took" in r.getMessage()]
    assert lines and not any("kept" in line for line in lines), lines


# A lookup that outlives its budget and then fails: its cause reaches the log, and the log never says it was kept.

def _late_outcome(monkeypatch, caplog, raises):
    monkeypatch.setenv("RECALL_QUICK_BUDGET_S", "0.2")

    def impl(query, semantic_fallback=True, detect_contradictions=True):
        time.sleep(0.4)
        if raises:
            raise RuntimeError("store went away")
        return "late answer"

    monkeypatch.setattr(srv, "_recall_quick_impl", impl)
    mcp = _server()

    async def go():
        first = _text(await mcp.call_tool("recall_quick", {"query": "q"}))
        await _settle()
        return first

    with caplog.at_level(logging.DEBUG, logger="synapt.recall"):
        first = asyncio.run(go())
    _drain()
    texts = []
    for r in caplog.records:
        text = r.getMessage()
        if r.exc_info and r.exc_info[1] is not None:
            text += " | " + repr(r.exc_info[1])
        texts.append(text)
    return first, texts


def test_a_late_failure_is_not_logged_as_kept(store, monkeypatch, caplog):
    first, texts = _late_outcome(monkeypatch, caplog, raises=True)
    assert first.startswith("PARTIAL:"), first
    assert not any("kept for the next identical call" in t for t in texts), texts


def test_a_late_failure_reaches_the_log_with_its_cause(store, monkeypatch, caplog):
    _first, texts = _late_outcome(monkeypatch, caplog, raises=True)
    assert any("then failed" in t and "store went away" in t for t in texts), texts


def test_a_late_success_is_logged_as_kept(store, monkeypatch, caplog):
    """The control for the two rows above: a late success is kept and the log says so."""
    _first, texts = _late_outcome(monkeypatch, caplog, raises=False)
    assert any("kept for the next identical call" in t for t in texts), texts
    assert len(srv._quick_late) == 1


def test_a_late_answer_is_kept_long_enough_for_a_slow_lookup():
    """A live lookup took about 105 s and its answer was read back 117 s after it finished, 3 s inside the old
    120 s window. The default must leave a slow question's second asking several minutes."""
    from synapt.recall import server as srv

    assert srv.DEFAULT_QUICK_LATE_KEEP_S >= 600


def _slow_record(state):
    path = state["data"] / "logs" / srv.SLOW_LOOKUP_LOG
    return path.read_text().splitlines() if path.exists() else []


def test_a_late_success_leaves_a_record_a_person_can_read(store, monkeypatch, caplog):
    """The warning alone reached no log anyone reads (an MCP client keeps a server's stderr only around
    connection), so a lookup past its budget also appends one line to the recall data dir."""
    _first, _texts = _late_outcome(monkeypatch, caplog, raises=False)
    lines = _slow_record(store)
    assert len(lines) == 1, lines
    assert "outcome=kept" in lines[0] and "budget=0.2s" in lines[0] and " q=" in lines[0], lines[0]
    assert float(lines[0].split("took=")[1].split("s")[0]) >= 0.2, lines[0]


def test_a_late_failure_leaves_a_failed_record(store, monkeypatch, caplog):
    _first, _texts = _late_outcome(monkeypatch, caplog, raises=True)
    lines = _slow_record(store)
    assert len(lines) == 1 and "outcome=failed" in lines[0], lines


def test_the_record_never_carries_the_question(store, monkeypatch):
    monkeypatch.setenv("RECALL_QUICK_BUDGET_S", "0.2")
    monkeypatch.setattr(srv, "_recall_quick_impl", _slow_impl(0.4, []))
    mcp = _server()

    async def go():
        await mcp.call_tool("recall_quick", {"query": "harbourmaster salary negotiation"})
        await _settle()

    asyncio.run(go())
    text = "\n".join(_slow_record(store))
    assert "outcome=kept" in text, text
    assert "harbourmaster" not in text and "salary" not in text, text


def test_an_answer_inside_the_budget_leaves_no_record(store, monkeypatch):
    """The control: a lookup inside its budget writes nothing."""
    monkeypatch.setenv("RECALL_QUICK_BUDGET_S", "2")
    monkeypatch.setattr(srv, "_recall_quick_impl", _slow_impl(0.05, []))
    _ask(_server(), {"query": "q"})
    _drain()
    assert _slow_record(store) == []


def test_a_record_that_cannot_be_written_does_not_disturb_the_lookup(store, monkeypatch, caplog):
    def no_dir(*a, **k):
        raise OSError("read-only file system")

    monkeypatch.setattr(srv, "project_data_dir", no_dir)
    first, _texts = _late_outcome(monkeypatch, caplog, raises=False)
    assert first.startswith("PARTIAL:"), first
    assert len(srv._quick_late) == 1  # the answer is still kept

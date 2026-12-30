"""Consolidation sends an entry once: what a run took is listed in the store, not judged by its time.

The model is a stand-in that writes down what it was asked; the store, the journal and the commands are real.
"""
import json
import os
import subprocess
import sys

import pytest

import synapt.recall.consolidate as cons
from synapt.recall import archive, cli
from synapt.recall.core import project_data_dir, project_index_dir
from synapt.recall.journal import JournalEntry, _journal_path, append_entry
from synapt.recall.sharding import live_store_path
from synapt.recall.storage import RecallDB
from test_build_embedding_line import _write_transcript

OLD = "2026-03-01T00:%02d:00+00:00"
MARK = "2026-03-01T00:30:00+00:00"
TAKEN = "consolidation_taken"


class StandIn:
    """Writes down every prompt and gives one fact."""

    def __init__(self):
        self.prompts = []

    def chat(self, *_, messages=(), **__):
        self.prompts.append(" ".join(m.content for m in messages))
        return json.dumps({"nodes": [{
            "action": "create", "content": f"Fact number {len(self.prompts)} about token refresh at login.",
            "category": "convention", "confidence": 0.7, "tags": [], "contradiction_note": "", "source_turns": [],
        }]})

    def saw(self, word):
        return any(f"zq{word}" in p for p in self.prompts)


class Broken(StandIn):
    """Fails the failing group only, so the run moves on and writes its list."""

    def chat(self, *_, messages=(), **kw):
        if any("zqfailing" in m.content for m in messages):
            self.prompts.append(" ".join(m.content for m in messages))
            raise RuntimeError("down")
        return super().chat(messages=messages, **kw)


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("SYNAPT_DISABLE_ENTITY_COLLECTION", "1")
    return tmp_path, monkeypatch


def _home(tmp_path, mp, name, build=False):
    home = tmp_path / name
    home.mkdir()
    for var in ("HOME", "USERPROFILE"):
        mp.setenv(var, str(home))
    mp.setenv("CLAUDE_CONFIG_DIR", str(home / ".claude"))
    proj = home / "proj"
    proj.mkdir()
    mp.chdir(proj)
    assert str(project_data_dir(proj)).startswith(str(tmp_path))
    if build:
        src = tmp_path / f"src-{name}"
        _write_transcript(src)
        _cli(mp, "build", "--no-embeddings", "--source", str(src))
    else:
        store = live_store_path(project_index_dir(proj))
        store.parent.mkdir(parents=True, exist_ok=True)
        RecallDB(store).close()
    return proj


def _cli(mp, *argv):
    mp.setattr(sys, "argv", ["synapt-recall", *argv])
    try:
        cli.main()
    except SystemExit as e:
        return e.code
    return 0


def _write(proj, sid, minute, words, **kw):
    f = dict(timestamp=OLD % minute, session_id=sid, branch="main", focus=f"zq{words} token refresh login",
             done=[f"zq{words} token refresh"], auto=False, enriched=True)
    f.update(kw)
    append_entry(JournalEntry(**f), _journal_path(proj))


def _write_failing_and_going(proj):
    for i in range(2):
        _write(proj, f"f{i}", 10 + i, "failing", focus="zqfailing database schema migration",
               done=["zqfailing schema migration"])
        _write(proj, f"g{i}", 12 + i, "going")


def _run(mp, proj, **kw):
    model = StandIn()
    mp.setattr(cons, "_get_consolidation_client", lambda *a, **k: model)
    kw.setdefault("min_entries", 2)
    result = cons.consolidate(project_dir=proj, **kw)
    return model, result


def _meta(proj, key):
    db = RecallDB(live_store_path(project_index_dir(proj)))
    try:
        return db.get_metadata(key)
    finally:
        db.close()


def _set_meta(proj, key, value):
    db = RecallDB(live_store_path(project_index_dir(proj)))
    try:
        db.set_metadata(key, value)
    finally:
        db.close()


def _drop_cache(proj):
    (project_data_dir(proj) / "consolidation_cache.jsonl").unlink(missing_ok=True)


# Row a: a merge into a consolidated store.
@pytest.mark.parametrize("cache", ["cache-gone", "cache-kept"])
def test_merge_keeps_what_both_took_and_sends_what_neither_took(env, cache):
    tmp_path, mp = env
    other = _home(tmp_path, mp, "other", build=True)
    for i in range(2):
        _write(other, f"b{i}", i, "archived")
    _run(mp, other)
    for i in range(2):
        _write(other, f"n{i}", 10 + i, "neither")  # written after its run, with an older time
    out = tmp_path / "other.synapt-archive"
    assert _cli(mp, "export", str(out), "--path", str(other)) == 0

    own = _home(tmp_path, mp, "own", build=True)
    for i in range(3):
        _write(own, f"a{i}", 20 + i, "personal")
    first, _ = _run(mp, own)
    assert first.saw("personal")
    assert _cli(mp, "import", str(out), "--path", str(own), "--merge") == 0
    if cache == "cache-gone":
        _drop_cache(own)
    model, result = _run(mp, own)
    assert not model.saw("personal"), "the person's own journal was sent again after the merge"
    assert not model.saw("archived"), "what the archive took was sent again"
    assert model.saw("neither"), "an entry neither side took was not sent"


# Rows b: written later, enriched later, each with an older time than the mark.
def test_entry_written_later_with_an_older_time_is_sent(env):
    tmp_path, mp = env
    proj = _home(tmp_path, mp, "p")
    for i in range(2):
        _write(proj, f"s{i}", i, "first")
    _run(mp, proj)
    for i in range(2):
        _write(proj, f"late{i}", 5 + i, "backfilled")
    model, _ = _run(mp, proj)
    assert model.saw("backfilled") and not model.saw("first")


def test_entry_enriched_later_with_its_stub_time_is_sent(env):
    tmp_path, mp = env
    proj = _home(tmp_path, mp, "p")
    for i in range(2):
        _write(proj, f"s{i}", i, "first")
        _write(proj, f"stub{i}", 5 + i, "", focus="", done=[], auto=True, enriched=False, files_modified=["a.py"])
    _run(mp, proj)
    for i in range(2):
        _write(proj, f"stub{i}", 5 + i, "enriched", auto=True)
    model, _ = _run(mp, proj)
    assert model.saw("enriched") and not model.saw("first")


# Row c: the tool's own road with its real settings.
@pytest.mark.parametrize("n, asked", [(51, False), (49, True)])
def test_tool_sends_nothing_above_the_number_and_says_how_to_go_on(env, n, asked):
    from synapt.recall import server
    tmp_path, mp = env
    proj = _home(tmp_path, mp, "p")
    for i in range(n):
        _write(proj, f"s{i}", i % 60, f"w{i}")
    journal = _journal_path(proj).read_bytes()
    model = StandIn()
    mp.setattr(cons, "_get_consolidation_client", lambda *a, **k: model)
    reply = server.recall_consolidate()
    assert bool(model.prompts) is asked, reply
    if not asked:
        assert reply.startswith(f"Consolidation takes {n} entries in "), reply
        assert "confirm=true" in reply and "force" not in reply
        assert _journal_path(proj).read_bytes() == journal
        assert _meta(proj, TAKEN) is None and _meta(proj, "last_consolidation_ts") is None
        assert not (project_data_dir(proj) / "knowledge.jsonl").exists()
        reply = server.recall_consolidate(confirm=True)
        assert model.prompts and _meta(proj, TAKEN), reply


# The caller is an agent that can set confirm=true itself: the answer and the published description
# both tell it to ask its user first, with the count.
def test_held_back_answer_and_description_say_ask_the_user_with_the_count(env):
    import asyncio
    from synapt.recall.server import CONSOLIDATE_UNASKED_ENTRIES, ValidatingFastMCP, register_tools
    tmp_path, mp = env
    proj = _home(tmp_path, mp, "p")
    n = CONSOLIDATE_UNASKED_ENTRIES + 1
    for i in range(n):
        _write(proj, f"s{i}", i % 60, f"w{i}")
    model = StandIn()
    mp.setattr(cons, "_get_consolidation_client", lambda *a, **k: model)
    mcp = ValidatingFastMCP("test-consolidate-ask")
    register_tools(mcp)
    blocks, _ = asyncio.run(mcp.call_tool("recall_consolidate", {}))
    reply = " ".join(blocks[0].text.split())
    tool = next(t for t in asyncio.run(mcp.list_tools()) if t.name == "recall_consolidate")
    about = " ".join(tool.description.split())
    assert not model.prompts, reply
    ask = "Ask your user first and tell them the count"
    assert f"{ask} ({n})." in reply and "call recall_consolidate again with confirm=true" in reply, reply
    assert f"Above {CONSOLIDATE_UNASKED_ENTRIES} entries nothing is sent" in about, about
    assert f"{ask}." in about and "call recall_consolidate again with confirm=true" in about, about


# The first run after the update: what the old mark passed is taken, failed groups are not.
def test_first_run_fills_from_the_mark_and_leaves_failed_groups_to_try(env):
    tmp_path, mp = env
    proj = _home(tmp_path, mp, "p")
    for i in range(4):
        _write(proj, f"s{i}", i, "before" if i < 2 else "retry")
    _set_meta(proj, "last_consolidation_ts", MARK)
    _set_meta(proj, "consolidation_failed_groups", json.dumps([[1, [["s2", OLD % 2], ["s3", OLD % 3]]]]))
    for i in range(2):
        _write(proj, f"new{i}", 40 + i, "after")
    model, _ = _run(mp, proj)
    assert model.saw("after") and model.saw("retry") and not model.saw("before")
    listed = {(sid, ts) for sid, ts, _ in json.loads(_meta(proj, TAKEN))}
    assert ("s0", OLD % 0) in listed and ("new0", OLD % 40) in listed and ("s2", OLD % 2) in listed


def test_failed_group_is_not_listed_and_is_tried_again(env):
    tmp_path, mp = env
    proj = _home(tmp_path, mp, "p")
    for i in range(2):
        _write(proj, f"s{i}", i, "first")
    _run(mp, proj)
    _write_failing_and_going(proj)
    broken = Broken()
    mp.setattr(cons, "_get_consolidation_client", lambda *a, **k: broken)
    cons.consolidate(project_dir=proj, min_entries=2)
    assert broken.saw("failing") and broken.saw("going")
    listed = {sid for sid, _, _ in json.loads(_meta(proj, TAKEN))}
    assert {"g0", "g1"} <= listed and not listed & {"f0", "f1"}
    model, _ = _run(mp, proj)
    assert model.saw("failing") and not model.saw("first")


def test_force_with_a_failing_group_tries_that_group_again_and_no_other(env):
    tmp_path, mp = env
    proj = _home(tmp_path, mp, "p")
    _write_failing_and_going(proj)
    _run(mp, proj)
    mark = _meta(proj, "last_consolidation_ts")
    _drop_cache(proj)
    broken = Broken()
    mp.setattr(cons, "_get_consolidation_client", lambda *a, **k: broken)
    cons.consolidate(project_dir=proj, min_entries=2, force=True)
    assert broken.saw("failing") and broken.saw("going")
    assert _meta(proj, "last_consolidation_ts") > mark
    listed = {sid for sid, _, _ in json.loads(_meta(proj, TAKEN))}
    failed = {sid for _, ref in json.loads(_meta(proj, "consolidation_failed_groups")) for sid, _ in ref}
    assert {"g0", "g1"} <= listed and failed == {"f0", "f1"}
    _drop_cache(proj)
    model, _ = _run(mp, proj)
    assert model.saw("failing") and not model.saw("going")


# An entry like no other is in no group. The run that moved the mark past it took it all the same.
def test_entry_in_no_group_is_taken_and_not_paired_by_time_later(env):
    tmp_path, mp = env
    proj = _home(tmp_path, mp, "p")
    for i in range(2):
        _write(proj, f"s{i}", i, "alike")
    for i, words in enumerate(["apple orchard", "violin bow", "glacier ice"]):
        _write(proj, f"lone{i}", 10 + i, "", focus=f"zqlone{i} {words}", done=[f"zqlone{i} {words}"])
    model = StandIn()
    mp.setattr(cons, "_get_consolidation_client", lambda *a, **k: model)
    cons.consolidate(project_dir=proj)
    assert model.saw("alike") and not model.saw("lone0")
    again = StandIn()
    mp.setattr(cons, "_get_consolidation_client", lambda *a, **k: again)
    cons.consolidate(project_dir=proj)
    assert not again.prompts
    assert cons.entries_waiting(proj) == cons.Waiting()


def test_stub_enriched_after_the_update_is_new(env):
    tmp_path, mp = env
    proj = _home(tmp_path, mp, "p")
    for i in range(2):
        _write(proj, f"s{i}", i, "before")
    _write(proj, "stub", 3, "", focus="", done=[], auto=True, enriched=False, files_modified=["a.py"])
    _set_meta(proj, "last_consolidation_ts", MARK)
    for i in range(2):
        _write(proj, f"new{i}", 40 + i, "after")
    _run(mp, proj)  # the update's first run fills the list
    _write(proj, "stub", 3, "enriched", auto=True)
    _write(proj, "other", 44, "other")
    model, _ = _run(mp, proj)
    assert model.saw("enriched") and not model.saw("before")


def test_taken_entry_with_new_words_is_counted_not_sent(env):
    tmp_path, mp = env
    proj = _home(tmp_path, mp, "p")
    for i in range(2):
        _write(proj, f"s{i}", i, "first")
    _run(mp, proj)
    for i in range(2):
        _write(proj, f"s{i}", i, "reworded", decisions=["kept the refresh"])  # richer, so the read keeps it
    _drop_cache(proj)  # it knows these groups by session and time, and would hide a second sending
    model, result = _run(mp, proj, min_entries=1)
    assert not model.prompts and result.entries_processed == 0
    assert result.taken_changed == 2


@pytest.mark.parametrize("raw", ["not json", json.dumps({"s0": 1}), json.dumps([["s0"]])])
def test_damaged_list_raises_nothing_pays_nothing_unsaid(env, raw, capsys):
    tmp_path, mp = env
    proj = _home(tmp_path, mp, "p")
    for i in range(2):
        _write(proj, f"s{i}", i, "before")
    _set_meta(proj, "last_consolidation_ts", MARK)
    _set_meta(proj, TAKEN, raw)
    for i in range(2):
        _write(proj, f"new{i}", 40 + i, "after")
    model, result = _run(mp, proj)
    assert result.taken_note and "could not be read" in result.taken_note
    assert model.saw("after") and not model.saw("before")
    _parsed = json.loads(_meta(proj, TAKEN))  # written again, whole
    assert {sid for sid, _, _ in _parsed} == {"s0", "s1", "new0", "new1"}


def test_empty_journal(env):
    tmp_path, mp = env
    proj = _home(tmp_path, mp, "p")
    _journal_path(proj).parent.mkdir(parents=True, exist_ok=True)
    _journal_path(proj).write_text("")
    model, result = _run(mp, proj)
    assert not model.prompts and result.entries_processed == 0
    assert cons.entries_waiting(proj) == cons.Waiting() and cons.waiting_line(cons.Waiting()) == ""


def test_two_entries_of_one_session_with_one_time(env):
    tmp_path, mp = env
    proj = _home(tmp_path, mp, "p")
    _write(proj, "s0", 0, "alpha")
    _write(proj, "s0", 0, "beta")
    _write(proj, "s1", 1, "gamma")
    _run(mp, proj, min_entries=1)
    model, _ = _run(mp, proj, min_entries=1)
    assert not model.prompts
    assert cons.entries_waiting(proj) == cons.Waiting()


def test_lines_say_one_entry_and_many():
    r = cons.ConsolidationResult()
    assert cons.taking_line(r) == ""
    r.entries_processed, r.clusters_found = 1, 1
    assert cons.taking_line(r) == "Consolidation takes 1 entry in 1 group."
    r.entries_processed, r.clusters_found = 7, 2
    assert cons.taking_line(r) == "Consolidation takes 7 entries in 2 groups."
    assert cons.waiting_line(cons.Waiting(1, 0, 0, True)) == (
        "Imported journal: 1 new entry waits for consolidation; new entries go to the model once 3 are new.")
    assert cons.waiting_line(cons.Waiting(3, 0, 3)) == (
        "Imported journal: 3 new entries wait for consolidation; "
        "the next `synapt recall consolidate` sends up to 3 to the model.")
    assert cons.waiting_line(cons.Waiting(0, 2, 2)) == (
        "Imported journal: 2 entries of groups that failed wait for consolidation; "
        "the next `synapt recall consolidate` sends up to 2 to the model.")
    assert cons.waiting_line(cons.Waiting(4, 2, 6)) == (
        "Imported journal: 4 new entries and 2 entries of groups that failed wait for consolidation; "
        "the next `synapt recall consolidate` sends up to 6 to the model.")
    assert cons.waiting_line(cons.Waiting(1, 2, 2, True)) == (
        "Imported journal: 1 new entry and 2 entries of groups that failed wait for consolidation; "
        "the next `synapt recall consolidate` sends up to 2 to the model; new entries go once 3 are new.")


# The merge's other shapes, on the stores' own metadata and journals.
def _side(tmp_path, name, mark=None, taken=None, failed=None, entries=()):
    index = tmp_path / name / "index"
    index.mkdir(parents=True)
    db = RecallDB(index / "recall.db")
    for key, value in (("last_consolidation_ts", mark), (TAKEN, taken), ("consolidation_failed_groups", failed)):
        if value is not None:
            db.set_metadata(key, value)
    db.close()
    journal = tmp_path / name / "worktrees" / "main" / "journal.jsonl"
    journal.parent.mkdir(parents=True)
    for sid, minute in entries:
        append_entry(JournalEntry(timestamp=OLD % minute, session_id=sid, focus="work", done=["x"]), journal)
    return index / "recall.db", [journal]


def test_merge_with_an_older_archive_that_has_a_mark_and_no_list(tmp_path):
    own = _side(tmp_path, "own", MARK, json.dumps([["a", OLD % 1, "h"]]), entries=[("a", 1)])
    arc = _side(tmp_path, "arc", MARK, failed=json.dumps([[1, [["c", OLD % 3], ["a", OLD % 1]]]]),
                entries=[("b", 2), ("c", 3), ("late", 50)])
    meta = cons.merged_consolidation_state(*own, *arc)
    taken = {sid for sid, _, _ in json.loads(meta[TAKEN])}
    assert taken == {"a", "b"}  # c failed on its side, late is after its mark
    assert json.loads(meta["consolidation_failed_groups"]) == [[1, [["c", OLD % 3]]]]
    assert meta["last_consolidation_ts"] == MARK


def test_merge_with_an_archive_that_has_neither(tmp_path):
    own = _side(tmp_path, "own", MARK, json.dumps([["a", OLD % 1, "h"]]), entries=[("a", 1)])
    arc = _side(tmp_path, "arc", entries=[("b", 2)])
    meta = cons.merged_consolidation_state(*own, *arc)
    assert {sid for sid, _, _ in json.loads(meta[TAKEN])} == {"a"}
    assert cons.merged_consolidation_state(*_side(tmp_path, "x", entries=[("a", 1)]),
                                           *_side(tmp_path, "y", entries=[("b", 1)])) == {}


def test_merge_where_both_took_the_same_entry(tmp_path):
    own = _side(tmp_path, "own", MARK, json.dumps([["a", OLD % 1, "own"]]), entries=[("a", 1)])
    arc = _side(tmp_path, "arc", MARK, json.dumps([["a", OLD % 1, "arc"], ["b", OLD % 2, "arc"]]))
    rows = json.loads(cons.merged_consolidation_state(*own, *arc)[TAKEN])
    assert sorted(rows) == [["a", OLD % 1, "own"], ["b", OLD % 2, "arc"]]


def test_merge_that_stops_halfway_leaves_the_list(env):
    tmp_path, mp = env
    other = _home(tmp_path, mp, "other", build=True)
    out = tmp_path / "other.synapt-archive"
    assert _cli(mp, "export", str(out), "--path", str(other)) == 0
    own = _home(tmp_path, mp, "own", build=True)
    _set_meta(own, TAKEN, json.dumps([["a", OLD % 1, "h"]]))

    def stop(*a, **k):
        raise RuntimeError("stopped")

    mp.setattr(archive, "_swap_in_index", stop)
    assert _cli(mp, "import", str(out), "--path", str(own), "--merge") != 0
    assert _meta(own, TAKEN) == json.dumps([["a", OLD % 1, "h"]])


def test_import_says_what_waits(env, capsys):
    tmp_path, mp = env
    other = _home(tmp_path, mp, "other", build=True)
    _write(other, "b0", 1, "archived")
    out = tmp_path / "other.synapt-archive"
    assert _cli(mp, "export", str(out), "--path", str(other)) == 0
    own = _home(tmp_path, mp, "own", build=True)
    capsys.readouterr()
    assert _cli(mp, "import", str(out), "--path", str(own), "--merge") == 0
    w = cons.entries_waiting(own)
    assert w.new >= 1 and f"  {cons.waiting_line(w)}\n" in capsys.readouterr().out


# Rows d: one store, two git worktrees, each with its own journal; the list is the store's.
def _git(*args, cwd):
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=cwd, check=True,
                   capture_output=True, stdin=subprocess.DEVNULL)


def _two_worktrees(env, new_in_a=2):
    """Four old entries in A and in B, a mark over all of them, no list; *new_in_a* new entries in A."""
    tmp_path, mp = env
    a = _home(tmp_path, mp, "p")
    _git("init", "-q", cwd=a)
    _git("commit", "-q", "--allow-empty", "-m", "init", cwd=a)
    b = a.parent / "projB"
    _git("worktree", "add", "-q", str(b), "-b", "b", cwd=a)
    assert project_data_dir(a) == project_data_dir(b) and _journal_path(a) != _journal_path(b)
    store = live_store_path(project_index_dir(a))
    store.parent.mkdir(parents=True, exist_ok=True)
    RecallDB(store).close()
    for name, proj in (("A", a), ("B", b)):
        for i in range(4):
            _write(proj, f"{name}{i}", i if name == "A" else 10 + i, f"old{name}")
    _set_meta(a, "last_consolidation_ts", MARK)
    for i in range(new_in_a):
        _write(a, f"new{i}", 40 + i, "new")
    return mp, a, b


def _listed(proj):
    return {sid for sid, _, _ in json.loads(_meta(proj, TAKEN))}


def test_run_in_one_worktree_lists_the_old_entries_of_the_other(env):
    mp, a, b = _two_worktrees(env)
    ma, ra = _run(mp, a)
    assert ra.entries_processed == 2 and ma.saw("new") and not ma.saw("old")
    mb, rb = _run(mp, b)
    assert rb.entries_processed == 0 and not mb.prompts, "B's old entries were sent after a run in A"
    assert {"B0", "B1", "B2", "B3", "A0", "new0"} <= _listed(a)


def test_run_in_the_other_worktree_first(env):
    mp, a, b = _two_worktrees(env)
    mb, rb = _run(mp, b)
    assert rb.entries_processed == 0 and not mb.prompts
    ma, ra = _run(mp, a)
    assert ra.entries_processed == 2 and ma.saw("new") and not ma.saw("old")


def test_run_with_nothing_new_writes_the_list_and_late_entries_go_once(env):
    tmp_path, mp = env
    proj = _home(tmp_path, mp, "p")
    for i in range(4):
        _write(proj, f"s{i}", i, "before")
    _set_meta(proj, "last_consolidation_ts", MARK)
    first, r = _run(mp, proj)
    assert r.entries_processed == 0 and not first.prompts
    assert _listed(proj) == {"s0", "s1", "s2", "s3"}
    for i in range(2):
        _write(proj, f"late{i}", 5 + i, "late")  # an older time than the mark
    model, r = _run(mp, proj)
    assert r.entries_processed == 2 and model.saw("late") and not model.saw("before")
    again, r = _run(mp, proj)
    assert r.entries_processed == 0 and not again.prompts


@pytest.mark.parametrize("note", ['{"a": 1}', "3", "null", "[1]", '[[1, "x"]]'])
def test_import_over_a_damaged_failed_groups_note_goes_through(env, note, caplog):
    tmp_path, mp = env
    other = _home(tmp_path, mp, "other", build=True)
    _write(other, "b0", 1, "archived")
    out = tmp_path / "other.synapt-archive"
    assert _cli(mp, "export", str(out), "--path", str(other)) == 0
    own = _home(tmp_path, mp, "own", build=True)
    _set_meta(own, "last_consolidation_ts", MARK)
    for i in range(2):
        _write(own, f"n{i}", 40 + i, "new")
    _set_meta(own, "consolidation_failed_groups", note)
    model, _ = _run(mp, own)  # a plain run reads the note too
    assert model.saw("new")
    _set_meta(own, "consolidation_failed_groups", note)
    assert _cli(mp, "import", str(out), "--path", str(own), "--merge") == 0
    assert "could not be read; none are kept" in caplog.text
    assert json.loads(_meta(own, "consolidation_failed_groups")) == []


def _files(root):
    return {p: p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


def test_dry_run_and_entries_waiting_write_nothing(env):
    mp, a, b = _two_worktrees(env)
    before = _files(project_data_dir(a))
    model, r = _run(mp, a, dry_run=True)
    assert cons.entries_waiting(a) == (2, 0, 0, True) and cons.entries_waiting(b) == cons.Waiting()
    assert _files(project_data_dir(a)) == before and _meta(a, TAKEN) is None and not model.prompts


# Rows e: what the fill meets in the other journals.
def test_journal_that_cannot_be_read_leaves_the_list_unwritten(env):
    mp, a, b = _two_worktrees(env)
    _journal_path(b).chmod(0)
    try:
        if os.access(_journal_path(b), os.R_OK):
            pytest.skip("this user reads any file")
        ma, ra = _run(mp, a)
        assert ra.entries_processed == 2 and not ma.saw("old")
        assert _meta(a, TAKEN) is None and "could not be read" in ra.taken_note
    finally:
        _journal_path(b).chmod(0o644)
    mb, rb = _run(mp, b)
    assert rb.entries_processed == 0 and not mb.prompts
    assert {"B0", "A0", "new0"} <= _listed(a)


def test_damaged_or_half_written_line_in_the_other_journal(env):
    mp, a, b = _two_worktrees(env)
    with open(_journal_path(b), "ab") as f:
        f.write(b"not json\n{\"timestamp\": \"2026-03-01T00:5")  # a damaged line, then half of one being written
    _run(mp, a)
    mb, rb = _run(mp, b)
    assert rb.entries_processed == 0 and not mb.prompts
    assert {"B0", "B1", "B2", "B3"} <= _listed(a)


def test_worktree_made_after_the_list_with_an_old_journal(env):
    mp, a, b = _two_worktrees(env)
    _run(mp, a)
    c = a.parent / "projC"
    _git("worktree", "add", "-q", str(c), "-b", "c", cwd=a)
    _journal_path(c).parent.mkdir(parents=True, exist_ok=True)
    _journal_path(c).write_bytes(_journal_path(b).read_bytes())  # a copy of B's journal: listed already
    mc, rc = _run(mp, c)
    assert rc.entries_processed == 0 and not mc.prompts
    for i in range(2):
        _write(c, f"came{i}", 20 + i, "came")  # brought in with an older time; no run took them
    mc, rc = _run(mp, c)
    assert rc.entries_processed == 2 and mc.saw("came") and not mc.saw("old")


def test_two_runs_that_both_find_no_list(env):
    mp, a, b = _two_worktrees(env)
    for i in range(2):
        _write(b, f"bnew{i}", 45 + i, "bnew")
    read = cons._read_consolidation_meta
    calls = []

    def b_runs_between(db_path):
        found = read(db_path)
        if not calls:  # A has read no list; B takes its own new entries before A writes
            calls.append(1)
            client = cons._get_consolidation_client
            mb, rb = _run(mp, b)
            assert rb.entries_processed == 2 and mb.saw("bnew") and not mb.saw("old")
            mp.setattr(cons, "_get_consolidation_client", client)
        return found

    mp.setattr(cons, "_read_consolidation_meta", b_runs_between)
    ma, ra = _run(mp, a)
    assert calls and ra.entries_processed == 2 and ma.saw("new") and not ma.saw("bnew") and not ma.saw("old")
    mp.setattr(cons, "_read_consolidation_meta", read)
    for proj in (a, b):
        m, r = _run(mp, proj)
        assert r.entries_processed == 0 and not m.prompts, proj.name


# A failed group of one worktree keeps its place and its count when a run in another worktree comes between.
FUTURE = "2099-01-01T%02d:%02d:00+00:00"


@pytest.mark.parametrize("runs_in_a", [True, False])
def test_failed_group_of_the_other_worktree_is_tried_three_times(env, runs_in_a):
    mp, a, b = _two_worktrees(env, new_in_a=0)
    for i in range(2):
        _write(b, f"f{i}", 0, "failing", timestamp=FUTURE % (0, i), focus="zqfailing database schema migration",
               done=["zqfailing schema migration"])
    sent = []
    for r in range(1, 9):
        if runs_in_a:
            for i in range(2):
                _write(a, f"a{r}x{i}", 0, "anew", timestamp=FUTURE % (r, i))
            m, ra = _run(mp, a)
            assert ra.entries_processed >= 2 and not m.saw("failing"), r
        for i in range(2):
            _write(b, f"b{r}x{i}", 0, "going", timestamp=FUTURE % (r, 10 + i))
        broken = Broken()
        mp.setattr(cons, "_get_consolidation_client", lambda *x, **k: broken)
        cons.consolidate(project_dir=b, min_entries=2)
        assert broken.saw("going"), r
        sent.append(broken.saw("failing"))
    assert sent == [True] * 3 + [False] * 5
    assert [n for n, ref in json.loads(_meta(b, "consolidation_failed_groups")) if {sid for sid, _ in ref} == {"f0", "f1"}] == [3]


# The import's line against what the next plain run gives the model: few new wait for more, failed groups go.
def _seen(model, words):
    return sum(1 for w in words if model.saw(w))


@pytest.mark.parametrize("new, failed, sent", [(1, False, 0), (3, False, 3), (1, True, 2)])
def test_import_line_says_what_the_next_plain_run_sends(env, capsys, new, failed, sent):
    import re
    tmp_path, mp = env
    other = _home(tmp_path, mp, "other", build=True)
    words = [f"m{i}x" for i in range(new)]
    for i, w in enumerate(words):
        _write(other, f"b{i}", i, w)
    out = tmp_path / "other.synapt-archive"
    assert _cli(mp, "export", str(out), "--path", str(other)) == 0
    own = _home(tmp_path, mp, "own", build=True)
    if failed:
        for i in range(2):
            _write(own, f"f{i}", 10 + i, f"f{i}x", focus=f"zqf{i}x database schema migration",
                   done=[f"zqf{i}x schema migration"])
        _set_meta(own, "consolidation_failed_groups", json.dumps([[1, [["f0", OLD % 10], ["f1", OLD % 11]]]]))
    capsys.readouterr()
    assert _cli(mp, "import", str(out), "--path", str(own), "--merge") == 0
    line = next(x.strip() for x in capsys.readouterr().out.splitlines() if "Imported journal:" in x)
    model = StandIn()
    mp.setattr(cons, "_get_consolidation_client", lambda *a, **k: model)
    cons.consolidate(project_dir=own)
    given = _seen(model, words + (["f0x", "f1x"] if failed else []))
    said = re.search(r"sends up to (\d+) to the model", line)
    assert given == sent and (int(said.group(1)) if said else 0) == given, (line, given)
    assert ("once 3 are new" in line) is (new < cons.MIN_NEW_ENTRIES), line
    assert ("groups that failed" in line) is failed, line


# A deep list is damaged like any other: the merge uses that side's mark, and raises nothing.
@pytest.mark.parametrize("deep_side", ["own", "arc"])
def test_merge_with_a_deeply_nested_list_on_either_side(tmp_path, deep_side):
    deep = "[" * 200_000
    own = _side(tmp_path, "own", MARK, deep if deep_side == "own" else json.dumps([["a", OLD % 1, "h"]]),
                entries=[("a", 1)])
    arc = _side(tmp_path, "arc", MARK, deep if deep_side == "arc" else json.dumps([["b", OLD % 2, "h"]]),
                entries=[("b", 2), ("late", 50)])
    meta = cons.merged_consolidation_state(*own, *arc)
    assert {sid for sid, _, _ in json.loads(meta[TAKEN])} == {"a", "b"}


# An older recall on the same store moves the mark and not the list: what it took goes once more, then not again.
def test_older_recall_between_runs_costs_one_sending_more(env):
    tmp_path, mp = env
    proj = _home(tmp_path, mp, "p")
    for i in range(2):
        _write(proj, f"s{i}", i, "first")
    _run(mp, proj)
    for i in range(2):
        _write(proj, f"old{i}", 40 + i, "oldtook")
    _set_meta(proj, "last_consolidation_ts", "2026-03-01T01:00:00+00:00")  # the older version's run
    model, _ = _run(mp, proj)
    assert model.saw("oldtook") and not model.saw("first")
    again, _ = _run(mp, proj)
    assert not again.prompts

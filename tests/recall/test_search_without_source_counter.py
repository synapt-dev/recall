"""A search whose source token counter cannot be had keeps the rest of its answer.

The source part of recall_search is cut to its share with tiktoken's o200k
encoding. That counter can be missing (a base install has no tiktoken), its
first load can fail (no network), or hang (tiktoken's fetch has no time limit).
None of these may take the transcript answer with it: the source part is left
out, one line says why, and the rest is what a search without a source shows.

Each row runs as its own process on a made-up store: a fake home with a Claude
Code project folder (one transcript, one memory file), a real ``recall build``,
and the server's own startup step taking the memory folder in. The network rows
point tiktoken at a local listener through HTTPS_PROXY, so the real fetch runs.
No row needs the real o200k file: where a counter must work, a small byte-level
encoding made here stands in for it.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import textwrap
import threading
from pathlib import Path

import pytest

pytest.importorskip("tiktoken", reason="the network rows load tiktoken for real")

ROW_TIMEOUT_S = 120

_PRELUDE = textwrap.dedent(
    """
    import json, os, sys, time
    if os.environ.get("ROW_HIDE_TIKTOKEN"):
        sys.modules["tiktoken"] = None  # what a base install looks like
    from synapt.recall import server

    def o200k_constructor(make):
        # Put ``make`` where tiktoken's o200k constructor is, in its plugin and in its registry alike.
        from tiktoken import registry
        from tiktoken_ext import openai_public
        openai_public.o200k_base = make
        openai_public.ENCODING_CONSTRUCTORS["o200k_base"] = make
        if registry.ENCODING_CONSTRUCTORS is not None:
            registry.ENCODING_CONSTRUCTORS["o200k_base"] = make

    def handmade_counter(gate=None):
        # A byte-level encoding: one token per byte, and one special token. With a gate, a load waits for it.
        loads = []

        def make():
            loads.append("o200k_base")
            if gate is not None:
                gate.wait()
            return dict(
                name="handmade",
                pat_str=r"\\S+|\\s+",
                mergeable_ranks={bytes([i]): i for i in range(256)},
                special_tokens={"<|endoftext|>": 256},
            )

        o200k_constructor(make)
        return loads

    def set_clock():
        now = [1000.0]
        server._source_clock = lambda: now[0]
        return now

    def loader_threads():
        import threading
        return [t for t in threading.enumerate() if t.name == "synapt-source-counter"]

    def out(**fields):
        print("ROW " + json.dumps(fields))
    """
)

_TAKE_IN_MEMORY = "server._sync_claude_memory_source_on_startup()\n"


class _Listener:
    """A local proxy that counts connections; it never answers, or answers each with ``reply``."""

    def __init__(self, reply: bytes | None = None) -> None:
        self._reply = reply
        self._sock = socket.socket()
        self._sock.bind(("127.0.0.1", 0))
        self._sock.listen(8)
        self.port = self._sock.getsockname()[1]
        self.connections = 0
        self._held: list[socket.socket] = []
        threading.Thread(target=self._serve, daemon=True).start()

    def _serve(self) -> None:
        while True:
            try:
                conn, _ = self._sock.accept()
            except OSError:
                return
            self.connections += 1
            if self._reply is None:
                self._held.append(conn)
                continue
            data = b""
            while b"\r\n\r\n" not in data:
                chunk = conn.recv(4096)
                if not chunk:
                    break
                data += chunk
            conn.sendall(self._reply)
            conn.close()

    def close(self) -> None:
        self._sock.close()
        for conn in self._held:
            conn.close()


def _turns(proj: Path) -> list[dict]:
    lines = []
    for i in range(3):
        lines.append({
            "type": "user", "sessionId": "s1", "uuid": f"u{i}",
            "timestamp": f"2026-10-23T00:0{i}:00Z", "cwd": str(proj),
            "message": {"role": "user", "content": f"where does the amber lattice keep its boundary, part {i}?"},
        })
        lines.append({
            "type": "assistant", "sessionId": "s1", "uuid": f"a{i}", "parentUuid": f"u{i}",
            "timestamp": f"2026-10-23T00:0{i}:30Z", "cwd": str(proj),
            "message": {"role": "assistant", "content": [
                {"type": "text", "text": f"The amber lattice keeps the boundary in the transcript answer {i}."}
            ]},
        })
    return lines


def _world(
    root: Path,
    memory: str | None = "# Decision\n\nThe amber lattice preserves the deployment boundary in the memory file.\n",
) -> dict:
    """Make a store, build its transcript index for real, and return the row environment.

    A row with a memory folder is skipped where recall takes in no source files at all, which is so on Windows.
    """
    from synapt.recall.core import project_slug
    from synapt.recall.source_index import SOURCE_INDEX_SUPPORTED

    if memory is not None and not SOURCE_INDEX_SUPPORTED:
        pytest.skip("descriptor adapter is POSIX-only: os.O_DIRECTORY unavailable")

    proj = root / "proj"
    proj.mkdir(parents=True)
    home = root / "home"
    folder = home / ".claude" / "projects" / project_slug(proj)
    folder.mkdir(parents=True)
    if memory is not None:
        (folder / "memory").mkdir()
        (folder / "memory" / "decision.md").write_text(memory, encoding="utf-8")
    (folder / "s1.jsonl").write_text(
        "\n".join(json.dumps(x) for x in _turns(proj)) + "\n", encoding="utf-8"
    )
    (root / "tkcache").mkdir()
    env = {
        key: value for key, value in os.environ.items()
        if key in ("PATH", "PYTHONPATH", "SYSTEMROOT", "LANG", "LC_ALL", "TMPDIR", "TEMP", "TMP")
    }
    env.update(HOME=str(home), USERPROFILE=str(home), GRIPSPACE_ROOT=str(proj),
               TIKTOKEN_CACHE_DIR=str(root / "tkcache"), PYTHONDONTWRITEBYTECODE="1")
    built = subprocess.run(
        [sys.executable, "-m", "synapt.recall.cli", "build"],
        cwd=proj, env=env, capture_output=True, text=True, timeout=ROW_TIMEOUT_S,
    )
    assert built.returncode == 0, built.stdout + built.stderr
    return {"proj": proj, "env": env}


def _row(
    world: dict, code: str, *, proxy: _Listener | str | None = None, hide: bool = False, take_in: bool = True
) -> dict:
    """Run one row as its own process; ``take_in`` runs the server's startup step on the memory folder first.

    ``proxy`` is a listener or a whole proxy address. The row's stdout and stderr come back under "output".
    """
    env = dict(world["env"])
    if proxy is not None:
        address = proxy if isinstance(proxy, str) else f"http://127.0.0.1:{proxy.port}"
        env["HTTPS_PROXY"] = env["https_proxy"] = address
        env["NO_PROXY"] = env["no_proxy"] = ""
    if hide:
        env["ROW_HIDE_TIKTOKEN"] = "1"
    done = subprocess.run(
        [sys.executable, "-c", _PRELUDE + (_TAKE_IN_MEMORY if take_in else "") + textwrap.dedent(code)],
        cwd=world["proj"], env=env, capture_output=True, text=True, timeout=ROW_TIMEOUT_S,
    )
    rows = [line[4:] for line in done.stdout.splitlines() if line.startswith("ROW ")]
    assert done.returncode == 0 and rows, done.stdout + done.stderr
    return dict(json.loads(rows[-1]), output=done.stdout + done.stderr)


def _without_freshness(text: str) -> str:
    return "\n".join(line for line in text.splitlines() if not line.startswith("Freshness:"))


_NOTE = "[Note: Source results left out: "
_TRANSCRIPT = "transcript answer"
_MEMORY = "preserves the deployment boundary"


def test_a_base_install_keeps_the_transcript_answer_and_says_what_to_install(tmp_path):
    world = _world(tmp_path)

    row = _row(world, 'out(a=server.recall_search("amber lattice"))\n', hide=True)

    assert _TRANSCRIPT in row["a"]
    assert _MEMORY not in row["a"]
    assert (
        _NOTE + 'their token counter is not installed. To get them, run: pip install "synapt[source-render]"]'
    ) in row["a"]


def test_a_hanging_fetch_comes_back_within_the_limit_and_is_not_started_twice(tmp_path):
    world = _world(tmp_path)
    listener = _Listener()
    try:
        row = _row(world, """
            from tiktoken_ext import openai_public
            loads = []
            real_o200k = openai_public.o200k_base

            def counted():
                loads.append("o200k_base")
                return real_o200k()

            o200k_constructor(counted)
            t = time.monotonic(); a = server.recall_search("amber lattice"); t1 = time.monotonic() - t
            t = time.monotonic(); b = server.recall_search("amber lattice"); t2 = time.monotonic() - t
            out(a=a, b=b, t1=t1, t2=t2, wait=server.SOURCE_COUNTER_WAIT_S, loads=loads)
        """, proxy=listener)
        connections = listener.connections
    finally:
        listener.close()

    for answer in (row["a"], row["b"]):
        assert _TRANSCRIPT in answer
        assert _NOTE + "their token counter has been loading for " in answer
        assert "if it is not ready by then; recall will use it by itself once it is ready, no command needed.]" in answer
    # tiktoken's own lock would hold a second load off the network, so the loads are counted as well.
    assert connections == 1
    assert row["loads"] == ["o200k_base"]
    # The first search waits the limit once; the second finds the load running and does not wait for it.
    assert row["t1"] >= row["wait"]
    assert row["t2"] < row["t1"] - row["wait"] / 2


def test_a_refused_fetch_is_remembered_then_tried_again_and_comes_back(tmp_path):
    world = _world(tmp_path)
    listener = _Listener(b"HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\n\r\n")
    try:
        row = _row(world, """
            now = [1000.0]
            server._source_clock = lambda: now[0]
            a = server.recall_search("amber lattice")
            now[0] += 10
            b = server.recall_search("amber lattice")
            loads = handmade_counter()  # the network is back
            now[0] += server.SOURCE_COUNTER_RETRY_S
            c = server.recall_search("amber lattice")
            out(a=a, b=b, c=c, loads=loads)
        """, proxy=listener)
        connections = listener.connections
    finally:
        listener.close()

    assert _TRANSCRIPT in row["a"] and _TRANSCRIPT in row["b"]
    assert (_NOTE + "their token counter load failed 0s ago, next try in 600s: ProxyError; "
            "recall will try again by itself, no command needed.]") in row["a"]
    assert _NOTE + "their token counter load failed 10s ago, next try in 590s: ProxyError; " in row["b"]
    assert "403" not in row["a"]
    assert connections == 1
    assert row["loads"] == ["o200k_base"]
    assert _MEMORY in row["c"] and _NOTE not in row["c"]


def _closed_port() -> int:
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    return port


# Made-up password halves, built from parts so that no scanner takes an address below for a real one.
_LEFT, _RIGHT = "qzvleft" + "7K", "Xr2" + "jright"


@pytest.mark.parametrize(
    "shape",
    [
        "user:{left}#{right}@127.0.0.1:{port}",
        "user:{left}/{right}@127.0.0.1:{port}",
        "user:{left}?{right}@127.0.0.1:{port}",
        "user:{left}{right}:127.0.0.1:{port}",  # the '@' forgotten
        "user:{left}{right}@127.0.0.1:noport",
        "user:{left}{right}@127.0.0.1:99999",
    ],
    ids=["hash", "slash", "question", "no-at", "port-no-number", "port-too-big"],
)
def test_a_proxy_address_that_cannot_be_parsed_does_not_show_its_password(tmp_path, shape):
    # requests puts the whole address into the error for an address it cannot parse; the line names the kind only.
    world = _world(tmp_path)
    address = "http://" + shape.format(left=_LEFT, right=_RIGHT, port=_closed_port())

    row = _row(world, """
        import io, logging
        log = io.StringIO()
        handler = logging.StreamHandler(log)
        handler.setFormatter(logging.Formatter("%(levelname)s %(name)s %(message)s"))
        logging.getLogger().addHandler(handler)
        logging.getLogger().setLevel(logging.DEBUG)
        a = server.recall_search("amber lattice")
        out(a=a, log=log.getvalue())
    """, proxy=address)

    assert _TRANSCRIPT in row["a"]
    assert (_NOTE + "their token counter load failed 0s ago, next try in 600s: InvalidURL; "
            "recall will try again by itself, no command needed.]") in row["a"]
    assert "source token counter did not load (InvalidURL)" in row["log"]
    for half in (_LEFT, _RIGHT):
        for where in ("a", "log", "output"):
            assert half not in row[where], where


def test_a_load_that_hangs_for_good_is_lost_after_the_bound_and_the_next_search_loads_anew(tmp_path):
    world = _world(tmp_path)
    listener = _Listener()
    try:
        row = _row(world, """
            from tiktoken_ext import openai_public
            now = set_clock()
            hung = []
            real_o200k = openai_public.o200k_base

            def counted():
                hung.append("o200k_base")
                return real_o200k()

            o200k_constructor(counted)
            a = server.recall_search("amber lattice")
            back = handmade_counter()  # the network is well again; the first fetch still hangs
            now[0] += server.SOURCE_COUNTER_RETRY_S - 1
            b = server.recall_search("amber lattice")
            back_before = list(back)
            now[0] += 1
            c = server.recall_search("amber lattice")
            out(a=a, b=b, c=c, hung=hung, back_before=back_before, back=back, alive=len(loader_threads()))
        """, proxy=listener)
        connections = listener.connections
    finally:
        listener.close()

    tail = "if it is not ready by then; recall will use it by itself once it is ready, no command needed.]"
    assert _TRANSCRIPT in row["a"] and _TRANSCRIPT in row["b"]
    assert _NOTE + "their token counter has been loading for 0s, next try in 600s " + tail in row["a"]
    assert _NOTE + "their token counter has been loading for 599s, next try in 1s " + tail in row["b"]
    assert _MEMORY in row["c"] and _TRANSCRIPT in row["c"] and _NOTE not in row["c"]
    assert row["back_before"] == []  # no second load before the bound
    assert row["back"] == ["o200k_base"]  # one new load after it
    assert row["hung"] == ["o200k_base"] and connections == 1 and row["alive"] == 1


def test_a_lost_load_that_fails_late_does_not_undo_the_newer_load(tmp_path):
    world = _world(tmp_path)

    row = _row(world, """
        import threading
        now = set_clock()
        first_gate = threading.Event()

        def fails_late():
            first_gate.wait()
            raise OSError("connection reset after a long wait")

        o200k_constructor(fails_late)
        a = server.recall_search("amber lattice")
        (lost,) = loader_threads()
        second_gate = threading.Event()
        loads = handmade_counter(second_gate)
        now[0] += server.SOURCE_COUNTER_RETRY_S
        b = server.recall_search("amber lattice")  # starts the newer load, which waits at its gate
        first_gate.set()
        lost.join(10)
        c = server.recall_search("amber lattice")
        second_gate.set()
        for load in loader_threads():
            load.join(10)
        d = server.recall_search("amber lattice")
        out(a=a, b=b, c=c, d=d, lost_alive=lost.is_alive(), loads=loads)
    """)

    assert not row["lost_alive"]
    for answer in (row["a"], row["b"], row["c"]):
        assert _TRANSCRIPT in answer
        assert _NOTE + "their token counter has been loading for 0s, next try in 600s " in answer
    assert "load failed" not in row["c"]
    assert _MEMORY in row["d"] and _NOTE not in row["d"]
    assert row["loads"] == ["o200k_base"]


def test_a_lost_load_that_comes_back_well_is_taken(tmp_path):
    world = _world(tmp_path)

    row = _row(world, """
        import threading
        now = set_clock()
        first_gate = threading.Event()
        loads = handmade_counter(first_gate)
        a = server.recall_search("amber lattice")
        (lost,) = loader_threads()
        o200k_constructor(lambda: threading.Event().wait())  # the newer load never comes back
        now[0] += server.SOURCE_COUNTER_RETRY_S
        b = server.recall_search("amber lattice")
        first_gate.set()
        lost.join(10)
        c = server.recall_search("amber lattice")
        out(a=a, b=b, c=c, lost_alive=lost.is_alive(), loads=loads)
    """)

    assert not row["lost_alive"]
    assert _NOTE + "their token counter has been loading for 0s" in row["a"]
    assert _NOTE + "their token counter has been loading for 0s" in row["b"]
    assert _MEMORY in row["c"] and _TRANSCRIPT in row["c"] and _NOTE not in row["c"]
    assert row["loads"] == ["o200k_base"]


def test_a_load_that_ends_in_a_base_exception_is_remembered_as_failed(tmp_path):
    world = _world(tmp_path)

    row = _row(world, """
        now = set_clock()

        class PanicException(BaseException):  # how a panic in a Rust extension arrives
            pass

        def panics():
            raise PanicException("called `Option::unwrap()` on a `None` value")

        o200k_constructor(panics)
        a = server.recall_search("amber lattice")
        now[0] += 10
        b = server.recall_search("amber lattice")
        loads = handmade_counter()
        now[0] += server.SOURCE_COUNTER_RETRY_S
        c = server.recall_search("amber lattice")
        out(a=a, b=b, c=c, loads=loads)
    """)

    assert _TRANSCRIPT in row["a"] and _TRANSCRIPT in row["b"]
    assert (_NOTE + "their token counter load failed 0s ago, next try in 600s: PanicException; "
            "recall will try again by itself, no command needed.]") in row["a"]
    assert _NOTE + "their token counter load failed 10s ago, next try in 590s: PanicException; " in row["b"]
    assert "unwrap" not in row["a"]
    assert _MEMORY in row["c"] and _NOTE not in row["c"]
    assert row["loads"] == ["o200k_base"]


def test_a_loader_thread_that_cannot_start_is_a_failure_and_the_search_stands(tmp_path):
    world = _world(tmp_path)

    row = _row(world, """
        import threading
        now = set_clock()
        real_start = threading.Thread.start

        def start(self):
            if self.name == "synapt-source-counter":
                raise RuntimeError("can't start new thread")
            return real_start(self)

        threading.Thread.start = start
        a = server.recall_search("amber lattice")
        now[0] += 10
        b = server.recall_search("amber lattice")
        threading.Thread.start = real_start
        loads = handmade_counter()
        now[0] += server.SOURCE_COUNTER_RETRY_S
        c = server.recall_search("amber lattice")
        out(a=a, b=b, c=c, loads=loads)
    """)

    assert _TRANSCRIPT in row["a"] and _TRANSCRIPT in row["b"]
    assert (_NOTE + "their token counter load failed 0s ago, next try in 600s: its loading thread could not "
            "start; recall will try again by itself, no command needed.]") in row["a"]
    assert _NOTE + "their token counter load failed 10s ago, next try in 590s: its loading thread could " in row["b"]
    assert "can't start new thread" not in row["a"]
    assert _MEMORY in row["c"] and _NOTE not in row["c"]
    assert row["loads"] == ["o200k_base"]


def test_a_memory_file_that_quotes_a_special_token_is_counted_as_text(tmp_path):
    world = _world(tmp_path, memory="# Decision\n\nThe amber lattice preserves the deployment boundary; "
                                    "the model stops at <|endoftext|>.\n")

    row = _row(world, """
        handmade_counter()
        out(a=server.recall_search("amber lattice"))
    """)

    assert _MEMORY in row["a"] and "<|endoftext|>" in row["a"]
    assert _NOTE not in row["a"]


def test_a_working_counter_still_cuts_the_source_part_and_shows_no_line(tmp_path):
    world = _world(tmp_path, memory="# Decision\n\nThe amber lattice preserves the deployment boundary.\n\n"
                                    + "Each panel keeps its own frame. " * 40)

    row = _row(world, """
        loads = handmade_counter()
        out(a=server.recall_search("amber lattice"), loads=loads)
    """)

    assert _MEMORY in row["a"] and _TRANSCRIPT in row["a"]
    assert _NOTE not in row["a"]
    assert row["loads"] == ["o200k_base"]
    # One token per byte here, so the source share (500) holds at most 500 bytes of the 1,300-byte file.
    assert row["a"].count("Each panel keeps its own frame.") < 20


def test_no_memory_folder_tries_no_load_and_shows_no_line(tmp_path):
    world = _world(tmp_path, memory=None)

    row = _row(world, """
        loads = handmade_counter()
        out(a=server.recall_search("amber lattice"), loads=loads)
    """)

    assert _TRANSCRIPT in row["a"]
    assert _NOTE not in row["a"]
    assert row["loads"] == []


def test_the_mcp_tool_call_returns_the_answer_not_an_error(tmp_path):
    world = _world(tmp_path)

    row = _row(world, """
        import asyncio
        from mcp.server.fastmcp import FastMCP
        mcp = FastMCP("row")
        server.register_tools(mcp)
        out(a=repr(asyncio.run(mcp.call_tool("recall_search", {"query": "amber lattice"}))))
    """, hide=True)

    assert _TRANSCRIPT in row["a"]
    assert "token counter is not installed" in row["a"]


def test_recall_code_on_one_repository_keeps_its_code_part(tmp_path):
    # The code part is whole or lost with the memory search, so its header stands for its hits; whether a symbol
    # is found depends on the parser pack's grammars, which this row does not need.
    world = _world(tmp_path)
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "lattice.py").write_text(
        "def amber_lattice_boundary():\n    return 'boundary'\n", encoding="utf-8"
    )

    row = _row(world, f"""
        out(a=server.recall_code("amber lattice", repo_root={str(repo)!r}))
    """, hide=True)

    assert "Code search failed" not in row["a"]
    assert 'Code hits for "amber lattice" in repo' in row["a"]
    assert _TRANSCRIPT in row["a"]
    assert "token counter is not installed" in row["a"]


def test_the_left_out_share_goes_back_to_the_transcript_results(tmp_path):
    world = _world(tmp_path)

    row = _row(world, """
        from synapt.recall.source_index import _clear_source_search_providers
        index_class = type(server._get_index())  # a search may load a fresh index object
        budgets = []
        real_lookup = index_class.lookup

        def lookup(self, *args, **kwargs):
            budgets.append(kwargs["max_tokens"])
            return real_lookup(self, *args, **kwargs)

        index_class.lookup = lookup
        b = server.recall_search("amber lattice")
        server._sync_claude_memory_source_on_startup()
        a = server.recall_search("amber lattice")
        _clear_source_search_providers()
        c = server.recall_search("amber lattice")
        out(a=a, b=b, c=c, budgets=budgets)
    """, hide=True, take_in=False)

    # The transcript search gets the budget a search with no source gets.
    assert len(row["budgets"]) == 3 and len(set(row["budgets"])) == 1, row["budgets"]
    without_source = _without_freshness(row["b"])
    assert _without_freshness(row["c"]) == without_source  # two searches with no source agree
    left_out = _without_freshness(row["a"])
    note = next(line for line in left_out.splitlines() if line.startswith(_NOTE))
    assert left_out.replace("\n\n" + note, "") == without_source

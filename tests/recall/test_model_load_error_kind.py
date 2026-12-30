"""A failed embedding-model load names the kind of its error, never its text.

A user behind a company proxy sets HTTPS_PROXY to an address that holds a name and a password. When that address
cannot be parsed (a '#', '/' or '?' in the password, a bad port, a ':' where the '@' belongs), requests and urllib3
put it into the error's text whole, and recall kept that text: in the log of every search, in the error a second
search raised within the retry time, and in the embed child's reply. Now the load is remembered by its error's
class name, with one fixed sentence on what to check, and a search's own "Search failed" line shows the text only of
errors that cannot hold an address.

Each search row runs as its own process on a made-up store (one transcript, built for real, with made-up vectors so
that a search embeds its query). Most rows put a stand-in for sentence-transformers in place, whose load raises an
error holding the proxy address as requests does; the first row loads the real library and needs no network: the
address is refused before any connection is tried.
"""

from __future__ import annotations

import io
import json
import logging
import os
import socket
import subprocess
import sys
import textwrap
import traceback
from pathlib import Path
from types import SimpleNamespace

import pytest

from synapt.recall import embeddings as emb
from synapt.recall import reranker

ROW_TIMEOUT_S = 180

# Made-up password halves, built from parts so that no scanner takes an address below for a real one.
_LEFT, _RIGHT = "wvmleft" + "4Q", "Zt9" + "pwright"

_SHAPES = {
    "plain": "user:{left}{right}@127.0.0.1:{port}",
    "hash": "user:{left}#{right}@127.0.0.1:{port}",
    "slash": "user:{left}/{right}@127.0.0.1:{port}",
    "question": "user:{left}?{right}@127.0.0.1:{port}",
    "bad-port": "user:{left}{right}@127.0.0.1:99999",
    "no-at": "user:{left}{right}:127.0.0.1:{port}",  # the '@' forgotten
}

_PRELUDE = textwrap.dedent(
    """
    import contextlib, importlib.machinery, io, json, logging, os, sys, types
    log = io.StringIO()
    _handler = logging.StreamHandler(log)
    _handler.setFormatter(logging.Formatter("%(levelname)s %(name)s %(message)s"))
    logging.getLogger().addHandler(_handler)
    logging.getLogger().setLevel(logging.DEBUG)

    def stand_in():
        # A sentence_transformers whose model load fails as urllib3 does on an address it cannot parse.
        class SentenceTransformer:
            def __init__(self, name, device=None):
                raise ValueError("Failed to parse: " + os.environ["HTTPS_PROXY"])
        module = types.ModuleType("sentence_transformers")
        module.__spec__ = importlib.machinery.ModuleSpec("sentence_transformers", None)
        module.SentenceTransformer = module.CrossEncoder = SentenceTransformer
        sys.modules["sentence_transformers"] = module

    def cli_search(query):
        from synapt.recall import cli
        sys.argv = ["recall", "search", query]
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            try:
                cli.main()
            except SystemExit:
                pass
        return printed.getvalue()

    def out(**fields):
        print("ROW " + json.dumps(dict(fields, log=log.getvalue())))
    """
)

_VECTORS = textwrap.dedent(
    """
    import sys
    from pathlib import Path
    from synapt.recall.core import project_index_dir
    from synapt.recall.storage import EMBEDDING_DIM, RecallDB
    db = RecallDB(project_index_dir(Path(sys.argv[1])) / "recall.db")
    rows = [r[0] for r in db._conn.execute("SELECT rowid FROM chunks")]
    db.save_embeddings({r: [0.01 * (k % 7 + 1)] * EMBEDDING_DIM for k, r in enumerate(rows)})
    db.close()
    """
)


def _closed_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def _address(shape: str) -> str:
    return "http://" + _SHAPES[shape].format(left=_LEFT, right=_RIGHT, port=_closed_port())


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


def _world(root: Path) -> dict:
    """A store with one transcript, built for real and offline, then given made-up vectors; and the row environment.

    The environment holds nothing of the test's own but PATH and the like: no HF_HUB_OFFLINE and an empty model
    cache, so a load goes where a user's first load goes.
    """
    from synapt.recall.core import project_slug

    proj = root / "proj"
    proj.mkdir(parents=True)
    home = root / "home"
    folder = home / ".claude" / "projects" / project_slug(proj)
    folder.mkdir(parents=True)
    (folder / "s1.jsonl").write_text("\n".join(json.dumps(x) for x in _turns(proj)) + "\n", encoding="utf-8")
    env = {
        key: value for key, value in os.environ.items()
        if key in ("PATH", "PYTHONPATH", "SYSTEMROOT", "LANG", "LC_ALL", "TMPDIR", "TEMP", "TMP")
    }
    env.update(HOME=str(home), USERPROFILE=str(home), GRIPSPACE_ROOT=str(proj), HF_HOME=str(root / "hf"),
               PYTHONDONTWRITEBYTECODE="1")
    offline = dict(env, HF_HUB_OFFLINE="1")  # the build never reaches out, whatever is installed
    for argv in (["-m", "synapt.recall.cli", "build"], ["-c", _VECTORS, str(proj)]):
        done = subprocess.run([sys.executable, *argv], cwd=proj, env=offline, capture_output=True, text=True,
                              timeout=ROW_TIMEOUT_S)
        assert done.returncode == 0, _seen(done.stdout + done.stderr)
    # A search would take the transcript in again as the live session, under new chunks with no vectors.
    (folder / "s1.jsonl").unlink()
    return {"proj": proj, "env": env}


def _seen(text: str) -> str:
    """``text`` with both password halves replaced, so that a failing row prints nothing of the password."""
    return text.replace(_LEFT, "<planted-left>").replace(_RIGHT, "<planted-right>")


def _row(world: dict, code: str, *, shape: str, **extra_env: str) -> dict:
    """Run one row as its own process behind an address of ``shape``; its stdout and stderr come back under "output".

    The address is made here and never passed on as an argument: pytest prints the arguments of each function in a
    failing traceback. Everything the process wrote goes through _seen before a line of it is read.
    """
    proxy = _address(shape)
    env = dict(world["env"], HTTPS_PROXY=proxy, https_proxy=proxy, NO_PROXY="", no_proxy="", **extra_env)
    done = subprocess.run(
        [sys.executable, "-c", _PRELUDE + textwrap.dedent(code)],
        cwd=world["proj"], env=env, capture_output=True, text=True, timeout=ROW_TIMEOUT_S,
    )
    stdout, output = _seen(done.stdout), _seen(done.stdout + done.stderr)
    rows = [line[4:] for line in stdout.splitlines() if line.startswith("ROW ")]
    assert done.returncode == 0 and rows, output
    return dict(json.loads(rows[-1]), output=output)


def _assert_no_password(row: dict, *wheres: str) -> None:
    for where in wheres:
        assert "<planted" not in row[where], where


def _outcome(call) -> dict | None:
    """Call ``call``; None when nothing is raised, else the error's kind, text and printed traceback through _seen.

    Nothing gets past this to pytest, which would print a library error's text.
    """
    try:
        call()
    except BaseException as error:  # noqa: BLE001 - every error is read here, not printed by pytest
        return {"kind": type(error).__name__, "text": _seen(str(error)),
                "printed": _seen("".join(traceback.format_exception(error)))}
    return None


@pytest.fixture
def synapt_log():
    """The text the "synapt" loggers write, through _seen, and nothing of it for pytest to capture.

    A filter on each synapt logger keeps the record's text here and stops the record there, before any handler: so
    a failing row prints no "Captured log" of it, wherever pytest puts its own handlers (on the root logger, or, as
    seen here, on a logger itself).
    """
    for name in ("synapt", "synapt.recall", "synapt.recall.embeddings", "synapt.recall.core", "synapt.recall.server"):
        logging.getLogger(name)
    loggers = [logger for name, logger in logging.Logger.manager.loggerDict.items()
               if (name == "synapt" or name.startswith("synapt.")) and isinstance(logger, logging.Logger)]
    lines: list[str] = []
    formatter = logging.Formatter("%(levelname)s %(name)s %(message)s")

    def keep(record: logging.LogRecord) -> bool:
        lines.append(_seen(formatter.format(record)))
        return False

    saved = [(logger, logger.level) for logger in loggers]
    for logger in loggers:
        logger.addFilter(keep)
        logger.setLevel(logging.DEBUG)
    try:
        yield lambda: "\n".join(lines)
    finally:
        for logger, level in saved:
            logger.removeFilter(keep)
            logger.setLevel(level)


_TRANSCRIPT = "transcript answer"
_SEARCH_TWICE = textwrap.dedent("""
    from synapt.recall import server
    a = server.recall_search("amber lattice")
    b = server.recall_search("amber lattice")
    out(a=a, b=b)
""")


@pytest.mark.parametrize("mode", ["embed-child", "in-process"])
def test_a_real_failed_load_behind_a_proxy_shows_no_password(tmp_path, mode):
    # Real defaults: the real library, an empty cache, nothing set but HTTPS_PROXY. The server embeds through a
    # child whose stderr goes nowhere; the command line loads in its own process, where sentence-transformers logs a
    # line of its own holding the address, so there only recall's own log is checked.
    pytest.importorskip("sentence_transformers", reason="this row loads the real library")
    world = _world(tmp_path)
    code = ("from synapt.recall.embeddings import use_child_embedder\nuse_child_embedder(True)\n"
            if mode == "embed-child" else "") + _SEARCH_TWICE

    row = _row(world, code, shape="hash")

    assert _TRANSCRIPT in row["a"] and _TRANSCRIPT in row["b"]
    if mode == "embed-child":
        _assert_no_password(row, "a", "b", "log", "output")
    else:
        row["log"] = "\n".join(line for line in row["log"].splitlines()
                               if line.split(" ")[1:2] and line.split(" ")[1].startswith("synapt"))
        assert "did not load (" in row["log"]
        _assert_no_password(row, "a", "b", "log")


@pytest.mark.parametrize("shape", list(_SHAPES))
def test_a_failed_load_holding_the_address_shows_no_password(tmp_path, shape):
    world = _world(tmp_path)

    row = _row(world, "stand_in()\n" + _SEARCH_TWICE, shape=shape, SYNAPT_EMBED_DEVICE="cpu")

    assert _TRANSCRIPT in row["a"] and _TRANSCRIPT in row["b"]
    _assert_no_password(row, "a", "b", "log", "output")


def test_the_command_line_shows_no_password(tmp_path):
    world = _world(tmp_path)

    row = _row(world, """
        stand_in()
        out(a=cli_search("amber lattice"))
    """, shape="hash", SYNAPT_EMBED_DEVICE="cpu")

    assert _TRANSCRIPT in row["a"]
    _assert_no_password(row, "a", "log", "output")


def test_the_log_names_the_kind_and_the_time_to_the_next_try(tmp_path):
    world = _world(tmp_path)

    row = _row(world, "stand_in()\n" + _SEARCH_TWICE, shape="hash", SYNAPT_EMBED_DEVICE="cpu")

    assert ("embedding model all-MiniLM-L6-v2 did not load (ValueError); semantic search is off for 600s, keyword "
            "search continues. " + emb._LOAD_HINT) in row["log"]
    # the second search, inside the retry time, says how long is left
    assert ("model load failed 0s ago, next try in 600s: ValueError. " + emb._LOAD_HINT) in row["log"]


def test_a_search_whose_reranker_does_not_load_shows_no_password(tmp_path):
    world = _world(tmp_path)

    row = _row(world, "stand_in()\n" + _SEARCH_TWICE, shape="hash", SYNAPT_EMBED_DEVICE="cpu", SYNAPT_RERANKER="true")

    assert _TRANSCRIPT in row["a"] and _TRANSCRIPT in row["b"]
    assert "Failed to load cross-encoder" in row["log"], "the search never came to the reranker"
    _assert_no_password(row, "a", "b", "log", "output")


def test_a_reranker_that_does_not_load_logs_the_kind_and_keeps_the_order(monkeypatch, synapt_log):
    address = _address("hash")

    class _FakeCrossEncoder:
        def __init__(self, name, **kwargs):
            raise OSError("Failed to parse: " + address)

    module = type(sys)("sentence_transformers")
    module.CrossEncoder = _FakeCrossEncoder
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)
    monkeypatch.setattr(emb, "_cached_repo", lambda name: None)
    monkeypatch.setattr(reranker, "_reranker_cache", {})
    candidates = [(2, 0.9), (0, 0.8), (1, 0.7)]
    got: list = []

    failed = _outcome(lambda: got.append(
        reranker.rerank("amber", candidates, [SimpleNamespace(text=t) for t in "abc"], "made-up/reranker")))

    assert failed is None, failed
    assert got == [candidates]
    log = synapt_log()
    assert ("Failed to load cross-encoder made-up/reranker (OSError); the results keep their order. "
            + emb._LOAD_HINT) in log
    assert "<planted" not in log


class _Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def _raising_model(monkeypatch, shape: str) -> None:
    address = _address(shape)

    class _FakeST:
        def __init__(self, name, device=None):
            raise ValueError("Failed to parse: " + address)

    module = type(sys)("sentence_transformers")
    module.SentenceTransformer = _FakeST
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)


def test_a_call_inside_the_retry_time_raises_no_address(monkeypatch, tmp_path, synapt_log):
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    monkeypatch.delenv("RECALL_EMBED_RETRY_S", raising=False)
    clock = _Clock()
    monkeypatch.setattr(emb, "_clock", clock)
    _raising_model(monkeypatch, "hash")
    p = emb.LocalEmbeddings(device="cpu")

    first = _outcome(lambda: p.embed(["a"]))
    clock.now += 42
    second = _outcome(lambda: p.embed(["a"]))

    assert first is not None and second is not None, "a failed load raised nothing"
    assert first["kind"] == second["kind"] == "EmbeddingUnavailable"
    assert second["text"] == "model load failed 42s ago, next try in 558s: ValueError. " + emb._LOAD_HINT
    for failed in (first, second):
        # nor does a traceback printed further out, which would show a chain to the library's error
        assert "<planted" not in failed["text"] and "<planted" not in failed["printed"]
    assert "<planted" not in synapt_log()


def test_a_bad_retry_setting_brings_no_address_along(monkeypatch, tmp_path, synapt_log):
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    monkeypatch.setenv("RECALL_EMBED_RETRY_S", "soon")
    _raising_model(monkeypatch, "hash")

    failed = _outcome(lambda: emb.LocalEmbeddings(device="cpu").embed(["a"]))

    assert failed is not None, "a failed load raised nothing"
    # A ValueError still, marked as recall's own refusal so the tool door shows it whole.
    assert failed["kind"] == "ShownValueError" and "soon" in failed["text"]
    assert "<planted" not in failed["text"] and "<planted" not in failed["printed"]
    assert "<planted" not in synapt_log()


def test_a_missing_part_of_the_library_says_to_reinstall_it(monkeypatch, tmp_path, synapt_log):
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)  # import raises ImportError
    failed = _outcome(lambda: emb.LocalEmbeddings(device="cpu").embed(["a"]))
    assert failed is not None, "a failed import raised nothing"
    assert failed["kind"] == "EmbeddingUnavailable"
    assert failed["text"].endswith(": ModuleNotFoundError. " + emb._IMPORT_HINT)


_CHILD = textwrap.dedent(
    """
    import os, sys, types
    class _FakeST:
        def __init__(self, name, device=None):
            raise ValueError("Failed to parse: " + os.environ["HTTPS_PROXY"])
    m = types.ModuleType("sentence_transformers")
    m.SentenceTransformer = _FakeST
    sys.modules["sentence_transformers"] = m
    from synapt.recall import embed_child
    sys.exit(embed_child.main())
    """
)


def test_the_embed_child_replies_with_no_address(monkeypatch, tmp_path, synapt_log):
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    monkeypatch.delenv("RECALL_EMBED_RETRY_S", raising=False)
    monkeypatch.setenv("HTTPS_PROXY", _address("hash"))
    p = emb.ChildEmbeddings(cmd=[sys.executable, "-c", _CHILD], timeout=60)
    try:
        first = _outcome(lambda: p.embed(["a"]))
        second = _outcome(lambda: p.embed(["a"]))
    finally:
        p._stop()
    assert first is not None and second is not None, "the child's failed load raised nothing"
    for failed in (first, second):
        assert "ValueError" in failed["text"] and "next try in" in failed["text"]
        assert "<planted" not in failed["text"] and "<planted" not in failed["printed"]
    assert "<planted" not in synapt_log()


def test_a_cached_copy_that_does_not_load_logs_the_kind_only(monkeypatch, synapt_log):
    address = _address("hash")
    calls = []

    class _Model:
        def __init__(self, name, local_files_only=False, **kwargs):
            calls.append(local_files_only)
            if local_files_only:
                raise OSError("Failed to parse: " + address)

    monkeypatch.setattr(emb, "_cached_repo", lambda name: "made-up/model")

    failed = _outcome(lambda: emb._load_cached_first(_Model, "made-up/model"))

    assert failed is None, failed
    assert calls == [True, False]
    log = synapt_log()
    assert "cached copy of made-up/model did not load (OSError); loading from the hub" in log
    assert "<planted" not in log


_LOOKUP_RAISES = """
    from synapt.recall import core, server
    def lookup(self, *args, **kwargs):
        raise {error}
    core.TranscriptIndex.lookup = lookup
    out(a=server.recall_search("amber lattice"), q=server.recall_quick("amber lattice"))
"""


def test_search_failed_shows_the_kind_of_an_error_that_can_hold_an_address(tmp_path):
    world = _world(tmp_path)

    row = _row(world, _LOOKUP_RAISES.format(error='ValueError("Failed to parse: " + os.environ["HTTPS_PROXY"])'),
               shape="hash")

    kind = "Search failed: ValueError (its text is left out, as it can hold a network address)"
    assert kind in row["a"] and kind in row["q"]
    _assert_no_password(row, "a", "q", "log", "output")


def test_search_failed_keeps_the_text_of_a_store_fault(tmp_path):
    world = _world(tmp_path)

    row = _row(world, _LOOKUP_RAISES.format(error='core.sqlite3.DatabaseError("database disk image is malformed")'),
               shape="plain")

    assert "Search failed: database disk image is malformed" in row["a"]
    assert "Search failed: database disk image is malformed" in row["q"]


def test_memory_search_failed_in_recall_code_shows_the_kind_only(tmp_path, monkeypatch, synapt_log):
    pytest.importorskip("tree_sitter", reason="recall_code indexes the members with tree-sitter")
    from synapt.recall import server

    monkeypatch.setenv("SYNAPT_RECALL_ROOT", str(tmp_path / "isolated-recall-root"))
    (tmp_path / "isolated-recall-root").mkdir()
    root = tmp_path / "gripspace"
    (root / "runner" / ".git").mkdir(parents=True)
    (root / "runner" / "cost.py").write_text("def generation_cost_surface():\n    return 1\n")
    manifest = root / ".gitgrip" / "spaces" / "main" / "gripspace.yml"
    manifest.parent.mkdir(parents=True)
    manifest.write_text("version: 2\nrepos:\n  runner:\n    url: https://example.invalid/runner.git\n"
                        "    path: ./runner\n    default_branch: main\nsettings:\n  default_branch: main\n")
    address = _address("hash")

    def recall_search(*args, **kwargs):
        raise ValueError("Failed to parse: " + address)

    monkeypatch.setattr(server, "recall_search", recall_search)

    answer = []
    failed = _outcome(lambda: answer.append(_seen(server.recall_code("generation_cost_surface", repo_root=str(root)))))

    assert failed is None, failed
    assert "Memory search failed: ValueError (its text is left out, as it can hold a network address)" in answer[0]
    assert "<planted" not in answer[0] and "<planted" not in synapt_log()

"""A failed model call, model download, embedding build or index load shows its error's kind, never its text.

A library that cannot parse a proxy address (a '#', '/' or '?' in the password, or a ':' typed where the '@' belongs)
puts the address into its error, password and all, and recall wrote that text into its log, onto the screen, into
the recall_consolidate answer and into the next prompt it sent the model. Each row takes the error from httpx's own
parse of a made-up address on 127.0.0.1 (or, where noted, plants one) and looks for either half of the password in
what a person or the model reads. The address is made inside each row and never passed as an argument: pytest prints
a failing row's arguments, and every text is masked before a row reads it.
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import functools
import io
import json
import logging
import os
import socket
import sqlite3
import subprocess
import sys
import traceback
import types
from pathlib import Path

import pytest

import synapt.recall.consolidate as cons
from synapt._models import llamacpp_client
from synapt._models._utils import (
    MODEL_BACKEND_HINT,
    MODEL_FETCH_HINT,
    STORE_HINT,
    KindOnlyError,
    error_kind_line,
    sqlite_error_text,
)
from synapt.recall import cli, server

ROW_TIMEOUT_S = 240
SRC = Path(llamacpp_client.__file__).resolve().parents[1]

# Made-up password halves, built from parts so that no scanner takes an address below for a real one.
_LEFT, _RIGHT = "qbnleft" + "7R", "Hx4" + "kdright"

# The shapes httpx refuses to parse; a plain password or a bad port it parses, and those leave nothing to read.
_SHAPES = {
    "hash": "user:{left}#{right}@127.0.0.1:{port}",
    "slash": "user:{left}/{right}@127.0.0.1:{port}",
    "question": "user:{left}?{right}@127.0.0.1:{port}",
    "no-at": "user:{left}{right}:127.0.0.1:{port}",  # the '@' forgotten
}


def _closed_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def _address(shape: str) -> str:
    return "http://" + _SHAPES[shape].format(left=_LEFT, right=_RIGHT, port=_closed_port())


def _seen(text: str) -> str:
    """``text`` with both password halves replaced, so that a failing row prints nothing of the password."""
    return text.replace(_LEFT, "<planted-left>").replace(_RIGHT, "<planted-right>")


def _parse_error(shape: str) -> Exception:
    """The error httpx raises for the shape's address, as a library raises it on a person's machine."""
    httpx = pytest.importorskip("httpx")
    try:
        httpx.Client(proxy=_address(shape))
    except Exception as exc:  # noqa: BLE001 - whatever the parse raises is the row's error
        return exc
    pytest.skip("this httpx parses the address")


def _outcome(call) -> dict:
    """Call ``call``: what it returned, or the error's kind, text and printed traceback, all through _seen.

    Nothing gets past this to pytest, which would print a library error's text.
    """
    try:
        return {"value": _seen(str(call()))}
    except BaseException as error:  # noqa: BLE001 - every error is read here, not printed by pytest
        return {"kind": type(error).__name__, "text": _seen(str(error)),
                "printed": _seen("".join(traceback.format_exception(error)))}


@pytest.fixture
def synapt_log():
    """The text the "synapt" loggers write, and asyncio's (which logs a failed task with its traceback), through
    _seen, and nothing of it for pytest to capture."""
    for name in ("synapt", "synapt.recall", "synapt.recall.core", "synapt.recall.server", "synapt.recall.embeddings",
                 "synapt.recall.consolidate", "synapt._models.llamacpp_client"):
        logging.getLogger(name)
    loggers = [logger for name, logger in logging.Logger.manager.loggerDict.items()
               if (name == "synapt" or name.startswith("synapt.")) and isinstance(logger, logging.Logger)]
    loggers.append(logging.getLogger("asyncio"))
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


def _shown(outcome: dict) -> str:
    """What a person or the model reads of a call: its value, or through MCP a raised error's text."""
    return outcome.get("value", outcome.get("text", ""))


def _no_password(*texts: str) -> None:
    for text in texts:
        assert "<planted" not in text, text


# --- consolidate: the answer, the screen, the log, the next prompt ---------------------------------------------------

class _RaisingClient:
    def __init__(self, shape):
        self.shape = shape

    def chat(self, **kwargs):
        raise _parse_error(self.shape)


def _journal(path: Path) -> None:
    lines = []
    for i in range(4):
        lines.append(json.dumps({
            "timestamp": "2026-03-01T00:%02d:00+00:00" % i, "session_id": "auth-%d" % i, "branch": "main",
            "focus": "auth token refresh bug in login service, attempt %d" % i,
            "done": ["added lock around token refresh in login service"],
            "decisions": ["use a lock for the token refresh"], "next_steps": ["test the token refresh"],
            "files_modified": [], "git_log": [], "auto": False, "enriched": True,
        }))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


@pytest.fixture
def project(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    proj = tmp_path / "proj"
    proj.mkdir()
    monkeypatch.chdir(proj)
    journal = tmp_path / "journal.jsonl"
    _journal(journal)
    monkeypatch.setattr(cons, "consolidate", functools.partial(
        cons.consolidate, explicit_journal_path=journal, explicit_knowledge_path=tmp_path / "knowledge.jsonl"))
    return tmp_path


@pytest.mark.parametrize("shape", list(_SHAPES))
def test_the_consolidate_answer_holds_no_password(project, monkeypatch, synapt_log, shape):
    monkeypatch.setattr(cons, "_get_consolidation_client", lambda *a, **k: _RaisingClient(shape))
    kind = type(_parse_error(shape)).__name__
    answer = _outcome(lambda: server.recall_consolidate(force=True, model="m-test"))
    _no_password(json.dumps(answer), synapt_log())
    assert answer["value"].startswith("Consolidation refused: no model backend could run"), answer
    assert f"_RaisingClient: {kind}: {MODEL_BACKEND_HINT}" in answer["value"], answer


@pytest.mark.parametrize("shape", list(_SHAPES))
def test_the_consolidate_screen_and_log_hold_no_password(project, monkeypatch, capsys, synapt_log, shape):
    monkeypatch.setattr(cons, "_get_consolidation_client", lambda *a, **k: _RaisingClient(shape))
    kind = type(_parse_error(shape)).__name__
    args = argparse.Namespace(show=False, model="m-test", dry_run=False, force=True, min_entries=3, adapter_path="")
    with pytest.raises(SystemExit):
        cli.cmd_consolidate(args)
    out, err = capsys.readouterr()
    screen, log = _seen(out + err), synapt_log()
    _no_password(screen, log)
    assert "[consolidate] refused: no model backend could run" in screen, screen
    assert f"Inference failed for cluster: {kind}: {MODEL_BACKEND_HINT}" in log, log
    assert "not read" in log, log  # the failed-groups line, which carries the same words


def test_the_next_prompt_to_the_model_holds_no_password(synapt_log):
    prompts = []
    error = _parse_error("hash")
    kind = type(error).__name__

    def infer(request):
        prompts.append(_seen(request["prompt"]))
        raise error

    items = [{"action": "create", "content": f"the amber lattice keeps its boundary, note {i}"} for i in range(2)]
    kept = _outcome(lambda: cons._rejoin_create_actions(items, "c1", infer))
    log = synapt_log()
    _no_password(*prompts, json.dumps(kept), log)
    assert len(prompts) == 2, prompts
    assert f"exception: {kind}: {MODEL_BACKEND_HINT}" in prompts[1], prompts[1]
    assert "B4_COMPOSE_FAIL_OPEN" in log and f"{kind}: {MODEL_BACKEND_HINT}" in log, log


# --- the llama.cpp model download ----------------------------------------------------------------------------------

def _child_env(tmp_path: Path, shape: str) -> dict:
    """The environment a person's own shell gives a child: HOME and USERPROFILE of its own, the proxy, no offline."""
    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    env = {key: value for key, value in os.environ.items()
           if key in ("PATH", "PYTHONPATH", "SYSTEMROOT", "LANG", "LC_ALL", "TMPDIR", "TEMP", "TMP")}
    proxy = _address(shape)
    env.update(HOME=str(home), USERPROFILE=str(home), HF_HOME=str(tmp_path / "hf"), PYTHONDONTWRITEBYTECODE="1",
               HTTPS_PROXY=proxy, https_proxy=proxy, HTTP_PROXY=proxy, http_proxy=proxy, NO_PROXY="", no_proxy="")
    return env


_CHILD_DOWNLOAD = """
import logging, traceback
logging.basicConfig(level=logging.DEBUG)
from synapt._models.llamacpp_client import _resolve_model_path
try:
    _resolve_model_path("made-up-owner/made-up-model-GGUF")
except Exception as exc:
    print("raised", type(exc).__name__)
    traceback.print_exc()
"""


@pytest.mark.parametrize("shape", list(_SHAPES))
def test_a_real_model_download_behind_a_proxy_shows_no_password(tmp_path, shape):
    pytest.importorskip("huggingface_hub")
    done = subprocess.run([sys.executable, "-c", _CHILD_DOWNLOAD], env=_child_env(tmp_path, shape), cwd=tmp_path,
                          capture_output=True, text=True, timeout=ROW_TIMEOUT_S, stdin=subprocess.DEVNULL)
    output = _seen(done.stdout + done.stderr)
    _no_password(output)
    assert "raised KindOnlyError" in output, output
    assert "Failed to download model made-up-owner/made-up-model-GGUF (" in output, output


@pytest.mark.parametrize("shape", list(_SHAPES))
def test_a_model_download_that_fails_shows_no_password(monkeypatch, synapt_log, shape):
    """Stand-in for the row above where huggingface_hub is missing: the hub's download raises the parse error."""
    error = _parse_error(shape)
    kind = type(error).__name__

    def hf_hub_download(**kwargs):
        raise error

    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(hf_hub_download=hf_hub_download))
    raised = _outcome(lambda: llamacpp_client._resolve_model_path("made-up-owner/made-up-model-GGUF"))
    log = synapt_log()
    _no_password(json.dumps(raised), log)
    assert raised.get("kind") == "KindOnlyError", raised
    assert raised["text"] == f"{kind}: {MODEL_FETCH_HINT}", raised
    assert f"({kind}: {MODEL_FETCH_HINT})" in log, log


# --- the embedding lines of a build ---------------------------------------------------------------------------------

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
    """A made-up project with one transcript; ``env`` holds HOME and USERPROFILE of its own and nothing of the test."""
    from synapt.recall.core import project_slug

    proj = root / "proj"
    proj.mkdir(parents=True)
    home = root / "home"
    folder = home / ".claude" / "projects" / project_slug(proj)
    folder.mkdir(parents=True)
    (folder / "s1.jsonl").write_text("\n".join(json.dumps(x) for x in _turns(proj)) + "\n", encoding="utf-8")
    env = {key: value for key, value in os.environ.items()
           if key in ("PATH", "PYTHONPATH", "SYSTEMROOT", "LANG", "LC_ALL", "TMPDIR", "TEMP", "TMP")}
    env.update(HOME=str(home), USERPROFILE=str(home), GRIPSPACE_ROOT=str(proj), HF_HOME=str(root / "hf"),
               PYTHONDONTWRITEBYTECODE="1")
    return {"proj": proj, "env": env}


@pytest.fixture
def built_index(tmp_path, monkeypatch):
    """A store built for real and offline, keyword-only, from the world's transcript."""
    world = _world(tmp_path)
    done = subprocess.run([sys.executable, "-m", "synapt.recall.cli", "build"], cwd=world["proj"],
                          env=dict(world["env"], HF_HUB_OFFLINE="1"), capture_output=True, text=True,
                          timeout=ROW_TIMEOUT_S, stdin=subprocess.DEVNULL)
    assert done.returncode == 0, done.stdout + done.stderr
    for key in ("HOME", "USERPROFILE", "GRIPSPACE_ROOT"):
        monkeypatch.setenv(key, world["env"][key])
    monkeypatch.chdir(world["proj"])
    index_dir = world["proj"] / ".synapt" / "recall" / "index"
    assert (index_dir / "recall.db").exists(), sorted(p.name for p in index_dir.iterdir())
    return index_dir


def test_embeddings_unavailable_shows_no_password(built_index, monkeypatch, synapt_log):
    from synapt.recall.core import TranscriptIndex

    error = _parse_error("hash")
    kind = type(error).__name__

    def load_or_build(self, cache_dir):
        raise error

    monkeypatch.setattr(TranscriptIndex, "_load_or_build_embeddings", load_or_build)
    index = TranscriptIndex.load(built_index, use_embeddings=True)
    reason, log = _seen(index._embedding_reason), synapt_log()
    _no_password(reason, log)
    assert index._embedding_status == "unavailable"
    assert reason == f"{kind}: {MODEL_FETCH_HINT}", reason
    assert f"Embeddings unavailable: {kind}: {MODEL_FETCH_HINT}" in log, log


class _RaisingProvider:
    def __init__(self, error):
        self.error = error

    def __getattr__(self, name):
        def call(*args, **kwargs):
            raise self.error
        return call


def test_a_background_embedding_build_that_fails_shows_no_password(built_index, synapt_log):
    from synapt.recall.core import EMBED_BUILD_HINT, TranscriptIndex

    index = TranscriptIndex.load(built_index, use_embeddings=False)
    error = _parse_error("hash")
    kind = type(error).__name__
    index._build_embeddings_background("made-up-hash", first=True, provider=_RaisingProvider(error))
    reason, log = _seen(index._embedding_reason), synapt_log()
    _no_password(reason, log)
    assert f"(the build failed: {kind}: {EMBED_BUILD_HINT})" in reason, reason
    assert f"Background embedding build failed: {kind}: {EMBED_BUILD_HINT}" in log, log


def test_a_background_embedding_build_on_a_full_disk_keeps_sqlites_words(built_index, synapt_log):
    """The build writes vectors into the store: SQLite's words say what to do (a stored text they quote is cut)."""
    from synapt.recall.core import EMBED_BUILD_HINT, TranscriptIndex

    index = TranscriptIndex.load(built_index, use_embeddings=False)
    error = sqlite3.OperationalError("database or disk is full")
    index._build_embeddings_background("made-up-hash", first=True, provider=_RaisingProvider(error))
    reason, log = index._embedding_reason, synapt_log()
    assert "(the build failed: database or disk is full)" in reason, reason
    assert "Background embedding build failed: database or disk is full" in log, log
    assert EMBED_BUILD_HINT not in reason + log, reason + log


def test_an_embedding_load_on_a_full_disk_keeps_sqlites_words(built_index, monkeypatch, synapt_log):
    from synapt.recall.core import TranscriptIndex

    def load_or_build(self, cache_dir):
        raise sqlite3.OperationalError("database or disk is full")

    monkeypatch.setattr(TranscriptIndex, "_load_or_build_embeddings", load_or_build)
    index = TranscriptIndex.load(built_index, use_embeddings=True)
    reason, log = index._embedding_reason, synapt_log()
    assert index._embedding_status == "unavailable"
    assert reason == "database or disk is full", reason
    assert "Embeddings unavailable: database or disk is full" in log, log


_REAL_BUILD_MARK = "[build] Embeddings:"
_THEIR_LINE = "Could not resolve the revision of "


@pytest.mark.parametrize("shape", list(_SHAPES))
def test_the_build_a_person_types_shows_no_password(tmp_path, shape):
    """Real defaults: `recall build` as typed, with no option of the test's own beside the proxy, on an empty cache."""
    pytest.importorskip("sentence_transformers")
    world = _world(tmp_path)
    proxy = _address(shape)
    env = dict(world["env"], HTTPS_PROXY=proxy, https_proxy=proxy, HTTP_PROXY=proxy, http_proxy=proxy,
               NO_PROXY="", no_proxy="")
    done = subprocess.run([sys.executable, "-m", "synapt.recall.cli", "build"], cwd=world["proj"], env=env,
                          capture_output=True, text=True, timeout=ROW_TIMEOUT_S, stdin=subprocess.DEVNULL)
    screen, log = _seen(done.stdout), _seen(done.stderr)
    # sentence-transformers logs this line itself, with the hub's error text in it; recall does not write it.
    ours = "\n".join(line for line in log.splitlines() if not line.startswith(_THEIR_LINE))
    _no_password(screen, ours)
    assert _REAL_BUILD_MARK in screen + log, screen + log
    assert "embedding model all-MiniLM-L6-v2 did not load (" in log, log  # the model load was tried and failed


# --- the index load's last branch ----------------------------------------------------------------------------------

@pytest.fixture
def store(tmp_path, monkeypatch):
    index = tmp_path / "proj" / ".synapt" / "recall" / "index"
    index.mkdir(parents=True)
    (index / "recall.db").write_bytes(b"")
    monkeypatch.setenv("GRIPSPACE_ROOT", str(tmp_path / "proj"))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path / "proj")
    monkeypatch.setattr(server, "_cached_index", None)

    def plant(error):
        def load(cls, directory, use_embeddings=False):
            raise error
        monkeypatch.setattr(server.TranscriptIndex, "load", classmethod(load))

    return plant


@pytest.mark.parametrize("shape", list(_SHAPES))
def test_an_index_load_that_fails_shows_no_password(store, synapt_log, shape):
    """Planted: no real index load was found that raises such an error, and this line showed any error's text."""
    error = _parse_error(shape)
    kind = type(error).__name__
    store(error)
    search = _outcome(lambda: server.recall_search("amber lattice"))
    quick = _outcome(lambda: server.recall_quick("amber lattice"))
    loaded = _outcome(lambda: server._get_index(use_embeddings=False))
    log = synapt_log()
    _no_password(json.dumps(search), json.dumps(quick), json.dumps(loaded), log)
    words = f"could not be read ({kind}: {STORE_HINT})"
    assert words in _shown(search) and words in _shown(quick), (search, quick)
    assert loaded.get("kind") == "RecallStoreUnavailable" and words in loaded["text"], loaded
    assert kind not in loaded["printed"].replace(f"{kind}: {STORE_HINT}", ""), loaded["printed"]
    assert "Index load failed: recall store" in log and words in log, log


def test_an_error_of_our_own_keeps_its_sentence(store, synapt_log):
    """recall's own error (a path and counts, no address) keeps its words, so the model is told what to do."""
    store(KindOnlyError("recall index pointer made-up/pointer could not be read (2 of 3 tries); search again in a "
                        "moment"))
    reply = _outcome(lambda: server.recall_search("amber lattice"))
    assert "search again in a moment" in _shown(reply), reply
    assert "search again in a moment" in synapt_log()


def test_a_full_disk_keeps_sqlites_words(store, synapt_log):
    """A sqlite3 error's words say what to do: shown whole and chained, as before, where it quotes no stored text."""
    store(sqlite3.OperationalError("database or disk is full"))
    search = _outcome(lambda: server.recall_search("amber lattice"))
    loaded = _outcome(lambda: server._get_index(use_embeddings=False))
    words = "could not be read (database or disk is full)"
    assert words in _shown(search), search
    assert loaded.get("kind") == "RecallStoreUnavailable" and words in loaded["text"], loaded
    assert "OperationalError: database or disk is full" in loaded["printed"], loaded["printed"]  # the chain
    assert "Index load failed:" in synapt_log() and "database or disk is full" in synapt_log()


def _undecodable_read() -> sqlite3.Error:
    """Python's own error for a stored text with a byte that is not UTF-8, made by SQLite from a real table.

    The stored text holds "busy" and a made-up address on 127.0.0.1, which the error quotes whole on Python 3.13 and
    3.14. Made here, not planted, so that a new wording in a later Python reaches the rows.
    """
    stored = f"busy http://user:{_LEFT}#{_RIGHT}@127.0.0.1:{_closed_port()} ".encode() + b"\xff"
    con = sqlite3.connect(":memory:")
    try:
        con.execute("CREATE TABLE chunks (content TEXT)")
        con.execute(f"INSERT INTO chunks VALUES (CAST(x'{stored.hex()}' AS TEXT))")
        con.execute("SELECT content FROM chunks").fetchall()
    except sqlite3.Error as error:
        return error
    finally:
        con.close()
    pytest.fail("this sqlite3 read the stored text without an error")


def test_a_stored_text_sqlite_cannot_decode_is_cut_before_the_quote(store, monkeypatch, synapt_log):
    """The error quotes the stored text whole; every place cuts it before the quote and keeps the column's name."""
    column = "Could not decode to UTF-8 column 'content'"
    error = _undecodable_read()
    assert _seen(sqlite_error_text(error)) == column and _seen(error_kind_line(error, STORE_HINT)) == column

    def load(cls, directory, use_embeddings=False):
        raise _undecodable_read()

    monkeypatch.setattr(server.TranscriptIndex, "load", classmethod(load))
    search = _outcome(lambda: server.recall_search("amber lattice"))
    loaded = _outcome(lambda: server._get_index(use_embeddings=False))
    unavailable = _outcome(lambda: server._failure_text(server._store_unavailable(Path("made-up/index"), error)))
    failure = _outcome(lambda: server._failure_text(error))
    log = synapt_log()
    texts = (json.dumps(search), json.dumps(loaded), json.dumps(unavailable), json.dumps(failure), log)
    _no_password(*texts)
    for text in texts:
        assert "busy" not in text, text
    words = f"could not be read ({column})"
    assert words in _shown(search) and "is locked" not in _shown(search), search
    assert loaded.get("kind") == "RecallStoreUnavailable" and words in loaded["text"], loaded
    assert "OperationalError" not in loaded["printed"], loaded["printed"]  # neither chained nor left as its context
    assert words in unavailable["value"] and failure["value"] == column, (unavailable, failure)
    assert "Index load failed:" in log and column in log, log


def test_a_stored_text_the_load_reads_is_cut_before_the_quote_and_never_called_a_lock(built_index, monkeypatch,
                                                                                    synapt_log):
    """A real store whose session id holds a byte that is not UTF-8, "locked" and a made-up address: the load's
    header read raises the error, and the load raises it on as it is, not as a lock that is not there."""
    column = "Could not decode to UTF-8 column 'session_id'"
    stored = f"locked http://user:{_LEFT}#{_RIGHT}@127.0.0.1:{_closed_port()} ".encode() + b"\xff"
    con = sqlite3.connect(built_index / "recall.db")
    try:
        with con:
            assert con.execute(f"UPDATE chunks SET session_id = CAST(x'{stored.hex()}' AS TEXT)").rowcount > 0
    finally:
        con.close()
    monkeypatch.setattr(server, "_cached_index", None)
    search = _outcome(lambda: server.recall_search("amber lattice"))
    loaded = _outcome(lambda: server._get_index(use_embeddings=False))
    log = synapt_log()
    texts = (json.dumps(search), json.dumps(loaded), log)
    _no_password(*texts)
    for text in texts:
        assert "locked" not in text, text
    words = f"could not be read ({column})"
    assert words in _shown(search), search
    assert loaded.get("kind") == "RecallStoreUnavailable" and words in loaded["text"], loaded
    assert "OperationalError" not in loaded["printed"], loaded["printed"]  # neither chained nor left as its context
    assert "Index load failed:" in log and column in log, log


def test_a_quick_lookup_that_fails_after_its_budget_logs_no_password(store, monkeypatch, synapt_log):
    """The line for a lookup that failed after its caller left hands the error over for a traceback; on an index
    load that error is the store reply, so the traceback holds its words and nothing chained to it."""
    import asyncio
    import time

    error = _parse_error("hash")
    kind = type(error).__name__

    def load(cls, directory, use_embeddings=False):
        time.sleep(0.4)
        raise error

    monkeypatch.setattr(server.TranscriptIndex, "load", classmethod(load))
    monkeypatch.setenv("RECALL_QUICK_BUDGET_S", "0.2")
    for name, value in {"_quick_running_since": None, "_quick_late": {}, "_index_loading_since": None}.items():
        monkeypatch.setattr(server, name, value)
    mcp = server.ValidatingFastMCP("test-error-kind")
    server.register_tools(mcp)

    async def go():
        first = await mcp.call_tool("recall_quick", {"query": "amber lattice"})
        deadline = time.monotonic() + 10
        while server._quick_running_since is not None and time.monotonic() < deadline:
            await asyncio.sleep(0.02)
        return first

    first = _outcome(lambda: asyncio.run(go()))
    server._index_executor().submit(lambda: None).result()
    log = synapt_log()
    _no_password(json.dumps(first), log)
    assert "PARTIAL" in _shown(first), first
    assert "then failed" in log and f"could not be read ({kind}: {STORE_HINT})" in log, log
    assert "Traceback" in log and "direct cause" not in log, log


# --- the step for a person who has met this ------------------------------------------------------------------------

def test_a_password_in_percent_form_parses_and_arrives_with_its_own_signs():
    """# / and ? break the address as they are; %23 %2F %3F (and %25 for the percent sign) parse and arrive as
    the signs they stand for. A bare % that should be %25 arrives changed, with no error."""
    httpx = pytest.importorskip("httpx")
    port = _closed_port()
    proxy = httpx.Proxy(f"http://user:{_LEFT}%23%2F%3F%25{_RIGHT}@127.0.0.1:{port}")
    arrives = proxy.auth == ("user", f"{_LEFT}#/?%{_RIGHT}")
    assert arrives, _seen(repr(proxy.auth))
    for sign in "#/?":
        bare = _outcome(lambda: httpx.Proxy(f"http://user:{_LEFT}{sign}{_RIGHT}@127.0.0.1:{port}"))
        assert bare.get("kind") == "InvalidURL", (sign, bare)
    changed = httpx.Proxy(f"http://user:{_LEFT}%cd{_RIGHT}@127.0.0.1:{port}")
    kept = changed.auth == ("user", f"{_LEFT}%cd{_RIGHT}")
    assert not kept, _seen(repr(changed.auth))


# --- EmbeddingUnavailable, which passes whole wherever it is caught -------------------------------------------------

def test_each_raise_of_embedding_unavailable_leaves_a_foreign_text_out(monkeypatch, synapt_log):
    """Planted at each place that raises it: the load that fails, the load inside its bound, and the child's reply."""
    from synapt.recall import embeddings

    monkeypatch.delenv("RECALL_EMBED_RETRY_S", raising=False)
    foreign = f"http://user:{_LEFT}#{_RIGHT}@127.0.0.1:{_closed_port()}"

    def caught(call):
        try:
            call()
        except embeddings.EmbeddingUnavailable as error:
            return error
        pytest.fail("no EmbeddingUnavailable was raised")

    def load_model():
        raise ValueError(foreign)

    local = embeddings.LocalEmbeddings()
    monkeypatch.setattr(local, "_load_model", load_model)
    child = embeddings.ChildEmbeddings()
    monkeypatch.setattr(child, "_exchange", lambda line: json.dumps({"error": "EmbeddingUnavailable: " + foreign}))
    raised = {"load": caught(lambda: local.embed(["x"])), "bound": caught(lambda: local.embed(["x"])),
              "child": caught(lambda: child.embed(["x"]))}
    for place, error in raised.items():
        shown = (str(error), "".join(traceback.format_exception(error)), error_kind_line(error, "check it."),
                 server._failure_text(error))
        _no_password(*(_seen(text) for text in shown))
    _no_password(synapt_log())
    assert "model load failed 0s ago" in str(raised["load"]) and "ValueError" in str(raised["load"])
    assert "next try in" in str(raised["bound"]) and "ValueError" in str(raised["bound"])
    assert isinstance(raised["child"], embeddings.EmbedChildUnavailable), type(raised["child"])
    assert "its reply is left out" in str(raised["child"])
    # The child's own line, as its load leaves it, still passes whole.
    line = "EmbeddingUnavailable: " + embeddings._load_failed_line("InvalidURL", embeddings._LOAD_HINT, 3.0, 600.0)
    monkeypatch.setattr(child, "_exchange", lambda request: json.dumps({"error": line}))
    assert str(caught(lambda: child.embed(["x"]))) == "the embedding child failed: " + line


# --- the helper and its raise sites --------------------------------------------------------------------------------

def test_the_line_gives_the_kind_and_the_hint_only():
    error = _parse_error("no-at")
    assert error_kind_line(error, "check it.") == f"{type(error).__name__}: check it."
    assert error_kind_line(ImportError("from http://made-up:pw@127.0.0.1:9"), "check it.") == "ImportError: check it."
    assert error_kind_line(ValueError("http://made-up:pw@127.0.0.1:9"), "check it.") == "ValueError: check it."
    missing = ModuleNotFoundError("No module named 'mlx_lm'", name="mlx_lm")
    assert error_kind_line(missing, "check it.") == "No module named 'mlx_lm'"
    assert error_kind_line(KindOnlyError("ours"), "check it.") == "ours"


# Every place that raises KindOnlyError or a class under it, and the calls its text may be built from: each builds
# a text from an error's kind and a fixed hint. A new place fails this row until it is read and listed here.
_RAISE_SITES = {
    ("_models/_utils.py", "model_to_load"),
    ("_models/llamacpp_client.py", "_resolve_model_path"),
    ("recall/embeddings.py", "_ensure_model"),
    ("recall/embeddings.py", "_request"),
}
# _in_folder_line takes a model's name, which is no library's text, quotes it and adds a fixed hint.
_BUILDERS = {"error_kind_line", "_load_failed_line", "_child_unavailable_line", "_in_folder_line"}


def _kind_only_classes(trees: dict) -> set:
    names = {"KindOnlyError"}
    while True:
        more = {node.name for tree in trees.values() for node in ast.walk(tree) if isinstance(node, ast.ClassDef)
                and any(getattr(base, "id", getattr(base, "attr", None)) in names for base in node.bases)}
        if more <= names:
            return names
        names |= more


def test_every_raise_of_our_own_class_builds_its_text_from_a_kind_and_a_hint():
    trees = {str(p.relative_to(SRC)).replace(os.sep, "/"): ast.parse(p.read_text(encoding="utf-8"))
             for p in SRC.rglob("*.py")}
    classes = _kind_only_classes(trees)
    assert "EmbeddingUnavailable" in classes, classes
    found, bad = set(), []
    for path, tree in trees.items():
        for func in ast.walk(tree):
            if not isinstance(func, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            # The names this function assigns from a builder call.
            built = {target.id for node in ast.walk(func) if isinstance(node, ast.Assign)
                     and isinstance(node.value, ast.Call) and getattr(node.value.func, "id", None) in _BUILDERS
                     for target in node.targets if isinstance(target, ast.Name)}
            # The names this function binds to one of our classes, so a raise through such a name is not missed.
            aliases = {target.id for node in ast.walk(func) if isinstance(node, ast.Assign)
                       and any(isinstance(n, ast.Name) and n.id in classes for n in ast.walk(node.value))
                       for target in node.targets if isinstance(target, ast.Name)}
            for node in ast.walk(func):
                if (isinstance(node, ast.Raise) and isinstance(node.exc, ast.Call)
                        and getattr(node.exc.func, "id", None) in aliases):
                    bad.append(f"{path}:{node.lineno} raises our class through a name: {ast.unparse(node.exc)}")
                if not (isinstance(node, ast.Raise) and isinstance(node.exc, ast.Call)
                        and getattr(node.exc.func, "id", getattr(node.exc.func, "attr", None)) in classes):
                    continue
                found.add((path, func.name))
                for arg in node.exc.args:
                    ok = (isinstance(arg, ast.Call) and getattr(arg.func, "id", None) in _BUILDERS) or (
                        isinstance(arg, ast.Name) and arg.id in built)
                    if not ok or node.exc.keywords:
                        bad.append(f"{path}:{node.lineno} {ast.unparse(node.exc)}")
                if not node.exc.args:
                    bad.append(f"{path}:{node.lineno} raises with no text")
    assert found == _RAISE_SITES, found
    assert not bad, bad

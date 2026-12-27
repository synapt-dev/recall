"""What a failed tool call and a freshness line show of an error: our words, SQLite's words, or the kind alone.

An error's text can hold anything: a stored text SQLite quotes whole ("Could not decode to UTF-8 column '...' with
text '...'"), a proxy address a library could not parse. The tool door (ValidatingFastMCP.call_tool) shows recall's
own refusals and pydantic's account of the caller's arguments whole, SQLite's words as sqlite_error_text gives them,
and any other error by its kind and a fixed hint. The freshness reasons and the catchup line keep the kind with
SQLite's words or one of recall's own fixed words, and the kind alone for anything else.

Windows: the lock rows hold a SQLite connection open while a second one is refused, and close both before the test
ends; nothing here moves, replaces or removes a file. No row skips there.
"""

from __future__ import annotations

import argparse
import asyncio
import sqlite3
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from synapt._models._utils import REFRESH_STOP_WORDS, ShownError, ShownRuntimeError, ShownValueError

# A made-up text where a library's or a stored text would be. Rows say whether it is there, never print a reply
# that holds it.
FOREIGN = "QZFOREIGN made-up text"


def _server():
    from synapt.recall import server

    mcp = server.ValidatingFastMCP("test-tool-door")
    server.register_tools(mcp)
    return mcp


def _refused(mcp, name: str, arguments: dict):
    """The ToolError a failed call raises, as the wire handler meets it."""
    from mcp.server.fastmcp.exceptions import ToolError

    with pytest.raises(ToolError) as err:
        asyncio.run(mcp.call_tool(name, arguments))
    return err.value


def _decode_error() -> sqlite3.OperationalError:
    """The real error SQLite's reader raises on a stored text that is not UTF-8: it quotes the text whole."""
    conn = sqlite3.connect(":memory:")
    try:
        conn.execute("CREATE TABLE chunks (session_id TEXT)")
        conn.execute("INSERT INTO chunks VALUES (CAST(? AS TEXT))", (f"{FOREIGN} then a bad byte ".encode() + b"\xff",))
        conn.execute("SELECT session_id FROM chunks").fetchall()
    except sqlite3.OperationalError as exc:
        return exc
    finally:
        conn.close()
    raise AssertionError("SQLite read a text that is not UTF-8")


def _wrapped_decode_error() -> sqlite3.OperationalError:
    """A sqlite3 error that quotes the decode error in the middle of its text, as a wrapper's error would."""
    return sqlite3.OperationalError(f"while reading a made-up shard: {_decode_error()}")


WRAPPED_CUT = "while reading a made-up shard: Could not decode to UTF-8 column 'session_id'"


class _Locked:
    """A store another connection holds locked; ``refuse()`` is the real error a second writer is given."""

    def __init__(self, path: Path):
        self.path = path
        self.holder = sqlite3.connect(path)
        self.holder.execute("CREATE TABLE IF NOT EXISTS t (x)")
        self.holder.commit()
        self.holder.execute("BEGIN EXCLUSIVE")

    def refuse(self):
        conn = sqlite3.connect(self.path, timeout=0)
        try:
            conn.execute("INSERT INTO t VALUES (1)")
        finally:
            conn.close()
        raise AssertionError("a locked store took a write")

    def close(self):
        self.holder.rollback()
        self.holder.close()


@pytest.fixture
def locked(tmp_path):
    store = _Locked(tmp_path / "locked.db")
    yield store
    store.close()


# ---------------------------------------------------------------- the door


def _check_cut(err, name: str, kind: str) -> None:
    from synapt.recall.server import DOOR_HINT

    assert FOREIGN not in str(err), "the error's text came through the door"
    assert str(err) == f"Error executing tool {name}: {kind} ({DOOR_HINT})", "not the door's kind and hint"
    # Neither chained nor its context: a traceback of this error prints nothing of the one it was cut from.
    assert err.__cause__ is None and err.__context__ is None


def test_the_door_shows_a_foreign_error_by_its_kind_and_a_hint_only():
    mcp = _server()

    @mcp.tool(name="made_up_tool")
    def made_up_tool() -> str:
        raise RuntimeError(FOREIGN)

    _check_cut(_refused(mcp, "made_up_tool", {}), "made_up_tool", "RuntimeError")


def test_a_plugin_tool_goes_through_the_same_door():
    from synapt.plugins import LoadedPlugin, register_plugins

    def register_tools(mcp):
        @mcp.tool(name="made_up_plugin_tool")
        def made_up_plugin_tool() -> str:
            raise ConnectionError(FOREIGN)

    mcp = _server()
    plugin = LoadedPlugin("made-up-plugin", "0.0.0", SimpleNamespace(register_tools=register_tools), "made-up-plugin")
    assert register_plugins(mcp, [plugin]) == [plugin]

    _check_cut(_refused(mcp, "made_up_plugin_tool", {}), "made_up_plugin_tool", "ConnectionError")


@pytest.mark.parametrize("value", ["soon", "-1"])
def test_a_marked_refusal_passes_the_door_whole(monkeypatch, value):
    """A text that is no number is refused in the setting's words too, not float's, which name no setting."""
    monkeypatch.setenv("RECALL_QUICK_BUDGET_S", value)
    err = _refused(_server(), "recall_quick", {"query": "owl"})
    assert str(err) == ("Error executing tool recall_quick: "
                        f"RECALL_QUICK_BUDGET_S must be a positive finite number, got {value!r}"), str(err)


def test_pydantics_account_of_the_callers_arguments_passes_whole():
    err = _refused(_server(), "recall_search", {"query": ["owl"]})
    assert str(err).startswith("Error executing tool recall_search: 1 validation error"), str(err)
    assert "Input should be a valid string" in str(err), str(err)


def test_a_pydantic_error_of_another_model_than_the_arguments_is_cut():
    """A tool that checks a stored record with a model of its own gets an error that quotes the stored value."""
    from pydantic import BaseModel

    class Stored(BaseModel):
        count: int

    mcp = _server()

    @mcp.tool(name="made_up_checker")
    def made_up_checker() -> str:
        Stored.model_validate({"count": FOREIGN})
        return "unreachable"

    _check_cut(_refused(mcp, "made_up_checker", {}), "made_up_checker", "ValidationError")


def test_a_stored_text_sqlite_quotes_is_cut_at_the_door():
    mcp = _server()
    error = _decode_error()

    @mcp.tool(name="made_up_reader")
    def made_up_reader() -> str:
        raise error

    err = _refused(mcp, "made_up_reader", {})
    assert FOREIGN not in str(err), "the stored text came through the door"
    assert str(err) == ("Error executing tool made_up_reader: "
                        "OperationalError: Could not decode to UTF-8 column 'session_id'"), str(err)
    assert err.__cause__ is None and err.__context__ is None


def test_a_stored_text_quoted_in_the_middle_of_a_sqlite_error_is_cut_at_the_door():
    mcp = _server()
    error = _wrapped_decode_error()

    @mcp.tool(name="made_up_reader")
    def made_up_reader() -> str:
        raise error

    err = _refused(mcp, "made_up_reader", {})
    assert FOREIGN not in str(err), "the stored text came through the door"
    assert str(err) == f"Error executing tool made_up_reader: OperationalError: {WRAPPED_CUT}", str(err)


def test_a_missing_package_is_named_at_the_door_with_what_to_install():
    """A missing module's text is written by the import system from a name; calling again changes nothing."""
    from synapt.recall.server import DOOR_HINT

    mcp = _server()

    @mcp.tool(name="made_up_importer")
    def made_up_importer() -> str:
        import qz_made_up_module  # noqa: F401
        return "imported"

    err = _refused(mcp, "made_up_importer", {})
    assert DOOR_HINT not in str(err) and "in a moment" not in str(err), str(err)
    assert str(err).startswith("Error executing tool made_up_importer: ModuleNotFoundError: "
                               "No module named 'qz_made_up_module'; install "), str(err)
    assert err.__cause__ is None and err.__context__ is None


def test_a_store_locked_by_another_connection_still_says_locked_at_the_door(locked, tmp_path):
    from synapt.recall.server import _store_unavailable

    mcp = _server()

    @mcp.tool(name="made_up_writer")
    def made_up_writer() -> str:
        locked.refuse()

    @mcp.tool(name="made_up_loader")
    def made_up_loader() -> str:
        try:
            locked.refuse()
        except sqlite3.OperationalError as exc:
            raise _store_unavailable(tmp_path, exc) from exc

    assert str(_refused(mcp, "made_up_writer", {})) == (
        "Error executing tool made_up_writer: OperationalError: database is locked")
    assert str(_refused(mcp, "made_up_loader", {})) == (
        f"Error executing tool made_up_loader: recall store {tmp_path} is locked (database is locked); "
        "try again in a moment")


def test_recalls_own_refusals_carry_the_marker_and_keep_their_kinds():
    from synapt.recall.embeddings import EmbeddingUnavailable
    from synapt.recall.server import RecallStoreUnavailable, SourceCounterUnavailable

    assert issubclass(ShownValueError, ValueError) and issubclass(ShownRuntimeError, RuntimeError)
    for cls in (EmbeddingUnavailable, RecallStoreUnavailable, SourceCounterUnavailable):
        assert issubclass(cls, ShownError) and issubclass(cls, RuntimeError), cls


# recall's own refusals to find or open a store: calling again mends none of them, so their words must come through.


def _clean_home(tmp_path, monkeypatch) -> tuple[Path, Path]:
    home, proj = tmp_path / "home", tmp_path / "proj"
    (proj / ".git").mkdir(parents=True)
    home.mkdir()
    for var in ("SYNAPT_RECALL_ROOT", "SYNAPT_RECALL_WORKTREE", "GRIPSPACE_ROOT"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.chdir(proj)
    return home, proj


ASKING = [("recall_search", {"query": "owl"}), ("recall_stats", {}), ("recall_build", {})]


@pytest.mark.parametrize("tool, arguments", ASKING)
def test_a_root_variable_that_names_no_folder_is_named_at_the_door(tmp_path, monkeypatch, tool, arguments):
    _clean_home(tmp_path, monkeypatch)
    monkeypatch.setenv("GRIPSPACE_ROOT", str(tmp_path / "gone"))
    said = str(_refused(_server(), tool, arguments))
    assert "GRIPSPACE_ROOT points at a directory that does not exist" in said and "unset the variable" in said, said
    assert str((tmp_path / "gone").resolve()) in said, said


@pytest.mark.parametrize("tool, arguments", ASKING)
def test_the_home_folder_is_refused_with_what_to_set_at_the_door(tmp_path, monkeypatch, tool, arguments):
    home, _ = _clean_home(tmp_path, monkeypatch)
    monkeypatch.chdir(home)
    said = str(_refused(_server(), tool, arguments))
    assert "refuses to mint a store at $HOME" in said and "run from inside the workspace" in said, said


@pytest.mark.parametrize("tool, arguments", ASKING)
def test_an_import_that_stopped_half_way_names_the_earlier_store_at_the_door(tmp_path, monkeypatch, tool, arguments):
    _, proj = _clean_home(tmp_path, monkeypatch)
    kept = proj / ".synapt" / "recall.before-import-20260101T000000Z"
    kept.mkdir(parents=True)
    (proj / ".synapt" / "recall.incoming-20260102T000000Z").mkdir()
    said = str(_refused(_server(), tool, arguments))
    assert str(kept.resolve()) in said and "To go back to an earlier store, rename it to" in said, said


def test_a_lock_left_by_a_dead_load_is_named_at_the_door(tmp_path, monkeypatch):
    import os

    from synapt.recall import storage

    _, proj = _clean_home(tmp_path, monkeypatch)
    index = proj / ".synapt" / "recall" / "index"
    index.mkdir(parents=True)
    (index / "recall.db").write_bytes(b"this is no database file, only made-up words " * 40)
    lock = index / "recall.db.quarantine.lock"
    lock.write_text("", encoding="utf-8")
    old = lock.stat().st_mtime - storage.QUARANTINE_LOCK_STALE_S - 60
    os.utime(lock, (old, old))
    said = str(_refused(_server(), "recall_search", {"query": "owl"}))
    assert str(lock.resolve()) in said and "remove it by hand" in said, said


def test_an_index_pointer_that_cannot_be_read_is_named_at_the_door(tmp_path):
    from synapt.recall.generations import PointerUnreadable

    mcp = _server()

    @mcp.tool(name="made_up_reader")
    def made_up_reader() -> str:
        raise PointerUnreadable(tmp_path / "CURRENT", [])

    said = str(_refused(mcp, "made_up_reader", {}))
    assert str(tmp_path / "CURRENT") in said and "index pointer" in said, said
    assert issubclass(PointerUnreadable, PermissionError)


# Raises in core.py, storage.py and generations.py that stay plain, by function, with who takes them before the door.
PLAIN = {
    ("core.py", "_format_chunk_block"): "the same function takes it, for a chunk with no readable time",
    **{("storage.py", f): "a table or column name our own code passes, never a caller's word" for f in (
        "session_ids", "turn_names", "iter_chunk_keys", "distinct_tools_files", "chunk_rows_by_ids", "chunk_location",
        "chunk_count_for_values")},
}


def test_a_refusal_of_the_store_modules_is_marked_or_named_here():
    """A plain ValueError or RuntimeError loses its words at the door; one that tells a person something is marked."""
    import ast

    import synapt.recall

    found = set()
    for name in ("core.py", "storage.py", "generations.py"):
        tree = ast.parse((Path(synapt.recall.__file__).parent / name).read_text(encoding="utf-8"))

        def walk(node, function):
            for child in ast.iter_child_nodes(node):
                inner = child.name if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)) else function
                if (isinstance(child, ast.Raise) and isinstance(child.exc, ast.Call)
                        and ast.unparse(child.exc.func) in ("ValueError", "RuntimeError", "OSError", "PermissionError",
                                                            "FileNotFoundError", "Exception")):
                    found.add((name, inner))
                walk(child, inner)

        walk(tree, "")
    assert found == set(PLAIN), "a plain refusal was added or is gone: mark it, or name here who takes it"


# ---------------------------------------------------------------- the three freshness reasons and catchup


@pytest.mark.parametrize("error, reason", [
    (RuntimeError(FOREIGN), "RuntimeError"),
    (_decode_error(), "OperationalError:Could not decode to UTF-8 column 'session_id'"),
    (OSError("source_shorter_than_cursor"), "OSError:source_shorter_than_cursor"),
    (ShownRuntimeError("a made-up refusal in recall's words"), "ShownRuntimeError:a made-up refusal in recall's words"),
    (_wrapped_decode_error(), f"OperationalError:{WRAPPED_CUT}"),
])
def test_the_servers_freshness_reason_keeps_sqlites_words_and_ours_only(tmp_path, monkeypatch, error, reason):
    from synapt.recall import server

    def refresh(*args, **kwargs):
        raise error

    monkeypatch.setattr("synapt.recall.query_freshness.refresh_current_session", refresh)
    line = server._query_freshness_line(tmp_path)
    assert FOREIGN not in line, "the error's text is in the freshness line"
    assert line.endswith(f" reason={reason}"), line


def _bound_source(tmp_path, monkeypatch):
    from synapt.recall.resume import CallerTranscript

    transcript = tmp_path / "aaaaaaaa-0000-0000-0000-000000000000.jsonl"
    transcript.write_text('{"type":"user","message":{"role":"user","content":"owl"}}\n', encoding="utf-8")
    stat = transcript.stat()
    source = CallerTranscript("aaaaaaaa-0000-0000-0000-000000000000", transcript, stat.st_mtime, stat.st_size,
                              "2026-08-30T10:20:30Z")
    monkeypatch.setattr("synapt.recall.query_freshness.caller_transcripts", lambda root: [source])
    index_dir = tmp_path / "index"
    index_dir.mkdir()
    return index_dir, source


def _policy():
    from synapt.recall.query_freshness import QueryFreshnessPolicy

    return QueryFreshnessPolicy(age_threshold_seconds=0, byte_trigger=1, step_bytes=1024 * 1024,
                                byte_cap=32 * 1024 * 1024, wall_seconds=5)


def _refresh_reason(tmp_path, monkeypatch, opener, which: str) -> str:
    from synapt.recall import query_freshness

    index_dir, source = _bound_source(tmp_path, monkeypatch)
    monkeypatch.setattr(query_freshness.ShardedRecallDB, "open", staticmethod(opener))
    if which == "refresh":
        result = query_freshness.refresh_current_session(index_dir, tmp_path, policy=_policy())
    else:
        result = query_freshness.index_oversize_source(index_dir, source, policy=_policy())
    assert result.state is query_freshness.QueryFreshnessState.ERROR, result
    return result.reason


@pytest.mark.parametrize("which", ["refresh", "oversize"])
@pytest.mark.parametrize("error, reason", [
    (RuntimeError(FOREIGN), "RuntimeError"),
    (_decode_error(), "OperationalError:Could not decode to UTF-8 column 'session_id'"),
    (ValueError("malformed_complete_record"), "ValueError:malformed_complete_record"),
    (ShownRuntimeError("a made-up refusal in recall's words"), "ShownRuntimeError:a made-up refusal in recall's words"),
    (_wrapped_decode_error(), f"OperationalError:{WRAPPED_CUT}"),
])
def test_each_tail_refresh_reason_keeps_sqlites_words_and_ours_only(tmp_path, monkeypatch, which, error, reason):
    def opener(*args, **kwargs):
        raise error

    got = _refresh_reason(tmp_path, monkeypatch, opener, which)
    assert FOREIGN not in got, "the error's text is in the reason"
    assert got == reason, got


@pytest.mark.parametrize("which", ["refresh", "oversize"])
def test_a_store_locked_by_another_connection_still_says_locked_in_the_reason(tmp_path, monkeypatch, locked, which):
    def opener(*args, **kwargs):
        locked.refuse()

    assert _refresh_reason(tmp_path, monkeypatch, opener, which) == "OperationalError:database is locked"


def test_the_own_words_are_the_ones_the_refresh_raises():
    """A word of ours renamed where it is raised would fall to the kind alone; the list follows the source."""
    source = (Path(__import__("synapt.recall.query_freshness", fromlist=["x"]).__file__)).read_text(encoding="utf-8")
    for word in REFRESH_STOP_WORDS:
        assert f'("{word}")' in source, word


def _catchup_says(tmp_path, monkeypatch, capsys, error) -> str:
    from synapt.recall import cli

    monkeypatch.chdir(tmp_path)
    (tmp_path / ".claude" / "projects").mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("SYNAPT_RECALL_MEM_FAKE", "100:4096:20.0:9")  # a healthy host, so the step runs

    def oversize(*args, **kwargs):
        raise error

    with patch.object(cli, "_acquire_build_lock", return_value=1), \
         patch.object(cli, "_release_build_lock"), \
         patch.object(cli, "project_transcript_dirs", return_value=[tmp_path]), \
         patch.object(cli, "_catchup_archive_and_journal"), \
         patch("synapt.recall.journal.compact_journal", return_value=0), \
         patch.object(cli.subprocess, "run"), \
         patch("synapt.recall.query_freshness.catchup_oversize_transcripts", side_effect=oversize):
        cli.cmd_catchup(argparse.Namespace(no_build=False))
    return [line for line in capsys.readouterr().err.splitlines() if "oversize catchup step failed" in line]


@pytest.mark.parametrize("error, said", [
    (RuntimeError(FOREIGN), "RuntimeError"),
    (_decode_error(), "OperationalError: Could not decode to UTF-8 column 'session_id'"),
    (_wrapped_decode_error(), f"OperationalError: {WRAPPED_CUT}"),
])
def test_the_catchup_line_keeps_sqlites_words_and_ours_only(tmp_path, monkeypatch, capsys, error, said):
    lines = _catchup_says(tmp_path, monkeypatch, capsys, error)
    assert not any(FOREIGN in line for line in lines), "the error's text is in the catchup line"
    assert lines == [f"[catchup] oversize catchup step failed: {said}"], lines


def test_a_store_locked_by_another_connection_still_says_locked_in_the_catchup_line(
        tmp_path, monkeypatch, capsys, locked):
    try:
        locked.refuse()
    except sqlite3.OperationalError as exc:
        error = exc
    lines = _catchup_says(tmp_path, monkeypatch, capsys, error)
    assert lines == ["[catchup] oversize catchup step failed: OperationalError: database is locked"], lines

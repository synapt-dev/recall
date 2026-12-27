"""The memory sync counts a file as synced by the save's outcome, never by a word in its reply.

Two ways the word test went wrong. A save that failed in its catch-all answers "Knowledge save
failed: <the error>", and when the error names a path with "saved" in it (a folder saved-work)
the file counted as synced while nothing was in the store. And an update that got its vector
answers "Knowledge node updated: ... embedded for vector search." with no "saved", so a good
re-sync of an unchanged file counted as an error.
"""

from __future__ import annotations

import ast
import inspect
import os
import sys
import textwrap
from unittest.mock import patch

import pytest

from synapt.recall import server
from synapt.recall.core import project_index_dir
from synapt.recall.knowledge import KNOWLEDGE_CONTENT_MAX_CHARS
from synapt.recall.storage import EMBEDDING_DIM, RecallDB


class _StandInVector:
    def embed_single(self, text: str) -> list[float]:
        return [0.01] * EMBEDDING_DIM


@pytest.fixture
def place(tmp_path, monkeypatch):
    """HOME and the Claude Code root inside this test's own folder; no model is fetched."""
    home = tmp_path / "h"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(home / ".claude"))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.delenv("HF_TOKEN", raising=False)
    return tmp_path


def _store(place, *parts):
    root = place.joinpath(*(parts or ("store",)))
    root.mkdir(parents=True, exist_ok=True)
    return root


def _note(folder, name, description="d", body="body"):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.md"
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(f"---\nname: {name}\ndescription: {description}\ntype: project\n---\n{body}\n")
    return path


def _sync(root, notes, provider=None, monkeypatch=None):
    monkeypatch.setenv("SYNAPT_RECALL_ROOT", str(root))
    with patch("synapt.recall.server.get_embedding_provider", return_value=provider), \
         patch("synapt.recall.server._invalidate_cache"):
        return server.recall_sync_memory(memory_dirs=[str(notes)])


def _failed_sync(*args, **kwargs):
    with pytest.raises(RuntimeError) as err:
        _sync(*args, **kwargs)
    return str(err.value)


def _names_in(index_dir):
    db = RecallDB(index_dir / "recall.db")
    try:
        return sorted(
            tag[len("name:"):]
            for node in db.load_knowledge_nodes(status="active")
            for tag in node["tags"]
            if tag.startswith("name:")
        )
    finally:
        db.close()


def _replies_spy(store):
    real = server.recall_save

    def spy(**kwargs):
        reply = real(**kwargs)
        store.append(reply)
        return reply

    return spy


def test_the_first_sync_counts_each_file(place, monkeypatch):
    root, notes = _store(place), place / "notes"
    _note(notes, "first")
    _note(notes, "second")

    result = _sync(root, notes, _StandInVector(), monkeypatch)

    assert result.startswith("Memory sync complete: 2 synced, 0 skipped, 0 errors."), result
    assert _names_in(project_index_dir()) == ["first", "second"]


@pytest.mark.parametrize("changed", [False, True], ids=["nothing-new", "changed-body"])
def test_a_good_re_sync_whose_update_got_its_vector_is_not_an_error(place, monkeypatch, changed):
    root, notes = _store(place), place / "notes"
    _note(notes, "kept")
    _sync(root, notes, _StandInVector(), monkeypatch)
    if changed:
        _note(notes, "kept", body="a newer body")
    replies: list[str] = []

    with patch("synapt.recall.server.recall_save", side_effect=_replies_spy(replies)):
        result = _sync(root, notes, _StandInVector(), monkeypatch)

    # The reply this row is about: an update with its vector, and no "saved" in it.
    assert len(replies) == 1 and replies[0].startswith("Knowledge node updated:"), replies
    assert "embedded for vector search" in replies[0] and "saved" not in replies[0].lower(), replies
    assert result.startswith("Memory sync complete: 1 synced, 0 skipped, 0 errors."), result


def _retract_after_a_sync(root, notes, monkeypatch):
    _sync(root, notes, None, monkeypatch)
    db = RecallDB(project_index_dir() / "recall.db")
    try:
        (only,) = db.load_knowledge_nodes(status="active")
    finally:
        db.close()
    with patch("synapt.recall.server._invalidate_cache"):
        assert server.recall_save(node_id=only["id"], retract=True).startswith("Knowledge node retracted:")


@pytest.mark.parametrize("road", ["too-long", "empty", "retracted"])
def test_a_file_the_save_refuses_is_not_counted_as_synced(place, monkeypatch, road):
    root, notes = _store(place), place / "notes"
    if road == "too-long":
        path = _note(notes, "refused", description="x" * (KNOWLEDGE_CONTENT_MAX_CHARS + 1))
    elif road == "empty":
        path = notes / "refused.md"
        notes.mkdir()
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write("---\nname: ''\n---\n")
    else:
        path = _note(notes, "refused")
        _retract_after_a_sync(root, notes, monkeypatch)

    message = _failed_sync(root, notes, None, monkeypatch)

    assert message.startswith("Memory sync FAILED: 0 synced, 0 skipped, 1 error."), message
    assert f"{path}: Error: " in message, message


def test_the_catch_all_with_saved_in_a_path_is_not_counted_as_synced(place, monkeypatch):
    """The store's folder is a file, so the save fails in its catch-all; the error names the path, saved-work and all.

    The save's reply now leaves the error's text out, so the path no longer reaches it; the sync must still not count
    the failed save.
    """
    root = _store(place, "saved-work", "proj")
    with open(root / ".synapt", "w", encoding="utf-8", newline="\n") as fh:
        fh.write("a file where the store's folder goes\n")
    notes = place / "notes"
    path = _note(notes, "lost")
    replies: list[str] = []

    with patch("synapt.recall.server.recall_save", side_effect=_replies_spy(replies)):
        message = _failed_sync(root, notes, None, monkeypatch)

    # The kind is the platform's (NotADirectoryError on POSIX); the hint is ours.
    assert len(replies) == 1 and replies[0].startswith("Knowledge save failed: "), replies
    assert replies[0].endswith(f"Error: {server.SAVE_HINT}") and "saved" not in replies[0], replies
    assert message.startswith("Memory sync FAILED: 0 synced, 0 skipped, 1 error."), message
    assert f"{path}: {server.SYNC_SAVE_FAILED_LINE}" in message, message


@pytest.mark.skipif(sys.platform == "win32", reason="a read-only folder is a POSIX mode")
@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root writes through a read-only mode")
def test_a_store_that_cannot_be_written_is_not_counted_as_synced(place, monkeypatch):
    root, notes = _store(place, "saved-work", "proj"), place / "notes"
    path = _note(notes, "lost")
    _sync(root, notes, None, monkeypatch)
    _note(notes, "lost", body="a newer body")
    index = project_index_dir()
    shut = [index, *index.iterdir(), root / ".synapt" / "recall", root / ".synapt" / "recall" / "knowledge.jsonl"]
    for p in shut:
        p.chmod(0o555 if p.is_dir() else 0o444)
    try:
        message = _failed_sync(root, notes, None, monkeypatch)
    finally:
        for p in shut:
            p.chmod(0o755 if p.is_dir() else 0o644)

    assert message.startswith("Memory sync FAILED: 0 synced, 0 skipped, 1 error."), message
    assert f"{path}: " in message, message


def test_several_files_with_one_refused_count_the_rest_and_name_that_one(place, monkeypatch):
    root, notes = _store(place), place / "notes"
    _note(notes, "alpha")
    refused = _note(notes, "beta", description="x" * (KNOWLEDGE_CONTENT_MAX_CHARS + 1))
    _note(notes, "gamma")

    message = _failed_sync(root, notes, _StandInVector(), monkeypatch)

    assert message.startswith("Memory sync FAILED: 2 synced, 0 skipped, 1 error."), message
    named = [line.strip() for line in message.splitlines()[1:]]
    assert len(named) == 1 and named[0].startswith(f"{refused}: Error: "), named
    assert _names_in(project_index_dir()) == ["alpha", "gamma"]


def test_with_the_settings_a_person_has_when_nothing_is_set(place, monkeypatch):
    """No store override, no stand-in model: the project is the folder the sync runs in."""
    project = place / "project"
    project.mkdir()
    monkeypatch.chdir(project)
    from synapt.recall.core import claude_project_folders

    notes = claude_project_folders(project)[0] / "memory"
    _note(notes, "kept")
    refused = _note(notes, "long", description="x" * (KNOWLEDGE_CONTENT_MAX_CHARS + 1))

    for _ in range(2):  # the first sync, then a re-sync of the same files
        with pytest.raises(RuntimeError) as err:
            server.recall_sync_memory()
        message = str(err.value)
        assert message.startswith("Memory sync FAILED: 1 synced, 0 skipped, 1 error."), message
        assert f"{refused}: Error: " in message, message
    assert project_index_dir() == project / ".synapt" / "recall" / "index"
    assert _names_in(project_index_dir()) == ["kept"]


def test_an_outcome_nobody_thought_of_is_a_failure_showing_its_first_line(place, monkeypatch):
    root, notes = _store(place), place / "notes"
    path = _note(notes, "odd")

    with patch("synapt.recall.server.recall_save", return_value=server.SaveReply("Something new\nmore", "unheard-of")):
        message = _failed_sync(root, notes, None, monkeypatch)

    assert f"{path}: Something new" in message and "more" not in message, message


def test_every_return_of_the_save_names_an_outcome():
    """A later reply cannot slip by: each return is (SAVE_<outcome>, text), or the success's chosen outcome."""
    tree = ast.parse(textwrap.dedent(inspect.getsource(server._save_knowledge)))
    returns = [n for n in ast.walk(tree) if isinstance(n, ast.Return)]
    known = {getattr(server, n) for n in dir(server) if n.startswith("SAVE_") and isinstance(getattr(server, n), str)}

    assert returns
    for ret in returns:
        assert isinstance(ret.value, ast.Tuple) and len(ret.value.elts) == 2, ast.dump(ret)
        first = ret.value.elts[0]
        assert isinstance(first, ast.Name), ast.dump(ret)
        assert first.id == "outcome" or getattr(server, first.id) in known, first.id
    nested = [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda))][1:]
    assert not nested, "a nested function's return would be read as the save's"
    assert server.SAVE_WROTE_THE_FACT <= known

"""A search by meaning that fails says the error's kind in the log, and none of a session's words.

SQLite's error on a stored text that is not UTF-8 quotes that text whole, a key or an address in it too, and a
library's error can hold anything it was given.
"""

import ast
import contextlib
import logging
import sqlite3
from pathlib import Path

import pytest

from synapt._models._utils import error_trace
from synapt.recall import core, embeddings
from synapt.recall.core import TranscriptChunk, TranscriptIndex
from synapt.recall.storage import EMBEDDING_DIM, RecallDB

COUNT, DAMAGED = 260, 40  # opening a store reads the newest 200 turns, so the search is the first to read an older one
SAID = "http://someone:pa#ss@proxy.invalid"
COLUMN = "OperationalError: Could not decode to UTF-8 column 'user_text'"


def _axis(n: int) -> list[float]:
    return [1.0 if i == n else 0.001 for i in range(EMBEDDING_DIM)]


class _Provider:
    """The question lies on axis 0, where only the damaged turn's vector lies."""
    fails = False

    def embed(self, texts):
        return [_axis(1) for _ in texts]

    def embed_single(self, text):
        if self.fails:
            raise RuntimeError(SAID)
        return _axis(0)


@pytest.fixture
def provider(monkeypatch):
    p = _Provider()
    monkeypatch.setattr(embeddings, "get_embedding_provider", lambda *a, **k: p)
    return p


def _chunks() -> list[TranscriptChunk]:
    return [TranscriptChunk(
        id=f"s:t{i}", session_id="aaaa1111", timestamp=f"2026-01-01T{i // 60:02d}:{i % 60:02d}:00Z", turn_index=i,
        user_text=f"note {i} about the {'harbour' if i == COUNT - 1 else 'boats'}", assistant_text="yes",
        tools_used=[], files_touched=[]) for i in range(COUNT)]


def _store(path):
    db = RecallDB(path / "recall.db")
    db.save_chunks(_chunks())
    rows = dict(db._conn.execute("SELECT id, rowid FROM chunks").fetchall())
    db.save_embeddings({row: _axis(0 if name == f"s:t{DAMAGED}" else 1) for name, row in rows.items()})
    db.set_metadata("embedding_hash", db.content_hash())
    db.close()


def _damage(path):
    """After the store is open: one that is damaged before may open without its vectors, and then no search uses them."""
    with contextlib.closing(sqlite3.connect(path / "recall.db")) as db, db:
        for (name,) in db.execute("SELECT name FROM sqlite_master WHERE type = 'trigger'").fetchall():
            db.execute(f'DROP TRIGGER "{name}"')
        assert db.execute("UPDATE chunks SET user_text = CAST(? AS TEXT) WHERE id = ?",
                          (SAID.encode() + b" \xff", f"s:t{DAMAGED}")).rowcount == 1


def _lines(caplog, start: str) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.getMessage().startswith(start)]


SEARCHES = [({}, "Hybrid search failed, using BM25 only: "), ({"max_sessions": 5}, "Progressive hybrid failed: ")]


@pytest.mark.parametrize("asked, start", SEARCHES, ids=["whole store", "by session"])
def test_a_damaged_turn_among_the_nearest_is_not_quoted(tmp_path, provider, caplog, asked, start):
    _store(tmp_path)
    index = TranscriptIndex.load(tmp_path, use_embeddings=True)
    _damage(tmp_path)
    with caplog.at_level(logging.DEBUG):
        found = index.lookup("harbour", max_chunks=3, **asked)
    assert "about the harbour" in found  # the search still answers, by words
    assert _lines(caplog, start) == [start + COLUMN]
    assert "pa#ss" not in caplog.text


@pytest.mark.parametrize("asked, start", SEARCHES, ids=["whole store", "by session"])
def test_a_store_without_damage_has_nothing_to_say(tmp_path, provider, caplog, asked, start):
    _store(tmp_path)
    with caplog.at_level(logging.DEBUG):
        assert "about the harbour" in TranscriptIndex.load(tmp_path, use_embeddings=True).lookup(
            "harbour", max_chunks=3, **asked)
    assert _lines(caplog, start) == []


def test_a_failed_model_call_is_not_quoted_by_a_search_in_memory(provider, caplog):
    index = TranscriptIndex(_chunks()[-5:], use_embeddings=True)
    assert index._embeddings
    provider.fails = True
    with caplog.at_level(logging.DEBUG):
        assert "about the harbour" in index.lookup("harbour", max_chunks=3)
    assert _lines(caplog, "Hybrid") == ["Hybrid search failed, using BM25 only: RuntimeError"]
    assert "pa#ss" not in caplog.text


def _raised(raise_it):
    try:
        raise_it()
    except Exception as exc:
        return exc


def _decode_error():
    with contextlib.closing(sqlite3.connect(":memory:")) as db:
        db.execute("SELECT CAST(? AS TEXT)", (SAID.encode() + b" \xff",)).fetchall()


def _from_another():
    try:
        _decode_error()
    except sqlite3.Error as exc:
        raise RuntimeError(f"could not read: {exc}") from exc


def _during_another():
    try:
        _decode_error()
    except sqlite3.Error:
        raise KeyError(SAID)


@pytest.mark.parametrize("raise_it, kind", [
    (_decode_error, "OperationalError: Could not decode to UTF-8 column"), (_from_another, "RuntimeError"),
    (_during_another, "KeyError"),
], ids=["alone", "raised from another", "raised during another"])
def test_the_place_is_kept_and_no_error_of_the_chain_is_quoted(raise_it, kind):
    text = error_trace(_raised(raise_it))
    assert text.startswith(kind) and "pa#ss" not in text
    assert f"in {raise_it.__name__}" in text  # where it happened


def test_an_error_that_was_never_raised_has_no_place():
    assert error_trace(sqlite3.OperationalError("disk full")) == "OperationalError: disk full"


SAYS_NO_TEXT = {"error_reason", "error_kind_line", "kind_and_line", "sqlite_error_text", "said_for_failure", "error_trace",
                "_receipt_write_error", "_load_hint"}  # _load_hint: one of three fixed sentences, chosen by the error's class


def _quotes(source: str) -> list[int]:
    """The lines that log or print the text of an error caught as any error, or as one of SQLite's.

    A handler for one named class of recall's own, or for OSError (a path and a reason), reads no row's text.
    """
    found = set()

    def names_error(node, name) -> bool:
        if isinstance(node, ast.Call) and ast.unparse(node.func) in SAYS_NO_TEXT | {"type"}:
            return False
        if ast.unparse(node) == f"{name}.__class__.__name__":
            return False
        return (isinstance(node, ast.Name) and node.id == name) or any(
            names_error(child, name) for child in ast.iter_child_nodes(node))

    def is_log(call) -> bool:
        return isinstance(call.func, ast.Attribute) and "log" in ast.unparse(call.func.value).lower() and call.func.attr in (
            "debug", "info", "warning", "error", "critical", "exception", "log")

    tree = ast.parse(source)
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)]
    for call in calls:  # both print the error with its text, whatever was caught
        if is_log(call) and (call.func.attr == "exception" or any(k.arg == "exc_info" for k in call.keywords)):
            found.add(call.lineno)
    for handler in ast.walk(tree):
        if not isinstance(handler, ast.ExceptHandler) or not handler.name:
            continue
        kinds = handler.type.elts if isinstance(handler.type, ast.Tuple) else [handler.type]
        if not any(ast.unparse(k) in ("Exception", "BaseException") or "sqlite3." in ast.unparse(k) for k in kinds):
            continue
        for call in ast.walk(handler):
            if isinstance(call, ast.Call) and (is_log(call) or ast.unparse(call.func) == "print"):
                if any(names_error(a, handler.name) for a in [*call.args, *(k.value for k in call.keywords)]):
                    found.add(call.lineno)
    return sorted(found)


# A plugin that does not load says why, with its traceback: its author needs the words, and loading one reads no store.
SAYS_THE_TEXT = {"plugins.py": 3}


def test_no_line_of_the_package_logs_or_prints_the_text_of_any_error():
    package = Path(core.__file__).parent.parent
    files = sorted(package.rglob("*.py"))
    names = {f.relative_to(package).as_posix() for f in files}
    assert {"recall/core.py", "integrations/anthropic.py", "plugins.py"} <= names  # control: the whole package was found
    said = {f.relative_to(package).as_posix(): lines for f in files if (lines := _quotes(f.read_text(encoding="utf-8")))}
    assert {name: len(lines) for name, lines in said.items()} == SAYS_THE_TEXT, f"{said}: log or print it through error_reason, error_trace or sqlite_error_text"


@pytest.mark.parametrize("line, seen", [
    ("logger.debug('x: %s', exc)", True), ("logger.warning('x: %r', exc)", True), ("log.info(f'x {exc}')", True),
    ("print(f'x: {exc}', file=sys.stderr)", True), ("print(str(exc))", True), ("logger.debug('x', exc_info=True)", True),
    ("logger.exception('x')", True), ("print(type(exc).__name__, exc)", True),
    ("logger.debug('x: %s', error_reason(exc, ': '))", False), ("print(type(exc).__name__)", False),
    ("print(exc.__class__.__name__)", False), ("logger.debug('x')", False),
])
def test_the_reader_of_the_source_sees_each_way_to_say_it(line, seen):
    source = f"try:\n    pass\nexcept Exception as exc:\n    {line}\n"
    assert _quotes(source) == ([4] if seen else [])

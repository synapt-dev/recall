"""A search by meaning that fails says the error's kind in the log, and none of a session's words.

SQLite's error on a stored text that is not UTF-8 quotes that text whole, a key or an address in it too, and a
library's error can hold anything it was given.
"""

import contextlib
import logging
import sqlite3

import pytest

from synapt._models._utils import error_trace
from synapt.recall import embeddings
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

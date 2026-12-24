"""Loading an index asks one yes-or-no question of the store: is there at least one chunk.

``TranscriptIndex.__init__`` asked it with ``db.chunk_count() > 0``. On a sharded store ``chunk_count()`` lists every
query-tail row (``query_tail_chunk_refs``, a scan of rows that carry full chunk text) to subtract the overlay ids
from the base count, so every index load, and every reload after another writer, paid a scan of the whole tail for
one bit. ``has_chunks()`` answers the bit without that read.

The matrix below compares ``has_chunks()`` with what a reader actually sees (``load_chunks()``) and with
``chunk_count() > 0``, on every store shape.
"""

from __future__ import annotations

import pytest

from synapt.recall.core import TranscriptChunk, TranscriptIndex
from synapt.recall.sharded_db import ShardedRecallDB
from synapt.recall.storage import RecallDB


def _chunk(chunk_id: str, session_id: str, turn_index: int = 0) -> TranscriptChunk:
    return TranscriptChunk(
        id=chunk_id,
        session_id=session_id,
        timestamp="",
        turn_index=turn_index,
        user_text=chunk_id,
        assistant_text="",
    )


def _cursor(tmp_path, *, suppresses_base: bool) -> dict:
    return {
        "transcript_path": str(tmp_path / "source.jsonl"),
        "observed_complete_offset": 1,
        "rewind_offset": 0,
        "rewind_turn_index": 0,
        "source_size": 1,
        "source_mtime_ns": 1,
        "observed_prefix_sha256": "digest",
        "latest_projected_timestamp": "",
        "last_attempt_at": "2026-08-30T00:00:00+00:00",
        "last_success_at": "2026-08-30T00:00:00+00:00",
        "suppresses_base": suppresses_base,
    }


def _store(tmp_path, *, base=(), tail=()):
    """Build an index dir: ``base`` is ``[(chunk_id, session_id)]``; ``tail`` is
    ``[(source_key, session_id, [chunk_id], suppresses_base)]``, one overlay replacement each."""
    index_dir = tmp_path / "index"
    index_dir.mkdir()
    db = RecallDB(index_dir / "recall.db")
    if base:
        db.save_chunks([_chunk(cid, sid, i) for i, (cid, sid) in enumerate(base)])
    for source_key, session_id, chunk_ids, suppresses in tail:
        db.replace_query_tail(
            source_key=source_key,
            session_id=session_id,
            rewind_offset=0,
            chunks=[_chunk(cid, session_id, i) for i, cid in enumerate(chunk_ids)],
            cursor=_cursor(tmp_path, suppresses_base=suppresses),
        )
    db.close()
    return index_dir


# (row name, base, tail, what a reader can see: True when at least one chunk is visible)
MATRIX = [
    ("empty", [], [], False),
    ("base only", [("a:0", "a"), ("a:1", "a")], [], True),
    ("visible tail only", [], [("src-a", "a", ["a:0"], False)], True),
    ("base all suppressed, no tail rows", [("a:0", "a"), ("a:1", "a")], [("src-a", "a", [], True)], False),
    ("base all suppressed, one tail row", [("a:0", "a")], [("src-a", "a", ["a:new"], True)], True),
    ("tail row replaces a base id", [("a:0", "a")], [("src-a", "b", ["a:0"], False)], True),
    ("one session suppressed, another untouched", [("a:0", "a"), ("b:0", "b")], [("src-a", "a", [], True)], True),
    (
        "suppressed session and the same ids in the tail",
        [("a:0", "a")],
        [("src-a", "a", ["a:0"], True)],
        True,
    ),
    (
        # the overlay row's session differs from the base row's: the base chunk is hidden twice (its own session is
        # suppressed AND its id is a visible overlay id), and chunk_count() used to subtract it twice
        "suppressed base session, same id in another session's tail",
        [("a:0", "a")],
        [("src-a", "a", [], True), ("src-b", "b", ["a:0"], False)],
        True,
    ),
    (
        # the tail row sits in a SUPPRESSED session and reuses a base id from another, untouched session: the reader
        # hides that base row (its id is an overlay id) and sees only the tail row; chunk_count() used to keep it
        "suppressed session's tail row reuses another session's base id",
        [("a:0", "a"), ("b:0", "b")],
        [("src-b", "b", ["a:0"], True)],
        True,
    ),
]


@pytest.mark.parametrize("name,base,tail,visible", MATRIX, ids=[row[0] for row in MATRIX])
def test_has_chunks_matches_what_a_reader_sees(tmp_path, name, base, tail, visible):
    index_dir = _store(tmp_path, base=base, tail=tail)
    sharded = ShardedRecallDB.open(index_dir)
    try:
        assert (len(sharded.load_chunks()) > 0) is visible, "fixture: the row's stated visibility"
        assert sharded.has_chunks() is visible
    finally:
        sharded.close()


@pytest.mark.parametrize("name,base,tail,visible", MATRIX, ids=[row[0] for row in MATRIX])
def test_has_chunks_agrees_with_the_old_question(tmp_path, name, base, tail, visible):
    """The question the caller used to ask, ``chunk_count() > 0``, gets the same answer on every store shape.

    Two shapes put a base chunk behind a suppressed session AND behind an overlay id. When the overlay row is in the
    SAME session the two hide sets coincide and ``chunk_count()`` was right; when it is in ANOTHER session
    ``chunk_count()`` subtracted the chunk twice and returned 0 with a chunk visible (the last row)."""
    index_dir = _store(tmp_path, base=base, tail=tail)
    sharded = ShardedRecallDB.open(index_dir)
    try:
        assert sharded.has_chunks() is (sharded.chunk_count() > 0)
    finally:
        sharded.close()


@pytest.mark.parametrize("name,base,tail,visible", MATRIX, ids=[row[0] for row in MATRIX])
def test_chunk_count_equals_the_reader_count(tmp_path, name, base, tail, visible):
    """The count itself, not only whether it is above zero: every shape's ``chunk_count()`` equals what a reader sees."""
    index_dir = _store(tmp_path, base=base, tail=tail)
    sharded = ShardedRecallDB.open(index_dir)
    try:
        assert sharded.chunk_count() == len(sharded.load_chunks())
    finally:
        sharded.close()


def test_has_chunks_does_not_read_the_tail_rows(tmp_path, monkeypatch):
    """The point of the method: with query-tail rows present it answers from their count and never lists them."""
    index_dir = _store(
        tmp_path,
        base=[("a:0", "a")],
        tail=[("src-b", "b", [f"b:{i}" for i in range(5)], False)],
    )
    calls: list[int] = []
    real = RecallDB.query_tail_chunk_refs
    monkeypatch.setattr(RecallDB, "query_tail_chunk_refs", lambda self: calls.append(1) or real(self))
    sharded = ShardedRecallDB.open(index_dir)
    try:
        assert sharded.has_chunks() is True
        assert calls == [], "has_chunks listed the query-tail rows"
        # control: the old question does list them, so the counter above can fail
        sharded.chunk_count()
        assert calls == [1], "control: chunk_count() reads the tail refs, so this counter is live"
    finally:
        sharded.close()


def test_loading_an_index_does_not_read_the_tail_rows(tmp_path, monkeypatch):
    """The witness for the stall: ``TranscriptIndex.load`` on a store with a query tail never lists the tail rows
    (it did, once per load, through ``db.chunk_count() > 0`` in ``TranscriptIndex.__init__``)."""
    index_dir = _store(
        tmp_path,
        base=[("a:0", "a"), ("a:1", "a")],
        tail=[("src-b", "b", [f"b:{i}" for i in range(5)], False)],
    )
    calls: list[int] = []
    real = RecallDB.query_tail_chunk_refs
    monkeypatch.setattr(RecallDB, "query_tail_chunk_refs", lambda self: calls.append(1) or real(self))
    index = TranscriptIndex.load(index_dir, use_embeddings=False)
    assert calls == [], "TranscriptIndex.load listed the query-tail rows"
    assert index._rowid_to_idx, "the rowid map is still built when the store has chunks"


def test_an_empty_store_builds_no_rowid_map(tmp_path):
    index_dir = _store(tmp_path)
    index = TranscriptIndex.load(index_dir, use_embeddings=False)
    assert not index._rowid_to_idx


def test_a_plain_recalldb_answers_has_chunks(tmp_path):
    """``TranscriptIndex`` also takes a monolithic ``RecallDB``; it needs the same method."""
    db = RecallDB(tmp_path / "recall.db")
    try:
        assert db.has_chunks() is False
        db.save_chunks([_chunk("a:0", "a")])
        assert db.has_chunks() is True
        assert (db.chunk_count() > 0) is True
    finally:
        db.close()

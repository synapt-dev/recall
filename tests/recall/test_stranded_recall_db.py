"""A store with an index.db, no data shards, and a recall.db beside it must not strand the recall.db rows.

``is_sharded()`` is only "index.db exists", so ``ShardedRecallDB`` opened an index.db with an empty data-shard
list and never opened the recall.db next to it: ``TranscriptIndex.load`` then saw the query tail alone. The rule
under test reads recall.db as a read-only base ONLY in that stranded state, and nowhere else.
"""

from __future__ import annotations

import hashlib
import sqlite3
from pathlib import Path

from synapt.recall.core import TranscriptChunk, TranscriptIndex
from synapt.recall.sharded_db import ShardedRecallDB
from synapt.recall.sharding import list_shards, split_monolithic_db
from synapt.recall.storage import RecallDB


def _chunk(chunk_id: str, session_id: str, turn_index: int) -> TranscriptChunk:
    return TranscriptChunk(
        id=chunk_id,
        session_id=session_id,
        timestamp=f"2025-01-{turn_index + 1:02d}T10:00:00Z",
        turn_index=turn_index,
        user_text=f"user {chunk_id}",
        assistant_text=f"assistant {chunk_id}",
    )


def _stranded_store(tmp_path: Path, n_chunks: int = 6) -> Path:
    """recall.db with n_chunks over two sessions, an index.db beside it, and no data shard."""
    d = tmp_path / "index"
    d.mkdir()
    db = RecallDB(d / "recall.db")
    db.save_chunks([_chunk(f"s{i % 2}:t{i // 2}", f"s{i % 2}", i // 2) for i in range(n_chunks)])
    db.close()
    RecallDB(d / "index.db").close()
    # Fixture control: this IS the stranded state, or every row below proves nothing.
    assert (d / "index.db").exists() and (d / "recall.db").exists()
    assert list_shards(d) == []
    return d


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _tail(index_dir: Path, session_id: str, chunk_ids: list[str], suppresses_base: bool) -> None:
    idx = RecallDB(index_dir / "index.db")
    cursor = {
        "transcript_path": str(index_dir / f"{session_id}.jsonl"),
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
    idx.replace_query_tail(
        source_key=f"{session_id}-source",
        session_id=session_id,
        rewind_offset=0,
        chunks=[_chunk(cid, session_id, 0) for cid in chunk_ids],
        cursor=cursor,
    )
    idx.close()


def test_stranded_recall_db_rows_are_loaded(tmp_path):
    d = _stranded_store(tmp_path, 6)
    index = TranscriptIndex.load(d)
    assert len(index.chunks) == 6
    assert {c.session_id for c in index.chunks} == {"s0", "s1"}


def test_open_readonly_twin_sees_the_stranded_rows(tmp_path):
    d = _stranded_store(tmp_path, 6)
    db = ShardedRecallDB.open_readonly(d)
    try:
        assert db.chunk_count() == 6
    finally:
        db.close()


def test_reading_the_stranded_recall_db_never_writes_it(tmp_path):
    d = _stranded_store(tmp_path, 6)
    before = _sha(d / "recall.db")
    TranscriptIndex.load(d)
    ShardedRecallDB.open(d).close()
    ShardedRecallDB.open_readonly(d).close()
    assert _sha(d / "recall.db") == before


def test_a_store_with_shards_counts_its_chunks_once_though_recall_db_is_beside_it(tmp_path):
    # split_monolithic_db preserves recall.db ("Delete it manually after verifying"). Reading it again would
    # double the count: this is the guard for Core's and synapt-dev's stores.
    d = tmp_path / "index"
    d.mkdir()
    db = RecallDB(d / "recall.db")
    db.save_chunks([_chunk(f"c{i}", "s-split", i) for i in range(25)])
    db.close()
    split_monolithic_db(d, threshold=10)
    assert (d / "recall.db").exists(), "fixture: the split must leave recall.db beside the shards"
    assert len(list_shards(d)) >= 2
    index = TranscriptIndex.load(d)
    assert len(index.chunks) == 25
    reader = ShardedRecallDB.open_readonly(d)
    try:
        assert reader.chunk_count() == 25
        assert reader.shard_count == len(list_shards(d))
    finally:
        reader.close()


def test_an_empty_recall_db_beside_an_index_db_loads_as_today_and_opens_nothing_extra(tmp_path):
    d = tmp_path / "index"
    d.mkdir()
    RecallDB(d / "recall.db").close()
    RecallDB(d / "index.db").close()
    assert list_shards(d) == []
    index = TranscriptIndex.load(d)
    assert len(index.chunks) == 0
    db = ShardedRecallDB.open_readonly(d)
    try:
        assert db.shard_count == 0
    finally:
        db.close()


def test_a_tail_chunk_with_the_same_id_shows_once_and_a_suppressing_tail_hides_that_session(tmp_path):
    d = _stranded_store(tmp_path, 6)          # s0:t0 s0:t1 s0:t2 and s1:t0 s1:t1 s1:t2
    _tail(d, "s0", ["s0:t0"], suppresses_base=False)   # same id as a recall.db row: shown once
    _tail(d, "s1", ["s1:new"], suppresses_base=True)   # replaces the whole session
    index = TranscriptIndex.load(d)
    ids = sorted(c.id for c in index.chunks)
    assert ids == ["s0:t0", "s0:t1", "s0:t2", "s1:new"], ids


def test_a_corrupt_recall_db_beside_an_index_db_loads_the_tail_as_today(tmp_path):
    d = _stranded_store(tmp_path, 6)
    (d / "recall.db").write_bytes(b"this is not a database" * 50)
    _tail(d, "s9", ["s9:t0"], suppresses_base=False)
    index = TranscriptIndex.load(d)
    assert [c.id for c in index.chunks] == ["s9:t0"]


def test_saving_embeddings_on_a_stranded_store_skips_the_read_only_base_and_does_not_raise(tmp_path):
    # The background embedding build opens the store writable, maps every loaded chunk to its rowid and saves
    # the vectors. The stranded recall.db rows are in that map (shard 1); writing them hits a read-only file.
    d = _stranded_store(tmp_path, 6)
    before = _sha(d / "recall.db")
    db = ShardedRecallDB.open(d)
    try:
        rowids = list(db.get_chunk_id_rowid_map().values())
        assert len(rowids) == 6, rowids          # fixture control: the base rows are in the map
        db.save_embeddings({rid: [0.1] * 384 for rid in rowids})   # must not raise
        assert db.get_embeddings(rowids) == {}   # nothing written to the base
    finally:
        db.close()
    assert _sha(d / "recall.db") == before


def test_a_rebuild_clears_the_read_only_mark_so_real_shards_take_embeddings(tmp_path):
    d = _stranded_store(tmp_path, 6)
    db = ShardedRecallDB.open(d)
    try:
        assert db._read_only_shards == frozenset({1})
        db.save_chunks([_chunk("n:t0", "n", 0), _chunk("n:t1", "n", 1)])
        assert db._read_only_shards == frozenset()
        rowids = list(db.get_chunk_id_rowid_map().values())
        assert len(rowids) == 2
        db.save_embeddings({rid: [0.2] * 384 for rid in rowids})
        assert len(db.get_embeddings(rowids)) == 2
    finally:
        db.close()


def test_saving_embeddings_on_a_stranded_store_with_a_query_tail_skips_the_tail_rows_too(tmp_path):
    # Tail chunks carry negative rowids (shard index -1). A stranded store has one data database, so grouping them
    # indexed _data_dbs[-2] and raised IndexError: the same build failure, on the store the change describes.
    d = _stranded_store(tmp_path, 6)
    _tail(d, "s9", ["s9:t0", "s9:t1"], suppresses_base=False)
    before = _sha(d / "recall.db")
    db = ShardedRecallDB.open(d)
    try:
        rowids = list(db.get_chunk_id_rowid_map().values())
        assert len(rowids) == 8 and any(r < 0 for r in rowids), rowids   # fixture control: the tail rows are in the map
        db.save_embeddings({rid: [0.1] * 384 for rid in rowids})   # must not raise
        assert db.get_embeddings([r for r in rowids if r > 0]) == {}
    finally:
        db.close()
    assert _sha(d / "recall.db") == before

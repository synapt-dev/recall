"""``sample_chunk_texts`` draws only from the data shards, so the query tail must not decide how many it draws.

On a sharded store it used ``chunk_count()`` as the divisor that apportions ``limit`` across shards. That total counts
the query-tail rows (which no shard holds and nothing here samples) and reads every one of them to compute it, so a
large tail both cost a full scan of the tail rows and shrank every shard's share, returning fewer texts than asked.
It now asks ``has_chunks()`` whether anything is visible and apportions by the shards' own counts.
"""

from __future__ import annotations

from pathlib import Path

from synapt.recall.sharded_db import ShardedRecallDB
from synapt.recall.sharding import list_shards
from synapt.recall.storage import RecallDB

from test_chunk_count_existence import _chunk, _cursor
from test_sharded_readers_see_shards import make_sharded_store_with_a_shard_only_session


def _index_db(index_dir: Path) -> RecallDB:
    return RecallDB(index_dir / "index.db" if (index_dir / "index.db").exists() else index_dir / "recall.db")


def _split_store(tmp_path, *, tail_rows: int = 0, hide_everything: bool = False) -> Path:
    """A 25-chunk store split across data shards, plus ``tail_rows`` query-tail rows in a session no shard holds."""
    index_dir = make_sharded_store_with_a_shard_only_session(legacy_copy=False, late=False)
    assert len(list_shards(index_dir)) >= 2, "fixture: the store must be split across several data shards"
    idx = _index_db(index_dir)
    try:
        if tail_rows:
            idx.replace_query_tail(
                source_key="src-tail",
                session_id="s-tail",
                rewind_offset=0,
                chunks=[_chunk(f"t:{i}", "s-tail", i) for i in range(tail_rows)],
                cursor=_cursor(tmp_path, suppresses_base=False),
            )
        if hide_everything:
            reader = ShardedRecallDB.open(index_dir)
            try:
                sessions = sorted({c.session_id for c in reader.load_chunks()})
            finally:
                reader.close()
            for k, session_id in enumerate(sessions):
                idx.replace_query_tail(
                    source_key=f"hide-{k}",
                    session_id=session_id,
                    rewind_offset=0,
                    chunks=[],
                    cursor=_cursor(tmp_path, suppresses_base=True),
                )
    finally:
        idx.close()
    return index_dir


def test_sampling_does_not_read_the_tail_rows(tmp_path, monkeypatch):
    index_dir = _split_store(tmp_path, tail_rows=200)
    calls: list[int] = []
    real = RecallDB.query_tail_chunk_refs
    monkeypatch.setattr(RecallDB, "query_tail_chunk_refs", lambda self: calls.append(1) or real(self))
    sharded = ShardedRecallDB.open(index_dir)
    try:
        assert sharded.sample_chunk_texts(limit=10)
        assert calls == [], "sample_chunk_texts listed the query-tail rows"
        # control: the old divisor does list them, so the counter above can fail
        sharded.chunk_count()
        assert calls == [1], "control: chunk_count() reads the tail refs, so this counter is live"
    finally:
        sharded.close()


def test_a_large_tail_does_not_shrink_the_sample(tmp_path):
    """Before: 200 tail rows inflated the divisor, every shard's share rounded down, and fewer than ``limit`` texts
    came back although the shards held enough."""
    index_dir = _split_store(tmp_path, tail_rows=200)
    sharded = ShardedRecallDB.open(index_dir)
    try:
        assert len(sharded.sample_chunk_texts(limit=20)) == 20
    finally:
        sharded.close()


def test_sampling_with_no_tail_is_unchanged(tmp_path):
    index_dir = _split_store(tmp_path)
    sharded = ShardedRecallDB.open(index_dir)
    try:
        assert len(sharded.sample_chunk_texts(limit=20)) == 20
        assert len(sharded.sample_chunk_texts(limit=100)) == 25, "limit above the store returns every chunk"
        assert sharded.sample_chunk_texts(limit=0) == []
    finally:
        sharded.close()


def test_everything_hidden_returns_nothing(tmp_path):
    """The existence test still answers "no visible chunk" even though the shards hold rows."""
    index_dir = _split_store(tmp_path, hide_everything=True)
    sharded = ShardedRecallDB.open(index_dir)
    try:
        assert sharded.has_chunks() is False, "fixture: every shard row is hidden"
        assert sharded.sample_chunk_texts(limit=20) == []
    finally:
        sharded.close()

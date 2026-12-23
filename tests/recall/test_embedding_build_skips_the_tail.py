"""A chunk-embedding build leaves out the side table's rows, which have no place to keep a vector.

The side table (query tail) holds what was said since the last build. Its rows were embedded at every start and the
vectors thrown away; on a store with one shard the write failed and the build with it; and a store with nothing but
side-table rows was marked as built, with the hash of no content.
"""

from __future__ import annotations

from unittest.mock import patch

import pytest

from synapt.recall.core import TranscriptChunk, TranscriptIndex
from synapt.recall.sharded_db import ShardedRecallDB
from synapt.recall.storage import EMBEDDING_DIM, RecallDB

_PROVIDER = "synapt.recall.embeddings.get_embedding_provider"


class _Provider:
    def __init__(self):
        self.texts: list[str] = []

    def embed(self, texts):
        self.texts.extend(texts)
        return [[0.5] * EMBEDDING_DIM for _ in texts]

    def embed_single(self, text):
        return [0.5] * EMBEDDING_DIM


def _chunk(session: str, turn: int) -> TranscriptChunk:
    return TranscriptChunk(id=f"{session}:{turn}", session_id=session, timestamp=f"2026-10-01T00:00:{turn:02d}Z",
                           turn_index=turn, user_text=f"{session} words {turn}", assistant_text="a reply")


def _store(path, shards: int):
    main = RecallDB(path / "index.db")
    main.replace_query_tail(
        source_key="k", session_id="tail", rewind_offset=0, chunks=[_chunk("tail", 0), _chunk("tail", 1)],
        cursor={"transcript_path": "x.jsonl", "observed_complete_offset": 1, "rewind_offset": 0,
                "rewind_turn_index": 0, "source_size": 1, "source_mtime_ns": 1, "observed_prefix_sha256": "",
                "last_attempt_at": "", "last_success_at": ""})
    main.close()
    for n in range(1, shards + 1):
        shard = RecallDB(path / f"data_{n:04d}.db")
        shard.save_chunks([_chunk(f"base{n}", 0), _chunk(f"base{n}", 1)])
        shard.close()
    return path


def _start(path):
    provider = _Provider()
    with patch(_PROVIDER, return_value=provider):
        index = TranscriptIndex.load(path, use_embeddings=True)
        thread = getattr(index, "_embedding_build_thread", None)
        if thread is not None:
            thread.join(30)
            assert not thread.is_alive()
    return index, provider


def _state(path):
    db = ShardedRecallDB.open(path)
    try:
        return db.get_metadata("embedding_hash"), db.content_hash(), db.embedded_chunk_count()
    finally:
        db.close()


def test_a_store_with_only_side_table_rows_builds_nothing_and_gets_no_mark(tmp_path):
    index, provider = _start(_store(tmp_path, 0))
    assert len(index.chunks) == 2  # control: the side table's rows are in the index
    assert provider.texts == []
    assert _state(tmp_path)[0] is None
    assert index._embedding_status != "active"


@pytest.mark.parametrize("shards", [1, 2])
def test_the_base_is_built_and_marked_beside_a_side_table(tmp_path, shards):
    index, provider = _start(_store(tmp_path, shards))
    assert len(index.chunks) == 2 * shards + 2  # control
    assert len(provider.texts) == 2 * shards and not [t for t in provider.texts if "tail" in t]
    mark, content, vectors = _state(tmp_path)
    assert mark == content and vectors == 2 * shards
    assert index._embedding_status == "active"
    assert index._embedding_progress in (None, (2 * shards, 2 * shards))


def test_a_wrong_mark_is_put_right_without_embedding_again(tmp_path):
    _start(_store(tmp_path, 2))
    db = ShardedRecallDB.open(tmp_path)
    db.set_metadata("embedding_hash", "e3b0c44298fc1c14")
    db.close()
    _, provider = _start(tmp_path)
    assert provider.texts == []
    mark, content, vectors = _state(tmp_path)
    assert mark == content and vectors == 4


@pytest.mark.parametrize("shards", [0, 1, 2])
def test_a_vector_for_a_side_table_row_is_not_written(tmp_path, shards):
    db = ShardedRecallDB.open(_store(tmp_path, shards))
    try:
        assert db.save_embeddings({-1: [0.5] * EMBEDDING_DIM}) == set()
        assert db.embedded_chunk_count() == 0
    finally:
        db.close()

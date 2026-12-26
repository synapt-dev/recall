"""A chunk-embedding build leaves out the side table's rows, which have no place to keep a vector.

The side table (query tail) holds what was said since the last build. Its rows were embedded at every start and the
vectors thrown away; on a store with one shard the write failed and the build with it; and a store with nothing but
side-table rows was marked as built, with the hash of no content.
"""

from __future__ import annotations

import threading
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
        index._ensure_embeddings_loaded()  # an opened store checks its text at the first search that needs the vectors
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


def test_a_fact_embedded_while_a_search_ran_is_seen_by_the_next_search(tmp_path):
    db = ShardedRecallDB.open(_store(tmp_path, 0))
    db.save_knowledge_nodes([{"id": "k1", "content": "owls like towers"}])
    db.close()
    inside, go = threading.Event(), threading.Event()

    class _Held(_Provider):
        def embed(self, texts):
            inside.set()
            assert go.wait(30)
            return super().embed(texts)

    with patch(_PROVIDER, return_value=_Held()):
        index = TranscriptIndex.load(tmp_path, use_embeddings=True)
        assert inside.wait(30)
        index._ensure_embeddings_loaded()  # what a search does while the build still works
        assert not index._knowledge_embeddings  # control: the fact has no vector yet
        go.set()
        index._embedding_build_thread.join(30)
        assert not index._embedding_build_thread.is_alive()
        index._ensure_embeddings_loaded()
    assert len(index._knowledge_embeddings) == 1


@pytest.mark.parametrize("side_table", [True, False])
def test_an_old_recall_db_that_is_only_read_is_not_embedded(tmp_path, side_table):
    if side_table:
        _store(tmp_path, 0)
    else:
        RecallDB(tmp_path / "index.db").close()
    old = RecallDB(tmp_path / "recall.db")
    old.save_chunks([_chunk("old", 0), _chunk("old", 1)])
    old.close()
    for _ in range(2):
        index, provider = _start(tmp_path)
        assert len(index.chunks) == (4 if side_table else 2)  # control: the old rows are in the index
        assert provider.texts == []
        assert index._embedding_status != "active"
        assert _state(tmp_path)[0] is None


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


def test_a_build_started_by_a_save_leaves_the_side_table_out(tmp_path):
    """`synapt build` makes the index before it saves the chunks, so the save starts the first vector build."""
    db = ShardedRecallDB.open(_store(tmp_path, 0))
    provider = _Provider()
    with patch(_PROVIDER, return_value=provider):
        index = TranscriptIndex([_chunk("base1", 0), _chunk("base1", 1)], use_embeddings=True, cache_dir=tmp_path, db=db)
        assert getattr(index, "_embedding_build_thread", None) is None  # control: nothing stored yet, nothing started
        index.save(tmp_path)
        index._embedding_build_thread.join(30)
        assert not index._embedding_build_thread.is_alive()
    assert len(provider.texts) == 2 and not [t for t in provider.texts if "tail" in t]
    assert index._embedding_progress == (2, 2)
    db.close()


@pytest.mark.parametrize("elsewhere", [True, False])
def test_the_progress_counts_the_base_from_the_first_moment(tmp_path, elsewhere):
    _store(tmp_path, 2)
    if elsewhere:
        db = ShardedRecallDB.open(tmp_path)
        assert db.claim_embedding_build("another process", 3600)
        db.close()
    with patch(_PROVIDER, return_value=_Provider()), \
            patch.object(TranscriptIndex, "_start_embedding_thread", return_value=False) as start:
        index = TranscriptIndex.load(tmp_path, use_embeddings=True)
    assert start.called is not elsewhere  # control: the case is the one it says
    assert index._embedding_status == "building"
    assert index._embedding_progress == (0, 4)


@pytest.mark.parametrize("shards, built, line", [
    (2, True, "Embeddings: 4 of 4 chunks; 2 newer ones get theirs after the next build"),
    (2, False, "Embeddings: not built (0 of 4 chunks; 2 newer ones get theirs after the next build); search is"),
    (0, False, "Embeddings: none yet; 2 newer ones get theirs after the next build"),
])
def test_the_stats_line_counts_the_chunks_that_can_hold_a_vector(tmp_path, monkeypatch, shards, built, line):
    from synapt.recall import server

    _store(tmp_path, shards)
    if built:
        _start(tmp_path)
    monkeypatch.setattr(server, "project_index_dir", lambda *a, **k: tmp_path)
    with patch(_PROVIDER, return_value=None):
        said = server.recall_stats()
    assert f"Chunks: {2 * shards + 2}\n" in said  # control: the count of chunks still holds the side table
    assert [row for row in said.splitlines() if row.startswith(line)], said


def test_the_stats_line_names_the_newer_ones_while_a_build_runs(tmp_path, monkeypatch):
    from synapt.recall import server

    db = ShardedRecallDB.open(_store(tmp_path, 2))
    assert db.claim_embedding_build("another process", 3600)
    db.close()
    monkeypatch.setattr(server, "project_index_dir", lambda *a, **k: tmp_path)
    with patch(_PROVIDER, return_value=None):
        said = server.recall_stats()
    assert "Embeddings: building, 0 of 4 chunks; 2 newer ones get theirs after the next build" in said.splitlines(), said

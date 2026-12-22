"""A rebuild keeps the vectors of chunks whose text did not change."""

from __future__ import annotations

import sqlite3
from unittest.mock import patch

import pytest

import synapt.recall.core as core_mod
import synapt.recall.sharding as sharding_mod
from synapt.recall.core import TranscriptChunk, TranscriptIndex
from synapt.recall.generations import current_generation_dir
from synapt.recall.sharded_db import ShardedRecallDB
from synapt.recall.sharding import list_shards
from synapt.recall.storage import RecallDB

_PROVIDER = "synapt.recall.embeddings.get_embedding_provider"


class _Provider:
    """384-wide vectors; records every batch text and can fail on the Nth batch."""

    def __init__(self, fail_on: int | None = None):
        self.texts: list[str] = []
        self.batches = 0
        self.fail_on = fail_on

    def embed(self, texts):
        self.batches += 1
        if self.batches == self.fail_on:
            raise RuntimeError("interrupted")
        self.texts.extend(texts)
        return [[0.1 + 0.01 * (len(t) % 7)] * 384 for t in texts]

    def embed_single(self, text):
        return [0.1] * 384


def _chunks(n, changed: int | None = None):
    return [
        TranscriptChunk(
            id=f"s:t{i}", session_id="s", timestamp=f"2026-10-01T00:00:{i:02d}", turn_index=i,
            user_text=f"question {i}" + (" edited" if i == changed else ""), assistant_text=f"answer {i}",
        )
        for i in range(n)
    ]


@pytest.fixture
def store(tmp_path, monkeypatch):
    """A published sharded store: 7 chunks in 3 shards, batches of 2."""
    monkeypatch.setattr(sharding_mod, "SHARD_CHUNK_THRESHOLD", 3)
    monkeypatch.setattr(core_mod, "EMBED_BATCH", 2)
    RecallDB(tmp_path / "index.db").close()
    db = ShardedRecallDB.open(tmp_path)
    db.save_chunks(_chunks(7))
    db.close()
    return tmp_path


def _build(index_dir, provider):
    with patch(_PROVIDER, return_value=provider):
        index = TranscriptIndex.load(index_dir, use_embeddings=True)
        thread = getattr(index, "_embedding_build_thread", None)
        if thread is not None:
            thread.join(30)
            assert not thread.is_alive()
    return index


def _vectors(path) -> int:
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        return conn.execute("SELECT count(embedding) FROM chunks").fetchone()[0]
    finally:
        conn.close()


def _current(index_dir) -> list[int]:
    return [_vectors(p) for p in list_shards(current_generation_dir(index_dir))]


def _flat(index_dir) -> list[int]:
    return [_vectors(p) for p in list_shards(index_dir)]


def test_a_rebuild_keeps_the_vectors_of_unchanged_chunks_only(store):
    _build(store, _Provider())
    db = ShardedRecallDB.open(store)
    db.save_chunks(_chunks(8, changed=1))
    db.close()
    assert _current(store) == _flat(store) == [2, 3, 1]


def test_a_monolithic_save_drops_the_vector_of_a_changed_chunk(tmp_path):
    db = RecallDB(tmp_path / "recall.db")
    db.save_chunks(_chunks(3))
    db.save_embeddings({r: [0.1] * 384 for r in (1, 2, 3)})
    db.save_chunks(_chunks(3, changed=1))
    kept = db._conn.execute("SELECT id FROM chunks WHERE embedding IS NOT NULL ORDER BY id").fetchall()
    assert [r[0] for r in kept] == ["s:t0", "s:t2"]
    db.close()

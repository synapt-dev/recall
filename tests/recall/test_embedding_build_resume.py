"""A chunk-embedding build embeds only what has no vector, mirrors each changed shard once, and a rebuild keeps the
vectors of chunks whose text did not change."""

from __future__ import annotations

import shutil
import sqlite3
from pathlib import Path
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
        index._ensure_embeddings_loaded()  # an opened store checks its text at the first search that needs the vectors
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


def _stored_hash(index_dir):
    db = ShardedRecallDB.open(index_dir)
    try:
        return db.get_metadata("embedding_hash"), db.content_hash()
    finally:
        db.close()


def _count_copies(monkeypatch) -> list[str]:
    copies: list[str] = []
    real = shutil.copyfile

    def counting(src, dst, *a, **k):
        copies.append(Path(src).name)
        return real(src, dst, *a, **k)

    monkeypatch.setattr(shutil, "copyfile", counting)
    return copies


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
    db.set_metadata("embedding_hash", "before")
    db.save_chunks(_chunks(3, changed=1))
    kept = db._conn.execute("SELECT id FROM chunks WHERE embedding IS NOT NULL ORDER BY id").fetchall()
    assert [r[0] for r in kept] == ["s:t0", "s:t2"]
    assert db.get_metadata("embedding_hash") is None, "a dropped embedding left the hash saying all is built"
    db.close()


def test_a_build_copies_each_shard_once(store, monkeypatch):
    copies = _count_copies(monkeypatch)
    _build(store, _Provider())
    assert sorted(copies) == ["data_001.db", "data_002.db", "data_003.db"]
    assert _current(store) == _flat(store) == [3, 3, 1]


def test_an_interrupted_build_resumes_with_only_the_rest(store):
    first = _Provider(fail_on=3)
    _build(store, first)
    assert sum(_current(store)) == 4
    assert _flat(store) == _current(store), "an interrupted build leaves the mirror behind"
    second = _Provider()
    _build(store, second)
    assert len(second.texts) == 3 and not set(second.texts) & set(first.texts), second.texts
    assert _current(store) == _flat(store) == [3, 3, 1]
    stored, current = _stored_hash(store)
    assert stored == current
    third = _build(store, _Provider())
    assert getattr(third, "_embedding_build_thread", None) is None, "a finished build was started again"


def test_a_stale_hash_with_every_vector_present_embeds_nothing_and_records_the_hash(store, monkeypatch):
    _build(store, _Provider())
    db = ShardedRecallDB.open(store)
    db.set_metadata("embedding_hash", "e3b0c44298fc1c14")
    db.close()
    copies = _count_copies(monkeypatch)
    again = _Provider()
    _build(store, again)
    assert again.texts == [] and copies == []
    stored, current = _stored_hash(store)
    assert stored == current


def test_a_mirror_left_behind_by_a_killed_build_is_synced_by_the_next_one(store, monkeypatch):
    """A killed process never reaches its end-of-build sync: shard 1 has vectors the mirror does not."""
    db = ShardedRecallDB.open(store)
    db.save_embeddings({ShardedRecallDB._encode_chunk_rowid(1, r): [0.1] * 384 for r in (1, 2, 3)}, mirror=False)
    db.close()
    assert _current(store) == [3, 0, 0] and _flat(store) == [0, 0, 0]
    copies = _count_copies(monkeypatch)
    _build(store, _Provider())
    assert _current(store) == _flat(store) == [3, 3, 1]
    assert sorted(copies) == ["data_001.db", "data_002.db", "data_003.db"]


def test_the_build_after_a_rebuild_embeds_only_the_changed_and_new(store):
    _build(store, _Provider())
    db = ShardedRecallDB.open(store)
    db.save_chunks(_chunks(8, changed=1))
    db.close()
    after = _Provider()
    _build(store, after)
    assert sorted(t.split("\n")[0] for t in after.texts) == ["question 1 edited", "question 7"]
    assert _current(store) == _flat(store) == [3, 3, 2]


def test_a_resume_with_one_pending_shard_copies_that_shard_only(store, monkeypatch):
    _build(store, _Provider())
    shard = list_shards(current_generation_dir(store))[1]
    conn = sqlite3.connect(shard)
    conn.execute("UPDATE chunks SET embedding = NULL WHERE rowid = 1")
    conn.commit()
    conn.close()
    db = ShardedRecallDB.open(store)
    db.set_metadata("embedding_hash", "stale")
    db.close()
    copies = _count_copies(monkeypatch)
    _build(store, _Provider())
    assert copies == ["data_002.db"]
    assert _current(store) == _flat(store) == [3, 3, 1]


@pytest.mark.parametrize("field,value", [
    ("tools_used", ["Bash"]), ("files_touched", ["a.py"]), ("date_text", "1 October 2026"),
])
def test_a_change_outside_the_content_hash_is_embedded_again(store, field, value):
    _build(store, _Provider())
    chunks = _chunks(7)
    setattr(chunks[1], field, value)
    db = ShardedRecallDB.open(store)
    db.save_chunks(chunks)
    db.close()
    assert sum(_current(store)) == 6
    _build(store, _Provider())
    assert _current(store) == _flat(store) == [3, 3, 1]

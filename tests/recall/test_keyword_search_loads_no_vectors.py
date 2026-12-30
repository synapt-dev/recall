"""A keyword-only search has no query vector, so it must not read the stored ones.

Loading them was most of a first search on a large store (about 23 of 29.5 seconds for 182,611 vectors). Each of
the three search paths has its own gate, so each has its own row here.
"""

from pathlib import Path
from unittest.mock import patch

import pytest

from synapt.recall.core import TranscriptChunk, TranscriptIndex
from synapt.recall.storage import EMBEDDING_DIM, RecallDB


def _emb(seed: float) -> list[float]:
    return [seed * (1 + (i % 7) * 0.1) for i in range(EMBEDDING_DIM)]


class _Provider:
    def embed(self, texts):
        return [_emb(3.0) for _ in texts]

    def embed_single(self, text):
        return _emb(3.0)


SEARCHES = {
    "whole store": lambda index: index.lookup("harbour", max_chunks=3),
    "newest sessions": lambda index: index.lookup("harbour", max_chunks=3, max_sessions=2),
    "saved knowledge": lambda index: index._search_knowledge("harbour"),
}


@pytest.fixture
def store(tmp_path):
    db = RecallDB(Path(tmp_path) / "recall.db")
    chunks = [
        TranscriptChunk(
            id=f"chunk_{i}", session_id="s", timestamp=f"2026-01-01T00:{i:02d}:00Z", turn_index=i,
            user_text=f"note {i} about the harbour", assistant_text=f"reply {i}", tools_used=[], files_touched=[],
        )
        for i in range(4)
    ]
    db.save_chunks(chunks)
    db.save_embeddings({r: _emb(float(r)) for r in range(1, 5)})
    db.save_knowledge_nodes([
        {
            "id": "kn-1", "content": "The harbour opens at six", "category": "fact", "confidence": 0.9,
            "status": "active", "created_at": "2026-01-01T00:00:00Z", "updated_at": "2026-01-01T00:00:00Z",
        }
    ])
    db.set_metadata("embedding_hash", TranscriptIndex(chunks, db=db, use_embeddings=False)._content_hash())
    yield db, chunks
    db.close()


def _index(store, provider):
    db, chunks = store
    index = TranscriptIndex(chunks, db=db, use_embeddings=provider is not None, lazy_chunks=True)
    index._embed_provider = provider
    return index


@pytest.mark.parametrize("name", SEARCHES)
def test_a_keyword_search_reads_no_vectors(store, name):
    index = _index(store, None)
    with (
        patch.object(index, "_ensure_embeddings_loaded", wraps=index._ensure_embeddings_loaded) as load,
        patch.object(index, "_ensure_knowledge_embeddings_loaded", wraps=index._ensure_knowledge_embeddings_loaded) as kn,
    ):
        assert SEARCHES[name](index), "the search must find the word, or the row proves nothing"
    assert load.call_count == 0 and kn.call_count == 0
    assert index._emb_matrix is None


@pytest.mark.parametrize("name", SEARCHES)
def test_a_semantic_search_still_reads_them(store, name):
    index = _index(store, _Provider())
    assert SEARCHES[name](index)
    assert index._knowledge_seen_generation == 0
    if name == "saved knowledge":
        # A search over facts reads the knowledge vectors alone; the chunk vectors wait for a search that needs them.
        assert index._emb_matrix is None and not index._embeddings_loaded
    else:
        assert index._emb_matrix is not None and len(index._emb_rowids) == 4


def test_a_provider_that_arrives_later_is_used(store):
    """A first embedding build can finish between two searches of one process."""
    index = _index(store, None)
    index.lookup("harbour", max_chunks=3)
    assert not index._embeddings_loaded
    index._embed_provider = _Provider()
    index._embeddings_generation += 1  # as a finished build does; it also retires the cached answer
    index.lookup("harbour", max_chunks=3)
    assert index._embeddings_loaded and len(index._emb_rowids) == 4

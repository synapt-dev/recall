"""Chunk embeddings are held once: the numpy matrix, not also a dict of Python float lists built from it.

The dict held about nine times the matrix's memory (969 MB beside 104 MB at 65k 384-dim chunks). These rows pin
that the dict is not built when the matrix loads, that semantic search still runs on the matrix alone, and that
its results match the dict path (no numpy), which stays for that case.
"""

import sqlite3
import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest

from synapt.recall.storage import EMBEDDING_DIM, RecallDB

N = 6


def _emb(seed: float) -> list[float]:
    return [seed * (1 + (i % 7) * 0.1) + (i % 5) * 0.01 * seed for i in range(EMBEDDING_DIM)]


class _Provider:
    def embed(self, texts):
        return [_emb(3.0) for _ in texts]

    def embed_single(self, text):
        return _emb(3.0)


@pytest.fixture
def index_parts(tmp_path):
    from synapt.recall.core import TranscriptChunk, TranscriptIndex

    db = RecallDB(Path(tmp_path) / "recall.db")
    chunks = [
        TranscriptChunk(
            id=f"chunk_{i}", session_id="s", timestamp=f"2026-01-01T00:{i:02d}:00Z", turn_index=i,
            user_text=f"note {i} about the harbour", assistant_text=f"reply {i}", tools_used=[], files_touched=[],
        )
        for i in range(N)
    ]
    db.save_chunks(chunks)
    db.save_embeddings({r: _emb(float(r)) for r in range(1, N + 1)})
    db.set_metadata("embedding_hash", TranscriptIndex(chunks, db=db, use_embeddings=False)._content_hash())
    yield db, chunks
    db.close()


def _index(db, chunks):
    from synapt.recall.core import TranscriptIndex

    index = TranscriptIndex(chunks, db=db, use_embeddings=True, lazy_chunks=True)
    index._embed_provider = _Provider()
    return index


def test_the_dict_is_not_built_when_the_matrix_loads(index_parts):
    db, chunks = index_parts
    index = _index(db, chunks)
    index._ensure_embeddings_loaded()
    assert index._emb_matrix is not None and index._emb_matrix.shape == (N, EMBEDDING_DIM)
    assert index._all_embeddings == {}
    assert index._has_chunk_embeddings()


def test_semantic_search_runs_on_the_matrix_alone(index_parts):
    """The gates read the matrix: with no dict, the embedding leg of a lookup still runs."""
    import synapt.recall.hybrid as hybrid

    db, chunks = index_parts
    index = _index(db, chunks)
    with patch.object(hybrid, "embedding_search_numpy", wraps=hybrid.embedding_search_numpy) as numpy_search:
        index.lookup("harbour", max_chunks=3)
    assert numpy_search.call_count >= 1
    assert index._all_embeddings == {}


def test_results_match_the_dict_path(index_parts):
    """The no-numpy path (the dict loader) and the matrix path answer a lookup the same way."""
    db, chunks = index_parts
    matrix_index = _index(db, chunks)
    from_matrix = matrix_index.lookup("harbour", max_chunks=3)

    dict_index = _index(db, chunks)
    with patch.object(db, "get_all_embeddings_numpy", side_effect=ImportError("no numpy")):
        dict_index._ensure_embeddings_loaded()
    assert dict_index._emb_matrix is None and len(dict_index._all_embeddings) == N  # the control: the dict path ran
    from_dict = dict_index.lookup("harbour", max_chunks=3)
    assert from_matrix == from_dict


def test_an_empty_matrix_is_no_embeddings(index_parts):
    db, chunks = index_parts
    index = _index(db, chunks)
    import numpy as np

    with patch.object(db, "get_all_embeddings_numpy", return_value=(np.zeros((0, EMBEDDING_DIM), np.float32), [])):
        index._ensure_embeddings_loaded()
    assert not index._has_chunk_embeddings()


def test_semantic_search_runs_on_the_matrix_alone_in_a_session_limited_lookup(index_parts):
    """The session-limited (max_sessions) search has its own gate; it reads the matrix too."""
    import synapt.recall.hybrid as hybrid

    db, chunks = index_parts
    index = _index(db, chunks)
    with patch.object(hybrid, "embedding_search_numpy", wraps=hybrid.embedding_search_numpy) as numpy_search:
        index.lookup("harbour", max_chunks=3, max_sessions=2)
    assert numpy_search.call_count >= 1
    assert index._all_embeddings == {}


@pytest.fixture
def two_session_parts(tmp_path):
    """Chunks in two sessions with identical vectors, so every chunk has a cross-session neighbour at similarity 1."""
    from synapt.recall.core import TranscriptChunk, TranscriptIndex

    db = RecallDB(Path(tmp_path) / "recall.db")
    chunks = [
        TranscriptChunk(
            id=f"s{i % 2}:t{i}", session_id=f"s{i % 2}", timestamp=f"2026-01-0{1 + i % 2}T00:{i:02d}:00Z",
            turn_index=i, user_text=f"note {i} about the harbour", assistant_text=f"reply {i}",
            tools_used=[], files_touched=[],
        )
        for i in range(4)
    ]
    db.save_chunks(chunks)
    db.save_embeddings({r: _emb(1.0) for r in range(1, 5)})
    db.set_metadata("embedding_hash", TranscriptIndex(chunks, db=db, use_embeddings=False)._content_hash())
    yield db, chunks
    db.close()


def test_cross_session_links_run_on_the_matrix_alone(two_session_parts):
    """The cross-links gate reads the matrix: with no dict, links are still built."""
    db, chunks = two_session_parts
    index = _index(db, chunks)
    index._ensure_embeddings_loaded()
    assert index._all_embeddings == {} and index._emb_matrix is not None
    assert index.build_cross_session_links() > 0


def test_semantic_search_is_reported_available_on_the_matrix_alone(index_parts):
    """The has_emb flag reads the matrix: with no dict, a lookup does not report semantic search as unavailable."""
    from synapt.recall.core import TranscriptIndex

    db, chunks = index_parts
    index = _index(db, chunks)
    seen = []
    real = TranscriptIndex._apply_threshold_with_diagnostics

    def spy(self, *args, **kwargs):
        seen.append(kwargs.get("embeddings_available"))
        return real(self, *args, **kwargs)

    with patch.object(TranscriptIndex, "_apply_threshold_with_diagnostics", spy):
        index.lookup("harbour", max_chunks=3)
    assert index._all_embeddings == {}
    assert seen and seen[0] is True, seen


def test_one_bad_vector_is_skipped_not_a_fall_to_the_dict(index_parts, caplog):
    """A stored vector of the wrong size used to make the numpy load raise, and the fallback then held every
    vector as Python float lists. Now that row is skipped and said so; the rest load as the matrix."""
    import logging

    db, chunks = index_parts
    db._conn.execute("UPDATE chunks SET embedding = ? WHERE rowid = 3", (b"\x00" * 12,))
    db._conn.commit()
    index = _index(db, chunks)
    with caplog.at_level(logging.WARNING, logger="synapt.recall.storage"):
        index._ensure_embeddings_loaded()
    assert index._emb_matrix is not None and index._emb_matrix.shape == (N - 1, EMBEDDING_DIM)
    assert 3 not in index._emb_rowids
    assert index._all_embeddings == {}
    assert any("skipped 1 chunk embedding" in r.getMessage() for r in caplog.records), caplog.records


def test_any_other_numpy_load_failure_falls_back_and_says_so(index_parts, caplog):
    """The dict fallback stays for safety, but a failure that is not a missing numpy is now logged."""
    import logging

    db, chunks = index_parts
    index = _index(db, chunks)
    with patch.object(db, "get_all_embeddings_numpy", side_effect=sqlite3.OperationalError("disk said no")):
        with caplog.at_level(logging.WARNING, logger="synapt.recall"):
            index._ensure_embeddings_loaded()
    assert index._emb_matrix is None and len(index._all_embeddings) == N
    assert any("numpy embedding load failed" in r.getMessage() and "disk said no" in r.getMessage()
               for r in caplog.records), caplog.records


def test_a_missing_numpy_falls_back_quietly(index_parts, caplog):
    """The control: no numpy is the expected case for the dict path, so it logs nothing."""
    import logging

    db, chunks = index_parts
    index = _index(db, chunks)
    with patch.object(db, "get_all_embeddings_numpy", side_effect=ImportError("no numpy")):
        with caplog.at_level(logging.WARNING, logger="synapt.recall"):
            index._ensure_embeddings_loaded()
    assert len(index._all_embeddings) == N
    assert not any("numpy embedding load failed" in r.getMessage() for r in caplog.records)

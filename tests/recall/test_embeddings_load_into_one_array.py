"""The stored vectors are read straight into one array, on a single store and on a split one.

The load used to hold them up to four times at its peak: every row, a matrix for each shard, the kept part of each,
and the joined matrix.
"""

from __future__ import annotations

import tracemalloc

import pytest

np = pytest.importorskip("numpy")

from synapt.recall.core import TranscriptChunk
from synapt.recall.sharded_db import ShardedRecallDB
from synapt.recall.storage import EMBEDDING_DIM, RecallDB

ROWS = 1500  # in each of two sessions: enough for the vectors to outweigh everything else in the load


def _vector(n: int) -> list[float]:
    return [float(n)] * EMBEDDING_DIM


def _fill(path, session: str, first: int, rows: int = ROWS) -> None:
    db = RecallDB(path)
    db.save_chunks([
        TranscriptChunk(id=f"{session}:{i}", session_id=session, timestamp="2026-01-01T00:00:00Z", turn_index=i,
                        user_text="words", assistant_text="")
        for i in range(rows)
    ])
    db.save_embeddings({i + 1: _vector(first + i) for i in range(rows)})
    db.close()


@pytest.fixture(params=["one file", "split"])
def store(request, tmp_path):
    if request.param == "one file":
        _fill(tmp_path / "recall.db", "a", 0, 2 * ROWS)
    else:
        RecallDB(tmp_path / "index.db").close()
        _fill(tmp_path / "data_0001.db", "a", 0)
        _fill(tmp_path / "data_0002.db", "b", ROWS)
    db = ShardedRecallDB.open(tmp_path)
    yield db
    db.close()


def test_every_vector_comes_back_under_its_own_rowid(store):
    matrix, rowids = store.get_all_embeddings_numpy()
    assert matrix.shape == (2 * ROWS, EMBEDDING_DIM) and matrix.dtype == np.float32
    assert len(set(rowids)) == 2 * ROWS
    chunks = store.load_chunks_by_rowids(rowids)
    for row, rowid in zip(matrix, rowids):
        chunk = chunks[rowid]
        assert (row == chunk.turn_index + (ROWS if chunk.session_id == "b" else 0)).all()


def test_the_load_holds_the_vectors_once(store):
    size = 2 * ROWS * EMBEDDING_DIM * 4
    tracemalloc.start()
    try:
        matrix, _ = store.get_all_embeddings_numpy()
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert matrix.nbytes == size
    assert size <= peak < 1.5 * size  # the lower bound is the control: numpy's memory is counted


def test_a_session_the_side_table_replaces_is_left_out(store, monkeypatch):
    monkeypatch.setattr(store, "_suppressed_base_sessions", lambda: {"a"})
    matrix, rowids = store.get_all_embeddings_numpy()
    assert {c.session_id for c in store.load_chunks_by_rowids(rowids).values()} == ({"b"} if store._data_dbs else set())
    assert len(matrix) == len(rowids) == (ROWS if store._data_dbs else 0)
    assert matrix.shape[1] == EMBEDDING_DIM


@pytest.mark.parametrize("counted", [0, 10, 5000])
def test_rows_that_change_after_the_count_are_still_right(tmp_path, monkeypatch, counted):
    _fill(tmp_path / "recall.db", "a", 0, 40)
    db = RecallDB(tmp_path / "recall.db")
    try:
        monkeypatch.setattr(db, "embedding_row_count", lambda: counted)
        matrix, rowids = db.get_all_embeddings_numpy()
    finally:
        db.close()
    assert matrix.shape == (40, EMBEDDING_DIM) and [int(row[0]) + 1 for row in matrix] == rowids

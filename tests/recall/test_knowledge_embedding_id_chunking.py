"""RecallDB.get_knowledge_embeddings_by_ids chunks its ids, so no statement carries more than 500 placeholders.

The method used to put every requested id in ONE ``IN (?, ?, ...)`` statement. SQLite builds compiled with the
historical 999 variable limit refuse that statement above 999 ids, and its two callers (the co-retrieval detector and
the closest-node note a fresh save appends) wrap the read in a best-effort ``except`` that turns the raise into "no
conflicts" and "no note": a silent miss. These rows count the placeholders of every statement the method executes, so
they need no particular SQLite build (``Connection.setlimit`` needs Python 3.11 and recall supports 3.10).
"""
from __future__ import annotations

import math
import types
from pathlib import Path

import pytest

from synapt.recall.core import TranscriptChunk, closest_save_neighbor_note
from synapt.recall.sharded_db import ShardedRecallDB
from synapt.recall.storage import EMBEDDING_DIM, RecallDB

CHUNK = 500


def _vec(i: int) -> list[float]:
    # i / 1024 is exact in float32, so a stored vector reads back equal to the one written.
    return [i / 1024.0, 1.0] + [0.0] * (EMBEDDING_DIM - 2)


def _node(i: int, *, content: str | None = None, category: str = "fact") -> dict:
    return {
        "id": f"n{i}",
        "content": content if content is not None else f"unique subject number {i} word{i}",
        "category": category,
        "status": "active",
        "confidence": 0.9,
        "lineage_id": "",
    }


class _Spy:
    """A stand-in for sqlite3.Connection that records every statement and its parameters."""

    def __init__(self, conn):
        self._c = conn
        self.calls: list[tuple[str, tuple]] = []

    def execute(self, sql, params=()):
        self.calls.append((sql, tuple(params)))
        return self._c.execute(sql, params)

    def __getattr__(self, name):
        return getattr(self._c, name)

    def lookups(self) -> list[int]:
        """The parameter count of every by-id lookup on the knowledge table, in order."""
        return [len(p) for s, p in self.calls if "FROM knowledge" in s and " IN (" in s]


def _store(tmp_path: Path, n: int, *, no_vector: frozenset[int] = frozenset()) -> RecallDB:
    db = RecallDB(tmp_path / "recall.db")
    db.save_knowledge_nodes([_node(i) for i in range(n)])
    for i in range(n):
        if i in no_vector:
            continue
        rowid = db.get_knowledge_rowid(f"n{i}")
        assert rowid is not None
        db.save_knowledge_embeddings({rowid: _vec(i)})
    return db


def test_1200_ids_never_put_more_than_500_placeholders_in_one_statement(tmp_path):
    db = _store(tmp_path, 1200)
    spy = _Spy(db._conn)
    db._conn = spy
    try:
        got = db.get_knowledge_embeddings_by_ids([f"n{i}" for i in range(1200)])
    finally:
        db._conn = spy._c
        db.close()
    sizes = spy.lookups()
    assert sizes, "the method ran no by-id lookup at all"
    assert max(sizes) <= CHUNK, f"one statement carried {max(sizes)} placeholders (statements: {sizes})"
    assert sizes == [500, 500, 200], sizes
    assert got == {f"n{i}": _vec(i) for i in range(1200)}


@pytest.mark.parametrize("n", [1, 499, 500, 501, 1000, 1001])
def test_statement_count_is_the_ceiling_of_ids_over_500(tmp_path, n):
    db = _store(tmp_path, n)
    spy = _Spy(db._conn)
    db._conn = spy
    try:
        got = db.get_knowledge_embeddings_by_ids([f"n{i}" for i in range(n)])
    finally:
        db._conn = spy._c
        db.close()
    sizes = spy.lookups()
    assert len(sizes) == math.ceil(n / CHUNK), sizes
    assert max(sizes) <= CHUNK, sizes
    assert sum(sizes) == n, sizes
    assert len(got) == n


def test_the_filters_hold_on_each_side_of_a_chunk_boundary(tmp_path):
    """A superseded node, a corrupt blob, a node with no vector and an unknown id sit in the second and third
    chunks; each is dropped exactly as the one-statement read dropped it, and every other id comes back."""
    db = _store(tmp_path, 1150, no_vector=frozenset({1100}))
    db._conn.execute("UPDATE knowledge SET status = 'superseded' WHERE id = ?", ("n650",))
    db._conn.execute("UPDATE knowledge SET embedding = ? WHERE id = ?", (b"\x01\x02", "n700"))
    db._conn.commit()
    ids = [f"n{i}" for i in range(1150)] + ["no-such-node"]
    try:
        got = db.get_knowledge_embeddings_by_ids(ids)
    finally:
        db.close()
    expected = {f"n{i}": _vec(i) for i in range(1150) if i not in (650, 700, 1100)}
    assert got == expected
    assert "n650" not in got and "n700" not in got and "n1100" not in got and "no-such-node" not in got


def test_a_repeated_id_comes_back_once_and_the_empty_list_reads_nothing(tmp_path):
    db = _store(tmp_path, 3)
    spy = _Spy(db._conn)
    db._conn = spy
    try:
        got = db.get_knowledge_embeddings_by_ids(["n0", "n0", "n1", "n0"])
        empty = db.get_knowledge_embeddings_by_ids([])
    finally:
        db._conn = spy._c
        db.close()
    assert got == {"n0": _vec(0), "n1": _vec(1)}
    assert empty == {}
    assert len(spy.lookups()) == 1, "an empty id list must not run a statement"


def test_the_sharded_proxy_answers_from_index_db_in_chunks(tmp_path, monkeypatch):
    """A sharded store: knowledge lives in index.db, chunk text in two data shards (the shard size is lowered so
    four chunks make two). The proxy forwards the read to index.db, so the same chunking must hold through it,
    whichever shards the chunks sit in."""
    monkeypatch.setattr("synapt.recall.sharding.SHARD_CHUNK_THRESHOLD", 2)
    index_dir = tmp_path / "index"
    index_dir.mkdir()
    RecallDB(index_dir / "index.db").close()
    db = ShardedRecallDB.open(index_dir)
    try:
        db.save_chunks([
            TranscriptChunk(
                id=f"s{q}:t{j}", session_id=f"s{q}", timestamp=f"2026-0{q + 2}-10T00:0{j}:00Z", turn_index=j,
                user_text=f"question {q} {j}", assistant_text=f"answer {q} {j}",
            )
            for q in range(2)
            for j in range(2)
        ])
        assert len(db._data_dbs) == 2, f"fixture made {len(db._data_dbs)} data shard(s), not two"
        db._index.save_knowledge_nodes([_node(i) for i in range(1200)])
        for i in range(1200):
            db.save_knowledge_embeddings({db.get_knowledge_rowid(f"n{i}"): _vec(i)})
        spy = _Spy(db._index._conn)
        db._index._conn = spy
        try:
            got = db.get_knowledge_embeddings_by_ids([f"n{i}" for i in range(1200)])
        finally:
            db._index._conn = spy._c
    finally:
        db.close()
    assert max(spy.lookups()) <= CHUNK, spy.lookups()
    assert got == {f"n{i}": _vec(i) for i in range(1200)}


def test_the_closest_node_note_reads_a_large_category_in_chunks(tmp_path):
    """The save-time note asks for every same-category node's vector at once. With 1,200 such nodes it must not
    build one 1,200-placeholder statement, and a repeat of the LAST node's text is still named."""
    db = _store(tmp_path, 1200)
    spy = _Spy(db._conn)
    db._conn = spy
    new = types.SimpleNamespace(
        id="fresh", category="fact", lineage_id="", content=_node(1199)["content"],
    )
    try:
        note = closest_save_neighbor_note(db, new, _vec(5))
    finally:
        db._conn = spy._c
        db.close()
    sizes = spy.lookups()
    assert sizes and max(sizes) <= CHUNK, sizes
    assert "Existing node n1199 already says this" in note, note


def test_a_node_saved_before_any_provider_existed_is_still_named_as_the_repeat(tmp_path):
    """Earlier node A was saved with NO provider, so it has no stored vector. A later save WITH a provider and the
    same text under a new id must still name A: a node without a vector is kept in the pool, because only the
    repeat line can name it."""
    db = RecallDB(tmp_path / "recall.db")
    text = "the nightly scheduler writes hourly metrics to the shared sink"
    db.save_knowledge_nodes([_node(0, content=text)])
    try:
        assert db.get_knowledge_embeddings_by_ids(["n0"]) == {}, "fixture: n0 must have no stored vector"
        later = types.SimpleNamespace(id="later", category="fact", lineage_id="", content=text)
        note = closest_save_neighbor_note(db, later, _vec(3))
    finally:
        db.close()
    assert "Existing node n0 already says this" in note, note
    assert "save with node_id='n0'" in note, note

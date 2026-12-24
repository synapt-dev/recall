"""A saved fact is written in place: it keeps its row and, while its text is the same, its vector.

Every write used to delete the row and insert a new one. The new row had no vector, so meaning search
lost each fact that was written again, and the words of the old text stayed in the word index. A vector
is also written only for the text it was made from, so one that arrives late cannot land on a new text.
"""

from __future__ import annotations

import sqlite3

import pytest

from synapt.recall.core import TranscriptIndex, backfill_knowledge_embeddings
from synapt.recall.storage import EMBEDDING_DIM, RecallDB


def _vec(*first: float) -> list[float]:
    return list(first) + [0.0] * (EMBEDDING_DIM - len(first))


def _node(key: str, content: str, **more) -> dict:
    return {
        "id": key, "content": content, "category": "decision", "confidence": 0.8,
        "status": "active", "created_at": "2026-01-01T00:00:00+00:00",
        "updated_at": "2026-01-01T00:00:00+00:00", **more,
    }


FACTS = [_node(f"n{i}", f"fact number {i} about the {word}") for i, word in
         enumerate(("harbour", "orchard", "railway", "lantern", "glacier"))]


@pytest.fixture
def db(tmp_path):
    store = RecallDB(tmp_path / "recall.db")
    store.save_knowledge_nodes(FACTS)
    for i, fact in enumerate(FACTS):
        store.save_knowledge_embeddings({store.get_knowledge_rowid(fact["id"]): _vec(1.0, float(i))})
    yield store
    store.close()


def _words(store: RecallDB, word: str) -> list[int]:
    """Rows the word index itself holds for a word, whatever the table says."""
    return [r[0] for r in store._conn.execute("SELECT rowid FROM knowledge_fts WHERE knowledge_fts MATCH ?", (word,))]


def _index_agrees(store: RecallDB) -> bool:
    """The word index against the table it is built from."""
    try:
        store._conn.execute("INSERT INTO knowledge_fts(knowledge_fts, rank) VALUES('integrity-check', 1)")
        return True
    except sqlite3.DatabaseError:
        return False


def test_the_vectors_are_there_after_the_store_is_opened_again(db, tmp_path):
    db.close()
    again = RecallDB(tmp_path / "recall.db")
    assert len(again.get_knowledge_embeddings_by_id()) == 5
    again.close()


def test_a_fact_saved_again_unchanged_keeps_its_row_and_its_vector(db):
    before = db.get_knowledge_rowid("n1")
    vector = db.get_knowledge_embeddings_by_id()["n1"]
    db.upsert_knowledge_node(FACTS[1])
    assert db.get_knowledge_rowid("n1") == before
    assert db.get_knowledge_embeddings_by_id()["n1"] == vector


def test_a_sync_of_unchanged_facts_keeps_every_vector(db):
    vectors = db.get_knowledge_embeddings_by_id()
    db.save_knowledge_nodes(FACTS)
    assert db.get_knowledge_embeddings_by_id() == vectors
    assert len(vectors) == 5


def test_a_new_text_empties_that_vector_alone(db):
    db.save_knowledge_nodes([_node("n2", "a different text"), *FACTS[3:]])
    assert sorted(db.get_knowledge_embeddings_by_id()) == ["n0", "n1", "n3", "n4"]
    assert [text for _, text in db.get_knowledge_rowids_without_embeddings()] == ["a different text"]


def test_the_word_index_forgets_the_old_text(db):
    assert _words(db, "railway"), "the word must be there before the change"
    db.upsert_knowledge_node(_node("n2", "a text about the viaduct"))
    assert _words(db, "railway") == []
    assert _words(db, "viaduct") == [db.get_knowledge_rowid("n2")]
    assert _index_agrees(db)


def test_a_change_of_status_and_tags_keeps_the_vector(db):
    db.upsert_knowledge_node({**FACTS[3], "tags": ["beacon"], "status": "contradicted"})
    assert _words(db, "beacon") == [db.get_knowledge_rowid("n3")]
    db.upsert_knowledge_node({**FACTS[3], "tags": ["beacon"]})
    assert db.get_knowledge_embeddings_by_id()["n3"] == _vec(1.0, 3.0)


def test_one_id_twice_in_a_call_the_last_wins(db):
    db.save_knowledge_nodes([_node("twice", "the first text"), _node("twice", "the second text")])
    rows = db._conn.execute("SELECT content FROM knowledge WHERE id = 'twice'").fetchall()
    assert [r[0] for r in rows] == ["the second text"]
    assert _words(db, "first") == []
    assert _index_agrees(db)


NEW_VALUES = {
    "content": "changed", "category": "workflow", "confidence": 0.25, "source_sessions": ["s9"],
    "created_at": "2026-02-02T00:00:00+00:00", "updated_at": "2026-03-03T00:00:00+00:00",
    "status": "superseded", "superseded_by": "n0", "contradiction_note": "a note", "tags": ["t9"],
    "valid_from": "2026-04-04", "valid_until": "2026-05-05", "version": 7, "lineage_id": "line9",
    "source_turns": ["s9:t1"], "source_offsets": [{"s": "s9", "t": 1, "o": 2}],
}


def test_the_list_of_columns_is_the_whole_table(db):
    """A column added to the table and not to the list below would go unwatched."""
    columns = {r[1] for r in db._conn.execute("PRAGMA table_info(knowledge)")}
    assert columns - {"rowid", "id", "embedding"} == set(NEW_VALUES)


@pytest.mark.parametrize("name", sorted(NEW_VALUES))
def test_every_column_is_really_updated(db, name):
    assert db.get_knowledge_node("n0")[name] != NEW_VALUES[name]
    db.upsert_knowledge_node({**FACTS[0], name: NEW_VALUES[name]})
    assert db.get_knowledge_node("n0")[name] == NEW_VALUES[name]


def test_a_store_with_left_over_words_takes_the_new_write(db):
    """Stores written before hold words of texts that are gone."""
    db._conn.execute("INSERT INTO knowledge_fts(rowid, content, category, tags) VALUES (999, 'leftover', '', '')")
    db._conn.commit()
    db.save_knowledge_nodes([_node("n0", "a text about the viaduct")])
    assert db.get_knowledge_node("n0")["content"] == "a text about the viaduct"


class _Provider:
    dim = EMBEDDING_DIM

    def __init__(self, during=None):
        self.during = during

    def embed(self, texts):
        if self.during:
            self.during()
        return [_vec(9.0) for _ in texts]

    def embed_single(self, text):
        return self.embed([text])[0]


def test_a_sync_leaves_facts_that_a_search_by_meaning_finds(tmp_path, monkeypatch):
    store = RecallDB(tmp_path / "recall.db")
    fact = _node("bill", "The billing service uses Postgres 14.")
    store.save_knowledge_nodes([fact])
    store.save_knowledge_embeddings({store.get_knowledge_rowid("bill"): _vec(1.0)})
    store.save_knowledge_nodes([fact])
    provider = type("P", (_Provider,), {"embed": lambda self, texts: [_vec(1.0) for _ in texts]})()
    monkeypatch.setattr("synapt.recall.core.get_embedding_provider", lambda *a, **k: provider, raising=False)
    monkeypatch.setattr("synapt.recall.embeddings.get_embedding_provider", lambda *a, **k: provider)
    index = TranscriptIndex([], use_embeddings=True, cache_dir=tmp_path, db=store)
    assert "Postgres 14" in index.lookup("where is invoice data stored")
    store.close()


# They share no word with the fact, so only its vector finds it. Two, since a question asked again is answered from a cache.
BEFORE, AFTER = "where is invoice data stored", "which database holds invoices"


def _retired_by_another_process(tmp_path, monkeypatch, status):
    """An index that has loaded the vector of an active fact, whose status is then changed from outside."""
    store = RecallDB(tmp_path / "recall.db")
    fact = _node("bill", "The billing service uses Postgres 14.")
    store.save_knowledge_nodes([fact, _node("tea", "Tea is served at four.")])  # a store with no active fact is not searched
    store.save_knowledge_embeddings({store.get_knowledge_rowid("bill"): _vec(1.0), store.get_knowledge_rowid("tea"): _vec(0.0, 1.0)})
    provider = type("P", (_Provider,), {"embed": lambda self, texts: [_vec(1.0) for _ in texts]})()
    monkeypatch.setattr("synapt.recall.core.get_embedding_provider", lambda *a, **k: provider, raising=False)
    monkeypatch.setattr("synapt.recall.embeddings.get_embedding_provider", lambda *a, **k: provider)
    index = TranscriptIndex([], use_embeddings=True, cache_dir=tmp_path, db=store)
    assert "Postgres 14" in index.lookup(BEFORE)
    other = RecallDB(tmp_path / "recall.db")
    other.save_knowledge_nodes([{**fact, "status": status}])
    other.close()
    return index


@pytest.mark.parametrize("status", ["retracted", "superseded", "contradicted", "contested"])
def test_a_fact_retired_by_another_process_is_not_found_by_its_loaded_vector(tmp_path, monkeypatch, status):
    assert "Postgres 14" not in _retired_by_another_process(tmp_path, monkeypatch, status).lookup(AFTER)


def test_a_search_of_the_past_still_finds_it(tmp_path, monkeypatch):
    index = _retired_by_another_process(tmp_path, monkeypatch, "retracted")
    assert "Postgres 14" in index.lookup(AFTER, include_historical=True)


def test_a_vector_that_arrives_late_does_not_land_on_a_new_text(db):
    db.upsert_knowledge_node(_node("late", "the old text"))
    provider = _Provider(during=lambda: db.upsert_knowledge_node(_node("late", "the new text")))
    filled = backfill_knowledge_embeddings(db, provider)
    assert "late" not in db.get_knowledge_embeddings_by_id()
    assert filled == 0


def test_the_filler_still_fills_a_text_longer_than_the_part_it_embeds(db):
    db.upsert_knowledge_node(_node("long", "word " * 400))
    assert backfill_knowledge_embeddings(db, _Provider()) == 1
    assert db.get_knowledge_embeddings_by_id()["long"] == _vec(9.0)


def test_two_crossing_saves_of_one_fact(tmp_path, monkeypatch):
    """The first save writes its text, a second one replaces it, then the first writes its vector."""
    import synapt.recall.knowledge as knowledge
    import synapt.recall.server as server
    from synapt.recall.sharding import live_store_path

    data, index = tmp_path / "data", tmp_path / "index"
    data.mkdir()
    index.mkdir()
    monkeypatch.setattr(server, "project_data_dir", lambda *a, **k: data)
    monkeypatch.setattr(server, "project_index_dir", lambda *a, **k: index)
    vectors = {"first text": _vec(1.0), "second text": _vec(2.0)}

    class Named(_Provider):
        def embed(self, texts):
            return [vectors[t] for t in texts]

    monkeypatch.setattr(server, "get_embedding_provider", lambda: Named())
    real, started, crossed = knowledge.save_knowledge_node, [], []

    def crossing(node, *a, **k):
        out = real(node, *a, **k)
        if not started:
            started.append(node.id)
            crossed.append(server.recall_save(content="second text", category="decision", node_id="one"))
        return out

    monkeypatch.setattr(knowledge, "save_knowledge_node", crossing)
    first = server.recall_save(content="first text", category="decision", node_id="one")
    assert "embedded for vector search" not in first, first  # its vector was not stored, and it says so
    assert len(crossed) == 1 and "embedded for vector search" in crossed[0], crossed
    store = RecallDB(live_store_path(index))
    assert store.get_knowledge_node("one")["content"] == "second text"
    assert store.get_knowledge_embeddings_by_id()["one"] == vectors["second text"]
    store.close()

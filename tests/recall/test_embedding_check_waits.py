"""An opened store checks its text (the content hash against the stored one) at the first search that needs the
chunk vectors, not when it opens.

The check reads the whole store, and its answer only decides whether a rebuild starts: the vectors on disk serve
a search either way. A search over facts alone (depth "concise") reads the knowledge vectors only, so it pays for
neither the check nor the chunk vectors.

While the check waits, the first concise search fills in the facts that have no vector, on a thread of its own, so
the next one finds them by meaning (the rebuild the check starts did that, and still does after a plain search).
"""

import logging
import subprocess
import sys
import threading
from pathlib import Path
from unittest.mock import patch

import pytest

from synapt.recall import embeddings
from synapt.recall.core import (
    EMBED_CLAIM_STALE_S, KNOWLEDGE_FILL_BATCH, KNOWLEDGE_FILL_SLICE, KNOWLEDGE_FILL_TRIES,
    TranscriptChunk, TranscriptIndex,
)
from synapt.recall.embeddings import ChildEmbeddings
from synapt.recall.sharded_db import ShardedRecallDB
from synapt.recall.storage import EMBEDDING_DIM, RecallDB

N = 6
SESSIONS = ("aaaa1111", "bbbb2222")


def _emb(seed: float) -> list[float]:
    return [seed * (1 + (i % 7) * 0.1) for i in range(EMBEDDING_DIM)]


class _Provider:
    def __init__(self, hold=None):
        self.texts: list[str] = []
        self.hold = hold

    def embed(self, texts):
        if self.hold is not None:
            self.hold()
        self.texts.extend(texts)
        return [_emb(1.0 + len(t) % 5) for t in texts]

    def embed_single(self, text):
        return _emb(3.0)


def _chunks(changed: int | None = None) -> list[TranscriptChunk]:
    return [
        TranscriptChunk(
            id=f"{SESSIONS[i % 2]}:t{i}", session_id=SESSIONS[i % 2], timestamp=f"2026-01-01T00:{i:02d}:00Z",
            turn_index=i, user_text=f"note {i} about the harbour" + (" edited" if i == changed else ""),
            assistant_text=f"reply {i}", tools_used=[], files_touched=[],
        )
        for i in range(N)
    ]


def _store(path: Path, vectors: bool = True, changed: bool = False) -> Path:
    """A store of N chunks and one fact. ``changed`` edits one chunk's text after its vectors were made."""
    db = RecallDB(path / "recall.db")
    chunks = _chunks()
    db.save_chunks(chunks)
    db.save_knowledge_nodes([{
        "id": "kn-1", "content": "The harbour opens at six", "category": "fact", "confidence": 0.9,
        "status": "active", "created_at": "2026-01-01T00:00:00Z", "updated_at": "2026-01-01T00:00:00Z",
    }])
    if vectors:
        db.save_embeddings({r: _emb(float(r)) for r in range(1, N + 1)})
        db.save_knowledge_embeddings({db.get_knowledge_rowid("kn-1"): _emb(5.0)})
        db.set_metadata("embedding_hash", TranscriptIndex(chunks, db=db, use_embeddings=False)._content_hash())
    if changed:
        db.save_chunks(_chunks(changed=1))
    db.close()
    return path


@pytest.fixture
def provider(monkeypatch):
    p = _Provider()
    monkeypatch.setattr(embeddings, "get_embedding_provider", lambda *a, **k: p)
    return p


@pytest.fixture
def checks():
    """Every text check, counted where it reads the store."""
    with patch.object(ShardedRecallDB, "content_hash", autospec=True, side_effect=ShardedRecallDB.content_hash) as c:
        yield c


def _open(path: Path) -> TranscriptIndex:
    return TranscriptIndex.load(path, use_embeddings=True)


def _join_build(index):
    thread = index._embedding_build_thread
    thread.join(30)
    assert not thread.is_alive()


def _concise(index):
    return index.lookup("harbour", max_chunks=3, depth="concise")


def _plain(index):
    return index.lookup("harbour", max_chunks=3)


def test_the_check_holds_no_vectors_back(tmp_path, provider):
    """A store whose text changed is searched with the vectors it has while the rebuild runs; the check only
    starts that rebuild. (True before this change too: what makes it safe to move the check.)"""
    inside, go = threading.Event(), threading.Event()
    provider.hold = lambda: (inside.set(), go.wait(30))
    index = _open(_store(tmp_path, changed=True))
    try:
        assert _plain(index)
        assert inside.wait(30), "the rebuild did not start"
        assert index._embedding_build_thread.is_alive()  # control: the search ran while the rebuild works
        assert index._has_chunk_embeddings() and len(index._emb_rowids) == N - 1
        assert index._last_diagnostics is None or index._last_diagnostics.semantic_search_used is not False
        assert index._embedding_status == "active"
    finally:
        go.set()
    _join_build(index)


def test_the_first_build_still_starts_at_once(tmp_path, provider, checks):
    index = _open(_store(tmp_path, vectors=False))
    assert index._embedding_build_thread is not None and index._embedding_status == "building"
    assert not index._embedding_check_pending
    _join_build(index)
    assert index._embedding_status == "active" and index._db.embedded_chunk_count() == N


@pytest.mark.parametrize("changed", [False, True], ids=["current", "text changed"])
def test_the_status_tells_the_truth_while_the_check_waits(tmp_path, provider, checks, monkeypatch, changed):
    """No status line rests on the check: "active" was always set whatever it found, and it still is."""
    from synapt.recall import server

    store = _store(tmp_path, changed=changed)
    index = _open(store)
    assert index._embedding_check_pending and checks.call_count == 0  # control: the check is still waiting
    assert (index._embedding_status, index._embedding_reason) == ("active", "")
    assert index.stats()["embeddings_active"] is True
    for name, value in (("_cached_index", None), ("_cached_mtime", 0.0), ("_cached_dir", None),
                        ("_cached_has_embeddings", False)):
        monkeypatch.setattr(server, name, value)
    monkeypatch.setattr(server, "project_index_dir", lambda *a, **k: store)
    embedded = N - 1 if changed else N
    assert f"Embeddings: {embedded} of {N} chunks (_Provider)" in server.recall_stats().splitlines()
    assert checks.call_count == 0


def test_a_concise_search_runs_no_check_and_loads_no_chunk_vectors(tmp_path, provider, checks):
    index = _open(_store(tmp_path))
    assert checks.call_count == 0
    assert _concise(index)
    assert checks.call_count == 0 and index._emb_matrix is None and not index._embeddings_loaded
    assert len(index._knowledge_embeddings) == 1  # the facts were searched by meaning
    assert _plain(index)
    assert checks.call_count == 1 and len(index._emb_rowids) == N
    assert _plain(index) and _concise(index)
    assert checks.call_count == 1  # once per open


SEARCHES_THAT_NEED_THE_CHUNK_VECTORS = {
    "whole store": lambda index: index.lookup("harbour", max_chunks=3),
    "summary depth": lambda index: index.lookup("harbour", max_chunks=3, depth="summary"),
    "newest sessions": lambda index: index.lookup("harbour", max_chunks=3, max_sessions=1),
    "newest sessions, concise": lambda index: index.lookup("harbour", max_chunks=3, max_sessions=1, depth="concise"),
    "cross-session links": lambda index: index.build_cross_session_links() >= 0,
}


@pytest.mark.parametrize("name", SEARCHES_THAT_NEED_THE_CHUNK_VECTORS)
def test_every_caller_that_needs_the_chunk_vectors_gets_them_and_the_check(tmp_path, provider, checks, name):
    index = _open(_store(tmp_path))
    assert SEARCHES_THAT_NEED_THE_CHUNK_VECTORS[name](index)
    assert checks.call_count == 1 and index._emb_matrix is not None and len(index._emb_rowids) == N


def test_a_plain_search_after_a_concise_one_answers_as_a_plain_search_alone(tmp_path, provider):
    store = _store(tmp_path)
    alone = _open(store)
    first = _plain(alone)
    alone._db.close()
    after = _open(store)
    assert _concise(after)
    assert _plain(after) == first and first


@pytest.mark.parametrize("second", ["concise", "plain"])
def test_two_searches_at_once_load_once(tmp_path, provider, checks, monkeypatch, second):
    """The second waits for the first load to finish; it never reads a half-done one.

    The store's connection belongs to the thread that opened it (the server runs every call on one), so the first
    load runs here and the second search comes from another thread.
    """
    index = _open(_store(tmp_path))
    inside, go, waiting = threading.Event(), threading.Event(), threading.Event()
    loads = []
    real_load = index._db.get_all_embeddings_numpy

    def held_load():
        loads.append(threading.current_thread().name)
        inside.set()
        assert go.wait(10)
        return real_load()

    monkeypatch.setattr(index._db, "get_all_embeddings_numpy", held_load)
    lock = index._embeddings_load_lock

    class _Watched:
        def __enter__(self):
            if threading.current_thread().name == "second":
                waiting.set()
            return lock.__enter__()

        def __exit__(self, *exc):
            return lock.__exit__(*exc)

    index._embeddings_load_lock = _Watched()
    seen = {}

    def run_second():
        assert inside.wait(10)
        if second == "plain":
            index._ensure_embeddings_loaded()
        else:
            index._ensure_knowledge_embeddings_loaded()
        seen["chunks"] = None if index._emb_matrix is None else len(index._emb_rowids)
        seen["facts"] = len(index._knowledge_embeddings)

    def release_when_second_waits():
        waiting.wait(10)
        go.set()

    threads = [threading.Thread(target=release_when_second_waits), threading.Thread(target=run_second, name="second")]
    for t in threads:
        t.start()
    index._ensure_embeddings_loaded()
    for t in threads:
        t.join(30)
    assert waiting.is_set(), "the second search never reached the lock"
    assert loads == [threading.current_thread().name] and checks.call_count == 1
    assert seen == {"chunks": N, "facts": 1}


@pytest.mark.parametrize("after", ["concise then plain", "plain", "chunk vectors alone"])
def test_a_build_that_ends_between_the_two_loads_is_picked_up(tmp_path, provider, after):
    inside, go = threading.Event(), threading.Event()
    provider.hold = lambda: (inside.set(), go.wait(30))
    index = _open(_store(tmp_path, vectors=False))
    assert inside.wait(30)
    assert _concise(index)
    assert index._knowledge_seen_generation == 0 and not index._knowledge_embeddings  # control: none yet
    go.set()
    _join_build(index)
    if after == "concise then plain":
        assert _concise(index)
        assert len(index._knowledge_embeddings) == 1
    if after == "chunk vectors alone":
        index._ensure_embeddings_loaded()  # what the cross-session links call, with no search over facts first
    else:
        assert _plain(index)
    assert len(index._emb_rowids) == N and len(index._knowledge_embeddings) == 1


def test_a_changed_store_starts_its_rebuild_at_the_first_plain_search(tmp_path, provider, checks):
    store = _store(tmp_path, changed=True)
    index = _open(store)
    assert _concise(index)
    assert index._embedding_build_thread is None and checks.call_count == 0
    assert _plain(index)
    assert checks.call_count == 1
    _join_build(index)
    assert [t.split("\n")[0] for t in provider.texts] == ["note 1 about the harbour edited"]
    db = ShardedRecallDB.open(store)
    try:
        assert db.embedded_chunk_count() == N
        assert db.get_metadata("embedding_hash") == db.content_hash()
    finally:
        db.close()


FILL = "synapt-knowledge-fill"


def _facts_without_a_vector(store: Path, n: int = 1) -> Path:
    """Facts written with no vector, as consolidation, an import or a save with no model leaves them."""
    db = RecallDB(store / "recall.db")
    db.save_knowledge_nodes([{
        "id": f"kn-{k + 2}", "content": "The ferry leaves at noon" if k == 0 else f"Fact {k} has no vector yet",
        "category": "fact", "confidence": 0.9, "status": "active",
        "created_at": "2026-01-01T00:00:00Z", "updated_at": "2026-01-01T00:00:00Z",
    } for k in range(n)])
    db.close()
    return store


def _vectors(store: Path) -> dict[str, int]:
    """Each fact's text, and how many vectors it holds."""
    db = RecallDB(store / "recall.db")
    try:
        rows = db._conn.execute("SELECT content, embedding IS NOT NULL FROM knowledge").fetchall()
    finally:
        db.close()
    return {content: int(has) for content, has in rows}


def _by_meaning(index):
    return index.lookup("lantern", max_chunks=3, depth="concise")  # no fact holds the word


def _join_fill(index):
    thread = index._knowledge_fill_thread
    assert thread is not None, "no fill started"
    thread.join(30)
    assert not thread.is_alive()


MAY_TRY = "; a later search over facts may try once more"
NO_MORE = "; recall will not try again until the store is opened anew"
# For each try of a fill that fails: does the line end with what comes next? A model that fails inside the shared
# backfill logs that backfill's own line first, which says nothing of it (the build calls it too).
WARNINGS_PER_TRY = {"the model": [False, True], "the store": [True]}


def _warnings(caplog):
    return [r for r in caplog.records if r.levelno >= logging.WARNING]


def _hold_the_fill(provider):
    inside, go = threading.Event(), threading.Event()

    def hold():
        if threading.current_thread().name == FILL:
            inside.set()
            go.wait(10)

    provider.hold = hold
    return inside, go


def test_a_fact_without_a_vector_is_found_by_meaning_at_the_next_concise_search(tmp_path, provider, checks):
    index = _open(_facts_without_a_vector(_store(tmp_path, changed=True)))
    first = _by_meaning(index)
    assert "harbour opens at six" in first  # control: a fact with a vector is found by meaning
    assert "ferry leaves at noon" not in first  # the search did not wait for the fill
    _join_fill(index)
    filled = index._knowledge_fill_thread
    assert "ferry leaves at noon" in _by_meaning(index)  # no plain search between
    assert _concise(index) and index._knowledge_fill_thread is filled  # once for each opened index
    assert checks.call_count == 0 and index._embedding_build_thread is None  # no check, no rebuild
    assert provider.texts == ["The ferry leaves at noon"]  # it read no chunk's text


def test_the_fill_runs_on_a_handle_of_its_own_and_closes_it(tmp_path, provider, monkeypatch):
    index = _open(_facts_without_a_vector(_store(tmp_path)))
    seen = []
    real_open = index._open_background_db

    def open_own():
        db = real_open()
        real_close = db.close
        seen.append(db)
        db.close = lambda: (seen.append("closed"), real_close())
        return db

    monkeypatch.setattr(index, "_open_background_db", open_own)
    assert _by_meaning(index)
    _join_fill(index)
    assert len(seen) == 2 and seen[0] is not index._db and seen[1] == "closed"
    assert "ferry leaves at noon" in _by_meaning(index)


def test_the_fill_takes_no_claim_so_a_plain_search_beside_it_starts_the_rebuild(tmp_path, provider):
    inside, go = _hold_the_fill(provider)
    store = _facts_without_a_vector(_store(tmp_path, changed=True))
    index = _open(store)
    try:
        assert _concise(index)
        assert inside.wait(10), "the fill did not start"
        assert index._knowledge_fill_thread.is_alive()  # the search answered while the fill is held
        assert index._db.embedding_build_claim(EMBED_CLAIM_STALE_S) is None
        assert _plain(index)
        assert index._embedding_build_thread is not None, "the plain search did not start the rebuild"
    finally:
        go.set()
    _join_fill(index)
    _join_build(index)
    assert _vectors(store) == {"The harbour opens at six": 1, "The ferry leaves at noon": 1}
    db = ShardedRecallDB.open(store)
    try:
        assert db.embedded_chunk_count() == N and db.get_metadata("embedding_hash") == db.content_hash()
    finally:
        db.close()


def test_an_index_with_no_folder_starts_no_fill_on_the_handle_it_was_given(tmp_path, provider):
    """With no folder to open, the background handle would be the index's own, which belongs to its thread."""
    store = _facts_without_a_vector(_store(tmp_path))
    db = ShardedRecallDB.open(store)
    index = TranscriptIndex(db.load_chunk_headers(), use_embeddings=True, cache_dir=None, db=db, lazy_chunks=True)
    assert index._embedding_check_pending  # control: the check waits
    assert "harbour opens at six" in _by_meaning(index)
    assert index._knowledge_fill_thread is None and _vectors(store)["The ferry leaves at noon"] == 0


def test_a_fill_that_filled_nothing_moves_no_generation_and_the_next_search_loads_nothing(
        tmp_path, provider, monkeypatch):
    index = _open(_store(tmp_path))  # every fact has its vector
    loads = []
    real_load = index._db.get_knowledge_embeddings
    monkeypatch.setattr(index._db, "get_knowledge_embeddings", lambda: loads.append(1) or real_load())
    assert _concise(index)
    _join_fill(index)
    assert _by_meaning(index)
    assert (index._embeddings_generation, index._knowledge_generation) == (0, 0) and len(loads) == 1


def test_a_fill_moves_the_facts_generation_once_for_each_slice_and_under_its_lock(tmp_path, provider):
    index = _open(_facts_without_a_vector(_store(tmp_path), n=KNOWLEDGE_FILL_SLICE + 1))
    lock = index._embeddings_generation_lock
    held = []

    class _Watched:
        def __enter__(self):
            lock.acquire()
            held.append([index._knowledge_generation])

        def __exit__(self, *exc):
            held[-1].append(index._knowledge_generation)
            lock.release()

    index._embeddings_generation_lock = _Watched()
    assert _by_meaning(index)
    _join_fill(index)
    assert index._knowledge_generation == 2 and [0, 1] in held and [1, 2] in held
    assert index._embeddings_generation == 0  # the chunks' own generation stays


def _count_reads(index, monkeypatch):
    reads = {"chunks": 0, "facts": 0}
    real_chunks, real_facts = index._db.get_all_embeddings_numpy, index._db.get_knowledge_embeddings

    def chunks():
        reads["chunks"] += 1
        return real_chunks()

    def facts():
        reads["facts"] += 1
        return real_facts()

    monkeypatch.setattr(index._db, "get_all_embeddings_numpy", chunks)
    monkeypatch.setattr(index._db, "get_knowledge_embeddings", facts)
    return reads


def test_a_fill_of_facts_alone_makes_the_next_plain_search_read_the_facts_not_the_chunks(
        tmp_path, provider, monkeypatch):
    """A concise search starts the fill, a plain search loads the chunk vectors, the fill ends: the next plain
    search reads the facts again, and the chunk matrix not a second time."""
    inside, go = _hold_the_fill(provider)
    index = _open(_facts_without_a_vector(_store(tmp_path)))
    reads = _count_reads(index, monkeypatch)
    try:
        assert _concise(index)
        assert inside.wait(10), "the fill did not start"
        assert _plain(index)
        assert reads == {"chunks": 1, "facts": 1}  # control: the plain search loaded both while the fill was held
    finally:
        go.set()
    _join_fill(index)
    assert "ferry leaves at noon" in index.lookup("lantern", max_chunks=3)  # a plain search, a new question
    assert reads == {"chunks": 1, "facts": 2}


def test_a_fill_saves_slice_after_slice_and_the_next_opening_goes_on_from_there(tmp_path, provider, monkeypatch):
    """A session that closes after the first slice keeps it; the next opening fills only the rest."""
    store = _facts_without_a_vector(_store(tmp_path), n=2 * KNOWLEDGE_FILL_SLICE + 5)
    index = _open(store)
    real_embed = provider.embed
    first = []

    def close_after_the_first_slice(texts):
        if threading.current_thread().name == FILL and len(first) == KNOWLEDGE_FILL_SLICE:
            raise RuntimeError("the session closed")
        first.extend(texts)
        return real_embed(texts)

    monkeypatch.setattr(provider, "embed", close_after_the_first_slice)
    assert _by_meaning(index)
    _join_fill(index)
    assert sum(_vectors(store).values()) == 1 + KNOWLEDGE_FILL_SLICE  # the first slice was saved
    index._db.close()

    monkeypatch.setattr(provider, "embed", real_embed)
    provider.texts.clear()
    again = _open(store)
    assert _by_meaning(again)
    _join_fill(again)
    assert set(_vectors(store).values()) == {1}
    assert len(provider.texts) == KNOWLEDGE_FILL_SLICE + 5 and not set(provider.texts) & set(first)


def test_a_slice_that_saves_nothing_ends_the_fill(tmp_path, provider, monkeypatch):
    """Every text changed while it was embedded, say: the facts still have no vector, and the fill stops."""
    index = _open(_facts_without_a_vector(_store(tmp_path), n=3))
    real_open = index._open_background_db

    def open_db():
        db = real_open()
        db.save_knowledge_embeddings = lambda *a, **k: 0
        return db

    monkeypatch.setattr(index, "_open_background_db", open_db)
    assert _by_meaning(index)
    _join_fill(index)
    assert provider.texts == ["The ferry leaves at noon", "Fact 1 has no vector yet", "Fact 2 has no vector yet"]
    assert index._knowledge_generation == 0


def test_the_fill_uses_the_provider_the_search_holds_and_starts_no_process(tmp_path, provider, monkeypatch):
    index = _open(_facts_without_a_vector(_store(tmp_path)))
    loads, started = [], []
    monkeypatch.setattr(embeddings, "get_embedding_provider", lambda *a, **k: loads.append("search") or provider)
    monkeypatch.setattr(embeddings, "get_build_embedding_provider", lambda *a, **k: loads.append("build") or provider)
    real_popen = subprocess.Popen
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: started.append(a) or real_popen(*a, **k))
    assert _by_meaning(index)
    _join_fill(index)
    assert "ferry leaves at noon" in _by_meaning(index)
    assert loads == [] and started == []


def test_a_search_beside_the_fill_gets_its_own_vectors_from_the_one_child(tmp_path, monkeypatch):
    """The server's provider is one child that answers one request at a time. A question asked between two of the
    fill's batches gets its own vector back, and waits for one batch at most, never for the whole fill."""
    monkeypatch.setenv("RECALL_EMBED_CHILD_FAKE", "1")
    monkeypatch.delenv("RECALL_EMBED_IDLE_S", raising=False)
    monkeypatch.delenv("RECALL_EMBED_CHILD_EXIT_ONCE", raising=False)
    started = []
    real_popen = subprocess.Popen
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: started.append(a) or real_popen(*a, **k))
    child = ChildEmbeddings(cmd=[sys.executable, "-m", "synapt.recall.embed_child"])
    monkeypatch.setattr(embeddings, "get_embedding_provider", lambda *a, **k: child)
    questions = [f"question {k}" for k in range(5)]
    try:
        alone = [child.embed_single(q) for q in questions]
        between, go = threading.Event(), threading.Event()
        batches = []
        real_embed = child.embed

        def embed(texts):
            vectors = real_embed(texts)
            if threading.current_thread().name == FILL:
                batches.append(len(texts))
                if len(batches) == 1:
                    between.set()
                    go.wait(10)
            return vectors

        monkeypatch.setattr(child, "embed", embed)
        store = _facts_without_a_vector(_store(tmp_path), n=150)
        index = _open(store)
        assert _concise(index)
        assert between.wait(10), "the fill did not start"
        beside = [child.embed_single(q) for q in questions]
        go.set()
        _join_fill(index)
    finally:
        child.close()
    assert beside == alone
    slices = [min(KNOWLEDGE_FILL_SLICE, 150 - s) for s in range(0, 150, KNOWLEDGE_FILL_SLICE)]
    assert batches == [min(KNOWLEDGE_FILL_BATCH, n - b) for n in slices for b in range(0, n, KNOWLEDGE_FILL_BATCH)]
    assert len(batches) > 2  # control: more than one batch for the question to wait between
    assert len(started) == 1  # one child for the questions and the fill
    assert set(_vectors(store).values()) == {1}


@pytest.mark.parametrize("how", ["no model", "keyword only"])
def test_no_model_or_a_keyword_only_search_starts_no_fill(tmp_path, monkeypatch, how):
    monkeypatch.setattr(embeddings, "get_embedding_provider", lambda *a, **k: None)
    store = _facts_without_a_vector(_store(tmp_path))
    index = TranscriptIndex.load(store, use_embeddings=how == "no model")
    assert index._embedding_check_pending is (how == "no model")  # control: the check waits with no model
    assert "ferry leaves at noon" in index.lookup("ferry", max_chunks=3, depth="concise")
    assert index._knowledge_fill_thread is None


@pytest.mark.parametrize("fault", ["the model", "the store"])
def test_the_fill_starts_once_and_a_failed_one_leaves_the_answer_and_the_store_alone(
        tmp_path, provider, monkeypatch, caplog, fault):
    store = _facts_without_a_vector(_store(tmp_path), n=70)
    twin = _open(store)
    monkeypatch.setattr(twin, "_start_knowledge_fill", lambda: None)
    expected = _by_meaning(twin)
    twin._db.close()

    index = _open(store)
    failing = [True]
    real_embed, real_open = provider.embed, index._open_background_db
    fill_batches = []

    def embed(texts):
        if threading.current_thread().name == FILL:
            fill_batches.append(len(texts))
            if failing[0] and len(fill_batches) == 2:
                raise RuntimeError("the model fell over")
        return real_embed(texts)

    def open_db():
        if failing[0]:
            raise RuntimeError("the store is busy")
        return real_open()

    if fault == "the model":
        monkeypatch.setattr(provider, "embed", embed)
    else:
        monkeypatch.setattr(index, "_open_background_db", open_db)
    with caplog.at_level(logging.WARNING):
        assert _by_meaning(index) == expected and expected
        _join_fill(index)
        assert [r.getMessage().endswith(MAY_TRY) for r in _warnings(caplog)] == WARNINGS_PER_TRY[fault]
        assert sum(_vectors(store).values()) == 1  # only the fact that had one: no half-written slice
        failed = index._knowledge_fill_thread

        failing[0] = False
        assert _concise(index)  # a new question: a repeated one is answered from the cache, and searches nothing
        assert index._knowledge_fill_thread is not failed  # the next search tried once more
        _join_fill(index)
        assert set(_vectors(store).values()) == {1}
        assert "has no vector yet" not in expected and "has no vector yet" in _by_meaning(index)
        healthy = index._knowledge_fill_thread
        assert index.lookup("ferry", max_chunks=3, depth="concise")
        assert index.lookup("six", max_chunks=3, depth="concise")
        assert index._knowledge_fill_thread is healthy  # once for each opened index
    assert len(_warnings(caplog)) == len(WARNINGS_PER_TRY[fault])  # the try that succeeded logged nothing
    assert not [r for r in _warnings(caplog) if NO_MORE in r.getMessage()]


@pytest.mark.parametrize("fault", ["the model", "the store"])
def test_a_fill_that_always_fails_is_tried_once_more_then_never(tmp_path, provider, monkeypatch, caplog, fault):
    """A store that cannot be written, or a model that always fails, costs two fills and their warnings, not a
    warning at every concise search; the last one says that no more comes, and what brings one."""
    store = _facts_without_a_vector(_store(tmp_path))
    index = _open(store)
    starts = []
    real_fill = index._fill_knowledge_embeddings
    monkeypatch.setattr(
        index, "_fill_knowledge_embeddings", lambda p: starts.append(len(_warnings(caplog))) or real_fill(p))
    real_embed = provider.embed

    def embed(texts):
        if threading.current_thread().name == FILL:
            raise RuntimeError("the model fell over")
        return real_embed(texts)

    def open_db():
        raise RuntimeError("the store cannot be written")

    if fault == "the model":
        monkeypatch.setattr(provider, "embed", embed)
    else:
        monkeypatch.setattr(index, "_open_background_db", open_db)
    with caplog.at_level(logging.WARNING):
        for question in ("lantern", "harbour", "ferry", "noon", "six"):
            assert index.lookup(question, max_chunks=3, depth="concise")
            if index._knowledge_fill_thread is not None:
                _join_fill(index)
    assert len(starts) == KNOWLEDGE_FILL_TRIES == 2
    first, last = _warnings(caplog)[:starts[1]], _warnings(caplog)[starts[1]:]
    assert len(first) == len(last) == len(WARNINGS_PER_TRY[fault])
    assert [r.getMessage().endswith(MAY_TRY) for r in first] == WARNINGS_PER_TRY[fault]
    assert [r.getMessage().endswith(NO_MORE) for r in last] == WARNINGS_PER_TRY[fault]  # once, on the last try
    assert not [r for r in first if NO_MORE in r.getMessage()]
    assert _vectors(store)["The ferry leaves at noon"] == 0


def _damaged_store(tmp_path, damaged_vector: float, other_vector: float | None = None) -> int:
    """260 turns whose vectors match their text, then one turn's text damaged. Returns how many there are."""
    count, damaged = 260, 40  # the opening itself reads the newest 200 turns, so an older one meets the check first
    db = RecallDB(tmp_path / "recall.db")
    chunks = [TranscriptChunk(
        id=f"s:t{i}", session_id=SESSIONS[0], timestamp=f"2026-01-01T{i // 60:02d}:{i % 60:02d}:00Z", turn_index=i,
        user_text=f"note {i} about the {'harbour' if i == count - 1 else 'boats'}", assistant_text="yes",
        tools_used=[], files_touched=[]) for i in range(count)]
    db.save_chunks(chunks)
    db.save_embeddings({r: _emb(other_vector or 1.0 + r % 5) for (r,) in db._conn.execute("SELECT rowid FROM chunks").fetchall()})
    far = db._conn.execute("SELECT rowid FROM chunks WHERE id = ?", (f"s:t{damaged}",)).fetchone()[0]
    db.save_embeddings({far: _emb(damaged_vector)})
    db.set_metadata("embedding_hash", db.content_hash())
    for (name,) in db._conn.execute("SELECT name FROM sqlite_master WHERE type = 'trigger'").fetchall():
        db._conn.execute(f'DROP TRIGGER "{name}"')
    changed = db._conn.execute("UPDATE chunks SET user_text = CAST(? AS TEXT) WHERE id = ?",
                               (b"http://someone:pa#ss@proxy.invalid \xff", f"s:t{damaged}")).rowcount
    db._conn.commit()
    db.close()
    assert changed == 1
    return count


def test_a_check_that_meets_a_damaged_turn_names_the_column_not_the_turn(tmp_path, provider, caplog):
    """The check reads every turn, and SQLite's error quotes a turn that is not UTF-8 whole. The search goes on with
    the vectors on disk, and the log names the column and none of the turn's words."""
    # The damaged turn points away from the query: the other vectors tie, and a tie's order differs by machine.
    count = _damaged_store(tmp_path, damaged_vector=-1.0)
    with caplog.at_level(logging.WARNING):
        index = _open(tmp_path)
        assert index._embedding_check_pending and not _warnings(caplog)  # control: the opening did not meet it
        assert _plain(index)
    assert [r.getMessage() for r in _warnings(caplog)] == [
        "Embedding check failed: Could not decode to UTF-8 column 'user_text'"]
    assert "pa#ss" not in caplog.text
    assert index._embedding_status == "active" and len(index._emb_rowids) == count  # the vectors on disk serve


def test_a_search_whose_best_matches_hold_the_damaged_turn_answers_by_words(tmp_path, provider, caplog):
    """The damaged turn is the one vector near the query, so the search has to read it: it goes on by words."""
    _damaged_store(tmp_path, damaged_vector=1.0, other_vector=-1.0)
    with caplog.at_level(logging.WARNING):
        assert "harbour" in _plain(_open(tmp_path))
    assert [r.getMessage().split(":")[0] for r in _warnings(caplog)] == [
        "Embedding check failed", "Hybrid search failed, using BM25 only"]


def test_the_shared_backfill_names_the_error_kind_not_its_text(tmp_path, provider, monkeypatch, caplog):
    """A concise search now reaches the backfill the build and a save use, and its own line says no more than theirs."""
    index = _open(_facts_without_a_vector(_store(tmp_path)))
    real_embed = provider.embed

    def embed(texts):
        if threading.current_thread().name == FILL:
            raise RuntimeError("http://someone:pa#ss@proxy.invalid:8080")
        return real_embed(texts)

    monkeypatch.setattr(provider, "embed", embed)
    with caplog.at_level(logging.WARNING):
        assert index.lookup("lantern", max_chunks=3, depth="concise")
        _join_fill(index)
    lines = [r.getMessage() for r in _warnings(caplog)]
    assert lines == [
        "Knowledge embedding build failed: RuntimeError: check the network, the proxy setting and the model cache "
        "folder, and that the store's folder can be written.",
        "Knowledge embedding fill did not finish" + MAY_TRY]
    assert "pa#ss" not in caplog.text


def test_a_failed_fill_names_the_error_kind_not_its_text(tmp_path, provider, monkeypatch, caplog):
    """The error's text can hold a proxy address, password and all, as the build's line knows."""
    store = _facts_without_a_vector(_store(tmp_path))
    index = _open(store)

    def open_db():
        raise RuntimeError("http://someone:pa#ss@proxy.invalid:8080")

    monkeypatch.setattr(index, "_open_background_db", open_db)
    with caplog.at_level(logging.WARNING):
        assert index.lookup("lantern", max_chunks=3, depth="concise")
        _join_fill(index)
    [line] = [r.getMessage() for r in _warnings(caplog)]
    assert line == "Knowledge embedding fill failed: RuntimeError: check the network, the proxy setting and the " \
                   "model cache folder, and that the store's folder can be written" + MAY_TRY
    assert "pa#ss" not in line


class _ModelStandIn:
    """sentence-transformers' model, made up: counts its loads, and how many threads are inside encode at once."""

    loads = 0

    def __init__(self, name, device=None):
        type(self).loads += 1
        threading.Event().wait(0.2)  # a slow load, so a second caller arrives while it runs
        self.inside, self.most = 0, 0
        self._count = threading.Lock()

    def get_sentence_embedding_dimension(self):
        return EMBEDDING_DIM

    def encode(self, texts, batch_size=32, show_progress_bar=False):
        import numpy as np
        with self._count:
            self.inside += 1
            self.most = max(self.most, self.inside)
        threading.Event().wait(0.05)
        with self._count:
            self.inside -= 1
        return np.zeros((len(texts), EMBEDDING_DIM), dtype=np.float32)


@pytest.fixture
def local(monkeypatch):
    import types
    module = types.ModuleType("sentence_transformers")
    module.SentenceTransformer = _ModelStandIn
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)
    monkeypatch.setattr(_ModelStandIn, "loads", 0)
    return embeddings.LocalEmbeddings(device="cpu")


def _at_once(*calls):
    threads = [threading.Thread(target=c) for c in calls]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
    assert not any(t.is_alive() for t in threads)


@pytest.mark.parametrize("first", ["dim", "embed"])
def test_the_in_process_model_is_loaded_once_when_two_threads_ask_at_once(local, first):
    """The fill brings a second thread to the provider the search holds: a search asking the width (as the store's
    width check does) and the fill embedding must not each load the model."""
    calls = {"dim": lambda: local.dim, "embed": lambda: local.embed(["a fact"])}
    _at_once(calls[first], calls["embed" if first == "dim" else "dim"])
    assert _ModelStandIn.loads == 1


def test_the_in_process_model_embeds_one_batch_at_a_time(local):
    local.embed(["warm"])  # control: the model is loaded before the two threads meet
    _at_once(*[lambda: local.embed(["a question"]) for _ in range(3)])
    assert local._model.most == 1


def test_after_a_plain_search_ran_the_check_no_fill_starts(tmp_path, provider):
    index = _open(_facts_without_a_vector(_store(tmp_path, changed=True)))
    assert _plain(index)
    _join_build(index)
    assert "ferry leaves at noon" in _by_meaning(index)  # the rebuild filled it in
    assert index._knowledge_fill_thread is None


def test_a_fact_whose_text_changes_while_the_fill_embeds_keeps_no_vector_of_the_old_text(tmp_path, provider, caplog):
    inside, go = _hold_the_fill(provider)
    store = _facts_without_a_vector(_store(tmp_path))
    index = _open(store)
    caplog.set_level(logging.WARNING)
    try:
        assert _concise(index)
        assert inside.wait(10), "the fill did not start"
        db = RecallDB(store / "recall.db")
        db.save_knowledge_nodes([{
            "id": "kn-2", "content": "The ferry leaves at one", "category": "fact", "confidence": 0.9,
            "status": "active", "created_at": "2026-01-01T00:00:00Z", "updated_at": "2026-01-02T00:00:00Z",
        }])
        db.close()
    finally:
        go.set()
    _join_fill(index)
    assert provider.texts == ["The ferry leaves at noon"]  # control: it embedded the old text
    assert _vectors(store) == {"The harbour opens at six": 1, "The ferry leaves at one": 0}
    assert not _warnings(caplog)  # no failure, so nothing to warn of
    assert _by_meaning(index)  # and the next search over facts embeds the new one
    _join_fill(index)
    assert provider.texts[-1] == "The ferry leaves at one" and _vectors(store)["The ferry leaves at one"] == 1

"""A store that has chunks and no chunk embeddings gets them built, and says what state it is in.

Before this, the only place the product started a chunk-embedding build was the stale-hash branch of
`_load_or_build_embeddings_db`, which runs only when the store ALREADY holds some chunk embeddings. A store that
never had any returned at `if not self._db.has_embeddings(): return`, so nothing ever created the first one: chunk
search stayed keyword-only for ever, while the status said "disabled" and the index said nothing. (Found by a
LongMemEval harness that built its index the way the product does and measured BM25.)

Rows: R1 a fresh store with chunks gets vectors equal to chunks; R2 the state is readable while the build runs
("building", done of total); R3 no provider says "not built" and names the command; R4 a store with no chunks
starts nothing; R5 a store whose vectors are current starts no second build; R6 the db=None legacy path embeds
instead of failing on None; R7 a search that ran BEFORE the build ended sees the vectors afterwards, with no
reload; R9 a load that does not ask for embeddings starts nothing.
"""

import threading
from unittest.mock import patch

from synapt.recall.core import TranscriptChunk, TranscriptIndex
from synapt.recall.storage import RecallDB

_DIM = 384
_PROVIDER = "synapt.recall.embeddings.get_embedding_provider"


class _Provider:
    """Deterministic 384-wide vectors; optionally blocks the first batch until `gate` is set."""

    def __init__(self, gate=None, started=None):
        self.calls = 0
        self.gate = gate
        self.started = started

    def embed(self, texts):
        self.calls += 1
        if len(texts) == 1:
            # a query embedding is never held up: only the build's batches wait on the gate
            return [[0.1 + 0.01 * (len(texts[0]) % 7)] * _DIM]
        if self.started is not None:
            self.started.set()
        if self.gate is not None:
            assert self.gate.wait(15), "the test never released the provider"
        return [[0.1 + 0.01 * (len(t) % 7)] * _DIM for t in texts]

    def embed_single(self, text):
        return self.embed([text])[0]


def _chunks(n=3):
    return [
        TranscriptChunk(
            id=f"c{i}", session_id=f"session-{i:03d}", timestamp=f"2026-01-0{i + 1}T10:00:00Z", turn_index=0,
            user_text=f"question {i} about the deployment pipeline", assistant_text=f"answer {i}",
        )
        for i in range(n)
    ]


def _open(tmp_path, chunks, provider, use_embeddings=True):
    db = RecallDB(tmp_path / "recall.db")
    db.save_chunks(chunks)
    with patch(_PROVIDER, return_value=provider):
        index = TranscriptIndex(chunks, use_embeddings=use_embeddings, cache_dir=tmp_path, db=db)
    return db, index


def _loaded(index):
    """The chunk vectors the index has loaded, {rowid: vector}: the numpy matrix when it loaded, else the dict
    (the no-numpy path). The index no longer keeps both."""
    if index._emb_matrix is not None:
        return {r: index._emb_matrix[i].tolist() for i, r in enumerate(index._emb_rowids)}
    return dict(index._all_embeddings)


def _join(index, secs=15):
    thread = getattr(index, "_embedding_build_thread", None)
    assert thread is not None, "no chunk-embedding build was started"
    thread.join(secs)
    assert not thread.is_alive(), "the build did not finish"


def test_R1_a_store_with_chunks_and_no_vectors_gets_one_vector_per_chunk(tmp_path):
    db, index = _open(tmp_path, _chunks(3), _Provider())
    _join(index)
    assert db.has_embeddings()
    assert len(db.get_all_embeddings()) == 3
    assert index._embedding_status == "active", index._embedding_status
    assert db.get_metadata("embedding_hash") == index._content_hash()


def test_R2_the_state_is_readable_while_the_build_runs(tmp_path):
    gate, started = threading.Event(), threading.Event()
    db, index = _open(tmp_path, _chunks(3), _Provider(gate=gate, started=started))
    assert started.wait(15), "the build never reached the provider"
    assert index._embedding_status == "building", index._embedding_status
    done, total = index._embedding_progress
    assert (done, total) == (0, 3), (done, total)
    gate.set()
    _join(index)
    assert index._embedding_progress == (3, 3)
    assert index._embedding_status == "active"


def test_R3_no_provider_says_not_built_and_names_the_command(tmp_path):
    db, index = _open(tmp_path, _chunks(3), None)
    assert index._embedding_status == "not built", index._embedding_status
    assert "synapt recall build" in index._embedding_reason, index._embedding_reason
    assert not db.has_embeddings()


def test_R4_a_store_with_no_chunks_starts_nothing(tmp_path):
    provider = _Provider()
    db, index = _open(tmp_path, [], provider)
    assert getattr(index, "_embedding_build_thread", None) is None
    assert provider.calls == 0


def _seed(tmp_path, chunks, hash_value, embedded=None):
    """A store that already holds one vector per chunk, saved with the db's own calls."""
    db = RecallDB(tmp_path / "recall.db")
    db.save_chunks(chunks)
    rowids = [r[0] for r in db._conn.execute("SELECT rowid FROM chunks ORDER BY rowid").fetchall()]
    db.save_embeddings({r: [0.5] * _DIM for r in rowids[:embedded]})
    db.set_metadata("embedding_hash", db.content_hash() if hash_value is None else hash_value)
    return db


def test_R5_a_store_whose_vectors_are_current_starts_no_build(tmp_path):
    # Seeded directly, so this row does not depend on the first build existing: it is a control that is
    # green before and after the change, and turns red under the mutant "start unconditionally".
    chunks = _chunks(3)
    db = _seed(tmp_path, chunks, None)
    provider = _Provider()
    with patch(_PROVIDER, return_value=provider):
        index = TranscriptIndex(chunks, use_embeddings=True, cache_dir=tmp_path, db=db)
    assert getattr(index, "_embedding_build_thread", None) is None
    assert provider.calls == 0


def test_R6_the_legacy_path_with_no_db_embeds_instead_of_failing_on_none(tmp_path):
    with patch(_PROVIDER, return_value=_Provider()):
        index = TranscriptIndex(_chunks(3), use_embeddings=True, cache_dir=tmp_path, db=None)
    assert index._embeddings is not None and len(index._embeddings) == 3, index._embeddings


def test_R7_a_search_that_ran_before_the_build_ended_sees_the_vectors_after_it(tmp_path):
    gate, started = threading.Event(), threading.Event()
    db, index = _open(tmp_path, _chunks(3), _Provider(gate=gate, started=started))
    assert started.wait(15)
    with patch(_PROVIDER, return_value=_Provider()):
        index.lookup("deployment pipeline", max_chunks=3, max_tokens=500)  # a search DURING the build
    assert not _loaded(index), "nothing is built yet, so nothing is loaded"
    gate.set()
    _join(index)
    with patch(_PROVIDER, return_value=_Provider()):
        index.lookup("answer about the pipeline", max_chunks=3, max_tokens=500)  # a different query, same index: the query cache would otherwise answer
    assert len(_loaded(index)) == 3, len(_loaded(index))


def test_R7b_the_same_handoff_through_the_stale_hash_build_that_exists_today(tmp_path):
    # Old vectors, stale hash: dev already starts a rebuild here. A search that loads the OLD matrix before the
    # rebuild ends must read the NEW vectors afterwards. Red on dev for the reason the generation counter fixes.
    chunks = _chunks(3)
    db = _seed(tmp_path, chunks, "stale-hash", embedded=1)  # two chunks left for the build to embed
    gate, started = threading.Event(), threading.Event()
    with patch(_PROVIDER, return_value=_Provider(gate=gate, started=started)):
        index = TranscriptIndex(chunks, use_embeddings=True, cache_dir=tmp_path, db=db)
        assert started.wait(15), "the stale-hash rebuild never started"
        index.lookup("deployment pipeline", max_chunks=3, max_tokens=500)  # loads the OLD matrix
    old = [v[0] for v in _loaded(index).values()]
    assert old == [0.5], old
    gate.set()
    _join(index)
    with patch(_PROVIDER, return_value=_Provider()):
        index.lookup("answer about the pipeline", max_chunks=3, max_tokens=500)
    new = [v[0] for v in _loaded(index).values()]
    assert len(new) == 3, new


def test_R9_a_load_that_does_not_ask_for_embeddings_starts_nothing(tmp_path):
    provider = _Provider()
    db, index = _open(tmp_path, _chunks(3), provider, use_embeddings=False)
    assert getattr(index, "_embedding_build_thread", None) is None
    assert provider.calls == 0


# --- the build's child runs at a lower priority ------------------------------------------------------

import os
import sys

import pytest

from synapt.recall import embeddings as emb


@pytest.mark.skipif(sys.platform == "win32" or not hasattr(os, "getpriority"), reason="POSIX nice only")
def test_R8_the_build_child_runs_at_the_named_lower_priority(monkeypatch):
    monkeypatch.setenv("RECALL_EMBED_CHILD_FAKE", "1")
    base = os.getpriority(os.PRIO_PROCESS, 0)
    child = emb.ChildEmbeddings(nice=7)
    try:
        child.embed(["x"])
        assert os.getpriority(os.PRIO_PROCESS, child._proc.pid) == min(19, base + 7)
    finally:
        child.close()


@pytest.mark.skipif(sys.platform == "win32" or not hasattr(os, "getpriority"), reason="POSIX nice only")
def test_R8c_a_child_with_nice_zero_keeps_the_priority_of_its_parent(monkeypatch):
    monkeypatch.setenv("RECALL_EMBED_CHILD_FAKE", "1")
    child = emb.ChildEmbeddings(nice=0)
    try:
        child.embed(["x"])
        assert os.getpriority(os.PRIO_PROCESS, child._proc.pid) == os.getpriority(os.PRIO_PROCESS, 0)
    finally:
        child.close()


def test_R8b_a_build_gets_its_own_child_while_queries_keep_the_shared_one(monkeypatch):
    shared = emb.ChildEmbeddings()
    monkeypatch.setattr(emb, "get_embedding_provider", lambda prefer_local=True: shared)
    monkeypatch.delenv("RECALL_EMBED_BUILD_NICE", raising=False)
    monkeypatch.setattr(emb, "available_memory_bytes", lambda: 64 * 1024 ** 3)  # room for two helpers
    built = emb.get_build_embedding_provider()
    assert built is not shared and built._nice == emb.DEFAULT_BUILD_NICE
    monkeypatch.setenv("RECALL_EMBED_BUILD_NICE", "0")
    assert emb.get_build_embedding_provider() is shared  # 0 turns it off
    plain = _Provider()
    monkeypatch.setattr(emb, "get_embedding_provider", lambda prefer_local=True: plain)
    assert emb.get_build_embedding_provider() is plain  # an in-process provider is returned as it is


# --- one build per store: several servers share one store ---------------------------------------------

import time



def _stale():
    # imported lazily: on a version without the claim the name does not exist, and a module-level import
    # would turn every row in this file into one collection error instead of one failing row each
    from synapt.recall.core import EMBED_CLAIM_STALE_S
    return EMBED_CLAIM_STALE_S


def test_C1_two_opens_of_one_store_run_at_most_one_build(tmp_path):
    gate, started = threading.Event(), threading.Event()
    first_provider = _Provider(gate=gate, started=started)
    db1, first = _open(tmp_path, _chunks(3), first_provider)
    assert started.wait(15)
    # a second server opens the SAME store while the first build is running
    second_provider = _Provider()
    db2 = RecallDB(tmp_path / "recall.db")
    with patch(_PROVIDER, return_value=second_provider):
        second = TranscriptIndex(_chunks(3), use_embeddings=True, cache_dir=tmp_path, db=db2)
    assert getattr(second, "_embedding_build_thread", None) is None, "the second open started its own build"
    assert second._embedding_status == "building", second._embedding_status
    assert second_provider.calls == 0
    gate.set()
    _join(first)
    assert db1.embedded_chunk_count() == 3


def test_C2_a_claim_whose_owner_stopped_heartbeating_is_taken_over(tmp_path):
    chunks = _chunks(3)
    db = RecallDB(tmp_path / "recall.db")
    db.save_chunks(chunks)
    assert db.claim_embedding_build("dead-owner:1", _stale(), now=time.time() - 10 * _stale())
    with patch(_PROVIDER, return_value=_Provider()):
        index = TranscriptIndex(chunks, use_embeddings=True, cache_dir=tmp_path, db=db)
    _join(index)
    assert db.embedded_chunk_count() == 3


def test_C3_the_claim_is_released_when_the_build_ends(tmp_path):
    db, index = _open(tmp_path, _chunks(3), _Provider())
    _join(index)
    assert db.embedding_build_claim(_stale()) is None


def test_C4_a_live_claim_is_not_taken_by_another_owner_and_heartbeat_keeps_it(tmp_path):
    db = RecallDB(tmp_path / "recall.db")
    assert db.claim_embedding_build("a:1", _stale())
    assert not db.claim_embedding_build("b:2", _stale())
    assert not db.heartbeat_embedding_build("b:2", _stale())
    db.release_embedding_build("b:2")  # not b's to release
    assert db.embedding_build_claim(_stale()) is not None
    assert db.heartbeat_embedding_build("a:1", _stale())
    db.release_embedding_build("a:1")
    assert db.embedding_build_claim(_stale()) is None


def test_C5_each_batch_is_saved_as_it_is_made_not_held_until_the_end(tmp_path, monkeypatch):
    # Holding every vector as Python floats until the end is about 12 KB per chunk (several GB for a
    # 350,000-chunk store) and loses everything if the build is interrupted. Save per batch.
    from synapt.recall import core
    monkeypatch.setattr(core, "EMBED_BATCH", 2)
    second_batch_reached = threading.Event()
    release = threading.Event()

    class _TwoBatch:
        calls = 0

        def embed(self, texts):
            _TwoBatch.calls += 1
            if len(texts) == 1:
                return [[0.1] * _DIM]
            if _TwoBatch.calls >= 2:
                second_batch_reached.set()
                assert release.wait(15)
            return [[0.1] * _DIM for _ in texts]

        def embed_single(self, text):
            return self.embed([text])[0]

    db, index = _open(tmp_path, _chunks(5), _TwoBatch())
    assert second_batch_reached.wait(15)
    assert db.embedded_chunk_count() == 2, db.embedded_chunk_count()  # the first batch is already on disk
    release.set()
    _join(index)
    assert db.embedded_chunk_count() == 5


# --- found by a read of the first range: three holes the rows above route around ---


def test_R7c_the_same_query_asked_during_the_build_and_after_it_is_answered_afresh(tmp_path):
    gate, started = threading.Event(), threading.Event()
    db, index = _open(tmp_path, _chunks(3), _Provider(gate=gate, started=started))
    assert started.wait(15)
    with patch(_PROVIDER, return_value=_Provider()):
        index.lookup("deployment pipeline", max_chunks=3, max_tokens=500)  # asked DURING the build: keyword-only
    assert not _loaded(index)
    gate.set()
    _join(index)
    with patch(_PROVIDER, return_value=_Provider()):
        index.lookup("deployment pipeline", max_chunks=3, max_tokens=500)  # the SAME question, after the build
    assert len(_loaded(index)) == 3, "the repeat was answered from the cache, so the vectors never loaded"


def _idle_server_state(monkeypatch, cached):
    from synapt.recall import server

    monkeypatch.setattr(server, "_cached_index", cached)
    monkeypatch.setattr(server, "_calls_in_flight", 0)
    monkeypatch.setattr(server, "_last_activity", 100.0)
    dropped = []
    monkeypatch.setattr(server, "_invalidate_cache", lambda: (dropped.append(1), setattr(server, "_cached_index", None)))
    monkeypatch.setattr(server, "_trim_allocator", lambda: None)
    return server, dropped


def test_R12_the_idle_release_waits_while_a_build_is_running(tmp_path, monkeypatch):
    gate, started = threading.Event(), threading.Event()
    db, index = _open(tmp_path, _chunks(3), _Provider(gate=gate, started=started))
    assert started.wait(15)
    server, dropped = _idle_server_state(monkeypatch, index)
    try:
        assert server._release_if_idle(600, now=100.0 + 10_000) is False
        assert dropped == [], "a release during a build frees nothing: the thread holds the index"
    finally:
        gate.set()
    _join(index)
    assert server._release_if_idle(600, now=100.0 + 10_000) is True  # once the build is over it releases as before



# --- found on a real store (a timed window on the frozen head): the build FAILED at once there ---


def _real_sharded_store(directory, n=3):
    """A store laid out as the product lays it out: index.db plus a data shard, chunks loaded lazily."""
    from synapt.recall.sharded_db import ShardedRecallDB

    index_db = RecallDB(directory / "index.db")
    data_db = RecallDB(directory / "data_001.db")
    data_db.save_chunks(_chunks(n))
    index_db.close()
    data_db.close()
    return ShardedRecallDB


def test_R14_a_real_store_loaded_lazily_builds_to_active_and_writes_every_vector(tmp_path):
    """The rows above hand the index its chunks in memory, so the build never reads chunk text through
    a database handle. A real store is loaded lazily: the build thread then has to read the text, and
    it must do so through a handle of its own, never the one the index opened in another thread."""
    ShardedRecallDB = _real_sharded_store(tmp_path)
    with patch(_PROVIDER, return_value=_Provider()):
        index = TranscriptIndex.load(tmp_path, use_embeddings=True)
        assert index._lazy_chunks, "the fixture must be a lazily loaded store, or this row proves nothing"
        _join(index)
    assert index._embedding_status == "active", (index._embedding_status, index._embedding_reason)
    check = ShardedRecallDB.open(tmp_path)
    try:
        assert check.embedded_chunk_count() == 3
    finally:
        check.close()


# --- the two things a timed run on a 353,165-chunk store asked for: a refresh after the read, and bounded reads ---


def test_R15_the_claim_is_refreshed_after_a_slow_text_read_and_before_the_first_batch(tmp_path, monkeypatch):
    """The text read can take longer than the stale limit on a big store. Without a refresh right after
    it, a second opener reads the claim as dead and starts a second build."""
    from synapt.recall import core

    monkeypatch.setattr(core, "EMBED_CLAIM_STALE_S", 1.0)
    real = TranscriptIndex._chunk_texts_for_build

    def slow_read(self, db, start, stop):
        out = real(self, db, start, stop)
        time.sleep(1.6)  # a read slower than the (lowered) stale limit
        return out

    monkeypatch.setattr(TranscriptIndex, "_chunk_texts_for_build", slow_read)
    gate, started = threading.Event(), threading.Event()
    db1, first = _open(tmp_path, _chunks(3), _Provider(gate=gate, started=started))
    try:
        assert started.wait(15)  # the read is done and the first batch is held inside embed()
        db2 = RecallDB(tmp_path / "recall.db")
        with patch(_PROVIDER, return_value=_Provider()):
            second = TranscriptIndex(_chunks(3), use_embeddings=True, cache_dir=tmp_path, db=db2)
        assert getattr(second, "_embedding_build_thread", None) is None, (
            "the second open took the claim: nothing refreshed it after the slow read"
        )
    finally:
        gate.set()
    _join(first)


def test_R16_the_texts_are_read_a_slice_at_a_time_not_the_whole_store_up_front(tmp_path, monkeypatch):
    from synapt.recall import core

    monkeypatch.setattr(core, "EMBED_SLICE", 2)
    reads = []
    real = TranscriptIndex._chunk_texts_for_build

    def recording(self, db, start, stop):
        reads.append((start, stop))
        return real(self, db, start, stop)

    monkeypatch.setattr(TranscriptIndex, "_chunk_texts_for_build", recording)
    db, index = _open(tmp_path, _chunks(5), _Provider())
    _join(index)
    assert reads == [(0, 2), (2, 4), (4, 5)], reads
    assert db.embedded_chunk_count() == 5


# --- the trade the claim keeper makes: a hung build must not hold the claim for ever ---


def test_R17_a_build_that_makes_no_progress_stops_refreshing_so_the_takeover_still_works(tmp_path, monkeypatch):
    from synapt.recall import core

    monkeypatch.setattr(core, "EMBED_CLAIM_STALE_S", 1.0)
    monkeypatch.setattr(core, "EMBED_CLAIM_STALL_FACTOR", 2)  # no batch for 2 s: the keeper gives up
    from synapt.recall.sharded_db import ShardedRecallDB

    saves_by_thread = []
    for cls in (RecallDB, ShardedRecallDB):
        real_save = cls.save_embeddings

        def recording(self, embeddings, _real=real_save, **kwargs):
            saves_by_thread.append(threading.current_thread())
            return _real(self, embeddings, **kwargs)

        monkeypatch.setattr(cls, "save_embeddings", recording)
    gate, started = threading.Event(), threading.Event()
    first_provider = _Provider(gate=gate, started=started)
    db1, first = _open(tmp_path, _chunks(3), first_provider)
    try:
        assert started.wait(15)  # the first batch is inside embed() and stays there: a hung provider
        time.sleep(4.5)  # past the stall ceiling and then past the stale limit
        db2 = RecallDB(tmp_path / "recall.db")
        with patch(_PROVIDER, return_value=_Provider()):
            second = TranscriptIndex(_chunks(3), use_embeddings=True, cache_dir=tmp_path, db=db2)
        assert getattr(second, "_embedding_build_thread", None) is not None, (
            "a hung build held the claim for ever: nothing stopped refreshing it"
        )
        _join(second)
        assert db2.embedded_chunk_count() == 3
    finally:
        gate.set()
    first_thread = first._embedding_build_thread
    _join(first)
    assert first_provider.calls == 1, "the build that lost its claim went on to a second batch"
    assert first_thread not in saves_by_thread, "the build that lost its claim wrote a batch after the takeover"


def test_R18_every_saved_vector_belongs_to_its_own_chunk_across_slices_and_batches(tmp_path, monkeypatch):
    """The other rows use a vector that depends only on the text length, so an offset error in a slice or a
    batch would keep the count right and every row green. Here the vector carries the chunk's own number."""
    import re

    from synapt.recall import core

    monkeypatch.setattr(core, "EMBED_SLICE", 4)
    monkeypatch.setattr(core, "EMBED_BATCH", 3)  # 11 chunks: three slices, four batches

    class _Numbered:
        def embed(self, texts):
            out = []
            for t in texts:
                m = re.search(r"question (\d+)", t)
                out.append([float(m.group(1)) if m else -1.0] + [0.0] * (_DIM - 1))
            return out

        def embed_single(self, text):
            return self.embed([text])[0]

    ShardedRecallDB = _real_sharded_store(tmp_path, n=11)
    with patch(_PROVIDER, return_value=_Numbered()):
        index = TranscriptIndex.load(tmp_path, use_embeddings=True)
        assert index._lazy_chunks
        _join(index)
    assert index._embedding_status == "active", (index._embedding_status, index._embedding_reason)
    check = ShardedRecallDB.open(tmp_path)
    try:
        matrix, rowids = check.get_all_embeddings_numpy()
        assert len(rowids) == 11
        chunks_by_rowid = check.load_chunks_by_rowids(list(rowids))
        for k, rowid in enumerate(rowids):
            own = int(re.search(r"question (\d+)", chunks_by_rowid[rowid].text).group(1))
            assert int(matrix[k][0]) == own, f"rowid {rowid}: holds the vector of chunk {int(matrix[k][0])}, not its own {own}"
    finally:
        check.close()


def test_R19_a_build_that_keeps_making_progress_is_not_cut_off_by_the_stall_ceiling(tmp_path, monkeypatch):
    """R17 pins that a stalled build gives up. This pins the other half: no single slice read or batch comes
    near the ceiling here, yet the whole build runs about four times past it, so it only survives if the
    progress stamp moves after every slice read AND after every batch."""
    import time

    from synapt.recall import core

    monkeypatch.setattr(core, "EMBED_CLAIM_STALE_S", 1.0)
    monkeypatch.setattr(core, "EMBED_CLAIM_STALL_FACTOR", 2)  # ceiling: 2 s without a stamp
    monkeypatch.setattr(core, "EMBED_BATCH", 1)
    monkeypatch.setattr(core, "EMBED_SLICE", 2)  # 6 chunks: three slices, six batches
    real_read = TranscriptIndex._chunk_texts_for_build

    def slow_read(self, db, start, stop):
        time.sleep(1.5)  # a read plus one batch (2.2 s) is past the ceiling: the stamp after the read matters
        return real_read(self, db, start, stop)

    monkeypatch.setattr(TranscriptIndex, "_chunk_texts_for_build", slow_read)

    class _Slow:
        def embed(self, texts):
            time.sleep(0.7)  # two batches (1.4 s) plus the next read (1.5 s) is past it: the stamp after each batch matters
            return [[0.1] * _DIM for _ in texts]

        def embed_single(self, text):
            return self.embed([text])[0]

    started = time.monotonic()
    db, first = _open(tmp_path, _chunks(6), _Slow())
    time.sleep(3.0)  # mid-build, past the stale limit: a second opener must still be refused
    db2 = RecallDB(tmp_path / "recall.db")
    with patch(_PROVIDER, return_value=_Slow()):
        second = TranscriptIndex(_chunks(6), use_embeddings=True, cache_dir=tmp_path, db=db2)
    assert getattr(second, "_embedding_build_thread", None) is None, "a progressing build lost its claim"
    _join(first, secs=40)
    assert time.monotonic() - started > 4.0, "the build was not longer than the ceiling: the row proves nothing"
    assert first._embedding_status == "active", (first._embedding_status, first._embedding_reason)
    assert db.embedded_chunk_count() == 6


def test_R20_an_index_whose_chunks_are_saved_only_after_it_is_built_starts_the_first_build(tmp_path):
    """`synapt build` constructs the index BEFORE it saves the chunks. The constructor then sees a store with
    no chunks and reports "not built"; once `save` has written them, the first build has to start from there,
    or the command says it is building the embeddings and finishes without them."""
    db = RecallDB(tmp_path / "recall.db")  # an EMPTY store: nothing saved yet
    with patch(_PROVIDER, return_value=_Provider()):
        index = TranscriptIndex(_chunks(3), use_embeddings=True, cache_dir=tmp_path, db=db)
        assert index._embedding_status == "not built", index._embedding_status
        assert getattr(index, "_embedding_build_thread", None) is None
        index.save(tmp_path)
    _join(index)
    assert index._embedding_status == "active", (index._embedding_status, index._embedding_reason)
    assert db.embedded_chunk_count() == 3

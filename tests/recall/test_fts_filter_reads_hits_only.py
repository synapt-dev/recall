"""A sharded store's FTS lookup filters its hits by reading those hits, not whole tables.

``ShardedRecallDB.fts_search``, ``fts_search_raw`` and ``fts_search_by_session`` drop a base hit when a query-tail
row replaces its id or its session is suppressed. They used to read every chunk's id and session from each shard,
and every tail row's id, on every call, to filter a few hits. They now read the id and session of the hits only,
and ask the tail about those ids only. The filter must keep the same answers, and must stay fresh when another
connection changes the tail between two lookups.
"""

from __future__ import annotations

import pytest

from synapt.recall.core import TranscriptChunk
from synapt.recall.sharded_db import ShardedRecallDB
from synapt.recall.storage import RecallDB

WORD = "harbour"


def _chunk(chunk_id: str, session_id: str, turn_index: int = 0) -> TranscriptChunk:
    return TranscriptChunk(
        id=chunk_id,
        session_id=session_id,
        timestamp=f"2026-08-30T00:00:{turn_index:02d}Z",
        turn_index=turn_index,
        user_text=f"{WORD} note {chunk_id}",
        assistant_text="",
    )


def _cursor(tmp_path, *, suppresses_base: bool) -> dict:
    return {
        "transcript_path": str(tmp_path / "source.jsonl"),
        "observed_complete_offset": 1,
        "rewind_offset": 0,
        "rewind_turn_index": 0,
        "source_size": 1,
        "source_mtime_ns": 1,
        "observed_prefix_sha256": "digest",
        "latest_projected_timestamp": "",
        "last_attempt_at": "2026-08-30T00:00:00+00:00",
        "last_success_at": "2026-08-30T00:00:00+00:00",
        "suppresses_base": suppresses_base,
    }


def _write_tail(index_db_path, tmp_path, tail) -> None:
    db = RecallDB(index_db_path)
    try:
        for source_key, session_id, chunk_ids, suppresses in tail:
            db.replace_query_tail(
                source_key=source_key,
                session_id=session_id,
                rewind_offset=0,
                chunks=[_chunk(cid, session_id, i) for i, cid in enumerate(chunk_ids)],
                cursor=_cursor(tmp_path, suppresses_base=suppresses),
            )
    finally:
        db.close()


def _store(tmp_path, layout: str, *, base=(), tail=()):
    """``base`` is ``[(chunk_id, session_id)]``; ``tail`` is ``[(source_key, session_id, [chunk_id], suppresses)]``.

    ``monolithic`` keeps chunks and tail in recall.db; ``sharded`` keeps chunks in two data shards and the tail in
    index.db, as a sharded store does."""
    index_dir = tmp_path / "index"
    index_dir.mkdir()
    if layout == "monolithic":
        index_db_path = index_dir / "recall.db"
        db = RecallDB(index_db_path)
        if base:
            db.save_chunks([_chunk(cid, sid, i) for i, (cid, sid) in enumerate(base)])
        db.close()
    else:
        index_db_path = index_dir / "index.db"
        RecallDB(index_db_path).close()
        halves = [base[0::2], base[1::2]]
        for n, part in enumerate(halves, start=1):
            shard = RecallDB(index_dir / f"data_{n:04d}.db")
            if part:
                shard.save_chunks([_chunk(cid, sid, i) for i, (cid, sid) in enumerate(part)])
            shard.close()
    _write_tail(index_db_path, tmp_path, tail)
    return index_dir, index_db_path


def _hit_sources(db: ShardedRecallDB, hits) -> set[tuple[str, str]]:
    """``{(chunk_id, "base" | "tail")}`` for the hits, each read from the table that holds it.

    Read straight from RecallDB, never through ShardedRecallDB.load_chunks_by_rowids: that loader applies the
    same suppression, so a hit the filter wrongly kept would vanish here and the test could not see it. Every
    hit must resolve to exactly one row.
    """
    sources = []
    for rowid, _ in hits:
        if rowid < 0:
            chunk = db._index.load_query_tail_chunks_by_rowids([-rowid])[-rowid]
            sources.append((chunk.id, "tail"))
        else:
            shard_idx, local = db._decode_chunk_rowid(rowid) if db._data_dbs else (0, rowid)
            store = db._data_dbs[shard_idx - 1] if db._data_dbs else db._index
            sources.append((RecallDB.load_chunks_by_rowids(store, [local])[local].id, "base"))
    assert len(sources) == len(set(sources)), f"a hit came back twice: {sources}"
    return set(sources)


# (name, base, tail, the hits a reader should get)
MATRIX = [
    ("base only", [("a:0", "a"), ("b:0", "b")], [], {("a:0", "base"), ("b:0", "base")}),
    ("tail replaces a base id", [("a:0", "a"), ("b:0", "b")], [("src-a", "a", ["a:0"], False)],
     {("a:0", "tail"), ("b:0", "base")}),
    ("a suppressed session hides its base rows", [("a:0", "a"), ("a:1", "a"), ("b:0", "b")],
     [("src-a", "a", [], True)], {("b:0", "base")}),
    ("suppressed session, same id in the tail", [("a:0", "a"), ("b:0", "b")], [("src-a", "a", ["a:0"], True)],
     {("a:0", "tail"), ("b:0", "base")}),
    ("suppressed base id reused by a tail row in another session", [("a:0", "a"), ("b:0", "b")],
     [("src-a", "a", [], True), ("src-c", "c", ["a:0"], False)], {("a:0", "tail"), ("b:0", "base")}),
    ("tail only", [], [("src-a", "a", ["a:0", "a:1"], False)], {("a:0", "tail"), ("a:1", "tail")}),
]

SEARCHES = {
    "fts_search": lambda db: db.fts_search(WORD, limit=50),
    "fts_search_raw": lambda db: db.fts_search_raw(WORD, limit=50),
    "fts_search_by_session": lambda db: db.fts_search_by_session(WORD, ["a", "b", "c"], limit=50),
}


@pytest.mark.parametrize("layout", ["monolithic", "sharded"])
@pytest.mark.parametrize("search", list(SEARCHES))
@pytest.mark.parametrize("name,base,tail,expected", MATRIX, ids=[row[0] for row in MATRIX])
def test_the_filter_keeps_what_a_reader_sees(tmp_path, layout, search, name, base, tail, expected):
    index_dir, _ = _store(tmp_path, layout, base=base, tail=tail)
    db = ShardedRecallDB.open(index_dir)
    try:
        assert bool(db._data_dbs) is (layout == "sharded"), "fixture: the layout under test"
        assert _hit_sources(db, SEARCHES[search](db)) == expected
    finally:
        db.close()


@pytest.mark.parametrize("layout", ["monolithic", "sharded"])
@pytest.mark.parametrize("search", list(SEARCHES))
def test_another_connections_tail_write_is_seen_by_the_next_lookup(tmp_path, layout, search):
    """The tail can change between two lookups on one open store; the second lookup must see the change."""
    index_dir, index_db_path = _store(tmp_path, layout, base=[("a:0", "a"), ("b:0", "b")])
    db = ShardedRecallDB.open(index_dir)
    try:
        assert _hit_sources(db, SEARCHES[search](db)) == {("a:0", "base"), ("b:0", "base")}
        _write_tail(index_db_path, tmp_path, [("src-a", "a", ["a:0"], False), ("src-b", "b", [], True)])
        assert _hit_sources(db, SEARCHES[search](db)) == {("a:0", "tail")}
    finally:
        db.close()


@pytest.mark.parametrize("layout", ["monolithic", "sharded"])
@pytest.mark.parametrize("search", list(SEARCHES))
def test_a_lookup_reads_no_whole_table_map(tmp_path, monkeypatch, layout, search):
    """None of the three whole-table reads runs during a lookup; the control shows the spy records a call."""
    index_dir, _ = _store(
        tmp_path, layout, base=[("a:0", "a"), ("b:0", "b")], tail=[("src-a", "a", ["a:0"], False)],
    )
    calls: list[str] = []
    for name in ("chunk_id_map", "chunk_session_map", "query_tail_id_rowid_map"):
        real = getattr(RecallDB, name)

        def spy(self, _real=real, _name=name):
            calls.append(_name)
            return _real(self)

        monkeypatch.setattr(RecallDB, name, spy)
    db = ShardedRecallDB.open(index_dir)
    try:
        db._index.chunk_id_map()
        assert calls == ["chunk_id_map"], "control: the spy records a whole-table read"
        calls.clear()
        assert SEARCHES[search](db)
        assert calls == []
    finally:
        db.close()


def test_the_hit_readers_answer_only_for_what_they_are_asked(tmp_path):
    db = RecallDB(tmp_path / "recall.db")
    try:
        db.save_chunks([_chunk("a:0", "a", 0), _chunk("b:0", "b", 1)])
        rowids = sorted(db.chunk_id_map())
        assert db.chunk_refs_for_rowids([rowids[0], rowids[0], 999999]) == {rowids[0]: ("a:0", "a")}
        assert db.chunk_refs_for_rowids([]) == {}
        db.replace_query_tail(
            source_key="src", session_id="a", rewind_offset=0, chunks=[_chunk("a:0", "a")],
            cursor=_cursor(tmp_path, suppresses_base=False),
        )
        assert db.query_tail_ids_among(["a:0", "b:0", "a:0"]) == {"a:0"}
        assert db.query_tail_ids_among([]) == set()
    finally:
        db.close()


def test_more_hits_than_one_sql_batch(tmp_path):
    """The hit readers batch their IN lists; 1,950 rowids and ids cross two batch edges."""
    db = RecallDB(tmp_path / "recall.db")
    try:
        db.save_chunks([_chunk(f"s:{i}", "s", i % 60) for i in range(1950)])
        rowids = sorted(db.chunk_id_map())
        assert len(db.chunk_refs_for_rowids(rowids)) == 1950
        db.replace_query_tail(
            source_key="src", session_id="s", rewind_offset=0,
            chunks=[_chunk(f"s:{i}", "s", i % 60) for i in range(0, 1950, 2)],
            cursor=_cursor(tmp_path, suppresses_base=False),
        )
        assert len(db.query_tail_ids_among([f"s:{i}" for i in range(1950)])) == 975
    finally:
        db.close()

"""The content hash of a store kept oldest first reads rowid ranges and gives the timestamp-order query's digest.

H1 real defaults: a flat store made by the usual build, hashed through the call the server's check makes, with no
   value set by the test: today's digest, through the query, which reads such a store in its order on disk.
H2 real defaults after a split and a publish (oldest first on disk): today's digest, read in ranges.
H3 two rows of one timestamp across a range edge and inside a range: today's digest, in ranges.
H4 one row out of order, found after earlier ranges were hashed: today's digest, from the query.
H5 a timestamp that is NULL, or not text: today's digest, from the query.
H6 a store kept newest first: today's digest, from the query, with no range read.
H7 gaps in the rowids wider than a range: the walk steps over them; today's digest, in ranges.
H8 an empty store, and a sharded store with an empty shard: today's digest.
H9 a whole recall.db with its rows in mixed order: today's digest, from the query.
H10 one shard out of order beside one in order: today's digest, from the query, every shard's walk ended.
H11 a row saved on another handle between two ranges: the walk sees the store as it was when it began.
H12 a timestamp column with its own collation: today's digest, from the query.
H13 a caller's open transaction: the hash reads inside it and leaves it open, as the one query did.
H14 more rows of one timestamp than a range holds, over two range edges: today's digest, in ranges.
H15 equal timestamps in two shards: today's digest, in ranges.
H16 real defaults through the server: a store from the usual build with its vectors, one search; the check the
    load makes reads the store by the query, as before, and starts no build.
"""

import hashlib
import heapq
import random
import sqlite3
import types

import pytest

from synapt.recall import sharding, storage
from synapt.recall.core import TranscriptChunk, TranscriptIndex
from synapt.recall.sharded_db import ShardedRecallDB
from synapt.recall.sharding import split_monolithic_db
from synapt.recall.storage import RecallDB, _chunks_newest_first, _chunk_content_digest

_QUERY = "ORDER BY timestamp DESC, rowid DESC"


def _today(conns):
    """The digest as the one-query code computed it before the ranges: the reference every row compares with."""
    h = hashlib.sha256()
    cursors = [
        c.execute("SELECT timestamp, rowid, id, user_text, assistant_text, tool_content FROM chunks " + _QUERY)
        for c in conns
    ]
    for _, _, chunk_id, u, a, t in heapq.merge(*cursors, key=lambda r: (r[0], r[1]), reverse=True):
        h.update(f"{chunk_id}|{u or ''}|{a or ''}|{t or ''}\n".encode())
    return h.hexdigest()[:16]


def _traced(*conns):
    statements = []
    for c in conns:
        c.set_trace_callback(statements.append)
    return statements


def _read_by_query(statements):
    return any(_QUERY in s for s in statements)


def _ranges(statements):
    return [s for s in statements if "WHERE rowid >= " in s]


def _usual_chunks(n):
    """Chunks as a build makes them; every 50th shares the timestamp of the one before it."""
    chunks = []
    for i in range(n):
        second = i - 1 if i % 50 == 1 else i
        chunks.append(TranscriptChunk(
            id=f"s{i // 20:04d}:t{i % 20}", session_id=f"s{i // 20:04d}",
            timestamp=f"2026-03-01T{second // 3600:02d}:{second // 60 % 60:02d}:{second % 60:02d}Z", turn_index=i % 20,
            user_text=f"question {i}", assistant_text=f"answer {i}", tool_content=f"tool {i}" if i % 3 else "",
        ))
    return chunks


def _usual_store(path, n=600):
    TranscriptIndex(_usual_chunks(n), use_embeddings=False, cache_dir=path,
                    db=RecallDB(path / "recall.db")).save(path)


def _plain(path, rows, timestamp_decl="TEXT NOT NULL"):
    """A chunks table holding ``(rowid, timestamp)`` rows in that physical order, with the columns the hash reads."""
    conn = sqlite3.connect(path)
    conn.execute(f"CREATE TABLE chunks (rowid INTEGER PRIMARY KEY, id TEXT, timestamp {timestamp_decl}, "
                 "user_text TEXT, assistant_text TEXT, tool_content TEXT)")
    conn.execute("CREATE INDEX idx_chunks_timestamp ON chunks(timestamp)")
    for rowid, ts in rows:
        conn.execute("INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?)",
                     (rowid, f"c{rowid}", ts, f"user {rowid}", f"answer {rowid}", None if rowid % 4 else "tool"))
    conn.commit()
    conn.row_factory = sqlite3.Row
    return conn


def _hash(conn):
    """RecallDB.content_hash on a bare connection (the hash reads nothing else of the store)."""
    return RecallDB.content_hash(types.SimpleNamespace(_conn=conn))


def _ts(i):
    return f"2026-02-01T00:{i // 60:02d}:{i % 60:02d}Z"


OLDEST_FIRST = [(i, _ts(i)) for i in range(1, 12)]
NEWEST_FIRST = [(i, _ts(100 - i)) for i in range(1, 12)]




def test_H1_real_defaults_a_store_from_the_usual_build_is_read_by_the_query(tmp_path):
    _usual_store(tmp_path)
    db = ShardedRecallDB.open(tmp_path)   # what the server's load and its check open
    conn = db._index._conn
    want = _today([conn])
    seen = _traced(conn)
    assert db.content_hash() == want
    assert _read_by_query(seen) and _ranges(seen) == []
    first, last = conn.execute("SELECT min(rowid), max(rowid) FROM chunks").fetchone()
    assert conn.execute("SELECT timestamp FROM chunks WHERE rowid = ?", (first,)).fetchone()[0] > \
        conn.execute("SELECT timestamp FROM chunks WHERE rowid = ?", (last,)).fetchone()[0]   # newest first


def test_H2_real_defaults_after_a_split_and_a_publish_hashes_in_ranges(tmp_path):
    _usual_store(tmp_path)
    split_monolithic_db(tmp_path)
    db = ShardedRecallDB.open(tmp_path)
    db.save_chunks(_usual_chunks(700))      # a publish: a new generation, oldest first
    db.close()
    db = ShardedRecallDB.open(tmp_path)
    conns = [s._conn for s in db._data_dbs]
    want = _today(conns)
    seen = _traced(*conns)
    assert db.content_hash() == want
    assert not _read_by_query(seen) and len(_ranges(seen)) == 3   # 700 rows in ranges of 256


@pytest.mark.parametrize("a, b", [(3, 4), (5, 6)], ids=["across_a_range_edge", "inside_a_range"])
def test_H3_rows_in_physical_order_with_a_tie(tmp_path, monkeypatch, a, b):
    monkeypatch.setattr(storage, "_HASH_RANGE", 4)
    # 11 rows in ranges of 4 are read 8-11, 4-7, 1-3.
    rows = [(r, OLDEST_FIRST[a - 1][1] if r == b else ts) for r, ts in OLDEST_FIRST]
    conn = _plain(tmp_path / "s.db", rows)
    want = _today([conn])
    seen = _traced(conn)
    assert _hash(conn) == want
    assert not _read_by_query(seen) and len(_ranges(seen)) == 3


def test_H4_one_row_out_of_order_after_ranges_were_hashed(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "_HASH_RANGE", 4)
    rows = list(OLDEST_FIRST)
    rows[1] = (2, _ts(30))   # in the last range read, after two ranges went to the hash
    conn = _plain(tmp_path / "s.db", rows)
    want = _today([conn])
    seen = _traced(conn)
    assert _hash(conn) == want
    assert len(_ranges(seen)) == 3 and _read_by_query(seen)


@pytest.mark.parametrize("at", [6, 11], ids=["inside", "at_the_last_rowid"])
@pytest.mark.parametrize("bad", [None, b"\x00", 7.5], ids=["null", "blob", "real"])
def test_H5_a_timestamp_that_is_not_text(tmp_path, monkeypatch, bad, at):
    monkeypatch.setattr(storage, "_HASH_RANGE", 4)
    rows = [(r, bad if r == at else ts) for r, ts in OLDEST_FIRST]
    conn = _plain(tmp_path / "s.db", rows, timestamp_decl="")   # another program's table: no type, no NOT NULL
    want = _today([conn])
    seen = _traced(conn)
    assert _hash(conn) == want
    assert _read_by_query(seen)


def test_H6_a_store_kept_newest_first_is_read_by_the_query(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "_HASH_RANGE", 4)
    conn = _plain(tmp_path / "s.db", NEWEST_FIRST)
    want = _today([conn])
    seen = _traced(conn)
    assert _hash(conn) == want
    assert _read_by_query(seen) and _ranges(seen) == []


def test_H7_gaps_in_the_rowids_wider_than_a_range(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "_HASH_RANGE", 4)
    rowids = [1, 2, 3, 40, 41, 900, 901, 902, 10**12]
    stamps = sorted(_ts(i) for i in range(len(rowids)))
    conn = _plain(tmp_path / "s.db", list(zip(rowids, stamps)))
    want = _today([conn])
    seen = _traced(conn)
    assert _hash(conn) == want
    assert not _read_by_query(seen)
    assert len(_ranges(seen)) == 4   # one range per run of rowids; no empty range read in a gap


def test_H8_an_empty_store_and_an_empty_shard(tmp_path, monkeypatch):
    empty = RecallDB(tmp_path / "empty" / "recall.db")
    assert empty.content_hash() == _today([empty._conn]) == hashlib.sha256().hexdigest()[:16]

    d = tmp_path / "sharded"
    _usual_store(d, n=30)
    split_monolithic_db(d, threshold=10)
    monkeypatch.setattr(sharding, "SHARD_CHUNK_THRESHOLD", 10)
    db = ShardedRecallDB.open(d)
    db.save_chunks(_usual_chunks(30))       # a publish: three shards of ten, oldest first
    db._data_dbs[1]._conn.execute("DELETE FROM chunks")
    db._data_dbs[1]._conn.commit()
    conns = [s._conn for s in db._data_dbs]
    want = _today(conns)
    seen = _traced(*conns)
    assert db.content_hash() == want
    assert not _read_by_query(seen)


def test_H9_a_whole_recall_db_in_mixed_order(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "_HASH_RANGE", 16)
    stamps = [_ts(i) for i in range(200)]
    random.Random(9).shuffle(stamps)
    assert stamps[0] < stamps[-1]   # oldest first by its two ends, so the walk starts and breaks
    conn = _plain(tmp_path / "s.db", list(enumerate(stamps, 1)))
    want = _today([conn])
    seen = _traced(conn)
    assert _hash(conn) == want
    assert _ranges(seen) and _read_by_query(seen)


def test_H10_one_shard_out_of_order_beside_one_in_order(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "_HASH_RANGE", 4)
    # Interleaved in time with the bad shard, so the good walk is still open when the bad one breaks.
    good = _plain(tmp_path / "a.db", [(r, _ts(r) + "z") for r in range(1, 12)])
    bad = _plain(tmp_path / "b.db", [(r, _ts(40) if r == 2 else _ts(r)) for r in range(1, 12)])
    db = ShardedRecallDB.__new__(ShardedRecallDB)
    db._data_dbs = [types.SimpleNamespace(_conn=good), types.SimpleNamespace(_conn=bad)]
    want = _today([good, bad])
    seen_good, seen_bad = _traced(good), _traced(bad)
    assert db.content_hash() == want
    assert _read_by_query(seen_bad)
    # The walk on the good shard is ended before the query reads that shard again.
    query = next(i for i, s in enumerate(seen_good) if _QUERY in s)
    assert "ROLLBACK" in seen_good[:query]
    assert not good.in_transaction and not bad.in_transaction


def test_H11_a_row_saved_between_two_ranges_is_not_seen(tmp_path):
    conn = _plain(tmp_path / "s.db", OLDEST_FIRST)
    conn.execute("PRAGMA journal_mode=WAL")
    before = _today([conn])
    walk = _chunks_newest_first(conn, span=4)
    taken = [next(walk)]                                   # the first range is read; the walk is between ranges
    other = sqlite3.connect(tmp_path / "s.db", timeout=0)   # a save does not wait for the walk
    other.execute("UPDATE chunks SET user_text = 'rewritten' WHERE rowid = 1")   # in the last range the walk reads
    other.execute("INSERT INTO chunks VALUES (500, 'c500', ?, 'new', 'new', '')", (_ts(99),))
    other.commit()
    assert conn.in_transaction                              # the walk's read transaction holds its snapshot
    assert _chunk_content_digest(taken + list(walk)) == before
    assert not conn.in_transaction
    assert _hash(conn) == _today([conn]) != before


def test_H12_a_timestamp_column_with_its_own_collation(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "_HASH_RANGE", 4)
    # In time order byte by byte, so a walk would take it; NOCASE puts the small letters among the capitals.
    rows = [(r, f"2026-02-01T{ch}") for r, ch in zip(range(1, 12), "ABCDEFabcde")]
    conn = _plain(tmp_path / "s.db", rows, timestamp_decl="TEXT COLLATE NOCASE")
    want = _today([conn])
    seen = _traced(conn)
    assert _hash(conn) == want
    assert _read_by_query(seen)


def test_H13_a_callers_open_transaction_stays_open(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "_HASH_RANGE", 4)
    conn = _plain(tmp_path / "s.db", OLDEST_FIRST)
    conn.execute("INSERT INTO chunks VALUES (12, 'c12', ?, 'not yet committed', '', '')", (_ts(12),))
    assert conn.in_transaction
    want = _today([conn])
    assert _hash(conn) == want
    assert conn.in_transaction
    conn.commit()
    assert conn.execute("SELECT count(*) FROM chunks").fetchone()[0] == 12


def test_H14_more_rows_of_one_timestamp_than_a_range_holds(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "_HASH_RANGE", 4)
    # Rows 3-12 share one timestamp; ranges of 4 read 13-16, 9-12, 5-8, 1-4, so the tie runs over two edges.
    rows = [(r, _ts(3) if 3 <= r <= 12 else _ts(r)) for r in range(1, 17)]
    conn = _plain(tmp_path / "s.db", rows)
    want = _today([conn])
    seen = _traced(conn)
    assert _hash(conn) == want
    assert not _read_by_query(seen) and len(_ranges(seen)) == 4


def test_H15_equal_times_in_two_shards(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "_HASH_RANGE", 4)
    # Both shards hold rowids 1-6, and rowids 2-5 of each share one timestamp: the merge orders them as the
    # one-query code did, by timestamp, then rowid, then shard.
    rows = [(r, _ts(2) if 2 <= r <= 5 else _ts(r)) for r in range(1, 7)]
    first, second = _plain(tmp_path / "a.db", rows), _plain(tmp_path / "b.db", rows)
    second.execute("UPDATE chunks SET id = 'b' || id, user_text = 'other ' || user_text")
    second.commit()
    db = ShardedRecallDB.__new__(ShardedRecallDB)
    db._data_dbs = [types.SimpleNamespace(_conn=first), types.SimpleNamespace(_conn=second)]
    want = _today([first, second])
    seen = _traced(first, second)
    assert db.content_hash() == want
    assert not _read_by_query(seen)


class _Provider:
    def embed(self, texts):
        return [[0.2] * 384 for _ in texts]

    def embed_single(self, text):
        return [0.2] * 384


def test_H16_real_defaults_a_store_from_the_usual_build_searched_through_the_server(tmp_path, monkeypatch):
    from synapt.recall import server

    _usual_store(tmp_path)
    db = RecallDB(tmp_path / "recall.db")
    db.save_embeddings({r: [0.1] * 384 for (r,) in db._conn.execute("SELECT rowid FROM chunks").fetchall()})
    db.set_metadata("embedding_hash", db.content_hash())
    db.close()
    monkeypatch.setattr(server, "project_index_dir", lambda *a, **k: tmp_path)
    for name in ("_cached_has_embeddings", "_cached_mtime", "_cached_dir", "_cached_token"):
        monkeypatch.setattr(server, name, getattr(server, name))  # restored at teardown
    monkeypatch.setattr(server, "_cached_index", None)
    seen, real = [], RecallDB.content_hash

    def traced_hash(self):
        self._conn.set_trace_callback(seen.append)
        try:
            return real(self)
        finally:
            self._conn.set_trace_callback(None)

    monkeypatch.setattr(RecallDB, "content_hash", traced_hash)
    with monkeypatch.context() as m:
        m.setattr("synapt.recall.embeddings.get_embedding_provider", lambda *a, **k: _Provider())
        m.setattr("synapt.recall.embeddings.get_build_embedding_provider", lambda *a, **k: _Provider())
        answer = server.recall_search("question")
    assert "question" in answer, answer
    assert _read_by_query(seen) and _ranges(seen) == [], seen   # the server's check, by the query as before
    assert server._cached_index._embedding_build_thread is None, "a current store started a build"

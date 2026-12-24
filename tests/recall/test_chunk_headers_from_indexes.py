"""Listing a store's chunks must not read the chunks' texts."""

import sqlite3

import pytest

from synapt.recall.core import TranscriptChunk
from synapt.recall.storage import RecallDB


def chunk(n, timestamp, **kw):
    return TranscriptChunk(
        id=f"c{n}", session_id=f"s{n % 3}", timestamp=timestamp, turn_index=n,
        user_text="u" * 9000, assistant_text="a" * 9000, agent_id=[None, "x", "y"][n % 3], **kw)


STAMPS = [
    "2026-03-02T10:00:00Z", "2026-03-01T23:30:00Z", "2026-03-01T23:30:00-05:00",
    "2026-03-02T01:00:00+00:00", "2026-03-02T01:00:00.123456Z", "2026-03-01", "", "not a time",
    "2026-03-04T01:00:00Z", "2026-03-04 not a time Z",
    "2026-03-02T10:00:00Z",
]


@pytest.fixture
def db(tmp_path):
    db = RecallDB(tmp_path / "recall.db")
    db.save_chunks([chunk(n, t) for n, t in enumerate(STAMPS)])
    yield db
    db.close()


def fields(headers):
    return [(h.id, h.session_id, h.timestamp, h.turn_index, h.date_text, h.agent_id, h.text)
            for h in headers]


def test_the_same_headers_in_the_same_order(db):
    fast = fields(db.load_chunk_headers())
    db._conn.execute("DROP INDEX idx_chunks_overview_covering")
    assert db._header_rows_from_indexes() is None
    assert fast == fields(db.load_chunk_headers())
    assert [f[0] for f in fast] == [f"c{n}" for n in range(len(STAMPS))]


def test_no_statement_walks_the_rows(db):
    seen = []
    db._conn.set_trace_callback(seen.append)
    db.load_chunk_headers()
    db._conn.set_trace_callback(None)
    plans = [r[3] for q in seen if q.startswith("SELECT")
             for r in db._conn.execute("EXPLAIN QUERY PLAN " + q)]
    assert plans
    assert not [p for p in plans if p.startswith("SCAN") and "COVERING INDEX" not in p]


def test_a_read_only_store_without_the_index_still_lists(db, tmp_path):
    want = fields(db.load_chunk_headers())
    db._conn.execute("DROP INDEX idx_chunks_overview_covering")
    db._conn.commit()
    db.close()
    ro = RecallDB.open_readonly(tmp_path / "recall.db")
    assert fields(ro.load_chunk_headers()) == want
    ro.close()


def test_another_error_is_not_swallowed(db):
    db._conn.execute("ALTER TABLE chunks RENAME TO gone")
    with pytest.raises(sqlite3.OperationalError):
        db._header_rows_from_indexes()


@pytest.mark.parametrize("before", ["sqlite_autoindex_chunks_1", "idx_chunks_overview_covering"])
def test_a_build_landing_between_the_reads_gives_the_old_list_or_the_new(tmp_path, before):
    def build(db, tag, count):
        db.save_chunks([TranscriptChunk(id=f"{tag}{n}", session_id="s", timestamp="2026-03-01T01:00:00Z",
                                        turn_index=n, user_text="u", assistant_text="a") for n in range(count)])

    reader, writer = RecallDB(tmp_path / "recall.db"), RecallDB(tmp_path / "recall.db")
    build(reader, "old", 50)
    landed = []

    def land(statement):
        if before in statement and not landed:
            landed.append(statement)
            build(writer, "new", 60)

    reader._conn.set_trace_callback(land)
    got = {h.id for h in reader.load_chunk_headers()}
    reader._conn.set_trace_callback(None)
    assert landed
    assert got in ({f"old{n}" for n in range(50)}, {f"new{n}" for n in range(60)})
    assert not reader._conn.in_transaction
    assert len(reader.load_chunk_headers()) == 60
    reader.close()
    writer.close()


def test_a_caller_that_is_in_a_transaction_stays_in_it(db):
    db._conn.execute("BEGIN")
    assert len(db.load_chunk_headers()) == len(STAMPS)
    assert db._conn.in_transaction
    db._conn.rollback()

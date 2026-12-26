"""Two parts of one archive day are joined: a second roll-up, and a move from an older store."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta, timezone

import pytest

from synapt.recall.storage import RecallDB

DAY = (datetime.now(timezone.utc) - timedelta(days=100)).strftime("%Y-%m-%d")


def _log(db, query, score=1.0):
    db._access.execute(
        "INSERT INTO access_log (item_type, item_id, query, score, created_at) "
        "VALUES ('chunk', 'c1', ?, ?, ?)", (query, score, DAY + "T10:00:00Z"))
    db._access.commit()


def _day(store):
    conn = sqlite3.connect(str(store / "access.db"))
    try:
        r = conn.execute("SELECT access_count, avg_score, queries FROM access_log_archive "
                         "WHERE item_id = 'c1' AND date = ?", (DAY,)).fetchone()
    finally:
        conn.close()
    return r[0], r[1], sorted(json.loads(r[2]))


def _log_rows(store):
    conn = sqlite3.connect(str(store / "access.db"))
    try:
        return conn.execute("SELECT COUNT(*) FROM access_log").fetchone()[0]
    finally:
        conn.close()


def _move(store, target, moved):
    """Open a store whose index.db holds *moved* for DAY, and whose access.db holds *target*."""
    db = RecallDB(store / "index.db")
    db._access  # access.db is made on first use
    db.close()
    for path, part in (("access.db", target), ("index.db", moved)):
        if part is None:
            continue
        conn = sqlite3.connect(str(store / path))
        conn.execute("INSERT INTO access_log_archive VALUES ('chunk', 'c1', ?, ?, ?, ?)",
                     (DAY, part[0], part[1], json.dumps(part[2])))
        conn.commit()
        conn.close()
    RecallDB(store / "index.db").close()


def test_second_rollup_adds_to_the_day(tmp_path):
    db = RecallDB(tmp_path / "index.db")
    for i in range(5):
        _log(db, f"q{i}")
    assert db.compact_access_log(retention_days=90) == 5
    _log(db, "late", 0.0)
    assert db.compact_access_log(retention_days=90) == 1
    db.close()
    count, avg, queries = _day(tmp_path)
    assert (count, queries) == (6, ["late", "q0", "q1", "q2", "q3", "q4"])
    assert avg == pytest.approx(5 / 6)


def test_one_rollup_unchanged(tmp_path):
    db = RecallDB(tmp_path / "index.db")
    for i in range(5):
        _log(db, f"q{i}")
    db.compact_access_log(retention_days=90)
    db.close()
    assert _day(tmp_path) == (5, 1.0, ["q0", "q1", "q2", "q3", "q4"])


def test_move_onto_a_day_joins_queries(tmp_path):
    _move(tmp_path, (2, 1.0, ["a", "b"]), (3, 0.0, ["c"]))
    count, avg, queries = _day(tmp_path)
    assert (count, queries) == (5, ["a", "b", "c"])
    assert avg == pytest.approx(0.4)


def test_move_to_a_new_day_unchanged(tmp_path):
    _move(tmp_path, None, (3, 0.0, ["c"]))
    assert _day(tmp_path) == (3, 0.0, ["c"])


def test_repeated_query_listed_once(tmp_path):
    db = RecallDB(tmp_path / "index.db")
    _log(db, "q0")
    _log(db, "q1")
    db.compact_access_log(retention_days=90)
    _log(db, "q1")
    db.compact_access_log(retention_days=90)
    db.close()
    assert _day(tmp_path) == (3, 1.0, ["q0", "q1"])


@pytest.mark.parametrize("incoming, want", [(3, 0.5), (0, 0.0)])
def test_zero_count_parts(tmp_path, incoming, want):
    _move(tmp_path, (0, 0.9, []), (incoming, 0.5, ["c"]))
    count, avg, _ = _day(tmp_path)
    assert count == incoming
    assert avg == pytest.approx(want)


@pytest.mark.parametrize("target, moved, kept", [
    ('["a"]', "not json", ["a"]),
    ("not json", '["c"]', ["c"]),
    ("", '["c"]', ["c"]),
    ('["a"]', "", ["a"]),
], ids=["moved-not-json", "target-not-json", "target-empty", "moved-empty"])
def test_unreadable_queries_count_as_no_list(tmp_path, target, moved, kept):
    db = RecallDB(tmp_path / "index.db")
    db._access
    db.close()
    for path, count, cell in (("access.db", 2, target), ("index.db", 3, moved)):
        conn = sqlite3.connect(str(tmp_path / path))
        conn.execute("INSERT INTO access_log_archive VALUES ('chunk', 'c1', ?, ?, 1.0, ?)",
                     (DAY, count, cell))
        conn.commit()
        conn.close()
    db = RecallDB(tmp_path / "index.db")
    assert _day(tmp_path) == (5, 1.0, kept)
    _log(db, "late")
    db.compact_access_log(retention_days=90)
    db.close()
    assert _day(tmp_path) == (6, 1.0, sorted(kept + ["late"]))


class _StopAtDelete:
    """access.db's connection, stopped where the roll-up deletes its rows."""

    def __init__(self, conn):
        self._conn = conn

    def __getattr__(self, name):
        return getattr(self._conn, name)

    def execute(self, sql, *args):
        if sql.startswith("DELETE FROM access_log "):
            raise sqlite3.OperationalError("stopped")
        return self._conn.execute(sql, *args)

    def __enter__(self):
        return self._conn.__enter__()

    def __exit__(self, *exc):
        return self._conn.__exit__(*exc)


def test_stopped_rollup_counts_once(tmp_path):
    db = RecallDB(tmp_path / "index.db")
    for i in range(5):
        _log(db, f"q{i}")
    conn = db._access
    db._access_db = _StopAtDelete(conn)
    with pytest.raises(sqlite3.OperationalError):
        db.compact_access_log(retention_days=90)
    db._access_db = conn
    db.compact_access_log(retention_days=90)
    db.close()
    assert _day(tmp_path)[0] == 5
    assert _log_rows(tmp_path) == 0

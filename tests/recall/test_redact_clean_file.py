"""Rows for ``recall redact --clean-file``: the old bytes of a redacted value leave the index FILE.

Made-up stores in a folder of the row's own, a made-up value. A redact takes the value out of the rows and
the word index; the file kept it in small letters all the same, so every row looks for three forms of it.
"""
from __future__ import annotations

import json
import os
import shutil
import sqlite3
import subprocess
import sys
from collections import namedtuple
from pathlib import Path

import pytest

from synapt.recall import redact as R
from synapt.recall import sharded_db, sharding
from synapt.recall.core import TranscriptIndex
from synapt.recall.sharding import split_monolithic_db
from synapt.recall.storage import RecallDB

VALUE = "Zq7RowSecretKeyMadeUp4417"
FORMS = (VALUE.encode(), VALUE.lower().encode(), VALUE.lower()[4:20].encode())
SRC = str(Path(__file__).resolve().parents[2] / "src")
NODE = "n00000000200"
T0 = "2026-12-01T00:00:00Z"
WORD_INDEXES = ("chunks_fts", "query_tail_fts", "knowledge_fts", "clusters_fts")


def _node(nid, content):
    return {"id": nid, "content": content, "category": "workflow", "confidence": 0.5, "source_sessions": ["s1"],
            "created_at": T0, "updated_at": T0, "status": "active", "superseded_by": "", "contradiction_note": "",
            "tags": ["t"], "valid_from": None, "valid_until": None, "version": 1, "lineage_id": nid, "revision": 0}


def _add_chunk(con, cid, text):
    con.execute("INSERT INTO chunks (id, session_id, timestamp, turn_index, user_text) VALUES (?, 's1', ?, 1, ?)",
                (cid, T0, text))


class Store:
    def __init__(self, root: Path):
        self.root, self.idx = root, root / "index"
        self.db, self.jsonl, self.value_file = self.idx / "recall.db", root / "knowledge.jsonl", root / "value.txt"
        self.log = self.idx / "recall.db-wal"
        self.idx.mkdir(parents=True)
        nodes = [_node(f"n{i:011d}", f"made up fact number {i} about gardens") for i in range(400)]
        nodes[200] = _node(NODE, f"deploy note, the key is {VALUE} for the service")
        self.jsonl.write_text("".join(json.dumps(n) + "\n" for n in nodes), encoding="utf-8")
        self.value_file.write_text(VALUE + "\n", encoding="utf-8")
        db = RecallDB(self.db)
        db.save_knowledge_nodes(nodes)
        for i in range(20):
            _add_chunk(db._conn, f"s1:t{i}", f"a turn about tulips and number {i}")
        db._conn.commit()
        db.close()

    def redact(self):
        res = R.redact_node_value(NODE, VALUE, self.jsonl, self.db)
        assert res.clean
        return res

    def places(self):
        """How often any of the three forms stands in the file and its log."""
        return sum(p.read_bytes().count(f) for p in (self.db, self.log) if p.exists() for f in FORMS)

    def sql(self, *statements):
        con = sqlite3.connect(self.db)
        with con:
            for s in statements:
                con.execute(*s) if isinstance(s, tuple) else con.execute(s)
        con.close()

    def read(self, statement, *args):
        con = sqlite3.connect(self.db)
        try:
            return con.execute(statement, args).fetchall()
        finally:
            con.close()

    def rows(self):
        return {t: self.read(f"SELECT rowid, * FROM {t} ORDER BY rowid")
                for t in ("chunks", "knowledge", "query_tail_chunks", "clusters", "cluster_summaries")}

    def assert_sound(self):
        assert self.read("PRAGMA integrity_check") == [("ok",)]
        con = sqlite3.connect(self.db)
        try:
            for t in WORD_INDEXES:   # raises when the index does not agree with its table
                con.execute(f"INSERT INTO {t}({t}, rank) VALUES('integrity-check', 1)")
        finally:
            con.close()

    def run(self, *extra):
        argv = ["redact", "--id", NODE, "--value-file", str(self.value_file), "--index", str(self.idx), *extra]
        code = "import sys; sys.argv = ['synapt'] + sys.argv[1:]; from synapt.recall.cli import main; main()"
        env = dict(os.environ, PYTHONPATH=SRC, SYNAPT_RECALL_ROOT=str(self.root))
        p = subprocess.run([sys.executable, "-c", code, *argv], capture_output=True, text=True, env=env,
                           cwd=self.root, encoding="utf-8")
        assert VALUE.lower() not in (p.stdout + p.stderr).lower(), "the value was printed"
        assert "Traceback" not in p.stderr, p.stderr
        return p


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "gs" / ".synapt" / "recall")


@pytest.fixture
def keeps_old_bytes(monkeypatch):
    """SQLite without secure_delete, whatever this machine's default. Ask for it BEFORE ``store``: the store must be built with it."""
    real = sqlite3.connect
    con = real(":memory:")
    print("this SQLite:", sqlite3.sqlite_version, "secure_delete as built:", con.execute("PRAGMA secure_delete").fetchone()[0])
    con.close()

    def connect(*a, **k):
        con = real(*a, **k)
        con.execute("PRAGMA secure_delete=OFF")
        return con

    monkeypatch.setattr(sqlite3, "connect", connect)


def test_redact_alone_leaves_old_bytes_in_the_file(keeps_old_bytes, store):
    """The control: without this the rows below would hold for a cleaning that does nothing."""
    store.redact()
    assert store.places() > 0


def test_the_file_and_its_log_hold_no_form_of_the_value(keeps_old_bytes, store):
    store.redact()
    res = R.clean_store_file(store.db, VALUE)
    assert res.clean, res
    assert store.places() == 0


def test_the_command_cleans_and_says_so(store):
    p = store.run("--clean-file")
    assert p.returncode == 0, p.stdout + p.stderr
    assert "index file rewritten" in p.stdout and str(store.db) in p.stdout
    assert store.places() == 0


def test_the_command_works_again_on_a_fact_already_redacted(store):
    assert store.run().returncode == 0
    p = store.run("--clean-file")
    assert p.returncode == 0, p.stdout + p.stderr
    assert store.places() == 0


def test_a_redact_stopped_between_the_two_files_is_finished_by_the_next_one(store):
    """The file is written first, the index second: a program that dies between them leaves the value in the index only."""
    code = ("import os, sys; from pathlib import Path; from synapt.recall import redact as R; "
            "R.redact_db = lambda *a: os._exit(9); "
            "R.redact_node_value(sys.argv[1], Path(sys.argv[2]).read_text().strip(), Path(sys.argv[3]), Path(sys.argv[4]))")
    p = subprocess.run([sys.executable, "-c", code, NODE, str(store.value_file), str(store.jsonl), str(store.db)],
                       env=dict(os.environ, PYTHONPATH=SRC, SYNAPT_RECALL_ROOT=str(store.root)), cwd=store.root)
    assert p.returncode == 9
    in_index = "SELECT count(*) FROM knowledge WHERE instr(content, ?) > 0"
    assert VALUE not in store.jsonl.read_text(encoding="utf-8")
    assert store.read(in_index, VALUE) == [(1,)], "the stop was not between the two files"
    p = store.run("--clean-file")
    assert p.returncode == 0, p.stdout + p.stderr
    assert store.read(in_index, VALUE) == [(0,)]
    assert store.places() == 0
    store.assert_sound()


def test_without_the_flag_it_says_that_old_bytes_can_stay_and_does_not_rewrite(store):
    store.sql("CREATE TABLE filler (x BLOB)", "INSERT INTO filler VALUES (zeroblob(400000))", "DROP TABLE filler")
    free = store.read("PRAGMA freelist_count")[0][0]
    assert free > 50
    p = store.run()
    assert p.returncode == 0
    assert "old bytes" in p.stdout and "--clean-file" in p.stdout
    assert store.read("PRAGMA freelist_count")[0][0] > 50, "the file was rewritten without the flag"


@pytest.mark.parametrize("flag", [(), ("--clean-file",)], ids=["plain", "clean-file"])
def test_the_closing_text_names_the_other_files_of_the_store(store, flag):
    journal = store.db.parent.parent / "worktrees" / "w" / "journal.jsonl"
    journal.parent.mkdir(parents=True)
    journal.write_text(VALUE + "\n", encoding="utf-8")
    out = store.run(*flag).stdout
    assert "not touched: journals, saved transcripts, channel messages, compaction summaries and reminders" in out
    assert journal.read_text(encoding="utf-8") == VALUE + "\n"


def test_the_closing_text_names_past_searches(store):
    assert "access.db" in store.run().stdout


def test_the_closing_text_names_each_folder_kept_from_an_import(store):
    assert "kept from an import" not in store.run().stdout
    kept = [store.root.parent / "recall.before-import-1", store.root / "index.before-merge-1", store.root / "index.before-import-1"]
    for d in kept:
        d.mkdir()
    (store.root / "index.notes").write_text("a file, not a folder", encoding="utf-8")
    lines = [x for x in store.run().stdout.splitlines() if "kept from an import" in x]
    assert len(lines) == len(kept) and all(any(f"{d}," in x for x in lines) for d in kept)


def test_the_closing_text_names_each_store_set_aside_as_damaged(store):
    assert "set aside" not in store.run().stdout
    kept = [store.idx / f"recall.db.corrupt-20261225T010203000000Z{end}" for end in ("", "-wal")]
    for p in kept:
        p.write_bytes(b"not a database, " + VALUE.encode())
    run = store.run()
    lines = [x for x in run.stdout.splitlines() if "set aside" in x]
    assert len(lines) == len(kept) and all(any(f"{p}," in x for x in lines) for p in kept)
    assert VALUE not in run.stdout + run.stderr
    assert all(p.read_bytes() == b"not a database, " + VALUE.encode() for p in kept)


def test_the_closing_text_names_each_reminders_file_kept_as_unreadable(store):
    assert "reminders file that could not be read" not in store.run().stdout
    kept = [store.root / f"reminders.json.damaged-20261225T010203Z{end}" for end in ("", "-2")]
    for p in kept:
        p.write_bytes(b'[{"text": "' + VALUE.encode() + b'"')
    run = store.run()
    lines = [x for x in run.stdout.splitlines() if "reminders file that could not be read" in x]
    assert len(lines) == len(kept) and all(any(f"{p}," in x for x in lines) for p in kept)
    assert all(p.read_bytes() == b'[{"text": "' + VALUE.encode() + b'"' for p in kept)


def _split(store):
    """Split the store with the real function; from here the live file is index.db."""
    split_monolithic_db(store.idx, threshold=10)
    store.db, store.log = store.idx / "index.db", store.idx / "index.db-wal"
    return store.idx / "recall.db"


@pytest.mark.parametrize("flag", [(), ("--clean-file",)], ids=["plain", "clean-file"])
def test_a_split_store_names_the_file_kept_from_before_the_split(keeps_old_bytes, store, flag):
    old = _split(store)
    assert store.places() > 0 and VALUE.encode() in old.read_bytes()
    before = old.read_bytes()
    p = store.run(*flag)
    assert p.returncode == 0, p.stdout + p.stderr
    lines = [x for x in p.stdout.splitlines() if "before this store was split" in x]
    assert len(lines) == 1 and f"not touched: {old}," in lines[0], p.stdout
    assert old.read_bytes() == before, "the old file is named, not changed"
    assert VALUE.encode() not in store.db.read_bytes()


def test_the_file_step_cleans_the_index_of_a_split_store(keeps_old_bytes, store):
    _split(store)
    p = store.run("--clean-file")
    assert p.returncode == 0 and f"rewriting {store.db};" in p.stdout, p.stdout + p.stderr
    assert store.places() == 0
    assert store.read("PRAGMA integrity_check") == [("ok",)]
    db = sharded_db.ShardedRecallDB.open(store.idx)
    try:
        assert db.chunk_count() == 20 and len(db.load_knowledge_nodes(status=None)) == 400
    finally:
        db.close()


DELETE_IT = "Delete it, and any file beside it whose name begins with recall.db"


def test_a_store_that_still_reads_its_transcripts_from_the_old_file_is_told_not_to_delete_it(store):
    """A split store whose shard files are gone: recall reads the transcripts from recall.db."""
    old = _split(store)
    for p in store.idx.glob("data_*.db*"):
        p.unlink()
    db = sharded_db.ShardedRecallDB.open(store.idx)
    try:
        assert db.chunk_count() == 20, "the state this row is about: read from recall.db"
    finally:
        db.close()
    p = store.run("--clean-file")
    assert p.returncode == 0, p.stdout + p.stderr
    line = [x for x in p.stdout.splitlines() if f"not touched: {old}." in x]
    assert len(line) == 1 and "Do NOT delete it" in line[0] and "still hold the value" in line[0], p.stdout
    assert DELETE_IT not in p.stdout and "(shards)" not in p.stdout


def test_a_store_rebuilt_since_its_split_reads_no_old_file(store):
    """Its shards stand in the current generation; the copies beside the index may be gone."""
    old = _split(store)
    db = sharded_db.ShardedRecallDB.open(store.idx)
    try:
        db.save_chunks(db.load_chunks())
    finally:
        db.close()
    for p in store.idx.glob("data_*.db*"):
        p.unlink()
    out = store.run().stdout
    assert f"not touched: {old}," in out and DELETE_IT in out and "Do NOT delete" not in out, out


def test_no_line_on_a_split_where_nothing_is_left_of_one(store):
    out = store.run().stdout
    assert "before this store was split" not in out and "left by a split" not in out, "a store that was never split"
    _split(store).unlink()
    assert "before this store was split" not in store.run().stdout


def test_the_closing_text_names_a_folder_left_by_a_stopped_split(store, monkeypatch):
    def stopped(*a, **k):
        raise KeyboardInterrupt

    monkeypatch.setattr(sharding, "_update_shard_metadata", stopped)
    with pytest.raises(KeyboardInterrupt):
        sharding.split_monolithic_db(store.idx, threshold=10)
    left = [p for p in store.idx.iterdir() if p.is_dir()]
    assert len(left) == 1 and VALUE.encode() in (left[0] / "index.db").read_bytes()
    lines = [x for x in store.run("--clean-file").stdout.splitlines() if "left by a split that was stopped" in x]
    assert len(lines) == 1 and f"not touched: {left[0]}," in lines[0]
    assert left[0].is_dir()


def test_a_reader_that_is_there_from_the_start_stops_it_before_the_rewrite(store):
    store.redact()
    pages = store.read("PRAGMA freelist_count")
    con = sqlite3.connect(store.db)
    con.execute("BEGIN")
    con.execute("SELECT count(*) FROM knowledge").fetchone()
    store.sql("INSERT INTO metadata (key, value) VALUES ('made up', 'row')")
    assert store.log.stat().st_size > 0     # the reader holds this frame back, so the log cannot be emptied
    try:
        res = R.clean_store_file(store.db, VALUE)
    finally:
        con.close()
    assert res.reason == R.HELD and not res.clean
    assert store.read("PRAGMA freelist_count") == pages


def test_a_reader_that_comes_during_the_rewrite_is_not_called_clean(store, monkeypatch):
    """The last emptying of the log answers busy and raises nothing; the answer has to be read."""
    store.redact()
    reader = sqlite3.connect(store.db)
    real, calls = sharded_db._wal_checkpoint_complete, []

    def checkpoint(con, *a, **k):
        if calls:
            return real(con, *a, **k)
        done = real(con, *a, **k)
        reader.execute("BEGIN")
        reader.execute("SELECT count(*) FROM knowledge").fetchone()
        calls.append(done)
        return done

    monkeypatch.setattr(sharded_db, "_wal_checkpoint_complete", checkpoint)
    try:
        res = R.clean_store_file(store.db, VALUE)
    finally:
        reader.close()
    assert calls == [True], "the first emptying of the log was not reached"
    assert res.reason == R.HELD and not res.clean


def test_a_writer_that_holds_the_store_leaves_every_byte_as_it_was(store, monkeypatch):
    monkeypatch.setattr(R, "CLEAN_WAIT_S", 0.2)
    store.redact()
    con = sqlite3.connect(store.db, isolation_level=None)
    con.execute("BEGIN IMMEDIATE")
    before = {p.name: p.read_bytes() for p in store.idx.iterdir() if not p.name.endswith("-shm")}
    monkeypatch.setattr(RecallDB, "__init__", lambda *a, **k: pytest.fail("the store was opened past the lock"))
    try:
        res = R.clean_store_file(store.db, VALUE)
        after = {p.name: p.read_bytes() for p in store.idx.iterdir() if not p.name.endswith("-shm")}
    finally:
        con.close()
    assert res.reason == R.HELD
    assert after == before


def test_a_writer_that_comes_between_the_rebuild_and_the_rewrite(store, monkeypatch):
    monkeypatch.setattr(R, "CLEAN_WAIT_S", 0.2)
    store.redact()
    before = store.rows()
    writer = sqlite3.connect(store.db, isolation_level=None)
    real, reached = sqlite3.connect, []

    class Con(sqlite3.Connection):
        def execute(self, sql, *a):
            if sql == "VACUUM":
                writer.execute("BEGIN IMMEDIATE")
                reached.append(1)
            return super().execute(sql, *a)

    monkeypatch.setattr(sqlite3, "connect", lambda *a, **k: real(*a, **{"factory": Con, **k}))
    try:
        res = R.clean_store_file(store.db, VALUE)
    finally:
        writer.close()
    monkeypatch.setattr(sqlite3, "connect", real)
    assert reached, "VACUUM was not reached"
    assert res.reason == R.HELD and not res.clean
    assert store.rows() == before
    store.assert_sound()


def test_the_command_says_not_done_when_the_index_is_held(store, monkeypatch, capsys):
    """The redact itself meets the lock: a sentence and exit 3, where it was a traceback."""
    from synapt.recall import cli

    def held(*a, **k):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(R, "redact_node_value", held)
    monkeypatch.setattr(sys, "argv", ["synapt", "redact", "--id", NODE, "--value-file", str(store.value_file),
                                      "--index", str(store.idx)])
    with pytest.raises(SystemExit) as stop:
        cli.main()
    assert stop.value.code == 3
    assert "NOT DONE" in capsys.readouterr().err


Usage = namedtuple("Usage", "total used free")


@pytest.mark.parametrize("one_disk, here, temp, room", [
    (False, 1.5, 1.5, True), (False, 0.5, 9, False), (False, 9, 0.5, False), (True, 1.5, 1.5, False), (True, 2.5, 2.5, True)])
def test_room_is_looked_for_on_both_disks(store, monkeypatch, tmp_path, one_disk, here, temp, room):
    store.redact()
    temp_dir = tmp_path / "sqlite-temp"
    temp_dir.mkdir()
    need = R._room_for_one_copy(R._size_with_log(store.db))
    real_stat = os.stat

    def stat(p, *a, **k):
        st = real_stat(p, *a, **k)
        return os.stat_result([*st[:2], 1 if one_disk or Path(p) != temp_dir else 2, *st[3:10]]) if Path(p) in (
            temp_dir, store.idx) else st

    monkeypatch.setattr(R, "_sqlite_temp_dir", lambda: temp_dir)
    monkeypatch.setattr(R.os, "stat", stat)
    monkeypatch.setattr(R.shutil, "disk_usage",
                        lambda p: Usage(0, 0, int(need * (temp if Path(p) == temp_dir else here))))
    assert R._has_room(store.db) is room


@pytest.mark.parametrize("size, used", [(1_000_000, 2.16), (30_000_000, 2.16), (1_000_000_000, 2.01)])
def test_the_room_asked_for_is_more_than_a_run_used(size, used):
    assert 2 * R._room_for_one_copy(size) >= size * 2.25 > size * used


def test_the_log_counts_for_the_room(tmp_path):
    (tmp_path / "recall.db").write_bytes(b"x" * 1000)
    assert R._size_with_log(tmp_path / "recall.db") == 1000
    (tmp_path / "recall.db-wal").write_bytes(b"x" * 80)
    assert R._size_with_log(tmp_path / "recall.db") == 1080


@pytest.mark.parametrize("short, reason", [(1, R.NO_ROOM), (0, "")])
def test_one_byte_too_little_room_starts_nothing(store, monkeypatch, short, reason):
    store.redact()
    before = store.db.read_bytes()
    free = 2 * R._room_for_one_copy(R._size_with_log(store.db)) - short
    monkeypatch.setattr(R, "_sqlite_temp_dir", lambda: store.idx)     # both copies on one disk
    monkeypatch.setattr(R.shutil, "disk_usage", lambda p: Usage(0, 0, free))
    res = R.clean_store_file(store.db, VALUE)
    assert res.reason == reason and res.clean is (short == 0)
    assert (store.db.read_bytes() == before) is (short == 1)


@pytest.mark.parametrize("table, statement", [
    ("chunks", "INSERT INTO chunks (id, session_id, timestamp, turn_index, user_text) VALUES ('s9:t1', 's9', 'x', 1, ?)"),
    ("query_tail_chunks", "INSERT INTO query_tail_chunks (id, source_key, session_id, timestamp, turn_index, user_text, "
                          "byte_offset) VALUES ('q1', 'k', 's9', 'x', 1, ?, 0)"),
    ("clusters", "INSERT INTO clusters (cluster_id, topic, created_at, updated_at) VALUES ('c1', ?, 'x', 'x')"),
    ("cluster_summaries", "INSERT INTO cluster_summaries (cluster_id, summary, created_at) VALUES ('c1', ?, 'x')"),
    ("cluster_token_signatures", "INSERT INTO cluster_token_signatures (cluster_id, tokens, updated_at) VALUES ('c1', ?, 'x')"),
])
def test_a_row_of_another_table_that_holds_the_value_is_named(store, table, statement):
    store.sql((statement, (f"someone said {VALUE} here",)))
    p = store.run("--clean-file")
    assert p.returncode == 3
    assert f"{table}: 1 row(s) still hold the value" in p.stderr
    assert "NOT CLEAN" in p.stderr and "no copy of the value" not in p.stdout


def test_search_and_facts_are_the_same_after(store):
    db = RecallDB(store.db)
    db._conn.execute("UPDATE knowledge SET embedding = zeroblob(64) WHERE id != ?", (NODE,))
    db._conn.commit()
    db.close()
    store.redact()
    asks = [("knowledge_fts", "gardens"), ("chunks_fts", "tulips"), ("knowledge_fts", "deploy")]
    before = [store.read(f"SELECT rowid, rank FROM {t} WHERE {t} MATCH ? ORDER BY rank, rowid", q) for t, q in asks]
    rows = store.rows()
    assert all(before)
    assert R.clean_store_file(store.db, VALUE).clean
    assert [store.read(f"SELECT rowid, rank FROM {t} WHERE {t} MATCH ? ORDER BY rank, rowid", q) for t, q in asks] == before
    assert store.rows() == rows
    store.assert_sound()


@pytest.mark.parametrize("fts, table, column, insert", [
    ("chunks_fts", "chunks", "user_text",
     "INSERT INTO chunks (id, session_id, timestamp, turn_index, user_text) VALUES ('s9:t1', 's9', 'x', 1, ?)"),
    ("clusters_fts", "clusters", "topic",
     "INSERT INTO clusters (cluster_id, topic, created_at, updated_at) VALUES ('c1', ?, 'x', 'x')"),
    ("query_tail_fts", "query_tail_chunks", "user_text",
     "INSERT INTO query_tail_chunks (id, source_key, session_id, timestamp, turn_index, user_text, byte_offset) "
     "VALUES ('q1', 'k', 's9', 'x', 1, ?, 0)"),
])
def test_words_left_in_every_word_index_go_too(keeps_old_bytes, store, fts, table, column, insert):
    """An older version could take a row away and leave its words in the word index."""
    store.sql((insert, (f"old text with {VALUE} in it",)))
    triggers = store.read("SELECT name, sql FROM sqlite_master WHERE type = 'trigger' AND tbl_name = ?", table)
    store.sql(*[f"DROP TRIGGER {n}" for n, _ in triggers],
              (f"DELETE FROM {table} WHERE instr({column}, ?)", (VALUE,)), *[q for _, q in triggers])
    assert store.read(f"SELECT count(*) FROM {fts} WHERE {fts} MATCH ?", VALUE) == [(1,)]
    store.redact()
    res = R.clean_store_file(store.db, VALUE)
    assert res.clean, res
    assert store.places() == 0


def _stop_a_move_halfway(store):
    """Access rows of an older build, and a move to access.db that copied them and was stopped before its delete."""
    store.sql(*[("INSERT INTO access_stats (item_type, item_id, access_count, explicit_count, weighted_count, last_accessed, "
                 "first_accessed) VALUES ('knowledge', ?, ?, 1, 1.0, ?, ?)", (f"n{i:011d}", i + 1, T0, T0)) for i in range(40)],
              "DELETE FROM access_stats WHERE rowid % 2")     # gaps, so that new row numbers would differ
    real = RecallDB._finish_access_move

    def stop(self, *a, **k):
        raise KeyboardInterrupt

    RecallDB._finish_access_move = stop
    try:
        with pytest.raises(KeyboardInterrupt):
            RecallDB(store.db)
    finally:
        RecallDB._finish_access_move = real


def _access_counts(store):
    con = sqlite3.connect(store.idx / "access.db")
    try:
        assert con.execute("SELECT count(*) FROM access_moves WHERE done = 0").fetchone() == (0,)
        return con.execute("SELECT item_id, access_count FROM access_stats ORDER BY item_id").fetchall()
    finally:
        con.close()


def test_a_move_of_access_rows_that_was_stopped_counts_nothing_twice(tmp_path):
    plain, cleaned = Store(tmp_path / "a" / "recall"), Store(tmp_path / "b" / "recall")
    for s in (plain, cleaned):
        s.redact()
        _stop_a_move_halfway(s)
        assert s.read("SELECT count(*) FROM access_stats") == [(20,)], "the move was not stopped halfway"
    assert R.clean_store_file(cleaned.db, VALUE).clean
    for s in (plain, cleaned):
        RecallDB(s.db).close()
    assert _access_counts(cleaned) == _access_counts(plain)
    assert len(_access_counts(plain)) == 20


def test_access_rows_that_were_not_moved_stop_it(store, monkeypatch):
    store.redact()
    store.sql(("INSERT INTO access_stats (item_type, item_id, last_accessed, first_accessed) VALUES ('knowledge', 'x', ?, ?)",
               (T0, T0)))
    monkeypatch.setattr(RecallDB, "_move_access_rows", lambda self: None)
    monkeypatch.setattr(R, "_rewrite", lambda *a: pytest.fail("the file was rewritten"))
    assert R.clean_store_file(store.db, VALUE).reason == R.ACCESS_ROWS


# The child cleans the store and kills itself at a named moment INSIDE the VACUUM. "in" is written just before the
# VACUUM and "out" just after it, so a kill that lands anywhere else fails the row.
_KILLED = r'''
import os, signal, sqlite3, sys, threading, time
from pathlib import Path
from synapt.recall import redact as R
db, value, marks, moment = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]), sys.argv[4]
die = lambda: os.kill(os.getpid(), getattr(signal, "SIGKILL", signal.SIGTERM))
log = Path(str(db) + "-wal")
def when_the_log_moves():
    first = log.stat()
    while (now := log.stat()).st_mtime_ns == first.st_mtime_ns and now.st_size == first.st_size:
        time.sleep(0)
    die()
class Con(sqlite3.Connection):
    def execute(self, sql, *a):
        if sql != "VACUUM":
            return super().execute(sql, *a)
        marks.write_text("in")
        steps = [0]
        if moment == "log":        # the new file is being copied back over the old one
            threading.Thread(target=when_the_log_moves, daemon=True).start()
        elif moment != "none":     # the new file is being built
            def step():
                steps[0] += 1
                if steps[0] >= int(moment):
                    die()
            self.set_progress_handler(step, 1000)
        else:
            self.set_progress_handler(lambda: steps.__setitem__(0, steps[0] + 1), 1000)
        out = super().execute(sql, *a)
        self.set_progress_handler(None, 0)
        marks.write_text("out %d" % steps[0])
        return out
real = sqlite3.connect
sqlite3.connect = lambda *a, **k: real(*a, **{"factory": Con, **k})
print("clean" if R.clean_store_file(db, value).clean else "not clean")
'''


def _clean_in_a_child(store, marks, moment):
    env = dict(os.environ, PYTHONPATH=SRC, SYNAPT_RECALL_ROOT=str(store.root))
    marks.write_text("")
    p = subprocess.run([sys.executable, "-c", _KILLED, str(store.db), VALUE, str(marks), str(moment)],
                       capture_output=True, text=True, env=env, cwd=store.root, timeout=120)
    return p, marks.read_text()


def test_a_kill_during_the_rewrite_leaves_the_store_whole(tmp_path):
    first = Store(tmp_path / "first" / "recall")
    con = sqlite3.connect(first.db)
    with con:
        for i in range(4000):
            _add_chunk(con, f"s2:t{i}", f"turn {i} " + "words about a longer day " * 80)
    con.close()
    first.redact()
    before, marks = first.rows(), tmp_path / "marks"

    def copy(name):
        s = object.__new__(Store)
        s.__dict__.update(first.__dict__)
        s.root = tmp_path / name / "recall"
        shutil.copytree(first.root, s.root)
        s.idx = s.root / "index"
        s.db, s.log = s.idx / "recall.db", s.idx / "recall.db-wal"
        return s

    p, mark = _clean_in_a_child(copy("whole"), marks, "none")
    assert p.returncode == 0 and p.stdout.strip() == "clean" and mark.startswith("out "), p.stderr
    steps = int(mark.split()[1])
    assert steps >= 10, "the store is too small to be killed at several moments"
    for moment in (1, steps // 2, steps - 1, "log"):
        s = copy(f"killed-{moment}")
        p, mark = _clean_in_a_child(s, marks, moment)
        assert p.returncode != 0 and mark == "in", f"the kill at {moment} did not land inside the VACUUM: {mark!r} {p.stderr}"
        # A load is the first to open it. A store it takes for damaged is moved aside, and an empty new one is clean too.
        index = TranscriptIndex.load(s.idx)
        assert len(index.chunks) == len(before["chunks"]), moment
        index._db.close()
        assert not list(s.idx.glob("*.corrupt-*")), moment
        assert s.rows() == before, moment
        s.assert_sound()
        assert R.clean_store_file(s.db, VALUE).clean, moment
        assert s.rows() == before and not list(s.idx.glob("*.corrupt-*")), moment
        assert s.places() == 0
        shutil.rmtree(s.root)     # a killed copy is not kept beside the next one


@pytest.mark.parametrize("name", ["recall.db", "recall.db-wal"])
@pytest.mark.parametrize("form", [VALUE, VALUE.lower()])
def test_what_the_vacuum_is_checked_against_is_the_file_and_its_log(tmp_path, name, form):
    (tmp_path / "recall.db").write_bytes(b"nothing here")
    assert R._bytes_left(tmp_path / "recall.db", VALUE) == (0, 0)
    (tmp_path / name).write_bytes(b"xx" + form.encode() + b"yy")
    assert R._bytes_left(tmp_path / "recall.db", VALUE)[0] == 1


def test_the_command_says_when_the_file_is_not_clean(store, monkeypatch, capsys):
    from synapt.recall import cli

    monkeypatch.setattr(R, "clean_store_file", lambda *a: R.FileCleanResult(bytes_left=2, word_left=0))
    monkeypatch.setattr(sys, "argv", ["synapt", "redact", "--id", NODE, "--value-file", str(store.value_file),
                                      "--index", str(store.idx), "--clean-file"])
    with pytest.raises(SystemExit) as stop:
        cli.main()
    assert stop.value.code == 3
    out = capsys.readouterr()
    assert "NOT CLEAN" in out.err and "2 place(s)" in out.err and "no copy of the value" not in out.out


def test_a_value_that_crosses_two_blocks_is_counted_once(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "_READ_BLOCK", 16)
    f = tmp_path / "bytes"
    for at in range(40):
        f.write_bytes(b"." * at + b"needle" + b"." * 30 + b"ab" + b"." * 20)     # "ab" fits inside what two blocks share
        assert R._places_in(f, {b"needle", b"ab"}) == 2, at


def test_the_help_says_both_meanings_of_exit_3():
    p = subprocess.run([sys.executable, "-c", "import sys; sys.argv=['synapt','redact','--help']; "
                        "from synapt.recall.cli import main; main()"], capture_output=True, text=True,
                       env=dict(os.environ, PYTHONPATH=SRC, COLUMNS="200"))
    text = " ".join(p.stdout.split())
    assert p.returncode == 0
    assert "rows still hold the value or that the file is not clean" in text

"""A store whose log was copied into recall.db only in part is whole, and a load must read it, not move it aside.

SQLite in WAL mode writes to recall.db-wal first and copies the pages into recall.db later. While that copy runs, or
after it was stopped (a kill, a full disk), recall.db does not read by itself; recall.db and its log together do.
"""

import contextlib
import os
import sqlite3
import struct
import threading
import time
from pathlib import Path

import pytest

from conftest import assistant_entry, user_text_entry, write_jsonl
from synapt.recall import cli, storage
from synapt.recall.core import TranscriptChunk, TranscriptIndex, project_index_dir
from synapt.recall.knowledge import KnowledgeNode, append_node
from synapt.recall.sharded_db import open_for_stats
from synapt.recall.storage import RecallDB

CHUNKS, FACTS = 40, 12
JUNK = b"this is not a sqlite database, it is a recall store a user cares about\n" * 200


def _store(directory: Path) -> Path:
    directory.mkdir()
    db_path = directory / "recall.db"
    chunks = [
        TranscriptChunk(id=f"s{i // 5}:t{i % 5}", session_id=f"s{i // 5}", timestamp=f"2026-01-01T00:{i:02d}:00Z",
                        turn_index=i % 5, user_text=f"question {i} " + f"word{i} " * 80, assistant_text=f"answer {i}")
        for i in range(CHUNKS)
    ]
    db = RecallDB(db_path)
    TranscriptIndex(chunks, use_embeddings=False, cache_dir=directory, db=db).save(directory)
    db.save_knowledge_nodes([KnowledgeNode.create(f"fact number {i}", "fact", node_id=f"k{i}").to_dict() for i in range(FACTS)])
    db.close()
    return db_path


def _pages(log: bytes) -> dict[int, bytes]:
    """The last version of each page in the log, by page number."""
    size = struct.unpack(">I", log[8:12])[0]
    return {struct.unpack(">I", log[at:at + 4])[0]: log[at + 24:at + 24 + size] for at in range(32, len(log), 24 + size)}


def _write_half(directory: Path, before: bytes, log: bytes, share: float) -> None:
    """recall.db as it is when *share* of the log's pages were copied into it, in the order SQLite copies them."""
    size = struct.unpack(">I", log[8:12])[0]
    pages = _pages(log)
    main = bytearray(before)
    for number in sorted(pages)[:max(1, int(len(pages) * share))]:
        main.extend(b"\0" * (number * size - len(main)))
        main[(number - 1) * size:number * size] = pages[number]
    directory.mkdir()
    (directory / "recall.db").write_bytes(main)
    (directory / "recall.db-wal").write_bytes(log)


def _half_copied(directory: Path, share: float = 0.5) -> Path:
    """The store as a stopped copy leaves it: *share* of the log's pages are in recall.db, and the log is all there."""
    source = _store(directory.with_name(directory.name + "-source"))
    con = sqlite3.connect(source, isolation_level=None)
    try:
        # A layout the rewrite below has to change, so that the pages of the file and of the log do not fit together.
        con.execute("CREATE TABLE filler(id INTEGER PRIMARY KEY, x)")
        con.executemany("INSERT INTO filler(x) VALUES(?)", [("f%d " % i * 300,) for i in range(200)])
        con.execute("DELETE FROM filler WHERE id % 2")
        con.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        before = source.read_bytes()
        con.execute("PRAGMA wal_autocheckpoint=0")
        con.execute("VACUUM")
        log = source.with_name("recall.db-wal").read_bytes()
    finally:
        con.close()
    _write_half(directory, before, log, share)
    with pytest.raises(sqlite3.DatabaseError):
        _read_main_only(directory / "recall.db")
    return directory / "recall.db"


def _copied_with_a_cut_log(directory: Path, commits: int) -> Path:
    """A half-copied store whose log lost its end: *commits* small commits are left, and the large write after them is not.

    Some pages of the large write are in recall.db and the rest is nowhere, so file and log do not fit together. It
    changed no table, so the schema still reads.
    """
    source = _store(directory.with_name(directory.name + "-source"))
    con = sqlite3.connect(source, isolation_level=None)
    log_path = source.with_name("recall.db-wal")
    try:
        con.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        before = source.read_bytes()
        con.execute("PRAGMA wal_autocheckpoint=0")
        for n in range(commits):
            con.execute("INSERT INTO metadata(key, value) VALUES(?, ?)", (f"small {n}", "x" * 20000))
        kept = log_path.stat().st_size
        con.execute("UPDATE chunks SET assistant_text = assistant_text || ?", ("a longer answer " * 500,))
        log = log_path.read_bytes()
    finally:
        con.close()
    _write_half(directory, before, log, 0.5)
    (directory / "recall.db-wal").write_bytes(log[:kept])
    con = sqlite3.connect(f"{(directory / 'recall.db').resolve().as_uri()}?mode=ro", uri=True)
    try:
        con.execute("SELECT count(*) FROM sqlite_master").fetchone()
        with contextlib.suppress(sqlite3.DatabaseError):
            assert con.execute("PRAGMA quick_check(1)").fetchone() != ("ok",)
    finally:
        con.close()
    return directory / "recall.db"


def _copied_up_to_an_index(directory: Path) -> Path:
    """A cut log again, and a copy that stopped after the page of the facts table and before the page of its index.

    Two facts were archived in the write that is gone from the log, so the table says so and the index does not.
    """
    source = _store(directory.with_name(directory.name + "-source"))
    con = sqlite3.connect(source, isolation_level=None)
    log_path = source.with_name("recall.db-wal")
    try:
        con.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        before = source.read_bytes()
        con.execute("PRAGMA wal_autocheckpoint=0")
        con.execute("INSERT INTO metadata(key, value) VALUES('small', ?)", ("x" * 20000,))
        kept = log_path.stat().st_size
        con.execute("BEGIN")
        con.execute("UPDATE knowledge SET status = 'archived' WHERE id IN ('k3', 'k7')")
        con.execute("INSERT INTO metadata(key, value) VALUES('large', ?)", ("y" * 400000,))
        con.execute("COMMIT")
        log = log_path.read_bytes()
        root = dict(con.execute("SELECT name, rootpage FROM sqlite_master"))
    finally:
        con.close()
    table, index = root["knowledge"], root["idx_knowledge_status"]
    pages = _pages(log)
    assert {table, index} <= set(pages) and table < index
    _write_half(directory, before, log, (sorted(pages).index(table) + 1.5) / len(pages))
    (directory / "recall.db-wal").write_bytes(log[:kept])
    con = sqlite3.connect(f"{(directory / 'recall.db').resolve().as_uri()}?mode=ro", uri=True)
    try:
        # SQLite 3.44 answers a read-only check of a full-text table with one row that
        # says it could not write; that row says nothing about the store.
        assert all(row == "ok" or row.endswith("attempt to write a readonly database")
                   for (row,) in con.execute("PRAGMA quick_check"))
        assert any("missing from index" in row for (row,) in con.execute("PRAGMA integrity_check"))
    finally:
        con.close()
    return directory / "recall.db"


def _read_main_only(db_path: Path) -> None:
    con = sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro&immutable=1", uri=True)
    try:
        con.execute("SELECT count(*) FROM sqlite_master").fetchone()
    finally:
        con.close()


def _aside(db_path: Path) -> list[str]:
    return [p.name for p in db_path.parent.iterdir() if ".corrupt-" in p.name]


def _load(db_path: Path) -> tuple[int, int]:
    index = TranscriptIndex.load(db_path.parent, use_embeddings=False)
    try:
        return len(index.chunks), index._db.knowledge_count() if index._db else 0
    finally:
        if index._db:
            index._db.close()


@pytest.mark.parametrize("share", [0.02, 0.5, 0.98])
def test_a_load_reads_a_half_copied_store_whole(tmp_path, share):
    db_path = _half_copied(tmp_path / "s", share)
    assert _load(db_path) == (CHUNKS, FACTS)
    assert _aside(db_path) == []


def test_after_that_load_the_store_takes_a_new_fact_and_reads_by_itself(tmp_path):
    db_path = _half_copied(tmp_path / "s")
    _load(db_path)
    db = RecallDB(db_path)
    db.upsert_knowledge_node(KnowledgeNode.create("one more fact", "fact", node_id="new").to_dict())
    db.close()
    _read_main_only(db_path)
    assert _load(db_path) == (CHUNKS, FACTS + 1)
    assert _aside(db_path) == []


def test_the_next_build_after_that_load_adds_a_fact_that_only_the_file_has(tmp_path, monkeypatch):
    for name in ("GRIPSPACE_ROOT", "SYNAPT_RECALL_ROOT"):
        monkeypatch.delenv(name, raising=False)
    project, source = tmp_path / "proj", tmp_path / "source"
    project.mkdir()
    source.mkdir()
    index_dir = project_index_dir(project)
    assert index_dir.resolve().is_relative_to(tmp_path.resolve()), f"the store is outside the test: {index_dir}"
    index_dir.parent.mkdir(parents=True)
    db_path = _half_copied(index_dir)
    append_node(KnowledgeNode.create("herons fish at dawn", "fact", node_id="late"), index_dir.parent / "knowledge.jsonl")
    write_jsonl(source / "one.jsonl", [user_text_entry("where do owls nest", uuid="u1", ts="2026-03-01T10:00:00Z"),
                                       assistant_entry(text="in the old barn", uuid="a1", ts="2026-03-01T10:00:30Z")])
    assert _load(db_path) == (CHUNKS, FACTS)
    cli._archive_and_build(project, source_dirs=[source], use_embeddings=False, incremental=True)
    db = RecallDB(db_path)
    try:
        chunks = {row[0] for row in db._conn.execute("SELECT id FROM chunks")}
        facts = {node["id"]: node["status"] for node in db.load_knowledge_nodes(status=None)}
    finally:
        db.close()
    assert {f"s{i // 5}:t{i % 5}" for i in range(CHUNKS)} < chunks
    assert {f"k{i}" for i in range(FACTS)} < set(facts) and facts["late"] == "active"
    assert _aside(db_path) == []


def test_stats_reads_a_half_copied_store(tmp_path):
    db_path = _half_copied(tmp_path / "s")
    db, summary = open_for_stats(db_path.parent)
    assert db is not None
    db.close()
    assert summary["chunk_count"] == CHUNKS


def test_an_error_from_beside_a_half_copied_store_keeps_its_own_name(tmp_path, monkeypatch):
    db_path = _half_copied(tmp_path / "s")
    beside = sqlite3.DatabaseError("access.db: file is not a database")

    def fails(*args, **kwargs):
        raise beside

    monkeypatch.setattr(storage, "RecallDB", fails)
    with pytest.raises(sqlite3.DatabaseError) as caught:
        cli._open_build_db(db_path)
    assert caught.value is beside


def test_a_copy_that_ends_between_two_looks_is_not_damage(tmp_path, monkeypatch):
    """Another process copies its log while this one looks: the first look fails, and then the log is empty."""
    db_path = _store(tmp_path / "s")
    real, failed = sqlite3.connect, []

    def connect(target, *args, **kwargs):
        if "immutable=1" in str(target) and not failed:
            failed.append(target)
            raise sqlite3.DatabaseError("database disk image is malformed")
        return real(target, *args, **kwargs)

    monkeypatch.setattr(storage.sqlite3, "connect", connect)
    assert _load(db_path) == (CHUNKS, FACTS)
    assert failed, "the first look was not reached"
    assert _aside(db_path) == []


def test_a_half_copied_store_that_is_locked_is_named_locked_and_stays(tmp_path, monkeypatch):
    db_path = _half_copied(tmp_path / "s")
    monkeypatch.setattr(storage, "LOAD_BUSY_TIMEOUT_S", 0.3)
    holder = sqlite3.connect(db_path, isolation_level=None)
    try:
        holder.execute("PRAGMA locking_mode=EXCLUSIVE")
        holder.execute("BEGIN IMMEDIATE")
        holder.execute("CREATE TABLE held(x)")
        with pytest.raises(sqlite3.OperationalError, match="locked"):
            _load(db_path)
        assert _aside(db_path) == []
    finally:
        holder.close()


def test_a_long_look_leaves_the_whole_wait_for_a_lock(tmp_path, monkeypatch):
    """On a large store the look takes longer than the wait for a lock. A lock that ends soon after it is waited out."""
    db_path = _store(tmp_path / "s")
    look = storage._schema_reads_alone
    holder = sqlite3.connect(db_path, isolation_level=None, check_same_thread=False)
    letting_go = threading.Timer(0.3, holder.close)

    def long_look(path):
        try:
            return look(path)
        finally:
            time.sleep(1.2)
            letting_go.start()

    monkeypatch.setattr(storage, "LOAD_BUSY_TIMEOUT_S", 1.0)
    monkeypatch.setattr(storage, "_schema_reads_alone", long_look)
    holder.execute("PRAGMA locking_mode=EXCLUSIVE")
    holder.execute("BEGIN IMMEDIATE")
    holder.execute("INSERT INTO metadata(key, value) VALUES('held', 'x')")
    try:
        assert _load(db_path) == (CHUNKS, FACTS)
    finally:
        letting_go.join()


@pytest.mark.skipif(os.name == "nt" or getattr(os, "geteuid", lambda: 0)() == 0, reason="folder modes do not bind here")
def test_a_half_copied_store_in_a_folder_that_cannot_be_written_stays(tmp_path):
    """SQLite cannot make the -shm file there, so it cannot read the log. That is no sign of damage."""
    db_path = _half_copied(tmp_path / "s")
    held = db_path.read_bytes(), db_path.with_name("recall.db-wal").read_bytes()
    db_path.parent.chmod(0o555)
    try:
        assert storage._schema_reads_alone(db_path)
        with pytest.raises(sqlite3.OperationalError):
            _load(db_path)
    finally:
        db_path.parent.chmod(0o755)
    assert _aside(db_path) == []
    assert (db_path.read_bytes(), db_path.with_name("recall.db-wal").read_bytes()) == held


CANNOT_CHECK = "unable to validate the inverted index for FTS5 table main.chunks_fts: attempt to write a readonly database"


CANNOT_CHECK_LOCKED = "unable to validate the inverted index for FTS5 table main.chunks_fts: database is locked"
CANNOT_CHECK_MEMORY = "unable to validate the inverted index for FTS5 table main.chunks_fts: out of memory"
CHECKED_MALFORMED = "unable to validate the inverted index for FTS5 table main.chunks_fts: database disk image is malformed"
CHECKED_CORRUPT = "unable to validate the inverted index for FTS5 table main.chunks_fts: fts5: corrupt structure record"
DAMAGE = "row 2 missing from index idx_chunks_session"


def _answering(monkeypatch, answer) -> None:
    """Every connection gives `answer` (a list of rows, or an error to raise) to PRAGMA integrity_check."""

    class Answers(sqlite3.Connection):
        def execute(self, sql, *args):
            if not sql.startswith("PRAGMA integrity_check"):
                return super().execute(sql, *args)
            if isinstance(answer, BaseException):
                raise answer
            rows = answer[:1] if sql.endswith("(1)") else answer
            return super().execute("VALUES " + ", ".join(["(?)"] * len(rows)), rows)

    connect = sqlite3.connect
    monkeypatch.setattr(sqlite3, "connect", lambda *args, **kw: connect(*args, factory=Answers, **kw))


@pytest.mark.parametrize("answer, whole", [
    ([CANNOT_CHECK] * 4, True),
    ([CANNOT_CHECK, DAMAGE], False),
    ([DAMAGE, CANNOT_CHECK], False),
    ([CANNOT_CHECK_LOCKED], True),
    ([CANNOT_CHECK_MEMORY], True),
    (["Unable to validate the inverted index for FTS5 table main.chunks_fts: database is locked"], True),
    (["attempt to write a readonly database"], True),
    ([CHECKED_MALFORMED], False),
    ([CHECKED_CORRUPT], False),
    ([CANNOT_CHECK_LOCKED, DAMAGE], False),
    ([DAMAGE, CANNOT_CHECK_MEMORY], False),
    (["ok", CANNOT_CHECK_LOCKED, CANNOT_CHECK_MEMORY], True),
], ids=["not_checked", "damage_after_it", "damage_before_it", "locked", "no_memory", "capital_u", "readonly_no_prefix",
        "malformed", "corrupt", "locked_then_damage", "damage_then_no_memory", "ok_and_two_reasons"])
def test_a_full_text_table_that_sqlite_cannot_check_is_not_damage(tmp_path, monkeypatch, answer, whole):
    """SQLite cannot always check a full-text table (it wants to write, or meets a lock, or runs out of memory).

    That is no damage, unless the reason itself names damage. The other rows of its answer still count.
    """
    db_path = _half_copied(tmp_path / "s")
    _answering(monkeypatch, answer)
    assert storage._schema_reads_alone(db_path) is whole


@pytest.mark.parametrize("error, whole", [
    (sqlite3.DatabaseError(CANNOT_CHECK_LOCKED), True),
    (sqlite3.DatabaseError(CANNOT_CHECK_MEMORY), True),
    (sqlite3.DatabaseError(CHECKED_MALFORMED), False),
    (sqlite3.DatabaseError(CHECKED_CORRUPT), False),
    (sqlite3.DatabaseError("database disk image is malformed"), False),
    (sqlite3.DatabaseError("file is not a database"), False),
], ids=["locked", "no_memory", "malformed_reason", "corrupt_reason", "malformed", "not_a_database"])
def test_a_check_that_raises_it_could_not_check_is_not_damage(tmp_path, monkeypatch, error, whole):
    """The same words may come as an error instead of a row. Only an error that names damage is damage."""
    db_path = _half_copied(tmp_path / "s")
    _answering(monkeypatch, error)
    assert storage._schema_reads_alone(db_path) is whole


@pytest.mark.parametrize("answer", [[CANNOT_CHECK_LOCKED], sqlite3.DatabaseError(CANNOT_CHECK_LOCKED)], ids=["row", "raise"])
def test_a_load_reads_a_half_copied_store_that_sqlite_cannot_check(tmp_path, monkeypatch, answer):
    """What a person sees: every chunk and every fact, and nothing moved aside."""
    db_path = _half_copied(tmp_path / "s")
    _answering(monkeypatch, answer)
    assert _load(db_path) == (CHUNKS, FACTS)
    assert _aside(db_path) == []


def test_no_memory_for_the_check_stops_the_load_and_moves_nothing(tmp_path, monkeypatch):
    db_path = _half_copied(tmp_path / "s")
    held = db_path.read_bytes(), db_path.with_name("recall.db-wal").read_bytes()
    _answering(monkeypatch, MemoryError())
    with pytest.raises(MemoryError):
        storage._schema_reads_alone(db_path)
    with pytest.raises(MemoryError):
        _load(db_path)
    assert _aside(db_path) == []
    assert (db_path.read_bytes(), db_path.with_name("recall.db-wal").read_bytes()) == held


def test_real_damage_in_a_full_text_index_is_damage(tmp_path, monkeypatch):
    """SQLite's own answer for a full-text index that lost blocks. Its words differ by version, but none of them is
    "unable to validate": 3.46 says "malformed inverted index", 3.53 "corruption found reading blob".
    """
    db_path = tmp_path / "recall.db"
    writer = sqlite3.connect(db_path, isolation_level=None)
    try:
        writer.execute("PRAGMA journal_mode=WAL")
        writer.execute("PRAGMA wal_autocheckpoint=0")
        writer.execute("CREATE VIRTUAL TABLE chunks_fts USING fts5(body)")
        for i in range(200):
            writer.execute("INSERT INTO chunks_fts(body) VALUES (?)", (f"word{i} text {i}",))
        if hasattr(writer, "setconfig"):  # Python 3.12: macOS's own SQLite guards the index's inner tables
            writer.setconfig(sqlite3.SQLITE_DBCONFIG_DEFENSIVE, False)
        try:
            writer.execute("DELETE FROM chunks_fts_data WHERE id > 10")
        except sqlite3.OperationalError as exc:
            if "may not be modified" not in str(exc):
                raise
            pytest.skip(f"this SQLite does not let a test damage a full-text index ({exc})")
        monkeypatch.setattr(storage, "_main_file_reads", lambda path: False)
        assert db_path.with_name("recall.db-wal").stat().st_size
        rows = [row[0] for row in writer.execute("PRAGMA integrity_check")]
        if sqlite3.sqlite_version_info < (3, 44, 0):  # the check looks into a full-text index only since 3.44
            assert rows == ["ok"]
            pytest.skip(f"SQLite {sqlite3.sqlite_version} does not check a full-text index in integrity_check")
        assert rows != ["ok"] and not any(row.startswith("unable to validate") for row in rows)
        assert storage._schema_reads_alone(db_path) is False
    finally:
        writer.close()


def _no_database(directory: Path) -> Path:
    directory.mkdir()
    (directory / "recall.db").write_bytes(JUNK)
    return directory / "recall.db"


def _no_database_and_a_log(directory: Path) -> Path:
    db_path = _no_database(directory)
    db_path.with_name("recall.db-wal").write_bytes(b"wal bytes")
    return db_path


def _half_copied_and_no_log(directory: Path) -> Path:
    db_path = _half_copied(directory)
    db_path.with_name("recall.db-wal").unlink()
    return db_path


def _half_copied_and_a_cut_log(directory: Path) -> Path:
    db_path = _half_copied(directory)
    log = db_path.with_name("recall.db-wal")
    log.write_bytes(log.read_bytes()[:log.stat().st_size // 2])
    return db_path


@pytest.mark.parametrize("damaged", [_no_database, _no_database_and_a_log, _half_copied_and_no_log, _half_copied_and_a_cut_log])
def test_a_store_that_does_not_read_with_its_log_is_still_moved_aside(tmp_path, damaged):
    db_path = damaged(tmp_path / "s")
    log = db_path.with_name("recall.db-wal")
    bytes_before = db_path.read_bytes(), log.read_bytes() if log.exists() else None
    assert _load(db_path) == (0, 0)
    main = [n for n in _aside(db_path) if not n.endswith(("-wal", "-shm"))]
    assert len(main) == 1
    aside, log_aside = db_path.with_name(main[0]), db_path.with_name(f"{main[0]}-wal")
    assert (aside.read_bytes(), log_aside.read_bytes() if log_aside.exists() else None) == bytes_before


@pytest.mark.parametrize("make", [
    pytest.param(lambda d: _copied_with_a_cut_log(d, 1), id="1"), pytest.param(lambda d: _copied_with_a_cut_log(d, 5), id="5"),
    pytest.param(lambda d: _copied_with_a_cut_log(d, 20), id="20"), pytest.param(_copied_up_to_an_index, id="an_index_apart"),
])
def test_a_load_never_loses_a_log_that_was_cut(tmp_path, make):
    """What is left of the log may be needed to recover the store, so a load that cannot read it keeps every byte."""
    db_path = make(tmp_path / "s")
    bytes_before = db_path.read_bytes(), db_path.with_name("recall.db-wal").read_bytes()
    assert _load(db_path) == (0, 0)
    main = [n for n in _aside(db_path) if not n.endswith(("-wal", "-shm"))]
    assert len(main) == 1
    aside = db_path.with_name(main[0])
    assert (aside.read_bytes(), aside.with_name(f"{main[0]}-wal").read_bytes()) == bytes_before


@pytest.mark.parametrize("make", [_half_copied, _half_copied_and_a_cut_log, _no_database_and_a_log])
def test_the_look_changes_neither_the_file_nor_its_log(tmp_path, make):
    db_path = make(tmp_path / "s")
    log = db_path.with_name("recall.db-wal")
    before = db_path.read_bytes(), log.read_bytes()
    storage._schema_reads_alone(db_path)
    assert (db_path.read_bytes(), log.read_bytes()) == before

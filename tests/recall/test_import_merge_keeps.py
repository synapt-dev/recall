"""A merge import keeps what this computer had: nothing of the earlier index is deleted, and what still fits stays in use."""

import contextlib
import gzip
import json
import os
import re
import shutil
import sqlite3
import tarfile
from types import SimpleNamespace

import pytest

from synapt.recall import archive, storage
from synapt.recall.archive import _load_index_state, export_recall_archive, import_notes, import_recall_archive
from synapt.recall.core import project_data_dir, project_index_dir, repair_stopped_merge
from synapt.recall.sharding import split_monolithic_db
from synapt.recall.storage import RecallDB
from synapt.recall.transcript_pack import pack_path, seal_closed_sessions, session_pack_row, verify_pack
from tests.recall.test_import_merge_stopped import MOMENTS, both, built, facts, seeded, stopped, two  # noqa: F401

MARK = "mark-of-this-computer"
# Every kind of file that recall itself puts in the index folder, besides its databases.
FILES = ("pack/sessions.pack", "pack/sessions.idx.jsonl", "recall.db.corrupt-20260101", "recall.db.corrupt-20260101-wal",
         "codex_cwd_cache.json", "chunks.jsonl", "manifest.json", "transcript_embeddings.json", "a-file-nobody-named.txt")
LISTS = ("source_sessions", "source_turns", "source_offsets", "session_ids", "tools_used", "files_touched", "tokens",
         "queries", "tags")


def tables(path):
    """Every table of the database that holds rows of its own (not the inner tables of a text index)."""
    with contextlib.closing(sqlite3.connect(path)) as conn:
        names = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")]
    return sorted(n for n in names if "_fts" not in n and not n.startswith("sqlite_"))


def fill(path, mark):
    """Put one row with the mark into every table."""
    conn = sqlite3.connect(path)
    for table in tables(path):
        columns = [(c[1], c[2].upper()) for c in conn.execute(f"PRAGMA table_info({table})")]
        values = [mark if "TEXT" in kind else 7001 if "INT" in kind else 0.5 if "REAL" in kind else None
                  for _, kind in columns]
        for n, (name, _) in enumerate(columns):
            if name in LISTS:
                values[n] = f'["{mark}"]'
        conn.execute(f"INSERT INTO {table} VALUES ({','.join('?' * len(values))})", values)
    conn.commit()
    conn.close()


def marked(folder):
    """What in *folder* carries a mark: files by name, database rows by table and mark. Recall moves the search history
    from one database to the other when it opens a store, so the name of the database does not count."""
    found = set()
    for path in folder.rglob("*") if folder and folder.is_dir() else ():
        if path.suffix == ".db":
            conn = sqlite3.connect(path)
            for table in tables(path):
                for mark in re.findall(MARK + r"-\w+", str(conn.execute(f"SELECT * FROM {table}").fetchall())):
                    found.add(f"{table}:{mark}")
            conn.close()
        elif path.is_file() and not path.name.endswith((".db-wal", ".db-shm")) and MARK.encode() in path.read_bytes():
            found.add(path.relative_to(folder).as_posix())
    return found


def earlier(root):
    return sorted(p for p in project_data_dir(root).iterdir() if p.name.startswith("index.before-import-"))


def test_every_file_and_every_table_of_the_earlier_index_is_still_there(two):
    root, packed = two
    index = project_index_dir(root)
    db = RecallDB(index / "recall.db")
    db.record_access([{"item_type": "chunk", "item_id": "sess-local:t0"}], context="search")
    db.close()
    for name in FILES:
        (index / name).parent.mkdir(exist_ok=True)
        (index / name).write_text(MARK)
    fill(index / "recall.db", MARK + "-in_recall")
    fill(index / "access.db", MARK + "-in_access")
    before = marked(index)
    assert {"access_log:mark-of-this-computer-in_recall", "access_log:mark-of-this-computer-in_access"} < before
    assert len(before) > len(FILES) + 15, before
    import_recall_archive(root, packed, mode="merge")
    kept, = earlier(root) or [None]
    assert before - marked(index) - marked(kept) == set()


def pages(db, wal):
    """The pages of a database with the rows of its -wal put in. SQLite may do that itself when it closes a file, also a
    damaged one, and then empty or delete the -wal; which versions do it differs. So the pair is compared, not each file."""
    found = {n: db[n * 4096:(n + 1) * 4096] for n in range(len(db) // 4096)}
    for frame in range(32, len(wal), 24 + 4096):
        found[int.from_bytes(wal[frame:frame + 4], "big") - 1] = wal[frame + 24:frame + 24 + 4096]
    return found


def record(root, *items):
    db = RecallDB(project_index_dir(root) / "recall.db")
    db.record_access([{"item_type": kind, "item_id": name} for kind, name in items], context="search")
    return db


def history(root):
    with contextlib.closing(sqlite3.connect(project_index_dir(root) / "access.db")) as conn:
        return sorted(conn.execute("SELECT item_type, item_id, access_count FROM access_stats")), \
            conn.execute("SELECT COUNT(*) FROM access_log").fetchone()[0]


def closed_with_its_wal(db, index):
    """Close the store and leave the last rows in the -wal, as a program that was killed does."""
    left = {name: (index / name).read_bytes() for name in ("access.db", "access.db-wal")}
    db.close()
    for name, data in left.items():
        (index / name).write_bytes(data)


SEARCHED = [("chunk", "sess-local:t0"), ("chunk", "sess-local:t0"), ("knowledge", "know-local")]


@pytest.mark.parametrize("where", ("closed", "in the -wal", "in recall.db"))
def test_the_search_history_stays_in_use_and_still_fits(two, where):
    root, packed = two
    db = record(root, *([] if where == "in recall.db" else SEARCHED))
    if where == "in recall.db":  # as a recall before 0.30 left them
        for kind, name in SEARCHED:
            db._conn.execute("INSERT INTO access_log (item_type, item_id, created_at) VALUES (?, ?, '2026-01-01')", (kind, name))
        for (kind, name), n in ((SEARCHED[0], 2), (SEARCHED[2], 1)):
            db._conn.execute("INSERT INTO access_stats (item_type, item_id, access_count, last_accessed, first_accessed) "
                             "VALUES (?, ?, ?, '2026-01-01', '2026-01-01')", (kind, name, n))
        db._conn.commit()
    if where == "in the -wal":
        assert (project_index_dir(root) / "access.db-wal").stat().st_size, "the case: rows that are not in the file yet"
        if os.name == "nt":  # an open store stops the import there: see the row for that below
            closed_with_its_wal(db, project_index_dir(root))
    else:
        db.close()
    import_recall_archive(root, packed, mode="merge")
    assert history(root) == ([("chunk", "sess-local:t0", 2), ("knowledge", "know-local", 1)], 3)
    assert "sess-local:t0" in {c.id for c in _load_index_state(project_index_dir(root), with_text=False)[0]}
    assert "know-local" in facts(root)
    if where == "in the -wal":
        db.close()


@pytest.mark.skipif(os.name != "nt", reason="only Windows refuses to rename a folder with an open file in it")
def test_on_windows_a_store_that_another_program_has_open_stops_the_import_and_changes_nothing(two):
    root, packed = two
    db = record(root, *SEARCHED)
    with pytest.raises(PermissionError):
        import_recall_archive(root, packed, mode="merge")
    assert [p.name for p in project_data_dir(root).iterdir() if p.name.startswith("index")] == ["index"]
    db.close()
    assert history(root)[1] == 3 and "know-local" in facts(root)
    import_recall_archive(root, packed, mode="merge")
    assert history(root)[1] == 3, "closed, the same import goes through"


def test_a_search_history_that_does_not_open_is_not_left_open(tmp_path, monkeypatch):
    (tmp_path / "access.db").write_bytes(b"damaged!" * 512)
    opened, connect = [], sqlite3.connect
    monkeypatch.setattr(storage.sqlite3, "connect", lambda *a, **kw: opened.append(connect(*a, **kw)) or opened[-1])
    with pytest.raises(sqlite3.DatabaseError):
        storage._access_conn(tmp_path / "recall.db")
    assert len(opened) == 1
    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        opened[0].execute("SELECT 1")


@pytest.mark.parametrize("where", ("the first page", "a page further in"))
def test_a_search_history_that_cannot_be_read_does_not_stop_the_import_and_is_kept(two, tmp_path, where):
    root, packed = two
    index, aside = project_index_dir(root), tmp_path / "aside"
    db = record(root, *SEARCHED)
    db._access_db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    db.record_access([{"item_type": "chunk", "item_id": "sess-local:t0"}], context="search")
    # The last search does not write to this table's page, so the -wal has no good copy of it
    table = db._access_db.execute("SELECT rootpage FROM sqlite_master WHERE name = 'access_log_archive'").fetchone()[0]
    page = 0 if where == "the first page" else table - 1
    aside.mkdir()
    for name in ("access.db", "access.db-wal"):
        shutil.copy(index / name, aside / name)
    db.close()
    healthy = (aside / "access.db").read_bytes()
    damaged = healthy[:page * 4096] + b"damaged!" * 512 + healthy[(page + 1) * 4096:]
    rows = (aside / "access.db-wal").read_bytes()  # the last rows, which are only here
    (index / "access.db").write_bytes(damaged)
    (index / "access.db-wal").write_bytes(rows)
    notes = import_notes(import_recall_archive(root, packed, mode="merge"))
    both(root)
    assert [n for n in notes if "could not be read" in n], notes
    record(root, SEARCHED[0]).close()
    assert history(root)[1] == 1, "a new history, and no damaged one in its place"
    kept = earlier(root)[0]
    if where == "the first page":
        assert pages(damaged, rows) != pages(damaged, b""), "the case: rows that are only in the -wal"
        left = kept / "access.db-wal"
        assert pages((kept / "access.db").read_bytes(), left.read_bytes() if left.exists() else b"") == pages(damaged, rows)
    else:
        with contextlib.closing(sqlite3.connect(kept / "access.db")) as conn:
            assert conn.execute("SELECT COUNT(*) FROM access_log").fetchone()[0] == 4, "the last search is there too"


def test_a_disk_that_fills_up_during_the_history_stops_the_import_and_changes_nothing(two, monkeypatch):
    root, packed = two
    record(root, *SEARCHED).close()

    def full(path, *args, **kwargs):
        if "index.incoming-" in str(path):
            raise sqlite3.OperationalError("database or disk is full")
        return sqlite3.connect(path, *args, **kwargs)

    monkeypatch.setattr(archive, "sqlite3", SimpleNamespace(connect=full, DatabaseError=sqlite3.DatabaseError,
                                                            OperationalError=sqlite3.OperationalError))
    with pytest.raises(sqlite3.OperationalError, match="disk is full"):
        import_recall_archive(root, packed, mode="merge")
    monkeypatch.undo()
    assert [p.name for p in project_data_dir(root).iterdir() if p.name.startswith("index")] == ["index"]
    assert facts(root) == ["know-local"] and history(root)[1] == 3


def test_a_session_that_is_only_in_the_pack_is_still_in_it(two, tmp_path):
    root, packed = two
    loose = tmp_path / "loose"
    loose.mkdir()
    (loose / "sess-packed.jsonl").write_text('{"words": "only in the pack"}\n')
    seal_closed_sessions(loose, project_index_dir(root))
    import_recall_archive(root, packed, mode="merge")
    index = project_index_dir(root)
    assert verify_pack(index).ok == ["sess-packed"] and verify_pack(index).all_ok
    row = session_pack_row(index, "sess-packed")
    data = pack_path(index).read_bytes()[row["pack_offset"]:][:row["compressed_length"]]
    assert gzip.decompress(data) == (loose / "sess-packed.jsonl").read_bytes()


def test_every_merge_keeps_its_earlier_index_and_nothing_later_removes_it(two, tmp_path):
    root, packed = two
    import_recall_archive(root, packed, mode="merge")
    first, = earlier(root)
    record(root, SEARCHED[0]).close()
    import_recall_archive(root, packed, mode="merge")
    assert len(earlier(root)) == 2 and first in earlier(root)
    stopped(root, packed, "the store has no database")
    repair_stopped_merge(project_data_dir(root))
    built(root, tmp_path / "home")
    assert first in earlier(root) and len(earlier(root)) == 2
    assert history(root)[1] == 1


def test_the_import_says_where_the_earlier_index_is_and_what_it_left_in_the_archive(two, tmp_path):
    root, packed = two
    record(root, SEARCHED[0]).close()
    summary = import_recall_archive(root, packed, mode="merge")
    kept, = earlier(root)
    assert summary["kept_index"] == str(kept)
    assert summary["kept_index_bytes"] == sum(p.stat().st_size for p in kept.rglob("*") if p.is_file()) > 0
    said = " ".join(import_notes(summary))
    assert str(kept) in said and "`synapt recall redact` does not change it" in said and "of the archive" not in said

    assert "Restart your agent" in said and "Do not work in recall while an import runs" in said

    other = seeded(tmp_path / "searched", "searched")
    record(other, ("chunk", "sess-searched:t0")).close()
    with_history, _ = export_recall_archive(other, tmp_path / "searched.synapt-archive")
    assert "of the archive were not merged in" in " ".join(import_notes(import_recall_archive(root, with_history, mode="merge")))
    assert history(root)[0] == [("chunk", "sess-local:t0", 1)]

    fresh = tmp_path / "fresh"
    fresh.mkdir()
    summary = import_recall_archive(fresh, packed, mode="merge")
    assert summary["kept_index"] is None and import_notes(summary) == [] and not earlier(fresh)

    empty = tmp_path / "empty"
    (empty / ".synapt" / "recall" / "index" / "pack").mkdir(parents=True)
    assert import_recall_archive(empty, packed, mode="merge")["kept_index"] is None and not earlier(empty)


def test_a_replace_says_how_large_the_earlier_store_is(two):
    root, packed = two
    summary = import_recall_archive(root, packed, mode="replace")
    size = sum(p.stat().st_size for p in archive.Path(summary["kept_store"]).rglob("*") if p.is_file())
    assert summary["kept_bytes"] == size > 0


@pytest.mark.skipif(os.name == "nt", reason="Windows has no such file modes")
def test_a_search_history_only_its_owner_may_read_stays_so(two):
    root, packed = two
    record(root, SEARCHED[0]).close()
    (project_index_dir(root) / "access.db").chmod(0o600)
    import_recall_archive(root, packed, mode="merge")
    assert (project_index_dir(root) / "access.db").stat().st_mode & 0o777 == 0o600


def test_the_archive_says_nothing_of_packs_it_does_not_have_and_names_those_it_has(two, tmp_path):
    root, _ = two
    other = seeded(tmp_path / "with-pack", "with-pack")
    loose = tmp_path / "loose"
    loose.mkdir()
    (loose / "sess-packed.jsonl").write_text("{}\n")
    seal_closed_sessions(loose, project_index_dir(other))
    archive_file, _ = export_recall_archive(other, tmp_path / "with-pack.synapt-archive")
    assert "of the archive were not merged in" in " ".join(import_notes(import_recall_archive(root, archive_file, mode="merge")))


def test_an_export_does_not_pack_the_earlier_index(two, tmp_path):
    root, packed = two
    import_recall_archive(root, packed, mode="merge")
    assert earlier(root)
    again, _ = export_recall_archive(root, tmp_path / "again.synapt-archive")
    with tarfile.open(again) as tar:
        assert not [n for n in tar.getnames() if "before-import" in n]


@pytest.mark.parametrize("moment", MOMENTS)
def test_after_a_stop_and_one_more_import_the_earlier_index_is_still_there(two, moment):
    root, packed = two
    (project_index_dir(root) / "a-file-nobody-named.txt").write_text(MARK)
    record(root, *SEARCHED).close()
    stopped(root, packed, moment)
    import_recall_archive(root, packed, mode="merge")
    both(root)
    assert history(root)[1] == 3
    assert "a-file-nobody-named.txt" in set().union(*(marked(p) for p in earlier(root)))


@pytest.mark.parametrize("index_there", (True, False))
def test_an_earlier_index_that_an_older_recall_left_alone_is_not_removed(two, index_there):
    root, packed = two
    store = project_data_dir(root)
    left = store / "index.before-merge-1"
    left.mkdir()
    (left / "mine.txt").write_text(MARK)
    if not index_there:
        shutil.rmtree(store / "index")
    import_recall_archive(root, packed, mode="merge")
    assert (left / "mine.txt").read_text() == MARK


def test_a_store_with_only_an_earlier_index_holds_data(two, tmp_path):
    root, packed = two
    store = tmp_path / "bare" / ".synapt" / "recall"
    import_recall_archive(root, packed, mode="merge")
    store.mkdir(parents=True)
    earlier(root)[0].rename(store / earlier(root)[0].name)
    with pytest.raises(ValueError, match="already holds data"):
        import_recall_archive(tmp_path / "bare", packed)
    assert earlier(tmp_path / "bare")


def test_an_open_contradiction_keeps_its_dates_and_its_candidate(two):
    root, packed = two
    db = RecallDB(project_index_dir(root) / "recall.db")
    db.add_pending_contradiction("know-local", "newer", valid_from="2026-01-01", valid_until="2026-02-01", new_node_id="know-new")
    db.close()
    import_recall_archive(root, packed, mode="merge")
    item, = _load_index_state(project_index_dir(root), with_text=False)[3]
    assert (item["valid_from"], item["valid_until"], item["new_node_id"]) == ("2026-01-01", "2026-02-01", "know-new")


@pytest.mark.parametrize("side", ("this computer", "the archive"))
def test_the_same_contradiction_on_both_sides_keeps_what_either_knows_and_the_local_one_wins(two, tmp_path, side):
    root, _ = two
    other = seeded(tmp_path / "twin", "twin")
    full = {"valid_from": "2026-01-01", "valid_until": "2026-02-01", "new_node_id": "know-new"}
    rows = {root: full if side == "this computer" else {"valid_from": "2026-01-05"},
            other: full if side == "the archive" else {"valid_from": "2026-01-05"}}
    for store, fields in rows.items():
        db = RecallDB(project_index_dir(store) / "recall.db")
        db.add_pending_contradiction("know-local", "newer", **fields)
        db.close()
    twin, _ = export_recall_archive(other, tmp_path / "twin.synapt-archive")
    import_recall_archive(root, twin, mode="merge")
    item, = _load_index_state(project_index_dir(root), with_text=False)[3]
    assert item["valid_from"] == rows[root]["valid_from"]
    assert (item["valid_until"], item["new_node_id"]) == ("2026-02-01", "know-new")


def test_a_fact_that_only_the_archives_file_has_comes_along_and_its_index_wins_otherwise(two, tmp_path):
    root, _ = two
    other = seeded(tmp_path / "ahead", "ahead")
    here, = _load_index_state(project_index_dir(other), with_text=False)[2]
    (project_data_dir(other) / "knowledge.jsonl").write_text(json.dumps({**here, "content": "the file's own words"}) + "\n"
                    + json.dumps({**here, "id": "know-file-only", "content": "only in the file"}) + "\n", encoding="utf-8")
    ahead, _ = export_recall_archive(other, tmp_path / "ahead.synapt-archive")
    import_recall_archive(root, ahead, mode="merge")
    indexed = {n["id"]: n["content"] for n in _load_index_state(project_index_dir(root), with_text=False)[2]}
    assert indexed.keys() == {"know-local", "know-ahead", "know-file-only"}
    assert (indexed["know-file-only"], indexed["know-ahead"]) == ("only in the file", here["content"])
    written = map(json.loads, (project_data_dir(root) / "knowledge.jsonl").read_text(encoding="utf-8").splitlines())
    assert {n["id"]: n["content"] for n in written} == indexed


@pytest.mark.parametrize("side", ("this computer", "the archive"))
def test_a_store_in_several_files_merges_and_its_files_are_kept(two, tmp_path, side):
    root, packed = two
    record(root, *SEARCHED).close()
    split = root if side == "this computer" else tmp_path / "other"
    split_monolithic_db(project_index_dir(split), threshold=1)
    (project_index_dir(split) / "recall.db").unlink()  # the split leaves it; without it only the new files can be read
    files = {p.name for p in project_index_dir(root).glob("*.db")}
    if side == "the archive":
        packed, _ = export_recall_archive(split, tmp_path / "split.synapt-archive")
    import_recall_archive(root, packed, mode="merge")
    both(root)
    assert history(root)[1] == 3
    kept, = earlier(root)
    assert files <= {p.name for p in kept.glob("*.db")}

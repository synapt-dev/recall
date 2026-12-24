"""An archive takes its name only when it is whole, and an import refuses one that is not."""

import gzip
import os
import shutil
import sqlite3
import tarfile

import pytest

from synapt.recall import archive
from synapt.recall.archive import export_recall_archive, import_recall_archive
from synapt.recall.cli import _acquire_build_lock, _release_build_lock
from synapt.recall.core import TranscriptChunk, project_data_dir, project_index_dir, project_worktree_dir
from synapt.recall.generations import read_current_generation, rebuild_and_publish
from synapt.recall.sharded_db import ShardedRecallDB
from synapt.recall.storage import RecallDB

ZEROS = b'{"type":"progress"}\n' + bytes(4096)


@pytest.fixture
def project(tmp_path, monkeypatch):
    """A store with a database, a channel, two transcripts (the last file ends in zero bytes) and saved facts."""
    for name in ("SYNAPT_RECALL_ROOT", "GRIPSPACE_ROOT"):
        monkeypatch.delenv(name, raising=False)
    root = tmp_path / "source"
    root.mkdir()
    store = project_data_dir(root)
    project_index_dir(root).mkdir(parents=True)
    RecallDB(project_index_dir(root) / "recall.db").close()
    with_note(root, "first")
    (store / "channels").mkdir()
    (store / "channels" / "dev.jsonl").write_text('{"id":"m1"}\n')
    transcripts = project_worktree_dir(root) / "transcripts"
    transcripts.mkdir(parents=True)
    (transcripts / "a.jsonl").write_text('{"type":"progress"}\n')
    (transcripts / "b.jsonl").write_bytes(ZEROS)
    (store / "knowledge.jsonl").write_text("")
    return root


def database(root):
    return project_index_dir(root) / "recall.db"


def with_note(root, text):
    db = sqlite3.connect(database(root))
    db.execute("CREATE TABLE IF NOT EXISTS notes (text TEXT)")
    db.execute("INSERT INTO notes VALUES (?)", (text,))
    db.commit()
    db.close()


def notes(path):
    db = sqlite3.connect(path)
    try:
        assert db.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        return [r[0] for r in db.execute("SELECT text FROM notes ORDER BY rowid")]
    finally:
        db.close()


def names(path):
    with tarfile.open(path) as tf:
        return tf.getnames()


def leftovers(folder):
    return sorted(p.name for p in folder.iterdir() if p.name.startswith("."))


def in_use(root):
    """A connection that has written a note which is still only in the -wal."""
    db = sqlite3.connect(database(root))
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("PRAGMA wal_autocheckpoint=0")
    db.execute("INSERT INTO notes VALUES ('in the wal')")
    db.commit()
    return db


def killed_writer(root):
    """The store as a killed program leaves it: a -wal and a -shm, and nobody who has it open."""
    db = in_use(root)
    kept = {}
    for suffix in ("", "-wal", "-shm"):
        kept[suffix] = (database(root).parent / f"recall.db{suffix}").read_bytes()
    db.close()
    for suffix, data in kept.items():
        (database(root).parent / f"recall.db{suffix}").write_bytes(data)


def cut_after(whole, target, wanted):
    """*whole* as a failed export left it: a valid gzip that stops right after the file *wanted*."""
    with tarfile.open(whole) as tf:
        m = next(m for m in tf.getmembers() if m.name.endswith(wanted))
        end = m.offset_data + -(-m.size // 512) * 512
    target.write_bytes(gzip.compress(gzip.decompress(whole.read_bytes())[:end]))
    return target


def snapshot(folder):
    return {str(p.relative_to(folder)): p.read_bytes() for p in sorted(folder.rglob("*")) if p.is_file()}


def in_shards(root):
    """The store of *root* with its index split into shards, built twice, so that two generations lie on the disk."""
    index = project_index_dir(root)
    database(root).unlink()
    RecallDB(index / "index.db").close()
    turns = [TranscriptChunk(id=f"s:t{i}", session_id="s", timestamp="2026-12-01T10:00:00Z", turn_index=i,
                             user_text=f"question {i}", assistant_text=f"answer {i}") for i in range(3)]
    for _ in range(2):
        rebuild_and_publish(index, turns)
    return index, turns


def in_one_file(root, count=3):
    """*count* turns in the recall.db of *root*."""
    db = RecallDB(database(root))
    db.save_chunks([TranscriptChunk(id=f"o:t{i}", session_id="o", timestamp="2026-12-01T10:00:00Z", turn_index=i,
                                    user_text=f"question {i}", assistant_text=f"answer {i}") for i in range(count)])
    db.close()


def split_without_a_shard(root):
    in_one_file(root)
    RecallDB(project_index_dir(root) / "index.db").close()


def chunks_in(root):
    db = ShardedRecallDB.open(project_index_dir(root))
    try:
        return db.chunk_count()
    finally:
        db.close()


# --- export ---


def test_after_a_killed_writer_the_first_export_is_whole(project, tmp_path):
    killed_writer(project)
    out, _ = export_recall_archive(project, tmp_path / "out" / "a.synapt-archive")
    dest = tmp_path / "dest"
    dest.mkdir()
    import_recall_archive(dest, out)
    assert notes(database(dest)) == ["first", "in the wal"]
    assert len(list(project_data_dir(dest).glob("worktrees/*/transcripts/*.jsonl"))) == 2


def test_an_export_beside_an_open_writer_holds_what_it_wrote(project, tmp_path):
    writer = in_use(project)
    try:
        out, _ = export_recall_archive(project, tmp_path / "out" / "a.synapt-archive")
    finally:
        writer.close()
    with tarfile.open(out) as tf:
        (tmp_path / "packed.db").write_bytes(tf.extractfile("index/recall.db").read())
    assert notes(tmp_path / "packed.db") == ["first", "in the wal"]


def test_no_side_file_is_in_the_archive(project, tmp_path):
    store = project_data_dir(project)
    for name in ("index/build.lock", "index/recall.db.tmp", "channels/old.db-journal", "channels/channels.db.schema.lock",
                 "index/.data_001.db.copy-tmp-1"):
        (store / name).write_bytes(b"x")
    writer = in_use(project)
    try:
        out, _ = export_recall_archive(project, tmp_path / "out" / "a.synapt-archive")
    finally:
        writer.close()
    held = [n for n in names(out) if n.split("/")[0] in ("index", "channels")]
    assert held == ["channels/dev.jsonl", "index/recall.db"]


def test_a_failed_export_leaves_the_earlier_archive_and_nothing_else(project, tmp_path, monkeypatch):
    out = tmp_path / "out" / "a.synapt-archive"
    export_recall_archive(project, out)
    before = out.read_bytes()
    add = archive._tar_add_file

    def stop_at_transcripts(tf, path, arcname):
        assert out.read_bytes() == before
        if arcname.endswith("b.jsonl"):
            raise OSError("disk full")
        add(tf, path, arcname)

    monkeypatch.setattr(archive, "_tar_add_file", stop_at_transcripts)
    with pytest.raises(OSError, match="disk full"):
        export_recall_archive(project, out)
    assert out.read_bytes() == before
    assert leftovers(out.parent) == []


def test_until_it_is_whole_no_archive_has_the_final_name(project, tmp_path, monkeypatch):
    out = tmp_path / "out" / "a.synapt-archive"
    seen = []
    add = archive._tar_add_file
    monkeypatch.setattr(archive, "_tar_add_file", lambda tf, p, n: (seen.append(out.exists()), add(tf, p, n)))
    export_recall_archive(project, out)
    assert seen and not any(seen)
    assert out.exists() and leftovers(out.parent) == []


def test_a_damaged_database_is_named_and_no_archive_is_written(project, tmp_path):
    path = project_data_dir(project) / "channels" / "channels.db"
    shutil.copy(database(project), path)
    data = bytearray(path.read_bytes())
    data[4096:12288] = b"\xff" * 8192
    path.write_bytes(data)
    out = tmp_path / "out" / "a.synapt-archive"
    with pytest.raises(ValueError, match=r"channels\.db could not be copied whole"):
        export_recall_archive(project, out)
    assert not out.exists() and leftovers(out.parent) == []


def test_a_failed_export_leaves_the_wal_of_a_damaged_database(project, tmp_path):
    killed_writer(project)
    channels = project_data_dir(project) / "channels"
    for suffix in ("", "-wal", "-shm"):
        shutil.copy(database(project).parent / f"recall.db{suffix}", channels / f"channels.db{suffix}")
    data = bytearray((channels / "channels.db").read_bytes())
    data[16:4096] = b"\xff" * 4080
    (channels / "channels.db").write_bytes(data)
    wal = (channels / "channels.db-wal").read_bytes()
    with pytest.raises(ValueError, match=r"channels\.db could not be copied whole"):
        export_recall_archive(project, tmp_path / "out" / "a.synapt-archive")
    assert (channels / "channels.db-wal").read_bytes() == wal


def test_a_file_that_only_looks_like_a_database_is_kept_as_it_is(project, tmp_path):
    (project_data_dir(project) / "index" / "notes.db").write_bytes(b"not a database")
    out, _ = export_recall_archive(project, tmp_path / "out" / "a.synapt-archive")
    with tarfile.open(out) as tf:
        assert tf.extractfile("index/notes.db").read() == b"not a database"


@pytest.mark.skipif(os.name != "posix", reason="file modes")
@pytest.mark.parametrize("mode", [0o600, 0o640])
def test_a_private_archive_stays_private_when_it_is_replaced(project, tmp_path, monkeypatch, mode):
    out, _ = export_recall_archive(project, tmp_path / "out" / "a.synapt-archive")
    out.chmod(mode)
    seen, add, copymode = [], archive._tar_add_file, shutil.copymode

    def look():
        seen.extend(p.stat().st_mode & 0o777 for p in out.parent.glob(".*.part"))

    monkeypatch.setattr(archive, "_tar_add_file", lambda *a: (look(), add(*a)))
    monkeypatch.setattr(archive.shutil, "copymode", lambda *a: (look(), copymode(*a)))
    export_recall_archive(project, out)
    assert seen[0] == 0o600 and set(seen[1:]) == {mode}, "open to others while it was written"
    assert out.stat().st_mode & 0o777 == mode


def test_a_write_protected_archive_is_left_as_it_is(project, tmp_path):
    out, _ = export_recall_archive(project, tmp_path / "out" / "a.synapt-archive")
    before = out.read_bytes()
    out.chmod(0o400)
    try:
        with pytest.raises(ValueError, match="is write-protected. No archive was written"):
            export_recall_archive(project, out)
        assert out.read_bytes() == before and leftovers(out.parent) == []
    finally:
        out.chmod(0o600)


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="named pipes")
def test_a_pipe_is_not_replaced_by_an_archive(project, tmp_path):
    out = tmp_path / "pipe"
    os.mkfifo(out)
    with pytest.raises(ValueError, match="is not a file. No archive was written"):
        export_recall_archive(project, out)
    assert out.is_fifo()


def test_no_export_runs_beside_a_build(project, tmp_path, monkeypatch):
    monkeypatch.setattr(archive, "_EXPORT_WAIT_S", 0)
    out = tmp_path / "out" / "a.synapt-archive"
    lock = _acquire_build_lock(project_data_dir(project), timeout=0)
    try:
        with pytest.raises(RuntimeError, match="a build is using .* No archive was written"):
            export_recall_archive(project, out)
    finally:
        _release_build_lock(lock)
    assert not out.exists()
    export_recall_archive(project, out)
    lock = _acquire_build_lock(project_data_dir(project), timeout=0)
    assert lock is not None, "the export kept the lock"
    _release_build_lock(lock)


def test_what_a_build_wrote_while_the_export_waited_is_in_the_archive(project, tmp_path, monkeypatch):
    take = archive._take_build_lock

    def after_a_build(*args, **kwargs):
        (project_data_dir(project) / "channels" / "late.jsonl").write_text('{"id":"m2"}\n')
        return take(*args, **kwargs)

    monkeypatch.setattr(archive, "_take_build_lock", after_a_build)
    out, manifest = export_recall_archive(project, tmp_path / "out" / "a.synapt-archive")
    assert "channels/late.jsonl" in names(out) and manifest["channel_file_count"] == 2


def test_a_sharded_store_is_packed_with_the_generation_in_use_alone(project, tmp_path):
    index, _ = in_shards(project)
    assert len(list((index / "generations").iterdir())) == 2
    out, _ = export_recall_archive(project, tmp_path / "out" / "a.synapt-archive")
    held = {n.split("/")[2] for n in names(out) if n.startswith("index/generations/")}
    assert held == {read_current_generation(index)}
    dest = tmp_path / "dest"
    dest.mkdir()
    import_recall_archive(dest, out)
    assert chunks_in(dest) == 3


@pytest.mark.parametrize("flat", ["with flat copies", "without"])
@pytest.mark.parametrize("current", ["20260101T000000Z-gone", ""])
def test_an_index_whose_generation_is_gone_is_not_exported_as_an_empty_one(project, tmp_path, current, flat):
    index, turns = in_shards(project)
    (index / "CURRENT").write_text(current)
    if flat == "without":
        for path in index.glob("data_*.db*"):
            path.unlink()
    out = tmp_path / "out" / "a.synapt-archive"
    if flat == "with flat copies" and not current:  # what a reader falls back to
        assert export_recall_archive(project, out)[1]["chunk_count"] == 3
        return
    with pytest.raises(ValueError, match="names shards that are not there. No archive was written"):
        export_recall_archive(project, out)
    assert not out.exists() and leftovers(out.parent) == []
    rebuild_and_publish(index, turns)
    assert export_recall_archive(project, out)[1]["chunk_count"] == 3


def test_an_index_in_one_file_is_exported_beside_an_old_pointer(project, tmp_path):
    (project_index_dir(project) / "CURRENT").write_text("20260101T000000Z-gone")
    export_recall_archive(project, tmp_path / "out" / "a.synapt-archive")


def test_a_split_index_that_has_no_shard_yet_is_exported(project, tmp_path):
    database(project).unlink()
    RecallDB(project_index_dir(project) / "index.db").close()
    export_recall_archive(project, tmp_path / "out" / "a.synapt-archive")


def test_a_split_index_whose_turns_are_still_in_the_one_file_is_taken(project, tmp_path):
    index = project_index_dir(project)
    db = RecallDB(database(project))
    db.save_chunks([TranscriptChunk(id="s:t0", session_id="s", timestamp="2026-12-01T10:00:00Z", turn_index=0,
                                    user_text="question", assistant_text="answer")])
    RecallDB(index / "index.db").close()
    out, manifest = export_recall_archive(project, tmp_path / "out" / "a.synapt-archive")
    db.close()
    assert manifest["shard_count"] == 1, "the export counts recall.db as a shard"
    dest = tmp_path / "dest"
    dest.mkdir()
    import_recall_archive(dest, out)
    db = RecallDB(database(dest))
    assert db.chunk_count() == 1
    db.close()


# --- import ---


@pytest.mark.parametrize("fill", [in_one_file, in_shards, split_without_a_shard])
def test_the_first_look_at_an_imported_store_may_be_read_only(project, tmp_path, fill):
    """`synapt resume` looks this way. A database in WAL mode without its side files refuses it."""
    fill(project)
    out, _ = export_recall_archive(project, tmp_path / "out" / "a.synapt-archive")
    dest = tmp_path / "dest"
    dest.mkdir()
    import_recall_archive(dest, out)
    for path in project_index_dir(dest).rglob("*.db"):
        # Some systems open such a file all the same, so ask the file: 1 is a rollback journal, 2 is WAL.
        assert path.read_bytes()[18:20] == b"\x01\x01", f"{path.name} is still in WAL mode"
    db = ShardedRecallDB.open_readonly(project_index_dir(dest))
    assert db.chunk_count() == 3
    db.close()


@pytest.mark.parametrize("left_behind", [None, 1, 2])
def test_an_archive_without_the_shards_it_names_is_refused(project, tmp_path, monkeypatch, left_behind):
    """What an export wrote when a build published between the listing and the packing.

    A split leaves the earlier recall.db behind; it does not stand for a lost shard.
    """
    index, turns = in_shards(project)
    if left_behind:
        in_one_file(project, left_behind)
    listed = archive._iter_export_paths

    def then_a_build(*args, **kwargs):
        members = listed(*args, **kwargs)
        rebuild_and_publish(index, turns)
        return members

    monkeypatch.setattr(archive, "_iter_export_paths", then_a_build)
    out, _ = export_recall_archive(project, tmp_path / "out" / "a.synapt-archive")
    dest = tmp_path / "dest"
    dest.mkdir()
    with pytest.raises(ValueError, match="names 1 index shards and holds 0"):
        import_recall_archive(dest, out)
    assert snapshot(dest) == {}


@pytest.mark.parametrize("last", ["manifest.json", "recall.db", "a.jsonl", "b.jsonl"])
@pytest.mark.parametrize("mode", [None, "replace", "merge"])
def test_an_archive_cut_between_two_files_is_refused(project, tmp_path, mode, last):
    whole, _ = export_recall_archive(project, tmp_path / "out" / "a.synapt-archive")
    cut = cut_after(whole, tmp_path / "cut.synapt-archive", last)
    dest = tmp_path / "dest"
    dest.mkdir()
    if mode:
        import_recall_archive(dest, whole)
    before = snapshot(dest)
    with pytest.raises(ValueError, match="cut off"):
        import_recall_archive(dest, cut, mode=mode)
    assert snapshot(dest) == before


@pytest.mark.parametrize("cut", ["inside a file", "half a gzip"])
def test_other_cuts_are_refused(project, tmp_path, cut):
    whole, _ = export_recall_archive(project, tmp_path / "out" / "a.synapt-archive")
    data = whole.read_bytes()
    bad = tmp_path / "bad.synapt-archive"
    if cut == "half a gzip":
        bad.write_bytes(data[: len(data) // 2])
    else:
        with tarfile.open(whole) as tf:
            m = tf.getmember("index/recall.db")
        bad.write_bytes(gzip.compress(gzip.decompress(data)[: m.offset_data + 700]))
    dest = tmp_path / "dest"
    dest.mkdir()
    with pytest.raises((tarfile.ReadError, EOFError)):
        import_recall_archive(dest, bad)
    assert snapshot(dest) == {}


def test_a_whole_archive_is_taken_with_every_file(project, tmp_path):
    whole, _ = export_recall_archive(project, tmp_path / "out" / "a.synapt-archive")
    dest = tmp_path / "dest"
    dest.mkdir()
    summary = import_recall_archive(dest, whole)
    assert summary["transcript_count"] == 2
    held = [p.read_bytes() for p in project_data_dir(dest).glob("worktrees/*/transcripts/b.jsonl")]
    assert held == [ZEROS]

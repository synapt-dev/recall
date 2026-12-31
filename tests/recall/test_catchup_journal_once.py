"""Session-start catch-up reads each un-journaled transcript once a pass, not once a folder.

``cmd_catchup`` used to copy and journal folder by folder, and every journal run went over
that folder and the WHOLE archive. A session with nothing worth an entry is never remembered,
so with D transcript folders each such file was read whole D times at every session start.
Now every folder is copied first and the journal runs once over one merged list; what is
recorded stays the same.

The witnesses drive the REAL ``cmd_catchup --no-build`` over real transcript folders (one
project under several Claude Code roots), so folder discovery, the copy budget and the journal
store are the ones a session start uses.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from synapt.recall import archive
from synapt.recall import cli
from synapt.recall import journal
from synapt.recall.archive import archive_transcripts
from synapt.recall.config import clear_config_cache
from synapt.recall.core import project_archive_dir, project_slug, project_transcript_dirs
from synapt.recall.transcript_copy import CopyBudget
from synapt.starting import own_python


@pytest.fixture
def project(tmp_path, monkeypatch, owned_recall_root):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.delenv("CLAUDE_CONFIG_DIR", raising=False)
    clear_config_cache()
    root = tmp_path / "project"
    root.mkdir()
    monkeypatch.chdir(root)
    yield root.resolve()
    clear_config_cache()


def _folders(project: Path, tmp_path: Path, monkeypatch, count: int) -> list[Path]:
    """*count* transcript folders of *project*, one under each of *count* Claude Code roots."""
    roots = [tmp_path / f"claude{i}" for i in range(count)]
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", ",".join(str(r) for r in roots))
    folders = [r / "projects" / project_slug(project) for r in roots]
    for folder in folders:
        folder.mkdir(parents=True)
    return folders


def _session(folder: Path, name: str, session_id: str, edits: tuple[str, ...] = ()) -> Path:
    """A transcript; it is worth a journal entry only when it edits a file."""
    lines = [{"type": "progress", "sessionId": session_id},
             {"type": "user", "message": {"content": "look around"}}]
    for edit in edits:
        lines.append({"type": "assistant", "message": {"content": [
            {"type": "tool_use", "name": "Edit", "input": {"file_path": edit}}]}})
    path = folder / f"{name}.jsonl"
    path.write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")
    return path


def _catchup() -> None:
    cli.cmd_catchup(argparse.Namespace(no_build=True))


def _journaled() -> list[tuple[str, list[str]]]:
    """(session id, files modified) of each entry, in file order; files are named from the project."""
    path = journal._journal_path()
    return [(e.session_id, sorted(e.files_modified))
            for e in (journal._read_all_entries(path) if path.exists() else [])]


@pytest.fixture
def whole_reads(monkeypatch):
    """How often each transcript name was handed to auto_extract_entry, which reads it whole."""
    reads: collections.Counter[str] = collections.Counter()
    real = journal.auto_extract_entry

    def counting(transcript_path, *a, **k):
        reads[Path(transcript_path).name] += 1
        return real(transcript_path, *a, **k)

    monkeypatch.setattr(journal, "auto_extract_entry", counting)
    return reads


def test_each_unjournaled_file_is_read_whole_once_a_pass(project, tmp_path, monkeypatch, whole_reads):
    """Four folders, thirty sessions with nothing to record, the real copy budget: one whole read
    of each file a pass. Folder by folder it was four on every pass after the first."""
    folders = _folders(project, tmp_path, monkeypatch, 4)
    names = []
    for i in range(30):
        names.append(_session(folders[i % 4], f"s{i:02d}", f"sid-{i:02d}").name)
    assert project_transcript_dirs(project) == folders

    for n in range(2):  # the first pass fills the archive; the second is every session start after
        whole_reads.clear()
        _catchup()
        # The second pass reads none: the catch-up remembers what gave nothing.
        assert dict(whole_reads) == ({name: 1 for name in names} if n == 0 else {})
    assert _journaled() == []


def test_journal_lines_are_those_of_a_run_per_folder(project, tmp_path, monkeypatch):
    """A mixed project: what is written, and in which order, is what the run per folder wrote.

    Names are visited in the order a run per folder first saw them (z-name of the first folder
    before a-name of the second), not in one sort over all names."""
    folders = _folders(project, tmp_path, monkeypatch, 3)
    edit = lambda n: str(project / f"{n}.py")
    _session(folders[0], "z-first", "sid-z", (edit("z"),))
    _session(folders[0], "quiet-1", "sid-q1")
    _session(folders[1], "a-second", "sid-a", (edit("a"),))
    _session(folders[1], "quiet-2", "sid-q2")
    # Archived earlier, its source gone since: journaled from the archive.
    gone = _session(folders[2], "b-gone", "sid-b", (edit("b"),))
    archive_transcripts(project, folders[2])
    gone.unlink()
    _session(folders[2], "m-third", "sid-m", (edit("m1"), edit("m2")))
    _session(folders[2], "done-before", "sid-done", (edit("d"),))
    journal.append_entry(journal.JournalEntry(timestamp="2026-01-01T00:00:00+00:00",
                                              session_id="sid-done", focus="earlier"),
                         journal._journal_path())

    _catchup()

    assert _journaled() == [
        ("sid-done", []),
        ("sid-b", ["b.py"]),
        ("sid-z", ["z.py"]),
        ("sid-a", ["a.py"]),
        ("sid-m", ["m1.py", "m2.py"]),
    ]


def test_the_archive_wins_over_a_source(project, tmp_path, monkeypatch):
    """A source cut after /clear does not replace its fuller copy: the copy is journaled."""
    folders = _folders(project, tmp_path, monkeypatch, 2)
    _session(folders[0], "cut", "sid-cut", (str(project / "kept.py"),))
    archive_transcripts(project, folders[0])
    _session(folders[0], "cut", "sid-cut")  # cut: shorter, so the copy keeps the edit
    _session(folders[1], "other", "sid-other")

    _catchup()

    assert _journaled() == [("sid-cut", ["kept.py"])]


def test_the_first_folder_wins_for_a_name_the_budget_left_uncopied(project, tmp_path, monkeypatch):
    """One name in two folders, copied from neither: the first folder's file is journaled."""
    folders = _folders(project, tmp_path, monkeypatch, 2)
    _session(folders[0], "twice", "sid-twice", (str(project / "first.py"),))
    _session(folders[1], "twice", "sid-twice", (str(project / "second.py"),))
    newest = _session(folders[0], "newest", "sid-newest")
    os.utime(newest, (2_000_000_000, 2_000_000_000))  # the budget's one file goes to it
    monkeypatch.setattr(cli, "CopyBudget", lambda: CopyBudget(0.0))

    _catchup()

    assert not (project_archive_dir(project) / "twice.jsonl").exists()
    assert _journaled() == [("sid-twice", ["first.py"])]


def test_a_failing_copy_still_journals_the_folders_before_it(project, tmp_path, monkeypatch):
    """A folder whose copy raises: the error goes on as before, and the folders copied before
    it are journaled, as they were when each folder journaled itself."""
    folders = _folders(project, tmp_path, monkeypatch, 3)
    _session(folders[0], "before", "sid-before", (str(project / "before.py"),))
    _session(folders[1], "fine", "sid-fine")
    try:  # listed, and gone when the copy opens it
        (folders[1] / "vanished.jsonl").symlink_to(tmp_path / "nowhere.jsonl")
    except OSError:
        pytest.skip("this system does not let the test make a symlink")
    _session(folders[2], "after", "sid-after")

    with pytest.raises(FileNotFoundError):
        _catchup()

    assert ("sid-before", ["before.py"]) in _journaled()


def _ctrl_c_at(monkeypatch, folder: Path) -> None:
    """The copy of *folder* raises KeyboardInterrupt, as Ctrl-C there would; the others copy."""
    real = archive.archive_transcripts

    def copy(project, transcript_dir, *a, **k):
        if transcript_dir == folder:
            raise KeyboardInterrupt
        return real(project, transcript_dir, *a, **k)

    monkeypatch.setattr(archive, "archive_transcripts", copy)


def test_ctrl_c_in_a_later_copy_goes_through_with_nothing_read_after_it(
        project, tmp_path, monkeypatch, whole_reads):
    """Ctrl-C while the third folder is copied, in the command session start spawns: it goes
    through at once, and neither the journal nor any transcript is read after it."""
    folders = _folders(project, tmp_path, monkeypatch, 3)
    for i, folder in enumerate(folders):
        _session(folder, f"s{i}", f"sid-{i}", (str(project / f"f{i}.py"),))
    spawned = []
    monkeypatch.setattr(subprocess, "Popen", lambda argv, **k: spawned.append(argv))
    assert cli._spawn_session_start_catchup(project)
    start = own_python("synapt.recall.cli")
    assert spawned[0][:len(start)] == start
    monkeypatch.setattr(sys, "argv", spawned[0][len(start) - 1:])
    _ctrl_c_at(monkeypatch, folders[2])
    opened = []
    real_ids = journal._read_all_session_ids
    monkeypatch.setattr(journal, "_read_all_session_ids", lambda *a, **k: opened.append(a) or real_ids(*a, **k))

    with pytest.raises(KeyboardInterrupt):
        cli.main()

    archived = sorted(f.name for f in project_archive_dir(project).glob("*.jsonl"))
    assert archived == ["s0.jsonl", "s1.jsonl"]  # the two folders before it were copied
    assert opened == []
    assert dict(whole_reads) == {}
    assert _journaled() == []


def test_the_next_start_journals_what_a_stopped_one_copied(project, tmp_path, monkeypatch):
    """Stopped by Ctrl-C after two folders were copied, the next start journals them, even
    once their sources are gone and only the copies hold them."""
    folders = _folders(project, tmp_path, monkeypatch, 3)
    for i, folder in enumerate(folders):
        _session(folder, f"s{i}", f"sid-{i}", (str(project / f"f{i}.py"),))
    with monkeypatch.context() as stopped:
        _ctrl_c_at(stopped, folders[2])
        with pytest.raises(KeyboardInterrupt):
            _catchup()
    assert _journaled() == []
    (folders[0] / "s0.jsonl").unlink()
    (folders[1] / "s1.jsonl").unlink()

    _catchup()

    assert _journaled() == [("sid-0", ["f0.py"]), ("sid-1", ["f1.py"]), ("sid-2", ["f2.py"])]


def test_no_transcript_folder_reads_no_journal(project, monkeypatch):
    """No transcript folder at all: the journal is not even opened."""
    monkeypatch.setattr(cli, "project_transcript_dirs", lambda project: [])
    opened = []
    monkeypatch.setattr(journal, "_read_all_session_ids", lambda *a, **k: opened.append(a) or set())

    _catchup()

    assert opened == []


def test_no_folder_given_reads_no_journal(project, monkeypatch):
    """Called with no folder, the catch-up does not open the journal either."""
    opened = []
    monkeypatch.setattr(journal, "_read_all_session_ids", lambda *a, **k: opened.append(a) or set())

    cli._catchup_archive_and_journal(project)

    assert opened == []

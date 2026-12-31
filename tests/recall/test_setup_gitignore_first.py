"""`synapt init` keeps .synapt/ out of git before a transcript lies there, and never loses a line of the user's .gitignore."""

from __future__ import annotations

import argparse
import builtins
import errno
import os
import subprocess
import sys
from unittest.mock import patch

import pytest

from synapt.recall import cli, core, server


class _Stopped(BaseException):
    """A kill in the middle: nothing in setup catches it."""


def _init(project, tmp_path, build) -> None:
    transcripts = tmp_path / "transcripts"
    transcripts.mkdir(exist_ok=True)
    (transcripts / "one.jsonl").write_text("{}\n")
    with patch("synapt.recall.cli.Path.cwd", return_value=project), \
         patch.dict("os.environ", {"CODEX_HOME": str(tmp_path / "codex")}), \
         patch.object(cli, "project_transcript_dir", return_value=transcripts), \
         patch.object(cli, "_archive_and_build", build):
        cli.cmd_setup(argparse.Namespace(no_embeddings=True, no_hook=False, global_scope=False, sync=None))


@pytest.fixture
def project(tmp_path):
    p = tmp_path / "project"
    p.mkdir()
    return p


def test_a_stop_in_the_first_build_leaves_the_store_ignored(project, tmp_path):
    def build(*args, **kwargs):
        raise _Stopped

    with pytest.raises(_Stopped):
        _init(project, tmp_path, build)
    assert (project / ".gitignore").read_text() == ".synapt/\n"


def test_nothing_is_in_the_store_before_it_is_ignored(project, tmp_path):
    seen = []
    with patch.object(cli, "_ensure_gitignore", lambda p, store: seen.append((p / ".synapt").exists()) or ""):
        _init(project, tmp_path, lambda *a, **k: None)
    assert seen == [False]


def test_the_mcp_tool_does_it_first_too(project, monkeypatch):
    monkeypatch.chdir(project)

    def build(*args, **kwargs):
        raise RuntimeError("stopped")

    with patch.object(cli, "_archive_and_build", build):
        assert "Setup failed" in server.recall_setup()
    assert (project / ".gitignore").read_text() == ".synapt/\n"


def test_a_failed_write_keeps_the_users_lines(project, monkeypatch):
    path = project / ".gitignore"
    path.write_bytes(b"node_modules/\n.env\n")
    real = builtins.open

    def full_disk(file, mode="r", *args, **kwargs):
        f = real(file, mode, *args, **kwargs)
        if "r" in mode:
            return f
        f.close()  # opened, as a stop just before the write leaves it
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(builtins, "open", full_disk)
    why = cli._add_to_gitignore(project)
    monkeypatch.undo()
    assert "No space left on device" in why and ".gitignore" in why
    assert path.read_bytes() == b"node_modules/\n.env\n"


def test_a_stop_while_an_old_entry_is_renamed_keeps_the_users_lines(project, monkeypatch):
    path = project / ".gitignore"
    path.write_bytes(b".env\n.synapse/\n")

    def stop(*args):
        raise _Stopped

    monkeypatch.setattr(cli.os, "replace", stop)
    with pytest.raises(_Stopped):
        cli._add_to_gitignore(project)
    monkeypatch.undo()
    assert path.read_bytes() == b".env\n.synapse/\n"
    assert os.listdir(project) == [".gitignore"], "no second file is left behind"


@pytest.mark.parametrize(("before", "after"), [
    (b"caf\xe9/\n", b"caf\xe9/\n.synapt/\n"),
    (b"a\r\nb\r\n", b"a\r\nb\r\n.synapt/\r\n"),
    (b"a\r\nb", b"a\r\nb\r\n.synapt/\r\n"),
    (b"a", b"a\n.synapt/\n"),
    (b"", b".synapt/\n"),
    (b"a\r\n.synapse/\r\ncaf\xe9\r\n", b"a\r\n.synapt/\r\ncaf\xe9\r\n"),
    (b"a\n.synapse-recall/", b"a\n.synapt/"),
    (b"a\r\n.synapt/\r\n", b"a\r\n.synapt/\r\n"),
], ids=["latin1", "windows", "windows_no_end", "no_end", "empty", "old_name", "old_name_no_end", "there"])
def test_the_bytes_of_the_file_stay(project, before, after):
    path = project / ".gitignore"
    path.write_bytes(before)
    for _ in range(2):
        assert cli._add_to_gitignore(project) == ""
        assert path.read_bytes() == after


@pytest.mark.skipif(sys.platform == "win32", reason="modes are POSIX here")
@pytest.mark.parametrize("before", [b"a\n", b".synapse/\n"], ids=["added", "renamed"])
def test_the_mode_of_the_file_stays(project, before):
    path = project / ".gitignore"
    path.write_bytes(before)
    path.chmod(0o640)
    assert cli._add_to_gitignore(project) == ""
    assert b".synapt/\n" in path.read_bytes()
    assert path.stat().st_mode & 0o777 == 0o640


def _git(folder, *args):
    who = ["-c", "user.name=t", "-c", "user.email=t@example.invalid"]
    return subprocess.run(["git", *who, *args], cwd=folder, capture_output=True, text=True)


def _untracked(folder):
    return [line for line in _git(folder, "status", "--porcelain", "-uall").stdout.splitlines() if ".synapt" in line]


def _fill(project):
    """A build that leaves something in the store of *project*."""
    index = core.project_index_dir(project)

    def build(*args, **kwargs):
        index.mkdir(parents=True, exist_ok=True)
        (index / "recall.db").write_text("talk")
    return build


@pytest.fixture
def repo(project):
    _git(project, "init")
    return project


def test_git_sees_nothing_of_the_store(repo, tmp_path, capsys):
    _init(repo, tmp_path, _fill(repo))
    assert _untracked(repo) == []
    assert (core.project_index_dir(repo) / "recall.db").exists()
    assert "NOT ignored" not in capsys.readouterr().err


@pytest.mark.skipif(sys.platform == "win32", reason="making a link needs a right on Windows")
@pytest.mark.parametrize("before", [b"a\n", b".synapse/\n", b".synapt/\n", None])
def test_a_linked_gitignore_is_left_alone_and_the_store_is_ignored(repo, tmp_path, capsys, before):
    """Git does not read a .gitignore that is a link."""
    real = tmp_path / "dotfiles"
    if before is not None:
        real.write_bytes(before)
    (repo / ".gitignore").symlink_to(real)
    _init(repo, tmp_path, _fill(repo))
    assert _untracked(repo) == []
    assert (real.read_bytes() if real.exists() else None) == before
    assert "NOT ignored" not in capsys.readouterr().err


def test_from_a_linked_worktree_the_store_in_the_main_checkout_is_ignored(repo, tmp_path):
    (repo / "a.txt").write_text("a")
    _git(repo, "add", "a.txt")
    _git(repo, "commit", "-m", "a")
    side = tmp_path / "side"
    _git(repo, "worktree", "add", str(side))
    assert core.project_data_dir(side).resolve() == (repo / ".synapt" / "recall").resolve()
    _init(side, tmp_path, _fill(side))
    assert (repo / ".synapt" / "recall" / "index" / "recall.db").exists()
    assert _untracked(repo) == [] and _untracked(side) == []


def test_a_gitignore_that_somebody_keeps_in_the_store_stays_and_what_it_lets_in_is_said(repo, tmp_path, capsys):
    (repo / ".synapt").mkdir()
    (repo / ".synapt" / ".gitignore").write_text("*.db-wal\n")
    (repo / ".gitignore").write_text(".synapt/\n!.synapt/\n")
    built = []
    _init(repo, tmp_path, lambda *a, **k: built.append(1))
    err = capsys.readouterr().err
    assert "NOT ignored by git" in err and "a rule of yours takes it in" in err and ".git/info/exclude" in err
    assert (repo / ".synapt" / ".gitignore").read_text() == "*.db-wal\n"
    assert built == [1]


def _neither_can_be_written(project):
    (project / ".gitignore").mkdir()
    (project / ".synapt" / ".gitignore").mkdir(parents=True)


def test_when_neither_file_can_be_written_it_is_said_and_setup_goes_on(repo, tmp_path, capsys):
    _neither_can_be_written(repo)
    built = []
    _init(repo, tmp_path, lambda *a, **k: built.append(1))
    err = capsys.readouterr().err
    assert "NOT ignored by git" in err and err.count("could not write") == 2
    assert built == [1]
    (repo / ".git" / "info").mkdir(exist_ok=True)
    (repo / ".git" / "info" / "exclude").write_text(".synapt/\n")
    _init(repo, tmp_path, lambda *a, **k: built.append(1))
    assert "NOT ignored" not in capsys.readouterr().err, "the person did what the message says"


def test_the_mcp_tool_says_so_too(repo, monkeypatch):
    monkeypatch.chdir(repo)
    _neither_can_be_written(repo)
    with patch.object(cli, "_archive_and_build", lambda *a, **k: None):
        reply = server.recall_setup()
    assert "NOT ignored by git" in reply and "ensured in .gitignore" not in reply


def test_the_mcp_tool_answers_when_no_store_may_lie_there(project, tmp_path, monkeypatch):
    monkeypatch.chdir(project)
    monkeypatch.setenv("SYNAPT_RECALL_ROOT", str(tmp_path / "not-there"))
    assert server.recall_setup().startswith("Setup failed: ")
    assert not (project / ".gitignore").exists()


@pytest.mark.parametrize("both", [False, True])
def test_without_git_it_is_said_only_when_no_file_was_written(project, monkeypatch, both):
    if both:
        _neither_can_be_written(project)
    else:
        (project / ".gitignore").mkdir()

    _git(project, "init", "-q")

    def no_git(*args, **kwargs):
        raise FileNotFoundError("git")

    monkeypatch.setattr(cli.subprocess, "run", no_git)
    assert bool(cli._ensure_gitignore(project, project / ".synapt" / "recall")) is both


def test_outside_a_repository_nothing_is_said(project, tmp_path, capsys):
    assert _git(project, "rev-parse").returncode == 128
    _neither_can_be_written(project)
    _init(project, tmp_path, lambda *a, **k: None)
    assert "NOT ignored" not in capsys.readouterr().err

"""A no-auto-capture file in any folder from the working folder up to the checkout's top holds for everything below it.

The file in the store in use counts too, wherever that store lies. Nothing above the checkout's top counts. A name
that cannot be looked at, or a link to nothing, keeps capture off on the safe side. Where capture is off, recall says
which file holds: session start prints that one line and nothing else, and writes nothing.

The hook rows run the hook as Claude Code runs it, `synapt recall hook session-start` in a process of its own with
the payload on stdin and only HOME set for it, and look at the disk afterwards.
"""

from __future__ import annotations

import errno
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from synapt import no_capture
from synapt.recall import core
from synapt.recall.core import capture_stop
from tests.recall.test_store_root_checkout import (  # noqa: F401  (base and home are fixtures)
    SRC, _env, base, checkout, home, linked_worktree, seed_store, submodule, wait_quiet,
)

NO = "no-auto-capture"


def recall_folder(folder: Path) -> Path:
    store = folder / ".synapt" / "recall"
    store.mkdir(parents=True, exist_ok=True)
    return store


def say_no(folder: Path) -> Path:
    no = recall_folder(folder) / NO
    no.write_text("", encoding="utf-8")
    return no


def said(no: Path) -> str:
    return (f"recall: automatic capture is off here: {no} says no for {no.parent.parent.parent}. "
            "Delete the file to turn it back on.")


def disk(base: Path) -> dict[str, int]:
    """Every file under *base* with its size, git's own folders and the temp folder left out."""
    found = {}
    for path in base.rglob("*"):
        rel = path.relative_to(base)
        if rel.parts[0] == "tmp" or ".git" in rel.parts or path.is_dir():
            continue
        found[rel.as_posix()] = path.lstat().st_size
    return found


def changed(before: dict[str, int], after: dict[str, int]) -> list[str]:
    return sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))


def workers(base: Path) -> list[str]:
    """The processes working in a folder under *base* (the hook's detached catch-up). Linux /proc only."""
    found = []
    for p in Path("/proc").iterdir() if Path("/proc").is_dir() else ():
        if not p.name.isdigit() or int(p.name) == os.getpid():
            continue
        try:
            if os.readlink(p / "cwd").startswith(str(base)):
                found.append((p / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace"))
        except OSError:
            continue
    return found


def session_start(base: Path, cwd: Path, *, wait: bool = True) -> subprocess.CompletedProcess:
    """The hook as Claude Code runs it: its own process, the payload on stdin, the real defaults (only HOME set)."""
    env = _env(base)
    for name in [n for n in env if n.startswith("SYNAPT_")] + ["CLAUDE_CONFIG_DIR"]:
        env.pop(name)
    payload = json.dumps({"session_id": "s-row", "hook_event_name": "SessionStart", "source": "startup",
                          "transcript_path": "no-such-transcript.jsonl", "cwd": str(cwd)})
    run = "import sys; sys.argv = ['synapt', 'recall', 'hook', 'session-start']; from synapt.cli import main; main()"
    done = subprocess.run([sys.executable, "-c", run], cwd=cwd, input=payload, text=True, capture_output=True,
                          timeout=300, env=env)
    if wait:
        wait_quiet(base)
    print(f"ROW hook in {cwd}: exit {done.returncode}, stdout {len(done.stdout)} chars, stderr {done.stderr[-300:]!r}")
    return done


def captured(base: Path, cwd: Path) -> tuple[list[str], subprocess.CompletedProcess]:
    before = disk(base)
    done = session_start(base, cwd)
    assert done.returncode == 0, done.stderr[-1500:]
    written = changed(before, disk(base))
    print(f"ROW written: {written}")
    return written, done


# ---------------------------------------------------------------------------
# a no from the working folder up to the checkout's top, and not above it
# ---------------------------------------------------------------------------

def test_no_at_the_top_holds_for_a_full_store_below(base, home):
    repo = checkout(base / "repo")
    no = say_no(repo)
    seed_store(repo / "pkg")
    written, done = captured(base, repo / "pkg")
    assert written == []
    assert done.stdout.strip() in ("", said(no))  # the line itself: the rows below


def test_a_no_in_a_folder_between_the_top_and_a_full_store_holds(base, home):
    repo = checkout(base / "repo")
    seed_store(repo)
    no = say_no(repo / "mid")
    seed_store(repo / "mid" / "pkg")
    written, done = captured(base, repo / "mid" / "pkg")
    assert written == []
    assert done.stdout.strip() in ("", said(no))  # the line itself: the rows below


def test_with_no_no_anywhere_the_top_is_still_captured(base, home):
    repo = checkout(base / "repo")
    seed_store(repo)
    (repo / "pkg").mkdir()
    written, done = captured(base, repo / "pkg")
    assert [w for w in written if w.startswith("repo/.synapt/recall/")]
    assert "automatic capture is off" not in done.stdout


def test_a_no_above_the_checkouts_top_does_not_count(base, home):
    above = say_no(base / "outer")
    repo = checkout(base / "outer" / "repo")
    seed_store(repo)
    written, done = captured(base, repo)
    assert [w for w in written if w.startswith("outer/repo/.synapt/recall/")]
    assert str(above) not in done.stdout + done.stderr


def test_settings_only_below_and_a_no_at_the_top_capture_nothing(base, home):
    repo = checkout(base / "repo")
    no = say_no(repo)
    (recall_folder(repo / "pkg") / "config.json").write_text("{}", encoding="utf-8")
    written, done = captured(base, repo / "pkg")
    assert written == []
    assert done.stdout.strip() in ("", said(no))  # the line itself: the rows below


# ---------------------------------------------------------------------------
# the store in use counts wherever it lies, as before
# ---------------------------------------------------------------------------

def test_a_linked_worktree_beside_its_main_folder_is_covered_by_the_mains_no(base, home):
    main = checkout(base / "main")
    no = say_no(main)
    linked_worktree(main, base / "linked")
    written, done = captured(base, base / "linked")
    assert written == []
    assert done.stdout.strip() in ("", said(no))  # the line itself: the rows below


def test_a_repository_in_a_gripspace_is_covered_by_the_no_at_its_root(base, home):
    (base / "gs" / ".grip").mkdir(parents=True)
    repo = checkout(base / "gs" / "repo")
    no = say_no(base / "gs")
    written, done = captured(base, repo)
    assert written == []
    assert done.stdout.strip() in ("", said(no))  # the line itself: the rows below


def test_a_submodule_is_covered_by_the_no_in_the_store_above_it(base, home):
    project = checkout(base / "project")
    seed_store(project)
    no = say_no(project)
    lib = submodule(project, base / "sources")
    written, done = captured(base, lib / "pkg")
    assert written == []
    assert done.stdout.strip() in ("", said(no))  # the line itself: the rows below


# ---------------------------------------------------------------------------
# what counts as the file
# ---------------------------------------------------------------------------

@pytest.mark.skipif(sys.platform == "win32" or os.geteuid() == 0, reason="permission bits; root reads everything")
def test_a_folder_on_the_way_up_that_cannot_be_read_stops_capture_and_says_which(base, home):
    repo = checkout(base / "repo")
    seed_store(repo)
    recall_folder(repo / "mid")
    (repo / "mid" / "pkg").mkdir()
    (repo / "mid" / ".synapt").chmod(0)
    try:
        written, done = captured(base, repo / "mid" / "pkg")
    finally:
        (repo / "mid" / ".synapt").chmod(0o755)
    line = (f"recall: automatic capture is off here: could not look in {repo / 'mid'} for "
            f".synapt/recall/{NO} (Permission denied).")
    assert written == []
    assert done.stderr.strip().splitlines()[-1] == line
    assert done.stdout.strip() == line


@pytest.mark.skipif(sys.platform == "win32", reason="a link needs a privilege on Windows")
def test_a_dangling_link_by_the_name_stops_capture(base, home):
    repo = checkout(base / "repo")
    seed_store(repo)
    no = recall_folder(repo) / NO
    os.symlink(base / "gone", no)
    written, done = captured(base, repo)
    assert written == []
    assert done.stdout.strip() in ("", said(no))  # the line itself: the rows below


def test_a_folder_by_the_name_in_the_working_folder_below_a_full_store_stops_capture(base, home):
    repo = checkout(base / "repo")
    seed_store(repo)
    no = recall_folder(repo / "pkg") / NO
    no.mkdir()
    written, done = captured(base, repo / "pkg")
    assert written == []
    assert done.stdout.strip() in ("", said(no))  # the line itself: the rows below


def test_on_any_system_a_name_that_cannot_be_looked_at_counts_as_no(base, home, monkeypatch):
    # The row above with chmod cannot be taken on Windows or as root: the look is made to fail as it would there.
    repo = checkout(base / "repo")
    seed_store(repo)
    (repo / "pkg").mkdir()
    blocked = repo / "pkg" / ".synapt" / "recall" / NO
    real_stat = os.stat

    def stat(path, *args, **kwargs):
        if Path(path) == blocked:
            raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(path))
        return real_stat(path, *args, **kwargs)

    monkeypatch.setattr(core.os, "stat", stat)
    stop = capture_stop(repo / "pkg")
    assert stop is not None and stop.unreadable == os.strerror(errno.EACCES)
    assert stop.folder == repo / "pkg"


# ---------------------------------------------------------------------------
# what is said
# ---------------------------------------------------------------------------

def test_session_start_says_one_line_and_nothing_else(base, home):
    repo = checkout(base / "repo")
    no = say_no(repo)
    written, done = captured(base, repo)
    assert written == []
    assert done.stdout == said(no) + "\n"


def test_the_nearest_no_is_the_one_named(base, home):
    repo = checkout(base / "repo")
    say_no(repo)
    nearer = say_no(repo / "mid")
    (repo / "mid" / "pkg").mkdir()
    written, done = captured(base, repo / "mid" / "pkg")
    assert written == []
    assert done.stdout == said(nearer) + "\n"


def test_stats_name_the_file_that_holds(base, home, monkeypatch):
    repo = checkout(base / "repo")
    no = say_no(repo)
    (repo / "pkg").mkdir()
    env = _env(base)
    done = subprocess.run([sys.executable, "-m", "synapt.recall.cli", "stats"], cwd=repo / "pkg", text=True,
                          capture_output=True, timeout=300, env=env)
    assert said(no) in done.stderr  # no index yet: the error, then the line
    monkeypatch.chdir(repo / "pkg")
    from synapt.recall import server

    assert said(no) in server.recall_stats()


def test_setup_names_the_file_and_goes_on(base, home, monkeypatch):
    repo = checkout(base / "repo")
    no = say_no(repo)
    monkeypatch.chdir(repo)
    from synapt.recall import cli, server

    built = []
    monkeypatch.setattr(cli, "_archive_and_build", lambda *a, **k: built.append(a))
    assert f"{said(no)} Setup goes on: a command asked for still captures." in server.recall_setup()
    assert built  # a setup asked for still builds


def test_setup_from_the_command_line_names_the_file(base, home):
    repo = checkout(base / "repo")
    no = say_no(repo)
    done = subprocess.run([sys.executable, "-m", "synapt.recall.cli", "setup", "--no-embeddings"], cwd=repo,
                          text=True, capture_output=True, timeout=300, env=_env(base))
    assert f"[setup] {said(no)} Setup goes on: a command typed by hand still captures." in done.stdout


# ---------------------------------------------------------------------------
# undoing it, and the background catch-up
# ---------------------------------------------------------------------------

def test_after_the_file_is_deleted_the_next_session_is_captured(base, home):
    repo = checkout(base / "repo")
    seed_store(repo)
    no = say_no(repo)
    written, _ = captured(base, repo)
    assert written == []
    no.unlink()
    written, done = captured(base, repo)
    assert [w for w in written if w.startswith("repo/.synapt/recall/")]
    assert "automatic capture is off" not in done.stdout


def transcript_to_catch_up(base: Path, cwd: Path) -> None:
    talk = base.parent / ".claude" / "projects" / core.project_slug(cwd) / "s-old.jsonl"
    talk.parent.mkdir(parents=True)
    talk.write_text(json.dumps({"type": "user", "sessionId": "s-old", "cwd": str(cwd), "timestamp":
                                "2026-12-26T00:00:00Z", "message": {"role": "user", "content": "rename the parser"}})
                    + "\n", encoding="utf-8")


@pytest.mark.skipif(not Path("/proc").is_dir(), reason="processes are looked for in /proc")
@pytest.mark.parametrize("no", [True, False], ids=["under a no", "without one"])
def test_the_background_catch_up_is_never_started_under_a_no(base, home, no):
    repo = checkout(base / "repo")
    seed_store(repo)
    if no:
        say_no(repo)
    transcript_to_catch_up(base, repo)
    before = disk(base)
    done = session_start(base, repo, wait=False)
    assert done.returncode == 0, done.stderr[-1500:]
    running = workers(base)
    if no:
        time.sleep(3)
        print(f"ROW running at once {running}, after 3 s {workers(base)}; written {changed(before, disk(base))}")
        assert running == [] and workers(base) == []
        assert changed(before, disk(base)) == []
    else:
        wait_quiet(base)
        copied = [w for w in changed(before, disk(base)) if "/transcripts/" in w]
        print(f"ROW running at once {running}; copied {copied}")
        assert copied


# ---------------------------------------------------------------------------
# Windows
# ---------------------------------------------------------------------------

def test_the_look_ends_at_the_drive_root_and_does_not_go_round(base, home, monkeypatch):
    # A checkout whose top is the root of its drive (/ here): each folder is looked in once, the root last.
    start = base / "a" / "b"
    start.mkdir(parents=True)
    looked: list[Path] = []
    monkeypatch.setattr(no_capture, "_git_top_holding", lambda folder: Path(folder.anchor))
    monkeypatch.setattr(no_capture, "_no_capture_in", lambda folder, store=None: looked.append(folder) if store is None
                        else None)
    monkeypatch.setattr(core.Path, "home", classmethod(lambda cls: cls(start.anchor) / "no-such-home"))
    monkeypatch.setattr(core, "project_data_dir", lambda project_dir=None: start / ".synapt" / "recall")
    assert capture_stop(start) is None
    assert looked == [start, *start.parents]
    assert looked[-1] == Path(start.anchor) and len(set(looked)) == len(looked)


@pytest.mark.skipif(sys.platform != "win32", reason="the other separator is one only on Windows")
def test_on_windows_a_working_folder_given_with_the_other_separator_finds_the_same_no(base, home):
    repo = checkout(base / "repo")
    no = say_no(repo)
    (repo / "pkg").mkdir()
    stop = capture_stop(Path(str(repo / "pkg").replace("\\", "/")))
    assert stop is not None and stop.path == no

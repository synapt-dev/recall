"""compact_journal stopped hard in the middle of its rewrite loses no entry.

The stop rows run compact_journal in a child process and end that process
hard (SIGKILL, no cleanup, no flush) at a cut in what it writes: after the
first character, a quarter, a half, all but the last character, and all of
it with the rename not yet made.  Wherever the stop falls, every entry that
was in the journal before must still be readable after, and the next tidy
takes away the second file the stopped one left.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

import synapt.recall.journal as journal_mod
from synapt.recall.journal import JournalEntry

ENTRIES = 31
SRC = str(Path(journal_mod.__file__).resolve().parents[2])

# The child stops (or pauses) at its Nth write to the second file, the one
# the tidy renames over the journal: it holds the lock there.
CHILD = r"""
import os, signal, sys, time
from pathlib import Path
import synapt.recall.journal as j

path, mode, stop_at = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])
tag = sys.argv[4] if len(sys.argv) > 4 else ""
seen = [0]

class Paused:
    def __init__(self, f):
        self._f = f
    def __getattr__(self, name):
        return getattr(self._f, name)
    def __enter__(self):
        return self
    def __exit__(self, *a):
        return self._f.__exit__(*a)
    def write(self, s):
        seen[0] += 1
        if seen[0] == stop_at:
            if mode == "kill":
                os.kill(os.getpid(), getattr(signal, "SIGKILL", 9))
                os._exit(9)
            (path.parent / ("ready" + tag)).touch()
            while not (path.parent / ("go" + tag)).exists():
                time.sleep(0.02)
        return self._f.write(s)

real_fdopen = os.fdopen
os.fdopen = lambda *a, **kw: Paused(real_fdopen(*a, **kw))
j.compact_journal(path)
"""


APPEND = r"""
import sys
from pathlib import Path
from synapt.recall.journal import JournalEntry, append_entry
append_entry(JournalEntry(timestamp="2026-03-01T00:00:00+00:00",
                          session_id="late-writer", focus="late"), Path(sys.argv[1]))
"""


def _env(tmp_path: Path) -> dict:
    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    env = dict(os.environ)
    env.update(HOME=str(home), HF_HUB_OFFLINE="1",
               PYTHONPATH=SRC + os.pathsep + env.get("PYTHONPATH", ""))
    return env


def _store(tmp_path: Path) -> Path:
    """31 manual entries, out of time order, plus one exact copy (so compact rewrites)."""
    path = tmp_path / "journal.jsonl"
    rows = []
    for i in range(ENTRIES):
        day = (i * 7) % ENTRIES + 1
        rows.append(JournalEntry(
            timestamp=f"2026-01-{day:02d}T10:00:00+00:00",
            session_id=f"s{i:02d}", focus=f"entry {i} " + "x" * 300,
            done=[f"step {i}"]).to_dict())
    rows.append(rows[0])
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def _readable_sessions(path: Path) -> set[str]:
    found = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            found.add(json.loads(line)["session_id"])
        except (ValueError, KeyError, TypeError):
            continue
    return found


# On Windows compact_journal rewrites in place (journal._RENAME_OVER_OPEN), so
# a stop there can still cut the journal, and these rows have nothing to show.
RENAME_ONLY = pytest.mark.skipif(
    os.name == "nt", reason="Windows keeps the in-place rewrite: no rename over the open journal")

MERGE = r"""
import sys
from pathlib import Path
from synapt.recall.archive import _merge_jsonl_lines
_merge_jsonl_lines(Path(sys.argv[2]), Path(sys.argv[1]), journal=True)
"""


CUT = r"""
import os, signal, sys
from pathlib import Path
import synapt.recall.journal as j

path, cut = Path(sys.argv[1]), int(sys.argv[2])
written = [0]

def stop():
    os.kill(os.getpid(), getattr(signal, "SIGKILL", 9))
    os._exit(9)

class Cut:
    # Counts what is written to the journal or the second file; stops at *cut*.
    def __init__(self, f):
        self._f = f
    def __getattr__(self, name):
        return getattr(self._f, name)
    def __iter__(self):
        return iter(self._f)
    def __enter__(self):
        return self
    def __exit__(self, *a):
        return self._f.__exit__(*a)
    def write(self, s):
        if written[0] + len(s) >= cut:
            self._f.write(s[:cut - written[0]])
            self._f.flush()
            stop()
        written[0] += len(s)
        return self._f.write(s)

real_open, real_fdopen, real_replace = open, os.fdopen, os.replace
j.open = lambda p, mode="r", *a, **kw: (Cut if mode != "r" else (lambda f: f))(real_open(p, mode, *a, **kw))
os.fdopen = lambda *a, **kw: Cut(real_fdopen(*a, **kw))
os.replace = lambda *a, **kw: stop()
j.compact_journal(path)
"""


def test_compact_never_writes_into_the_journal_that_was_there(tmp_path):
    if os.name == "nt":
        pytest.skip("Windows keeps the in-place rewrite: no rename over the open journal")
    path = _store(tmp_path)
    before = path.read_bytes()
    with open(path, "rb") as held:
        assert journal_mod.compact_journal(path) == 1
        assert held.read() == before


@RENAME_ONLY
@pytest.mark.parametrize("where", ["first", "quarter", "half", "all_but_last", "all_before_rename"])
def test_hard_stop_in_the_write_keeps_every_entry(tmp_path, where):
    path = _store(tmp_path)
    # The tidy writes every line but the last, which is the copy it removes.
    total = sum(len(l) for l in path.read_text(encoding="utf-8").splitlines(keepends=True)[:-1])
    cut = {"first": 1, "quarter": total // 4, "half": total // 2,
           "all_but_last": total - 1, "all_before_rename": total + 1}[where]
    proc = subprocess.run([sys.executable, "-c", CUT, str(path), str(cut)],
                          env=_env(tmp_path), capture_output=True, text=True, timeout=60)
    assert proc.returncode != 0, f"child was not stopped: {proc.stderr[-2000:]}"
    want = {f"s{i:02d}" for i in range(ENTRIES)}
    assert _readable_sessions(path) >= want, f"stopped at {where}"
    # The next tidy works and takes away any second file the stop left.
    assert journal_mod.compact_journal(path) == 1
    assert _readable_sessions(path) == want
    assert sorted(p.name for p in tmp_path.iterdir() if p.name != "home") == ["journal.jsonl"]


@RENAME_ONLY
def test_second_file_left_by_a_stop_goes_with_a_tidy_that_removes_nothing(tmp_path):
    """Stopped between write and rename; the next tidy has nothing to remove."""
    path = _store(tmp_path)
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    proc = subprocess.run([sys.executable, "-c", CUT, str(path), str(sum(map(len, lines)) + 1)],
                          env=_env(tmp_path), capture_output=True, text=True, timeout=60)
    assert proc.returncode != 0, f"child was not stopped: {proc.stderr[-2000:]}"
    half = tmp_path / ".journal.jsonl.tmp"
    assert half.exists(), "the stop left no second file: the row shows nothing"
    path.write_text("".join(lines[:-1]), encoding="utf-8")  # the copy gone: nothing to remove
    assert journal_mod.compact_journal(path) == 0
    assert not half.exists()
    assert _readable_sessions(path) == {f"s{i:02d}" for i in range(ENTRIES)}


HOLD = r"""
import os, sys, time
from pathlib import Path
import synapt.recall.journal as j

path = Path(sys.argv[1])
real_replace = os.replace
def held(*a, **kw):
    (path.parent / "ready").touch()
    while not (path.parent / "go").exists():
        time.sleep(0.02)
    return real_replace(*a, **kw)
os.replace = held
print(j.compact_journal(path))
"""


@RENAME_ONLY
def test_tidy_waiting_on_the_lock_leaves_the_holders_second_file(tmp_path):
    """The holder has written its second file and not yet renamed it."""
    path = _store(tmp_path)
    env = _env(tmp_path)
    first = subprocess.Popen([sys.executable, "-c", HOLD, str(path)], env=env,
                             stdout=subprocess.PIPE, text=True)
    second = None
    try:
        _wait_for(tmp_path / "ready", first)
        assert (tmp_path / ".journal.jsonl.tmp").exists()
        second = subprocess.Popen([sys.executable, "-c", HOLD, str(path)], env=env,
                                  stdout=subprocess.PIPE, text=True)
        time.sleep(1.0)
        assert second.poll() is None, "second tidy did not wait for the lock"
        assert (tmp_path / ".journal.jsonl.tmp").exists(), "the waiting tidy took the holder's file"
        (tmp_path / "go").touch()
        out, _ = first.communicate(timeout=60)
        assert first.returncode == 0 and out.strip() == "1", f"holder's rename failed: {out!r}"
        out, _ = second.communicate(timeout=60)
        assert second.returncode == 0 and out.strip() == "0"
    finally:
        for p in (first, second):
            if p is not None and p.poll() is None:
                p.kill()
    assert _readable_sessions(path) == {f"s{i:02d}" for i in range(ENTRIES)}
    assert not (tmp_path / ".journal.jsonl.tmp").exists()


@RENAME_ONLY
def test_append_waiting_on_the_lock_during_compact_is_kept(tmp_path):
    """A second process appends while compact holds the lock mid-rewrite."""
    path = _store(tmp_path)
    env = _env(tmp_path)
    compactor = subprocess.Popen([sys.executable, "-c", CHILD, str(path), "pause", "1"], env=env)
    writer = None
    try:
        _wait_for(tmp_path / "ready", compactor)
        writer = subprocess.Popen([sys.executable, "-c", APPEND, str(path)], env=env)
        time.sleep(1.0)
        assert writer.poll() is None, "append did not wait for compact's lock"
        (tmp_path / "go").touch()
        assert compactor.wait(timeout=60) == 0
        assert writer.wait(timeout=60) == 0
    finally:
        for p in (compactor, writer):
            if p is not None and p.poll() is None:
                p.kill()
    found = _readable_sessions(path)
    assert "late-writer" in found
    assert found >= {f"s{i:02d}" for i in range(ENTRIES)}


def _wait_for(flag: Path, proc: subprocess.Popen) -> None:
    deadline = time.monotonic() + 60
    while not flag.exists():
        assert proc.poll() is None, (
            f"child ended (rc {proc.returncode}) before its pause point {flag.name}")
        assert time.monotonic() < deadline, f"pause point {flag.name} not reached in 60 s"
        time.sleep(0.02)


@RENAME_ONLY
def test_compact_waiting_on_the_lock_does_not_rename_old_entries_back(tmp_path):
    """Two compactions and an append between them, each in its own process.

    The second compaction waits for the lock on the file the first one
    renames away.  If it read that old file when it woke, it would rename the
    old entries over the new journal and the append in between would be lost.
    """
    path = _store(tmp_path)
    env = _env(tmp_path)
    first = subprocess.Popen([sys.executable, "-c", CHILD, str(path), "pause", "1", "1"], env=env)
    second = None
    try:
        _wait_for(tmp_path / "ready1", first)
        # The second one pauses at the write of its second file, which it
        # reaches only if it woke on the old file (the new one has nothing to
        # remove).
        second = subprocess.Popen([sys.executable, "-c", CHILD, str(path), "pause", "1", "2"], env=env)
        time.sleep(1.0)
        assert second.poll() is None, "second compact did not wait for the first one's lock"
        (tmp_path / "go1").touch()
        assert first.wait(timeout=60) == 0
        writer = subprocess.run([sys.executable, "-c", APPEND, str(path)],
                                env=env, capture_output=True, text=True, timeout=60)
        assert writer.returncode == 0, writer.stderr[-2000:]
        (tmp_path / "go2").touch()
        assert second.wait(timeout=60) == 0
    finally:
        for p in (first, second):
            if p is not None and p.poll() is None:
                p.kill()
    found = _readable_sessions(path)
    assert "late-writer" in found
    assert found >= {f"s{i:02d}" for i in range(ENTRIES)}


def test_refused_rename_leaves_the_journal_as_it_was(tmp_path, monkeypatch):
    """The rename branch, taken on every system: a refused rename changes nothing."""
    path = _store(tmp_path)
    before = path.read_bytes()

    def refuse(src, dst):
        raise PermissionError(13, "The process cannot access the file", str(dst))

    monkeypatch.setattr(journal_mod, "_RENAME_OVER_OPEN", True)
    monkeypatch.setattr(os, "replace", refuse)
    assert journal_mod.compact_journal(path) == 0
    assert path.read_bytes() == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ["journal.jsonl"]


def test_linked_journal_stays_a_link(tmp_path):
    real_dir = tmp_path / "real"
    real_dir.mkdir()
    real = _store(tmp_path).rename(real_dir / "journal.jsonl")
    link = tmp_path / "journal.jsonl"
    try:
        link.symlink_to(real)
    except OSError as e:  # Windows without the right to make links
        pytest.skip(f"cannot make a link here: {e}")
    assert journal_mod.compact_journal(link) == 1
    assert link.is_symlink() and link.resolve() == real.resolve()
    assert _readable_sessions(real) == {f"s{i:02d}" for i in range(ENTRIES)}
    assert sorted(p.name for p in real_dir.iterdir()) == ["journal.jsonl"]


def test_windows_branch_compacts_in_place(tmp_path, monkeypatch):
    """The Windows branch, taken on every system, where the rename over the open journal is refused."""
    path = _store(tmp_path)
    journal = os.path.realpath(path)

    real_replace = os.replace

    def refuse_over_journal(src, dst):
        # compact_journal holds the journal open whenever it renames over it.
        if os.path.realpath(dst) == journal:
            raise PermissionError(13, "The process cannot access the file", str(dst))
        return real_replace(src, dst)

    monkeypatch.setattr(journal_mod, "_RENAME_OVER_OPEN", False)
    monkeypatch.setattr(os, "replace", refuse_over_journal)
    assert journal_mod.compact_journal(path) == 1
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == ENTRIES
    assert _readable_sessions(path) == {f"s{i:02d}" for i in range(ENTRIES)}
    assert sorted(p.name for p in tmp_path.iterdir()) == ["journal.jsonl"]


@RENAME_ONLY
def test_merge_waiting_on_the_lock_during_compact_is_kept(tmp_path):
    """An import merges a journal line while compact holds the lock mid-rewrite."""
    path = _store(tmp_path)
    src = tmp_path / "imported.jsonl"
    src.write_text(json.dumps(JournalEntry(
        timestamp="2026-03-02T00:00:00+00:00", session_id="merged", focus="imported").to_dict()) + "\n",
        encoding="utf-8")
    env = _env(tmp_path)
    compactor = subprocess.Popen([sys.executable, "-c", CHILD, str(path), "pause", "1"], env=env)
    merger = None
    try:
        _wait_for(tmp_path / "ready", compactor)
        merger = subprocess.Popen([sys.executable, "-c", MERGE, str(path), str(src)], env=env)
        time.sleep(1.0)
        (tmp_path / "go").touch()
        assert compactor.wait(timeout=60) == 0
        assert merger.wait(timeout=60) == 0
    finally:
        for p in (compactor, merger):
            if p is not None and p.poll() is None:
                p.kill()
    found = _readable_sessions(path)
    assert "merged" in found
    assert found >= {f"s{i:02d}" for i in range(ENTRIES)}


def _lying_stat(monkeypatch, path: Path) -> list:
    """os.stat on *path* gives a new inode number every time, as some network and FUSE mounts do."""
    journal = os.path.realpath(path)
    real_stat = os.stat
    looks = []

    def stat(p, *args, **kw):
        result = real_stat(p, *args, **kw)
        if os.path.realpath(p) != journal:
            return result
        looks.append(p)
        fields = list(result[:10])
        fields[1] += len(looks)
        return os.stat_result(fields)

    monkeypatch.setattr(os, "stat", stat)
    return looks


def _within(seconds: float, call):
    """Run *call* in a thread; a hang is a red after *seconds*, not a stuck run."""
    out = []
    t = threading.Thread(target=lambda: out.append(call()), daemon=True)
    t.start()
    t.join(seconds)
    assert not t.is_alive(), f"still waiting after {seconds}s"
    assert out, "call raised (see the thread's traceback above)"
    return out[0]


@pytest.mark.parametrize("rename", [True, False], ids=["rename", "in_place"])
def test_append_returns_when_stat_never_agrees(tmp_path, monkeypatch, rename):
    path = tmp_path / "journal.jsonl"
    path.write_text("", encoding="utf-8")
    monkeypatch.setattr(journal_mod, "_RENAME_OVER_OPEN", rename)
    looks = _lying_stat(monkeypatch, path)
    _within(10, lambda: journal_mod.append_entry(
        JournalEntry(timestamp="2026-03-01T00:00:00+00:00", session_id="lied-to", focus="x"), path))
    assert _readable_sessions(path) == {"lied-to"}
    if not rename:
        # Nobody renames the journal here, so there is no second look.
        assert looks == []


@RENAME_ONLY
def test_compact_returns_when_stat_never_agrees(tmp_path, monkeypatch):
    path = _store(tmp_path)
    monkeypatch.setattr(journal_mod, "_RENAME_OVER_OPEN", True)
    _lying_stat(monkeypatch, path)
    assert _within(10, lambda: journal_mod.compact_journal(path)) == 1
    assert _readable_sessions(path) == {f"s{i:02d}" for i in range(ENTRIES)}

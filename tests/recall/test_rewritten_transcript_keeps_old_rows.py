"""A transcript rewritten in place keeps its older rows searchable until the new text's first slice replaces them.

The overlay used to be cleared the moment a rewrite was seen, before the build lock was even asked for. A held
lock, a spent time budget or a stop in the first slice then left the session with nothing found at all until a
later catch-up got the lock. Now the first write under the lock replaces the old rows in one transaction with the
new cursor; a source with no first slice to give still loses its old rows, by a write of its own under the lock.
"""

from __future__ import annotations

import itertools
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

import synapt.recall.query_freshness as qf
from synapt.recall.core import claude_project_folders, project_index_dir
from synapt.recall.query_freshness import (
    OVERSIZE_CATCHUP_BYTE_CAP,
    QueryFreshnessPolicy,
    QueryFreshnessState,
    catchup_oversize_transcripts,
    format_query_freshness,
    index_oversize_source,
    refresh_current_session,
)
from synapt.recall.resume import CallerTranscript
from synapt.recall.sharded_db import ShardedRecallDB

CEILING = 100_000
SID = "rewritten-session"
WHEN = "2026-12-25T10:00:00+00:00"

HOLD = """
import sys
from pathlib import Path
from synapt.recall.cli import _acquire_build_lock, _release_build_lock
fd = _acquire_build_lock(Path(sys.argv[1]), timeout=0)
print("HELD" if fd is not None else "FREE", flush=True)
sys.stdin.read()
_release_build_lock(fd)
"""

KILL = """
import os, signal, sys
from pathlib import Path
import synapt.recall.query_freshness as qf
from synapt.recall import storage
from synapt.recall.core import project_index_dir

def die():
    os.kill(os.getpid(), getattr(signal, "SIGKILL", 9))

if sys.argv[2] == "after_parse":
    real_parse = qf._parse_slice
    def parse(*args, **kwargs):
        real_parse(*args, **kwargs)
        die()
    qf._parse_slice = parse
else:
    real_replace = storage.RecallDB.replace_query_tail
    def replace(self, **kwargs):
        def trace(sql):
            if sql.lstrip().upper().startswith("INSERT OR REPLACE INTO QUERY_TAIL_CHUNKS"):
                die()
        self._conn.set_trace_callback(trace)
        real_replace(self, **kwargs)
    storage.RecallDB.replace_query_tail = replace
project = Path(sys.argv[1])
qf.catchup_oversize_transcripts(project, project_index_dir(project))
print("NOT KILLED", flush=True)
"""


@pytest.fixture
def project(tmp_path, monkeypatch):
    home = tmp_path / "home"
    proj = tmp_path / "proj"
    home.mkdir()
    proj.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(home / ".claude"))
    monkeypatch.setenv("SYNAPT_MAX_TRANSCRIPT_FILE_BYTES", str(CEILING))
    assert tmp_path in project_index_dir(proj).parents
    return proj


def _line(kind: str, text: str, idx: int) -> str:
    ts = f"2026-12-25T10:{idx // 60 % 60:02d}:{idx % 60:02d}Z"
    message = (
        {"role": "user", "content": text}
        if kind == "user"
        else {"role": "assistant", "content": [{"type": "text", "text": text}]}
    )
    return json.dumps(
        {"type": kind, "message": message, "sessionId": SID, "uuid": f"{kind}-{idx}", "timestamp": ts}
    ) + "\n"


def _turns(tag: str, count: int, start: int = 0) -> str:
    filler = tag.lower() * 40
    return "".join(
        _line("user", f"{tag} turn {i} question {filler}", i * 2)
        + _line("assistant", f"{tag} turn {i} answer {filler}", i * 2 + 1)
        for i in range(start, start + count)
    )


def _transcript(project: Path) -> Path:
    folder = claude_project_folders(project)[0]
    folder.mkdir(parents=True, exist_ok=True)
    return folder / f"{SID}.jsonl"


def _rewrite(path: Path, text: str) -> None:
    # Same file, same inode: truncated and written again, as open(path, "w") does.
    before = path.stat().st_mtime_ns
    with path.open("w", encoding="utf-8", newline="") as stream:
        stream.write(text)
    later = before + 5_000_000_000
    os.utime(path, ns=(later, later))


def _append(path: Path, text: str) -> None:
    before = path.stat().st_mtime_ns
    with path.open("a", encoding="utf-8", newline="") as stream:
        stream.write(text)
    later = before + 5_000_000_000
    os.utime(path, ns=(later, later))


def _state(project: Path) -> dict:
    db = ShardedRecallDB.open(project_index_dir(project))
    try:
        rows = db.load_query_tail_chunks([SID])
        return {
            "rows": len(rows),
            "turns": sorted(c.turn_index for c in rows),
            "cursors": [(c["source_key"], c["observed_complete_offset"]) for c in db.load_query_tail_cursors()],
            "OLDWORD": len(db.fts_search("OLDWORD", limit=1000)),
            "NEWWORD": len(db.fts_search("NEWWORD", limit=1000)),
        }
    finally:
        db.close()


def _catchup(project: Path, **kwargs):
    (result,) = catchup_oversize_transcripts(project, project_index_dir(project), **kwargs)
    return result


def _indexed_old(project: Path) -> Path:
    path = _transcript(project)
    path.write_text(_turns("OLDWORD", 150), encoding="utf-8")
    assert path.stat().st_size > CEILING
    assert _catchup(project).state is QueryFreshnessState.REFRESHED
    old = _state(project)
    assert old["OLDWORD"] == old["rows"] == 150 and old["NEWWORD"] == 0
    return path


class _StepClock:
    """A monotonic clock that moves a millisecond on every read: any budget below that is spent at the first look."""

    def __init__(self) -> None:
        self._ticks = itertools.count()

    def monotonic(self) -> float:
        return next(self._ticks) / 1000

    def __getattr__(self, name):
        return getattr(time, name)


def _hold_lock(project: Path) -> subprocess.Popen:
    child = subprocess.Popen(
        [sys.executable, "-c", HOLD, str(project_index_dir(project).parent)],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=dict(os.environ),
    )
    assert child.stdout.readline().strip() == "HELD"
    return child


def test_a_held_lock_keeps_every_old_row_until_the_next_call(project):
    path = _indexed_old(project)
    old = _state(project)
    _rewrite(path, _turns("NEWWORD", 130))

    holder = _hold_lock(project)
    try:
        result = _catchup(project)
        assert (result.state, result.reason) == (QueryFreshnessState.BUSY, "build_lock")
        assert _state(project) == old
    finally:
        holder.stdin.close()
        holder.wait(timeout=60)

    assert _catchup(project).state is QueryFreshnessState.REFRESHED
    new = _state(project)
    assert (new["OLDWORD"], new["NEWWORD"], new["rows"]) == (0, 130, 130)


@pytest.mark.parametrize("new_text", ["new turns", "cut to nothing"])
def test_a_held_lock_on_a_rewrite_says_the_earlier_text_still_answers(project, new_text):
    path = _indexed_old(project)
    _rewrite(path, _turns("NEWWORD", 130) if new_text == "new turns" else "")
    stat = path.stat()

    holder = _hold_lock(project)
    try:
        result = index_oversize_source(
            project_index_dir(project), CallerTranscript(SID, path, stat.st_mtime, stat.st_size, ""),
        )
    finally:
        holder.stdin.close()
        holder.wait(timeout=60)

    assert (result.state, result.reason) == (QueryFreshnessState.BUSY, "build_lock")
    assert (result.observed_complete_offset, result.earlier_text_answers) == (0, True)
    line = format_query_freshness(result)
    assert " indexed_through=0 " in line
    assert line.endswith(
        "reason=build_lock (the file was rewritten: indexed_through=0 of the new text, "
        "and search still answers from the earlier text)"
    )


def test_a_held_lock_with_no_rewrite_gives_the_plain_busy_line(project):
    path = _indexed_old(project)
    indexed = path.stat().st_size
    _append(path, _turns("NEWWORD", 20, start=150))

    holder = _hold_lock(project)
    try:
        result = _catchup(project)
    finally:
        holder.stdin.close()
        holder.wait(timeout=60)

    assert (result.state, result.reason) == (QueryFreshnessState.BUSY, "build_lock")
    assert (result.observed_complete_offset, result.earlier_text_answers) == (indexed, False)
    line = format_query_freshness(result)
    assert f" indexed_through={indexed} " in line
    assert line.endswith(" reason=build_lock")
    assert "earlier text" not in line


def test_a_spent_time_budget_before_the_first_write_keeps_the_old_rows(project, monkeypatch):
    path = _indexed_old(project)
    old = _state(project)
    _rewrite(path, _turns("NEWWORD", 130))

    monkeypatch.setattr(qf, "time", _StepClock())
    tight = QueryFreshnessPolicy(
        age_threshold_seconds=0, byte_trigger=0, byte_cap=OVERSIZE_CATCHUP_BYTE_CAP, wall_seconds=1e-9,
    )
    result = _catchup(project, per_call_policy=tight)
    assert (result.state, result.reason) == (QueryFreshnessState.PARTIAL, "wall_cap")
    assert _state(project) == old


@pytest.mark.parametrize("where", ["after_parse", "mid_transaction"])
def test_a_hard_stop_in_the_first_slice_keeps_the_old_rows_and_the_next_call_mends(project, where):
    path = _indexed_old(project)
    old = _state(project)
    _rewrite(path, _turns("NEWWORD", 130))

    child = subprocess.run(
        [sys.executable, "-c", KILL, str(project), where],
        capture_output=True, text=True, env=dict(os.environ), timeout=120,
    )
    assert child.returncode != 0 and "NOT KILLED" not in child.stdout, child.stderr
    assert _state(project) == old

    assert _catchup(project).state is QueryFreshnessState.REFRESHED
    new = _state(project)
    assert (new["OLDWORD"], new["NEWWORD"], new["turns"]) == (0, 130, list(range(130)))


def test_small_steps_after_a_rewrite_leave_no_old_row_and_no_turn_twice(project):
    path = _indexed_old(project)
    _rewrite(path, _turns("NEWWORD", 130))

    calls = 0
    while True:
        result = _catchup(project, byte_cap=20_000)
        calls += 1
        now = _state(project)
        assert now["OLDWORD"] == 0
        assert now["turns"] == list(range(len(now["turns"]))), "turns must run 0..k, none twice"
        if result.remaining_bytes == 0:
            break
        assert calls < 100
    assert calls > 2
    assert (now["rows"], now["NEWWORD"], len(now["cursors"])) == (130, 130, 1)


def test_a_rewrite_into_a_longer_file_resumes_after_it_grows(project):
    path = _indexed_old(project)
    _rewrite(path, _turns("NEWWORD", 200))
    assert _catchup(project).state is QueryFreshnessState.REFRESHED
    rewritten = path.stat().st_size

    _append(path, _turns("NEWWORD", 5, start=200))
    result = _catchup(project, byte_cap=20_000)
    assert result.state is QueryFreshnessState.REFRESHED
    assert result.indexed_now_bytes < 20_000, "the grown file was read again from byte 0"
    assert result.observed_complete_offset > rewritten
    assert _state(project)["turns"] == list(range(205))


def _session_policy(**overrides) -> QueryFreshnessPolicy:
    values = {"age_threshold_seconds": 0, "byte_trigger": 0}
    values.update(overrides)
    return QueryFreshnessPolicy(**values)


def _refresh(project: Path, policy: QueryFreshnessPolicy | None = None, now: str = WHEN):
    from datetime import datetime

    return refresh_current_session(
        project_index_dir(project), project, policy=policy or _session_policy(), now=datetime.fromisoformat(now),
    )


def _session_indexed(project: Path) -> Path:
    path = _transcript(project)
    path.write_text(_turns("OLDWORD", 150), encoding="utf-8")
    assert _refresh(project).state is QueryFreshnessState.REFRESHED
    assert _state(project)["OLDWORD"] == 150
    return path


def _replace_file(path: Path, text: str) -> None:
    # Another file under the same name: a new inode, so a new source key.
    fresh = path.with_name(path.name + ".new")
    fresh.write_text(text, encoding="utf-8")
    os.replace(fresh, path)


@pytest.mark.parametrize("how", ["rewritten", "replaced"])
def test_session_refresh_with_its_time_spent_makes_one_whole_step(project, monkeypatch, how):
    # A search's refresh makes one step even when its time is spent before it: the old rows go in the same
    # write as that step's new ones, so no old row and no turn twice is left between two searches.
    path = _session_indexed(project)
    (_rewrite if how == "rewritten" else _replace_file)(path, _turns("NEWWORD", 130))

    with monkeypatch.context() as patched:
        patched.setattr(qf, "time", _StepClock())
        result = _refresh(project, _session_policy(wall_seconds=1e-9, step_bytes=20_000))
    assert (result.state, result.reason) == (QueryFreshnessState.PARTIAL, "wall_cap")
    assert 0 < result.indexed_now_bytes <= 20_000
    one = _state(project)
    assert one["OLDWORD"] == 0 and 0 < one["NEWWORD"] < 130
    assert one["turns"] == list(range(len(one["turns"])))

    assert _refresh(project).state is QueryFreshnessState.REFRESHED
    new = _state(project)
    assert (new["OLDWORD"], new["NEWWORD"], new["rows"], len(new["cursors"])) == (0, 130, 130, 1)


def test_session_rewrite_below_the_trigger_is_read_at_once(project):
    # A replaced source has no indexed time to age from, so it never waits for the trigger: the old rows go now.
    path = _session_indexed(project)
    _rewrite(path, _turns("NEWWORD", 3))

    result = _refresh(project, QueryFreshnessPolicy(), now="2026-12-25T10:00:06+00:00")
    assert result.state is QueryFreshnessState.REFRESHED
    new = _state(project)
    assert (new["OLDWORD"], new["NEWWORD"]) == (0, 3)


def _assert_no_old_row(project: Path) -> None:
    now = _state(project)
    assert (now["OLDWORD"], now["rows"]) == (0, 0)


def test_a_rewrite_to_one_record_without_a_line_end_leaves_no_old_row(project):
    path = _indexed_old(project)
    _rewrite(path, _line("user", "NEWWORD " + "z" * 150_000, 0).rstrip("\n"))
    assert path.stat().st_size > CEILING

    result = _catchup(project)
    assert result.reason == "incomplete_record"
    _assert_no_old_row(project)

    _rewrite(path, _turns("NEWWORD", 130))
    assert _catchup(project).state is QueryFreshnessState.REFRESHED
    assert _state(project)["NEWWORD"] == 130


def test_a_rewrite_whose_first_record_is_malformed_leaves_no_old_row(project):
    path = _indexed_old(project)
    _rewrite(path, "{not json\n" + _turns("NEWWORD", 130))

    result = _catchup(project)
    assert result.state is QueryFreshnessState.ERROR and "malformed" in result.reason
    _assert_no_old_row(project)


def test_a_rewrite_to_one_record_over_the_byte_cap_leaves_no_old_row(project):
    path = _indexed_old(project)
    _rewrite(path, _line("user", "NEWWORD " + "z" * 150_000, 0) + _turns("NEWWORD", 3, start=1))

    result = _catchup(project, byte_cap=50_000)
    assert result.reason == "record_exceeds_byte_cap"
    _assert_no_old_row(project)


def test_an_oversize_source_cut_to_nothing_leaves_no_old_row(project):
    path = _indexed_old(project)
    _rewrite(path, "")
    stat = path.stat()

    result = index_oversize_source(
        project_index_dir(project), CallerTranscript(SID, path, stat.st_mtime, stat.st_size, ""),
    )
    assert result.state is not QueryFreshnessState.ERROR
    _assert_no_old_row(project)


def test_a_session_file_cut_to_one_record_without_a_line_end_leaves_no_old_row(project):
    path = _session_indexed(project)
    _rewrite(path, _line("user", "NEWWORD half a turn", 0).rstrip("\n"))

    assert _refresh(project).reason == "incomplete_record"
    _assert_no_old_row(project)


def test_a_rewrite_with_nothing_in_the_way(project):
    path = _indexed_old(project)
    _rewrite(path, _turns("NEWWORD", 130))
    assert _catchup(project).state is QueryFreshnessState.REFRESHED
    new = _state(project)
    assert (new["OLDWORD"], new["NEWWORD"], new["turns"]) == (0, 130, list(range(130)))


def test_a_file_that_only_grew(project):
    path = _indexed_old(project)
    _append(path, _turns("NEWWORD", 20, start=150))
    assert _catchup(project).state is QueryFreshnessState.REFRESHED
    new = _state(project)
    assert (new["OLDWORD"], new["NEWWORD"], new["turns"]) == (150, 20, list(range(170)))

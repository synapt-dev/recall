"""An oversize transcript replaced by a new file under the same name is indexed as the new text alone.

A file put in place by a rename has a new inode, so a new source key and no cursor. A source with no cursor of its own
looks for an older cursor under the same path, and its first write takes that key's rows away in the same transaction.

Every row goes through the call ``synapt recall catchup`` makes, ``catchup_oversize_transcripts(project,
project_index_dir(project))``, with its own defaults; only the oversize limit is lowered, by its environment variable.
Each row writes only under its own ``tmp_path``: HOME, USERPROFILE and CLAUDE_CONFIG_DIR point there, the project and
its store live there, and the fixture asserts the store is inside it.

On Windows: no file is open when another is renamed over it (the catch-up closes the file and the store before it
returns), ``os.replace`` gives the new file its own file id there as a new inode does here, and a hard stop is
``os.kill`` with signal 9, which Windows carries out as TerminateProcess. The rows assert only what search answers and
how many cursors are left, never a key or an inode number, so a file system that reports no file id (the rewritten-
in-place path then takes the replaced file) still passes them.
"""

from __future__ import annotations

import dataclasses
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from synapt.recall import server
from synapt.recall.core import claude_project_folders, project_index_dir
from synapt.recall.query_freshness import (
    QueryFreshnessPolicy,
    QueryFreshnessState,
    catchup_oversize_transcripts,
    index_oversize_source,
    refresh_current_session,
)
from synapt.recall.resume import CallerTranscript
from synapt.recall.sharded_db import ShardedRecallDB

CEILING = 50_000
SID = "replaced-session"
OTHER = "another-session"

KILL = """
import os, signal, sys
from pathlib import Path
import synapt.recall.query_freshness as qf
from synapt.recall import storage
from synapt.recall.core import project_index_dir

def die():
    os.kill(os.getpid(), getattr(signal, "SIGKILL", 9))

real_replace = storage.RecallDB.replace_query_tail
if sys.argv[2] == "mid_first_write":
    def replace(self, **kwargs):
        def trace(sql):
            if sql.lstrip().upper().startswith("INSERT OR REPLACE INTO QUERY_TAIL_CHUNKS"):
                die()
        self._conn.set_trace_callback(trace)
        real_replace(self, **kwargs)
else:
    def replace(self, **kwargs):
        real_replace(self, **kwargs)
        die()
storage.RecallDB.replace_query_tail = replace
project = Path(sys.argv[1])
qf.catchup_oversize_transcripts(project, project_index_dir(project))
print("NOT KILLED", flush=True)
"""

HOLD = """
import sys
from pathlib import Path
from synapt.recall.cli import _acquire_build_lock, _release_build_lock
fd = _acquire_build_lock(Path(sys.argv[1]), timeout=0)
print("HELD" if fd is not None else "FREE", flush=True)
sys.stdin.read()
_release_build_lock(fd)
"""


@pytest.fixture
def project(tmp_path, monkeypatch):
    home = tmp_path / "home"
    proj = tmp_path / "proj"
    proj.mkdir()
    # Two Claude roots, the configured one first: one session can live under each.
    (home / ".claude" / "projects").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(home / "cfg"))
    monkeypatch.setenv("SYNAPT_MAX_TRANSCRIPT_FILE_BYTES", str(CEILING))
    monkeypatch.chdir(proj)
    assert tmp_path in project_index_dir(proj).parents
    return proj


def _line(kind: str, text: str, idx: int, sid: str) -> str:
    ts = f"2026-12-25T10:{idx // 60 % 60:02d}:{idx % 60:02d}Z"
    message = (
        {"role": "user", "content": text}
        if kind == "user"
        else {"role": "assistant", "content": [{"type": "text", "text": text}]}
    )
    return json.dumps(
        {"type": kind, "message": message, "sessionId": sid, "uuid": f"{kind}-{idx}", "timestamp": ts}
    ) + "\n"


def _turns(
    tag: str, count: int, marks: dict[int, str] | None = None, *, sid: str = SID, pad: int = 40, start: int = 0,
) -> str:
    """``count`` turns; every text holds ``tag``, and turn ``i`` also holds the word ``marks[i]``."""
    marks = marks or {}
    filler = tag.lower() * pad
    return "".join(
        _line("user", f"{tag} turn {i} question {marks.get(i, 'plain')} {filler}", i * 2, sid)
        + _line("assistant", f"{tag} turn {i} answer {filler}", i * 2 + 1, sid)
        for i in range(start, start + count)
    )


def _transcript(project: Path, root: int = 0, sid: str = SID) -> Path:
    # The project's first folder under the configured root (0) or under ~/.claude (1).
    roots = [Path(os.environ["CLAUDE_CONFIG_DIR"]), Path(os.environ["HOME"]) / ".claude"]
    folder = next(f for f in claude_project_folders(project) if roots[root] in f.parents)
    folder.mkdir(parents=True, exist_ok=True)
    return folder / f"{sid}.jsonl"


def _replace_file(path: Path, text: str) -> None:
    # Another file under the same name, as a rename over it: a new inode, so a new source key.
    fresh = path.with_name(path.name + ".new")
    fresh.write_text(text, encoding="utf-8")
    os.replace(fresh, path)


def _catchup(project: Path) -> list:
    return catchup_oversize_transcripts(project, project_index_dir(project))


def _one(project: Path):
    (result,) = _catchup(project)
    return result


def _state(project: Path) -> dict:
    db = ShardedRecallDB.open(project_index_dir(project))
    try:
        conn = db._index._conn
        conn.execute(
            "CREATE VIRTUAL TABLE IF NOT EXISTS temp.tail_vocab USING fts5vocab(main, query_tail_fts, instance)"
        )
        dangling = conn.execute(
            "SELECT count(DISTINCT doc) FROM temp.tail_vocab WHERE doc NOT IN (SELECT rowid FROM query_tail_chunks)"
        ).fetchone()[0]
        conn.execute("INSERT INTO query_tail_fts(query_tail_fts) VALUES('integrity-check')")
        words = ("OLDONLY", "NEWONLY", "BOTHWORD", "OTHERONLY", "ALPHAONLY", "BRAVOONLY", "LEFTOVER")
        return {
            "rows": len(db.load_query_tail_chunks([SID])),
            "cursors": len([c for c in db.load_query_tail_cursors() if c["session_id"] == SID]),
            "dangling": dangling,
            **{word: len(db.fts_search(word, limit=1000)) for word in words},
        }
    finally:
        db.close()


def _tools(monkeypatch, word: str, marker: str) -> tuple[bool, bool]:
    """Whether recall_quick and recall_search each show the turn ``marker`` for ``word``: the index only."""
    real_get_index = server._get_index
    with monkeypatch.context() as patched:
        patched.setattr(server, "_query_freshness_line", lambda index_dir: "")
        patched.setattr("synapt.recall.live.search_live_transcript", lambda *args, **kwargs: "")
        patched.setattr(server, "_get_index", lambda use_embeddings=True: real_get_index(use_embeddings=False))
        answers = []
        for tool in (server.recall_quick, server.recall_search):
            patched.setattr(server, "_cached_index", None)
            answers.append(tool(word, detect_contradictions=False))
            # Closed before the store is written again or its folder removed: Windows keeps an open file in place.
            if getattr(server._cached_index, "_db", None) is not None:
                server._cached_index._db.close()
    quick, search = answers
    return marker in quick, marker in search


def _indexed_old(project: Path, count: int = 150) -> Path:
    path = _transcript(project)
    path.write_text(_turns("OLDWORD", count, {120: "OLDONLY", 130: "BOTHWORD"}), encoding="utf-8")
    assert path.stat().st_size > CEILING
    assert _one(project).state is QueryFreshnessState.REFRESHED
    old = _state(project)
    assert (old["rows"], old["OLDONLY"], old["cursors"]) == (count, 1, 1)
    return path


def test_r1_replaced_by_a_shorter_file_old_word_found_by_neither_tool(project, monkeypatch):
    path = _indexed_old(project)
    assert _tools(monkeypatch, "OLDONLY", "OLDWORD turn 120") == (True, True)

    _replace_file(path, _turns("NEWWORD", 100, {7: "NEWONLY"}))
    assert path.stat().st_size > CEILING
    assert _one(project).state is QueryFreshnessState.REFRESHED

    now = _state(project)
    assert (now["OLDONLY"], now["NEWONLY"], now["rows"], now["cursors"]) == (0, 1, 100, 1)
    assert _tools(monkeypatch, "OLDONLY", "OLDWORD turn 120") == (False, False)
    assert _tools(monkeypatch, "NEWONLY", "NEWWORD turn 7") == (True, True)


def test_r2_replaced_by_one_of_the_same_length_leaves_no_index_entry_without_a_row(project):
    path = _indexed_old(project)
    size = path.stat().st_size

    _replace_file(path, _turns("NEWWORD", 150, {120: "NEWONLY", 130: "BOTHWORD"}))
    assert path.stat().st_size == size
    assert _one(project).state is QueryFreshnessState.REFRESHED

    now = _state(project)  # runs the full-text integrity-check too
    assert (now["dangling"], now["OLDONLY"], now["NEWONLY"], now["rows"], now["cursors"]) == (0, 0, 1, 150, 1)


def test_r3_a_word_in_both_files_is_found_once(project, monkeypatch):
    path = _indexed_old(project)
    _replace_file(path, _turns("NEWWORD", 100, {3: "BOTHWORD"}))
    assert _one(project).state is QueryFreshnessState.REFRESHED

    assert _state(project)["BOTHWORD"] == 1
    assert _tools(monkeypatch, "BOTHWORD", "OLDWORD turn 130") == (False, False)
    assert _tools(monkeypatch, "BOTHWORD", "NEWWORD turn 3") == (True, True)


def _plant_earlier_generation(project: Path, path: Path) -> None:
    """What an earlier version left after a rename: the older file's cursor and a row, under the same path."""
    db = ShardedRecallDB.open(project_index_dir(project))
    try:
        (cursor,) = db.load_query_tail_cursors()
        row = db.load_query_tail_chunks_for_source(cursor["source_key"])[0]
        db.replace_query_tail(
            source_key="an-earlier-generation",
            session_id=SID,
            rewind_offset=0,
            chunks=[dataclasses.replace(row, id="earlier:t0", user_text="LEFTOVER from the earlier file")],
            cursor={**cursor, "transcript_path": str(path), "last_success_at": "2026-01-01T00:00:00+00:00"},
        )
    finally:
        db.close()


def test_r4_a_file_rewritten_in_place_and_only_grown_goes_on_from_its_cursor(project):
    path = _indexed_old(project)
    _plant_earlier_generation(project, path)
    before = path.stat().st_size
    with path.open("a", encoding="utf-8", newline="") as stream:
        stream.write(_turns("GROWN", 10, start=150))
    grown = path.stat().st_size - before

    result = _one(project)
    assert result.state is QueryFreshnessState.REFRESHED
    assert result.indexed_now_bytes == grown, "a step from a cursor was read again from byte 0"
    now = _state(project)
    # Only a fresh start looks for an older file under the path: this step leaves what it finds as it was.
    assert (now["OLDONLY"], now["LEFTOVER"], now["cursors"]) == (1, 1, 2)


def _hold_lock(project: Path) -> subprocess.Popen:
    child = subprocess.Popen(
        [sys.executable, "-c", HOLD, str(project_index_dir(project).parent)],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=dict(os.environ),
    )
    assert child.stdout.readline().strip() == "HELD"
    return child


def _killed(project: Path, where: str) -> None:
    child = subprocess.run(
        [sys.executable, "-c", KILL, str(project), where],
        capture_output=True, text=True, env=dict(os.environ), timeout=300,
    )
    assert child.returncode != 0 and "NOT KILLED" not in child.stdout, child.stderr


def test_r5_a_stop_before_the_first_write_keeps_the_old_text_and_after_it_leaves_no_old_row(project, monkeypatch):
    path = _indexed_old(project)
    old = _state(project)
    step = QueryFreshnessPolicy().step_bytes
    # Two parts at the default step: the first write covers turn 7, the second never comes.
    _replace_file(path, _turns("NEWWORD", 120, {7: "NEWONLY"}, pad=3000))
    assert path.stat().st_size > step

    holder = _hold_lock(project)
    try:
        result = _one(project)
        assert (result.state, result.reason) == (QueryFreshnessState.BUSY, "build_lock")
        # Search still answers from the older file, and the answer says so.
        assert result.earlier_text_answers
        assert _state(project) == old
        assert _tools(monkeypatch, "OLDONLY", "OLDWORD turn 120") == (True, True)
    finally:
        holder.stdin.close()
        holder.wait(timeout=60)

    _killed(project, "mid_first_write")
    assert _state(project) == old

    _killed(project, "after_first_write")
    part = _state(project)
    assert (part["OLDONLY"], part["NEWONLY"], part["cursors"]) == (0, 1, 1)
    assert 0 < part["rows"] < 120

    assert _one(project).state is QueryFreshnessState.REFRESHED
    done = _state(project)
    assert (done["OLDONLY"], done["NEWONLY"], done["rows"], done["cursors"]) == (0, 1, 120, 1)


def test_r6_another_sessions_rows_are_untouched(project):
    other = _transcript(project, sid=OTHER)
    other.write_text(_turns("OTHER", 150, {5: "OTHERONLY"}, sid=OTHER), encoding="utf-8")
    path = _indexed_old_beside(project)

    _replace_file(path, _turns("NEWWORD", 100, {7: "NEWONLY"}))
    _catchup(project)

    now = _state(project)
    assert (now["OTHERONLY"], now["OLDONLY"], now["NEWONLY"]) == (1, 0, 1)
    db = ShardedRecallDB.open(project_index_dir(project))
    try:
        assert len(db.load_query_tail_chunks([OTHER])) == 150
    finally:
        db.close()


def _indexed_old_beside(project: Path) -> Path:
    path = _transcript(project)
    path.write_text(_turns("OLDWORD", 150, {120: "OLDONLY"}), encoding="utf-8")
    results = _catchup(project)
    assert [r.state for r in results] == [QueryFreshnessState.REFRESHED] * 2
    return path


def test_r6_two_live_files_of_one_session_keep_their_own_cursors(project, monkeypatch):
    # Neither file is put in the other's place, so neither takes the other's rows: each keeps its cursor, and a
    # catch-up after the first reads nothing again.
    alpha = _transcript(project, root=0)
    bravo = _transcript(project, root=1)
    assert alpha != bravo
    alpha.write_text(_turns("ALPHA", 150, {9: "ALPHAONLY"}), encoding="utf-8")
    bravo.write_text(_turns("BRAVO", 150, {9: "BRAVOONLY"}), encoding="utf-8")

    for catchup in range(3):
        results = _catchup(project)
        assert [r.session_id for r in results] == [SID, SID]
        expected = QueryFreshnessState.CURRENT if catchup else QueryFreshnessState.REFRESHED
        assert [r.state for r in results] == [expected, expected]
        assert _state(project)["cursors"] == 2
    assert _tools(monkeypatch, "BRAVOONLY", "BRAVO turn 9") == (True, True)


def _assert_old_gone(project: Path) -> None:
    now = _state(project)
    assert (now["OLDONLY"], now["rows"], now["cursors"]) == (0, 0, 1)


def test_r7_replaced_by_an_empty_file(project):
    path = _indexed_old(project)
    _replace_file(path, "")
    stat = path.stat()

    # The catch-up lists only files over the limit, so the empty file is given as the catch-up would give it.
    result = index_oversize_source(
        project_index_dir(project), CallerTranscript(path.stem, path, stat.st_mtime, stat.st_size),
    )
    assert result.state is QueryFreshnessState.REFRESHED
    _assert_old_gone(project)


def test_r7_replaced_by_one_record_without_a_line_end(project):
    path = _indexed_old(project)
    _replace_file(path, _line("user", "NEWONLY " + "z" * 150_000, 0, SID).rstrip("\n"))
    assert path.stat().st_size > CEILING

    assert _one(project).reason == "incomplete_record"
    _assert_old_gone(project)


def test_r7_replaced_by_a_file_whose_first_record_is_malformed(project):
    path = _indexed_old(project)
    _replace_file(path, "{not json\n" + _turns("NEWWORD", 130, {7: "NEWONLY"}))

    result = _one(project)
    assert result.state is QueryFreshnessState.ERROR and "malformed" in result.reason
    _assert_old_gone(project)


def test_r8_the_running_sessions_file_replaced_as_before(project, monkeypatch):
    path = _transcript(project)
    path.write_text(_turns("OLDWORD", 150, {120: "OLDONLY"}), encoding="utf-8")
    policy = QueryFreshnessPolicy(age_threshold_seconds=0, byte_trigger=0)
    assert refresh_current_session(project_index_dir(project), project, policy=policy).state is (
        QueryFreshnessState.REFRESHED
    )
    _replace_file(path, _turns("NEWWORD", 100, {7: "NEWONLY"}))

    assert refresh_current_session(project_index_dir(project), project, policy=policy).state is (
        QueryFreshnessState.REFRESHED
    )
    now = _state(project)
    assert (now["OLDONLY"], now["NEWONLY"], now["rows"], now["cursors"]) == (0, 1, 100, 1)
    assert _tools(monkeypatch, "OLDONLY", "OLDWORD turn 120") == (False, False)

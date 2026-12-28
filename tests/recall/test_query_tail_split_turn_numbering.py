"""A turn the parser splits into parts: the live refresh numbers the turns it reads again from the turn's first part.

Every part of a split turn carries the whole turn's byte span, so the next step parses that turn again from its
start. Counting from its LAST part numbered every turn read again too high, by the parts less one, and the store
kept those numbers. A cursor written before the mend carries no proof of its numbers (turn_numbers_proven 0): a
transcript that fits one call is read again from byte 0 and replaced in one transaction; one that does not fit goes
on as before, never less searchable, until a full build mends it.
"""

import builtins
import errno
import hashlib
import io
import json
import logging
import os
import sqlite3
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from synapt.recall import cli, codex, core, query_freshness
from synapt.recall.cli import _acquire_build_lock, _archive_and_build
from synapt.recall.codex import parse_codex_transcript
from synapt.recall.core import TranscriptIndex, parse_transcript, project_archive_dir, project_index_dir
from synapt.recall.query_freshness import (
    QueryFreshnessPolicy,
    catchup_oversize_transcripts,
    index_oversize_source,
    refresh_current_session,
)
from synapt.recall.resume import CallerTranscript
from synapt.recall.sharded_db import ShardedRecallDB
from synapt.recall.storage import RecallDB, query_tail_source_key

SID = "019b4a10-1111-7000-8000-00000000000a"
FILL = " ".join(["filler"] * 110)  # ~770 characters a part, so two or more parts pass the split floor
WHOLE = QueryFreshnessPolicy(age_threshold_seconds=0, byte_trigger=0)
# Smaller than every transcript below: the heal cannot read it in one call.
SMALL = QueryFreshnessPolicy(age_threshold_seconds=0, byte_trigger=0, step_bytes=1500, byte_cap=1500)

STEPS = [
    [("w0", 1), ("w1", 3)],
    [("w0", 1), ("w1", 3), ("w2", 1), ("w3", 3)],
    [("w0", 1), ("w1", 3), ("w2", 1), ("w3", 3), ("w4", 1), ("w5", 2)],
    [("w0", 1), ("w1", 3), ("w2", 1), ("w3", 3), ("w4", 1), ("w5", 2), ("w6", 1), ("w7", 3)],
    [("w0", 1), ("w1", 3), ("w2", 1), ("w3", 3), ("w4", 1), ("w5", 2), ("w6", 1), ("w7", 3), ("w8", 1)],
]
# Each step's transcript is the one before it with turns added, so a cursor's prefix stays proven.
LONG = [*STEPS[-1], ("w9", 3), ("w10", 1), ("w11", 2), ("w12", 1)]

# The cursor columns the last release (0.31.0) writes: no turn_numbers_proven.
RELEASE_COLUMNS = (
    "source_key, session_id, transcript_path, observed_complete_offset, rewind_offset, rewind_turn_index, "
    "source_size, source_mtime_ns, observed_prefix_sha256, suppresses_base, latest_projected_timestamp, "
    "last_attempt_at, last_success_at"
)


def claude_turn(i, word, parts):
    stamp = f"2026-12-20T10:{i:02d}:00Z"
    lines = [{"timestamp": stamp, "type": "user", "uuid": f"u{i}",
              "message": {"role": "user", "content": f"ask {word}"}}]
    if parts == 1:
        lines.append({"timestamp": stamp, "type": "assistant", "uuid": f"a{i}",
                      "message": {"role": "assistant", "content": [{"type": "text", "text": f"reply {word}"}]}})
        return lines
    for p in range(parts):
        content = [{"type": "text", "text": f"part{p} {word} {FILL}"}]
        if p < parts - 1:
            content.append({"type": "tool_use", "id": f"tu{i}-{p}", "name": "Bash",
                            "input": {"command": f"echo {word}{p}"}})
        lines.append({"timestamp": stamp, "type": "assistant", "uuid": f"a{i}-{p}",
                      "message": {"role": "assistant", "content": content}})
        if p < parts - 1:
            lines.append({"timestamp": stamp, "type": "user", "uuid": f"r{i}-{p}",
                          "message": {"role": "user", "content": [
                              {"type": "tool_result", "tool_use_id": f"tu{i}-{p}", "content": f"{word}{p}"}]}})
    return lines


def codex_turn(i, word, parts):
    stamp = f"2026-12-20T10:{i:02d}:00Z"
    lines = [{"timestamp": stamp, "type": "response_item", "payload": {
        "type": "message", "role": "user", "content": [{"type": "input_text", "text": f"ask {word}"}]}}]
    for p in range(parts):
        text = f"part{p} {word} {FILL}" if parts > 1 else f"reply {word}"
        lines.append({"timestamp": stamp, "type": "response_item", "payload": {
            "type": "message", "role": "assistant", "content": [{"type": "output_text", "text": text}]}})
        if p < parts - 1:
            lines.append({"timestamp": stamp, "type": "response_item", "payload": {
                "type": "function_call", "name": "shell", "call_id": f"c{i}-{p}",
                "arguments": json.dumps({"command": ["echo", f"{word}{p}"]})}})
            lines.append({"timestamp": stamp, "type": "response_item", "payload": {
                "type": "function_call_output", "call_id": f"c{i}-{p}", "output": f"{word}{p}"}})
    return lines


def label(chunk_text):
    return " ".join(chunk_text.split()[:2])


class Store:
    def __init__(self, project, kind="claude", name=None, sid=SID):
        self.project, self.kind, self.sid = project, kind, sid
        self.index_dir = project_index_dir(project)
        default = f"rollout-2026-12-20T10-00-00-{SID}" if kind == "codex" else SID
        self.path = project_archive_dir(project) / f"{name or default}.jsonl"

    def write(self, turns):
        make = codex_turn if self.kind == "codex" else claude_turn
        lines = [{"type": "session_meta", "payload": {"id": SID}}] if self.kind == "codex" else []
        for i, (word, parts) in enumerate(turns):
            lines.extend(make(i, word, parts))
        self.path.write_text("".join(json.dumps(x) + "\n" for x in lines), encoding="utf-8", newline="\n")

    def source(self):
        st = self.path.stat()
        return CallerTranscript(self.sid, self.path, st.st_mtime, st.st_size, "2026-12-20T11:00:00Z")

    @property
    def key(self):
        return query_tail_source_key(self.sid, self.path)

    def refresh(self, loop="live", policy=WHOLE):
        source = self.source()
        if loop == "oversize":
            return index_oversize_source(self.index_dir, source, policy=policy)
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(query_freshness, "caller_transcripts", lambda root: [source])
            return refresh_current_session(self.index_dir, self.project, policy=policy)

    def build(self):
        return _archive_and_build(self.project, None, False, incremental=False)

    def conn(self):
        path = self.index_dir / "index.db"
        conn = sqlite3.connect(path if path.exists() else self.index_dir / "recall.db")
        conn.row_factory = sqlite3.Row
        return conn

    def tail(self, key=None):
        """label -> (turn_index, id) of one generation's overlay rows, read from a connection of its own."""
        if not self.index_dir.exists():
            return {}
        conn = self.conn()
        try:
            rows = conn.execute(
                "SELECT id, turn_index, assistant_text FROM query_tail_chunks WHERE source_key = ? "
                "ORDER BY byte_offset, turn_index", (key or self.key,)).fetchall()
        finally:
            conn.close()
        return {label(r["assistant_text"]): (r["turn_index"], r["id"]) for r in rows}

    def cursor(self, key=None):
        if not self.index_dir.exists():
            return None
        conn = self.conn()
        try:
            row = conn.execute("SELECT * FROM query_tail_cursors WHERE source_key = ?",
                               (key or self.key,)).fetchone()
        finally:
            conn.close()
        return dict(row) if row is not None else None

    def expected(self, path=None):
        parse = parse_codex_transcript if self.kind == "codex" else parse_transcript
        return {label(c.assistant_text): c.turn_index for c in parse(path or self.path)}

    def wrong(self, key=None, path=None):
        """The overlay rows whose number differs from a whole parse of the same file."""
        want = self.expected(path)
        return {k: v[0] for k, v in self.tail(key).items() if want.get(k) != v[0]}

    def assert_numbers(self, key=None, path=None):
        tail = self.tail(key)
        assert tail, "no overlay rows to check"
        assert self.wrong(key, path) == {}
        return tail

    def release_step(self, cap=None):
        """One step written the way the last release wrote it: numbered from the last part, cursor row without the mark."""
        cursor = self.cursor() or {}
        observed = int(cursor.get("observed_complete_offset", 0))
        rewind = int(cursor.get("rewind_offset", 0))
        turn = int(cursor.get("rewind_turn_index", 0))
        data = self.path.read_bytes()
        end = len(data) if cap is None else observed + data[observed:observed + cap].rfind(b"\n") + 1
        assert end > observed
        parse = parse_codex_transcript if self.kind == "codex" else parse_transcript
        chunks = parse(self.path, start_offset=rewind, stop_offset=end, turn_index_start=turn,
                       session_id_override=self.sid)
        db = ShardedRecallDB.open(self.index_dir)
        try:
            db.replace_query_tail(
                source_key=self.key, session_id=self.sid, rewind_offset=rewind, chunks=chunks,
                cursor={
                    "transcript_path": str(self.path),
                    "observed_complete_offset": end,
                    "rewind_offset": chunks[-1].byte_offset,
                    "rewind_turn_index": chunks[-1].turn_index,
                    "source_size": len(data),
                    "source_mtime_ns": self.path.stat().st_mtime_ns,
                    "observed_prefix_sha256": hashlib.sha256(data[:end]).hexdigest(),
                    "suppresses_base": False,
                    "latest_projected_timestamp": chunks[-1].timestamp,
                    "last_attempt_at": "2026-12-20T11:00:00+00:00",
                    "last_success_at": "2026-12-20T11:00:00+00:00",
                },
            )
        finally:
            db.close()
        conn = self.conn()
        with conn:
            conn.execute(f"INSERT OR REPLACE INTO query_tail_cursors ({RELEASE_COLUMNS}) "
                         f"SELECT {RELEASE_COLUMNS} FROM query_tail_cursors WHERE source_key = ?", (self.key,))
        conn.close()
        return end

    def drift(self, upto):
        """A store the last release left behind: first step right, the next ones numbered too high."""
        self.write(STEPS[0])
        self.release_step()
        for turns in STEPS[1:upto]:
            self.write(turns)
            self.release_step()
        assert self.wrong(), "setup: the release's steps should have left drifted numbers"
        assert self.cursor().get("turn_numbers_proven", 0) == 0


@pytest.fixture
def make(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.chdir(project)
    monkeypatch.setattr(cli, "project_transcript_dirs", lambda *a, **k: [])
    monkeypatch.setattr(codex, "list_codex_transcripts", lambda *a, **k: [])
    project_archive_dir(project).mkdir(parents=True)
    return lambda kind="claude", name=None, sid=SID: Store(project, kind, name, sid)


@pytest.mark.parametrize("loop", ["live", "oversize"], ids=["T1-refresh", "T2-oversize"])
def test_each_refresh_numbers_turns_like_a_whole_parse(make, loop):
    # A single refresh passes with the fault in place: it reads from byte 0 at turn 0. The fault shows on the
    # second, which reads the split last turn again, so the row needs at least two.
    store = make()
    for turns in STEPS[:3]:
        store.write(turns)
        assert store.refresh(loop).state.value == "REFRESHED"
        store.assert_numbers()


def test_T3_one_refresh_in_several_steps(make):
    store = make()
    store.write(STEPS[2])
    policy = QueryFreshnessPolicy(age_threshold_seconds=0, byte_trigger=0, step_bytes=2000)
    assert store.refresh(policy=policy).state.value == "REFRESHED"
    store.assert_numbers()


def test_T4_an_id_shown_live_opens_the_same_turn_after_a_full_build(make):
    store = make()
    for turns in STEPS[:3]:
        store.write(turns)
        store.refresh()
    shown = {cid: word for word, (_, cid) in store.tail().items()}
    store.build()
    index = TranscriptIndex.load(store.index_dir)
    built = {}
    for i in range(len(index.chunks)):
        chunk = index._get_chunk(i)
        if chunk.turn_index >= 0:
            built[chunk.id] = label(chunk.assistant_text)
    assert {cid: built.get(cid) for cid in shown} == shown


@pytest.mark.parametrize("loop", ["live", "oversize"])
def test_T5_whole_turns_control(make, loop):
    store = make()
    for turns in STEPS[:3]:
        store.write([(w, 1) for w, _ in turns])
        store.refresh(loop)
        store.assert_numbers()


def test_T6_stored_start_names_the_first_part(make):
    store = make()
    store.write(STEPS[0])
    store.build()
    db = ShardedRecallDB.open(store.index_dir)
    try:
        extent = db.session_indexed_extent(SID)
    finally:
        db.close()
    assert extent["rewind_turn_index"] == store.expected()["part0 w1"]


def test_T7_codex_control(make):
    store = make("codex")
    for turns in STEPS[:3]:
        store.write(turns)
        store.refresh()
        store.assert_numbers()


def test_T8_a_transcript_that_fits_one_call_heals(make):
    store = make()
    store.drift(upto=2)
    store.write(STEPS[2])
    assert store.refresh().state.value == "REFRESHED"
    store.assert_numbers()
    assert store.cursor()["turn_numbers_proven"] == 1


def test_a_release_and_this_version_in_turn(make):
    store = make()
    store.drift(upto=2)
    store.write(STEPS[2])
    store.refresh()
    store.assert_numbers()
    assert store.cursor()["turn_numbers_proven"] == 1
    store.write(STEPS[3])
    store.release_step()
    assert store.cursor()["turn_numbers_proven"] == 0, "the release's row puts the mark back to 0"
    store.write(STEPS[4])
    store.refresh()
    store.assert_numbers()


def refuse_reading(monkeypatch, path):
    """Every open of this one file raises PermissionError, as a mode that forbids reading does; stat still answers.

    Not chmod: Windows reads a file whatever its mode, and so does root. Returns the list of refused opens.
    """
    target = os.path.normcase(os.path.abspath(path))
    refused = []

    def check(file):
        if isinstance(file, (str, bytes, os.PathLike)):
            if os.path.normcase(os.path.abspath(os.fsdecode(file))) == target:
                refused.append(file)
                raise PermissionError(errno.EACCES, "Permission denied", os.fsdecode(file))

    real_path_open, real_open, real_os_open = Path.open, builtins.open, os.open

    def path_open(self, *args, **kwargs):  # Path.read_bytes and read_text open through it
        check(self)
        return real_path_open(self, *args, **kwargs)

    def any_open(file, *args, **kwargs):  # the parsers' own open(path, "rb")
        check(file)
        return real_open(file, *args, **kwargs)

    def fd_open(file, *args, **kwargs):
        check(file)
        return real_os_open(file, *args, **kwargs)

    monkeypatch.setattr(Path, "open", path_open)
    monkeypatch.setattr(builtins, "open", any_open)
    monkeypatch.setattr(io, "open", any_open)
    monkeypatch.setattr(os, "open", fd_open)
    return refused


def test_b_an_unreadable_transcript_changes_nothing_and_says_so_once(make, caplog, monkeypatch):
    monkeypatch.setattr(query_freshness, "_UNREADABLE_SAID", set(), raising=False)
    store = make()
    store.drift(upto=2)
    before = (store.tail(), store.cursor())
    with monkeypatch.context() as patch:
        refused = refuse_reading(patch, store.path)
        with caplog.at_level(logging.INFO, logger="synapt.recall.query_freshness"):
            store.refresh()
            first = len(refused)
            store.refresh()
    assert (store.tail(), store.cursor()) == before
    assert first >= 1 and len(refused) > first, f"each refresh must meet the refusal: {first}, {len(refused)}"
    said = [r for r in caplog.records if SID in r.getMessage()]
    assert len(said) == 1, [r.getMessage() for r in caplog.records]


def test_c_too_long_to_heal_is_never_less_searchable_and_a_full_build_mends_it(make):
    store = make()
    store.drift(upto=3)
    store.write(LONG)
    reader = store.conn()  # a second connection, read between the steps

    def found():
        words = {w for w, _ in LONG}
        return {w for w in words if reader.execute(
            "SELECT 1 FROM query_tail_fts WHERE query_tail_fts MATCH ? LIMIT 1", (w,)).fetchone()}

    before = found()
    assert before
    for _ in range(40):
        result = store.refresh(policy=SMALL)
        now = found()
        assert before <= now, f"lost {before - now} after a step"
        before = now
        if result.state.value == "REFRESHED":
            break
    reader.close()
    assert store.cursor()["observed_complete_offset"] == store.path.stat().st_size
    store.build()
    index = TranscriptIndex.load(store.index_dir)
    built = {}
    for i in range(len(index.chunks)):
        chunk = index._get_chunk(i)
        if chunk.turn_index >= 0:
            built[label(chunk.assistant_text)] = chunk.turn_index
    assert built == store.expected()


RELEASE_SCRIPT = r"""
import sys
from pathlib import Path
from types import SimpleNamespace
import pytest
from synapt.recall import query_freshness
from synapt.recall.query_freshness import QueryFreshnessPolicy, refresh_current_session
from synapt.recall.resume import CallerTranscript
from synapt.recall.sharded_db import ShardedRecallDB

index_dir, project, path, sid = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]
db = ShardedRecallDB.open(index_dir)
assert db.load_query_tail_cursors(), "release reads no cursor"
assert db.load_query_tail_chunks([sid]), "release reads no rows"
db.close()
st = path.stat()
source = CallerTranscript(sid, path, st.st_mtime, st.st_size, "2026-12-20T11:00:00Z")
with pytest.MonkeyPatch.context() as patch:
    patch.setattr(query_freshness, "caller_transcripts", lambda root: [source])
    result = refresh_current_session(index_dir, project, policy=QueryFreshnessPolicy(age_threshold_seconds=0, byte_trigger=0))
print(result.state.value, result.reason)
assert result.state.value == "REFRESHED", result
"""


@pytest.mark.skipif(not os.environ.get("SYNAPT_RELEASE_PYTHON"),
                    reason="needs SYNAPT_RELEASE_PYTHON: a python with the last release installed")
def test_d_the_last_release_reads_and_writes_a_store_this_version_wrote(make, tmp_path):
    store = make()
    store.write(STEPS[1])
    store.refresh()
    assert store.cursor()["turn_numbers_proven"] == 1
    store.write(STEPS[2])
    script = tmp_path / "release_step.py"
    script.write_text(RELEASE_SCRIPT, encoding="utf-8")
    run = subprocess.run(
        [os.environ["SYNAPT_RELEASE_PYTHON"], "-I", str(script), str(store.index_dir), str(store.project),
         str(store.path), SID],
        capture_output=True, text=True, cwd=tmp_path, env={**os.environ, "HOME": os.environ["HOME"]})
    assert run.returncode == 0, run.stdout + run.stderr
    assert store.cursor()["turn_numbers_proven"] == 0
    store.write(STEPS[3])
    store.refresh()
    store.assert_numbers()


def test_old_store_gains_the_column_unproven(make):
    store = make()
    store.drift(upto=2)
    conn = store.conn()
    with conn:
        columns = {r[1] for r in conn.execute("PRAGMA table_info(query_tail_cursors)")}
        if "turn_numbers_proven" in columns:
            conn.execute("ALTER TABLE query_tail_cursors DROP COLUMN turn_numbers_proven")
    conn.close()
    store.write(STEPS[2])
    store.refresh()
    store.assert_numbers()
    assert store.cursor()["turn_numbers_proven"] == 1


def test_S1_build_lock_held_elsewhere_during_the_heal(make):
    store = make()
    store.write(STEPS[0])
    store.release_step()
    store.write(STEPS[1])
    store.release_step()
    assert store.wrong()
    store.write(STEPS[2])
    before = (store.tail(), store.cursor())
    holder = subprocess.Popen(
        [sys.executable, "-c",
         "import sys; from pathlib import Path; from synapt.recall.cli import _acquire_build_lock; "
         "fd = _acquire_build_lock(Path(sys.argv[1]), timeout=0); print('held' if fd is not None else 'no', "
         "flush=True); sys.stdin.read()", str(store.index_dir.parent)],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    try:
        assert holder.stdout.readline().strip() == "held"
        result = store.refresh("oversize")
    finally:
        holder.stdin.close()
        holder.wait()
    assert result.state.value == "BUSY"
    assert (store.tail(), store.cursor()) == before


def test_S2_a_stop_between_the_reading_and_the_writing(make, monkeypatch):
    store = make()
    store.drift(upto=2)
    store.write(STEPS[2])
    before = (store.tail(), store.cursor())
    real = RecallDB.replace_query_tail

    class Stop:
        @property
        def id(self):
            raise RuntimeError("stopped inside the write")

    def stopping(self, **kwargs):
        if kwargs["rewind_offset"] == 0:
            kwargs["chunks"] = [*kwargs["chunks"], Stop()]
        return real(self, **kwargs)

    monkeypatch.setattr(RecallDB, "replace_query_tail", stopping)
    store.refresh()
    assert (store.tail(), store.cursor()) == before
    monkeypatch.setattr(RecallDB, "replace_query_tail", real)
    store.refresh()
    store.assert_numbers()


def test_S3_release_and_this_version_in_turn_over_many_calls(make):
    store = make()
    store.write(STEPS[0])
    store.refresh()
    store.write(LONG)
    size = store.path.stat().st_size
    seen = []
    for n in range(60):
        if n % 2:
            store.release_step(cap=1500)
        else:
            store.refresh(policy=SMALL)
        seen.append(store.cursor()["observed_complete_offset"])
        if seen[-1] == size:
            break
    assert seen[-1] == size, seen
    assert seen == sorted(set(seen)), f"a call started again from byte 0: {seen}"


def test_S4_an_older_generation_is_kept_by_the_heal(make):
    older = make(name=f"{SID}-before-compaction")
    # Ids are per session and turn, so the turn the newest lacks sits past its last turn number.
    older.write([*((f"o{i}", 1) for i in range(12)), ("gone", 1)])
    older_result = older.refresh("oversize")
    assert "reply gone" in older.tail(), older_result
    store = make()
    store.write(STEPS[0])
    store.release_step()
    store.write(STEPS[1])
    store.release_step()
    assert store.wrong()
    store.write(STEPS[2])
    store.refresh("oversize")
    store.assert_numbers()
    assert "reply gone" in older.tail(), older_result


def test_S5_a_step_from_an_unmarked_cursor_stays_unmarked(make):
    store = make()
    store.drift(upto=2)
    store.write(LONG)
    store.refresh(policy=SMALL)
    assert store.cursor()["observed_complete_offset"] > 0
    assert store.cursor()["turn_numbers_proven"] == 0


# Smaller than STEPS[1] and every transcript after it: patched in for the heal's own bound.
BOUND = 2000


class Clock:
    """Stands in for time.monotonic in query_freshness: it stands still unless a row moves it."""

    def __init__(self, monkeypatch):
        self.now = 0.0
        monkeypatch.setattr(query_freshness, "time", SimpleNamespace(monotonic=lambda: self.now))


def on_heal_read(monkeypatch, act):
    """Run act() as the heal parses: the heal is the one parse from byte 0 with turn 0 in these rows."""
    real = query_freshness._parse_slice

    def parse(source, *, start, end, turn_index):
        if start == 0 and turn_index == 0:
            act(source.path)
        return real(source, start=start, end=end, turn_index=turn_index)

    monkeypatch.setattr(query_freshness, "_parse_slice", parse)


def hold_build_lock(store):
    holder = subprocess.Popen(
        [sys.executable, "-c",
         "import sys; from pathlib import Path; from synapt.recall.cli import _acquire_build_lock; "
         "fd = _acquire_build_lock(Path(sys.argv[1]), timeout=0); print('held' if fd is not None else 'no', "
         "flush=True); sys.stdin.read()", str(store.index_dir.parent)],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    assert holder.stdout.readline().strip() == "held"
    return holder


def rows_of(store, text):
    conn = store.conn()
    try:
        return conn.execute("SELECT COUNT(*) FROM query_tail_chunks WHERE source_key = ? AND assistant_text LIKE ?",
                            (store.key, text + "%")).fetchone()[0]
    finally:
        conn.close()


def test_W1_the_catchup_never_reads_a_file_over_the_heal_bound_whole(make, monkeypatch):
    store = make()
    store.drift(upto=2)
    store.write(STEPS[2])
    size = store.path.stat().st_size
    assert size > BOUND
    monkeypatch.setattr(query_freshness, "HEAL_BYTE_BOUND", BOUND, raising=False)
    monkeypatch.setattr(core, "project_transcript_dirs", lambda project: [store.path.parent])
    reads = []

    def recorded(name, span):
        real = getattr(query_freshness, name, None)
        if real is None:
            return

        def reader(*args, **kwargs):
            reads.append((name, *span(*args, **kwargs)))
            return real(*args, **kwargs)

        monkeypatch.setattr(query_freshness, name, reader)

    recorded("_complete_end", lambda path, start, proposed_end, hard_end: (start, max(proposed_end, hard_end)))
    recorded("_parse_slice", lambda source, *, start, end, turn_index: (start, end))
    recorded("_read_head", lambda path, size: (0, size))
    results = catchup_oversize_transcripts(store.project, store.index_dir, ceiling=0)
    assert [r for r in reads if r[1] == 0 and r[2] > BOUND] == [], reads
    assert store.cursor()["observed_complete_offset"] == size, results
    assert "reply w4" in store.tail()
    assert store.cursor()["turn_numbers_proven"] == 0


def test_W2_a_late_heal_is_kept_and_the_session_moves_on(make, monkeypatch):
    store = make()
    store.drift(upto=2)
    store.write(STEPS[2])
    clock = Clock(monkeypatch)

    def slow(path):
        clock.now += 1.0

    on_heal_read(monkeypatch, slow)
    tiny = QueryFreshnessPolicy(age_threshold_seconds=0, byte_trigger=0, wall_seconds=0.001)
    store.refresh(policy=tiny)
    store.refresh(policy=tiny)
    assert "reply w4" in store.tail()
    store.assert_numbers()


@pytest.mark.parametrize("over", [True, False], ids=["over-bound", "within-bound"])
def test_W3_build_lock_held_elsewhere_nothing_left_to_read_answers_as_dev(make, monkeypatch, over):
    store = make()
    store.drift(upto=2)
    if over:
        monkeypatch.setattr(query_freshness, "HEAL_BYTE_BOUND", BOUND, raising=False)
        assert store.path.stat().st_size > BOUND
    before = (store.tail(), store.cursor())
    asked = []
    real = query_freshness._acquire_build_lock

    def acquire(*args, **kwargs):
        asked.append(args)
        return real(*args, **kwargs)

    monkeypatch.setattr(query_freshness, "_acquire_build_lock", acquire)
    holder = hold_build_lock(store)
    try:
        result = store.refresh("oversize")
    finally:
        holder.stdin.close()
        holder.wait()
    assert result.state.value == "CURRENT", result
    assert (store.tail(), store.cursor()) == before
    if over:
        assert asked == [], "a file over the bound is no reason to ask for the build lock"


def test_W5_a_search_starts_the_heal_under_the_old_wall_when_its_own_second_is_spent(make, monkeypatch):
    store = make()
    store.drift(upto=2)
    store.write(STEPS[2])
    assert store.cursor()["turn_numbers_proven"] == 0
    monkeypatch.delenv("SYNAPT_QUERY_FRESHNESS_WALL_SECONDS", raising=False)
    clock = Clock(monkeypatch)
    real = query_freshness._heal_fits

    def fits(size, policy):
        # Asked before the build lock: the lock, the store's opening and the prefix spend two seconds after it.
        clock.now += 2.0
        return real(size, policy)

    monkeypatch.setattr(query_freshness, "_heal_fits", fits)
    store.refresh(policy=None)
    assert store.cursor()["turn_numbers_proven"] == 1
    store.assert_numbers()


def test_W4_one_catchup_call_starts_no_heal_once_the_wall_is_past(make, monkeypatch):
    stores = [make(), make(name=f"{SID}-b", sid=f"{SID}-b")]
    for store in stores:
        store.drift(upto=2)
        store.write(STEPS[2])
    before = [(s.tail(), s.cursor()) for s in stores]
    monkeypatch.setattr(core, "project_transcript_dirs", lambda project: [stores[0].path.parent])
    clock = Clock(monkeypatch)
    healed = []

    def slow(path):
        healed.append(path)
        if len(healed) == 1:
            clock.now += 9.5

    on_heal_read(monkeypatch, slow)
    real_key = query_freshness._source_key

    def key(source):
        # The wall passes as the next file's call begins, after the catch-up's own look at the time.
        if healed:
            clock.now += 1.0
        return real_key(source)

    monkeypatch.setattr(query_freshness, "_source_key", key)
    catchup_oversize_transcripts(stores[0].project, stores[0].index_dir, ceiling=0, overall_wall_seconds=10.0)
    marked = [s for s in stores if s.cursor()["turn_numbers_proven"] == 1]
    assert len(marked) == 1, [s.cursor()["turn_numbers_proven"] for s in stores]
    marked[0].assert_numbers()
    other = 1 - stores.index(marked[0])
    assert (stores[other].tail(), stores[other].cursor()) == before[other]


def test_W5_a_line_added_during_the_heal_is_found_by_the_next_call_once(make, monkeypatch):
    store = make()
    store.write(STEPS[3])
    grown = store.path.read_bytes()
    store.path.unlink()
    store.drift(upto=2)
    store.write(STEPS[2])
    asked = store.path.read_bytes()
    assert grown.startswith(asked)

    def grow(path):
        if path.stat().st_size == len(asked):
            with path.open("ab") as stream:
                stream.write(grown[len(asked):])

    on_heal_read(monkeypatch, grow)
    store.refresh()
    assert store.path.read_bytes() == grown
    assert store.cursor()["turn_numbers_proven"] == 1
    store.refresh()
    assert rows_of(store, "reply w6") == 1
    store.assert_numbers()


@pytest.mark.parametrize("how", ["raise", "cut"])
def test_W6_a_heal_read_cut_short_writes_nothing(make, monkeypatch, how):
    store = make()
    store.drift(upto=2)
    before = (store.tail(), store.cursor())

    def cut(path):
        if how == "raise":
            raise RuntimeError("the parse stopped")
        data = path.read_bytes()
        path.write_bytes(data[: data.rfind(b"\n", 0, len(data) // 2) + 1])

    on_heal_read(monkeypatch, cut)
    store.refresh()
    assert (store.tail(), store.cursor()) == before

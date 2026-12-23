"""Two sessions whose ids share the first 8 characters both stay in the store, whatever reads them first."""

import json

import pytest

from synapt.recall import cli, codex
from synapt.recall.cli import TURN_NAMES_KEY, _archive_and_build
from synapt.recall.core import TranscriptIndex, project_archive_dir, project_index_dir
from synapt.recall.query_freshness import QueryFreshnessPolicy, refresh_current_session
from synapt.recall.resume import CallerTranscript
from synapt.recall.sharded_db import ShardedRecallDB
from synapt.recall.sharding import split_monolithic_db

A = "019b4a10-1111-7000-8000-00000000000a"
B = "019b4a10-2222-7000-8000-00000000000b"
SHORT = "019b4a10"


@pytest.fixture(params=["codex", "claude"])
def store(request, tmp_path, monkeypatch):
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.chdir(project)
    monkeypatch.setattr(cli, "project_transcript_dirs", lambda *a, **k: [])
    monkeypatch.setattr(codex, "list_codex_transcripts", lambda *a, **k: [])
    project_archive_dir(project).mkdir(parents=True)
    return Store(project, request.param)


class Store:
    def __init__(self, project, kind):
        self.project, self.kind, self.index_dir = project, kind, project_index_dir(project)

    def write(self, sid, *words):
        codex_kind = self.kind == "codex"
        name = f"rollout-2026-12-20T10-00-00-{sid}" if codex_kind else sid
        path = project_archive_dir(self.project) / f"{name}.jsonl"
        lines = [{"type": "session_meta", "payload": {"id": sid}}] if codex_kind else []
        for i, word in enumerate(words):
            for role, text in (("user", f"ask {word}"), ("assistant", f"reply {word}")):
                stamp = f"2026-12-20T10:{i:02d}:0{int(role != 'user')}Z"
                if codex_kind:
                    block = {"type": f"{'in' if role == 'user' else 'out'}put_text", "text": text}
                    lines.append({"timestamp": stamp, "type": "response_item",
                                  "payload": {"type": "message", "role": role, "content": [block]}})
                else:
                    lines.append({"timestamp": stamp, "type": role, "uuid": f"{sid}-{i}-{role}",
                                  "message": {"role": role, "content": text}})
        # newline: the byte steps below count lines that end in "\n" alone
        path.write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8", newline="\n")
        return path

    def build(self, incremental=True):
        return _archive_and_build(self.project, None, False, incremental=incremental)

    def names(self):
        """id -> (last letter of the session id, word), read from the store; a double turn would fail here."""
        db = ShardedRecallDB.open(self.index_dir)
        try:
            turns = [c for c in db.load_chunks() if c.turn_index >= 0]
        finally:
            db.close()
        assert len({(c.session_id, c.turn_index) for c in turns}) == len(turns)
        return {c.id: (c.session_id[-1], c.user_text.split()[-1]) for c in turns}

    def live(self, sid, *words):
        path = self.write(sid, *words)
        stat = path.stat()
        source = CallerTranscript(sid, path, stat.st_mtime, stat.st_size, "2026-12-20T11:00:00Z")
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr("synapt.recall.query_freshness.caller_transcripts", lambda root: [source])
            policy = QueryFreshnessPolicy(age_threshold_seconds=0, byte_trigger=0)
            assert refresh_current_session(self.index_dir, self.project, policy=policy).state.value == "REFRESHED"

    def forget_the_mark(self):
        db = ShardedRecallDB.open(self.index_dir)
        db.delete_metadata(TURN_NAMES_KEY)
        db.close()


A_FIRST = {f"{SHORT}:t0": ("a", "alpha"), f"{B}:t0": ("b", "bravo"), f"{B}:t1": ("b", "beta")}


@pytest.mark.parametrize("incremental", [True, False])
def test_one_build_keeps_both(store, incremental):
    store.write(B, "bravo", "beta")
    store.write(A, "alpha")
    store.build(incremental)
    assert store.names() == A_FIRST


@pytest.mark.parametrize("last", [True, False])
def test_two_builds_a_first(store, last):
    store.write(A, "alpha")
    store.build()
    store.write(B, "bravo", "beta")
    store.build(incremental=last)
    assert store.names() == A_FIRST


@pytest.mark.parametrize("last", [True, False])
def test_two_builds_b_first_keeps_the_name_b_has(store, last):
    store.write(B, "bravo", "beta")
    store.build()
    store.write(A, "alpha")
    store.build(incremental=last)
    held = {f"{SHORT}:t0": ("b", "bravo"), f"{SHORT}:t1": ("b", "beta"), f"{A}:t0": ("a", "alpha")}
    assert store.names() == held
    store.write(A, "alpha", "amber")  # and it stays so as A grows
    store.build()
    store.write(B, "bravo", "beta", "blue")  # and as B grows
    store.build()
    assert store.names() == held | {f"{A}:t1": ("a", "amber"), f"{SHORT}:t2": ("b", "blue")}


@pytest.mark.parametrize("sharded", [False, True])
def test_a_live_session_hides_no_other_and_a_build_keeps_its_names(store, sharded):
    store.write(A, "alpha", "amber", "azure")
    store.build()
    if sharded:
        split_monolithic_db(store.index_dir)
    both = {f"{SHORT}:t{i}": ("a", w) for i, w in enumerate(("alpha", "amber", "azure"))}
    both[f"{B}:t0"] = ("b", "bravo")
    store.live(B, "bravo")
    assert store.names() == both
    both[f"{B}:t1"] = ("b", "beta")
    store.live(B, "bravo", "beta")
    assert store.names() == both
    for incremental in (True, False):
        store.build(incremental)
        assert store.names() == both


def test_two_live_sessions_side_by_side(store):
    store.index_dir.mkdir(parents=True)
    store.live(B, "bravo")
    store.live(A, "alpha")
    both = {f"{SHORT}:t0": ("b", "bravo"), f"{A}:t0": ("a", "alpha")}
    assert store.names() == both
    store.build()
    assert store.names() == both


@pytest.mark.parametrize("sharded", [False, True])
def test_a_plain_build_heals_an_old_store_once(store, sharded, capsys):
    store.write(A, "alpha")
    store.build()
    store.write(B, "bravo", "beta")
    with pytest.MonkeyPatch.context() as patch:  # what the old build did: B's first turn lost, B's file "done"
        patch.setattr("synapt.recall.core.settle_turn_names", _old_names)
        store.build()
    store.forget_the_mark()
    if sharded:
        split_monolithic_db(store.index_dir)
    assert store.names() == {f"{SHORT}:t0": ("a", "alpha"), f"{SHORT}:t1": ("b", "beta")}
    store.build()
    healed = {f"{SHORT}:t0": ("a", "alpha"), f"{B}:t0": ("b", "bravo"), f"{SHORT}:t1": ("b", "beta")}
    assert store.names() == healed  # B's stored turn keeps its name
    capsys.readouterr()
    store.build()
    assert "Up to date" in capsys.readouterr().out


def _old_names(chunks, named):
    for chunk in chunks:
        if chunk.turn_index >= 0:
            chunk.id = f"{chunk.session_id[:8]}:t{chunk.turn_index}"

def test_what_is_left_out_is_said(store, monkeypatch, capsys):
    monkeypatch.setattr("synapt.recall.core.settle_turn_names", _old_names)
    store.write(A, "alpha")
    store.write(B, "bravo", "beta")
    store.build()
    assert "1 turn(s) from 1 session(s) left out" in capsys.readouterr().out


def test_context_opens_by_either_name_and_the_results_print_one_that_works(store):
    store.write(A, "alpha")
    store.write(B, "bravo", "beta")
    store.build()
    index = TranscriptIndex.load(store.index_dir)
    by_short = index.read_turn_context(f"{SHORT}:t0")
    assert f"session {SHORT} turn 0" in by_short and by_short == index.read_turn_context(f"{A}:t0")
    assert f"session {B} turn 0" in index.read_turn_context(f"{B}:t0")
    if store.kind == "claude":  # a Codex turn opens with its first line only, today too
        assert "ask alpha" in by_short and "ask bravo" in index.read_turn_context(f"{B}:t0")
    assert "not found" in index.read_turn_context(f"{SHORT}:t1")
    assert f"session {B}] turn 0" in index.lookup("bravo")
    assert f"session {SHORT}] turn 0" in index.lookup("alpha")


def test_a_session_alone_keeps_its_short_name(store):
    store.write(A, "alpha", "amber")
    store.build()
    store.build(incremental=False)
    assert set(store.names()) == {f"{SHORT}:t0", f"{SHORT}:t1"}


def test_a_long_catch_up_asks_the_store_for_names_once(store, monkeypatch):
    """The list grows with the session, so asking at every step made a long catch-up quadratic."""
    from synapt.recall import query_freshness

    path = store.write(B, *(f"word{i}" for i in range(40)))
    store.index_dir.mkdir(parents=True, exist_ok=True)
    stat = path.stat()
    asked, real = [], ShardedRecallDB.names_beside
    monkeypatch.setattr(ShardedRecallDB, "names_beside", lambda db, ids: asked.append(ids) or real(db, ids))
    steps, parse = [], query_freshness._parse_slice
    monkeypatch.setattr(query_freshness, "_parse_slice", lambda *a, **k: steps.append(1) or parse(*a, **k))
    result = query_freshness.index_oversize_source(
        store.index_dir, CallerTranscript(B, path, stat.st_mtime, stat.st_size, ""),
        policy=QueryFreshnessPolicy(age_threshold_seconds=0, byte_trigger=0, step_bytes=512, byte_cap=10**9, wall_seconds=30.0),
    )
    assert result.remaining_bytes == 0 and len(steps) > 10
    assert len(asked) == 1
    assert len(store.names()) == 40


def test_names_written_by_another_process_between_two_steps_are_seen(store, monkeypatch):
    from synapt.recall import query_freshness

    path = store.write(B, *(f"word{i}" for i in range(20)))
    store.index_dir.mkdir(parents=True, exist_ok=True)
    stat, parse, steps = path.stat(), query_freshness._parse_slice, []

    def parse_then_another_writes(*args, **kwargs):
        steps.append(1)
        if len(steps) == 3:
            monkeypatch.setattr(query_freshness, "_parse_slice", parse)
            other = ShardedRecallDB.open(store.index_dir)  # a second connection
            chunk = parse(*args, **kwargs)[0]
            chunk.session_id, chunk.id, chunk.turn_index = A, f"{SHORT}:t15", 15
            other.replace_query_tail(
                source_key="another", session_id=A, rewind_offset=0, chunks=[chunk],
                cursor={"transcript_path": "x", "observed_complete_offset": 1, "rewind_offset": 0, "rewind_turn_index": 15,
                        "source_size": 1, "source_mtime_ns": 1, "observed_prefix_sha256": "", "suppresses_base": False,
                        "latest_projected_timestamp": "", "last_attempt_at": "", "last_success_at": ""})
            other.close()
        return parse(*args, **kwargs)

    monkeypatch.setattr(query_freshness, "_parse_slice", parse_then_another_writes)
    query_freshness.index_oversize_source(
        store.index_dir, CallerTranscript(B, path, stat.st_mtime, stat.st_size, ""),
        policy=QueryFreshnessPolicy(age_threshold_seconds=0, byte_trigger=0, step_bytes=512, byte_cap=10**9, wall_seconds=30.0),
    )
    names = store.names()
    assert names[f"{SHORT}:t15"][0] == "a" and names[f"{B}:t15"][0] == "b"
    assert len(names) == 21

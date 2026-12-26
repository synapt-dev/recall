"""Session overviews are cached under the generation the shards were opened from, never one read later.

A store split into shards keeps one cached session overview per shard in index.db, keyed on a generation's
name. If that name is read from CURRENT after the shards were opened, a build that publishes in between files
the older generation's overviews under the newer name: on disk, for every reader, until the next build
publishes again.
"""

from __future__ import annotations

import json
import sqlite3

import pytest

from synapt.recall.core import TranscriptChunk
from synapt.recall.generations import read_current_generation, rebuild_and_publish
from synapt.recall.sharded_db import ShardedRecallDB
from synapt.recall.storage import RecallDB


def _chunk(sid: str, text: str) -> TranscriptChunk:
    return TranscriptChunk(
        id=f"{sid}:t0", session_id=sid, timestamp="2026-09-03T10:00:00Z", turn_index=0,
        user_text=f"question: {text}", assistant_text=f"answer: {text}",
    )


def _overview(index_dir) -> list[str]:
    db = ShardedRecallDB.open_readonly(index_dir)
    try:
        return sorted(db.session_overview())
    finally:
        db.close()


@pytest.fixture
def index_dir(tmp_path):
    path = tmp_path / "index"
    path.mkdir()
    RecallDB(path / "index.db").close()
    rebuild_and_publish(path, [_chunk("old-quarry", "quarry")])
    return path


@pytest.mark.parametrize("opener", ["open", "open_readonly"])
def test_a_build_after_the_open_does_not_file_old_overviews_under_its_name(index_dir, opener):
    db = getattr(ShardedRecallDB, opener)(index_dir)
    try:
        new = rebuild_and_publish(index_dir, [_chunk("new-lantern", "lantern")])
        assert sorted(db.session_overview()) == ["old-quarry"], "the handle answers for the store it opened"
    finally:
        db.close()

    assert read_current_generation(index_dir) == new
    assert _overview(index_dir) == ["new-lantern"], (
        "the next question must see the new generation; the older one's overview was kept under its name"
    )
    assert _overview(index_dir) == ["new-lantern"]


def test_a_build_with_nothing_held_gives_the_new_overview_at_the_next_question(index_dir):
    assert _overview(index_dir) == ["old-quarry"]  # warms the cache for the first generation
    new = rebuild_and_publish(index_dir, [_chunk("new-lantern", "lantern")])
    assert _overview(index_dir) == ["new-lantern"]

    con = sqlite3.connect(index_dir / "index.db")
    try:
        cached = con.execute(
            "SELECT overview_json FROM shard_overview_cache WHERE generation_name = ?", (new,)
        ).fetchall()
    finally:
        con.close()
    assert [sorted(json.loads(row[0])) for row in cached] == [["new-lantern"]], (
        "a read-only open must still cache the overview, under the generation it opened"
    )


def test_save_chunks_caches_the_overview_under_the_generation_it_published(index_dir):
    db = ShardedRecallDB.open(index_dir)
    try:
        assert sorted(db.session_overview()) == ["old-quarry"]  # cached under the first generation
        db.save_chunks([_chunk("new-lantern", "lantern")])
        assert sorted(db.session_overview()) == ["new-lantern"]
    finally:
        db.close()
    assert _overview(index_dir) == ["new-lantern"]


def test_a_store_that_already_holds_a_wrong_entry_answers_right_at_the_first_question(index_dir):
    """The entry an earlier recall wrote: the older generation's overview under the live generation's name."""
    assert _overview(index_dir) == ["old-quarry"]  # caches the first generation's overview
    old = read_current_generation(index_dir)
    new = rebuild_and_publish(index_dir, [_chunk("new-lantern", "lantern")])
    version_before_this_change = 1
    con = sqlite3.connect(index_dir / "index.db")
    try:
        con.execute(
            "INSERT OR REPLACE INTO shard_overview_cache "
            "(generation_name, shard_name, schema_version, overview_json) "
            "SELECT ?, shard_name, ?, overview_json FROM shard_overview_cache WHERE generation_name = ?",
            (new, version_before_this_change, old),
        )
        con.commit()
        planted = con.execute(
            "SELECT COUNT(*) FROM shard_overview_cache WHERE generation_name = ? AND schema_version = ?",
            (new, version_before_this_change),
        ).fetchone()[0]
    finally:
        con.close()
    assert planted >= 1, "premise: the wrong entry is on disk"

    assert _overview(index_dir) == ["new-lantern"], "the wrong entry was read as the live generation's overview"
    assert read_current_generation(index_dir) == new, "premise: no build ran"


def _transcript(path, session_id: str, minute: int, words: str) -> None:
    lines = [{"type": "progress", "sessionId": session_id, "timestamp": f"2026-12-01T10:{minute:02d}:00.000Z"}]
    for i in range(2):
        lines.append({
            "type": "user", "message": {"role": "user", "content": f"{words} question {i}"},
            "sessionId": session_id, "uuid": f"{session_id}-u{i}",
            "timestamp": f"2026-12-01T10:{minute + i:02d}:10.000Z",
        })
        lines.append({
            "type": "assistant",
            "message": {"role": "assistant", "content": [{"type": "text", "text": f"{words} answer {i}"}]},
            "sessionId": session_id, "uuid": f"{session_id}-a{i}",
            "timestamp": f"2026-12-01T10:{minute + i:02d}:20.000Z",
        })
    path.write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")


def test_recall_sessions_lists_a_session_a_build_published_between_its_open_and_its_overview(
    tmp_path, monkeypatch
):
    """recall's own build and its own server call; nothing is patched but the moment of the build."""
    from synapt.recall import server
    from synapt.recall.cli import _archive_and_build
    from synapt.recall.sharding import split_monolithic_db

    monkeypatch.chdir(tmp_path)
    source = tmp_path / "source"
    source.mkdir()
    index_dir = tmp_path / ".synapt" / "recall" / "index"
    monkeypatch.setattr(server, "project_index_dir", lambda: index_dir)

    def build():
        _archive_and_build(tmp_path, source_dirs=[source], use_embeddings=False, incremental=False)

    _transcript(source / "s1.jsonl", "aaaaaaaa-0000-4000-8000-000000000001", 0, "quarry")
    build()
    split_monolithic_db(index_dir)
    _transcript(source / "s2.jsonl", "cccccccc-0000-4000-8000-000000000003", 10, "harbour")
    build()
    first = read_current_generation(index_dir)
    assert first is not None, "premise: a build on the split store publishes a generation"
    _transcript(source / "s3.jsonl", "bbbbbbbb-0000-4000-8000-000000000002", 30, "lantern")

    opened = ShardedRecallDB.open_readonly.__func__
    held = []

    def open_then_build(cls, directory, immutable=False):
        db = opened(cls, directory, immutable)
        if not held:
            held.append(True)
            build()
        return db

    monkeypatch.setattr(ShardedRecallDB, "open_readonly", classmethod(open_then_build))
    held_answer = server.recall_sessions()
    monkeypatch.setattr(ShardedRecallDB, "open_readonly", classmethod(opened))

    assert held and read_current_generation(index_dir) not in (None, first), "premise: the build published"
    assert "lantern" not in held_answer, f"premise: the held call answers for the store it opened:\n{held_answer}"
    for _ in range(2):
        answer = server.recall_sessions()
        assert "lantern" in answer and "harbour" in answer, f"the newest session is missing:\n{answer}"

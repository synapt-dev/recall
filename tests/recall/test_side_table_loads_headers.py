"""Opening a store reads the side table's headers, and a hit's text comes when the hit is shown.

The query tail holds what was said since the last full build. It was read whole at every open, on the ground that
it is small; on a store long without a build it is not (65,442 rows, about 400 MB, 26 seconds). The base chunks
were already read as headers, so these rows hold the tail to the same shape, and to the same answers as before.
"""

from __future__ import annotations

import pytest

from synapt.recall.core import TranscriptChunk, TranscriptIndex
from synapt.recall.storage import RecallDB


def _chunk(cid: str, sid: str, turn: int, user: str, assistant: str = "", agent_id: str | None = None, files=()):
    return TranscriptChunk(
        id=cid, session_id=sid, timestamp=f"2026-08-30T00:00:{turn:02d}Z", turn_index=turn,
        user_text=user, assistant_text=assistant, agent_id=agent_id, files_touched=list(files),
    )


TAIL = [
    _chunk("t0", "tail", 0, "the lantern question", "an ordinary reply"),
    _chunk("t1", "tail", 1, "the harbour question", "the harbour reply", files=["src/graph/repair.py"]),
    _chunk("t2", "tail", 2, "the secret harbour", "for one agent", agent_id="agent-b"),
    _chunk("t3", "tail", 3, "the meadow question", agent_id="agent-a"),
]
BASE = [_chunk("b0", "base", 0, "the quarry question"), _chunk("b1", "base", 1, "the orchard question")]


def _write_tail(db, chunks=TAIL):
    db.replace_query_tail(
        source_key="k", session_id="tail", rewind_offset=0, chunks=chunks,
        cursor={
            "transcript_path": "/none/source.jsonl", "observed_complete_offset": 1, "rewind_offset": 0,
            "rewind_turn_index": 0, "source_size": 1, "source_mtime_ns": 1, "observed_prefix_sha256": "digest",
            "latest_projected_timestamp": "", "last_attempt_at": "2026-08-30T00:00:00+00:00",
            "last_success_at": "2026-08-30T00:00:00+00:00", "suppresses_base": False,
        },
    )


@pytest.fixture(params=["monolithic", "sharded"])
def index_dir(request, tmp_path):
    path = tmp_path / "index"
    path.mkdir()
    main = path / ("recall.db" if request.param == "monolithic" else "index.db")
    db = RecallDB(main)
    if request.param == "monolithic":
        db.save_chunks(BASE)
    else:
        shard = RecallDB(path / "data_0001.db")
        shard.save_chunks(BASE)
        shard.close()
    _write_tail(db)
    db.close()
    return path


@pytest.fixture
def index(index_dir):
    index = TranscriptIndex.load(index_dir, use_embeddings=False)
    yield index
    index._db.close()


def _with_text(index) -> set[str]:
    return {c.id for c in index.chunks if c.user_text or c.assistant_text}


def test_no_chunk_carries_text_after_the_open(index):
    assert {c.id for c in index.chunks} == {"b0", "b1", "t0", "t1", "t2", "t3"}
    assert _with_text(index) == set()


def test_a_tail_refresh_reads_headers_too(index):
    index.lookup("harbour", agent_id="*")
    newer = TranscriptIndex.with_tail(index)
    assert newer is not None
    assert {c.id for c in newer.chunks} == {"b0", "b1", "t0", "t1", "t2", "t3"}
    assert _with_text(newer) == set()


def test_a_tail_hit_is_found_and_shown_with_its_text(index):
    shown = index.lookup("harbour", agent_id="*")
    assert "the harbour question" in shown and "the harbour reply" in shown
    assert "t3" not in _with_text(index), "a row no hit named was read"


def test_the_turn_before_a_side_table_hit_is_shown(index):
    """The turn before is read by its key, not as a hit, so nothing else has read its text."""
    assert "the lantern question" in index.lookup("harbour", agent_id="agent-a")


def test_a_header_names_its_owner(index):
    """Without the owner on the header, another agent's row would pass a filter that reads headers."""
    assert {c.id: c.agent_id for c in index.chunks}["t2"] == "agent-b"
    assert "the secret harbour" not in index.lookup("secret", agent_id="agent-a")
    assert "the secret harbour" in index.lookup("secret", agent_id="agent-b")


def test_another_agents_turn_is_not_shown_as_the_turn_before(index):
    shown = index.lookup("meadow", agent_id="agent-a")
    assert "the meadow question" in shown
    assert "secret" not in shown


@pytest.fixture
def no_single_reads(index, monkeypatch):
    """One query a row, each with a walk through its session, took 4.6 s for 20,000 rows; together 0.3 s."""
    def refuse(rowid):
        raise AssertionError(f"row {rowid} was read by itself")

    monkeypatch.setattr(index._db, "load_chunk_by_rowid", refuse)


def test_the_history_of_a_file_reads_the_rows_together(index, no_single_reads):
    assert "the harbour question" in index.lookup_files("repair.py")


def test_one_session_is_read_together_and_alone(index, no_single_reads):
    assert [c.user_text for c in index.session_tail("tail")] == [c.user_text for c in TAIL]
    assert _with_text(index) == {"t0", "t1", "t2", "t3"}


FOUR_WAYS = pytest.mark.parametrize("read", [
    pytest.param(lambda i: i._get_chunk(i._id_to_idx["t0"]).user_text, id="one-turn"),
    pytest.param(lambda i: i.session_tail("tail")[0].user_text, id="one-session"),
    pytest.param(lambda i: {s["session_id"]: s for s in i.list_sessions()}["tail"]["first_message"], id="session-list"),
    pytest.param(lambda i: i.lookup_files("repair.py"), id="file-history"),
])


@FOUR_WAYS
def test_a_turn_written_again_under_an_open_index_keeps_its_text(index_dir, index, read):
    """A server keeps an index for minutes; meanwhile another one refreshes a session, and its rows get new numbers."""
    main = next(p for p in (index_dir / "recall.db", index_dir / "index.db") if p.exists())
    other = RecallDB(main)
    before = other.query_tail_id_rowid_map()
    _write_tail(other)
    after = other.query_tail_id_rowid_map()
    other.close()
    assert before.keys() == after.keys() and not set(before.values()) & set(after.values())
    assert "the lantern question" in read(index) or "the harbour question" in read(index)


@FOUR_WAYS
def test_a_turn_a_build_took_into_the_base_keeps_its_text(index_dir, index, read):
    """The build deletes the side-table rows after the base has them. An index opened just before holds the old rows."""
    main = next(p for p in (index_dir / "recall.db", index_dir / "index.db") if p.exists())
    base = RecallDB(main if main.name == "recall.db" else index_dir / "data_0001.db")
    base.save_chunks(BASE + TAIL)
    base.close()
    other = RecallDB(main)
    other.clear_query_tail("k")
    assert not other.query_tail_id_rowid_map()
    other.close()
    assert "the lantern question" in read(index) or "the harbour question" in read(index)

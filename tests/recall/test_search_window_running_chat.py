"""A search with dates or an agent keeps what they allow while a chat is still running.

The store cuts its page first and drops the rows a running chat replaces or suppresses after the cut, so the page
it gives back can be short of the limit and still not be the end of the list.
"""

from __future__ import annotations

import pytest

from synapt.recall.core import TranscriptChunk, TranscriptIndex
from synapt.recall.storage import RecallDB

OLD = "2026-01-10T10:00:00Z"
NEW = "2026-06-10T10:00:00Z"
CROWD = 60
CURSOR = {"transcript_path": "x.jsonl", "observed_complete_offset": 1, "rewind_offset": 0, "rewind_turn_index": 0,
          "source_size": 1, "source_mtime_ns": 1, "observed_prefix_sha256": "", "last_attempt_at": "",
          "last_success_at": ""}


def _chunk(text: str, turn: int, stamp: str, session: str, agent: str | None = None) -> TranscriptChunk:
    return TranscriptChunk(
        id=f"{session}:t{turn}", session_id=session, timestamp=stamp, turn_index=turn,
        user_text=text, assistant_text="", agent_id=agent,
    )


def _crowd(agent: str | None) -> list[TranscriptChunk]:
    # The first five say the word most often, so they come first and fall inside the first page.
    return [_chunk("release " * (6 if n < 5 else 3) + f"note {n}", n, OLD, "old", agent) for n in range(CROWD)]


def _store(path, sharded: bool, suppress: bool | None, agent: str | None = None):
    """Sixty nearer lines outside the dates, one line inside, and a running chat over the crowd's session."""
    found = _chunk("release " + " ".join(f"filler{n}" for n in range(40)) + " lighthouse", 0, NEW, "found")
    crowd = _crowd(agent)
    main = RecallDB(path / "index.db")
    if not sharded:
        main.save_chunks([found, *crowd])
    replaced = [_chunk("a later word", n, OLD, "old", agent) for n in range(5)]
    if suppress is not None:
        main.replace_query_tail(source_key="k", session_id="old", rewind_offset=0, chunks=replaced,
                                cursor={**CURSOR, "suppresses_base": suppress})
    main.close()
    if sharded:
        for n, part in enumerate([[_chunk("a quiet line", 0, NEW, "quiet")], [found, *crowd]], start=1):
            shard = RecallDB(path / f"data_{n:04d}.db")
            shard.save_chunks(part)
            shard.close()
    return path


def _search(path, **kwargs) -> str:
    index = TranscriptIndex.load(path, use_embeddings=False)
    return index.lookup("release", max_chunks=5, half_life=0, **kwargs)


@pytest.mark.parametrize("sharded", [False, True], ids=["plain", "sharded"])
@pytest.mark.parametrize("suppress", [None, False, True], ids=["no-chat", "replaces", "suppresses"])
@pytest.mark.parametrize("depth", ["full", "concise"])
def test_a_window_keeps_a_line_while_a_chat_runs(sharded, suppress, depth, tmp_path):
    path = _store(tmp_path, sharded, suppress)
    assert "lighthouse" in _search(path, after="2026-03-01", depth=depth)


@pytest.mark.parametrize("sharded", [False, True], ids=["plain", "sharded"])
@pytest.mark.parametrize("suppress", [None, False, True], ids=["no-chat", "replaces", "suppresses"])
def test_an_agent_keeps_its_line_while_a_chat_runs(sharded, suppress, tmp_path):
    path = _store(tmp_path, sharded, suppress, agent="other")
    assert "lighthouse" in _search(path, agent_id="me")

"""A plain search finds a line although a running chat hides many better matches in front of it.

The store cuts its page first and drops the rows a running chat replaces or suppresses after the cut, so a page made
only of hidden rows came back empty while a visible line with the word was further down the list.
"""

from __future__ import annotations

import pytest

from synapt.recall.core import TranscriptChunk, TranscriptIndex
from synapt.recall.sharded_db import ShardedRecallDB
from synapt.recall.storage import RecallDB

OLD = "2026-01-10T10:00:00Z"
NEW = "2026-06-10T10:00:00Z"
CROWD = 60
CURSOR = {"transcript_path": "x.jsonl", "observed_complete_offset": 1, "rewind_offset": 0, "rewind_turn_index": 0,
          "source_size": 1, "source_mtime_ns": 1, "observed_prefix_sha256": "", "last_attempt_at": "",
          "last_success_at": ""}


def _chunk(text: str, turn: int, stamp: str, session: str) -> TranscriptChunk:
    return TranscriptChunk(
        id=f"{session}:t{turn}", session_id=session, timestamp=stamp, turn_index=turn,
        user_text=text, assistant_text="",
    )


def _store(path, sharded: bool, suppress: bool | None, crowded: bool = True, journal: bool = False):
    """Sixty old lines that say the word often, one that says it once, and a running chat hiding all sixty.

    With *journal* they are journal lines (a turn number below zero), the only ones a summary reads.
    """
    at = (lambda n: -1 - n) if journal else (lambda n: n)
    found = _chunk("release " + " ".join(f"filler{n}" for n in range(40)) + " lighthouse", at(0), NEW, "found")
    crowd = [_chunk("release " * 6 + f"crowdnote{n}", at(n), OLD, "old") for n in range(CROWD if crowded else 0)]
    path.mkdir(exist_ok=True)
    main = RecallDB(path / "index.db")
    if not sharded:
        main.save_chunks([found, *crowd])
    if suppress is not None:
        # The same ids as the crowd: when the chat does not suppress the old session, it replaces every line.
        later = [_chunk("a later word", at(n), OLD, "old") for n in range(CROWD)]
        main.replace_query_tail(source_key="k", session_id="old", rewind_offset=0, chunks=later,
                                cursor={**CURSOR, "suppresses_base": suppress})
    main.close()
    if sharded:
        for n, part in enumerate([[_chunk("a quiet line", 0, NEW, "quiet")], [found, *crowd]], start=1):
            shard = RecallDB(path / f"data_{n:04d}.db")
            shard.save_chunks(part)
            shard.close()
    return path


def _search(path, depth: str) -> str:
    index = TranscriptIndex.load(path, use_embeddings=False)
    return index.lookup("release", max_chunks=5, half_life=0, depth=depth)


@pytest.mark.parametrize("sharded", [False, True], ids=["plain", "sharded"])
@pytest.mark.parametrize("suppress", [False, True], ids=["replaces", "suppresses"])
@pytest.mark.parametrize("depth", ["full", "summary"])
def test_a_plain_search_finds_the_line_behind_hidden_rows(sharded, suppress, depth, tmp_path):
    # A summary found the line before the change too: it asks the store for every row. The row keeps it so.
    journal = depth == "summary"
    out = _search(_store(tmp_path / "hidden", sharded, suppress, journal=journal), depth)
    # What a store that never held the sixty lines answers, to the byte.
    assert out == _search(_store(tmp_path / "without", sharded, None, crowded=False, journal=journal), depth)
    assert "crowdnote" not in out
    assert "lighthouse" in out


@pytest.mark.parametrize("sharded", [False, True], ids=["plain", "sharded"])
@pytest.mark.parametrize("suppress", [False, True], ids=["replaces", "suppresses"])
@pytest.mark.parametrize("method", ["fts_search", "fts_search_raw", "fts_search_by_session"])
def test_each_word_search_of_the_store_looks_past_hidden_rows(sharded, suppress, method, tmp_path):
    db = ShardedRecallDB.open(_store(tmp_path, sharded, suppress))
    sessions = [["old", "found"]] if method == "fts_search_by_session" else []
    try:
        assert len(getattr(db, method)("release", *sessions, limit=5)) == 1
    finally:
        db.close()


@pytest.mark.parametrize("sharded", [False, True], ids=["plain", "sharded"])
def test_with_no_running_chat_the_old_lines_still_come_first(sharded, tmp_path):
    out = _search(_store(tmp_path, sharded, None), "full")
    assert "crowdnote" in out


def _asks(path, limit: int, crowd: int, hidden: int):
    """How long the pages are that a search asks the store for, with *hidden* of *crowd* better matches hidden."""
    path.mkdir(exist_ok=True)
    main = RecallDB(path / "index.db")
    main.save_chunks([_chunk("release " * (6 if n < hidden else 3) + f"note{n}", n, OLD, "old") for n in range(crowd)])
    main.replace_query_tail(source_key="k", session_id="old", rewind_offset=0, cursor={**CURSOR, "suppresses_base": False},
                            chunks=[_chunk("a later word", n, OLD, "old") for n in range(hidden)])
    main.close()
    db = ShardedRecallDB.open(path)
    asked, search = [], db._index.fts_search
    db._index.fts_search = lambda query, limit, **how: asked.append(limit) or search(query, limit=limit, **how)
    try:
        return asked, len(db.fts_search("release", limit=limit))
    finally:
        db.close()


@pytest.mark.parametrize("hidden, pages", [(0, [5]), (3, [5, 20]), (40, [5, 20, -1])], ids=["none", "few", "many"])
def test_a_few_hidden_rows_cost_one_longer_page_and_not_every_hit(hidden, pages, tmp_path):
    assert _asks(tmp_path, 5, 60, hidden) == (pages, 5)


@pytest.mark.parametrize("sharded", [False, True], ids=["plain", "sharded"])
@pytest.mark.parametrize("suppress", [False, True], ids=["replaces", "suppresses"])
@pytest.mark.parametrize("method", ["fts_search", "fts_search_by_session"])
def test_when_every_row_with_both_words_is_hidden_one_word_will_do(sharded, suppress, method, tmp_path):
    # One hidden line holds both words, the visible one holds "release" alone.
    db = ShardedRecallDB.open(_store(tmp_path, sharded, suppress))
    sessions = [["old", "found"]] if method == "fts_search_by_session" else []
    try:
        assert len(getattr(db, method)("release crowdnote7", *sessions, limit=5)) == 1
    finally:
        db.close()

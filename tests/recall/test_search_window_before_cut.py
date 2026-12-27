"""A search with dates, an agent or a summary keeps what they allow, even when many rows they leave out come first."""

from __future__ import annotations

import pytest

from synapt.recall.core import TranscriptChunk, TranscriptIndex
from synapt.recall.storage import RecallDB

OLD = "2026-01-10T10:00:00Z"
NEW = "2026-06-10T10:00:00Z"
CUT = "2026-03-01"
CROWD = 60

# (window, stamp of the line we look for, stamp of the crowd that comes first)
WINDOWS = [("after", NEW, OLD), ("before", OLD, NEW)]


def _chunk(text: str, turn: int, stamp: str, session: str = "s1", agent: str | None = None) -> TranscriptChunk:
    return TranscriptChunk(
        id=f"{session}:t{turn}", session_id=session, timestamp=stamp, turn_index=turn,
        user_text=text, assistant_text="", agent_id=agent,
    )


class _Vectors:
    """Made-up vectors: the question is (1, 0), so the first number of a line is how close in meaning it is."""

    dim = 2

    def embed_single(self, text):
        return [1.0, 0.0]


def _vec(close: float) -> list[float]:
    return [close, (1 - close**2) ** 0.5]


def _crowd(stamp: str, text: str) -> list[TranscriptChunk]:
    return [_chunk(f"{text} {n}", n + 1, stamp) for n in range(CROWD)]


def _search(chunks, query, tmp_path, close=None, db=True, **kwargs) -> str:
    if db:
        store = RecallDB(tmp_path / "index" / "recall.db")
        store.save_chunks(chunks)
        index = TranscriptIndex(chunks, use_embeddings=False, cache_dir=tmp_path, db=store)
        if close is not None:
            index._embed_provider = _Vectors()
            index._all_embeddings = {
                row["rowid"]: _vec(close[row["turn_index"]])
                for row in store._conn.execute("SELECT rowid, turn_index FROM chunks")
            }
    else:
        index = TranscriptIndex(chunks, use_embeddings=False)
        if close is not None:
            index._embed_provider = _Vectors()
            index._embeddings = [_vec(close[c.turn_index]) for c in index.chunks]
    return index.lookup(query, max_chunks=5, half_life=0, **kwargs)


def _meaning(found_at: str, crowd_at: str) -> tuple[list[TranscriptChunk], dict[int, float]]:
    chunks = [_chunk("the lighthouse keeper wrote a letter", 0, found_at), *_crowd(crowd_at, "an unrelated note")]
    close = {0: 0.5, **{n + 1: 0.99 for n in range(CROWD)}}
    return chunks, close


def _words(found_at: str, crowd_at: str) -> list[TranscriptChunk]:
    found = _chunk("release " + " ".join(f"filler{n}" for n in range(40)) + " lighthouse", 0, found_at)
    return [found, *_crowd(crowd_at, "release release release")]


@pytest.mark.parametrize(("window", "found_at", "crowd_at"), WINDOWS)
def test_a_window_keeps_a_line_found_by_meaning(window, found_at, crowd_at, tmp_path):
    chunks, close = _meaning(found_at, crowd_at)
    reply = _search(chunks, "guardian of a beacon", tmp_path, close=close, **{window: CUT})
    assert "lighthouse keeper" in reply


@pytest.mark.parametrize(("window", "found_at", "crowd_at"), WINDOWS)
def test_a_window_keeps_a_line_found_by_words(window, found_at, crowd_at, tmp_path):
    reply = _search(_words(found_at, crowd_at), "release", tmp_path, **{window: CUT})
    assert "lighthouse" in reply


@pytest.mark.parametrize("depth", ["full", "concise"])
@pytest.mark.parametrize(("window", "found_at", "crowd_at"), WINDOWS)
def test_a_window_fills_the_page_when_only_some_of_the_first_lines_are_inside(
    window, found_at, crowd_at, depth, tmp_path,
):
    """One line inside comes first, the crowd outside second, four more lines inside last: all five are found."""
    rows = [_chunk("harbour harbour harbour mark0x", 0, found_at, session="near")]
    rows += [_chunk(f"harbour harbour n{n}", n, crowd_at, session="crowd") for n in range(200)]
    rows += [
        _chunk("harbour " + " ".join(f"f{k}{n}" for n in range(40)) + f" mark{k}x", 0, found_at, session=f"far{k}")
        for k in range(1, 5)
    ]
    reply = _search(rows, "harbour", tmp_path, depth=depth, **{window: CUT})
    assert [k for k in range(5) if f"mark{k}x" in reply] == [0, 1, 2, 3, 4]


@pytest.mark.parametrize(("window", "found_at", "crowd_at"), WINDOWS)
def test_a_window_keeps_a_line_found_by_meaning_without_the_database(window, found_at, crowd_at, tmp_path):
    chunks, close = _meaning(found_at, crowd_at)
    reply = _search(chunks, "guardian of a beacon", tmp_path, close=close, db=False, **{window: CUT})
    assert "lighthouse keeper" in reply


@pytest.mark.parametrize(("window", "found_at", "crowd_at"), WINDOWS)
def test_a_window_with_a_session_limit_keeps_a_line_found_by_words(window, found_at, crowd_at, tmp_path):
    reply = _search(_words(found_at, crowd_at), "release", tmp_path, max_sessions=1, **{window: CUT})
    assert "lighthouse" in reply


@pytest.mark.parametrize(("window", "found_at", "crowd_at"), WINDOWS)
def test_a_window_with_a_session_limit_keeps_a_line_found_by_meaning(window, found_at, crowd_at, tmp_path):
    chunks, close = _meaning(found_at, crowd_at)
    reply = _search(chunks, "guardian of a beacon", tmp_path, close=close, max_sessions=1, **{window: CUT})
    assert "lighthouse keeper" in reply


def _linked(stamp_in: str, stamp_out: str, out_turn: int = 9, out_agent: str | None = None, in_turn: int = 0):
    found = [_chunk(f"release notes part {n}", in_turn - n if in_turn < 0 else n, stamp_in, session=f"s{n}") for n in range(3)]
    other = _chunk("a linked line about the harbour", out_turn, stamp_out, session="s9", agent=out_agent)
    return [*found, other], [(found[0].id, other.id, 0.99)]


def _search_linked(chunks, links, tmp_path, **kwargs) -> str:
    store = RecallDB(tmp_path / "index" / "recall.db")
    store.save_chunks(chunks)
    store.save_chunk_links(links)
    index = TranscriptIndex(chunks, use_embeddings=False, cache_dir=tmp_path, db=store)
    return index.lookup("release notes", max_chunks=5, half_life=0, **kwargs)


def test_a_stored_link_is_followed_without_a_window(tmp_path):
    chunks, links = _linked(NEW, OLD)
    assert "harbour" in _search_linked(chunks, links, tmp_path)


@pytest.mark.parametrize(("window", "inside", "outside"), WINDOWS)
def test_a_stored_link_does_not_bring_a_line_from_outside_the_window(window, inside, outside, tmp_path):
    chunks, links = _linked(inside, outside)
    reply = _search_linked(chunks, links, tmp_path, **{window: CUT})
    assert "release notes" in reply
    assert "harbour" not in reply


def test_a_stored_link_does_not_bring_a_line_of_another_agent(tmp_path):
    chunks, links = _linked(NEW, NEW, out_agent="someone-else")
    reply = _search_linked(chunks, links, tmp_path, agent_id="me")
    assert "release notes" in reply
    assert "harbour" not in reply


def test_a_stored_link_does_not_bring_a_turn_into_a_summary(tmp_path):
    chunks, links = _linked(NEW, NEW, out_turn=9, in_turn=-1)
    reply = _search_linked(chunks, links, tmp_path, depth="summary")
    assert "release notes" in reply
    assert "harbour" not in reply


# (filter, the line we look for, the crowd that comes first and that the filter leaves out)
SCOPES = [
    pytest.param({"agent_id": "me"}, {"turn": 0, "agent": "me"}, {"agent": "other"}, id="agent"),
    pytest.param({"depth": "summary"}, {"turn": -1}, {}, id="summary"),
]


def _scoped(text: str, found: dict, crowd: dict, crowd_text: str) -> list[TranscriptChunk]:
    return [
        _chunk(text, found["turn"], NEW, agent=found.get("agent")),
        *(_chunk(f"{crowd_text} {n}", n + 1, NEW, agent=crowd.get("agent")) for n in range(CROWD)),
    ]


def _scoped_meaning(found: dict, crowd: dict) -> tuple[list[TranscriptChunk], dict[int, float]]:
    chunks = _scoped("the lighthouse keeper wrote a letter", found, crowd, "an unrelated note")
    return chunks, {found["turn"]: 0.5, **{n + 1: 0.99 for n in range(CROWD)}}


def _scoped_words(found: dict, crowd: dict) -> list[TranscriptChunk]:
    text = "release " + " ".join(f"filler{n}" for n in range(40)) + " lighthouse"
    return _scoped(text, found, crowd, "release release release")


@pytest.mark.parametrize(("scope", "found", "crowd"), SCOPES)
def test_a_filter_keeps_a_line_found_by_meaning(scope, found, crowd, tmp_path):
    chunks, close = _scoped_meaning(found, crowd)
    assert "lighthouse keeper" in _search(chunks, "guardian of a beacon", tmp_path, close=close, **scope)


@pytest.mark.parametrize(("scope", "found", "crowd"), SCOPES)
def test_a_filter_keeps_a_line_found_by_words(scope, found, crowd, tmp_path):
    assert "lighthouse" in _search(_scoped_words(found, crowd), "release", tmp_path, **scope)


@pytest.mark.parametrize(("scope", "found", "crowd"), SCOPES)
def test_a_filter_keeps_a_line_found_by_meaning_without_the_database(scope, found, crowd, tmp_path):
    chunks, close = _scoped_meaning(found, crowd)
    assert "lighthouse keeper" in _search(chunks, "guardian of a beacon", tmp_path, close=close, db=False, **scope)


@pytest.mark.parametrize(("scope", "found", "crowd"), SCOPES)
def test_a_filter_with_a_session_limit_keeps_a_line_found_by_words(scope, found, crowd, tmp_path):
    assert "lighthouse" in _search(_scoped_words(found, crowd), "release", tmp_path, max_sessions=1, **scope)


def test_a_window_keeps_a_line_only_the_name_finds(tmp_path):
    chunks = [
        _chunk("when did Caroline play guitar " + " ".join(f"filler{n}" for n in range(40)), 0, NEW),
        _chunk("Caroline bought a guitar", 1, NEW),
        *(_chunk(f"Caroline guitar Caroline guitar Caroline guitar play {n}", n + 2, OLD) for n in range(CROWD)),
    ]
    assert "bought" in _search(chunks, "when did Caroline play guitar", tmp_path, after=CUT)


def test_a_window_keeps_a_line_with_the_word_at_the_end_of_a_sentence(tmp_path):
    chunks = [_chunk("we saw the lighthouse.", 0, NEW), *_crowd(OLD, "lighthouse. lighthouse. lighthouse.")]
    assert "we saw" in _search(chunks, "lighthouse", tmp_path, after=CUT)


def test_a_window_keeps_a_line_with_one_word_when_all_of_them_are_found_only_outside(tmp_path):
    chunks = [_chunk("the keeper went home", 0, NEW), _chunk("the lighthouse keeper", 1, OLD)]
    assert "went home" in _search(chunks, "lighthouse keeper", tmp_path, after=CUT)


@pytest.mark.parametrize("search", ["fts_search", "fts_search_raw", "fts_search_by_session"])
def test_a_sharded_search_without_a_limit_keeps_every_row(search, tmp_path, monkeypatch):
    from synapt.recall import sharding
    from synapt.recall.sharded_db import ShardedRecallDB

    monkeypatch.setattr(sharding, "SHARD_CHUNK_THRESHOLD", 30)
    chunks = [_chunk(f"pebble note {n}", n, f"2026-03-{1 + n % 28:02d}T10:00:00Z", session=f"s{n % 9}") for n in range(90)]
    (tmp_path / "index").mkdir()
    RecallDB(tmp_path / "index" / "index.db").close()
    db = ShardedRecallDB.open(tmp_path / "index")
    db.save_chunks(chunks)
    db.close()
    db = ShardedRecallDB.open(tmp_path / "index")
    assert len(db._data_dbs) > 1
    ask = {"fts_search": ("pebble",), "fts_search_raw": ("pebble",),
           "fts_search_by_session": ("pebble", [f"s{n}" for n in range(9)])}[search]
    assert len(getattr(db, search)(*ask, limit=-1)) == 90
    db.close()

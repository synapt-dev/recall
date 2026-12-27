"""after= and before= are read once, at the door, before anything is searched.

They were compared as text and never checked: before="yesterday" kept every turn and after="yesterday" none (a letter
sorts after every digit); 12/26/2026 was read by its month; a time with an offset was read as if it were UTC; and a
turn stored as 12:00:00.000Z sorted before a bound of 12:00:00Z. Now a day or a time is read, turned to UTC text that
sorts right against every stored form, and anything else is refused with one sentence and nothing searched.
"""

from __future__ import annotations

from argparse import Namespace
from datetime import datetime, timedelta, timezone
from unittest import mock
from unittest.mock import Mock, patch

import pytest

from synapt.recall import server
from synapt.recall.cli import cmd_search, cmd_sessions
from synapt.recall.core import TranscriptChunk, TranscriptIndex
from synapt.recall.server import recall_files, recall_search, recall_sessions, recall_timeline
from synapt.recall.storage import RecallDB

WORDS = "orbit digest"
SENTENCE = (
    "is not a date recall can read. Nothing was searched. "
    "Write a day as 2026-12-26 or a time as 2026-12-26T14:00:00Z; days are counted in UTC."
)

# One turn per session, so every door shows which turns a bound kept.
STAMPS = {
    "dec25": "2026-12-25T18:00:00.000Z",
    "early": "2026-12-26T09:00:00.000Z",
    "justbefore": "2026-12-26T11:59:59.999Z",
    "secbefore": "2026-12-26T11:59:59Z",
    "atms": "2026-12-26T12:00:00.000Z",
    "atz": "2026-12-26T12:00:00Z",
    "atoffset": "2026-12-26T12:00:00+00:00",
    "justafter": "2026-12-26T12:00:00.001Z",
    "secafter": "2026-12-26T12:00:01Z",
    "dec27": "2026-12-27T08:00:00.000Z",
}
AT_OR_AFTER = {"atms", "atz", "atoffset", "justafter", "secafter", "dec27"}
BEFORE_NOON = {"dec25", "early", "justbefore", "secbefore"}
BAD = [
    "yesterday", "today", "12/26/2026", "2026/12/26", "2026-12", "2026-3-1", "20261226", "2026-W52",
    "2026-02-30", "2026-12-26T25:00:00Z", "2026-12-26T14:00:00+25:00", "last week",
    "\u0662\u0660\u0662\u0666-\u0661\u0662-\u0662\u0666",  # digits of another script: a day of them would sort after every stored time
]


def _chunks() -> list[TranscriptChunk]:
    return [
        TranscriptChunk(
            id=f"sess-{name}:t0", session_id=f"sess-{name}", timestamp=ts, turn_index=0,
            user_text=f"What did orbit digest say? marker{name}x",
            assistant_text=f"orbit digest answer marker{name}x " + " ".join(f"{name}w{k}" for k in range(16)),
            files_touched=["src/orbit.py"],
        )
        for name, ts in STAMPS.items()
    ]


def _index(tmp_path) -> TranscriptIndex:
    chunks = _chunks()
    db = RecallDB(tmp_path / "recall.db")
    db.save_chunks(chunks)
    return TranscriptIndex(list(chunks), use_embeddings=False, cache_dir=tmp_path, db=db)


def _shown(text: str) -> set[str]:
    return {name for name in STAMPS if f"marker{name}x" in text or f"sess-{name}" in text}


def _search(tmp_path, **kw) -> str:
    index = _index(tmp_path)
    with (
        patch("synapt.recall.server._get_index", return_value=index),
        patch("synapt.recall.server.project_index_dir", return_value=None),
        patch("synapt.recall.server._query_freshness_line", return_value="Freshness: NOT_BOUND test"),
    ):
        return recall_search(WORDS, max_chunks=20, top_k=20, max_tokens=8000, half_life=0, threshold_ratio=0, **kw)


def _files(tmp_path, **kw) -> str:
    with patch("synapt.recall.server._get_index", return_value=_index(tmp_path)):
        return recall_files("orbit.py", max_chunks=20, max_tokens=8000, **kw)


def _sessions(tmp_path, monkeypatch, **kw) -> str:
    if not (tmp_path / "recall.db").exists():
        _index(tmp_path)._db.close()
    monkeypatch.setattr(server, "project_index_dir", lambda: tmp_path)
    return recall_sessions(max_sessions=50, **kw)


# Rows 1-2 (red on base): the words of a clock are refused at every tool, and nothing is searched.
@pytest.mark.parametrize("word", BAD)
@pytest.mark.parametrize("side", ["after", "before"])
def test_recall_search_refuses_what_it_cannot_read(tmp_path, word, side) -> None:
    with patch.object(TranscriptIndex, "lookup", side_effect=AssertionError("searched")):
        result = _search(tmp_path, **{side: word})
    assert result == f"Error: {word} {SENTENCE}"


@pytest.mark.parametrize("word", ["yesterday", "12/26/2026", "2026-02-30"])
def test_recall_files_sessions_and_timeline_refuse_too(tmp_path, monkeypatch, word) -> None:
    with patch.object(TranscriptIndex, "lookup_files", side_effect=AssertionError("searched")):
        assert _files(tmp_path, after=word) == f"Error: {word} {SENTENCE}"
    with patch("synapt.recall.resume.load_resume_index", side_effect=AssertionError("searched")):
        assert _sessions(tmp_path, monkeypatch, before=word) == f"Error: {word} {SENTENCE}"
    index = Mock()
    with patch("synapt.recall.server._get_index", return_value=index):
        assert recall_timeline(after=word) == f"Error: {word} {SENTENCE}"
    index._db.load_timeline_clusters.assert_not_called()


# Row 3 (red on base): the instant. A turn at that very instant is in after= and out of before=, stored with or without
# milliseconds or as +00:00; the turn a millisecond or a second either side is on its own side.
@pytest.mark.parametrize("bound", ["2026-12-26T12:00:00Z", "2026-12-26T12:00Z", "2026-12-26 12:00:00",
                                   "2026-12-26T12:00:00.000Z", "2026-12-26T06:00:00-06:00",
                                   "2026-12-26T13:30:00.000+01:30"])
def test_after_and_before_at_the_instant_through_recall_search(tmp_path, bound) -> None:
    assert _shown(_search(tmp_path, after=bound)) == AT_OR_AFTER
    assert _shown(_search(tmp_path, before=bound)) == BEFORE_NOON


def test_a_bound_with_milliseconds_through_recall_search(tmp_path) -> None:
    shown = _shown(_search(tmp_path, after="2026-12-26T12:00:00.001Z"))
    # "atz" is a millisecond too early and still shown: "Z" sorts behind ".", see the head of date_bound.py.
    assert shown == {"atz", "justafter", "secafter", "dec27"}


def test_the_instant_through_recall_files_and_sessions(tmp_path, monkeypatch) -> None:
    bound = "2026-12-26T06:00:00-06:00"
    assert _shown(_files(tmp_path, after=bound)) == AT_OR_AFTER
    assert _shown(_files(tmp_path, before=bound)) == BEFORE_NOON
    assert _shown(_sessions(tmp_path, monkeypatch, after=bound)) == AT_OR_AFTER
    assert _shown(_sessions(tmp_path, monkeypatch, before=bound)) == BEFORE_NOON


# Row 4: the docs line. after: from this day on, the day itself included. before: up to this day, the day itself not
# included. Days are UTC. Checked on each road.
def test_a_day_on_each_road(tmp_path, monkeypatch) -> None:
    on_26 = {"early", "justbefore", "secbefore", "atms", "atz", "atoffset", "justafter", "secafter"}
    assert _shown(_search(tmp_path, after="2026-12-26")) == on_26 | {"dec27"}
    assert _shown(_search(tmp_path, before="2026-12-26")) == {"dec25"}
    assert _shown(_files(tmp_path, after="2026-12-26", before="2026-12-27")) == on_26
    assert _shown(_sessions(tmp_path, monkeypatch, after="2026-12-27")) == {"dec27"}
    assert _shown(_sessions(tmp_path, monkeypatch, before="2026-12-26")) == {"dec25"}


def test_a_day_on_the_timeline(tmp_path) -> None:
    from synapt.recall.timeline import save_timeline_clusters

    index = _index(tmp_path)
    arcs = [
        {"cluster_id": f"arc-{name}", "topic": f"orbit marker{name}x", "session_ids": [f"sess-{name}"],
         "date_start": STAMPS[name], "date_end": STAMPS[name], "created_at": "x", "updated_at": "x"}
        for name in ("dec25", "early", "dec27")
    ]
    save_timeline_clusters(index._db, arcs)
    with (
        patch("synapt.recall.server._get_index", return_value=index),
        patch("synapt.recall.journal._journal_path", return_value=tmp_path / "journal.jsonl"),
        patch("synapt.recall.core.all_worktree_archive_dirs", return_value=[]),
    ):
        assert _shown(recall_timeline(after="2026-12-26")) == {"early", "dec27"}
        assert _shown(recall_timeline(before="2026-12-26")) == {"dec25"}
        assert _shown(recall_timeline(query="orbit", before="2026-12-26")) == {"dec25"}
        assert _shown(recall_timeline(after="2026-12-26T03:00:00-06:00")) == {"early", "dec27"}


# Row 5: what stays. A good day gives the answer it gave before; "" is left out, so a question's own words still set
# the dates.
def test_blank_is_left_out_and_the_question_still_sets_the_dates(tmp_path) -> None:
    now = datetime.now(timezone.utc)
    recent = (now - timedelta(days=7)).strftime("%Y-%m-%dT%H:%M:%S.000Z")
    old = (now - timedelta(days=90)).strftime("%Y-%m-%dT%H:%M:%S.000Z")
    chunks = [
        TranscriptChunk(id=f"s-{n}:t0", session_id=f"s-{n}", timestamp=ts, turn_index=0,
                        user_text="orbit digest question", assistant_text=f"orbit digest marker{n}x")
        for n, ts in (("recent", recent), ("old", old))
    ]
    db = RecallDB(tmp_path / "recall.db")
    db.save_chunks(chunks)
    index = TranscriptIndex(list(chunks), use_embeddings=False, cache_dir=tmp_path, db=db)
    with (
        patch("synapt.recall.server._get_index", return_value=index),
        patch("synapt.recall.server.project_index_dir", return_value=None),
        patch("synapt.recall.server._query_freshness_line", return_value="Freshness: NOT_BOUND test"),
    ):
        for kw in ({}, {"after": ""}, {"after": "", "before": "  "}):
            result = recall_search("what did orbit digest do last week", half_life=0, threshold_ratio=0, **kw)
            assert "markerrecentx" in result and "markeroldx" not in result, kw


def test_blank_reaches_lookup_as_none(tmp_path) -> None:
    with patch.object(TranscriptIndex, "lookup", return_value="") as lookup:
        _search(tmp_path, after="", before="")
    assert lookup.call_args.kwargs["after"] is None and lookup.call_args.kwargs["before"] is None


# Rows 6-7 (red on base): the commands refuse with the sentence and exit non-zero, before the index is opened.
def _search_args(tmp_path, **kw) -> Namespace:
    base = dict(index=str(tmp_path), query=WORDS, max_chunks=20, max_tokens=8000, max_sessions=None,
                after=None, before=None, profile=False, no_detect_contradictions=True)
    base.update(kw)
    return Namespace(**base)


@pytest.mark.parametrize("word", ["yesterday", "2026-12", "2026-02-30"])
def test_recall_search_command_refuses(tmp_path, capsys, word) -> None:
    _index(tmp_path)._db.close()
    with mock.patch.object(TranscriptIndex, "load", side_effect=AssertionError("searched")):
        with pytest.raises(SystemExit) as stop:
            cmd_search(_search_args(tmp_path, after=word))
    assert stop.value.code != 0
    assert capsys.readouterr().err.strip() == f"Error: {word} {SENTENCE}"


@pytest.mark.parametrize("word", ["today", "12/26/2026"])
def test_recall_sessions_command_refuses(tmp_path, capsys, word) -> None:
    _index(tmp_path)._db.close()
    with pytest.raises(SystemExit) as stop:
        cmd_sessions(Namespace(index=str(tmp_path), out=None, max_sessions=50, after=None, before=word))
    assert stop.value.code != 0
    assert capsys.readouterr().err.strip() == f"Error: {word} {SENTENCE}"


def test_the_commands_read_the_offset(tmp_path, capsys) -> None:
    index = _index(tmp_path)
    with mock.patch.object(TranscriptIndex, "load", return_value=index):
        cmd_search(_search_args(tmp_path, after="2026-12-26T06:00:00-06:00"))
    assert not _shown(capsys.readouterr().out) & BEFORE_NOON
    cmd_sessions(Namespace(index=str(tmp_path), out=None, max_sessions=50, after=None,
                           before="2026-12-26T06:00:00-06:00"))
    assert _shown(capsys.readouterr().out) == BEFORE_NOON


# The helper's own reads, written without datetime.fromisoformat so Python 3.10 reads the same.
@pytest.mark.parametrize("word, read", [
    ("2026-12-26", "2026-12-26"),
    (" 2026-12-26 ", "2026-12-26"),
    ("2026-12-26T14:00:00Z", "2026-12-26T14:00:00"),
    ("2026-12-26T14:00Z", "2026-12-26T14:00:00"),
    ("2026-12-26 14:00:00", "2026-12-26T14:00:00"),
    ("2026-12-26T08:00:00-06:00", "2026-12-26T14:00:00"),
    ("2026-12-26T23:30:00-0100", "2026-12-27T00:30:00"),
    ("2026-12-26T14:00:00.000Z", "2026-12-26T14:00:00"),
    ("2026-12-26T14:00:00.5Z", "2026-12-26T14:00:00.500"),
    ("2026-12-26T14:00:00.123456+00:00", "2026-12-26T14:00:00.123"),
    ("2024-02-29", "2024-02-29"),
    ("", None), ("   ", None), (None, None),
])
def test_read_bound_reads(word, read) -> None:
    from synapt.recall.date_bound import read_bound

    assert read_bound(word) == read


@pytest.mark.parametrize("word", BAD + ["2025-02-29", "2026-12-26T14:00:60Z", "2026-12-26t14:00:00z", "26-12-2026"])
def test_read_bound_refuses(word) -> None:
    from synapt.recall.date_bound import DateBoundError, read_bound

    with pytest.raises(DateBoundError) as refused:
        read_bound(word)
    assert str(refused.value) == f"Error: {word} {SENTENCE}"


# The dashboard's since refuses an unreadable date as --since does, instead of reading it as 1970.
def test_dashboard_since_refuses_what_it_cannot_read(tmp_path) -> None:
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from synapt.dashboard.app import create_app

    with patch("synapt.dashboard.app.channel_messages_json", return_value=[]) as read:
        client = TestClient(create_app(), base_url="http://127.0.0.1:8420")
        response = client.get("/api/messages/dev", params={"since": "yesterday"})
    assert response.status_code == 400
    assert "yesterday" in response.text
    read.assert_not_called()


@pytest.mark.parametrize(
    ("typed", "handed"),
    [
        ("2026-08-01T00:00:00-06:00", "2026-08-01T06:00:00+00:00"),
        ("2026-08-01T00:00:00.500Z", "2026-08-01T00:00:00.500+00:00"),
        ("2026-08-01T00:00", "2026-08-01T00:00:00+00:00"),
        ("2026-08-01", "2026-08-01"),
        ("", None),
    ],
)
def test_a_search_source_gets_a_time_with_its_zone_and_a_day_as_a_day(typed, handed, tmp_path):
    index = Mock(sessions={}, _last_diagnostics=None, _last_conflicts=[], _embedding_reason="")
    index.lookup.return_value = "a turn"
    with (
        patch.object(server, "_get_index", return_value=index),
        patch.object(server, "project_index_dir", return_value=tmp_path / "index"),
        patch("synapt.recall.live.search_live_transcript", return_value=""),
        patch("synapt.recall.source_index.search_registered_sources", return_value=[]) as sources,
    ):
        recall_search(WORDS, after=typed, before=typed)
    request = sources.call_args.args[0]
    assert (request.after, request.before) == (handed, handed)

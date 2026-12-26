"""A word at the end of a sentence is found, and comes after what the plain search finds.

The tables keep a full stop as part of the word before it.
"""
from __future__ import annotations

import json
import os
import re
import sqlite3
from datetime import datetime, timezone

import pytest

from synapt.recall import bm25, live, server, sharding, storage
from synapt.recall.core import TranscriptChunk, TranscriptIndex
from synapt.recall.sharded_db import ShardedRecallDB
from synapt.recall.source_index import (
    SOURCE_INDEX_SUPPORTED,
    DescriptorSourceAdapter,
    SourceAdmission,
    _fts_query,
    search_source,
    sync_source,
)
from synapt.recall.storage import RecallDB

STAMP = "2026-03-01T10:00:00+00:00"
FOUND = [
    ("the release.", "release"),
    ("the releases.", "release"),
    ("the release.", "releases"),
    ("this is v0.30.", "v0.30"),
    ("rename a_b.", "a_b"),
    ("on the 20th.", "20th"),
    ("the 20th is free", "20th."),
    ("open api_index.py.", "api_index.py"),
    # held before the change too
    ("a release today", "release"),
    ("many releases today", "release"),
    ("this is v0.30 now", "v0.30"),
    ("open api_index.py now", "api_index.py"),
    ("the release of notes", "release notes"),
    ("the release. All notes.", "release notes"),
]
NOT_FOUND = [
    ("this is v0.30.", "v0.3"),
    ("rename a_b.", "b"),
    ("rename a_b.", "ab"),
    ("the class.", "clas"),
    ("the release.", "lease"),
    ("the release.", "..."),
    ("the release.", ". .. ."),
]


def _chunk(text: str, turn: int = 0, stamp: str = STAMP, session: str = "s1") -> TranscriptChunk:
    return TranscriptChunk(id=f"{session}:t{turn}", session_id=session, timestamp=stamp, turn_index=turn, user_text=text, assistant_text="")


class _Vectors:
    """Made-up vectors: the question is (1, 0), so the first number of a line is how close in meaning it is."""

    dim = 2

    def embed_single(self, text):
        return [1.0, 0.0]


def _order(db, chunks, query, monkeypatch, tmp_path, close: dict[int, float] | None = None, **kwargs) -> list[int]:
    """The turns a search takes on, best first, before near duplicates are dropped for the reply."""
    db.save_chunks(chunks)
    index = TranscriptIndex(chunks, use_embeddings=False, cache_dir=tmp_path, db=db)
    if close is not None:
        index._embed_provider = _Vectors()
        index._all_embeddings = {
            row["rowid"]: [close[row["turn_index"]], (1 - close[row["turn_index"]] ** 2) ** 0.5]
            for row in db._conn.execute("SELECT rowid, turn_index FROM chunks") if row["turn_index"] in close
        }
    seen: list[list[int]] = []

    def note(top, *a, **k):
        seen.append([index.chunks[i].turn_index for i, _ in top])
        return ""

    monkeypatch.setattr(index, "_format_results", note)
    index.lookup(query, **kwargs)
    return seen[-1] if seen else []


def _node(text: str, key: str = "k1") -> dict:
    return {
        "id": key, "content": text, "category": "decision", "confidence": 0.9, "source_sessions": [],
        "created_at": STAMP, "updated_at": STAMP, "status": "active", "superseded_by": "", "tags": [],
    }


def _cluster(text: str, key: str = "c1") -> dict:
    return {
        "cluster_id": key, "topic": text, "cluster_type": "topic", "session_ids": ["s1"], "branch": None,
        "date_start": STAMP, "date_end": STAMP, "chunk_count": 1, "status": "active", "created_at": STAMP, "updated_at": STAMP,
    }


@pytest.fixture
def db(tmp_path):
    d = RecallDB(tmp_path / "index" / "recall.db")
    yield d
    d.close()


@pytest.mark.parametrize(("text", "query"), FOUND)
def test_found_in_a_transcript(db, text, query, monkeypatch, tmp_path):
    assert _order(db, [_chunk(text)], query, monkeypatch, tmp_path) == [0]


@pytest.mark.parametrize(("text", "query"), NOT_FOUND)
def test_not_found_in_a_transcript(db, text, query, monkeypatch, tmp_path):
    assert _order(db, [_chunk(text)], query, monkeypatch, tmp_path) == []


def test_a_word_with_plus_signs_is_found_beside_another_word(db, monkeypatch, tmp_path):
    chunks = [_chunk("the release is written in C++."), _chunk("the release is written in C++ mostly", 1)]
    assert _order(db, chunks, "release c++", monkeypatch, tmp_path) == [1, 0]


def test_found_in_knowledge(db):
    db.upsert_knowledge_node(_node("Never skip the release."))
    assert len(db.knowledge_fts_search("release")) == 1


def test_found_in_a_topic(db):
    db.save_chunks([_chunk("anything")])
    db.save_clusters([_cluster("the release.")], [("c1", "s1:t0", STAMP)])
    assert [cid for cid, _ in db.cluster_fts_search("release")] == ["c1"]


def test_found_in_the_newest_turns(db):
    db.replace_query_tail(
        source_key="source-s1", session_id="s1", rewind_offset=0, chunks=[_chunk("the release.")],
        cursor={
            "transcript_path": "/made-up/s1.jsonl", "observed_complete_offset": 1, "rewind_offset": 0, "rewind_turn_index": 0,
            "source_size": 1, "source_mtime_ns": 1, "observed_prefix_sha256": "digest", "suppresses_base": False,
            "latest_projected_timestamp": "", "last_attempt_at": STAMP, "last_success_at": STAMP,
        },
    )
    assert len(storage._sentence_end_rows(db.query_tail_fts_search_raw, "release", 5)) == 1


@pytest.mark.skipif(not SOURCE_INDEX_SUPPORTED, reason="descriptor adapter is POSIX-only: os.O_DIRECTORY unavailable")
def test_found_in_a_memory_file_after_the_plain_ones(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    (root / "doc.md").write_text("# Plan\n\nNever skip the release.\n", encoding="utf-8")
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        admission = SourceAdmission(
            source_id="src-a", scope_capability=b"cap", root_handle=fd, root_handle_id="root-a",
            admission_epoch=1, policy_epoch=1, path_disclosure="relative",
        )

        def open_store():
            return sqlite3.connect(tmp_path / "store.db")

        def authorize(candidate):
            return candidate.scope_capability == b"cap"

        def found(query, **k):
            return [r.content for r in search_source(admission, open_store, authorize, query, **k)]

        assert sync_source(admission, DescriptorSourceAdapter(), open_store, authorize).state == "complete"
        for query, hits in (("release", 1), ("releases", 1), ("skip release", 1), ("release elephants", 0), ("...", 0)):
            assert len(found(query)) == hits, query
        for n in range(3):
            (root / f"plain{n}.md").write_text(f"# Note {n}\n\nA release {'and more ' * n}today\n", encoding="utf-8")
        assert sync_source(admission, DescriptorSourceAdapter(), open_store, authorize).state == "complete"
        assert len(found("release")) == 4 and "Never skip" in found("release")[-1]
        assert not any("Never skip" in text for text in found("release", limit=3))
    finally:
        os.close(fd)


def test_a_memory_file_query_of_stops_alone_is_unchanged():
    assert _fts_query("...") == '"..."'


def test_every_word_is_still_needed(db, monkeypatch, tmp_path):
    chunks = [_chunk("the release. All notes."), _chunk("the release alone", 1), _chunk("release notes", 2)]
    assert _order(db, chunks, "release notes", monkeypatch, tmp_path) == [2, 0]


def test_one_word_is_not_enough_when_a_line_holds_them_all(db, monkeypatch, tmp_path):
    """The second search finds no more lines with both words; it must not go on to lines with one of them."""
    chunks = [_chunk("the release alone."), _chunk("the release.", 1), _chunk("release notes", 2)]
    assert _order(db, chunks, "release notes", monkeypatch, tmp_path) == [2]


def test_any_word_is_tried_when_no_line_holds_them_all(db, monkeypatch, tmp_path):
    chunks = [_chunk("a release today"), _chunk("the release.", 1), _chunk("nothing", 2)]
    assert _order(db, chunks, "release elephants", monkeypatch, tmp_path) == [0, 1]


def test_a_filler_word_at_the_end_of_the_question_brings_nothing(db, monkeypatch, tmp_path):
    chunks = [_chunk("the release."), _chunk("she put it there", 1)]
    assert _order(db, chunks, "release it.", monkeypatch, tmp_path) == [0]


def _many() -> list[TranscriptChunk]:
    return (
        [_chunk("we talked about the releases. then lunch", 0), _chunk("the release and the release again then lunch", 1)]
        + [_chunk(f"another release on day {n} with {'some ' * (n % 7)}words", n) for n in range(2, 60)]
        + [_chunk(f"nothing of note on day {n} with some words", n) for n in range(60, 200)]
    )


def test_the_lines_of_the_plain_search_keep_their_places(db, monkeypatch, tmp_path):
    """A rare form weighs more: one "releases." among many lines must not come before a line the plain search shows."""
    order = _order(db, _many(), "release", monkeypatch, tmp_path, max_chunks=50)
    turn = {row["rowid"]: row["turn_index"] for row in db._conn.execute("SELECT rowid, turn_index FROM chunks")}
    plain = [turn[rowid] for rowid, _ in db.fts_search("release", limit=500)]
    assert len(plain) == 59
    assert order == [*plain, 0]


def test_they_keep_their_places_across_shards(monkeypatch, tmp_path):
    """Each shard scores alone, and a later sort mixes them: the new line must stay last in the whole list."""
    monkeypatch.setattr(sharding, "SHARD_CHUNK_THRESHOLD", 70)
    (tmp_path / "index").mkdir()
    RecallDB(tmp_path / "index" / "index.db").close()
    db = ShardedRecallDB.open(tmp_path / "index")
    try:
        order = _order(db, _many(), "release", monkeypatch, tmp_path, max_chunks=50)
        assert len(db._data_dbs) > 1, "one shard only; this row would prove nothing"
        assert len(order) == 60 and order[-1] == 0
    finally:
        db.close()


def test_a_newer_line_still_comes_after_the_plain_ones(db, monkeypatch, tmp_path):
    """Age lowers a score: an old line of the plain search must not fall behind a new one found by its full stop."""
    chunks = [_chunk("a release today", 0, "2025-03-01T10:00:00+00:00"), _chunk("the release.", 1)]
    assert _order(db, chunks, "release", monkeypatch, tmp_path, half_life=30) == [0, 1]


@pytest.mark.parametrize(("stamp", "half_life"), [("1970-01-01T00:00:00+00:00", 14), ("2020-01-01T00:00:00+00:00", 0.1)])
@pytest.mark.parametrize(("kwargs", "close"), [({}, None), ({"max_sessions": 9}, None), ({}, {0: 0.9})], ids=["words", "by_session", "meaning"])
def test_a_very_old_line_is_shown_last(db, monkeypatch, tmp_path, stamp, half_life, kwargs, close):
    """Age takes the score of a very old line down to exactly zero."""
    chunks = [_chunk("a release today", 0, datetime.now(timezone.utc).isoformat(), "s2"), _chunk("the release.", 1, stamp)]
    assert _order(db, chunks, "release", monkeypatch, tmp_path, close, half_life=half_life, **kwargs) == [0, 1]


def test_a_weak_last_line_does_not_hide_the_new_one(db, tmp_path):
    """The reply drops lines far below the best one: the new line is judged by its own score, not by its place."""
    chunks = [
        _chunk("release, release and release", 0), _chunk("release " + "unrelated words here " * 400, 1),
        _chunk("never skip the releases.", 2), *(_chunk(f"nothing on day {n}", n) for n in range(3, 40)),
    ]
    db.save_chunks(chunks)
    reply = TranscriptIndex(chunks, use_embeddings=False, cache_dir=tmp_path, db=db).lookup("release", max_chunks=20)
    assert "release, release and release" in reply
    assert "never skip the releases." in reply


def test_with_embeddings_the_lines_of_today_keep_their_order(db, monkeypatch, tmp_path):
    """A short keyword list makes the merge trust embeddings more: the added lines must not make it look long."""
    chunks = [
        _chunk("a release today"), _chunk("the release.", 1), _chunk("all the releases.", 2),
        _chunk("shipping day", 3), _chunk("we went live", 4),
    ]
    close = {3: 0.9, 4: 0.8}
    now = _order(db, chunks, "release", monkeypatch, tmp_path, close)
    monkeypatch.setattr("synapt.recall.core._sentence_end_rows", lambda *a, **k: [])
    before = _order(db, chunks, "release", monkeypatch, tmp_path, close)
    assert before == [3, 4, 0]
    assert [turn for turn in now if turn in before] == before
    assert sorted(now) == [0, 1, 2, 3, 4]


def _sessions() -> list[TranscriptChunk]:
    return [
        _chunk("the release.", 0, "2026-03-04T10:00:00+00:00", "s4"), _chunk("a release today", 1, "2026-03-03T10:00:00+00:00", "s3"),
        _chunk("the releases.", 2, "2026-03-02T10:00:00+00:00", "s2"), _chunk("nothing here", 3, "2026-03-01T10:00:00+00:00", "s1"),
    ]


@pytest.mark.parametrize(("sessions", "turns"), [(1, [1]), (2, [1, 0]), (3, [1, 0, 2]), (9, [1, 0, 2])])
def test_a_search_of_the_newest_sessions(db, monkeypatch, tmp_path, sessions, turns):
    """A session the plain search shows keeps its place among the newest N; the others fill what is left."""
    order = _order(db, _sessions(), "release", monkeypatch, tmp_path, max_sessions=sessions, half_life=0)
    assert order[0] == 1 and sorted(order) == sorted(turns)


def test_a_full_list_costs_no_second_search_and_shows_no_new_line(db, monkeypatch, tmp_path):
    asked: list[str] = []
    real = db.fts_search_raw
    monkeypatch.setattr(db, "fts_search_raw", lambda q, limit=100: asked.append(q) or real(q, limit=limit))
    order = _order(db, _many(), "release", monkeypatch, tmp_path, max_chunks=5)
    assert order and 0 not in order
    assert asked == []


def test_saved_facts_keep_their_places(db):
    db.save_knowledge_nodes([_node("Never skip the releases.", "k1"), *(_node(f"release {'x ' * n}", f"k{n}") for n in range(2, 8))])
    ids = {row["rowid"]: row["id"] for row in db._conn.execute("SELECT rowid, id FROM knowledge")}
    found = db.knowledge_fts_search("release")
    scores = [score for _, score in found]
    assert len(found) == 7 and ids[found[-1][0]] == "k1"
    assert scores == sorted(scores, reverse=True) and scores[-1] > 0
    assert "k1" not in [ids[rowid] for rowid, _ in db.knowledge_fts_search("release", limit=3)]


def test_a_saved_fact_is_not_shown_twice(db):
    """No fact holds both words plainly, so any word will do; the second search then meets the same fact again."""
    db.save_knowledge_nodes([_node("skip the release. notes come later")])
    assert len(db.knowledge_fts_search("release notes")) == 1


def test_topics_keep_their_places(db):
    db.save_chunks([_chunk("anything")])
    db.save_clusters(
        [_cluster("the releases.", "c1"), *(_cluster(f"release {'x ' * n}", f"c{n}") for n in range(2, 8))], [("c1", "s1:t0", STAMP)],
    )
    found = db.cluster_fts_search("release")
    scores = [score for _, score in found]
    assert len(found) == 7 and found[-1][0] == "c1"
    assert scores == sorted(scores, reverse=True) and scores[-1] > 0


def test_a_saved_fact_that_ends_in_the_word_is_shown(tmp_path):
    db = RecallDB(tmp_path / "recall.db")
    try:
        db.save_chunks([_chunk("nothing about it")])
        db.save_knowledge_nodes([_node("Never skip the deploy.")])
        index = TranscriptIndex([_chunk("nothing about it")], use_embeddings=False, cache_dir=tmp_path, db=db)
        assert "Never skip the deploy." in index.lookup("deploy")
    finally:
        db.close()


def test_without_a_database_nothing_changes():
    """There a line is shown only if it scores near the best one, so counting more words would push lines of today out."""
    index = TranscriptIndex([_chunk("Never skip the deploy.")], use_embeddings=False)
    assert "Never skip" not in index.lookup("deploy") and "Never skip" in index.lookup("skip")


def _running(monkeypatch, tmp_path, text: str, query: str) -> str:
    path = tmp_path / "session.jsonl"
    turn = {"type": "user", "message": {"role": "user", "content": text}, "sessionId": "s1", "uuid": "u1", "timestamp": STAMP}
    path.write_text(json.dumps(turn) + "\n", encoding="utf-8")
    monkeypatch.setattr(live, "latest_transcript_path", lambda *a, **k: str(path))
    monkeypatch.setattr(live, "_cache", live._LiveCache())
    return live.search_live_transcript(query)


def test_found_in_the_running_session(monkeypatch, tmp_path):
    assert "Never skip the deploy." in _running(monkeypatch, tmp_path, "Never skip the deploy.", "deploy")


TWICE = "Never skip a release on Fridays; wait for the next release."
OTHERS = "owl tower river stone lamp garden bridge candle hammer kettle".split()


@pytest.mark.parametrize("others", [0, 5, 7, 8, 10])
def test_a_fact_that_shares_the_word_twice_is_still_shown(db, tmp_path, others):
    """The word plain and at a sentence end, in question and fact, counts as two shared words today. One is too few in a long question."""
    db.save_knowledge_nodes([_node(TWICE)])
    index = TranscriptIndex([_chunk("nothing about it")], use_embeddings=False, cache_dir=tmp_path, db=db)
    assert TWICE in index.lookup(" ".join(["release", *OTHERS[:others], "release."]))


@pytest.mark.parametrize("others", [0, 5, 7, 8, 10])
def test_a_running_line_that_shares_the_word_twice_is_still_shown(monkeypatch, tmp_path, others):
    """The same in the running session, where a line needs a score of 1.0: two shared words reach it, one does not."""
    assert TWICE in _running(monkeypatch, tmp_path, TWICE, " ".join(["release", *OTHERS[:others], "release."]))


def test_topics_and_tags_keep_their_words():
    assert bm25._tokenize("the release. v0.30.") == ["the", "release.", "v0.30."]
    assert bm25._search_tokens("the release. v0.30. a.b ...") == ["the", "release", "v0.30", "a.b"]


def test_the_forms_of_a_word():
    assert bm25._word_forms("release") == '("release" OR "release." OR "releases.")'
    assert bm25._word_forms("releases") == '("releases" OR "releases." OR "release.")'
    assert bm25._word_forms("v0.30") == '("v0.30" OR "v0.30.")'
    assert bm25._word_forms("class") == '("class" OR "class.")'


def _facts(db, tmp_path, facts: list[tuple[str, float]], query: str, **kwargs) -> list[str]:
    """The saved facts a search shows, best first; each is given as (text, how close in meaning)."""
    db.save_knowledge_nodes([_node(text, f"k{n}") for n, (text, _) in enumerate(facts)])
    close = {f"k{n}": near for n, (_, near) in enumerate(facts)}
    index = TranscriptIndex([_chunk("nothing about it")], use_embeddings=False, cache_dir=tmp_path, db=db)
    index._embed_provider = _Vectors()
    index._knowledge_embeddings = {
        rowid: [close[node["id"]], (1 - close[node["id"]] ** 2) ** 0.5]
        for rowid, node in db.knowledge_by_rowid(list(range(1, len(facts) + 1))).items()
    }
    index._ensure_knowledge_embeddings_loaded = lambda: None
    return [node["content"] for node in index._search_knowledge(query, **kwargs)]


NEAR = "Two people have to approve a rollout"


def test_a_fact_found_by_meaning_alone_is_not_lost_to_a_sentence_end(db, tmp_path):
    """When no fact holds the word plainly, one found by meaning is shown from 0.25 up, not only above 0.4."""
    assert _facts(db, tmp_path, [(NEAR, 0.30), ("Never skip the release.", 0.0)], "release") == [NEAR, "Never skip the release."]


def test_facts_of_today_keep_their_order_when_a_sentence_end_makes_the_list_three(db, tmp_path):
    """Two plain facts are a short list, so meaning counts double. The new one must not end that."""
    nearest, near = "a rollout waits until both have said yes", "two people have to approve a rollout"
    facts = [("release one", 0.0), ("release two more words here", 0.0), (near, 0.9), (nearest, 0.95)]
    today = _facts(db, tmp_path, facts, "release")
    assert today[:2] == [nearest, near] and len(today) == 4
    other = RecallDB(tmp_path / "other" / "recall.db")
    try:
        found = _facts(other, tmp_path, [*facts, ("Never skip the release.", 0.0)], "release")
    finally:
        other.close()
    assert found == [*today, "Never skip the release."]


def test_facts_gathered_about_a_name(db, tmp_path):
    """A question that gathers facts also asks by the name alone; the fact found by meaning stays there too."""
    found = _facts(db, tmp_path, [(NEAR, 0.30), ("Hiking is loved by melanie.", 0.0)], "which activities suit melanie",
                   query_entities={"melanie"}, intent="aggregation")
    assert found == [NEAR, "Hiking is loved by melanie."]


def test_facts_in_a_store_with_shards(tmp_path):
    (tmp_path / "index").mkdir()
    RecallDB(tmp_path / "index" / "index.db").close()
    db = ShardedRecallDB.open(tmp_path / "index")
    try:
        assert _facts(db, tmp_path, [(NEAR, 0.30), ("Never skip the release.", 0.0)], "release") == [NEAR, "Never skip the release."]
    finally:
        db.close()


def test_a_claim_is_not_flagged_against_a_fact_found_by_a_sentence_end(db, monkeypatch, tmp_path):
    """The flag names the first fact found, and confirming it replaces that fact: one last word in common is not enough."""
    db.save_knowledge_nodes([_node("Never skip the release.")])
    index = TranscriptIndex([_chunk("nothing about it")], use_embeddings=False, cache_dir=tmp_path, db=db)
    monkeypatch.setattr(server, "_get_index", lambda *a, **k: index)
    monkeypatch.setattr(server, "_invalidate_cache", lambda *a, **k: None)
    reply = server.recall_contradict(action="flag", claim="release notes are weekly")
    assert "free-text claim" in reply
    assert [row["old_node_id"] for row in db.list_pending_contradictions()] == [None]


def test_a_search_queues_no_conflict_for_a_fact_found_by_a_sentence_end(db, tmp_path):
    """Two unlike facts that are close in meaning are queued for review when a search shows both; the new one is only shown."""
    db.save_knowledge_nodes([_node("release one", "k1"), _node("Never skip the release.", "k2")])
    db.save_knowledge_embeddings({db.get_knowledge_rowid(key): [1.0, 0.0] + [0.0] * 382 for key in ("k1", "k2")})
    index = TranscriptIndex([_chunk("nothing about it")], use_embeddings=False, cache_dir=tmp_path, db=db)
    assert [node["id"] for node in index._search_knowledge("release")] == ["k1", "k2"]
    assert db.list_pending_contradictions() == []
    assert len(index._detect_co_retrieval_conflicts([dict(_node("release one", "k1")), dict(_node("Never skip the release.", "k2"))])) == 1


def test_a_sure_new_fact_pushes_no_unsure_one_out(db, tmp_path):
    """Facts are weighted by how sure they are, and some searches show only five: the new one must stay behind them all."""
    words = ("one", "two", "three", "four", "five")
    unsure = [{**_node(f"release {word}", f"k{word}"), "confidence": 0.3} for word in words]
    db.save_knowledge_nodes([*unsure, {**_node("Pin v1.3.8 for the release.", "new"), "confidence": 1.0}])
    index = TranscriptIndex([_chunk("nothing about it")], use_embeddings=False, cache_dir=tmp_path, db=db)
    found = index._search_knowledge("release")
    assert [node["id"] for node in found][5:] == ["new"]
    assert found[4]["score"] > found[5]["score"] > 0
    reply = index.lookup("release", max_knowledge=5)
    assert all(f"release {word}" in reply for word in words) and "v1.3.8" not in reply


def test_a_fact_too_far_in_meaning_today_comes_last_too(db, tmp_path):
    """Beside a plain hit, a fact 0.30 close is not shown today. Its sentence end shows it, but not at the place of its meaning."""
    facts = [("Never skip the release.", 0.30), ("release one", 0.0)]
    assert _facts(db, tmp_path, facts, "release") == ["release one", "Never skip the release."]


def _reply(folder, monkeypatch, query: str, near: dict[str, float] | None, sentence_ends: bool, kwargs: dict) -> list[str]:
    """The blocks of a reply, each with its text. Without *sentence_ends* it is the reply of the plain search alone."""
    with monkeypatch.context() as m:
        m.setenv("SYNAPT_DISABLE_BOOSTS", "1")  # a second search would weigh what the first one showed
        if not sentence_ends:
            m.setattr("synapt.recall.core._sentence_end_rows", lambda *a, **k: [])
            m.setattr(storage, "_sentence_end_rows", lambda *a, **k: [])
        index = TranscriptIndex.load(folder, use_embeddings=False)
        if near is not None:
            index._embed_provider = _Vectors()
            rows = {rowid: near.get(index.chunks[idx].id, 0.0) for rowid, idx in index._rowid_to_idx.items()}
            index._all_embeddings = {rowid: [v, (1 - v * v) ** 0.5] for rowid, v in rows.items()}
            index._ensure_embeddings_loaded = lambda: None
        reply = index.lookup(query, **{"max_tokens": 20000, **kwargs})
        index._db.close()
    return [block.strip() for block in re.split(r"^(?=--- )", reply, flags=re.M)[1:]]


def _both(folder, monkeypatch, chunks, near=None, facts=(), topics=(), links=(), query="release", **kwargs) -> tuple[list[str], list[str]]:
    """What the plain search shows, and what comes with the sentence ends. The first must be in the second, unchanged and in order."""
    db = RecallDB(folder / "recall.db")
    db.save_chunks(chunks)
    if facts:
        db.save_knowledge_nodes(list(facts))
    if topics:
        db.save_clusters([_cluster(text, key) for key, text, _ in topics], [(key, i, STAMP) for key, _, ids in topics for i in ids])
    if links:
        db.save_chunk_links(list(links))
    db.close()
    plain, both = (_reply(folder, monkeypatch, query, near, ends, kwargs) for ends in (False, True))
    assert [block for block in both if block in plain] == plain
    return plain, [block for block in both if block not in plain]


WORDS = "owl tower river stone lamp garden paper window bridge candle hammer kettle ladder mirror needle orchard pillow quarry".split()


def _line(n: int, session: str, turn: int, end: str) -> TranscriptChunk:
    """A line unlike all others, with *end* as "release" in its middle or "release." at its end."""
    a, b, c = (WORDS[(n * k + k) % len(WORDS)] + str(n) for k in (1, 5, 7))
    return _chunk(f"{a} {end} {b} {c}" if not end.endswith(".") else f"{a} {b} {c} {end}", turn, STAMP, session)


@pytest.mark.parametrize("kwargs", [{}, {"max_sessions": 9}], ids=["all", "by_session"])
def test_new_lines_do_not_lower_the_share_of_a_session(tmp_path, monkeypatch, kwargs):
    """The reply shares its room out by session. Three more sessions with one line each must not cut the first two down."""
    chunks = [_line(n, "aa" if n < 4 else "bb", 2 * n, "release") for n in range(7)]
    chunks += [_line(7 + n, session, 0, "release.") for n, session in enumerate(("cc", "dd", "ee"))]
    plain, new = _both(tmp_path, monkeypatch, chunks, max_chunks=10, **kwargs)
    assert len(plain) == 6 and len(new) == 3


@pytest.mark.parametrize("kwargs", [{}, {"max_sessions": 9}], ids=["all", "by_session"])
def test_a_linked_line_keeps_its_place(tmp_path, monkeypatch, kwargs):
    """A search also shows lines linked to the ones it finds, in the room that is left. The new ones take only what is left then."""
    chunks = [_line(n, f"a{n}", 0, "release") for n in range(3)]
    chunks += [_chunk("written elsewhere", 0, STAMP, "bb"), _chunk("told by another", 0, STAMP, "cc")]
    chunks += [_line(n, f"d{n}", 0, "release.") for n in range(3, 7)]
    links = [("a0:t0", "bb:t0", 0.9), ("a1:t0", "cc:t0", 0.9), ("d3:t0", "d4:t0", 0.9)]
    plain, new = _both(tmp_path, monkeypatch, chunks, links=links, max_chunks=6, **kwargs)
    assert len(plain) == 5 and new


def test_a_line_is_not_folded_into_a_topic_by_a_new_one(tmp_path, monkeypatch):
    """Two lines of one topic are shown as the topic. A new line must not turn one line of today into that."""
    chunks = [_line(0, "aa", 0, "release"), _line(1, "bb", 0, "release.")]
    plain, new = _both(tmp_path, monkeypatch, chunks, topics=[("c1", "shipping", ["aa:t0", "bb:t0"])])
    assert len(plain) == len(new) == 1


def test_the_turns_around_a_new_line_take_no_room(tmp_path, monkeypatch):
    chunks = [_line(n, session, 1, "release") for n, session in enumerate(("aa", "bb"))] + [_line(2, "cc", 1, "release.")]
    chunks += [_chunk(f"{WORDS[n]} asked", 0, STAMP, session) for n, session in enumerate(("aa", "bb", "cc"), 3)]
    plain, new = _both(tmp_path, monkeypatch, chunks, max_chunks=2, context=1)
    assert len(plain) == 4 and new


def _both_again(folder, monkeypatch, near=None, query="release", **kwargs) -> bool:
    plain, both = (_reply(folder, monkeypatch, query, near, ends, kwargs) for ends in (False, True))
    return bool(plain) and [block for block in both if block in plain] == plain


def test_the_sources_of_a_new_fact_take_no_room(tmp_path, monkeypatch):
    """A fact is shown with lines of its source. A new one is shown alone: reading its source would change lines of today."""
    chunks = [_line(0, "aa", 1, "release"), _chunk("never skip the smoke test", 0, STAMP, "aa"), _line(1, "bb", 0, "release")]
    facts = [{**_node("Never skip the release.", "new"), "source_sessions": ["aa"]}]
    plain, new = _both(tmp_path, monkeypatch, chunks, facts=facts)
    assert len(plain) == 2 and len(new) == 1 and "Never skip the release." in new[0]


def test_new_facts_come_after_the_lines(tmp_path, monkeypatch):
    """A sure fact scores above any line. A new one must not take the room of a line in a reply that is full."""
    chunks = [_line(n, f"s{n}", 0, "release") for n in range(3)]
    plain, new = _both(tmp_path, monkeypatch, chunks, facts=[_node("Never skip the release.")])
    assert len(plain) == 3 and len(new) == 1
    assert _both_again(tmp_path, monkeypatch, max_tokens=sum(len(block) // 4 for block in plain))


def test_a_source_of_a_fact_of_today_stays_with_it(tmp_path, monkeypatch):
    """A line that ends in the word may be the source of a fact shown today. It keeps that place."""
    chunks = [_line(0, "aa", 0, "release"), _line(1, "bb", 0, "release.")]
    facts = [{**_node(f"the release waits for {WORDS[2]}1 and {WORDS[10]}1", "k1"), "source_sessions": ["bb"]}]
    plain, new = _both(tmp_path, monkeypatch, chunks, facts=facts)
    assert len(plain) == 3 and new == []
    assert _both_again(tmp_path, monkeypatch, max_tokens=sum(len(block) // 4 for block in plain))


def test_a_turn_between_two_lines_keeps_its_place(tmp_path, monkeypatch):
    """With the turns around each line, one turn can stand beside a line of today and a new one. It belongs to the first."""
    monkeypatch.setenv("SYNAPT_MAX_PER_SESSION", "5")
    long = " ".join(f"{w}9" for w in WORDS)  # else it is dropped as too much like the turn before it
    chunks = [_chunk("release", 0, STAMP, "aa"), _chunk("asked about lunch", 1, STAMP, "aa"), _chunk(f"{long} release.", 2, STAMP, "aa")]
    chunks += [_line(2, "bb", 0, "release"), _chunk("talked of dinner", 1, STAMP, "bb"), *(_chunk(w, 0, STAMP, f"x{w}") for w in WORDS)]
    plain, new = _both(tmp_path, monkeypatch, chunks, context=1, threshold_ratio=0)
    assert len(plain) == 4 and "lunch" in plain[2] and "dinner" in plain[3] and len(new) == 1


def test_the_room_is_not_exceeded(tmp_path, monkeypatch):
    chunks = [_line(n, f"s{n}", 0, "release" if n < 1 else "release.") for n in range(9)]
    chunks += [_chunk(f"{word} here", 0, STAMP, f"x{word}") for word in WORDS]
    plain, new = _both(tmp_path, monkeypatch, chunks, max_chunks=3, max_sessions=20)
    assert len(plain) == 1 and len(new) == 2


def test_the_room_is_not_exceeded_with_the_turns_around(tmp_path, monkeypatch):
    chunks = [_line(0, "s0", 1, "release"), *(_line(n, f"s{n}", 1, "release.") for n in range(1, 12))]
    chunks += [_chunk(f"{WORDS[n]} asked", 0, STAMP, f"s{n}") for n in range(12)] + [_chunk(w, 0, STAMP, f"x{w}") for w in WORDS]
    plain, new = _both(tmp_path, monkeypatch, chunks, max_chunks=8, context=1)
    assert len(plain) + len(new) == 13


def test_links_do_not_exceed_the_room(tmp_path, monkeypatch):
    chunks = [_line(n, f"s{n}", 0, "release") for n in range(3)] + [_chunk("written elsewhere", 0, STAMP, "bb")]
    plain, new = _both(tmp_path, monkeypatch, chunks, links=[("s0:t0", "bb:t0", 0.9)], max_chunks=3, max_sessions=9)
    assert len(plain) == 3 and new == []


def test_the_newest_new_line_comes_first(db, monkeypatch, tmp_path):
    chunks = [_chunk("a release today"), _chunk("the release.", 1, "2026-02-01T10:00:00+00:00"), _chunk("the release.", 2)]
    assert _order(db, chunks, "release", monkeypatch, tmp_path, half_life=30, threshold_ratio=0) == [0, 2, 1]


def test_a_strong_new_line_hides_no_other_new_one():
    index = TranscriptIndex([_chunk("one"), _chunk("two", 1), _chunk("three", 2)], use_embeddings=False)
    assert index._weigh_added([(0, 1.0), (1, 10.0)], [(2, 2.0)], 0.3, 0, None) == [(1, 10.0), (0, 1.0)]


def test_a_weak_new_line_is_left_out(tmp_path, monkeypatch):
    """The reply leaves out what scores far below the best plain line. That holds for the new lines too."""
    chunks = [_chunk("release, release and release", 0, STAMP, "aa"), _chunk("filler words " * 900 + "release.", 0, STAMP, "bb")]
    chunks += [_chunk(f"{word} here", 0, STAMP, f"x{word}") for word in WORDS]
    assert _both(tmp_path, monkeypatch, chunks, threshold_ratio=0.9)[1] == []
    assert len(_reply(tmp_path, monkeypatch, "release", None, True, {"threshold_ratio": 0.0})) == 2


def test_a_topic_alone_is_shown_in_a_short_reply(tmp_path, monkeypatch):
    topics = [("c1", "all the releases.", ["aa:t0"])]
    plain, new = _both(tmp_path, monkeypatch, [_chunk("nothing", 0, STAMP, "aa")], topics=topics, depth="concise")
    assert plain == [] and len(new) == 1


@pytest.mark.parametrize("kwargs", [{"max_chunks": 3}, {"max_chunks": 3, "max_sessions": 9}], ids=["all", "by_session"])
def test_a_line_found_by_its_meaning_is_not_pushed_out(tmp_path, monkeypatch, kwargs):
    """A line close in meaning that also ends in the word would count twice, and pass lines found one way only."""
    chunks = [_line(0, "aa", 0, "release"), *(_line(n, f"b{n}", 0, "shipping") for n in range(1, 4))]
    chunks += [_line(n, f"d{n}", 0, "release.") for n in range(5, 8)]
    near = {"b1:t0": 0.9, "b2:t0": 0.85, "b3:t0": 0.8, "d5:t0": 0.95, "d6:t0": 0.65, "d7:t0": 0.6}
    plain, _ = _both(tmp_path, monkeypatch, chunks, near=near, threshold_ratio=0, **kwargs)
    assert len(plain) >= 3


def test_a_line_of_today_gets_no_longer(tmp_path, monkeypatch):
    """A line is shown with the question before it when that turn has been read. Reading it for its sentence end must not count."""
    chunks = [_line(0, "aa", 0, "release."), _line(1, "aa", 1, "release")]
    plain, new = _both(tmp_path, monkeypatch, chunks)
    assert len(plain) == len(new) == 1


def test_a_short_reply_keeps_its_topics_and_facts(tmp_path, monkeypatch):
    """The short reply is facts, then topics, in little room. The new ones come after both."""
    topics = [("c1", "release one", ["aa:t0"]), ("c2", "release two", ["aa:t0"]), ("c3", "release three", ["aa:t0"]), ("c4", "all the releases.", ["aa:t0"])]
    facts = [_node("release four", "k1"), _node("Never skip the release.", "k2")]
    plain, new = _both(tmp_path, monkeypatch, [_chunk("nothing here", 0, STAMP, "aa")], topics=topics, facts=facts, depth="concise")
    assert len(plain) == 4 and len(new) == 2
    assert _both_again(tmp_path, monkeypatch, depth="concise", max_tokens=sum(len(block) for block in plain) // 4 + 4)


def test_a_short_reply_still_finds_topics_by_their_lines(tmp_path, monkeypatch):
    """When no topic holds the word plainly, the topics of the lines that do are shown. One ending in it must not stop that."""
    topics = [("c1", "shipping", ["aa:t0"]), ("c2", "all the releases.", ["bb:t0"])]
    plain, new = _both(tmp_path, monkeypatch, [_line(0, "aa", 0, "release"), _chunk("nothing", 0, STAMP, "bb")], topics=topics, depth="concise")
    assert len(plain) == len(new) == 1

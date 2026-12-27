"""A search with dates or a session limit answers as a store that holds only the turns inside the window would.

Each row is a made-up store. A is a day; "old" turns lie before it and "new" ones on or after it. The rule for every
row: ask the same question of a second store that holds ONLY the turns inside the window (its topics cut down to those
turns, the saved facts kept whole); the same members must come. Members are compared, not order. A member is a turn
(each turn carries its own tag word, so it is seen wherever its words are shown: a hit, a topic's words, the "User
previously asked" line, a neighbour from context=, a fact's source snippet), a topic, or a saved fact.

The window, written out once (``_window``): the dates first; then, with max_sessions, the newest N sessions that have
anything inside the dates (without dates, the newest N sessions whether they match or not); with agent_id, the same
over that agent's sessions only. Some rows also name what must come (``must``) or that nothing comes, and then the
empty answer must name every limit that was on.
"""

from __future__ import annotations

import random
import re
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import pytest

from synapt.recall import sharding
from synapt.recall.core import TranscriptChunk, TranscriptIndex
from synapt.recall.sharded_db import ShardedRecallDB
from synapt.recall.storage import RecallDB

SEED = 20261228
WORD = "quartz"
A_DAY = 40
NOW = datetime(2026, 6, 1, tzinfo=timezone.utc)
FILLER = "amber birch cedar delta ember fjord grove harbor island juniper kettle lantern meadow".split()
LENGTH = 10
TAG = re.compile(r"\b(zz(?:s\d\dt[0-9j]|fact\d))\b")
TOPIC = re.compile(r"^--- \[cluster: .*\((\w+)\) ---$", re.M)


def _stamp(day: int, turn: int) -> str:
    return f"{_date(day)}T{(19 if turn < 0 else 10 + turn):02d}:00:00Z"


def _date(day: int) -> str:
    return datetime.fromordinal(datetime(2026, 1, 1).toordinal() + day).strftime("%Y-%m-%d")


A = _date(A_DAY)
OLD = [3 + n for n in range(30)]  # days before A
NEW = [A_DAY + 1 + n for n in range(10)]  # days after A


def _tag(sid: str, turn: int) -> str:
    return f"zz{sid}t{'j' if turn < 0 else turn}"


def _old_strong(count: int = 10, first: int = 0) -> dict:
    """``count`` old chats of six strong turns each: 60 strong old turns by default."""
    return {f"s{first + n:02d}": [(OLD[n], 4 + n % 3)] * 6 for n in range(count)}


# A chat is a list of (day, strength) per turn. Strength is how often the query word comes; "dot" is once, next to a
# full stop only; "ledger" is the saved fact's words without the query word. journals: {chat: strength} adds a journal
# entry to that chat. Topics: (id, matches the query word, [turn ids]).
def _row(chats, ask, *, topics=(), facts=(), journals=None, depth="full", must=(), gone=(), empty=None, chunks=3):
    return {"chats": chats, "ask": ask, "topics": topics, "facts": facts, "journals": journals or {},
            "depth": depth, "must": must, "gone": gone, "empty": empty, "chunks": chunks}


def _cross(sid: str, old: int, new: int, strength_old=5, strength_new=1) -> dict:
    """One chat across A: ``old`` turns the day before it, ``new`` turns the day after."""
    return {sid: [(A_DAY - 1, strength_old)] * old + [(A_DAY + 1, strength_new)] * new}


ROWS = {
    # WORDS
    "words/after": _row({**_old_strong(), "s20": [(NEW[0], 1)]}, {"after": A}, must=["zzs20t0"]),
    "words/after-full-stop": _row({**_old_strong(), "s20": [(NEW[0], "dot")]}, {"after": A}, must=["zzs20t0"]),
    "words/before": _row({**{f"s{20 + n:02d}": [(NEW[n], 4 + n % 3)] * 6 for n in range(10)}, "s00": [(OLD[0], 1)]},
                         {"before": A}, must=["zzs00t0"]),
    "words/cross-chat-max1": _row({**_old_strong(), **_cross("s20", 3, 3)}, {"after": A, "max_sessions": 1}),
    "words/max2-only-old-matches": _row({"s00": [(OLD[0], 5)] * 6, **{f"s{n:02d}": [(OLD[n], 0)] * 3 for n in range(1, 12)}},
                                        {"max_sessions": 2}, empty="max"),
    "words/max2-six-then-answer": _row({**_old_strong(8), "s20": [(NEW[0], 1)], "s21": [(NEW[1], 5)] * 6},
                                       {"max_sessions": 2}, must=["zzs20t0"], chunks=8),
    # TOPICS AT FULL DEPTH: one topic of 2 new and 3 old turns
    "topic-full/after": _row({**_old_strong(4), "s10": [(OLD[10], 3)] * 3, "s20": [(NEW[0], 2)] * 2},
                             {"after": A}, topics=[("tq", True, ["s10:0", "s10:1", "s10:2", "s20:0", "s20:1"])]),
    "topic-full/max1": _row({**_old_strong(4), "s10": [(OLD[10], 3)] * 3, "s20": [(NEW[0], 2)] * 2},
                            {"max_sessions": 1}, topics=[("tq", True, ["s10:0", "s10:1", "s10:2", "s20:0", "s20:1"])]),
    # CONCISE
    "concise/new-and-old-topic-after": _row(
        {"s00": [(OLD[0], 4)] * 3, "s20": [(NEW[0], 1)] * 3}, {"after": A}, depth="concise",
        topics=[("told", True, ["s00:0", "s00:1", "s00:2"]), ("tnew", True, ["s20:0", "s20:1", "s20:2"])], must=["tnew"]),
    "concise/new-and-old-topic-before": _row(
        {"s00": [(OLD[0], 1)] * 3, "s20": [(NEW[0], 4)] * 3}, {"before": A}, depth="concise",
        topics=[("told", True, ["s00:0", "s00:1", "s00:2"]), ("tnew", True, ["s20:0", "s20:1", "s20:2"])], must=["told"]),
    "concise/only-old-topics": _row(
        {"s00": [(OLD[0], 4)] * 3, "s20": [(NEW[0], 0)] * 3}, {"after": A}, depth="concise",
        topics=[("told", True, ["s00:0", "s00:1", "s00:2"]), ("tnew", False, ["s20:0", "s20:1", "s20:2"])], empty="dates"),
    "concise/20-old-1-new": _row(
        {**{f"s{n:02d}": [(OLD[n], 5)] * 2 for n in range(20)}, "s20": [(NEW[0], 1)] * 2}, {"after": A}, depth="concise",
        topics=[*[(f"to{n:02d}", True, [f"s{n:02d}:0", f"s{n:02d}:1"]) for n in range(20)], ("tnew", True, ["s20:0", "s20:1"])],
        must=["tnew"]),
    "concise/topic-across-date": _row(
        {**_cross("s20", 3, 2, 5, 1)}, {"after": A}, depth="concise",
        topics=[("tx", True, ["s20:0", "s20:1", "s20:2", "s20:3", "s20:4"])], must=["tx"]),
    "concise/max1-hit-no-topic": _row(
        {**{f"s{n:02d}": [(OLD[n], 5)] * 2 for n in range(4)}, "s20": [(NEW[0], 1)] * 2}, {"max_sessions": 1},
        depth="concise", topics=[(f"to{n:02d}", True, [f"s{n:02d}:0", f"s{n:02d}:1"]) for n in range(4)], must=["zzs20t0"]),
    # SAVED FACTS with a source in the oldest chat: dates leave the fact out, max_sessions alone keeps it
    "fact/after": _row({**_old_strong(3, 1), "s00": [(OLD[0], 0), (OLD[0], "ledger"), (OLD[0], 0)], "s20": [(NEW[0], 1)]}, {"after": A},
                       facts=[("s00", 1, False)], must=["zzs20t0"], gone=["zzfact0"]),
    "fact/max1-newest-chat": _row({**_old_strong(3, 1), "s20": [(NEW[0], 1), (NEW[0], "ledger")]}, {"max_sessions": 1},
                                  facts=[("s20", 1, False)], must=["zzfact0", "zzs20t0"]),
    "fact/max1": _row({**_old_strong(3, 1), "s00": [(OLD[0], 0), (OLD[0], "ledger"), (OLD[0], 0)], "s20": [(NEW[0], 1)]}, {"max_sessions": 1},
                      facts=[("s00", 1, False)], must=["zzfact0", "zzs20t0"]),
    "fact/after-source-places": _row({**_old_strong(3, 1), "s00": [(OLD[0], 0), (OLD[0], "ledger"), (OLD[0], 0)], "s20": [(NEW[0], 1)]},
                                     {"after": A}, facts=[("s00", 1, True)], must=["zzs20t0"], gone=["zzfact0"]),
    # both: the dates leave out the fact of the old chat; max_sessions does not leave out the fact of a newer chat
    "fact/after-max1": _row({**_old_strong(3, 1), "s00": [(OLD[0], 0), (OLD[0], "ledger"), (OLD[0], 0)],
                             "s20": [(NEW[0], 0), (NEW[0], "ledger"), (NEW[0], 0)], "s21": [(NEW[1], 1)]},
                            {"after": A, "max_sessions": 1}, facts=[("s00", 1, False), ("s20", 1, False)],
                            must=["zzfact1", "zzs21t0"], gone=["zzfact0"]),
    # BESIDE A HIT
    "beside/previously-asked-after": _row({**_old_strong(), **_cross("s20", 3, 1, 0, 1)}, {"after": A}, must=["zzs20t3"]),
    "beside/context1-after": _row({**_old_strong(), **_cross("s20", 3, 1, 0, 1)}, {"after": A, "context": 1}, must=["zzs20t3"]),
    "beside/context1-before": _row({**{f"s{20 + n:02d}": [(NEW[n], 5)] * 6 for n in range(10)}, **_cross("s10", 1, 3, 1, 0)},
                                   {"before": A, "context": 1}, must=["zzs10t0"]),
    "beside/context1-max1": _row({**_old_strong(), "s20": [(NEW[0], 0), (NEW[0], 1), (NEW[0], 0)]},
                                 {"max_sessions": 1, "context": 1}, must=["zzs20t1"]),
    # DATES WITH AN OFFSET, as the door hands them over: 09:00-06:00 is 15:00 UTC, 06:00-06:00 is 12:00 UTC
    "dates/after-offset-as-utc": _row({**_old_strong(), "s20": [(A_DAY, 1)] * 6}, {"after": f"{A}T15:00:00Z"},
                                      must=["zzs20t5"]),
    "dates/before-offset-as-utc": _row({**{f"s{20 + n:02d}": [(NEW[n], 5)] * 6 for n in range(10)}, "s10": [(A_DAY, 1)] * 6},
                                       {"before": f"{A}T12:00:00Z"}, must=["zzs10t0", "zzs10t1"]),
    # THE EMPTY ANSWER
    "empty/max-full": _row({"s00": [(OLD[0], 5)] * 3, **{f"s{n:02d}": [(OLD[n], 0)] * 2 for n in range(1, 12)}},
                           {"max_sessions": 2}, empty="max"),
    "empty/dates-full": _row({**_old_strong(3), "s20": [(NEW[0], 0)] * 2}, {"after": A}, empty="dates"),
    "empty/dates-fact-out-full": _row({**_old_strong(3, 1), "s00": [(OLD[0], "ledger")], "s20": [(NEW[0], 0)] * 2}, {"after": A},
                                      facts=[("s00", 0, False)], gone=["zzfact0"], empty="dates"),
    "empty/both-full": _row({**_old_strong(3), **{f"s{20 + n:02d}": [(NEW[n], 0)] * 2 for n in range(4)}},
                            {"after": A, "max_sessions": 2}, empty="both"),
    "empty/max-concise": _row({"s00": [(OLD[0], 5)] * 3, **{f"s{n:02d}": [(OLD[n], 0)] * 2 for n in range(1, 12)}},
                              {"max_sessions": 2}, depth="concise", topics=[("told", True, ["s00:0", "s00:1"])], empty="max"),
    "empty/dates-concise": _row({**_old_strong(3), "s20": [(NEW[0], 0)] * 2}, {"after": A}, depth="concise",
                                topics=[("told", True, ["s00:0", "s00:1"])], empty="dates"),
    "empty/dates-fact-out-concise": _row({**_old_strong(3, 1), "s00": [(OLD[0], "ledger")], "s20": [(NEW[0], 0)] * 2},
                                         {"after": A}, depth="concise", facts=[("s00", 0, False)], gone=["zzfact0"],
                                         empty="dates"),
    "empty/both-concise": _row({**_old_strong(3), **{f"s{20 + n:02d}": [(NEW[n], 0)] * 2 for n in range(4)}},
                               {"after": A, "max_sessions": 2}, depth="concise",
                               topics=[("told", True, ["s00:0", "s00:1"])], empty="both"),
    # GUARDS THAT PASS TODAY
    "guard/new-turn-alone": _row({**{f"s{n:02d}": [(OLD[n], 0)] * 6 for n in range(10)}, "s20": [(NEW[0], 1)]},
                                 {"after": A}, must=["zzs20t0"]),
    "guard/concise-max1-newest-topic": _row(
        {**{f"s{n:02d}": [(OLD[n], 5)] * 2 for n in range(4)}, "s20": [(NEW[0], 1)] * 2}, {"max_sessions": 1},
        depth="concise", topics=[*[(f"to{n:02d}", True, [f"s{n:02d}:0", f"s{n:02d}:1"]) for n in range(4)],
                                 ("tnew", True, ["s20:0", "s20:1"])], must=["tnew"]),
    "guard/journal-summary": _row({"s00": [(OLD[0], 0)] * 3}, {}, depth="summary", journals={"s00": 2}, must=["zzs00tj"]),
    "guard/before-max2-all-match": _row({**_old_strong(6), **{f"s{20 + n:02d}": [(NEW[n], 5)] * 3 for n in range(3)}},
                                        {"before": A, "max_sessions": 2}),
}


def _text(strength, rng: random.Random, tag: str) -> str:
    if strength == "ledger":  # the words of the saved fact and not the query word: its source turn
        return " ".join(["keep", "ledger", *rng.sample(FILLER, LENGTH - 2)]) + f" {tag}"
    if strength == "dot":
        words = rng.sample(FILLER, LENGTH - 1)
        return " ".join(words[:4]) + f" {WORD}. " + " ".join(words[4:]) + f" {tag}"
    words = [WORD] * strength + rng.sample(FILLER, LENGTH - strength)
    rng.shuffle(words)
    return " ".join(words) + f" {tag}"


def _chunks(row) -> list[TranscriptChunk]:
    rng = random.Random(SEED)
    out = []
    for sid, turns in sorted(row["chats"].items()):
        for t, (day, strength) in enumerate(turns):
            tag = _tag(sid, t)
            out.append(TranscriptChunk(id=f"{sid}:{t}", session_id=sid, timestamp=_stamp(day, t), turn_index=t,
                                       user_text=f"{tag} note", assistant_text=_text(strength, rng, tag)))
        if sid in row["journals"]:
            tag = _tag(sid, -1)
            out.append(TranscriptChunk(id=f"{sid}:j", session_id=sid, timestamp=_stamp(turns[-1][0], -1), turn_index=-1,
                                       user_text="", assistant_text=_text(row["journals"][sid], rng, tag)))
    return out


def _window(chunks: list[TranscriptChunk], after=None, before=None, max_sessions=None, agent_id=None, **_) -> set[str]:
    """The turns inside the window. agent_id narrows the sessions max_sessions counts (a reading, kept here only)."""
    inside = [c for c in chunks if not (after and c.timestamp < after) and not (before and c.timestamp >= before)]
    if agent_id not in (None, "*"):
        inside = [c for c in inside if c.agent_id in (None, agent_id)]
    if max_sessions is None:
        return {c.id for c in inside}
    counted = inside if (after or before) else chunks
    latest: dict[str, str] = {}
    for c in counted:
        latest[c.session_id] = max(latest.get(c.session_id, ""), c.timestamp)
    newest = sorted(latest, key=lambda s: latest[s], reverse=True)[:max_sessions]
    return {c.id for c in inside if c.session_id in newest}


def _topics(row, chunks, keep: set[str]):
    by_id = {c.id: c for c in chunks}
    clusters, members = [], []
    for cid, matches, turns in row["topics"]:
        turns = [t for t in turns if t in keep]
        if not turns:
            continue
        stamps = sorted(by_id[t].timestamp for t in turns)
        clusters.append({
            "cluster_id": cid, "topic": f"{WORD} plan {cid}" if matches else f"garden plan {cid}", "cluster_type": "topic",
            "session_ids": sorted({by_id[t].session_id for t in turns}), "branch": None, "date_start": stamps[0],
            "date_end": stamps[-1], "chunk_count": len(turns), "status": "active", "created_at": stamps[0],
            "updated_at": stamps[-1],
        })
        members += [(cid, t, stamps[0]) for t in turns]
    return clusters, members


def _facts(row, chunks, dated=None):
    """The saved facts of a row; with ``dated`` (the turns inside the dates) only those whose chat has a turn there."""
    by_id = {c.id: c for c in chunks}
    nodes = []
    for n, (sid, turn, places) in enumerate(row["facts"]):
        if dated is not None and not any(c.startswith(f"{sid}:") for c in dated):
            continue
        source = by_id[f"{sid}:{turn}"]
        text = f"{source.user_text} {source.assistant_text}"
        nodes.append({
            "id": f"k{n}", "content": f"Always keep the {WORD} ledger zzfact{n}", "category": "decision",
            "confidence": 0.9, "source_sessions": [sid], "created_at": source.timestamp, "updated_at": source.timestamp,
            "status": "active", "superseded_by": "", "tags": [], "source_turns": [f"{sid}:{turn}"],
            "source_offsets": [{"s": sid, "t": turn, "b": 0, "e": len(text), "f": ""}] if places else [],
        })
    return nodes


def _index(chunks, row, store: str, where: Path, dated=None) -> TranscriptIndex:
    where.mkdir(parents=True)
    if store == "sharded":
        (where / "index").mkdir()
        RecallDB(where / "index" / "index.db").close()
        db = ShardedRecallDB.open(where / "index")
        db.save_chunks(chunks)
        db.close()
        db = ShardedRecallDB.open(where / "index")
        assert len(db._data_dbs) > 1 or len(chunks) <= 30, "one shard only; the sharded road would prove nothing"
    else:
        db = RecallDB(where / "recall.db")
        db.save_chunks(chunks)
    clusters, members = _topics(row, chunks, {c.id for c in chunks})
    if clusters:
        db.save_clusters(clusters, members)
    if row["facts"]:
        db.save_knowledge_nodes(_facts(row, row["all"], dated))
    index = TranscriptIndex(chunks, use_embeddings=False, cache_dir=where, db=db)
    index._refresh_rowid_map()
    return index


def _members(reply: str) -> set[str]:
    return set(TAG.findall(reply)) | set(TOPIC.findall(reply))


_ROOT: list[Path] = []


@lru_cache(maxsize=None)
def _answers(name: str, store: str) -> tuple[set[str], set[str], str]:
    row = dict(ROWS[name])
    chunks = _chunks(row)
    row["all"] = chunks
    keep = _window(chunks, **row["ask"])
    ask = {"max_chunks": row["chunks"], "max_tokens": 6000, "half_life": 0, "now": NOW, "depth": row["depth"], **row["ask"]}
    where = _ROOT[0] / f"{name.replace('/', '-')}-{store}"
    full = _index(chunks, row, store, where / "full")
    # the dates leave out a fact whose chat lies outside them; max_sessions leaves out none
    dates = {k: row["ask"][k] for k in ("after", "before") if k in row["ask"]}
    dated = _window(chunks, **dates) if dates else None
    small = _index([c for c in chunks if c.id in keep], row, store, where / "small", dated)
    reply = full.lookup(WORD, **ask)
    small_reply = small.lookup(WORD, **ask)
    if not reply and full._last_diagnostics is not None:
        reply_empty = full._last_diagnostics.format_message()
    else:
        reply_empty = ""
    return _members(reply), _members(small_reply), reply_empty


@pytest.fixture(autouse=True)
def _root(tmp_path_factory, monkeypatch):
    monkeypatch.setattr(sharding, "SHARD_CHUNK_THRESHOLD", 30)
    if not _ROOT:
        _ROOT.append(tmp_path_factory.mktemp("window"))


# Rows red today, each for a reason a later change must take away. Strict: a row that turns green fails until its
# name leaves this table. A red row not named here stays red.
KNOWN_RED = {
    "words/max2-only-old-matches": "max_sessions counts the newest sessions that match, not the newest sessions",
    "topic-full/max1": "max_sessions counts the newest sessions that match, not the newest sessions",
    "fact/max1": "with max_sessions a saved fact brings its source turn from an older session",
    "fact/after-max1": "with max_sessions a saved fact brings its source turn from an older session",
    "empty/max-full": "max_sessions counts the newest sessions that match, not the newest sessions",
    "empty/max-concise": "max_sessions counts the newest sessions that match, not the newest sessions",
}

CELLS = [
    pytest.param(name, store, id=f"{name}/{store}",
                 marks=[pytest.mark.xfail(reason=KNOWN_RED[name], strict=True)] if name in KNOWN_RED else [])
    for name in ROWS for store in ("db", "sharded")
]


@pytest.mark.parametrize(("name", "store"), CELLS)
def test_same_members_as_the_window_alone(name, store):
    full, small, empty_text = _answers(name, store)
    row = ROWS[name]
    sessions = len(row["chats"])
    assert full == small, f"only in the full store: {sorted(full - small)}; only in the window alone: {sorted(small - full)}"
    missing = [m for m in row["must"] if m not in full]
    assert not missing, f"the ruled answer lacks {missing}; answer {sorted(full)}"
    shown = [m for m in row["gone"] if m in full]
    assert not shown, f"the ruled answer leaves out {shown}; answer {sorted(full)}"
    if row["empty"]:
        assert not full, f"nothing lies inside the window, yet the answer shows {sorted(full)}"
        limits = {"max": ["max"], "dates": ["dates"], "both": ["max", "dates"]}[row["empty"]]
        dated = "dates" in limits
        wanted = ["saved facts from outside those dates were left out"] if dated and row["facts"] else []
        if not dated:
            wanted.append("saved facts are always")
        unwanted = [w for w, said in (("saved facts are always", not dated), ("were left out", bool(wanted) and dated))
                    if not said and w in empty_text.lower()]
        assert not unwanted, f"the empty answer says {unwanted}: {empty_text!r}"
        if "max" in limits:
            wanted.append(f"newest {row['ask']['max_sessions']} of {sessions} sessions")
        if "dates" in limits:
            wanted.append(A)
        lacking = [w for w in wanted if w not in empty_text.lower() and w not in empty_text]
        assert not lacking, f"the empty answer does not say {lacking}: {empty_text!r}"

"""Answering a contested pair that stops between its writes loses nothing.

A contested pair is two saved facts, both marked contested, and one queue entry.
The three answers (candidate_wins, existing_wins, false_positive) write both
facts to knowledge.jsonl, then both to the index, then mark the entry. Each stop
runs in a process of its own that ends, without any clean-up, right after the
named write. Then a sync, then the same answer again: the end state must be the
one the person asked for, in both stores, with no write made twice.
"""

import ast
import os
import sqlite3
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from synapt.recall import knowledge, server
from synapt.recall.core import project_index_dir
from synapt.recall.sharding import live_store_path
from synapt.recall.storage import RecallDB

OLD = "The deploy window is Tuesday at noon"
NEW = "The deploy window is Thursday at nine"
IDS = ("old1", "new1")

CHILD = """
import os, sys
from types import SimpleNamespace
from unittest.mock import patch
from synapt.recall import knowledge, server
from synapt.recall.storage import RecallDB
from synapt.recall.core import project_index_dir
from synapt.recall.sharding import live_store_path

answer, stop_at = sys.argv[1], int(sys.argv[2])
writes = []

def counted(fn, store):
    def write(*args, **kwargs):
        done = fn(*args, **kwargs)
        writes.append(store)
        if len(writes) == stop_at:
            os._exit(9)
        return done
    return write

with patch.object(server, "get_embedding_provider", return_value=None), \\
     patch.object(server, "_invalidate_cache"):
    db = RecallDB(live_store_path(project_index_dir(None)))
    RecallDB.upsert_knowledge_node = counted(RecallDB.upsert_knowledge_node, "index")
    # update_node writes through append_node, so append_node alone counts each file write once.
    knowledge.append_node = counted(knowledge.append_node, "file")
    RecallDB.resolve_contradiction = counted(RecallDB.resolve_contradiction, "queue")
    with patch.object(server, "_get_index", return_value=SimpleNamespace(_db=db)):
        print(server.recall_contradict(action="resolve", contradiction_id=1, resolution=answer))
print("WRITES", writes)
"""

ASKED = {
    "candidate_wins": ({"new1": ("active", ""), "old1": ("superseded", "new1")}, "confirmed"),
    "existing_wins": ({"old1": ("active", ""), "new1": ("stale", "")}, "confirmed"),
    "false_positive": ({"old1": ("active", ""), "new1": ("active", "")}, "dismissed"),
}
# The fact each answer takes down, the status it gets, and the fact that must be up first.
TAKEN_DOWN = {"candidate_wins": ("old1", "superseded", "new1"), "existing_wins": ("new1", "stale", "old1")}
ANSWERS = list(ASKED)


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setenv("SYNAPT_RECALL_ROOT", str(tmp_path))
    monkeypatch.delenv("GRIPSPACE_ROOT", raising=False)
    return tmp_path


def _db():
    """The index, opened; every caller closes it, since Windows cannot delete an open database."""
    return RecallDB(live_store_path(project_index_dir(None)))


def _pair(file_lacks_candidate=False):
    """Two saved facts marked contested in both stores, and the queue entry for them."""
    with patch.object(server, "get_embedding_provider", return_value=None), \
         patch.object(server, "_invalidate_cache"):
        server.recall_save(content=OLD, category="fact", node_id="old1")
        if not file_lacks_candidate:
            server.recall_save(content=NEW, category="fact", node_id="new1")
    kn_path = knowledge._knowledge_path()
    with _db() as db:
        if file_lacks_candidate:
            db.upsert_knowledge_node(
                {"id": "new1", "content": NEW, "category": "fact", "status": "active", "source_sessions": ["s1"]}
            )
        for node_id in IDS:
            knowledge.update_node(node_id, {"status": "contested"}, kn_path)
            node = db.get_knowledge_node(node_id)
            node["status"] = "contested"
            db.upsert_knowledge_node(node)
        cid = db.add_pending_contradiction(
            "old1", NEW, category="fact", reason="judge flagged a conflict",
            detected_by="consolidation", new_node_id="new1",
        )
    assert cid == 1


def _answer(root, answer, stop_at):
    """Answer in a child process that ends after write *stop_at* (0: no stop); the writes it made."""
    env = dict(os.environ, SYNAPT_RECALL_ROOT=str(root), PYTHONIOENCODING="utf-8")
    env.pop("GRIPSPACE_ROOT", None)
    done = subprocess.run(
        [sys.executable, "-c", CHILD, answer, str(stop_at)],
        capture_output=True, text=True, encoding="utf-8", timeout=120, env=env,
    )
    want = 9 if stop_at else 0
    assert done.returncode == want, f"stop {stop_at}: {done.returncode} {done.stdout} {done.stderr[-800:]}"
    if not stop_at:
        last = done.stdout.strip().splitlines()[-1]
        assert last.startswith("WRITES "), done.stdout
        return ast.literal_eval(last[len("WRITES "):])
    return None


def _resolve(answer):
    with _db() as db, \
         patch.object(server, "get_embedding_provider", return_value=None), \
         patch.object(server, "_invalidate_cache"), \
         patch.object(server, "_get_index", return_value=SimpleNamespace(_db=db)):
        return server.recall_contradict(action="resolve", contradiction_id=1, resolution=answer)


def _sync():
    from synapt.recall.consolidate import _sync_knowledge_to_db

    _sync_knowledge_to_db(None, knowledge._knowledge_path())


def _state():
    with _db() as db:
        index = {i: db.get_knowledge_node(i) for i in IDS}
        queue = db.index_conn.execute("SELECT status FROM pending_contradictions WHERE id = 1").fetchone()[0]
    file = {n.id: n.to_dict() for n in knowledge.read_nodes(knowledge._knowledge_path())}

    def pick(record):
        return (record["status"], record.get("superseded_by") or "")

    return {"file": {i: pick(file[i]) for i in IDS}, "index": {i: pick(index[i]) for i in IDS}, "queue": queue}


def _asked(answer):
    nodes, queue = ASKED[answer]
    return {"file": nodes, "index": nodes, "queue": queue}


def _never_down_before_up(state, answer):
    if answer not in TAKEN_DOWN:
        return
    down, status, up = TAKEN_DOWN[answer]
    for store in ("file", "index"):
        if state[store][down][0] == status:
            assert state[store][up][0] == "active", f"{store}: {down} taken down while {up} is {state[store][up]}"


@pytest.mark.parametrize("sync", [True, False])
@pytest.mark.parametrize("stop_at", [1, 2, 3, 4])
@pytest.mark.parametrize("answer", ANSWERS)
def test_stop_then_answer_again(root, answer, stop_at, sync):
    _pair()
    _answer(root, answer, stop_at)
    stopped = _state()
    assert stopped["queue"] == "pending"
    _never_down_before_up(stopped, answer)
    asked = _asked(answer)
    if sync:
        _sync()
        synced = _state()
        _never_down_before_up(synced, answer)
        for node_id in IDS:
            if stopped["index"][node_id] == asked["index"][node_id]:
                assert synced["index"][node_id] == asked["index"][node_id], f"the sync undid {node_id}"
    writes = _answer(root, answer, 0)
    file_done = min(stop_at, 2)
    index_done = file_done if sync else max(0, stop_at - 2)
    assert writes == ["file"] * (2 - file_done) + ["index"] * (2 - index_done) + ["queue"]
    assert _state() == asked


@pytest.mark.parametrize("stop_at", [2, 4])
@pytest.mark.parametrize("first,second", [
    ("candidate_wins", "existing_wins"),
    ("candidate_wins", "false_positive"),
    ("existing_wins", "candidate_wins"),
])
def test_stop_then_answer_another_way(root, first, second, stop_at):
    _pair()
    _answer(root, first, stop_at)
    _sync()
    _answer(root, second, 0)
    assert _state() == _asked(second)


@pytest.mark.parametrize("refused", [1, 2])
@pytest.mark.parametrize("answer", ANSWERS)
def test_index_refuses_then_answer_again(root, answer, refused):
    _pair()
    before = _state()
    real = RecallDB.upsert_knowledge_node
    calls = []

    def refuse(self, node):
        calls.append(node["id"])
        if len(calls) == refused:
            raise sqlite3.OperationalError("database is locked")
        return real(self, node)

    with patch.object(RecallDB, "upsert_knowledge_node", refuse):
        out = _resolve(answer)
    assert out == (
        f"Contradiction #1 answered ({answer}) in knowledge.jsonl, but the index could not be written "
        "(database is locked), so search can still show the old state until the next sync. The queue "
        "still lists #1 as pending; answer it again to finish."
    )
    asked = _asked(answer)
    state = _state()
    assert state["file"] == asked["file"] and state["queue"] == "pending"
    first = calls[0]
    want_first = asked["index"][first] if refused == 2 else before["index"][first]
    assert state["index"][first] == want_first
    assert "resolved" in _resolve(answer)
    assert _state() == asked


@pytest.mark.parametrize("answer", ANSWERS)
def test_a_fact_the_file_lacks_is_written_whole(root, answer):
    _pair(file_lacks_candidate=True)
    assert "resolved" in _resolve(answer)
    assert _state() == _asked(answer)
    record = [n for n in knowledge.read_nodes(knowledge._knowledge_path()) if n.id == "new1"][0]
    assert record.content == NEW
    _sync()
    assert _state() == _asked(answer)


PLAIN = """
import re
from synapt.recall import consolidate, knowledge, server
from synapt.recall.core import project_index_dir
from synapt.recall.journal import JournalEntry
from synapt.recall.sharding import live_store_path
from synapt.recall.storage import RecallDB

# A contest is made only inside consolidation, between two facts it extracted from
# transcripts (a fact saved by hand has no source unit, so it is never contested). Placed by
# hand, and nothing else: the extracted items with their source units, a forced similarity
# match, and a judge that says conflict, where a model would decide.
kn_path = knowledge._knowledge_path()
server.recall_save(content="An unrelated fact so the store exists", category="fact")
db = RecallDB(live_store_path(project_index_dir(None)))
cluster = [JournalEntry(session_id="s1", timestamp="2026-07-13T10:00:00Z", focus="")]
for text, unit in (("The deploy window is Tuesday at noon", "s0:0:decisions:1"),
                   ("The deploy window is Thursday at nine", "s1:2:decisions:4")):
    existing = [n for n in knowledge.read_nodes(kn_path) if "deploy" in n.content]
    consolidate._inline_embedding_dedup = lambda candidate, nodes, threshold=0.80: (
        (nodes[0], 0.83) if nodes else (None, 0.0))
    consolidate._apply_consolidation_result(
        {"nodes": [{"action": "create", "content": text, "category": "fact", "source_unit_id": unit}]},
        existing, cluster, kn_path, db=db, conflict_judge=lambda candidate, held: True,
    )
db.close()

listed = server.recall_contradict(action="list")
cid = int(re.search(r"#(\\d+)", listed).group(1))
print("ANSWER", server.recall_contradict(action="resolve", contradiction_id=cid, resolution="candidate_wins"))
consolidate._sync_knowledge_to_db(None, kn_path)
print("SEARCH", server.recall_search("deploy window"))
"""


def test_plain_contest_answer_sync_search(root):
    """Public tools for all but making the contest: the winner is found after a sync, the loser is not shown."""
    env = dict(os.environ, SYNAPT_RECALL_ROOT=str(root), PYTHONIOENCODING="utf-8")
    env.pop("GRIPSPACE_ROOT", None)
    done = subprocess.run(
        [sys.executable, "-c", PLAIN], capture_output=True, text=True, encoding="utf-8", timeout=120, env=env,
    )
    assert done.returncode == 0, done.stderr[-800:]
    answer, search = done.stdout.split("SEARCH", 1)
    assert "candidate wins, existing node superseded" in answer, answer
    assert search.count("The deploy window is Thursday at nine") == 1, search
    assert "Tuesday at noon" not in search, search

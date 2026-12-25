"""Confirming a queued contradiction that stops between its writes loses nothing.

Each stop runs in a process of its own that ends, without any clean-up, right
after the named write (knowledge.jsonl, index, and the queue mark, in the order
they happen). Then the person confirms again, and the end state must be the
same as a confirm that never stopped: one new active fact, the old one
superseded, the entry confirmed.
"""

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

CHILD = """
import os, sys
from types import SimpleNamespace
from unittest.mock import patch
from synapt.recall import knowledge, server
from synapt.recall.storage import RecallDB
from synapt.recall.core import project_index_dir
from synapt.recall.sharding import live_store_path

kind, stop_at = sys.argv[1], int(sys.argv[2])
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
    knowledge.append_node = counted(knowledge.append_node, "file")
    RecallDB.resolve_contradiction = counted(RecallDB.resolve_contradiction, "queue")
    with patch.object(server, "_get_index", return_value=SimpleNamespace(_db=db)):
        print(server.recall_contradict(action="resolve", contradiction_id=1, resolution="confirmed"))
print("WRITES", writes)
"""


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setenv("SYNAPT_RECALL_ROOT", str(tmp_path))
    monkeypatch.delenv("GRIPSPACE_ROOT", raising=False)
    return tmp_path


def _db():
    return RecallDB(live_store_path(project_index_dir(None)))


def _queue(kind):
    with patch.object(server, "get_embedding_provider", return_value=None), \
         patch.object(server, "_invalidate_cache"):
        if kind == "old":
            server.recall_save(content="The old fact", category="fact", node_id="old1")
        cid = _db().add_pending_contradiction(
            "old1" if kind == "old" else None, "The new fact", category="fact",
            reason="changed", detected_by="manual",
        )
    assert cid == 1


def _confirm(root, kind, stop_at):
    env = dict(os.environ, SYNAPT_RECALL_ROOT=str(root))
    env.pop("GRIPSPACE_ROOT", None)
    done = subprocess.run(
        [sys.executable, "-c", CHILD, kind, str(stop_at)],
        capture_output=True, text=True, timeout=120, env=env,
    )
    want = 9 if stop_at else 0
    assert done.returncode == want, f"stop {stop_at}: {done.returncode} {done.stdout} {done.stderr[-800:]}"
    return done.stdout


def _state(kind):
    db = _db()
    rows = db._conn.execute("SELECT id, content, status, superseded_by FROM knowledge").fetchall()
    new_active = [r for r in rows if r[1] == "The new fact" and r[2] == "active"]
    queue = db.index_conn.execute("SELECT status FROM pending_contradictions WHERE id = 1").fetchone()[0]
    state = {"index_new": len(new_active), "queue": queue}
    if kind == "old":
        old = [r for r in rows if r[0] == "old1"][0]
        state["index_old"] = (old[2], old[3] == (new_active[0][0] if new_active else None))
        nodes = knowledge.read_nodes(knowledge._knowledge_path())
        file_new = [n for n in nodes if n.content == "The new fact" and n.status == "active"]
        state["file_new"] = len(file_new)
        file_old = [n for n in nodes if n.id == "old1"][0]
        state["file_old"] = (file_old.status, bool(file_new) and file_old.superseded_by == file_new[0].id)
    return state


DONE_OLD = {"index_new": 1, "queue": "confirmed", "index_old": ("contradicted", True),
            "file_new": 1, "file_old": ("contradicted", True)}


@pytest.mark.parametrize("stop_at", [1, 2, 3, 4])
def test_old_fact_stop_then_confirm_again(root, stop_at):
    _queue("old")
    _confirm(root, "old", stop_at)
    assert _state("old")["queue"] == "pending"
    _confirm(root, "old", 0)
    assert _state("old") == DONE_OLD


def test_claim_stop_then_confirm_again(root):
    _queue("claim")
    _confirm(root, "claim", 1)
    assert _state("claim")["queue"] == "pending"
    _confirm(root, "claim", 0)
    assert _state("claim") == {"index_new": 1, "queue": "confirmed"}


def test_unstopped_confirm_is_one_change(root):
    _queue("old")
    out = _confirm(root, "old", 0)
    assert "confirmed — old node superseded" in out
    assert _state("old") == DONE_OLD


def _resolve(**kw):
    with patch.object(server, "get_embedding_provider", return_value=None), \
         patch.object(server, "_invalidate_cache"), \
         patch.object(server, "_get_index", return_value=SimpleNamespace(_db=_db())):
        return server.recall_contradict(action="resolve", contradiction_id=1, **kw)


def test_index_refuses_then_confirm_again(root):
    _queue("old")
    real = RecallDB.upsert_knowledge_node

    def refuse(self, node):
        if node.get("content") == "The new fact":
            raise sqlite3.OperationalError("database is locked")
        return real(self, node)

    with patch.object(RecallDB, "upsert_knowledge_node", refuse):
        out = _resolve(resolution="confirmed")
    assert out.startswith("Contradiction #1 confirmed in knowledge.jsonl, but the index could not be written")
    assert "still lists #1 as pending" in out
    assert _state("old")["queue"] == "pending"
    assert "confirmed — old node superseded" in _resolve(resolution="confirmed")
    assert _state("old") == DONE_OLD


def test_second_caller_between_write_and_mark(root):
    _queue("old")
    real = RecallDB.resolve_contradiction
    seen = []

    def second_first(self, cid, status="confirmed"):
        if not seen:
            seen.append(None)
            seen[0] = _resolve(resolution="confirmed")
        return real(self, cid, status)

    with patch.object(RecallDB, "resolve_contradiction", second_first):
        first = _resolve(resolution="confirmed")
    assert "confirmed — old node superseded" in seen[0]
    assert "already resolved" in first
    assert _state("old") == DONE_OLD


@pytest.mark.parametrize("kind", ["old", "claim"])
def test_dismissed_entry_unchanged(root, kind):
    _queue(kind)
    assert "dismissed" in _resolve(resolution="dismissed")
    db = _db()
    rows = db._conn.execute("SELECT id, status FROM knowledge").fetchall()
    assert [tuple(r) for r in rows] == ([("old1", "active")] if kind == "old" else [])
    assert _state(kind)["queue"] == "dismissed"

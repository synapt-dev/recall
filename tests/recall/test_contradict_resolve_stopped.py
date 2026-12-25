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
    """The index, opened; every caller closes it, since Windows cannot delete an open database."""
    return RecallDB(live_store_path(project_index_dir(None)))


def _queue(kind):
    with patch.object(server, "get_embedding_provider", return_value=None), \
         patch.object(server, "_invalidate_cache"):
        if kind == "old":
            server.recall_save(content="The old fact", category="fact", node_id="old1")
        with _db() as db:
            cid = db.add_pending_contradiction(
                "old1" if kind == "old" else None, "The new fact", category="fact",
                reason="changed", detected_by="manual",
            )
    assert cid == 1


def _confirm(root, kind, stop_at):
    # The reply has a dash that a Windows code page may not hold, so the child writes UTF-8.
    env = dict(os.environ, SYNAPT_RECALL_ROOT=str(root), PYTHONIOENCODING="utf-8")
    env.pop("GRIPSPACE_ROOT", None)
    done = subprocess.run(
        [sys.executable, "-c", CHILD, kind, str(stop_at)],
        capture_output=True, text=True, encoding="utf-8", timeout=120, env=env,
    )
    want = 9 if stop_at else 0
    assert done.returncode == want, f"stop {stop_at}: {done.returncode} {done.stdout} {done.stderr[-800:]}"
    return done.stdout


def _state(kind):
    with _db() as db:
        rows = db._conn.execute("SELECT id, content, status, superseded_by FROM knowledge").fetchall()
        queue = db.index_conn.execute("SELECT status FROM pending_contradictions WHERE id = 1").fetchone()[0]
    new_active = [r for r in rows if r[1] == "The new fact" and r[2] == "active"]
    state = {"index_new": len(new_active), "queue": queue}
    kn_path = knowledge._knowledge_path()
    nodes = knowledge.read_nodes(kn_path) if kn_path.exists() else []
    file_new = [n for n in nodes if n.content == "The new fact" and n.status == "active"]
    state["file_new"] = len(file_new)
    if kind == "old":
        old = [r for r in rows if r[0] == "old1"][0]
        state["index_old"] = (old[2], old[3] == (new_active[0][0] if new_active else None))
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


@pytest.mark.parametrize("stop_at", [1, 2])
def test_claim_stop_then_confirm_again(root, stop_at):
    _queue("claim")
    _confirm(root, "claim", stop_at)
    assert _state("claim")["queue"] == "pending"
    _confirm(root, "claim", 0)
    assert _state("claim") == {"index_new": 1, "queue": "confirmed", "file_new": 1}


def _sync(lose_index):
    """A plain sync; with *lose_index* the index file is gone first and a new one is made."""
    from synapt.recall.consolidate import _sync_knowledge_to_db

    path = live_store_path(project_index_dir(None))
    if lose_index:
        path.unlink()
        for side in ("-wal", "-shm"):
            path.with_name(path.name + side).unlink(missing_ok=True)
    RecallDB(path).close()
    _sync_knowledge_to_db(None, knowledge._knowledge_path())


@pytest.mark.parametrize("lose_index", [True, False])
def test_confirmed_claim_outlives_the_index(root, lose_index):
    _queue("claim")
    assert "new knowledge node created from claim" in _resolve(resolution="confirmed")
    _sync(lose_index)
    # A plain connection: the sync closes the RecallDB it opened.
    conn = sqlite3.connect(live_store_path(project_index_dir(None)))
    rows = conn.execute("SELECT status FROM knowledge WHERE content = 'The new fact'").fetchall()
    conn.close()
    assert [r[0] for r in rows] == ["active"]


def test_claim_index_refuses_then_confirm_again(root):
    _queue("claim")
    real = RecallDB.upsert_knowledge_node

    def refuse(self, node):
        if node.get("content") == "The new fact":
            raise sqlite3.OperationalError("database is locked")
        return real(self, node)

    with patch.object(RecallDB, "upsert_knowledge_node", refuse):
        out = _resolve(resolution="confirmed")
    assert out.startswith("Contradiction #1 confirmed in knowledge.jsonl, but the index could not be written")
    assert "search may not find the new fact" in out
    assert "still lists #1 as pending" in out
    assert _state("claim") == {"index_new": 0, "queue": "pending", "file_new": 1}
    assert "new knowledge node created from claim" in _resolve(resolution="confirmed")
    assert _state("claim") == {"index_new": 1, "queue": "confirmed", "file_new": 1}


REFUSED_DISMISS = (
    "Contradiction #1 was not dismissed: its change is already written. Confirm it again "
    "to finish, then use correct or retract to undo it. Nothing changed."
)


@pytest.mark.parametrize("kind,stop_at", [("old", 1), ("old", 2), ("old", 3), ("old", 4), ("claim", 1), ("claim", 2)])
def test_stop_then_dismiss_refused(root, kind, stop_at):
    _queue(kind)
    _confirm(root, kind, stop_at)
    before = _state(kind)
    assert before["queue"] == "pending"
    assert _resolve(resolution="dismissed") == REFUSED_DISMISS
    assert _state(kind) == before
    _confirm(root, kind, 0)
    want = DONE_OLD if kind == "old" else {"index_new": 1, "queue": "confirmed", "file_new": 1}
    assert _state(kind) == want


def test_dismiss_between_another_callers_write_and_mark(root):
    _queue("old")
    real = RecallDB.resolve_contradiction
    seen = []

    def dismiss_first(self, cid, status="confirmed"):
        if not seen:
            seen.append(None)
            seen[0] = _resolve(resolution="dismissed")
        return real(self, cid, status)

    with patch.object(RecallDB, "resolve_contradiction", dismiss_first):
        first = _resolve(resolution="confirmed")
    assert seen == [REFUSED_DISMISS]
    assert "confirmed — old node superseded" in first
    assert _state("old") == DONE_OLD


def test_unstopped_confirm_is_one_change(root):
    _queue("old")
    out = _confirm(root, "old", 0)
    assert "confirmed — old node superseded" in out
    assert _state("old") == DONE_OLD


def _resolve(**kw):
    with _db() as db, \
         patch.object(server, "get_embedding_provider", return_value=None), \
         patch.object(server, "_invalidate_cache"), \
         patch.object(server, "_get_index", return_value=SimpleNamespace(_db=db)):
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
    with _db() as db:
        rows = db._conn.execute("SELECT id, status FROM knowledge").fetchall()
    assert [tuple(r) for r in rows] == ([("old1", "active")] if kind == "old" else [])
    assert _state(kind)["queue"] == "dismissed"


PLAIN = """
import re
from synapt.recall import server

server.recall_save(content="The deploy window is Tuesday at noon", category="fact", node_id="win1")
flag = server.recall_contradict(action="flag", old_node_id="win1",
                                new_content="The deploy window is Thursday at nine", reason="moved")
cid = int(re.search(r"#(\\d+)", flag).group(1))
print("CONFIRM", server.recall_contradict(action="resolve", contradiction_id=cid, resolution="confirmed"))
print("SEARCH", server.recall_search("deploy window"))
"""


def test_plain_save_flag_confirm_search(root):
    """The public tools alone, nothing replaced and nothing stopped: the new fact is found, the old one is not."""
    env = dict(os.environ, SYNAPT_RECALL_ROOT=str(root), PYTHONIOENCODING="utf-8")
    env.pop("GRIPSPACE_ROOT", None)
    done = subprocess.run(
        [sys.executable, "-c", PLAIN], capture_output=True, text=True, encoding="utf-8", timeout=120, env=env,
    )
    assert done.returncode == 0, done.stderr[-800:]
    confirm, search = done.stdout.split("SEARCH", 1)
    assert "confirmed — old node superseded" in confirm
    assert search.count("The deploy window is Thursday at nine") == 1, search
    assert "Tuesday at noon" not in search, search


def _retract_written(root, stop_at):
    """Take back the fact a stopped confirm wrote; it must be in the index to be retracted."""
    if stop_at == 1:
        _sync(lose_index=False)
    with _db() as db:
        row = db.index_conn.execute("SELECT * FROM pending_contradictions WHERE id = 1").fetchone()
        written_id = server._contradiction_node_id(row)
    with patch.object(server, "get_embedding_provider", return_value=None), \
         patch.object(server, "_invalidate_cache"):
        assert server.recall_save(node_id=written_id, retract=True).startswith("Knowledge node retracted")


def _old():
    """The old fact's status and superseded_by, in the index and in the file."""
    with _db() as db:
        index = db.get_knowledge_node("old1")
    file = [n for n in knowledge.read_nodes(knowledge._knowledge_path()) if n.id == "old1"][0]
    return (index["status"], index["superseded_by"] or "", file.status, file.superseded_by or "")


TAKEN_BACK = {"index_new": 0, "file_new": 0}


@pytest.mark.parametrize("kind,stop_at", [("old", 1), ("old", 2), ("claim", 1), ("claim", 2)])
def test_stop_retract_then_dismiss_goes_through(root, kind, stop_at):
    _queue(kind)
    _confirm(root, kind, stop_at)
    _retract_written(root, stop_at)
    out = _resolve(resolution="dismissed")
    if kind == "old":
        assert out == "Contradiction #1 dismissed — old node retained."
        assert _old() == ("active", "", "active", "")
    else:
        assert out == "Contradiction #1 dismissed — no fact changed."
    assert _state(kind)["queue"] == "dismissed"
    assert {k: _state(kind)[k] for k in TAKEN_BACK} == TAKEN_BACK


@pytest.mark.parametrize("kind,stop_at", [("old", 1), ("old", 2), ("claim", 1), ("claim", 2)])
def test_stop_retract_then_confirm_changes_nothing(root, kind, stop_at):
    _queue(kind)
    _confirm(root, kind, stop_at)
    _retract_written(root, stop_at)
    before = _state(kind)
    out = _resolve(resolution="confirmed")
    keep = "to keep the old fact" if kind == "old" else "to close it"
    assert out == (
        "Contradiction #1 was not confirmed: its new fact was retracted after a confirm "
        f"stopped. Dismiss it {keep}. Nothing changed."
    )
    assert _state(kind) == before and before["queue"] == "pending"
    if kind == "old":
        assert _old() == ("active", "", "active", "")


@pytest.mark.parametrize("stop_at", [3, 4])
def test_stop_after_the_mark_retract_then_dismiss_still_refused(root, stop_at):
    _queue("old")
    _confirm(root, "old", stop_at)
    _retract_written(root, stop_at)
    before = _state("old")
    assert _resolve(resolution="dismissed") == REFUSED_DISMISS
    assert _state("old") == before

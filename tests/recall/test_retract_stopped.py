"""A retraction or a correction that stops between its writes loses nothing.

Each stop runs in a process of its own that ends, without any clean-up, right
after the named write (counting knowledge.jsonl and index writes in the order
they happen). The file is what the next sync copies over the index, so the
file must never be behind.
"""

import json
import os
import sqlite3
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from synapt.recall.consolidate import _sync_knowledge_to_db
from synapt.recall.core import project_data_dir, project_index_dir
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

action, stop_at = sys.argv[1], int(sys.argv[2])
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
    server.recall_save(content="The old fact", category="fact", node_id="old1")
    db = RecallDB(live_store_path(project_index_dir(None)))
    RecallDB.upsert_knowledge_node = counted(RecallDB.upsert_knowledge_node, "index")
    # update_node writes through append_node, so append_node alone counts each file write once.
    knowledge.append_node = counted(knowledge.append_node, "file")
    if action == "retract":
        server.recall_save(node_id="old1", retract=True)
    else:
        with patch.object(server, "_get_index", return_value=SimpleNamespace(_db=db)):
            server.recall_contradict(action="correct", old_node_id="old1", new_content="The new fact")
print("WRITES", writes)
"""


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setenv("SYNAPT_RECALL_ROOT", str(tmp_path))
    monkeypatch.delenv("GRIPSPACE_ROOT", raising=False)
    return tmp_path


def _stop(root, action, stop_at):
    env = dict(os.environ, SYNAPT_RECALL_ROOT=str(root), PYTHONIOENCODING="utf-8")
    env.pop("GRIPSPACE_ROOT", None)
    done = subprocess.run(
        [sys.executable, "-c", CHILD, action, str(stop_at)],
        capture_output=True, text=True, encoding="utf-8", timeout=120, env=env,
    )
    assert done.returncode == 9, f"not stopped at write {stop_at}: {done.returncode} {done.stdout} {done.stderr[-800:]}"


def _index(root):
    db = RecallDB(live_store_path(project_index_dir(root)))
    try:
        ids = [row[0] for row in db._conn.execute("SELECT id FROM knowledge")]
        return {i: db.get_knowledge_node(i) for i in ids}
    finally:
        db.close()


def _file():
    latest = {}
    for line in (project_data_dir() / "knowledge.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            record = json.loads(line)
            latest[record["id"]] = record
    return latest


def _sync():
    _sync_knowledge_to_db(None, project_data_dir() / "knowledge.jsonl")


def _new(nodes):
    return [n for i, n in nodes.items() if i != "old1" and n.get("content") == "The new fact"]


def test_r1_retract_stopped_after_first_write_stays_retracted_after_sync(root):
    _stop(root, "retract", 1)
    _sync()
    assert _index(root)["old1"]["status"] == "retracted"


def test_r2_retract_stopped_after_first_write_is_retracted_in_the_file(root):
    _stop(root, "retract", 1)
    assert _file()["old1"]["status"] == "retracted"


CORRECTION_WRITES = {"new fact, file": 1, "new fact, index": 2, "old mark, file": 3, "old mark, index": 4}


@pytest.mark.parametrize("stop", CORRECTION_WRITES)
def test_r3_correction_stopped_keeps_a_fact_in_search_before_any_sync(root, stop):
    _stop(root, "correct", CORRECTION_WRITES[stop])
    index = _index(root)
    active = [n for n in [index["old1"], *_new(index)] if n["status"] == "active"]
    assert active, f"stopped after {stop}: neither fact active in the index"


@pytest.mark.parametrize("stop", CORRECTION_WRITES)
def test_r3_correction_stopped_never_supersedes_by_a_lost_fact(root, stop):
    stop_at = CORRECTION_WRITES[stop]
    _stop(root, "correct", stop_at)
    _sync()
    for store in (_file(), _index(root)):
        if store["old1"]["status"] == "contradicted":
            successor = store.get(store["old1"]["superseded_by"])
            assert successor and successor["status"] == "active", f"stop {stop_at}: old fact superseded by a fact not held"
            assert successor["content"] == "The new fact"


def test_r4_correction_stopped_after_the_new_fact_leaves_both_active(root):
    _stop(root, "correct", 1)
    _sync()
    index = _index(root)
    assert index["old1"]["status"] == "active"
    assert [n["status"] for n in _new(index)] == ["active"]


def _correct_again(root):
    from synapt.recall import server
    db = RecallDB(live_store_path(project_index_dir(root)))
    try:
        with patch.object(server, "get_embedding_provider", return_value=None), \
             patch.object(server, "_invalidate_cache"):
            return _correct(server, db)
    finally:
        db.close()


@pytest.mark.parametrize("stop_at,sync", [(1, True), (2, True), (1, False), (2, False), (3, False)])
def test_r4_correction_stopped_then_corrected_again_holds_one_new_fact(root, stop_at, sync):
    _stop(root, "correct", stop_at)
    if sync:
        _sync()
    # The old fact is the first of its line: no lineage of its own, so its id stands for it.
    assert _index(root)["old1"]["lineage_id"] == ""
    assert _correct_again(root).startswith("Corrected:")
    for store in (_file(), _index(root)):
        new = _new(store)
        assert [n["status"] for n in new] == ["active"], f"stop {stop_at}: {len(new)} new facts"
        assert store["old1"]["status"] == "contradicted"
        assert store["old1"]["superseded_by"] == new[0]["id"]


def test_r4_correction_does_not_take_the_same_words_from_another_line(root):
    from synapt.recall import server
    with patch.object(server, "get_embedding_provider", return_value=None), \
         patch.object(server, "_invalidate_cache"):
        server.recall_save(content="The old fact", category="fact", node_id="old1")
        server.recall_save(content="The new fact", category="fact", node_id="other1")
    assert _correct_again(root).startswith("Corrected:")
    for store in (_file(), _index(root)):
        assert store["other1"]["status"] == "active"
        successor = store["old1"]["superseded_by"]
        assert successor != "other1"
        assert store[successor]["content"] == "The new fact"


SEARCH = """
import sys
from synapt.recall import server
print(server.recall_search(sys.argv[1], include_historical=sys.argv[2] == "1"))
"""


def _search(root, query, include_historical=False):
    env = dict(os.environ, SYNAPT_RECALL_ROOT=str(root), PYTHONIOENCODING="utf-8")
    env.pop("GRIPSPACE_ROOT", None)
    done = subprocess.run(
        [sys.executable, "-c", SEARCH, query, "1" if include_historical else "0"],
        capture_output=True, text=True, encoding="utf-8", timeout=120, env=env,
    )
    assert done.returncode == 0, done.stderr[-800:]
    return done.stdout


def test_r4_correction_stopped_then_corrected_with_other_words_keeps_both_new_facts(root):
    """Other words find no fact to take: the first new fact stays active beside the second until retracted."""
    _stop(root, "correct", 2)
    from synapt.recall import server
    db = RecallDB(live_store_path(project_index_dir(root)))
    try:
        with patch.object(server, "get_embedding_provider", return_value=None), \
             patch.object(server, "_invalidate_cache"):
            assert _correct(server, db, "The other claim").startswith("Corrected:")
    finally:
        db.close()
    first = _new(_file())[0]["id"]
    second = [i for i, n in _file().items() if n.get("content") == "The other claim"]
    assert len(second) == 1
    second = second[0]
    for store in (_file(), _index(root)):
        assert [i for i, n in store.items() if n.get("content") == "The other claim"] == [second]
        assert store["old1"]["status"] == "contradicted"
        assert store["old1"]["superseded_by"] == second
        assert store[second]["status"] == "active"
        assert store[first]["status"] == "active"
    # "new" is a word only the first has, "claim" one only the second has.
    assert "The new fact" in _search(root, "new")
    assert "The other claim" in _search(root, "claim")
    with patch.object(server, "_invalidate_cache"):
        assert server.recall_save(node_id=first, retract=True).startswith("Knowledge node retracted")
    for store in (_file(), _index(root)):
        assert store[first]["status"] == "retracted"
        assert store[second]["status"] == "active"
    assert "The other claim" in _search(root, "claim")


def test_r5_retract_of_a_node_the_file_lacks_still_retracts_the_index(root):
    db = RecallDB(live_store_path(project_index_dir(root)))
    db.upsert_knowledge_node({"id": "dbonly", "content": "Only in the index", "category": "fact", "status": "active"})
    db.close()
    from synapt.recall import server
    with patch.object(server, "_invalidate_cache"):
        out = server.recall_save(node_id="dbonly", retract=True)
    assert out.startswith("Knowledge node retracted"), out
    assert _index(root)["dbonly"]["status"] == "retracted"


def _locked(root, call):
    """Run *call* while a second connection holds the index's write lock, with a short wait."""
    from synapt.recall import server
    upsert = RecallDB.upsert_knowledge_node

    def short_wait(self, node):
        self._conn.execute("PRAGMA busy_timeout=200")
        return upsert(self, node)

    holder = sqlite3.connect(str(live_store_path(project_index_dir(root))), timeout=0.2)
    holder.execute("BEGIN IMMEDIATE")
    try:
        with patch.object(RecallDB, "upsert_knowledge_node", short_wait), \
             patch.object(server, "get_embedding_provider", return_value=None), \
             patch.object(server, "_invalidate_cache"):
            return call(server)
    finally:
        holder.rollback()
        holder.close()


def test_r6_retract_with_a_locked_index_says_what_holds(root):
    from synapt.recall import server
    with patch.object(server, "get_embedding_provider", return_value=None), \
         patch.object(server, "_invalidate_cache"):
        server.recall_save(content="The old fact", category="fact", node_id="old1")
    out = _locked(root, lambda s: s.recall_save(node_id="old1", retract=True))
    assert _file()["old1"]["status"] == "retracted"
    assert "retracted in knowledge.jsonl" in out and "until the next sync" in out, out
    assert _index(root)["old1"]["status"] == "active"
    _sync()
    assert _index(root)["old1"]["status"] == "retracted"


def test_r6_correction_with_a_locked_index_says_what_holds(root):
    from synapt.recall import server
    with patch.object(server, "get_embedding_provider", return_value=None), \
         patch.object(server, "_invalidate_cache"):
        server.recall_save(content="The old fact", category="fact", node_id="old1")
    db = RecallDB(live_store_path(project_index_dir(root)))
    try:
        out = _locked(root, lambda s: _correct(s, db))
    finally:
        db.close()
    assert _file()["old1"]["status"] == "contradicted"
    assert out.startswith("Corrected in knowledge.jsonl") and "until the next sync" in out, out
    assert _index(root)["old1"]["status"] == "active"
    _sync()
    index = _index(root)
    assert index["old1"]["status"] == "contradicted"
    assert index[index["old1"]["superseded_by"]]["content"] == "The new fact"


def test_r6_correction_whose_new_fact_the_index_refuses_keeps_the_old_one(root):
    from synapt.recall import server
    with patch.object(server, "get_embedding_provider", return_value=None), \
         patch.object(server, "_invalidate_cache"):
        server.recall_save(content="The old fact", category="fact", node_id="old1")
    upsert = RecallDB.upsert_knowledge_node

    def refuse_new(self, node):
        if node["id"] != "old1":
            raise sqlite3.OperationalError("disk I/O error")
        return upsert(self, node)

    db = RecallDB(live_store_path(project_index_dir(root)))
    try:
        with patch.object(RecallDB, "upsert_knowledge_node", refuse_new), \
             patch.object(server, "get_embedding_provider", return_value=None), \
             patch.object(server, "_invalidate_cache"):
            out = _correct(server, db)
    finally:
        db.close()
    assert out.startswith("Corrected in knowledge.jsonl") and "until the next sync" in out, out
    assert _index(root)["old1"]["status"] == "active"
    assert not _new(_index(root))
    file = _file()
    assert file["old1"]["status"] == "contradicted"
    assert file[file["old1"]["superseded_by"]]["content"] == "The new fact"
    _sync()
    index = _index(root)
    assert index["old1"]["status"] == "contradicted"
    assert index[index["old1"]["superseded_by"]]["status"] == "active"


def _correct(server, db, text="The new fact"):
    with patch.object(server, "_get_index", return_value=SimpleNamespace(_db=db)):
        return server.recall_contradict(action="correct", old_node_id="old1", new_content=text)


def test_r6_correction_with_a_locked_index_says_a_key_was_taken_out(root):
    from synapt.recall import server
    from synapt.recall.scrub import TAKEN_OUT
    key = "hf_" + "Zq9Xw7" * 5
    with patch.object(server, "get_embedding_provider", return_value=None), \
         patch.object(server, "_invalidate_cache"):
        server.recall_save(content="The old fact", category="fact", node_id="old1")
    db = RecallDB(live_store_path(project_index_dir(root)))
    try:
        out = _locked(root, lambda s: _correct(s, db, f"my key is {key}"))
    finally:
        db.close()
    assert out.startswith("Corrected in knowledge.jsonl"), out
    assert out.count(TAKEN_OUT) == 1 and key not in out, out

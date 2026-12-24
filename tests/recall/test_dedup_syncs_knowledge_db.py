"""dedup_knowledge_nodes finishes the job in both stores.

The dedup marks the older of two near-duplicate nodes ``contradicted`` and moves its sources onto the survivor, and
it used to rewrite knowledge.jsonl only. Search and quick read the knowledge DB, so until some later sync a merged
duplicate stayed active there and was served beside its survivor. Reached through ``synapt recall build``, whose
dedup call had no sync after it.
"""

import re
from unittest.mock import patch

import pytest

OLD = "The kestrel deploy runs on the quartzline hosts"
NEW = "The kestrel deploy runs on quartzline hosts"


def _kn_ids(query):
    """Ids of the knowledge nodes quick serves. Quick also serves transcript chunks, so match on ids, not words."""
    from synapt.recall.server import recall_quick

    with patch("synapt.recall.server.get_embedding_provider", return_value=None):
        out = recall_quick(query, detect_contradictions=False)
    return set(re.findall(r"\[knowledge #(\w+)\]", out))


def _db_node(node_id):
    from synapt.recall.core import project_index_dir
    from synapt.recall.sharded_db import ShardedRecallDB

    db = ShardedRecallDB.open(project_index_dir())
    try:
        return db.get_knowledge_node(node_id)
    finally:
        db.close()


def _jsonl_status(node_id):
    from synapt.recall.knowledge import _knowledge_path, read_nodes

    found = [n for n in read_nodes(_knowledge_path()) if n.id == node_id]
    return found[-1].status if found else None


def _make_store(layout):
    """Two near-duplicate nodes, the older (kd1, session s2) saved first so kx1 survives the merge."""
    from synapt.recall import server
    from synapt.recall.core import project_index_dir
    from synapt.recall.server import recall_save
    from synapt.recall.sharding import is_sharded
    from synapt.recall.storage import RecallDB

    index_dir = project_index_dir()
    if layout == "sharded":
        index_dir.mkdir(parents=True, exist_ok=True)
        RecallDB(index_dir / "index.db").close()
        RecallDB(index_dir / "data_001.db").close()
    with patch("synapt.recall.server.get_embedding_provider", return_value=None):
        recall_save(content=OLD, category="fact", node_id="kd1",
                    source_sessions=["s2"], source_turns=["s2:1"])
        recall_save(content=NEW, category="fact", node_id="kx1",
                    source_sessions=["s1"], source_turns=["s1:1"])
    server._invalidate_cache()
    assert is_sharded(project_index_dir()) is (layout == "sharded"), "fixture: the layout under test"


@pytest.fixture(params=["monolithic", "sharded"])
def duplicated(request, owned_recall_root, monkeypatch):
    from synapt.recall import server
    from synapt.recall.knowledge import dedup_knowledge_nodes

    monkeypatch.delenv("GRIPSPACE_ROOT", raising=False)
    _make_store(request.param)
    assert (_jsonl_status("kd1"), _jsonl_status("kx1")) == ("active", "active"), "precondition"
    assert dedup_knowledge_nodes() == 1, "precondition: one merge happened"
    assert _jsonl_status("kd1") == "contradicted", "precondition: the jsonl carries the merge"
    server._invalidate_cache()
    yield request.param
    server._invalidate_cache()


def test_the_merged_duplicate_is_not_active_in_the_db(duplicated):
    assert _db_node("kd1")["status"] != "active"


def test_quick_serves_the_survivor_and_not_the_merged_duplicate(duplicated):
    ids = _kn_ids("kestrel quartzline")
    assert "kx1" in ids, "precondition: the survivor serves"
    assert "kd1" not in ids, ids


def test_the_survivor_carries_the_duplicates_sources_in_the_db(duplicated):
    sessions = _db_node("kx1")["source_sessions"]
    assert {"s1", "s2"} <= set(sessions), sessions


def test_a_second_sync_after_dedup_changes_nothing(duplicated):
    """consolidate syncs again after its dedup call: that second pass must be a no-op in effect."""
    from synapt.recall.consolidate import _sync_knowledge_to_db
    from synapt.recall.knowledge import _knowledge_path

    def view():
        return {i: (_db_node(i)["status"], tuple(sorted(_db_node(i)["source_sessions"])))
                for i in ("kd1", "kx1")}

    before = view()
    _sync_knowledge_to_db(None, _knowledge_path())
    assert view() == before


def test_dedup_with_nothing_to_merge_does_not_sync(owned_recall_root, monkeypatch):
    from synapt.recall.knowledge import dedup_knowledge_nodes

    monkeypatch.delenv("GRIPSPACE_ROOT", raising=False)
    from synapt.recall.server import recall_save

    with patch("synapt.recall.server.get_embedding_provider", return_value=None):
        recall_save(content=OLD, category="fact", node_id="kd1")
        recall_save(content="Obsidian backups rotate weekly", category="fact", node_id="kz1")
    with patch("synapt.recall.consolidate._sync_knowledge_to_db") as sync:
        assert dedup_knowledge_nodes() == 0
    sync.assert_not_called()

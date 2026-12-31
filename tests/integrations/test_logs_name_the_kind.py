"""An integration that meets a damaged fact names the kind of error in its log, and none of the fact's words."""

from __future__ import annotations

import asyncio
import logging

import pytest

from synapt.recall.core import project_data_dir, project_index_dir
from synapt.recall.knowledge import KnowledgeNode, save_knowledge_node
from synapt.recall.storage import RecallDB

WORD = "zanzibar"
KIND = "OperationalError: Could not decode to UTF-8 column 'content'"


@pytest.fixture
def desk(tmp_path, monkeypatch, caplog):
    """A project with one saved fact, whose text in the index is not UTF-8."""
    monkeypatch.setenv("SYNAPT_RECALL_ROOT", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    index = project_index_dir(tmp_path)
    assert index.resolve().is_relative_to(tmp_path.resolve())
    index.mkdir(parents=True)
    node = KnowledgeNode.create(content=f"the {WORD} key", category="workflow")
    save_knowledge_node(node, project_data_dir(tmp_path) / "knowledge.jsonl", index)
    db = RecallDB(index / "recall.db")
    db._conn.execute("UPDATE knowledge SET content = CAST(? AS TEXT)", (f"the {WORD} key ".encode() + b"\xff",))
    db._conn.commit()
    db.close()
    caplog.set_level(logging.DEBUG)
    return tmp_path


def _logged(caplog, name):
    assert WORD not in caplog.text
    return [r.getMessage() for r in caplog.records if r.name == f"synapt.integrations.{name}"]


def test_anthropic(desk, caplog):
    from synapt.integrations.anthropic import _FileCache, _RecallBridge

    _RecallBridge(project_root=desk).load_knowledge_files(_FileCache())
    assert _logged(caplog, "anthropic") == [f"Could not seed knowledge files: {KIND}"]


def test_google_adk_search(desk, caplog):
    pytest.importorskip("google.adk")
    from synapt.integrations.google_adk import SynaptMemoryService

    service = SynaptMemoryService(project_root=desk)
    asyncio.run(service.search_memory(app_name="a", user_id="u", query="key"))
    assert _logged(caplog, "google_adk") == [f"Recall search failed: {KIND}"]


def test_google_adk_save(desk, caplog, monkeypatch):
    pytest.importorskip("google.adk")
    from synapt.integrations import google_adk
    from synapt.recall import knowledge

    def refused(*args):
        raise RuntimeError(f"could not write the {WORD} key")

    monkeypatch.setattr(knowledge, "save_knowledge_node", refused)
    service = google_adk.SynaptMemoryService(project_root=desk)
    service._save_to_recall(app_name="a", user_id="u", text="tea at four", author="user")
    assert _logged(caplog, "google_adk") == ["Recall save failed: RuntimeError"]


def test_openai_agents(desk, caplog, monkeypatch):
    pytest.importorskip("agents")
    from synapt.integrations.openai_agents import SynaptSession
    from synapt.recall import server

    def refused(**kwargs):
        raise RuntimeError(f"could not read the {WORD} key")

    monkeypatch.setattr(server, "recall_search", refused)
    session = SynaptSession(session_id="s", db_path=desk / "s.db")
    try:
        assert session.get_memory_context("key") == ""
    finally:
        session.close()
    assert _logged(caplog, "openai_agents") == ["Memory context retrieval failed: RuntimeError"]

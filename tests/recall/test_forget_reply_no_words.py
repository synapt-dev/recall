"""recall_contradict(action="forget") answers with the id and the state, never the words of the fact.

A person who forgets a fact has taken its words back. The answer goes into the session transcript,
which recall archives and searches, so words said again there stay findable after the fact is gone.
"""

import json
from unittest.mock import patch

import pytest

from synapt.recall import knowledge as K
from synapt.recall.core import project_index_dir

# No word of a fact is in the answer's own words, so any word of it found there was said back.
FACTS = {
    "ordinary": ("ordinary00fact", "kestrel deploys onto quartzline hosts"),
    "shorter-than-id": ("shorterthantheid00fact", "plumwort"),
    "line-end": ("lineend00fact", "marrowfen glimmers\nbasaltwing hums"),
}
HALF_PAIR = ("halfpair00fact", "lone \ud83d tallowmere")


@pytest.fixture
def home(tmp_path, monkeypatch):
    """A made-up home inside the row's own folder, so no row reads a real one."""
    h = tmp_path / "home" / "someone"
    h.mkdir(parents=True)
    for name in ("HOME", "USERPROFILE"):
        monkeypatch.setenv(name, str(h))
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(h / ".claude"))
    return h


@pytest.fixture
def root(home, owned_recall_root, monkeypatch):
    monkeypatch.setenv("SYNAPT_NO_EMBED", "1")
    assert owned_recall_root in K._knowledge_path().parents
    assert owned_recall_root in project_index_dir().parents
    return owned_recall_root


def _save(node_id, words):
    """The fact saved to the file and the index the way a person saves it."""
    from synapt.recall import server

    said = server.recall_save(content=words, category="fact", node_id=node_id)
    assert said.startswith("Knowledge node"), said


def _forget(node_id):
    from synapt.recall import server

    server._invalidate_cache()
    try:
        return server.recall_contradict(action="forget", old_node_id=node_id)
    finally:
        server._invalidate_cache()


def _words(words):
    return [w for w in words.replace("\ud83d", " ").split() if len(w) > 1] + ["\ud83d"]


def _says_no_words(said, words):
    for w in _words(words):
        assert w not in said, (w, said)


def _index_status(node_id):
    from synapt.recall.sharded_db import ShardedRecallDB

    db = ShardedRecallDB.open(project_index_dir())
    try:
        return db.get_knowledge_node(node_id)["status"]
    finally:
        db.close()


def _last_line(node_id):
    with open(K._knowledge_path(), encoding="utf-8", newline="") as f:
        return [json.loads(x) for x in f.read().split("\n") if x and json.loads(x).get("id") == node_id][-1]


@pytest.mark.parametrize("node_id,words", FACTS.values(), ids=FACTS.keys())
def test_the_answer_names_the_id_and_the_state_and_no_words(root, node_id, words):
    _save(node_id, words)
    said = _forget(node_id)
    assert {n.id: n.status for n in K.read_nodes(K._knowledge_path())}[node_id] == "archived"
    assert _index_status(node_id) == "archived"
    assert said == f"Forgotten: node '{node_id}' archived.", said
    _says_no_words(said, words)


@pytest.mark.parametrize("node_id,words", FACTS.values(), ids=FACTS.keys())
def test_the_sentence_on_a_line_with_no_number_starts_after_the_full_stop(root, node_id, words):
    """Such a line hides the fact, so the answer says what to do when it is put right; still no words."""
    _save(node_id, words)
    with open(K._knowledge_path(), "ab") as f:
        f.write(json.dumps({"id": node_id, "content": words, "category": "fact", "revision": "high"}).encode() + b"\n")
    said = _forget(node_id)
    assert _last_line(node_id)["status"] == "archived"
    assert _index_status(node_id) == "archived"
    head = f"Forgotten: node '{node_id}' archived. "
    assert said.startswith(head), said
    note = said[len(head):]
    assert note.startswith("A line of it in knowledge.jsonl") and note.endswith("show the fact again."), said
    assert "no number" in note and "status to archived" in note, said
    _says_no_words(said, words)


def test_a_fact_with_half_a_pair_is_never_said_back(root):
    """A save refuses it and the index cannot hold it, so a line another program wrote is not found to forget."""
    from synapt.recall import server
    from synapt.recall.consolidate import _sync_knowledge_to_db

    node_id, words = HALF_PAIR
    said = server.recall_save(content=words, category="fact", node_id=node_id)
    assert said.startswith("Knowledge save failed"), said
    _says_no_words(said, words)
    kn = K._knowledge_path()
    kn.parent.mkdir(parents=True, exist_ok=True)
    written = json.dumps({"id": node_id, "content": words, "category": "fact", "confidence": 0.8}) + "\n"
    with open(kn, "w", encoding="utf-8", newline="\n") as f:
        f.write(written)
    _sync_knowledge_to_db(None, kn)
    said = _forget(node_id)
    assert said == f"Knowledge node '{node_id}' not found.", said
    with open(kn, encoding="utf-8", newline="") as f:
        assert f.read() == written


def test_nothing_set_the_answer_holds_no_words(home, tmp_path, monkeypatch):
    """The settings a person has when nothing is set: the store found from the folder the agent runs in."""
    for name in ("SYNAPT_RECALL_ROOT", "SYNAPT_RECALL_WORKTREE", "SYNAPT_NO_EMBED", "GRIPSPACE_ROOT"):
        monkeypatch.delenv(name, raising=False)
    project = tmp_path / "work" / "project"
    project.mkdir(parents=True)
    monkeypatch.chdir(project)
    assert tmp_path in project_index_dir().parents, project_index_dir()
    node_id, words = FACTS["ordinary"]
    from synapt.recall import server

    with patch("synapt.recall.server.get_embedding_provider", return_value=None):
        assert server.recall_save(content=words, category="fact", node_id=node_id).startswith("Knowledge node")
        said = _forget(node_id)
    assert said == f"Forgotten: node '{node_id}' archived.", said
    assert _index_status(node_id) == "archived"

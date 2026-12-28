"""A correction confirmed in a release up to 0.25.2 must stay a correction after the upgrade.

Those releases wrote a confirmed correction to the index only: the old fact "contradicted" there, the new one beside
it. knowledge.jsonl kept the old fact active and never got the new one. Whatever reads the file, or copies it over
the index, then brings the old fact back as true.

No old release is needed: old_store() leaves the same three records behind.
"""
from __future__ import annotations

import argparse
import io
import json

import pytest

from conftest import assistant_entry, user_text_entry, write_jsonl
from synapt.recall import cli, consolidate, knowledge
from synapt.recall.core import TranscriptIndex, project_index_dir
from synapt.recall.journal import JournalEntry, _journal_path, append_entry
from synapt.recall.knowledge import KnowledgeNode, append_node, read_nodes
from synapt.recall.sharding import live_store_path
from synapt.recall.storage import RecallDB

SAVED, CORRECTED, LATER = (f"2026-03-0{day}T10:00:00+00:00" for day in (1, 2, 3))
OLD, NEW = "The ferry leaves from the north pier", "The ferry leaves from the south pier"
TWICE = "The lamp in the barn is green"


@pytest.fixture
def project(tmp_path, monkeypatch):
    work, home = tmp_path / "proj", tmp_path / "home"
    work.mkdir()
    home.mkdir()
    for name in ("GRIPSPACE_ROOT", "SYNAPT_USE_EXTRACT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("SYNAPT_RECALL_ROOT", str(work))
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.chdir(work)
    assert project_index_dir(None).resolve().is_relative_to(tmp_path.resolve())
    return work


def _db():
    return RecallDB(live_store_path(project_index_dir(None)))


def _fact(node_id, text):
    return KnowledgeNode(id=node_id, content=text, category="fact", confidence=0.8,
                         created_at=SAVED, updated_at=SAVED)


def old_store(successor=True, file_later=False):
    """What a release up to 0.25.2 leaves after one save and one confirmed correction."""
    path = knowledge._knowledge_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    old = _fact("old1", OLD)
    append_node(old, path)                                      # the file: the old fact, active, and nothing else
    if file_later:                                              # the person saved it again after the correction
        append_node(KnowledgeNode(**{**old.to_dict(), "updated_at": LATER}), path)
    project_index_dir(None).mkdir(parents=True, exist_ok=True)
    with _db() as db:                                           # the index: the pair, as _apply_supersession left it
        db.upsert_knowledge_node({**old.to_dict(), "status": "contradicted", "superseded_by": "new1",
                                  "contradiction_note": "moved", "valid_until": CORRECTED,
                                  "updated_at": CORRECTED, "lineage_id": "old1"})
        if successor:
            db.upsert_knowledge_node({**_fact("new1", NEW).to_dict(), "created_at": CORRECTED,
                                      "updated_at": CORRECTED, "valid_from": CORRECTED,
                                      "version": 2, "lineage_id": "old1"})


def start(monkeypatch, capsys):
    """What the session start prints."""
    monkeypatch.setattr(cli, "_spawn_session_start_catchup", lambda project: False)
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps({"source": "startup"})))
    capsys.readouterr()
    cli.cmd_hook(argparse.Namespace(event="session-start"))
    return capsys.readouterr().out


def consolidate_without_a_model(monkeypatch):
    """A run that finds a group and no model: it changes no fact, and copies the file over the index."""
    for n in (1, 2, 3):
        append_entry(JournalEntry(
            timestamp=f"2026-03-0{n}T12:00:00+00:00", session_id=f"s{n}", focus="Repair the harbour crane motor",
            done=["Repaired the harbour crane motor"], decisions=["Use the spare harbour crane motor"],
        ), _journal_path(None))
    monkeypatch.setattr(consolidate, "_get_consolidation_client", lambda *a, **k: None)
    result = consolidate.consolidate(force=True)
    assert result.clusters_found and result.inference_unavailable, "the run never came to the copy"


def build(tmp_path):
    source = tmp_path / "source"
    source.mkdir(exist_ok=True)
    write_jsonl(source / "one.jsonl", [
        user_text_entry("where do owls nest", uuid="u1", ts="2026-03-01T10:00:00Z"),
        assistant_entry(text="in the old barn", uuid="a1", ts="2026-03-01T10:00:30Z")])
    cli._archive_and_build(None, source_dirs=[source], use_embeddings=False, incremental=True)


def build_that_merges(tmp_path):
    """A build in which two facts say the same words, so the merge copies the file over the index."""
    for n in (1, 2):
        append_node(_fact(f"twin{n}", TWICE), knowledge._knowledge_path())
    build(tmp_path)
    assert [n.status for n in read_nodes(knowledge._knowledge_path()) if n.content == TWICE].count("active") == 1


def states():
    """Each fact's state in the index and in the file."""
    with _db() as db:
        index = {n["id"]: n["status"] for n in db.load_knowledge_nodes(status=None)}
    return index, {n.id: n.status for n in read_nodes(knowledge._knowledge_path())}


def search(words="ferry pier"):
    index = TranscriptIndex.load(project_index_dir(None), use_embeddings=False)
    try:
        return index.lookup(words)
    finally:
        index._db.close()


def only_the_new_one(text):
    assert NEW in text, "the corrected fact is gone"
    assert OLD not in text, "the fact the person corrected is back"


def test_start_shows_the_new_fact_only(project, monkeypatch, capsys):
    old_store()
    only_the_new_one(start(monkeypatch, capsys))


def test_consolidate_keeps_the_correction(project, monkeypatch, capsys):
    old_store()
    consolidate_without_a_model(monkeypatch)
    index, _ = states()
    assert (index["old1"], index["new1"]) == ("contradicted", "active")
    only_the_new_one(search())
    only_the_new_one(start(monkeypatch, capsys))


def test_a_build_that_merges_keeps_the_correction(project, tmp_path, monkeypatch, capsys):
    old_store()
    build_that_merges(tmp_path)
    index, _ = states()
    assert (index["old1"], index["new1"]) == ("contradicted", "active")
    only_the_new_one(search())
    only_the_new_one(start(monkeypatch, capsys))


def test_a_plain_build_carries_the_correction_into_the_file(project, tmp_path):
    old_store()
    build(tmp_path)
    build(tmp_path)
    assert states() == ({"old1": "contradicted", "new1": "active"},) * 2
    [old] = [n for n in read_nodes(knowledge._knowledge_path()) if n.id == "old1"]
    assert (old.superseded_by, old.contradiction_note, old.valid_until) == ("new1", "moved", CORRECTED)


# What the carrying must not do.

def test_a_plain_build_leaves_the_index_right(project, tmp_path):
    old_store()
    build(tmp_path)
    assert states()[0] == {"old1": "contradicted", "new1": "active"}
    only_the_new_one(search())


def test_a_fact_saved_again_after_the_correction_stays(project, tmp_path, monkeypatch, capsys):
    old_store(file_later=True)
    build(tmp_path)
    assert states()[0]["old1"] == states()[1]["old1"] == "active"
    assert OLD in start(monkeypatch, capsys)


def test_no_fact_is_hidden_for_a_successor_nobody_holds(project, tmp_path, monkeypatch, capsys):
    old_store(successor=False)
    build(tmp_path)
    assert states()[1]["old1"] == "active"
    assert OLD in start(monkeypatch, capsys)


def test_a_successor_corrected_or_taken_back_later_stays_so(project, tmp_path, monkeypatch, capsys):
    """The chain old -> new -> newer, all in the index only; and a last one the person took back."""
    old_store()
    newer = _fact("new2", "The ferry leaves from the west pier").to_dict()
    with _db() as db:
        db.upsert_knowledge_node({**_fact("new1", NEW).to_dict(), "status": "contradicted", "superseded_by": "new2",
                                  "updated_at": LATER, "lineage_id": "old1"})
        db.upsert_knowledge_node({**newer, "status": "contradicted", "updated_at": LATER, "lineage_id": "old1"})
    assert "ferry" not in start(monkeypatch, capsys)
    build(tmp_path)
    assert states() == ({"old1": "contradicted", "new1": "contradicted", "new2": "contradicted"},) * 2
    assert "ferry" not in start(monkeypatch, capsys)


def test_a_split_store_keeps_the_correction(project, monkeypatch, capsys):
    index_dir = project_index_dir(None)
    index_dir.mkdir(parents=True)
    RecallDB(index_dir / "index.db").close()
    assert live_store_path(index_dir).name == "index.db"
    old_store()
    only_the_new_one(start(monkeypatch, capsys))
    consolidate._sync_knowledge_to_db(None, knowledge._knowledge_path())
    assert states() == ({"old1": "contradicted", "new1": "active"},) * 2


def test_the_start_writes_nothing(project, monkeypatch, capsys):
    old_store()
    file = knowledge._knowledge_path()
    before = file.read_bytes(), live_store_path(project_index_dir(None)).read_bytes()
    start(monkeypatch, capsys)
    assert (file.read_bytes(), live_store_path(project_index_dir(None)).read_bytes()) == before


def test_a_correction_is_carried_once(project):
    old_store()
    path, index_dir = knowledge._knowledge_path(), project_index_dir(None)
    assert [knowledge.carry_corrections(path, index_dir) for _ in range(2)] == [2, 0]


def test_a_successor_whose_line_is_damaged_is_not_filled_in(project, monkeypatch, capsys):
    """The index may hold an older word on it than the line that cannot be read."""
    old_store()
    file = knowledge._knowledge_path()
    with open(file, "ab") as f:
        f.write(b'{"id": "new1", "content": 7, "category": "fact", "confidence": 0.8, "status": "active"}\n')
    assert "new1" in knowledge.left_out(file)
    before = file.read_bytes()
    assert knowledge.carry_corrections(file, project_index_dir(None)) == 0
    assert file.read_bytes() == before
    assert OLD in start(monkeypatch, capsys)


def test_a_build_with_nothing_to_read_carries_it(project, tmp_path):
    """No transcript at all: such a build stops early, after the saved facts."""
    old_store()
    (tmp_path / "none").mkdir()
    cli._archive_and_build(None, source_dirs=[tmp_path / "none"], use_embeddings=False, incremental=True)
    assert states() == ({"old1": "contradicted", "new1": "active"},) * 2


def test_a_corrected_fact_is_no_twin_to_merge_with(project, tmp_path, monkeypatch, capsys):
    """A merge stamps the fact it keeps as changed now, later than the correction: the old one must be out by then."""
    old_store()
    twin = KnowledgeNode(**{**_fact("twin", OLD).to_dict(), "created_at": "2026-02-01T10:00:00+00:00"})
    append_node(twin, knowledge._knowledge_path())
    build(tmp_path)
    index, file = states()
    assert (index["old1"], file["old1"]) == ("contradicted", "contradicted")
    [old] = [n for n in read_nodes(knowledge._knowledge_path()) if n.id == "old1"]
    assert old.superseded_by == "new1"


def test_a_consolidation_has_it_before_the_model_is_asked(project, monkeypatch):
    """What the model is shown as known, and may confirm, is the corrected fact."""
    old_store()
    seen = []
    known = consolidate.read_nodes
    monkeypatch.setattr(consolidate, "read_nodes", lambda *a, **k: seen.append(known(*a, **k)) or seen[-1])
    consolidate_without_a_model(monkeypatch)
    assert [n.id for n in seen[0]] == ["new1"]

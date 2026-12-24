"""A merge keeps every turn of two sessions whose ids share the first 8 characters, one in each store."""

import pytest

from synapt.recall import cli, codex
from synapt.recall.archive import export_recall_archive, import_recall_archive
from synapt.recall.consolidate import resolve_source_offsets
from synapt.recall.core import project_archive_dir
from synapt.recall.knowledge import KnowledgeNode, read_nodes, save_knowledge_node
from tests.recall.test_sessions_sharing_a_short_id import A, B, SHORT, Store

BOTH = {f"{SHORT}:t0": ("a", "alpha"), f"{B}:t0": ("b", "bravo"), f"{B}:t1": ("b", "beta")}


@pytest.fixture(params=["codex", "claude"])
def stores(request, tmp_path, monkeypatch):
    """Make a store by name; every step runs from inside the project it is about."""
    monkeypatch.setattr(cli, "project_transcript_dirs", lambda *a, **k: [])
    monkeypatch.setattr(codex, "list_codex_transcripts", lambda *a, **k: [])

    class Stores:
        def make(self, name, **sessions):
            project = tmp_path / name
            project_archive_dir(project).mkdir(parents=True)
            store = Store(project, request.param)
            for sid, words in sessions.items():
                store.write({"a": A, "b": B}[sid], *words)
            self.build(store)
            return store

        def build(self, store):
            monkeypatch.chdir(store.project)
            store.build()

        def merge(self, source, into):
            monkeypatch.chdir(source.project)
            for path in project_archive_dir(source.project).glob("*.jsonl*"):
                path.unlink()  # no transcript behind the turns: a later build cannot bring one back
            archive = export_recall_archive(source.project, tmp_path / f"{source.project.name}.synapt-archive")
            monkeypatch.chdir(into.project)
            import_recall_archive(into.project, tmp_path / f"{source.project.name}.synapt-archive", mode="merge")
            return archive

    return Stores()


def test_every_turn_is_there_after_the_merge_and_after_a_build(stores):
    ours, theirs = stores.make("ours", a=["alpha"]), stores.make("theirs", b=["bravo", "beta"])
    assert set(theirs.names()) == {f"{SHORT}:t0", f"{SHORT}:t1"}  # each store alone gives out the short name
    stores.merge(theirs, into=ours)
    assert ours.names() == BOTH
    stores.build(ours)
    assert ours.names() == BOTH


def test_our_turns_keep_their_names_when_the_other_id_is_smaller(stores):
    ours, theirs = stores.make("ours", b=["bravo", "beta"]), stores.make("theirs", a=["alpha"])
    before = ours.names()
    stores.merge(theirs, into=ours)
    assert ours.names() == {**before, f"{A}:t0": ("a", "alpha")}


def test_a_second_merge_of_the_same_archive_changes_nothing(stores):
    ours, theirs = stores.make("ours", a=["alpha"]), stores.make("theirs", b=["bravo", "beta"])
    stores.merge(theirs, into=ours)
    stores.merge(theirs, into=ours)
    assert ours.names() == BOTH


@pytest.mark.parametrize("ours_has_both", [True, False])
def test_one_session_named_short_there_and_whole_here_stays_one(stores, ours_has_both):
    both = {"a": ["alpha"], "b": ["bravo", "beta"]}
    ours = stores.make("ours", **(both if ours_has_both else {"b": ["bravo", "beta"]}))
    theirs = stores.make("theirs", **({"b": ["bravo", "beta"]} if ours_has_both else both))
    before = ours.names()
    stores.merge(theirs, into=ours)
    assert ours.names() == (before if ours_has_both else {**before, f"{A}:t0": ("a", "alpha")})


def test_a_saved_fact_still_finds_its_turn(stores):
    ours, theirs = stores.make("ours", a=["alpha"]), stores.make("theirs", b=["bravo", "beta"])
    fact = KnowledgeNode.create("The reply to bravo", "workflow", source_sessions=[B], source_turns=[f"{B}:0"])
    save_knowledge_node(fact, theirs.index_dir.parent / "knowledge.jsonl", theirs.index_dir)
    stores.merge(theirs, into=ours)
    assert resolve_source_offsets(ours.project) == 1
    (node,) = read_nodes(ours.index_dir.parent / "knowledge.jsonl")
    assert [(o["s"], o["t"]) for o in node.source_offsets] == [(B, 0)]


def test_merging_again_brings_back_what_an_older_merge_left_out(stores, monkeypatch):
    ours, theirs = stores.make("ours", a=["alpha"]), stores.make("theirs", b=["bravo", "beta"])
    with monkeypatch.context() as older:
        older.setattr("synapt.recall.core.settle_turn_names", lambda chunks, named: None)
        stores.merge(theirs, into=ours)
    assert ("b", "bravo") not in ours.names().values()
    stores.merge(theirs, into=ours)
    assert ours.names() == {f"{SHORT}:t0": ("a", "alpha"), f"{B}:t0": ("b", "bravo"), f"{SHORT}:t1": ("b", "beta")}

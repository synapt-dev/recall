"""consolidate drops a new fact, or hides a saved one, only when both say the same words.

A close match that says other words ("deploy ..." and "do not deploy ...", "use tabs" and
"use tabs only in Makefiles") keeps both facts in search, and the saved one gets no sources
or confidence from the new one. The model is a stand-in; consolidate() and the store are real.
"""
import json

import pytest

import synapt.recall.consolidate as cons
import synapt.recall.embeddings as embeddings
from synapt.recall.core import project_data_dir, project_index_dir
from synapt.recall.journal import _journal_path
from synapt.recall.knowledge import (
    KnowledgeNode, _knowledge_path, append_node, compute_confidence, read_nodes, update_node,
)
from synapt.recall.sharding import live_store_path
from synapt.recall.storage import RecallDB

DEPLOY = "deploy to staging in web-api v2.1"
SESSIONS = ["s1", "s2", "s3"]


class Model:
    """Gives *content* as one new fact the first time it is asked to consolidate, then nothing."""

    def __init__(self, content):
        self.content, self.prompts = content, []

    def chat(self, messages, **_):
        self.prompts.append(messages[0].content)
        nodes = [] if len(self.prompts) > 1 else [{
            "action": "create", "content": self.content, "category": "convention",
            "confidence": 0.7, "tags": [], "contradiction_note": "", "source_turns": [],
        }]
        return json.dumps({"nodes": nodes})


class Provider:
    """Calls every pair of texts the same meaning, so only the embedding can find the match."""

    def __init__(self):
        self.asked = []

    def embed(self, texts):
        self.asked.append(list(texts))
        return [[1.0, 0.0] for _ in texts]


@pytest.fixture
def project(tmp_path, monkeypatch):
    for var in ("HOME", "USERPROFILE"):
        monkeypatch.setenv(var, str(tmp_path / "home"))
    for var in ("SYNAPT_USE_EXTRACT", "SYNAPT_DISABLE_ENTITY_COLLECTION"):
        monkeypatch.delenv(var, raising=False)
    (tmp_path / "home").mkdir()
    root = tmp_path / "proj"
    root.mkdir()
    monkeypatch.chdir(root)
    store = live_store_path(project_index_dir(root))
    store.parent.mkdir(parents=True, exist_ok=True)
    RecallDB(store).close()
    journal = _journal_path(root)
    journal.parent.mkdir(parents=True, exist_ok=True)
    with open(journal, "a", encoding="utf-8") as f:
        for i, sid in enumerate(SESSIONS):
            f.write(json.dumps({
                "timestamp": "2026-03-01T00:0%d:00+00:00" % i, "session_id": sid,
                "branch": "main", "focus": "staging deploy rules for web-api",
                "done": ["wrote down the staging deploy rule for web-api"], "decisions": [],
                "next_steps": [], "files_modified": [], "git_log": [], "auto": False,
                "enriched": True,
            }) + "\n")
    return root


def _save(root, content):
    node = KnowledgeNode.create(
        content=content, category="convention", source_sessions=["s0"], confidence=0.6,
    )
    append_node(node, _knowledge_path(root))
    return node


def _run(monkeypatch, root, new, **kwargs):
    model = Model(new)
    monkeypatch.setattr(cons, "_get_consolidation_client", lambda *a, **k: model)
    return cons.consolidate(**kwargs), model


def _searched(root, word):
    db = RecallDB(live_store_path(project_index_dir(root)))
    try:
        rows = db.knowledge_by_rowid([rowid for rowid, _ in db.knowledge_fts_search(word)])
        return sorted(row["content"] for row in rows.values())
    finally:
        db.close()


def _both_kept(root, old, new, word):
    nodes = {n.content: n for n in read_nodes(_knowledge_path(root))}
    assert sorted(nodes) == sorted([old.content, new])
    kept = nodes[old.content]
    assert (kept.status, kept.superseded_by) == ("active", "")
    assert (kept.source_sessions, kept.confidence) == (["s0"], 0.6)
    assert nodes[new].status == "active"
    assert sorted(nodes[new].source_sessions) == SESSIONS
    assert _searched(root, word) == sorted([old.content, new])


@pytest.mark.parametrize("saved, new, word", [
    ("do not " + DEPLOY, DEPLOY, "staging"),
    (DEPLOY, "do not " + DEPLOY, "staging"),
    (DEPLOY, "never " + DEPLOY, "staging"),
    ("never " + DEPLOY, DEPLOY, "staging"),
    ("use tabs", "use tabs only in Makefiles", "tabs"),
    ("deploy to staging", "deploy to staging on Fridays", "staging"),
], ids=["deploy-after-do-not", "do-not-after-deploy", "never-after-deploy",
        "deploy-after-never", "tabs-only-in-makefiles", "staging-on-fridays"])
def test_close_facts_with_other_words_both_stay_and_give_no_credit(project, monkeypatch, saved, new, word):
    old = _save(project, saved)
    result, _ = _run(monkeypatch, project, new, project_dir=project)
    assert (result.nodes_created, result.nodes_corroborated) == (1, 0)
    _both_kept(project, old, new, word)


def test_a_restatement_is_one_fact_and_gives_credit_once(project, monkeypatch):
    old = _save(project, "Deploy to staging in web-api v2.1.")
    result, _ = _run(monkeypatch, project, "deploy  to staging in WEB-API v2.1", project_dir=project)
    assert (result.nodes_created, result.nodes_corroborated) == (0, 1)
    nodes = read_nodes(_knowledge_path(project))
    assert [n.id for n in nodes] == [old.id]
    assert nodes[0].content == "Deploy to staging in web-api v2.1."
    assert sorted(nodes[0].source_sessions) == ["s0"] + SESSIONS
    assert nodes[0].confidence == compute_confidence(4)
    assert _searched(project, "staging") == ["Deploy to staging in web-api v2.1."]


def test_default_settings_keep_both_and_ask_no_judge(project, monkeypatch):
    old = _save(project, DEPLOY)
    result, model = _run(monkeypatch, project, "do not " + DEPLOY)
    assert (result.nodes_created, result.nodes_corroborated, result.nodes_contested) == (1, 0, 0)
    _both_kept(project, old, "do not " + DEPLOY, "staging")
    assert not [p for p in model.prompts if "CONFLICT or COMPATIBLE" in p]


class ExtractModel:
    """Stands in for every call the extract path makes: the first journal field it reads gives
    *content* and any *more* as facts (the other fields give none), the action pass creates
    them, and the conflict check answers *answer*."""

    def __init__(self, content, answer, *more):
        self.content, self.answer, self.prompts, self.given = content, answer, [], False
        self.more = more  # further facts given in the same batch, after *content*

    def chat(self, messages, **_):
        prompt = messages[0].content
        self.prompts.append(prompt)
        if "CONFLICT or COMPATIBLE" in prompt:
            return self.answer
        if "New Facts (indexed)" in prompt:
            return json.dumps({"actions": [{"index": 0, "action": "create"}]})
        if self.given:
            return "no fact here"
        self.given = True
        facts = [{"text": text} for text in (self.content, *self.more)]
        return json.dumps({"extracted_at": "2026-03-01T00:00:00Z", "facts": facts,
                           "decisions": [], "temporal_refs": []})


def test_extract_path_conflict_holds_both_for_review_and_keeps_their_words(project, monkeypatch):
    """With SYNAPT_USE_EXTRACT on, a close pair that is not the same words goes to the conflict
    check; when it answers CONFLICT, both facts leave default search and wait for one review."""
    pytest.importorskip("synapt.extract.batch")
    new = "do not " + DEPLOY
    node = KnowledgeNode.create(content=DEPLOY, category="convention", source_sessions=["s0"],
                                confidence=0.6, source_unit_id="u:0:decisions:1")
    append_node(node, _knowledge_path(project))
    db = RecallDB(live_store_path(project_index_dir(project)))
    db.save_knowledge_nodes([node.to_dict()])
    db.close()
    model = ExtractModel(new, "CONFLICT")
    monkeypatch.setattr(cons, "_get_consolidation_client", lambda *a, **k: model)
    monkeypatch.setenv("SYNAPT_USE_EXTRACT", "1")
    result = cons.consolidate(project_dir=project)
    assert len([p for p in model.prompts if "CONFLICT or COMPATIBLE" in p]) == 1
    assert result.nodes_contested == 1
    nodes = read_nodes(_knowledge_path(project))
    assert sorted((n.content, n.status) for n in nodes) == [(DEPLOY, "contested"), (new, "contested")]
    db = RecallDB(live_store_path(project_index_dir(project)))
    try:
        assert len(db.list_pending_contradictions()) == 1
        assert db.knowledge_fts_search("staging") == []
        history = db.knowledge_by_rowid(
            [rowid for rowid, _ in db.knowledge_fts_search("staging", include_historical=True)])
        assert sorted(row["content"] for row in history.values()) == sorted([DEPLOY, new])
    finally:
        db.close()


def test_a_match_found_only_by_the_embedding_keeps_both(project, monkeypatch):
    new = "use tabs only in Makefiles and shell scripts"
    assert cons._jaccard(cons._extract_keywords(new), cons._extract_keywords("use tabs")) < 0.5
    provider = Provider()
    monkeypatch.setattr(embeddings, "get_embedding_provider", lambda *a, **k: provider)
    monkeypatch.setattr(cons, "_inline_emb_provider", None)
    monkeypatch.setattr(cons, "_inline_emb_loaded", False)
    old = _save(project, "use tabs")
    result, _ = _run(monkeypatch, project, new, project_dir=project)
    assert [new, "use tabs"] in provider.asked
    assert (result.nodes_created, result.nodes_corroborated) == (1, 0)
    _both_kept(project, old, new, "tabs")


NOT_DEPLOY = "do not " + DEPLOY
BOTH_ORDERS = pytest.mark.parametrize("first, second", [(NOT_DEPLOY, DEPLOY), (DEPLOY, NOT_DEPLOY)],
                                      ids=["do-not-saved-first", "deploy-saved-first"])
EITHER_SAID = pytest.mark.parametrize("said", [0, 1], ids=["first-said-again", "second-said-again"])


def _save_unit(root, content, unit):
    node = KnowledgeNode.create(content=content, category="convention", source_sessions=["s0"],
                                confidence=0.6, source_unit_id=unit)
    append_node(node, _knowledge_path(root))
    db = RecallDB(live_store_path(project_index_dir(root)))
    db.save_knowledge_nodes([node.to_dict()])
    db.close()
    return node


def _only_said_credited(root, saved, said):
    """saved[said] has the run's sources added; the other is as it was; both stay in search."""
    nodes = {n.id: n for n in read_nodes(_knowledge_path(root))}
    assert sorted(nodes) == sorted(n.id for n in saved)
    for i, old in enumerate(saved):
        node = nodes[old.id]
        assert (node.content, node.status, node.superseded_by) == (old.content, "active", "")
        if i == said:
            assert sorted(node.source_sessions) == ["s0"] + SESSIONS
            assert node.confidence == compute_confidence(4)
        else:
            assert (node.source_sessions, node.confidence) == (["s0"], 0.6)
    assert _searched(root, "staging") == sorted(n.content for n in saved)


@BOTH_ORDERS
@EITHER_SAID
@pytest.mark.parametrize("end", ["", "."], ids=["same-text", "full-stop"])
def test_a_restatement_beside_its_opposite_credits_the_one_it_restates(
        project, monkeypatch, first, second, said, end):
    """Keywords leave out "not", so both saved facts score the same; the one with the same
    words is the match, whichever was saved first."""
    saved = [_save(project, first), _save(project, second)]
    result, _ = _run(monkeypatch, project, saved[said].content + end, project_dir=project)
    assert (result.nodes_created, result.nodes_corroborated, result.nodes_contested) == (0, 1, 0)
    _only_said_credited(project, saved, said)


@BOTH_ORDERS
@EITHER_SAID
def test_extract_path_a_restatement_beside_its_opposite_asks_no_judge(
        project, monkeypatch, first, second, said):
    pytest.importorskip("synapt.extract.batch")
    saved = [_save_unit(project, first, "u:0:decisions:1"), _save_unit(project, second, "u:0:decisions:2")]
    model = ExtractModel(saved[said].content + ".", "CONFLICT")
    monkeypatch.setattr(cons, "_get_consolidation_client", lambda *a, **k: model)
    monkeypatch.setenv("SYNAPT_USE_EXTRACT", "1")
    result = cons.consolidate(project_dir=project)
    assert not [p for p in model.prompts if "CONFLICT or COMPATIBLE" in p]
    assert (result.nodes_created, result.nodes_corroborated, result.nodes_contested) == (0, 1, 0)
    _only_said_credited(project, saved, said)


def test_a_restatement_whose_keywords_score_low_is_credited(project, monkeypatch):
    """Keywords keep the dots at a word's end, so this scores below the threshold; it is
    still the same words, and is credited instead of standing beside the saved fact."""
    new = "Deploy to staging... in web-api v2.1."
    score = cons._jaccard(cons._extract_keywords(new), cons._extract_keywords(DEPLOY))
    assert score < cons._get_dedup_thresholds(None)[0]
    old = _save(project, DEPLOY)
    result, _ = _run(monkeypatch, project, new, project_dir=project)
    assert (result.nodes_created, result.nodes_corroborated) == (0, 1)
    nodes = read_nodes(_knowledge_path(project))
    assert [(n.id, n.content, n.status) for n in nodes] == [(old.id, DEPLOY, "active")]
    assert sorted(nodes[0].source_sessions) == ["s0"] + SESSIONS


def test_a_fact_held_for_review_is_not_credited_by_its_restatement(project, monkeypatch):
    """A fact held for review earlier in the same batch is in the list the lookup reads; its
    restatement does not lift it over the cap for held facts."""
    pytest.importorskip("synapt.extract.batch")
    _save_unit(project, DEPLOY, "u:0:decisions:1")
    model = ExtractModel(NOT_DEPLOY, "CONFLICT", "Do not " + DEPLOY)
    monkeypatch.setattr(cons, "_get_consolidation_client", lambda *a, **k: model)
    monkeypatch.setenv("SYNAPT_USE_EXTRACT", "1")
    cons.consolidate(project_dir=project)
    held = {n.content: n for n in read_nodes(_knowledge_path(project))}[NOT_DEPLOY]
    assert held.status == "contested"
    assert held.confidence <= cons._CONTESTED_CONFIDENCE_CEILING
    assert sorted(held.source_sessions) == SESSIONS


def test_a_retracted_fact_said_again_is_not_credited(project, monkeypatch):
    """The pass is given active facts only, so a retracted one never reaches the lookup and gets
    no credit. Nor is it written again under its id: a person put it down, and it is left alone."""
    old = _save(project, DEPLOY)
    update_node(old.id, {"status": "retracted"}, _knowledge_path(project))
    result, _ = _run(monkeypatch, project, DEPLOY, project_dir=project)
    assert (result.nodes_created, result.nodes_corroborated) == (0, 0)
    nodes = read_nodes(_knowledge_path(project))
    assert [(n.id, n.status) for n in nodes] == [(old.id, "retracted")]
    assert [line.split(".")[0] for line in result.left_alone] == [f"Left alone, retracted: {old.id}"]


# Longer than the 300 characters a fact's id is made from, so what follows does not change the id.
LONG = ("deploy the web-api v2.1 service to the staging cluster after the nightly smoke tests are "
        "green and the release notes are signed by the owner of the change and the database "
        "migration has run against a copy of production data and the feature flags for billing and "
        "search are off and the dashboards for latency and error rate have been open for ten "
        "minutes without an alert")
PAIRS = pytest.mark.parametrize("saved, new", [
    (LONG + " on Fridays and Mondays", LONG + " on Fridays"),
    (LONG + " on Fridays", LONG + " on Fridays and Mondays"),
    (LONG, LONG + " on Fridays"),
    (LONG + " on Fridays", LONG + " never on Fridays"),
    (LONG + " never on Fridays", LONG + " on Fridays"),
], ids=["cut", "cut-turned-round", "more", "other-end", "other-end-turned-round"])


def _facts(root):
    """Every fact in the file by its words, as (id, status, sources)."""
    return {n.content: (n.id, n.status, sorted(n.source_sessions))
            for n in read_nodes(_knowledge_path(root))}


def test_the_long_facts_of_these_rows_share_the_usual_id():
    ids = {KnowledgeNode.create(content=LONG + end, category="convention").id
           for end in ("", " on Fridays", " never on Fridays")}
    assert len(LONG) > 300 and len(ids) == 1


@PAIRS
def test_a_long_fact_that_begins_like_a_saved_one_does_not_replace_it(project, monkeypatch, saved, new):
    old = _save(project, saved)
    result, _ = _run(monkeypatch, project, new, project_dir=project)
    assert (result.nodes_created, result.nodes_corroborated) == (1, 0)
    _both_kept(project, old, new, "staging")
    assert _facts(project)[saved][0] == old.id


@PAIRS
def test_the_same_long_fact_said_again_is_credited_and_never_made_twice(project, monkeypatch, saved, new):
    old = _save(project, saved)
    _run(monkeypatch, project, new, project_dir=project)
    before = _facts(project)
    # The answer for these entries is kept, and a kept one is skipped: the model would not be asked.
    (project_data_dir(project) / "consolidation_cache.jsonl").unlink()
    result, model = _run(monkeypatch, project, new + ".", project_dir=project, force=True)
    assert model.prompts
    assert (result.nodes_created, result.nodes_corroborated) == (0, 1)
    assert _facts(project) == before
    assert before[saved] == (old.id, "active", ["s0"])


def test_a_retracted_long_fact_keeps_its_words_when_another_begins_like_it(project, monkeypatch):
    """The pass is given active facts only; the id it must keep off is in the file."""
    old = _save(project, LONG + " on Fridays")
    update_node(old.id, {"status": "retracted"}, _knowledge_path(project))
    _run(monkeypatch, project, LONG + " never on Fridays", project_dir=project)
    facts = _facts(project)
    assert facts[LONG + " on Fridays"] == (old.id, "retracted", ["s0"])
    assert facts[LONG + " never on Fridays"][1:] == ("active", SESSIONS)


def test_two_new_long_facts_of_one_batch_that_begin_alike_are_both_kept(project, monkeypatch):
    pytest.importorskip("synapt.extract.batch")
    new = [LONG + " on Fridays", LONG + " never on Fridays", LONG]
    model = ExtractModel(new[0], "COMPATIBLE", *new[1:])
    monkeypatch.setattr(cons, "_get_consolidation_client", lambda *a, **k: model)
    monkeypatch.setenv("SYNAPT_USE_EXTRACT", "1")
    cons.consolidate(project_dir=project)
    facts = _facts(project)
    assert sorted(facts) == sorted(new)
    assert len({node_id for node_id, _, _ in facts.values()}) == 3


def test_a_long_fact_that_conflicts_with_one_that_begins_alike_keeps_both_words(project, monkeypatch):
    """The conflict path makes its fact at a place of its own."""
    pytest.importorskip("synapt.extract.batch")
    old = _save_unit(project, LONG + " on Fridays", "u:0:decisions:1")
    new = LONG + " never on Fridays"
    model = ExtractModel(new, "CONFLICT")
    monkeypatch.setattr(cons, "_get_consolidation_client", lambda *a, **k: model)
    monkeypatch.setenv("SYNAPT_USE_EXTRACT", "1")
    result = cons.consolidate(project_dir=project)
    assert result.nodes_contested == 1
    facts = _facts(project)
    assert facts[old.content] == (old.id, "contested", ["s0"])
    assert facts[new][1:] == ("contested", SESSIONS)
    db = RecallDB(live_store_path(project_index_dir(project)))
    try:
        review = db.list_pending_contradictions()
    finally:
        db.close()
    assert [(r["old_node_id"], r["new_node_id"]) for r in review] == [(old.id, facts[new][0])]


def test_without_an_index_a_contradiction_that_begins_alike_keeps_the_old_words(tmp_path):
    """With no index there is no review, so the pass replaces the old fact itself."""
    path = tmp_path / "knowledge.jsonl"
    old = KnowledgeNode.create(content=LONG + " on Fridays", category="convention", source_sessions=["s0"])
    append_node(old, path)
    cons._apply_consolidation_result(
        {"nodes": [{"action": "contradict", "existing_id": old.id, "content": LONG + " never on Fridays",
                    "category": "convention", "contradiction_note": "changed"}]},
        read_nodes(path, status="active"), [], path,
    )
    nodes = {n.content: n for n in read_nodes(path)}
    assert sorted(nodes) == sorted([LONG + " on Fridays", LONG + " never on Fridays"])
    assert nodes[old.content].status == "contradicted"
    assert nodes[old.content].superseded_by == nodes[LONG + " never on Fridays"].id
    assert nodes[old.content].id == old.id


def test_a_fact_corrected_in_place_is_not_written_over_by_its_first_words(project, monkeypatch):
    """An edit keeps the id of the first words, so old notes that say them give that id again."""
    pytest.importorskip("mcp")
    from synapt.recall.server import recall_save
    first, corrected = "deploy web-api v2.1 to staging", "deploy web-api v2.1 to production"
    old = _save(project, first)
    recall_save(content=corrected, category="convention", node_id=old.id)
    assert _facts(project)[corrected][0] == old.id
    _run(monkeypatch, project, first, project_dir=project)
    facts = _facts(project)
    assert sorted(facts) == sorted([first, corrected])
    assert facts[corrected][:2] == (old.id, "active")
    assert facts[first][0] != old.id

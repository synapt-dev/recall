"""consolidate's two duplicate checks do no more work than they need, and find the same as before.

At 8,000 facts each new fact embedded the whole store again (25 seconds), and the last step
compared every pair in Python (over 20 minutes), so the nightly run was stopped before it wrote.
Everything here is made up; the store is in a temporary folder.
"""
import json
import random
import sys
import warnings

import pytest

import synapt.recall.consolidate as cons
import synapt.recall.embeddings as embeddings
import synapt.recall.knowledge as K
from synapt.recall.clustering import _jaccard
from synapt.recall.core import project_data_dir, project_index_dir
from synapt.recall.sharding import live_store_path
from synapt.recall.storage import RecallDB
from synapt.recall.vector_math import cosine_similarity


class Provider:
    """A vector for each text, from *table* or made from its words; keeps what it was asked."""

    def __init__(self, table=None):
        self.table, self.asked = table or {}, []

    def embed(self, texts):
        self.asked.append(list(texts))
        return [self.table.get(t) or self._of(t) for t in texts]

    @staticmethod
    def _of(text):
        vector = [0.0] * 16
        for word in text.lower().rstrip(".").split():
            vector[sum(map(ord, word)) % 16] += 1.0
        return vector


@pytest.fixture
def root(tmp_path, monkeypatch):
    for var in ("HOME", "USERPROFILE"):
        monkeypatch.setenv(var, str(tmp_path / "home"))
    (tmp_path / "home").mkdir()
    root = tmp_path / "proj"
    root.mkdir()
    monkeypatch.chdir(root)
    store = live_store_path(project_index_dir(root))
    store.parent.mkdir(parents=True, exist_ok=True)
    RecallDB(store).close()
    monkeypatch.setattr(cons, "_inline_emb_provider", None)
    monkeypatch.setattr(cons, "_inline_emb_loaded", False)
    cons._forget_inline_vectors()
    yield root
    cons._forget_inline_vectors()


@pytest.fixture
def provider(monkeypatch):
    provider = Provider()
    monkeypatch.setattr(embeddings, "get_embedding_provider", lambda *a, **k: provider)
    return provider


def _save(root, contents):
    path = K._knowledge_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    nodes = []
    with open(path, "a", encoding="utf-8") as f:
        for i, content in enumerate(contents):
            node = K.KnowledgeNode.create(content=content, category="workflow", source_sessions=[f"s{i}"])
            node.updated_at = "2026-01-01T%02d:%02d:%02d+00:00" % (i // 3600, i // 60 % 60, i % 60)
            f.write(json.dumps(node.to_dict()) + "\n")
            nodes.append(node)
    return nodes


def _made_up(count, seed):
    """Facts from few words, so that many look alike, and some say the same words."""
    rng = random.Random(seed)
    words = "gateway port deploy staging release branch cache index worker queue table owner".split()
    facts = []
    for _ in range(count):
        if facts and rng.random() < 0.2:
            old = rng.choice(facts)
            facts.append(rng.choice([old, old + ".", old.upper(), "the " + old]))
        else:
            facts.append(" ".join(rng.choice(words) for _ in range(rng.randint(2, 7))))
    return facts


def _every_pair(nodes, vectors, words_at_least, meaning_at_least):
    """What dedup must find, by the plain rule: each fact against each later one."""
    merged, alike, gone = [], [], set()
    for i, a in enumerate(nodes):
        if a.id in gone:
            continue
        for b in nodes[i + 1:]:
            if b.id in gone:
                continue
            words = _jaccard(cons._extract_keywords(a.content), cons._extract_keywords(b.content))
            if words < words_at_least and cosine_similarity(vectors[a.id], vectors[b.id]) < meaning_at_least:
                continue
            if not cons._same_fact(a.content, b.content):
                alike.append((a.content, b.content))
                continue
            keep, hide = (a, b) if a.updated_at >= b.updated_at else (b, a)
            gone.add(hide.id)
            merged.append((hide.content, keep.content))
            if hide is a:
                break
    return merged, alike


@pytest.mark.parametrize("seed", range(4))
def test_finds_what_comparing_every_pair_finds(root, provider, seed):
    _save(root, _made_up(330, seed))  # more than one block of vectors
    nodes = K.read_nodes(K._knowledge_path(root), status="active")
    vectors = {n.id: provider._of(n.content) for n in nodes}
    want_merged, want_alike = _every_pair(nodes, vectors, 0.7, 0.85)
    assert len(want_merged) > 20 and len(want_alike) > 100
    merged, alike = [], []
    assert K.dedup_knowledge_nodes(project_dir=root, merged_pairs=merged, lookalikes=alike) == len(want_merged)
    assert merged == want_merged
    assert alike == want_alike


@pytest.mark.parametrize("seed", range(4))
def test_merges_the_same_when_nobody_asks_for_look_alikes(root, provider, seed):
    _save(root, _made_up(330, seed))
    nodes = K.read_nodes(K._knowledge_path(root), status="active")
    want, _ = _every_pair(nodes, {n.id: provider._of(n.content) for n in nodes}, 0.7, 0.85)
    merged = []
    assert K.dedup_knowledge_nodes(project_dir=root, merged_pairs=merged) == len(want)
    assert sorted(merged) == sorted(want)


class _NoNumpy:
    def find_spec(self, name, path=None, target=None):
        if name.partition(".")[0] == "numpy":
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)


@pytest.fixture
def no_numpy(monkeypatch):
    """A plain install: numpy comes with the extras only."""
    for name in [n for n in sys.modules if n.partition(".")[0] == "numpy"]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setattr(sys, "meta_path", [_NoNumpy(), *sys.meta_path])
    with pytest.raises(ModuleNotFoundError):
        import numpy  # noqa: F401


@pytest.mark.parametrize("with_vectors", [True, False])
def test_without_numpy_a_build_finds_the_same(root, no_numpy, monkeypatch, with_vectors):
    provider = Provider() if with_vectors else None
    monkeypatch.setattr(embeddings, "get_embedding_provider", lambda *a, **k: provider)
    _save(root, _made_up(120, 5))
    nodes = K.read_nodes(K._knowledge_path(root), status="active")
    want_merged, want_alike = _every_pair(
        nodes, {n.id: Provider._of(n.content) if with_vectors else [0.0] for n in nodes}, 0.7, 0.85)
    assert want_merged and want_alike
    merged, alike = [], []
    assert K.dedup_knowledge_nodes(project_dir=root, merged_pairs=merged, lookalikes=alike) == len(want_merged)
    assert (merged, alike) == (want_merged, want_alike)


def test_close_in_meaning_only_is_still_found(root, monkeypatch):
    a, b = "gateway listens on 8081", "port of the entry service: 8081"
    provider = Provider({a: [1.0, 0.0], b: [0.99, 0.1], "cache is cold": [0.0, 1.0]})
    monkeypatch.setattr(embeddings, "get_embedding_provider", lambda *x, **k: provider)
    _save(root, [a, "cache is cold", b])
    alike = []
    assert K.dedup_knowledge_nodes(project_dir=root, lookalikes=alike) == 0
    assert [set(p) for p in alike] == [{a, b}]


def test_vectors_of_two_widths_do_not_stop_the_step(root, monkeypatch):
    provider = Provider({"deploy on friday": [1.0, 0.0], "Deploy on friday": [1.0, 0.0, 0.0]})
    monkeypatch.setattr(embeddings, "get_embedding_provider", lambda *x, **k: provider)
    _save(root, ["deploy on friday", "Deploy on friday", "deploy on monday"])
    assert K.dedup_knowledge_nodes(project_dir=root, lookalikes=[]) == 1, "their words are enough"


def test_a_vector_of_no_length_is_like_nothing(root, monkeypatch):
    provider = Provider({"cache is cold": [0.0, 0.0], "queue is long": [0.0, 0.0], "table has rows": [1.0, 0.0]})
    monkeypatch.setattr(embeddings, "get_embedding_provider", lambda *x, **k: provider)
    _save(root, ["cache is cold", "queue is long", "table has rows"])
    alike = []
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)  # numpy's own word for a division by nothing
        assert K.dedup_knowledge_nodes(project_dir=root, lookalikes=alike) == 0
    assert alike == []


def test_a_pair_right_on_the_bar_counts(root, monkeypatch):
    provider = Provider({"gateway": [1.0, 0.0], "gateway port": [0.0, 1.0]})
    monkeypatch.setattr(embeddings, "get_embedding_provider", lambda *x, **k: provider)
    _save(root, ["gateway", "gateway port"])
    assert _jaccard(cons._extract_keywords("gateway"), cons._extract_keywords("gateway port")) == 0.5
    alike = []
    K.dedup_knowledge_nodes(threshold=0.5, project_dir=root, lookalikes=alike)
    assert len(alike) == 1


def test_consolidate_compares_only_facts_with_the_same_words(root, provider, monkeypatch):
    _save(root, [f"service {i} listens on port {8000 + i}" for i in range(400)]
          + ["service 7 listens on port 8007."])
    compared = []
    real = cons._jaccard
    monkeypatch.setattr(cons, "_jaccard", lambda a, b: compared.append(1) or real(a, b))
    assert K.dedup_knowledge_nodes(project_dir=root) == 1
    assert len(compared) == 1
    assert sum(map(len, provider.asked)) <= 2, "only the pair that is compared needs a vector"


def test_a_second_run_finds_nothing_to_merge(root, provider):
    _save(root, _made_up(200, 9))
    assert K.dedup_knowledge_nodes(project_dir=root) > 0
    assert K.dedup_knowledge_nodes(project_dir=root) == 0
    assert K.dedup_knowledge_nodes(project_dir=root, lookalikes=[]) == 0


def _logged(root):
    path = cons._dedup_decisions_path(root)
    if not path.exists():
        return []
    entries = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    return [e for e in entries if e["action"] == "dedup-merge"]


def test_a_run_stopped_before_the_write_logs_no_merge(root, provider, monkeypatch):
    old, new = _save(root, ["deploy on friday", "deploy on friday."])
    before = K._knowledge_path(root).read_bytes()

    def stopped(*a, **k):
        raise KeyboardInterrupt

    with monkeypatch.context() as m:
        m.setattr(K, "_replace_store", stopped)
        with pytest.raises(KeyboardInterrupt):
            K.dedup_knowledge_nodes(project_dir=root)
    assert K._knowledge_path(root).read_bytes() == before
    assert _logged(root) == []
    assert K.dedup_knowledge_nodes(project_dir=root) == 1
    entry, = _logged(root)
    assert (entry["candidate_content"], entry["existing_id"]) == (old.content, new.id)
    assert entry["source"].startswith("knowledge-dedup-")


def test_a_merged_fact_can_be_made_active_again(root, provider):
    from synapt.recall.server import recall_save

    old, new = _save(root, ["deploy on friday", "deploy on friday."])
    assert K.dedup_knowledge_nodes(project_dir=root) == 1
    said = recall_save(content="deploy on friday, after the tests", node_id=old.id, restore=True)
    active = {n.id: n.content for n in K.read_nodes(K._knowledge_path(root), status="active")}
    assert active == {new.id: new.content, old.id: "deploy on friday, after the tests"}, said


def test_the_list_names_each_merge_and_changes_nothing(root, provider, capsys, monkeypatch):
    from synapt.recall import cli
    from synapt.recall.server import recall_save

    old, new, _, _ = _save(root, [
        "deploy on friday", "deploy on friday.", "do not deploy on friday", "deploy on friday at 5"])
    monkeypatch.setattr("sys.argv", ["synapt recall", "consolidate", "--list-merges"])
    before = K._knowledge_path(root).read_bytes()
    cli.main()
    said = capsys.readouterr().out
    listed = project_data_dir(root) / "merge-list.json"
    assert "1 saved fact(s)" in said and str(listed) in said and "restore=true" in said
    assert old.content not in said, "the facts themselves are in the file only"
    line, = json.loads(listed.read_text(encoding="utf-8"))
    assert line == {"hidden_id": old.id, "hidden": old.content, "kept_id": new.id, "kept": new.content,
                    "way_back": f'recall_save(node_id="{old.id}", content=<the fact>, restore=true)'}
    assert K._knowledge_path(root).read_bytes() == before
    assert _logged(root) == []

    assert K.dedup_knowledge_nodes(project_dir=root) == 1
    merged, = [n for n in K.read_nodes(K._knowledge_path(root)) if n.status == "contradicted"]
    assert (merged.id, merged.superseded_by) == (line["hidden_id"], line["kept_id"])
    recall_save(node_id=old.id, content=old.content + " evening", restore=True)
    assert len(K.read_nodes(K._knowledge_path(root), status="active")) == 4
    cli.main()
    assert json.loads(listed.read_text(encoding="utf-8")) == [], "a new list takes the place of the old one"


def test_a_list_where_nothing_was_saved_says_so_and_writes_nothing(root, tmp_path, capsys, monkeypatch):
    from synapt.recall import cli

    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.chdir(empty)
    monkeypatch.setattr("sys.argv", ["synapt recall", "consolidate", "--list-merges"])
    cli.main()
    assert "No saved facts" in capsys.readouterr().out
    assert not list(empty.rglob("merge-list*"))


def test_a_saved_fact_is_embedded_once_in_a_run(root, provider):
    texts = ["cache is cold", "queue is long", "table has an owner"]
    saved = _save(root, texts + ["cache is cold"])  # a text saved twice is embedded once
    match, score = cons._inline_embedding_dedup("queue is long.", saved)
    assert match is saved[1] and score == pytest.approx(1.0)
    assert provider.asked == [["queue is long."] + texts]
    later = saved + _save(root, ["worker is idle"])
    match, _ = cons._inline_embedding_dedup("worker is idle.", later)
    assert match is later[4]
    assert provider.asked[1:] == [["worker is idle.", "worker is idle"]]
    assert cons._inline_embedding_dedup("cache is cold.", later)[0] is saved[0]
    assert provider.asked[2:] == [["cache is cold."]]


def test_another_provider_starts_afresh(root, provider, monkeypatch):
    saved = _save(root, ["cache is cold", "queue is long"])
    cons._inline_embedding_dedup("cache", saved)
    other = Provider({"cache": [1.0, 0.0], "cache is cold": [1.0, 0.0], "queue is long": [0.0, 1.0]})
    monkeypatch.setattr(cons, "_inline_emb_provider", other)
    assert cons._inline_embedding_dedup("cache", saved)[0] is saved[0]
    assert other.asked == [["cache", "cache is cold", "queue is long"]]


def test_the_vectors_are_forgotten_when_the_run_ends(root, provider, monkeypatch):
    from synapt.recall.journal import _journal_path

    held = []

    class Model:
        def chat(self, messages, **_):
            if held:
                return json.dumps({"nodes": []})
            held.append(0)
            return json.dumps({"nodes": [{
                "action": "create", "content": content, "category": "convention", "confidence": 0.7,
                "tags": [], "contradiction_note": "", "source_turns": [],
            } for content in ("use tabs only in Makefiles and shell scripts", "run the linter before each commit")]})

    _save(root, ["deploy to staging on Fridays"])
    journal = _journal_path(root)
    journal.parent.mkdir(parents=True, exist_ok=True)
    journal.write_text("".join(json.dumps({
        "timestamp": f"2026-03-01T00:0{i}:00+00:00", "session_id": f"s{i}", "branch": "main",
        "focus": "staging deploy rules for web-api", "done": ["wrote the staging deploy rule for web-api"],
        "decisions": [], "next_steps": [], "files_modified": [], "git_log": [], "auto": False, "enriched": True,
    }) + "\n" for i in range(3)), encoding="utf-8")
    monkeypatch.setattr(cons, "_get_consolidation_client", lambda *a, **k: Model())
    real = cons._inline_embedding_dedup

    def watched(*a, **k):
        found = real(*a, **k)
        held.append(len(cons._inline_emb_seen))
        return found

    monkeypatch.setattr(cons, "_inline_embedding_dedup", watched)
    assert cons.consolidate(project_dir=root).nodes_created >= 1
    assert held[1:] and held[1] >= 1, "the run kept the vectors of the saved facts"
    assert cons._inline_emb_seen == {}
    assert project_data_dir(root).is_relative_to(root)

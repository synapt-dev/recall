"""dedup_knowledge_nodes hides a saved fact only when both say the same words.

The keyword and meaning measures only find look-alikes: "owned by Alice" and
"owned by Robert" score 0.8 on keywords, "Team A" and "Team B" 1.0. Facts that
differ in a name, a number, "not" or word order stay active. Same words with
other case, a full stop or a small-letter "the" still merge.

TRAP: without a transcript the build never reaches the dedup step, and outside
the isolation folder the meaning measure falls silent (the store lookup is
refused, so cosine never fires). So every row here asserts that the step ran:
the pair comes back as a look-alike, or as a merged pair.
"""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import synapt.recall
from synapt.recall.consolidate import _same_fact
from synapt.recall.knowledge import (
    KnowledgeNode, _clip_pair, append_node, format_dedup_pairs, hidden_by_merge,
    read_nodes, restore_hidden,
)


class _Same:
    """Every text means the same: only the meaning measure fires."""

    def embed(self, texts):
        return [[1.0, 0.0] for _ in texts]


class _DedupCase(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        self.kn_path = Path(self.tmpdir) / "recall" / "knowledge.jsonl"
        self.kn_path.parent.mkdir(parents=True, exist_ok=True)
        import synapt.recall.knowledge as kmod
        import synapt.recall.consolidate as cmod
        patches = [
            mock.patch.object(kmod, "_knowledge_path",
                              lambda project_dir=None: self.kn_path),
            mock.patch.object(cmod, "_dedup_decisions_path",
                              lambda project_dir=None: (
                                  self.kn_path.parent / "dedup_decisions.jsonl")),
            mock.patch.object(cmod, "_sync_knowledge_to_db",
                              lambda project_dir, kn_path: None),
            mock.patch("synapt.recall.embeddings.get_embedding_provider",
                       lambda *a, **k: None),
            # inside the temp folder, so the meaning measure is not fenced off
            mock.patch("synapt.recall.core.project_index_dir",
                       lambda *a, **k: Path(self.tmpdir) / "index"),
            mock.patch("synapt.recall.storage.RecallDB",
                       side_effect=RuntimeError("no store in tests")),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

    def _save(self, older: str, newer: str) -> tuple[KnowledgeNode, KnowledgeNode]:
        a = KnowledgeNode.create(content=older, category="project")
        a.updated_at = "2026-01-01T00:00:00"
        b = KnowledgeNode.create(content=newer, category="project")
        b.updated_at = "2026-01-02T00:00:00"
        append_node(a, self.kn_path)
        append_node(b, self.kn_path)
        return a, b

    def _active(self) -> set[str]:
        return {n.content for n in read_nodes(self.kn_path, status="active")}


class TestDistinctFactsStayActive(_DedupCase):
    def _assert_kept(self, older: str, newer: str, *, meaning: bool = False) -> None:
        from synapt.recall.knowledge import dedup_knowledge_nodes
        self._save(older, newer)
        looks: list = []
        if meaning:
            with mock.patch("synapt.recall.embeddings.get_embedding_provider",
                            lambda *a, **k: _Same()):
                merged = dedup_knowledge_nodes(threshold=0.7, lookalikes=looks)
        else:
            merged = dedup_knowledge_nodes(threshold=0.7, lookalikes=looks)
        self.assertEqual(merged, 0)
        self.assertEqual(self._active(), {older, newer})
        # the step ran: a measure flagged the pair and it was left in place
        self.assertEqual(len(looks), 1)
        self.assertEqual(set(looks[0]), {older, newer})

    def test_person(self):
        self._assert_kept("The billing service is owned by Alice",
                          "The billing service is owned by Robert", meaning=True)

    def test_place(self):
        self._assert_kept("The release runs on the staging cluster",
                          "The release runs on the production cluster", meaning=True)

    def test_on_off(self):
        self._assert_kept("Dark mode is on for the admin panel",
                          "Dark mode is off for the admin panel")

    def test_always_avoid(self):
        self._assert_kept("Always rebase feature branches before merging",
                          "Avoid rebase feature branches before merging", meaning=True)

    def test_team_a_b(self):
        self._assert_kept("Deploys are approved by Team A",
                          "Deploys are approved by Team B")

    def test_number(self):
        self._assert_kept("The invoice of client 14 is paid",
                          "The invoice of client 27 is paid")

    def test_version(self):
        self._assert_kept("The service runs release 0.30.1 in staging",
                          "The service runs release 0.31.0 in staging")

    def test_date(self):
        self._assert_kept("The deploy window opens on 2026-03-01",
                          "The deploy window opens on 2026-04-15")

    def test_not(self):
        self._assert_kept("Use feature flag alpha in production",
                          "Do not use feature flag alpha in production")

    def test_order_turned_round(self):
        self._assert_kept("Alice reports to Robert", "Robert reports to Alice",
                          meaning=True)

    def test_only_meaning_catches(self):
        # words alone score 2/3, under 0.7: only the meaning measure fires
        self._assert_kept("The gateway listens on port 8081",
                          "Gateway port is 8081", meaning=True)

    def test_c_plus_plus_and_c(self):
        self._assert_kept("The engine is written in C++",
                          "The engine is written in C")

    def test_feet_and_inches(self):
        self._assert_kept("The pipe is 5' long", 'The pipe is 5" long')

    def test_only_a_mark_differs(self):
        self._assert_kept("The separator in the export file is ;",
                          "The separator in the export file is ,")

    def test_language_without_latin_letters(self):
        self._assert_kept("会議は月曜日です", "会議は火曜日です", meaning=True)


class TestSameWordsStillMerge(_DedupCase):
    def _assert_merged(self, older: str, newer: str) -> None:
        from synapt.recall.knowledge import dedup_knowledge_nodes
        self._save(older, newer)
        pairs: list = []
        self.assertEqual(dedup_knowledge_nodes(threshold=0.7, merged_pairs=pairs), 1)
        self.assertEqual(self._active(), {newer})
        self.assertEqual(pairs, [(older, newer)])

    def test_full_stop(self):
        self._assert_merged("The gateway listens on port 8081",
                            "The gateway listens on port 8081.")

    def test_capitals(self):
        self._assert_merged("The gateway listens on port 8081",
                            "THE GATEWAY LISTENS ON PORT 8081")

    def test_the(self):
        self._assert_merged("Gateway listens on port 8081",
                            "Gateway listens on the port 8081")

    def test_quotes(self):
        self._assert_merged('The flag is "beta"', "The flag is beta")

    def test_non_latin_same_words(self):
        from synapt.recall.knowledge import dedup_knowledge_nodes
        self._save("会議は 月曜日です", "会議は 月曜日です。".replace("。", "!"))
        with mock.patch("synapt.recall.embeddings.get_embedding_provider",
                        lambda *a, **k: _Same()):
            self.assertEqual(dedup_knowledge_nodes(threshold=0.7), 1)


class TestSameFactWords(unittest.TestCase):
    def test_kept_characters(self):
        for a, b in [("Use C++", "Use C"), ("offset -1", "offset 1"),
                     ("read .env", "read env"), ("ratio 0.30", "ratio 0.31")]:
            self.assertFalse(_same_fact(a, b), (a, b))

    def test_quote_marks(self):
        for a, b in [("offset 5", 'offset 5"'), ("pipe 5'.", 'pipe 5".'),
                     ('The answer is "a"', 'The answer is ""'),
                     ('The answer is "a"', "The answer is")]:
            self.assertFalse(_same_fact(a, b), (a, b))
        for a, b in [('port "5"', "port 5"), ("port '5'.", "port 5"),
                     ('the "beta" flag', "beta flag"), ("a flag", "the flag")]:
            self.assertTrue(_same_fact(a, b), (a, b))

    def test_capital_filler_counts(self):
        self.assertFalse(_same_fact("Team A", "Team"))
        self.assertTrue(_same_fact("Team a", "Team"))

    def test_empty_is_never_same(self):
        self.assertFalse(_same_fact("", ""))
        self.assertFalse(_same_fact("the a an", "..."))


class TestBuildLines(unittest.TestCase):
    def test_long_shared_start_shows_difference(self):
        a = "x" * 70 + " owned by Alice"
        b = "x" * 70 + " owned by Robert"
        ca, cb = _clip_pair(a, b)
        self.assertIn("Alice", ca)
        self.assertIn("Robert", cb)
        self.assertTrue(ca.startswith("..."))

    def test_five_then_more(self):
        pairs = [(f"fact {i}", f"fact {i}.") for i in range(8)]
        lines = format_dedup_pairs(pairs, "same as")
        self.assertEqual(len(lines), 6)
        self.assertEqual(lines[-1], "and 3 more")


class TestHiddenFacts(_DedupCase):
    def _hide(self, node: KnowledgeNode, by: KnowledgeNode) -> None:
        from synapt.recall.knowledge import update_node
        update_node(node.id, {"status": "contradicted", "superseded_by": by.id,
                              "contradiction_note": "Merged (jaccard=0.80, jac=0.80, cos=0.00)"},
                    self.kn_path)

    def test_lists_and_restores_one(self):
        a, b = self._save("Deploys are approved by Team A", "Deploys are approved by Team B")
        c, d = self._save("Port 8081", "Port 8081.")
        self._hide(a, b)
        self._hide(c, d)  # same words: a right merge, not listed
        listed = hidden_by_merge()
        self.assertEqual([h.id for h, _, _ in listed], [a.id])
        self.assertFalse(restore_hidden(c.id))
        self.assertTrue(restore_hidden(a.id))
        self.assertIn(a.content, self._active())
        self.assertNotIn(c.content, self._active())
        self.assertEqual(hidden_by_merge(), [])

    def test_chain_names_the_standing_fact(self):
        a, b = self._save("Owned by Alice", "Owned by Robert")
        c = KnowledgeNode.create(content="Owned by Carol", category="project")
        append_node(c, self.kn_path)
        self._hide(a, b)
        self._hide(b, c)
        chain = {h.id: (hider.id, stand.id) for h, hider, stand in hidden_by_merge()}
        self.assertEqual(chain[a.id], (b.id, c.id))
        self.assertEqual(chain[b.id], (c.id, c.id))

    def test_retracted_since_is_not_listed(self):
        from synapt.recall.knowledge import update_node
        a, b = self._save("Owned by Alice", "Owned by Robert")
        self._hide(a, b)
        update_node(a.id, {"status": "retracted"}, self.kn_path)
        self.assertEqual(hidden_by_merge(), [])


_TRANSCRIPT = [
    {"type": "user", "sessionId": "aaaaaaaa-0000-0000-0000-000000000001", "uuid": "u1",
     "timestamp": "2026-12-01T10:00:00Z", "cwd": "/x",
     "message": {"role": "user", "content": "Please check the billing setup for the demo shop."}},
    {"type": "assistant", "sessionId": "aaaaaaaa-0000-0000-0000-000000000001", "uuid": "u2",
     "parentUuid": "u1", "timestamp": "2026-12-01T10:00:05Z", "cwd": "/x",
     "message": {"role": "assistant",
                 "content": [{"type": "text", "text": "The billing setup for the demo shop looks fine."}]}},
]


class TestRestoreSurvivesRealBuild(unittest.TestCase):
    """Through the real build, with a transcript so the dedup step runs."""

    def test_restored_fact_stays_after_next_build(self):
        root = Path(tempfile.mkdtemp())
        proj, src, home = root / "proj", root / "src", root / "home"
        for d in (proj, src, home):
            d.mkdir()
        subprocess.run(["git", "init", "-q", str(proj)], check=True)
        (src / "s1.jsonl").write_text("\n".join(json.dumps(r) for r in _TRANSCRIPT) + "\n")
        env = dict(os.environ, HOME=str(home), TMPDIR=str(root), HF_HUB_OFFLINE="1",
                   PYTHONPATH=str(Path(synapt.recall.__file__).resolve().parents[2]))

        def run(*argv):
            return subprocess.run(
                [sys.executable, "-c", "from synapt.recall.cli import main; main()", *argv],
                cwd=proj, env=env, capture_output=True, text=True, timeout=300)

        def search():
            out = run("search", "Deploys approved Team")
            self.assertEqual(out.returncode, 0, out.stderr[-2000:])
            return out.stdout

        def quick():
            out = subprocess.run(
                [sys.executable, "-c",
                 "from synapt.recall.server import recall_quick; "
                 "print(recall_quick('Deploys approved Team', fresh=True))"],
                cwd=proj, env=env, capture_output=True, text=True, timeout=300)
            self.assertEqual(out.returncode, 0, out.stderr[-2000:])
            return out.stdout

        kn = proj / ".synapt" / "recall" / "knowledge.jsonl"
        kn.parent.mkdir(parents=True)
        a = KnowledgeNode.create(content="Deploys are approved by Team A", category="project")
        b = KnowledgeNode.create(content="Deploys are approved by Team B", category="project")
        a.status, a.superseded_by = "contradicted", b.id
        a.contradiction_note = "Merged (jaccard=0.80, jac=0.80, cos=0.00)"
        kn.write_text(json.dumps(a.to_dict()) + "\n" + json.dumps(b.to_dict()) + "\n")

        first = run("build", "--no-embeddings", "--source", str(src))
        self.assertEqual(first.returncode, 0, first.stderr[-2000:])
        self.assertIn("1 fact(s) hidden by an older merge", first.stdout)

        listed = run("hidden")
        self.assertIn(a.id, listed.stdout)
        self.assertNotIn(a.content, search())
        self.assertNotIn(a.content, quick())
        back = run("hidden", "--restore", a.id)
        self.assertEqual(back.returncode, 0, back.stderr[-2000:])
        # found through the index before any new build, not only in knowledge.jsonl
        self.assertIn(a.content, search())
        self.assertIn(a.content, quick())

        # a new session, so the next build does not skip itself as up to date
        (src / "s2.jsonl").write_text("\n".join(
            json.dumps(r).replace("0001", "0002").replace("2026-12-01", "2026-12-02")
            for r in _TRANSCRIPT) + "\n")
        second = run("build", "--no-embeddings", "--source", str(src))
        self.assertEqual(second.returncode, 0, second.stderr[-2000:])
        # the dedup step ran and saw the pair, and left it in place
        self.assertIn("1 look-alike pair(s) left in place", second.stdout)
        self.assertNotIn("hidden by an older merge", second.stdout)
        latest = {}
        for line in kn.read_text().splitlines():
            rec = json.loads(line)
            latest[rec["id"]] = rec["status"]
        self.assertEqual(latest, {a.id: "active", b.id: "active"})

    def test_facts_the_terminal_cannot_show_are_listed(self):
        root = Path(tempfile.mkdtemp())
        proj, src, home = root / "proj", root / "src", root / "home"
        for d in (proj, src, home):
            d.mkdir()
        subprocess.run(["git", "init", "-q", str(proj)], check=True)
        (src / "s1.jsonl").write_text("\n".join(json.dumps(r) for r in _TRANSCRIPT) + "\n")
        env = dict(os.environ, HOME=str(home), TMPDIR=str(root), HF_HUB_OFFLINE="1", PYTHONIOENCODING="cp1252",
                   PYTHONPATH=str(Path(synapt.recall.__file__).resolve().parents[2]))

        def run(*argv):
            out = subprocess.run(
                [sys.executable, "-c", "from synapt.recall.cli import main; main()", *argv],
                cwd=proj, env=env, capture_output=True, encoding="cp1252", timeout=300)
            self.assertEqual(out.returncode, 0, out.stderr[-2000:])
            return out.stdout

        kn = proj / ".synapt" / "recall" / "knowledge.jsonl"
        kn.parent.mkdir(parents=True)
        nodes = [KnowledgeNode.create(content=f"Deploys \u2192 approved by Team {t}", category="project") for t in "ABC"]
        nodes[0].status, nodes[0].superseded_by = "contradicted", nodes[1].id
        nodes[0].contradiction_note = "Merged (jaccard=0.80, jac=0.80, cos=0.00)"
        kn.write_text("".join(json.dumps(n.to_dict()) + "\n" for n in nodes))

        built = run("build", "--no-embeddings", "--source", str(src))
        self.assertIn("1 look-alike pair(s) left in place", built)
        self.assertIn("Deploys \\u2192 approved by Team C", built)
        self.assertIn("1 fact(s) hidden by an older merge", built)
        self.assertIn(f"{nodes[0].id}  Deploys \\u2192 approved by Team A", run("hidden"))

    def test_store_without_saved_facts(self):
        root = Path(tempfile.mkdtemp())
        proj, home = root / "proj", root / "home"
        proj.mkdir()
        home.mkdir()
        subprocess.run(["git", "init", "-q", str(proj)], check=True)
        env = dict(os.environ, HOME=str(home), TMPDIR=str(root), HF_HUB_OFFLINE="1",
                   PYTHONPATH=str(Path(synapt.recall.__file__).resolve().parents[2]))

        def tree():
            return sorted(str(p.relative_to(root)) for p in root.rglob("*")
                          if ".git" not in p.relative_to(root).parts)

        before = tree()
        for argv, code, words in ((["hidden"], 0, "No facts hidden by a merge"),
                                  (["hidden", "--restore", "kn_x"], 4,
                                   "Not in the list of hidden facts: kn_x")):
            out = subprocess.run(
                [sys.executable, "-c", "from synapt.recall.cli import main; main()", *argv],
                cwd=proj, env=env, capture_output=True, text=True, timeout=300)
            self.assertEqual(out.returncode, code, out.stderr[-2000:])
            self.assertIn(words, out.stdout + out.stderr)
            self.assertNotIn("Traceback", out.stderr)
        self.assertEqual(tree(), before)


if __name__ == "__main__":
    unittest.main()

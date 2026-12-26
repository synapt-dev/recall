"""A group consolidate could not read is said, kept, and tried again by the next plain run.

The mark for "consolidated up to here" moves when any group gave knowledge, and it passes the entries of
the groups that failed. So those groups are saved beside it. The model is a stand-in; the store is real.
"""
import argparse
import functools
import json
from datetime import datetime, timezone

import pytest

import synapt.recall.consolidate as cons
from synapt._models._utils import MODEL_BACKEND_HINT
from synapt.recall import cli, server
from synapt.recall.core import project_index_dir
from synapt.recall.sharding import live_store_path
from synapt.recall.storage import RecallDB

TOPICS = {
    "auth": "token refresh login",
    "cache": "disk eviction image",
    "mail": "bounce queue sender",
    "chart": "axis legend palette",
}
NODES = {
    "auth": "Pin web to core tag v0.3.7-zeta",
    "cache": "Set CACHE_LIMIT_MB=512 in image_loader.py",
    "mail": "Run bounce_worker.py with BATCH_SIZE=40",
    "chart": "Draw charts with palette_v2.json from src/theme",
}


class Model:
    """Answers by topic. A topic in *down* raises, one in *garbled* gets no JSON, one in *empty* no node."""

    def __init__(self, down=(), garbled=(), empty=()):
        self.down, self.garbled, self.empty, self.asked = set(down), set(garbled), set(empty), []

    def chat(self, messages, **_):
        journal = messages[0].content
        topic = next(t for t, words in TOPICS.items() if f"{words} attempt" in journal)
        self.asked.append((topic, tuple(i for i in range(9) if f"{TOPICS[topic]} attempt {i}" in journal)))
        if topic in self.down:
            raise RuntimeError("model went away")
        if topic in self.garbled:
            return "this is not json"
        nodes = [] if topic in self.empty else [{
            "action": "create", "content": NODES[topic], "category": "convention",
            "confidence": 0.7, "tags": [], "contradiction_note": "", "source_turns": [],
        }]
        return json.dumps({"nodes": nodes})

    @property
    def topics(self):
        return {t for t, _ in self.asked}


class Project:
    def __init__(self, root, monkeypatch, capsys):
        self.journal, self.knowledge = root / "journal.jsonl", root / "knowledge.jsonl"
        self.dir, self._mp, self._capsys, self._minute = root / "proj", monkeypatch, capsys, 0

    def write(self, topic, n=4, start=0):
        with open(self.journal, "a", encoding="utf-8") as f:
            for i in range(start, start + n):
                f.write(json.dumps({
                    "timestamp": "2026-03-01T00:%02d:00+00:00" % self._minute, "session_id": f"{topic}-{i}",
                    "branch": "main", "focus": f"{TOPICS[topic]} attempt {i}", "done": [TOPICS[topic]],
                    "decisions": [], "next_steps": [], "files_modified": [], "git_log": [],
                    "auto": False, "enriched": True,
                }) + "\n")
                self._minute += 1

    def write_later(self, topic, n=4, start=0):
        """Entries newer than any mark."""
        old = self.journal.read_text(encoding="utf-8")
        self.journal.write_text("", encoding="utf-8")
        self.write(topic, n, start)
        new = self.journal.read_text(encoding="utf-8").replace("2026-03-01", "2099-03-01")
        self.journal.write_text(old + new, encoding="utf-8")

    def run(self, model, force=False, dry_run=False):
        self._mp.setattr(cons, "_get_consolidation_client", lambda *a, **k: model)
        code = 0
        try:
            cli.cmd_consolidate(argparse.Namespace(
                show=False, model="m-test", dry_run=dry_run, force=force, min_entries=3, adapter_path=""))
        except SystemExit as exc:
            code = exc.code
        out, err = self._capsys.readouterr()
        return code, out, err

    def meta(self, key):
        db = RecallDB(live_store_path(project_index_dir(self.dir)))
        try:
            return db.get_metadata(key)
        finally:
            db.close()

    def kept(self):
        return [[sid for sid, _ in g] for _, g in json.loads(self.meta("consolidation_failed_groups") or "[]")]

    def facts(self):
        return {json.loads(line)["content"] for line in self.knowledge.read_text(encoding="utf-8").splitlines()}


@pytest.fixture
def project(tmp_path, monkeypatch, capsys):
    for var in ("HOME", "USERPROFILE"):
        monkeypatch.setenv(var, str(tmp_path / "home"))
    monkeypatch.setenv("SYNAPT_DISABLE_ENTITY_COLLECTION", "1")
    monkeypatch.delenv("SYNAPT_USE_EXTRACT", raising=False)
    (tmp_path / "home").mkdir()
    p = Project(tmp_path, monkeypatch, capsys)
    p.dir.mkdir()
    monkeypatch.chdir(p.dir)
    store = live_store_path(project_index_dir(p.dir))
    store.parent.mkdir(parents=True, exist_ok=True)
    RecallDB(store).close()
    monkeypatch.setattr(cons, "consolidate", functools.partial(
        cons.consolidate, explicit_journal_path=p.journal, explicit_knowledge_path=p.knowledge))
    return p


def _three(project, **bad):
    for topic in ("auth", "cache", "mail"):
        project.write(topic)
    return project.run(Model(**bad))


@pytest.mark.parametrize("bad, reason", [
    ({"down": ["cache", "mail"]}, f"Model: RuntimeError: {MODEL_BACKEND_HINT.rstrip('.')}"),
    ({"garbled": ["cache", "mail"]}, "the model's reply could not be read"),
])
def test_failed_groups_are_said_and_the_next_plain_run_reads_them(project, bad, reason):
    code, out, _ = _three(project, **bad)
    assert code == 1
    assert f"1 of 3 groups done, 2 failed: {reason}. The next run tries the failed ones again." in out and "Done!" not in out
    assert "Knowledge nodes: 1 created" in out
    assert project.meta("last_consolidation_ts")

    model = Model()
    code, out, _ = project.run(model)
    assert code == 0 and "Done! Knowledge nodes: 2 created" in out
    assert model.topics == {"cache", "mail"}
    assert project.facts() == {NODES[t] for t in ("auth", "cache", "mail")}

    model = Model()
    assert project.run(model)[0] == 0 and model.asked == [] and project.kept() == []


def test_a_group_that_fails_again_is_kept_again(project):
    _three(project, down=["cache", "mail"])
    code, out, _ = project.run(Model(down=["mail"]))
    assert code == 1 and "1 of 2 groups done, 1 failed" in out
    assert [g[0].split("-")[0] for g in project.kept()] == ["mail"]
    project.run(Model())
    assert NODES["mail"] in project.facts()


def test_kept_groups_that_all_fail_stay_kept(project):
    _three(project, down=["cache", "mail"])
    before = project.kept()
    code, _, err = project.run(Model(down=["cache", "mail"]))
    assert code == 1 and "refused" in err and project.kept() == before


def test_a_kept_group_that_gives_nothing_is_done(project):
    _three(project, down=["mail"])
    code, out, _ = project.run(Model(empty=["mail"]))
    assert code == 0 and "No knowledge extracted" in out and project.kept() == []


def test_a_few_new_entries_beside_a_kept_group_are_not_passed_over(project):
    _three(project, down=["mail"])
    project.write_later("chart", n=2)
    mark = project.meta("last_consolidation_ts")
    model = Model()
    project.run(model)
    assert model.topics == {"mail"} and project.meta("last_consolidation_ts") == mark
    project.write_later("chart", n=2, start=2)
    project.run(Model())
    assert NODES["chart"] in project.facts()


def test_kept_groups_and_new_groups_run_together(project):
    _three(project, down=["mail"])
    project.write_later("chart")
    model = Model(down=["chart"])
    code, out, _ = project.run(model)
    assert code == 1 and "1 of 2 groups done, 1 failed" in out
    assert model.topics == {"mail", "chart"}
    assert [g[0] for g in project.kept()] == ["chart-0"]


def test_force_reads_a_kept_group_once(project):
    _three(project, garbled=["mail"])
    code, out, _ = project.run(Model(garbled=["mail"]), force=True)
    assert code == 1 and "2 of 3 groups done, 1 failed" in out
    model = Model()
    project.run(model, force=True)
    assert model.asked == [("mail", (0, 1, 2, 3))] and project.kept() == []


def test_half_a_group_read_keeps_only_the_other_half(project):
    project.write("auth")
    project.write("mail")
    replies = iter(["bad", "good", "bad"])  # the whole, its first half, its second half

    class Halves(Model):
        def chat(self, messages, **kw):
            answer = super().chat(messages, **kw)
            return "not json" if self.asked[-1][0] == "mail" and next(replies) == "bad" else answer

    code, _, _ = project.run(Halves())
    assert code == 1 and project.kept() == [["mail-2", "mail-3"]]


def test_a_group_of_three_that_is_split_leaves_no_entry_unread(project):
    project.write("mail", n=3)

    class OnlyPairs(Model):
        def chat(self, messages, **kw):
            answer = super().chat(messages, **kw)
            return answer if len(self.asked[-1][1]) == 2 else "not json"

    model = OnlyPairs()
    assert project.run(model)[0] == 0
    assert model.asked == [("mail", (0, 1, 2)), ("mail", (0, 1)), ("mail", (1, 2))]


def test_dry_run_shows_a_kept_group_and_changes_nothing(project):
    _three(project, down=["mail"])
    before = project.kept()
    code, out, _ = project.run(Model(), dry_run=True)
    assert code == 0 and "4 entries, 1 clusters found" in out and project.kept() == before


def test_an_entry_gone_from_the_journal_does_not_stop_the_others(project):
    _three(project, down=["mail"])
    lines = project.journal.read_text(encoding="utf-8").splitlines()
    project.journal.write_text("\n".join(l for l in lines if '"mail-0"' not in l) + "\n", encoding="utf-8")
    model = Model()
    assert project.run(model)[0] == 0
    assert model.asked == [("mail", (1, 2, 3))]


def test_an_entry_its_session_has_replaced_is_still_read(project):
    _three(project, down=["mail"])
    text = project.journal.read_text(encoding="utf-8")
    row = json.loads(next(line for line in text.splitlines() if '"mail-0"' in line))
    row["timestamp"] = "2026-03-01T09:00:00+00:00"
    project.journal.write_text(text + json.dumps(row) + "\n", encoding="utf-8")
    model = Model()
    project.run(model)
    assert model.asked == [("mail", (0, 1, 2, 3))]


def test_the_mark_stays_when_the_failed_groups_cannot_be_saved(project, monkeypatch):
    real = RecallDB.set_metadata

    def refuse(self, key, value):
        if key == "consolidation_failed_groups":
            raise OSError("disk full")
        real(self, key, value)

    monkeypatch.setattr(RecallDB, "set_metadata", refuse)
    _three(project, down=["mail"])
    assert project.meta("last_consolidation_ts") is None
    monkeypatch.setattr(RecallDB, "set_metadata", real)
    model = Model()
    project.run(model)
    assert model.topics == {"mail"}


def test_the_tool_says_it_too(project, monkeypatch):
    for topic in ("auth", "mail"):
        project.write(topic)
    monkeypatch.setattr(cons, "_get_consolidation_client", lambda *a, **k: Model(down=["mail"]))
    text = server.recall_consolidate()
    assert text.startswith(f"Consolidation incomplete: 1 of 2 groups done, 1 failed: Model: RuntimeError: {MODEL_BACKEND_HINT}")
    assert "Knowledge nodes: 1 created" in text


ASIDE = "1 group set aside after 3 failed runs; --force tries again."


def _set_aside(project):
    """Three runs that fail on mail. Returns what the third one gave."""
    _three(project, garbled=["mail"])
    project.run(Model(garbled=["mail"]))
    return project.run(Model(garbled=["mail"]))


def test_the_third_failed_run_sets_a_group_aside(project):
    _three(project, garbled=["mail"])
    code, out, _ = project.run(Model(garbled=["mail"]))
    assert code == 1 and "tries the failed ones again" in out and "set aside" not in out
    code, out, _ = project.run(Model(garbled=["mail"]))
    assert code == 1 and ASIDE in out and "The next run" not in out
    model = Model()
    code, out, _ = project.run(model)
    assert code == 0 and model.asked == [] and ASIDE in out


def test_a_group_set_aside_stays_in_the_list_when_the_mark_moves(project):
    _set_aside(project)
    project.write_later("chart")
    model = Model()
    code, out, _ = project.run(model)
    assert code == 0 and model.topics == {"chart"} and ASIDE in out and "Done!" in out
    assert [g[0] for g in project.kept()] == ["mail-0"]


def test_one_set_aside_and_one_to_try_again_are_told_apart(project):
    _three(project, garbled=["mail"])
    project.run(Model(garbled=["mail"]))
    project.write_later("chart")
    code, out, _ = project.run(Model(garbled=["mail", "chart"]))
    assert code == 1 and "The next run tries 1 of them again." in out and ASIDE in out


def test_force_takes_up_a_group_set_aside(project):
    _set_aside(project)
    code, out, _ = project.run(Model(garbled=["mail"]), force=True)
    assert code == 1 and ASIDE in out
    model = Model()
    assert project.run(model)[0] == 0 and model.asked == []
    code, out, _ = project.run(model, force=True)
    assert code == 0 and "set aside" not in out
    assert NODES["mail"] in project.facts() and project.kept() == []


def test_force_takes_it_up_when_the_new_grouping_leaves_it_out(project, monkeypatch):
    _set_aside(project)
    monkeypatch.setattr(cons, "cluster_journal_entries", lambda entries: [])
    model = Model()
    project.run(model, force=True)
    assert model.topics == {"mail"}


def test_a_lone_group_that_never_works_is_set_aside_too(project):
    """Nothing is ever made, so the mark never moves and its entries stay new."""
    project.write("mail")
    assert [project.run(Model(garbled=["mail"]))[0] for _ in range(3)] == [1, 1, 1]
    model = Model()
    code, out, _ = project.run(model)
    assert code == 0 and model.asked == [] and ASIDE in out


def test_a_run_without_a_working_model_counts_for_no_group(project):
    _three(project, garbled=["mail"])
    for _ in range(4):
        code, _, err = project.run(Model(down=["mail"]))
        assert code == 1 and "The groups are kept and the next run tries them again." in err
    model = Model()
    project.run(model)
    assert model.topics == {"mail"}


def test_the_tool_and_the_dry_run_name_the_groups_set_aside(project, monkeypatch):
    _set_aside(project)
    code, out, _ = project.run(Model(), dry_run=True)
    assert code == 0 and ASIDE in out
    monkeypatch.setattr(cons, "_get_consolidation_client", lambda *a, **k: Model())
    assert server.recall_consolidate().endswith(ASIDE)


def test_an_entry_written_while_the_models_work_is_read_by_the_next_run(project):
    project.write("auth")

    class Slow(Model):
        def chat(self, messages, **kw):
            if not self.asked:
                old = project.journal.read_text(encoding="utf-8")
                project.journal.write_text("", encoding="utf-8")
                project.write("chart")
                rows = [json.loads(line) for line in project.journal.read_text(encoding="utf-8").splitlines()]
                for row in rows:
                    row["timestamp"] = datetime.now(timezone.utc).isoformat()
                project.journal.write_text(old + "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
            return super().chat(messages, **kw)

    project.run(Slow())
    model = Model()
    project.run(model)
    assert model.topics == {"chart"} and NODES["chart"] in project.facts()


def test_force_without_a_model_keeps_the_groups_for_the_next_run(project):
    """What an earlier version passed over is older than the mark: only the list brings it to the next run."""
    project.write("auth")
    project.write("mail")
    db = RecallDB(live_store_path(project_index_dir(project.dir)))
    db.set_metadata("last_consolidation_ts", "2026-06-01T00:00:00+00:00")
    db.close()
    model = Model()
    project.run(model)
    assert model.asked == []
    code, out, err = project.run(Model(down=["auth", "mail"]), force=True)
    assert code == 1 and len(project.kept()) == 2
    project.run(model)
    assert model.topics == {"auth", "mail"} and project.kept() == []


def test_a_session_that_writes_again_after_its_group_was_set_aside_is_read(project):
    _set_aside(project)
    project.write_later("mail")
    model = Model()
    project.run(model)
    assert "mail" in model.topics and NODES["mail"] in project.facts()


@pytest.mark.parametrize("fails", ["no backend", "the step fails"])
def test_the_extract_path_without_a_model_counts_for_no_group_either(project, monkeypatch, fails):
    project.write("auth")
    project.write("mail")
    monkeypatch.setenv("SYNAPT_USE_EXTRACT", "1")
    if fails == "the step fails":
        monkeypatch.setattr(cons, "_run_extract_path", lambda *a, **k: None)
    client = None if fails == "no backend" else Model()
    assert [project.run(client)[0] for _ in range(3)] == [1, 1, 1]
    monkeypatch.delenv("SYNAPT_USE_EXTRACT")
    model = Model()
    project.run(model)
    assert model.topics == {"auth", "mail"}

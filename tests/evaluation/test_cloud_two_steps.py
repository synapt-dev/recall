"""The cloud script's two-step run: enrich on one machine, judge on another. No cloud, no model, no judge is called."""
from __future__ import annotations

import hashlib
import importlib
import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[2]
CONFIG = {"codememo": "cm_full_pipeline", "locomo": "lm_full_pipeline"}
MODULE = {"codememo": "evaluation.codememo.eval", "locomo": "evaluation.locomo_eval"}
BOTH = pytest.mark.parametrize("bench", ["codememo", "locomo"])
FACT = "The retry limit is seven, as the team agreed after the outage in March."
NOTE = "The retry limit was set to seven after the outage."


class _Anything:
    """Takes any call or attribute, as the parts of the cloud library that only describe machines."""

    def __getattr__(self, name):
        return self

    def __call__(self, *args, **kwargs):
        return self


class _App:
    def __init__(self, name):
        pass

    def function(self, **kwargs):
        def keep(fn):
            fn.remote = fn
            return fn
        return keep

    def local_entrypoint(self):
        return lambda fn: fn


def _write_data(root: Path) -> None:
    project = root / "data" / "project_demo"
    (project / "sessions").mkdir(parents=True)
    (project / "manifest.json").write_text(json.dumps({"description": "demo", "tech_stack": ["python"]}))
    question = {"question": "What is the retry limit?", "answer": "seven", "answer_short": "seven", "category": 1}
    evidence = [{"session_id": "session_001", "turn_index": 0}]
    (project / "questions.json").write_text(json.dumps([{"id": "q1", "evidence": evidence, **question}]))
    (project / "sessions" / "session_001.jsonl").write_text(json.dumps(
        {"type": "user", "uuid": "u1", "sessionId": "session_001", "timestamp": "2026-03-20T10:00:00Z",
         "message": {"role": "user", "content": [{"type": "text", "text": FACT}]}}
    ) + "\n")

    dataset = root / "evaluation" / "dataset" / "locomo10.json"
    dataset.parent.mkdir(parents=True)
    dataset.write_text(json.dumps([{
        "conversation": {"speaker_a": "Ann", "speaker_b": "Bo", "session_1_date_time": "1:00 pm on 8 May, 2023",
                         "session_1": [{"speaker": "Ann", "dia_id": "D1:1", "text": FACT}]},
        "qa": [{"question": "What is the retry limit?", "answer": "seven", "category": 1, "evidence": ["D1:1"]}],
    }]))


@pytest.fixture
def cloud(tmp_path, monkeypatch):
    """The script with both machines in this process. `calls` holds what was asked of the model and the judge."""
    before = dict(os.environ)
    for name in [n for n in os.environ if n.startswith("SYNAPT_")]:
        monkeypatch.delenv(name)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "home"))
    monkeypatch.setenv("SYNAPT_CODE_REF", "abc1234")
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(REPO))
    _write_data(tmp_path)

    state = SimpleNamespace(calls=[], finds_model=True, judge_answers=True, mark="CORRECT",
                            dies_in_notes=False, contexts=[], machine="", root=tmp_path)

    # ---- the enriching model
    from synapt.recall import consolidate, embeddings, enrich, journal, knowledge

    def enrich_all(project_dir, max_entries=0, model=""):
        state.calls.append(("enrich", state.machine))
        if not state.finds_model or state.machine == "cpu":
            return 0
        done = 0
        for path in Path(project_dir).glob(".synapt/recall/worktrees/*/transcripts/*.jsonl"):
            journal.append_entry(journal.JournalEntry(timestamp="2026-03-20T10:00:00+00:00", session_id=path.stem,
                                                      focus="retries", enriched=True),
                                 path.parent.parent / "journal.jsonl")
            done += 1
        return done

    def make_notes(project_dir, **kwargs):
        def add(node_id, content):
            knowledge.append_node(
                knowledge.KnowledgeNode(id=node_id, content=content, category="decision", confidence=0.9),
                Path(project_dir) / ".synapt" / "recall" / "knowledge.jsonl")

        if state.dies_in_notes:
            add("half", "The first of several notes.")
            raise RuntimeError("the machine was taken away")
        if state.finds_model and state.machine != "cpu":
            add("k1", NOTE)
        elif state.machine == "gpu":
            (Path(project_dir) / ".synapt" / "recall" / "knowledge.jsonl").touch()
        return consolidate.ConsolidationResult()

    monkeypatch.setattr(enrich, "enrich_all", enrich_all)
    monkeypatch.setattr(consolidate, "consolidate", make_notes)
    monkeypatch.setattr(embeddings, "get_embedding_provider", lambda *a, **k: None)
    monkeypatch.setattr(embeddings, "get_build_embedding_provider", lambda *a, **k: None)

    # ---- the judge
    def create(**kwargs):
        text = kwargs["messages"][-1]["content"]
        state.calls.append(("judge", text))
        if not state.judge_answers:
            raise RuntimeError("the model has been shut down")
        reply = json.dumps({"label": state.mark}) if "label" in text else "seven"
        return SimpleNamespace(usage=None, choices=[SimpleNamespace(message=SimpleNamespace(content=reply))])

    openai = ModuleType("openai")
    openai.OpenAI = lambda *a, **k: SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    monkeypatch.setitem(sys.modules, "openai", openai)
    monkeypatch.setattr("time.sleep", lambda seconds: None)

    # ---- the benchmarks
    codememo = importlib.import_module(MODULE["codememo"])
    locomo = importlib.import_module(MODULE["locomo"])
    monkeypatch.setattr(codememo, "DATA_DIR", tmp_path / "data")
    for module in (codememo, locomo):
        monkeypatch.setattr(module, "_AUDIT_FILE", tmp_path / "audit.jsonl")
    query = codememo.SynaptSUT.query

    def seen_query(self, *args, **kwargs):
        state.contexts.append(query(self, *args, **kwargs))
        return state.contexts[-1]

    monkeypatch.setattr(codememo.SynaptSUT, "query", seen_query)
    retrieve = locomo.retrieve_context

    def seen_retrieve(*args, **kwargs):
        state.contexts.append(retrieve(*args, **kwargs))
        return state.contexts[-1]

    monkeypatch.setattr(locomo, "retrieve_context", seen_retrieve)

    # ---- a child process of the script runs here, on a machine whose own disk goes with it
    real_popen = subprocess.Popen

    class Child:
        def __new__(cls, cmd, *args, **kwargs):
            if not (isinstance(cmd, list) and len(cmd) > 2 and str(cmd[2]).startswith("evaluation.")):
                return real_popen(cmd, *args, **kwargs)
            return super().__new__(cls)

        def __init__(self, cmd, *args, **kwargs):
            state.machine = "gpu" if "--retrieval-only" in cmd else "cpu"
            disk = tmp_path / f"disk-{state.machine}"
            shutil.rmtree(disk, ignore_errors=True)
            disk.mkdir()
            out, old_argv, old_temp = io.StringIO(), sys.argv, tempfile.tempdir
            sys.argv, tempfile.tempdir = [cmd[2], *cmd[3:]], str(disk)
            self.returncode = 0
            try:
                with redirect_stdout(out), redirect_stderr(out):
                    importlib.import_module(cmd[2]).main()
            except SystemExit as stop:
                out.write(f"{stop}\n")
                self.returncode = stop.code if isinstance(stop.code, int) else int(stop.code is not None)
            except Exception as error:
                out.write(f"{error!r}\n")
                self.returncode = 1
            finally:
                sys.argv, tempfile.tempdir, state.machine = old_argv, old_temp, ""
                shutil.rmtree(disk, ignore_errors=True)
            self.stdout, self.stderr = io.StringIO(out.getvalue()), io.StringIO("")

        def wait(self):
            return self.returncode

    monkeypatch.setattr(subprocess, "Popen", Child)

    # ---- the script
    modal = ModuleType("modal")
    modal.App, modal.Image, modal.Secret, modal.Volume = _App, _Anything(), _Anything(), _Anything()
    monkeypatch.setitem(sys.modules, "modal", modal)
    spec = importlib.util.spec_from_file_location("tests_modal_eval", REPO / "scripts" / "modal_eval.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    monkeypatch.setattr(script, "RESULTS_DIR", str(tmp_path / "results"))
    monkeypatch.setattr(script, "CODE_DIR", str(REPO), raising=False)
    state.script, state.popen = script, real_popen
    yield state
    for name in set(os.environ) - set(before):
        del os.environ[name]
    os.environ.update(before)


def _asked(cloud, kind: str) -> list:
    """Calls to the model, or real questions to the judge (the small first call is not one)."""
    return [what for who, what in cloud.calls if who == kind and (kind == "enrich" or "retry limit" in what)]


def _enrich(cloud, bench: str, model: str | None = None) -> None:
    env = {"SYNAPT_CODE_REF": os.environ["SYNAPT_CODE_REF"]}
    cloud.script.run_enrich(CONFIG[bench], bench, env, model or cloud.script.ENRICH_MODEL)


def _judge(cloud, bench: str) -> dict:
    _, _, extra, _, _ = cloud.script.CONFIGS[CONFIG[bench]]
    env = {"SYNAPT_CODE_REF": os.environ["SYNAPT_CODE_REF"]}
    return cloud.script.run_ablation(CONFIG[bench], "two steps", env, extra, bench, use_work_dir=True)


def _work(cloud, bench: str) -> Path:
    return cloud.root / "results" / CONFIG[bench] / "work"


def _bytes(folder: Path) -> dict[str, str]:
    return {str(p.relative_to(folder)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(folder.rglob("*")) if p.is_file()}


def _drop_enrich_summary(cloud, bench: str) -> None:
    """Old layout only: take away the summary that made the judging step stop, to see what lies behind it."""
    for name in ("summary", "checkpoint", "detailed"):
        (cloud.root / "results" / CONFIG[bench] / f"{bench}_{name}.json").unlink(missing_ok=True)


# 1
@BOTH
def test_both_steps_in_turn_give_judged_questions_and_a_score(cloud, bench):
    result = cloud.script.run_all(CONFIG[bench])["configs"][CONFIG[bench]]
    assert result["j_score_overall"] == 100.0
    assert len(_asked(cloud, "judge")) == 2  # one answer, one mark
    assert result["knowledge_nodes"] == 1


# 2
@BOTH
def test_the_judging_step_leaves_the_finished_work_byte_for_byte(cloud, bench):
    _enrich(cloud, bench)
    _drop_enrich_summary(cloud, bench)
    before = _bytes(_work(cloud, bench))
    assert any(name.endswith("knowledge.jsonl") for name in before)
    assert any(name.endswith("recall.db") for name in before)
    assert _judge(cloud, bench)["j_score_overall"] == 100.0
    assert _bytes(_work(cloud, bench)) == before


# 3
@BOTH
def test_the_judging_step_asks_nothing_of_the_enriching_model(cloud, bench):
    _enrich(cloud, bench)
    _drop_enrich_summary(cloud, bench)
    cloud.calls.clear()
    _judge(cloud, bench)
    assert _asked(cloud, "judge") and not _asked(cloud, "enrich")


# 4
@BOTH
@pytest.mark.parametrize("fault", ["no mark", "another model", "another code version", "a project missing"])
def test_the_judging_step_stops_without_the_finished_work_of_this_run(cloud, bench, fault):
    _enrich(cloud, bench)
    _drop_enrich_summary(cloud, bench)
    for mark in _work(cloud, bench).rglob("finished.json"):
        found = json.loads(mark.read_text())
        if fault == "another model":
            found["enrich_model"] = "other"
        elif fault == "another code version":
            found["code_ref"] = "other"
        elif fault == "a project missing":
            found["parts"] = {"other": {"sessions": 1, "notes": 1}}
        mark.unlink() if fault == "no mark" else mark.write_text(json.dumps(found))
    assert "error" in _judge(cloud, bench)
    assert not _asked(cloud, "judge")


# 5
@BOTH
def test_a_second_start_of_the_gpu_step_enriches_nothing(cloud, bench):
    _enrich(cloud, bench)
    assert _asked(cloud, "enrich")
    cloud.calls.clear()
    _enrich(cloud, bench)
    assert not _asked(cloud, "enrich")


@BOTH
def test_another_model_gets_a_folder_of_its_own(cloud, bench):
    _enrich(cloud, bench)
    before = _bytes(_work(cloud, bench))
    cloud.calls.clear()
    _enrich(cloud, bench, "someone/other-model")
    assert _asked(cloud, "enrich")
    after = _bytes(_work(cloud, bench))
    assert before and {name: after.get(name) for name in before} == before


# 6
@BOTH
def test_enrichment_without_a_model_stops_the_run_before_the_judge(cloud, bench):
    cloud.finds_model = False
    with pytest.raises(RuntimeError, match="did not finish"):
        cloud.script.run_all(CONFIG[bench])
    assert _asked(cloud, "enrich") and not _asked(cloud, "judge")
    assert not list(_work(cloud, bench).rglob("finished.json"))


@BOTH
def test_a_child_that_fails_stops_the_run_even_after_the_mark(cloud, bench, monkeypatch):
    module = importlib.import_module(MODULE[bench])
    main = module.main

    def fails_at_the_end():
        main()
        raise RuntimeError("out of memory")

    monkeypatch.setattr(module, "main", fails_at_the_end)
    with pytest.raises(RuntimeError, match="exit code"):
        cloud.script.run_all(CONFIG[bench])
    assert not _asked(cloud, "judge")


# 7
def test_a_child_with_many_errors_does_not_stall_the_script(cloud, monkeypatch, capsys):
    children = []

    def noisy(cmd, *args, **kwargs):
        text = "import sys; sys.stderr.write('x' * 300_000 + '\\n'); print('the end')"
        children.append(cloud.popen([sys.executable, "-c", text], *args, **{**kwargs, "cwd": None}))
        return children[-1]

    monkeypatch.setattr(subprocess, "Popen", noisy)
    step = threading.Thread(target=lambda: cloud.script.run_ablation("cm_full", "plain", {}, [], "codememo"), daemon=True)
    step.start()
    step.join(20)
    stalled = step.is_alive()
    for child in children:
        child.kill()
    step.join(5)
    assert children and not stalled
    assert "the end" in capsys.readouterr().out


# 8
@BOTH
def test_a_run_in_one_step_is_judged_as_before(cloud, bench):
    name = {"codememo": "cm_full", "locomo": "lm_full"}[bench]
    result = cloud.script.run_ablation(name, "plain", {}, [], bench)
    assert result["j_score_overall"] == 100.0
    assert not _asked(cloud, "enrich")
    cloud.calls.clear()
    assert cloud.script.run_ablation(name, "plain", {}, [], bench) == result
    assert not cloud.calls  # a judged run is not judged again


# 9
@BOTH
def test_the_database_built_from_the_notes_finds_the_same_text(cloud, bench):
    _enrich(cloud, bench)
    _drop_enrich_summary(cloud, bench)
    made_with_the_model = list(cloud.contexts)
    cloud.contexts.clear()
    _judge(cloud, bench)
    assert NOTE in made_with_the_model[0]
    assert cloud.contexts == made_with_the_model


# 10
@BOTH
def test_a_judge_that_refuses_stops_the_run_before_the_gpu(cloud, bench):
    cloud.judge_answers = False
    with pytest.raises(RuntimeError, match="does not answer"):
        cloud.script.run_all(CONFIG[bench])
    assert [who for who, _ in cloud.calls] == ["judge"]


# 11
@BOTH
def test_another_code_version_is_judged_anew_and_the_same_one_is_not_paid_twice(cloud, bench):
    def score(ref):
        return cloud.script.run_all(CONFIG[bench], ref)["configs"][CONFIG[bench]]["j_score_overall"]

    assert score("v1") == 100.0
    cloud.calls.clear()
    cloud.mark = "WRONG"
    assert score("v2") == 0.0
    assert len(_asked(cloud, "judge")) == 2 and _asked(cloud, "enrich")
    cloud.calls.clear()
    assert (score("v2"), score("v1")) == (0.0, 100.0)
    assert not cloud.calls  # not even the small first question


# 12
@BOTH
def test_a_judged_run_of_another_code_version_that_stopped_is_not_gone_on_with(cloud, bench):
    cloud.script.run_all(CONFIG[bench], "v1")
    results = cloud.root / "results" / CONFIG[bench]
    judged = [p for p in results.rglob(f"{bench}_*.json") if "enrich" not in p.parts]
    assert any(p.name == f"{bench}_checkpoint.json" for p in judged)
    for path in judged:
        if not path.name.endswith("_checkpoint.json"):
            path.unlink()  # as if v1 had stopped before its summary
    cloud.calls.clear()
    cloud.mark = "WRONG"
    result = cloud.script.run_all(CONFIG[bench], "v2")["configs"][CONFIG[bench]]
    assert result["j_score_overall"] == 0.0
    assert len(_asked(cloud, "judge")) == 2


def _marks(cloud, bench: str) -> list[dict]:
    return [json.loads(p.read_text()) for p in _work(cloud, bench).rglob("finished.json")]


# 13
@BOTH
def test_notes_of_a_first_step_that_died_halfway_are_made_again(cloud, bench):
    cloud.dies_in_notes = True
    with pytest.raises(RuntimeError, match="did not finish"):
        _enrich(cloud, bench)
    assert not _marks(cloud, bench)
    cloud.calls.clear()
    cloud.dies_in_notes = False
    _enrich(cloud, bench)
    assert _asked(cloud, "enrich")
    kept = [p for p in _work(cloud, bench).rglob("knowledge.jsonl")]
    assert len(kept) == 1 and "The first of several notes." not in kept[0].read_text(encoding="utf-8")
    assert [list(m["parts"].values()) for m in _marks(cloud, bench)] == [[{"sessions": 1, "of": 1, "notes": 1}]]


@BOTH
def test_a_first_step_that_found_no_model_can_be_started_again(cloud, bench):
    cloud.finds_model = False
    with pytest.raises(RuntimeError, match="did not finish"):
        _enrich(cloud, bench)
    cloud.finds_model = True
    _enrich(cloud, bench)
    assert _marks(cloud, bench)


# 14
@pytest.mark.parametrize("made_by", ["this run", "another model", "another code version"])
def test_a_finished_conversation_is_kept_only_for_the_same_model_and_version(cloud, made_by):
    _enrich(cloud, "locomo")
    for mark in _work(cloud, "locomo").rglob("finished.json"):
        mark.unlink()  # as if a later conversation had died
    for part in _work(cloud, "locomo").rglob("part-finished.json"):
        found = json.loads(part.read_text())
        found[{"another model": "enrich_model"}.get(made_by, "code_ref")] = "other"
        if made_by != "this run":
            part.write_text(json.dumps(found))
    cloud.calls.clear()
    _enrich(cloud, "locomo")
    assert bool(_asked(cloud, "enrich")) is (made_by != "this run")
    assert _marks(cloud, "locomo")


# 15
@BOTH
def test_the_number_of_enriched_sessions_is_said_before_the_judge_is_paid(cloud, bench, capsys, monkeypatch):
    judging = cloud.script.run_ablation
    said = []

    def before_judging(*args, **kwargs):
        said.append(capsys.readouterr().out)
        return judging(*args, **kwargs)

    before_judging.remote = before_judging
    monkeypatch.setattr(cloud.script, "run_ablation", before_judging)
    cloud.script.run_all(CONFIG[bench])
    assert "1 of 1 sessions enriched, 1 notes" in said[0]


def test_sessions_that_were_not_enriched_are_counted(cloud, tmp_path, capsys):
    from evaluation import enriched_work

    folder = tmp_path / "part" / "worktrees" / "w"
    (folder / "transcripts").mkdir(parents=True)
    for n in range(3):
        (folder / "transcripts" / f"s{n}.jsonl").write_text("{}\n")
    rows = [{"session_id": f"s{n}", "enriched": n == 0} for n in range(3)]
    (folder / "journal.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (tmp_path / "part" / "knowledge.jsonl").write_text('{"id": "k1"}\n')
    assert enriched_work.write_mark(tmp_path, {"demo": tmp_path / "part"}, "m")
    enriched_work.say_what_was_made(tmp_path)
    assert "demo: 1 of 3 sessions enriched, 1 notes" in capsys.readouterr().out

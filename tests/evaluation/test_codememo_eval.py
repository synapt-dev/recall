from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


def _load_codememo_eval():
    repo_root = Path(__file__).resolve().parents[2]
    module_path = repo_root / "evaluation" / "codememo" / "eval.py"
    spec = importlib.util.spec_from_file_location("tests_codememo_eval_module", module_path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


codememo_eval = _load_codememo_eval()


@pytest.fixture(autouse=True)
def audit_file(tmp_path, monkeypatch):
    """Every run is logged to a file beside the benchmark; the made-up scores of a test go to the test's own folder."""
    monkeypatch.setattr(codememo_eval, "_AUDIT_FILE", tmp_path / "audit.jsonl")
    return tmp_path / "audit.jsonl"


class FakeSUT:
    def __init__(self) -> None:
        self.ingest_calls = 0
        self.query_calls = 0
        self.reset_calls = 0
        self.mode = "recalldb"
        self.enrich_model = ""

    def ingest(self, session_paths: list[Path]) -> None:
        self.ingest_calls += 1

    def query(self, question: str, max_chunks: int = 20) -> str:
        self.query_calls += 1
        return "Session 1\nUser: use pytest\nAssistant: use pytest -x"

    def stats(self) -> dict:
        return {"chunk_count": 4, "knowledge_count": 0}

    def reset_working_memory(self) -> None:
        self.reset_calls += 1


class _FakeCompletions:
    def __init__(self) -> None:
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))]
        )


class _FakeClient:
    def __init__(self) -> None:
        self.chat = SimpleNamespace(completions=_FakeCompletions())


def _write_project(root: Path, name: str = "project_demo") -> Path:
    project = root / name
    sessions = project / "sessions"
    sessions.mkdir(parents=True)

    (project / "manifest.json").write_text(
        json.dumps({"description": "demo project", "tech_stack": ["python"]}),
        encoding="utf-8",
    )
    (project / "questions.json").write_text(
        json.dumps(
            [
                {
                    "id": "q1",
                    "question": "What test runner is used?",
                    "answer": "pytest",
                    "answer_short": "pytest",
                    "category": 1,
                    "evidence": [],
                },
                {
                    "id": "q2",
                    "question": "What flag is used for fail-fast?",
                    "answer": "-x",
                    "answer_short": "-x",
                    "category": 2,
                    "evidence": [],
                },
            ]
        ),
        encoding="utf-8",
    )
    (sessions / "session_001.jsonl").write_text(
        json.dumps(
            {
                "timestamp": "2026-03-20T10:00:00Z",
                "message": {
                    "role": "user",
                    "content": [{"type": "text", "text": "use pytest -x"}],
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
    return project


def test_run_evaluation_repeat_runs_records_per_run(tmp_path):
    project = _write_project(tmp_path)
    sut = FakeSUT()

    summary = codememo_eval.run_evaluation(
        project_dirs=[project],
        sut=sut,
        retrieval_only=True,
        output_path=tmp_path / "results",
        repeat_runs=2,
    )

    assert sut.ingest_calls == 1
    assert sut.query_calls == 4
    assert summary["repeat_runs"] == 2
    assert summary["questions_per_run"] == 2
    assert summary["questions_evaluated_total"] == 4
    assert [row["run"] for row in summary["run_summaries"]] == [1, 2]

    detailed = json.loads((tmp_path / "results" / "codememo_detailed.json").read_text())
    assert {(row["run"], row["id"]) for row in detailed} == {
        (1, "q1"), (1, "q2"), (2, "q1"), (2, "q2")
    }


def test_api_call_uses_legacy_chat_args_for_gpt4o():
    client = _FakeClient()

    result = codememo_eval._api_call_with_retry(
        client,
        [{"role": "user", "content": "hi"}],
        max_tokens=77,
        retries=1,
        model="gpt-4o-mini",
    )

    assert result == "ok"
    call = client.chat.completions.calls[0]
    assert call["model"] == "gpt-4o-mini"
    assert call["max_tokens"] == 77
    assert call["temperature"] == 0.0
    assert call["seed"] == 42
    assert "max_completion_tokens" not in call


def test_api_call_uses_gpt5_completion_arg_shape():
    client = _FakeClient()

    result = codememo_eval._api_call_with_retry(
        client,
        [{"role": "user", "content": "hi"}],
        max_tokens=88,
        retries=1,
        model="gpt-5-mini",
    )

    assert result == "ok"
    call = client.chat.completions.calls[0]
    assert call["model"] == "gpt-5-mini"
    assert call["max_completion_tokens"] == 88
    assert call["reasoning_effort"] == "minimal"
    assert "max_tokens" not in call
    assert "temperature" not in call
    assert "seed" not in call


def test_generate_answer_uses_higher_budget_for_gpt5():
    client = _FakeClient()

    result = codememo_eval.generate_answer(
        "What version of croniter did we pin?",
        "We pinned croniter 1.3.8 for recurring task support.",
        client,
        model="gpt-5-mini",
    )

    assert result == "ok"
    call = client.chat.completions.calls[0]
    assert call["model"] == "gpt-5-mini"
    assert call["max_completion_tokens"] == 150
    assert call["reasoning_effort"] == "minimal"


def test_add_validity_metadata_flags_slice_ceiling_and_reasoning_gap():
    summary = {
        "projects": ["project_01_cli_tool"],
        "max_chunks": 20,
        "n_temporal": 8,
        "j_score_temporal": 100.0,
        "recall@20_temporal": 56.25,
        "n_convention": 7,
        "j_score_convention": 100.0,
        "recall@20_convention": 85.71,
        "n_debug": 9,
        "j_score_debug": 66.67,
        "recall@20_debug": 53.7,
    }

    annotated = codememo_eval._add_validity_metadata(summary)

    diagnostics = annotated["category_diagnostics"]
    assert diagnostics["temporal"]["near_ceiling"] is True
    assert diagnostics["temporal"]["small_sample"] is True
    assert diagnostics["temporal"]["headroom"] == 0.0
    assert diagnostics["temporal"]["high_reasoning_gap"] is True
    assert diagnostics["debug"]["near_ceiling"] is False
    assert diagnostics["debug"]["high_reasoning_gap"] is False

    notes = annotated["validity_notes"]
    assert any("Single-project slice" in note for note in notes)
    assert any("Category 'temporal' is near ceiling" in note for note in notes)
    assert any("Category 'convention' is near ceiling" in note for note in notes)
    assert any("may be masking retrieval weakness" in note for note in notes)


def test_run_evaluation_can_reset_working_memory_between_runs(tmp_path):
    project = _write_project(tmp_path)
    sut = FakeSUT()

    summary = codememo_eval.run_evaluation(
        project_dirs=[project],
        sut=sut,
        retrieval_only=True,
        output_path=tmp_path / "results",
        repeat_runs=3,
        reset_working_memory_between_runs=True,
    )

    assert summary["repeat_runs"] == 3
    assert sut.reset_calls == 2


_CITED = [{"session_id": "session_001", "turn_index": 3, "type": "assistant"}]


def test_apply_recall_gate_caps_zero_recall_non_negative_questions():
    gated = codememo_eval._apply_recall_gate(
        j_score=1,
        recall_at_k=0.0,
        evidence=_CITED,
    )

    assert gated == 0


def test_apply_recall_gate_keeps_a_never_said_question():
    # "Did we ever name a release codename?" / "No, it was never said":
    # the question cites no turn, so there is nothing to find.
    gated = codememo_eval._apply_recall_gate(
        j_score=1,
        recall_at_k=0.0,
        evidence=[],
    )

    assert gated == 1


def _cite_an_unreturned_turn(project: Path, gold: str | None = None) -> None:
    """Give every question one evidence turn that FakeSUT.query never returns."""
    (project / "sessions" / "session_002.jsonl").write_text(
        json.dumps(
            {
                "timestamp": "2026-03-21T10:00:00Z",
                "message": {
                    "role": "assistant",
                    "content": [{"type": "text", "text": "The coverage report shows 89% across the parser and loader modules."}],
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
    questions = json.loads((project / "questions.json").read_text(encoding="utf-8"))
    for qa in questions:
        qa["evidence"] = [{"session_id": "session_002", "turn_index": 0, "type": "assistant"}]
        if gold is not None:
            qa["answer"] = qa["answer_short"] = gold
    (project / "questions.json").write_text(json.dumps(questions), encoding="utf-8")


def test_run_evaluation_applies_recall_gate_to_judged_wins(tmp_path, monkeypatch):
    project = _write_project(tmp_path)
    _cite_an_unreturned_turn(project)
    sut = FakeSUT()

    monkeypatch.setattr(codememo_eval, "generate_answer", lambda *args, **kwargs: "89% coverage")
    monkeypatch.setattr(codememo_eval, "judge_reply", lambda *args, **kwargs: ("CORRECT", "It matches. CORRECT"))
    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=lambda: _FakeClient()))

    summary = codememo_eval.run_evaluation(
        project_dirs=[project],
        sut=sut,
        output_path=tmp_path / "results",
        repeat_runs=1,
    )

    assert summary["j_score_overall"] == 0.0

    detailed = json.loads((tmp_path / "results" / "codememo_detailed.json").read_text())
    assert {row["raw_j_score"] for row in detailed} == {1}
    assert {row["judge_reply"] for row in detailed} == {"It matches. CORRECT"}
    assert summary["judge_replies_unread"] == 0
    assert {row["retrieval_recall"] for row in detailed} == {0.0}
    assert {row["j_score"] for row in detailed} == {0}


@pytest.mark.parametrize(
    "gold",
    [
        # the cause was said in a turn; "not" in the answer does not make it never said
        "Tags were not deduplicated before insertion",
        "half_life=None lets intent decide",
    ],
)
def test_run_evaluation_gates_said_answers_that_hold_negative_words(tmp_path, monkeypatch, gold):
    project = _write_project(tmp_path)
    _cite_an_unreturned_turn(project, gold)
    sut = FakeSUT()

    monkeypatch.setattr(codememo_eval, "generate_answer", lambda *args, **kwargs: gold)
    monkeypatch.setattr(codememo_eval, "judge_reply", lambda *args, **kwargs: ("CORRECT", "CORRECT"))
    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=lambda: _FakeClient()))

    codememo_eval.run_evaluation(
        project_dirs=[project],
        sut=sut,
        output_path=tmp_path / "results",
        repeat_runs=1,
    )

    detailed = json.loads((tmp_path / "results" / "codememo_detailed.json").read_text())
    assert {row["gold_answer"] for row in detailed} == {gold}
    assert {row["retrieval_recall"] for row in detailed} == {0.0}
    assert {row["raw_j_score"] for row in detailed} == {1}
    assert {row["j_score"] for row in detailed} == {0}


def test_a_resumed_run_applies_the_recall_gate_to_the_rows_it_takes_over(tmp_path, monkeypatch):
    project = _write_project(tmp_path)
    _cite_an_unreturned_turn(project)
    results = tmp_path / "results"
    asked: list[str] = []

    def judge(*args, **kwargs):
        asked.append("judge")
        return "CORRECT", "CORRECT"

    monkeypatch.setattr(codememo_eval, "generate_answer", lambda *args, **kwargs: "89% coverage")
    monkeypatch.setattr(codememo_eval, "judge_reply", judge)
    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=lambda: _FakeClient()))

    def run() -> dict:
        return codememo_eval.run_evaluation(
            project_dirs=[project], sut=FakeSUT(), output_path=results, repeat_runs=1)

    run()
    checkpoint = results / "codememo_checkpoint.json"
    rows = json.loads(checkpoint.read_text())
    assert rows and asked
    for row in rows:  # an older rule let the point stand
        assert (row["raw_j_score"], row["retrieval_recall"]) == (1, 0.0)
        row["j_score"] = 1
    checkpoint.write_text(json.dumps(rows))
    asked.clear()

    summary = run()

    assert not asked  # the rows were taken over, not judged again
    assert summary["j_score_overall"] == 0.0
    detailed = json.loads((results / "codememo_detailed.json").read_text())
    assert {row["j_score"] for row in detailed} == {0}


def test_run_evaluation_keeps_judged_wins_on_never_said_questions(tmp_path, monkeypatch):
    project = _write_project(tmp_path)
    sut = FakeSUT()

    monkeypatch.setattr(codememo_eval, "generate_answer", lambda *args, **kwargs: "never said")
    monkeypatch.setattr(codememo_eval, "judge_reply", lambda *args, **kwargs: ("CORRECT", "CORRECT"))
    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=lambda: _FakeClient()))

    codememo_eval.run_evaluation(
        project_dirs=[project],
        sut=sut,
        output_path=tmp_path / "results",
        repeat_runs=1,
    )

    detailed = json.loads((tmp_path / "results" / "codememo_detailed.json").read_text())
    assert {row["retrieval_recall"] for row in detailed} == {0.0}
    assert {row["j_score"] for row in detailed} == {1}


def test_synapt_sut_namespaces_persistent_work_dir_per_project(tmp_path, monkeypatch):
    project_a = _write_project(tmp_path / "a", name="project_alpha")
    project_b = _write_project(tmp_path / "b", name="project_beta")

    import synapt.recall.core as recall_core
    import synapt.recall.storage as recall_storage

    monkeypatch.setattr(recall_core, "parse_transcript", lambda path: [])
    monkeypatch.setattr(recall_core, "build_index", lambda **kwargs: SimpleNamespace(chunks=[]))

    class DummyRecallDB:
        def __init__(self, path: Path) -> None:
            self.path = path

        def save_chunks(self, chunks) -> None:
            return None

        def close(self) -> None:
            return None

    monkeypatch.setattr(recall_storage, "RecallDB", DummyRecallDB)

    sut = codememo_eval.SynaptSUT(mode="recalldb", work_dir=str(tmp_path / "work"))
    sut.ingest(sorted((project_a / "sessions").glob("*.jsonl")))
    first_dir = sut._work_dir
    sut.ingest(sorted((project_b / "sessions").glob("*.jsonl")))
    second_dir = sut._work_dir

    assert first_dir is not None
    assert second_dir is not None
    assert first_dir != second_dir
    assert first_dir.name == project_a.name
    assert second_dir.name == project_b.name


def test_compute_retrieval_recall_prefers_better_aligned_chunk():
    retrieved = (
        "Past session context:\n"
        "--- [2026-03-10 12:00 session session_001] turn 211 ---\n"
        "Assistant: Embeddings are built with sentence-transformers "
        "all-MiniLM-L6-v2 for semantic search.\n"
    )
    evidence = [
        {
            "session_id": "session_001",
            "turn_index": 1543,
            "description": "Assistant implements embedding search using all-MiniLM-L6-v2",
        }
    ]
    session_texts = {
        "session_001": [""] * 1544,
    }
    session_texts["session_001"][1543] = (
        "This session is being continued from a previous conversation that "
        "ran out of context."
    )
    chunk_line_map = {"session_001": {1543: 133}}
    chunk_text_map = {
        "session_001": {
            133: "Continuation summary of transcript-rag extraction work.",
            211: (
                "Embeddings are built with sentence-transformers "
                "all-MiniLM-L6-v2 for semantic search."
            ),
        }
    }

    recall = codememo_eval.compute_retrieval_recall(
        retrieved,
        evidence,
        session_texts,
        chunk_line_map=chunk_line_map,
        chunk_text_map=chunk_text_map,
    )

    assert recall == 1.0


def test_compute_retrieval_recall_keeps_direct_chunk_when_it_matches():
    retrieved = (
        "Past session context:\n"
        "--- [2026-03-10 12:00 session session_001] turn 12 ---\n"
        "Assistant: We pinned croniter 1.3.8 for recurring tasks.\n"
    )
    evidence = [
        {
            "session_id": "session_001",
            "turn_index": 42,
            "description": "Assistant pins croniter 1.3.8 for recurring task support",
        }
    ]
    session_texts = {"session_001": [""] * 43}
    session_texts["session_001"][42] = "Pinned croniter 1.3.8 in pyproject.toml."
    chunk_line_map = {"session_001": {42: 12}}
    chunk_text_map = {
        "session_001": {
            12: "We pinned croniter 1.3.8 for recurring tasks.",
            27: "Discussed packaging and changelog cleanup.",
        }
    }

    recall = codememo_eval.compute_retrieval_recall(
        retrieved,
        evidence,
        session_texts,
        chunk_line_map=chunk_line_map,
        chunk_text_map=chunk_text_map,
    )

    assert recall == 1.0

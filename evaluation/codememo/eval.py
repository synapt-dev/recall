"""CodeMemo benchmark evaluation for synapt recall.

A coding-assistant memory benchmark: ingest multi-session Claude Code
transcripts, retrieve context for coding questions, generate + judge answers.

Usage:
    # Full run on one project (requires OPENAI_API_KEY):
    python evaluation/codememo/eval.py --project project_01_cli_tool

    # RecallDB mode (FTS5 + embeddings):
    python evaluation/codememo/eval.py --project project_01_cli_tool --recalldb

    # Full pipeline (RecallDB + enrich + consolidate + knowledge graph):
    python evaluation/codememo/eval.py --project project_01_cli_tool --full-pipeline

    # Retrieval-only (no API key needed):
    python evaluation/codememo/eval.py --retrieval-only

    # All projects:
    python evaluation/codememo/eval.py
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol, runtime_checkable

try:
    from evaluation.codememo.schema import CATEGORY_NAMES, ALL_CATEGORIES
except ModuleNotFoundError:
    # Tests may load this module by file path, where evaluation/ is not a package.
    _SCHEMA_PATH = Path(__file__).with_name("schema.py")
    _SCHEMA_SPEC = importlib.util.spec_from_file_location("codememo_schema", _SCHEMA_PATH)
    assert _SCHEMA_SPEC is not None
    assert _SCHEMA_SPEC.loader is not None
    _schema_module = importlib.util.module_from_spec(_SCHEMA_SPEC)
    sys.modules[_SCHEMA_SPEC.name] = _schema_module
    _SCHEMA_SPEC.loader.exec_module(_schema_module)
    CATEGORY_NAMES = _schema_module.CATEGORY_NAMES
    ALL_CATEGORIES = _schema_module.ALL_CATEGORIES

try:
    from evaluation.codememo.evidence_look import ELSEWHERE, NONE, PART, SHORT, WHOLE, look, shared_runs
except ModuleNotFoundError:  # run by file path
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from evidence_look import ELSEWHERE, NONE, PART, SHORT, WHOLE, look, shared_runs

try:
    from evaluation.enriched_work import copy_notes, remove_mark, require_finished, write_mark
    from evaluation.judge_label import count_unread, read_label
except ModuleNotFoundError:
    # Run by file path, as the README shows: evaluation/ is not on sys.path.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from enriched_work import copy_notes, remove_mark, require_finished, write_mark
    from judge_label import count_unread, read_label

# ---------------------------------------------------------------------------
# Data paths
# ---------------------------------------------------------------------------

CODEMEMO_DIR = Path(__file__).parent
_LOCAL_DATA = CODEMEMO_DIR / "data"

# HuggingFace dataset ID — auto-downloaded if no local data/ directory exists
HF_DATASET_ID = "laynepro/codememo-benchmark"
_SMALL_SAMPLE_THRESHOLD = 10
_NEAR_CEILING_J_SCORE = 95.0
_RECALL_REASONING_GAP_THRESHOLD = 20.0
_NEGATIVE_EVIDENCE_RE = re.compile(
    r"\b("
    r"never|no |none|not |did not|didn't|was not|wasn't|were not|weren't|"
    r"not implemented|not added|not called|not used|no evidence|no such"
    r")\b",
    re.IGNORECASE,
)


def _resolve_data_dir() -> Path:
    """Return data directory, downloading from HuggingFace if needed."""
    if _LOCAL_DATA.is_dir() and any(_LOCAL_DATA.iterdir()):
        return _LOCAL_DATA
    try:
        from huggingface_hub import snapshot_download
        path = snapshot_download(HF_DATASET_ID, repo_type="dataset")
        return Path(path)
    except ImportError:
        return _LOCAL_DATA  # fall back, will error later if empty


DATA_DIR: Path | None = None


def _get_data_dir() -> Path:
    """Resolve CodeMemo data lazily so importing this module is side-effect free."""
    global DATA_DIR
    if DATA_DIR is None:
        DATA_DIR = _resolve_data_dir()
    return DATA_DIR


# ---------------------------------------------------------------------------
# Provenance + audit
# ---------------------------------------------------------------------------

_AUDIT_FILE = CODEMEMO_DIR / "audit.jsonl"


def _get_provenance() -> dict:
    """Capture reproducibility metadata for this run."""
    prov: dict = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "python": sys.executable,
        "python_version": sys.version.split()[0],
    }
    # Synapt version + code ref
    try:
        import synapt.recall
        prov["synapt_version"] = synapt.recall.__version__
    except ImportError:
        prov["synapt_version"] = "not installed"
    # Git ref from synapt repo
    synapt_repo = Path(__file__).resolve().parents[2]
    try:
        prov["code_ref"] = subprocess.run(
            ["git", "-C", str(synapt_repo), "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=5,
        ).stdout.strip()
        prov["code_dirty"] = bool(subprocess.run(
            ["git", "-C", str(synapt_repo), "diff", "--quiet"],
            capture_output=True, timeout=5,
        ).returncode)
    except Exception:
        prov["code_ref"] = os.environ.get("SYNAPT_CODE_REF", "unknown")
    # Relevant env vars
    env_keys = [k for k in os.environ if k.startswith("SYNAPT_")]
    if env_keys:
        prov["env_overrides"] = {k: os.environ[k] for k in sorted(env_keys)}
    return prov


def _audit_log(entry: dict) -> None:
    """Append a JSON entry to audit.jsonl."""
    try:
        _AUDIT_FILE.parent.mkdir(parents=True, exist_ok=True)
        with open(_AUDIT_FILE, "a") as f:
            f.write(json.dumps(entry) + "\n")
    except Exception as e:
        print(f"  [audit] Warning: could not write audit log: {e}")


def _audit_start(pipeline: str, model: str, provenance: dict) -> str:
    """Log a RUNNING entry and return its timestamp (used as ID)."""
    ts = provenance["timestamp"]
    entry = {
        "type": "eval",
        "eval_type": "codememo",
        "timestamp": ts,
        "outcome": "RUNNING",
        "pipeline": pipeline,
        "model": model,
        "code_ref": provenance.get("code_ref", "unknown"),
        "synapt_version": provenance.get("synapt_version", "unknown"),
        "env_overrides": provenance.get("env_overrides", {}),
    }
    _audit_log(entry)
    print(f"  [audit] Logged RUNNING (ref={provenance.get('code_ref', '?')}, "
          f"v={provenance.get('synapt_version', '?')})")
    return ts


def _audit_finish(start_ts: str, summary: dict, outcome: str = "SUCCESS") -> None:
    """Log a completion entry with scores."""
    entry = {
        "type": "eval",
        "eval_type": "codememo",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "start_timestamp": start_ts,
        "outcome": outcome,
        "pipeline": summary.get("pipeline_mode", "unknown"),
        "model": summary.get("model", "unknown"),
        "questions_evaluated": summary.get("questions_evaluated", 0),
        "j_score_overall": summary.get("j_score_overall"),
        "j_score_factual": summary.get("j_score_factual"),
        "j_score_debug": summary.get("j_score_debug"),
        "j_score_architecture": summary.get("j_score_architecture"),
        "j_score_temporal": summary.get("j_score_temporal"),
        "j_score_convention": summary.get("j_score_convention"),
        "j_score_cross-session": summary.get("j_score_cross-session"),
        "f1_overall": summary.get("f1_overall"),
    }
    _audit_log(entry)
    j = summary.get("j_score_overall", "?")
    print(f"  [audit] Logged {outcome} — J-Score: {j}%")


def _add_validity_metadata(summary: dict) -> dict:
    """Attach benchmark-validity diagnostics to a CodeMemo summary."""
    category_diagnostics: dict[str, dict] = {}
    validity_notes: list[str] = []
    near_ceiling: list[tuple[str, float, int]] = []
    reasoning_gap: list[tuple[str, float, float]] = []

    max_chunks = summary.get("max_chunks", 20)
    for cat in sorted(ALL_CATEGORIES):
        name = CATEGORY_NAMES[cat]
        n = summary.get(f"n_{name}")
        j_score = summary.get(f"j_score_{name}")
        recall = summary.get(f"recall@{max_chunks}_{name}")

        if n is None and j_score is None and recall is None:
            continue

        entry: dict[str, int | float | bool] = {}
        if n is not None:
            entry["questions"] = n
            entry["small_sample"] = n < _SMALL_SAMPLE_THRESHOLD
        if j_score is not None:
            entry["j_score"] = j_score
            entry["headroom"] = round(max(0.0, 100.0 - j_score), 2)
            entry["near_ceiling"] = j_score >= _NEAR_CEILING_J_SCORE
        if recall is not None:
            entry["recall_at_k"] = recall
        if j_score is not None and recall is not None:
            gap = round(j_score - recall, 2)
            entry["reasoning_gap"] = gap
            entry["high_reasoning_gap"] = gap >= _RECALL_REASONING_GAP_THRESHOLD
        category_diagnostics[name] = entry

        if (
            n is not None
            and j_score is not None
            and j_score >= _NEAR_CEILING_J_SCORE
        ):
            near_ceiling.append((name, j_score, n))
        if (
            j_score is not None
            and recall is not None
            and j_score >= _NEAR_CEILING_J_SCORE
            and (j_score - recall) >= _RECALL_REASONING_GAP_THRESHOLD
        ):
            reasoning_gap.append((name, j_score, recall))

    if len(summary.get("projects", [])) == 1:
        validity_notes.append(
            "Single-project slice; prefer all-project CodeMemo runs for headline claims."
        )
    for name, j_score, n in near_ceiling:
        validity_notes.append(
            f"Category '{name}' is near ceiling on this slice ({j_score:.2f}% over {n} questions)."
        )
    for name, j_score, recall in reasoning_gap:
        validity_notes.append(
            f"Category '{name}' has near-ceiling J-score ({j_score:.2f}%) despite lower retrieval recall ({recall:.2f}%), so answer-model or judge effects may be masking retrieval weakness."
        )

    if category_diagnostics:
        summary["category_diagnostics"] = category_diagnostics
    if validity_notes:
        summary["validity_notes"] = validity_notes
    return summary


# ---------------------------------------------------------------------------
# SystemUnderTest protocol — plug in any memory system
# ---------------------------------------------------------------------------

@runtime_checkable
class SystemUnderTest(Protocol):
    """Interface for a memory system that can be benchmarked."""

    def ingest(self, session_paths: list[Path]) -> None:
        """Ingest one project's session transcripts."""
        ...

    def query(self, question: str, max_chunks: int = 20) -> str:
        """Retrieve context for a question. Returns formatted text."""
        ...


# ---------------------------------------------------------------------------
# SynaptSUT — synapt recall implementation
# ---------------------------------------------------------------------------

class SynaptSUT:
    """SystemUnderTest backed by synapt recall."""

    def __init__(
        self,
        mode: str = "baseline",
        enrich_model: str = "",
        max_knowledge: int | None = None,
        knowledge_boost: float | None = None,
        work_dir: str = "",
        enriched_from: str = "",
    ):
        self.mode = mode  # "baseline", "recalldb", "full-pipeline"
        self.enrich_model = enrich_model
        self.max_knowledge = max_knowledge
        self.knowledge_boost = knowledge_boost
        self._index = None
        self._db = None
        self._work_dir: Path | None = None
        self._persistent_work_dir = work_dir  # if set, reuse instead of tmpdir
        self._enriched_from = enriched_from  # finished work of another run: read, never written
        self._recall_dirs: dict[str, Path] = {}  # where each project's notes were written

    def _project_key(self, session_paths: list[Path]) -> str:
        """Derive a stable per-project work-dir key from session paths."""
        if not session_paths:
            return "project"
        sessions_dir = session_paths[0].parent
        project_dir = sessions_dir.parent
        return project_dir.name or sessions_dir.name or "project"

    def ingest(self, session_paths: list[Path]) -> None:
        """Build a synapt recall index from session transcripts."""
        from synapt.recall.core import build_index, parse_transcript
        from synapt.recall.storage import RecallDB

        if self._persistent_work_dir:
            project_key = self._project_key(session_paths)
            self._work_dir = Path(self._persistent_work_dir) / project_key
            self._work_dir.mkdir(parents=True, exist_ok=True)
        else:
            self._work_dir = Path(tempfile.mkdtemp(prefix="codememo_"))
        index_dir = self._work_dir / "index"
        index_dir.mkdir(exist_ok=True)

        # Sessions are already in Claude Code JSONL format — no conversion
        # needed. Just point build_index at a directory containing them.
        transcript_dir = self._work_dir / "transcripts"
        shutil.rmtree(transcript_dir, ignore_errors=True)
        transcript_dir.mkdir()

        # Symlink sessions into the transcript dir
        for sp in session_paths:
            dst = transcript_dir / sp.name
            if not dst.exists():
                dst.symlink_to(sp.resolve())

        if self.mode in ("recalldb", "full-pipeline"):
            db = RecallDB(index_dir / "recall.db")
            all_chunks = []
            for sp in session_paths:
                chunks = parse_transcript(transcript_dir / sp.name)
                all_chunks.extend(chunks)
            db.save_chunks(all_chunks)
            self._db = db
        else:
            db = None

        if self._enriched_from:
            self._take_notes(self._project_key(session_paths))
        elif self.mode == "full-pipeline":
            self._run_enrichment(transcript_dir, index_dir)
            self._recall_dirs[self._project_key(session_paths)] = self._work_dir / "project" / ".synapt" / "recall"

        self._index = build_index(
            source_dir=transcript_dir,
            use_embeddings=True,
            cache_dir=index_dir,
            db=self._db,
        )

    def _take_notes(self, project_key: str) -> None:
        """Copy the finished notes of one project and put them into this run's database."""
        from synapt.recall.knowledge import read_nodes

        own = self._work_dir / "project" / ".synapt" / "recall"
        copy_notes(Path(self._enriched_from) / project_key / "project" / ".synapt" / "recall", own)
        self._db.save_knowledge_nodes([n.to_dict() for n in read_nodes(own / "knowledge.jsonl")])

    def _run_enrichment(self, transcript_dir: Path, index_dir: Path) -> None:
        """Run enrich + consolidate for full pipeline mode."""
        from synapt.recall.enrich import enrich_all
        from synapt.recall.consolidate import consolidate
        from synapt.recall.knowledge import read_nodes
        from synapt.recall.journal import JournalEntry, append_entry

        # Set up directory structure that enrich_all expects
        project_dir = self._work_dir / "project"
        shutil.rmtree(project_dir, ignore_errors=True)
        project_dir.mkdir()
        data_dir = project_dir / ".synapt" / "recall"
        # _worktree_name(project_dir) resolves to project_dir.name = "project"
        wt_dir = data_dir / "worktrees" / "project"
        archive_dir = wt_dir / "transcripts"
        archive_dir.mkdir(parents=True)

        # Copy transcripts to archive
        for tp in sorted(transcript_dir.glob("*.jsonl")):
            dst = archive_dir / tp.name
            if not dst.exists():
                shutil.copy2(tp, dst)

        # Create journal stubs
        journal_path = wt_dir / "journal.jsonl"
        for tp in sorted(archive_dir.glob("*.jsonl")):
            session_id = tp.stem
            timestamp = ""
            try:
                with open(tp, encoding="utf-8") as tf:
                    first_line = tf.readline().strip()
                timestamp = json.loads(first_line).get("timestamp", "")
            except (json.JSONDecodeError, IndexError):
                pass
            stub = JournalEntry(
                timestamp=timestamp or "2025-01-01T00:00:00+00:00",
                session_id=session_id,
                auto=True,
                enriched=False,
            )
            append_entry(stub, journal_path)

        # Enrich
        enrich_kwargs = {"project_dir": project_dir, "max_entries": 0}
        if self.enrich_model:
            enrich_kwargs["model"] = self.enrich_model
        enriched_count = enrich_all(**enrich_kwargs)
        print(f"    Enriched {enriched_count} sessions")

        # Detect content profile for adaptive consolidation filters
        from synapt.recall.content_profile import detect_content_profile
        from synapt.recall.core import parse_transcript
        enrich_chunks = []
        for tp in sorted(archive_dir.glob("*.jsonl")):
            enrich_chunks.extend(parse_transcript(tp))
        c_profile = detect_content_profile(enrich_chunks)

        # Consolidate
        consolidate_kwargs = {
            "project_dir": project_dir,
            "force": True,
            "min_entries": 2,
            "content_profile": c_profile,
        }
        if self.enrich_model:
            consolidate_kwargs["model"] = self.enrich_model
        con_result = consolidate(**consolidate_kwargs)
        print(f"    Knowledge: {con_result.nodes_created} created, "
              f"{con_result.nodes_corroborated} corroborated, "
              f"{con_result.clusters_found} clusters")

        # Sync knowledge nodes into DB
        kn_path = data_dir / "knowledge.jsonl"
        if kn_path.exists() and self._db is not None:
            kn_nodes = read_nodes(kn_path)
            if kn_nodes:
                self._db.save_knowledge_nodes([n.to_dict() for n in kn_nodes])

        # Release MLX resources
        import gc
        try:
            import mlx.core as mx
            mx.metal.clear_cache()
        except Exception:
            pass
        gc.collect()

    def query(self, question: str, max_chunks: int = 20) -> str:
        """Retrieve context via synapt recall."""
        if self._index is None:
            raise RuntimeError("Must call ingest() before query()")
        return self._index.lookup(
            query=question,
            max_chunks=max_chunks,
            max_tokens=2000,
            half_life=0,
            threshold_ratio=0.0,
            depth="full",
            knowledge_boost=self.knowledge_boost,
            max_knowledge=self.max_knowledge,
        )

    def stats(self) -> dict:
        """Return index statistics."""
        if self._index is None:
            return {}
        return self._index.stats()

    def reset_working_memory(self) -> None:
        """Clear only session-scoped working memory between repeat passes."""
        wm = getattr(self._index, "_working_memory", None)
        if wm is not None and hasattr(wm, "clear"):
            wm.clear()

    def close(self) -> None:
        """Clean up resources."""
        if self._db is not None:
            try:
                self._db.close()
            except Exception:
                pass
        if self._work_dir and self._work_dir.exists() and not self._persistent_work_dir:
            shutil.rmtree(self._work_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

ANSWER_PROMPT = """\
You are an intelligent coding assistant with access to memories from past \
development sessions. Your task is to answer questions about a software \
project based on retrieved session transcripts.

# CONTEXT:
You have access to conversation transcripts from coding sessions on a \
software project. These contain discussions about code changes, debugging \
sessions, architecture decisions, and development conventions.

# INSTRUCTIONS:
1. Carefully analyze ALL provided transcript excerpts
2. Pay attention to file paths, function names, config values, library \
versions, and error messages — be precise with technical details
3. If the question asks about a specific decision or change, look for the \
reasoning and outcome in the transcripts
4. For code-related answers, include the exact values (file paths, config \
keys, version numbers) from the transcripts
5. If transcripts contain contradictory information (e.g., a value was \
changed), report the most recent state unless the question asks about history
6. Normalize file paths — treat "./src/foo.py" and "src/foo.py" as the same
7. NEVER say "not mentioned" if any relevant detail appears in the context
8. Answer with specific technical details. Be precise and complete but \
concise — use 2-3 sentences if needed to cover all relevant details.

Retrieved context:
{context}

Question: {question}
Answer:"""

JUDGE_PROMPT = """\
Your task is to label an answer to a coding question as "CORRECT" or "WRONG".

You will be given: (1) a question about a software project's development \
history, (2) a gold (ground truth) answer, (3) a generated answer to score.

The question tests whether a coding assistant remembers details from past \
development sessions — things like library versions, file paths, config \
values, bug fixes, architecture decisions, and coding conventions.

Grading guidelines:
- Be generous: if the generated answer captures the essential fact from the \
gold answer, mark CORRECT even if it includes extra detail or different wording
- IMPORTANT: If the generated answer says it cannot find the information, \
doesn't know, says the evidence is not in the transcripts, or otherwise \
fails to answer the question, mark WRONG — even if the question asks about \
something that was "never implemented" or "never changed"
- For file paths: treat "src/foo.py" and "./src/foo.py" as equivalent
- For version numbers: "2.1" and "v2.1" and "2.1.0" are equivalent
- For code: if the logic is equivalent even with different variable names or \
formatting, mark CORRECT
- For temporal questions: if the answer identifies the correct time period \
(same week/month/session), mark CORRECT even if the exact date differs slightly
- For "why" questions: the answer must capture the core reasoning, not just \
restate the decision

Question: {question}
Gold answer: {gold_answer}
Generated answer: {generated_answer}

First, provide a short (one sentence) explanation of your reasoning, \
then finish with CORRECT or WRONG. Do NOT include both CORRECT and WRONG \
in your response.

Return the label in JSON format with the key "label"."""


# ---------------------------------------------------------------------------
# Utility functions (shared with locomo_eval.py)
# ---------------------------------------------------------------------------

def _is_anthropic_model(model: str) -> bool:
    return model.startswith("claude-")


def _is_gpt5_chat_model(model: str) -> bool:
    return model.startswith("gpt-5")


def _api_call_with_retry(client, messages, max_tokens=100, retries=10, model="gpt-4o-mini"):
    """Call OpenAI or Anthropic API with rate-limit-aware retry."""
    for attempt in range(retries):
        try:
            if _is_anthropic_model(model):
                response = client.messages.create(
                    model=model,
                    messages=messages,
                    max_tokens=max_tokens,
                )
                return response.content[0].text.strip()
            else:
                kwargs = {
                    "model": model,
                    "messages": messages,
                }
                # GPT-5 chat models reject max_tokens and some legacy chat knobs.
                if _is_gpt5_chat_model(model):
                    kwargs["max_completion_tokens"] = max_tokens
                    kwargs["reasoning_effort"] = "minimal"
                else:
                    kwargs["temperature"] = 0.0
                    kwargs["max_tokens"] = max_tokens
                    kwargs["seed"] = 42
                response = client.chat.completions.create(**kwargs)
                return response.choices[0].message.content.strip()
        except Exception as e:
            err_str = str(e)
            is_rate_limit = "429" in err_str or "rate" in err_str.lower()
            if attempt < retries - 1:
                if is_rate_limit:
                    # RPD resets daily; wait longer and keep trying
                    wait = min(30 * (attempt + 1), 300)
                    print(f"    [rate limit] waiting {wait}s (attempt {attempt+1}/{retries})")
                else:
                    wait = 2 ** attempt
                time.sleep(wait)
                continue
            raise RuntimeError(f"API call failed after {retries} retries: {e}") from e


def normalize_answer(s: str) -> str:
    """Normalize answer for F1 computation."""
    s = str(s).lower()
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = re.sub(r"[^\w\s]", "", s)
    s = " ".join(s.split())
    return s


def token_f1(prediction: str, ground_truth: str) -> float:
    """Compute token-level F1 between prediction and ground truth."""
    pred_tokens = normalize_answer(prediction).split()
    gold_tokens = normalize_answer(ground_truth).split()
    if not pred_tokens or not gold_tokens:
        return float(pred_tokens == gold_tokens)
    common = set(pred_tokens) & set(gold_tokens)
    if not common:
        return 0.0
    precision = len(common) / len(pred_tokens)
    recall = len(common) / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def generate_answer(question: str, context: str, client, model: str = "gpt-4o-mini") -> str:
    """Generate a short answer using the configured LLM."""
    prompt = ANSWER_PROMPT.format(context=context, question=question)
    max_tokens = 150 if _is_gpt5_chat_model(model) else 100
    return _api_call_with_retry(
        client, [{"role": "user", "content": prompt}],
        max_tokens=max_tokens, model=model,
    )


def judge_reply(
    question: str, gold_answer: str, generated_answer: str,
    client, model: str = "gpt-4o-mini",
) -> tuple[str | None, str]:
    """The judge's label (None when its reply gives no one label) and the reply itself."""
    prompt = JUDGE_PROMPT.format(
        question=question,
        gold_answer=str(gold_answer),
        generated_answer=generated_answer,
    )
    text = _api_call_with_retry(
        client, [{"role": "user", "content": prompt}],
        max_tokens=100, model=model,
    )
    return read_label(text), text


def _is_negative_evidence_question(question: str, gold_answer: str) -> bool:
    """Return True when a question explicitly tests absence/negative evidence."""
    text = f"{question}\n{gold_answer}"
    return bool(_NEGATIVE_EVIDENCE_RE.search(text))


def _apply_recall_gate(
    *,
    j_score: int,
    recall_at_k: float | None,
    question: str,
    gold_answer: str,
) -> int:
    """Cap judged wins that were produced with zero retrieved evidence.

    ``None`` means that the evidence could not be looked for; the judge's mark stands.

    Exception: questions that explicitly test negative evidence ("never",
    "not implemented", etc.) are allowed to pass without retrieved support.
    """
    if j_score != 1:
        return j_score
    if recall_at_k is None or recall_at_k > 0.0:
        return j_score
    if _is_negative_evidence_question(question, gold_answer):
        return j_score
    return 0


# ---------------------------------------------------------------------------
# Retrieval recall (evidence-based)
# ---------------------------------------------------------------------------

_ALIGN_TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/-]+")


def _normalize_alignment_token(token: str) -> str:
    token = token.lower().strip(".,:;!?()[]{}\"'`")
    if token.isalpha() and token.endswith("s") and len(token) > 4 and not token.endswith("ss"):
        token = token[:-1]
    return token


def _alignment_tokens(text: str) -> set[str]:
    """Extract lightweight lexical tokens for evidence/chunk alignment."""
    return {
        norm
        for tok in _ALIGN_TOKEN_RE.findall(text)
        if (norm := _normalize_alignment_token(tok)) and len(norm) >= 4
    }


def _alignment_score(reference_text: str, chunk_text: str) -> float:
    """Return a simple overlap score between evidence text and chunk text."""
    ref = _alignment_tokens(reference_text)
    if not ref:
        return 0.0
    chunk = _alignment_tokens(chunk_text)
    if not chunk:
        return 0.0
    return len(ref & chunk) / len(ref)


def _align_evidence_chunk_turn(
    evidence: dict,
    raw_turn_text: str,
    direct_turn_index: int | None,
    session_chunk_texts: dict[int, str],
) -> int | None:
    """Align raw evidence to the best matching parsed chunk in the same session.

    Some benchmark evidence points at raw JSONL lines that are compaction
    summaries or tool-result scaffolding, while retrieval surfaces a later
    assistant chunk that carries the same substantive evidence more clearly.
    Prefer the direct raw-line->chunk map when it remains a good lexical match,
    otherwise promote to a clearly better chunk in the same session.
    """
    if not session_chunk_texts:
        return direct_turn_index

    description = str(evidence.get("description", "")).strip()
    evidence_text = description or raw_turn_text.strip()
    if not evidence_text:
        return direct_turn_index

    direct_score = 0.0
    if direct_turn_index is not None:
        direct_score = _alignment_score(
            evidence_text, session_chunk_texts.get(direct_turn_index, "")
        )

    best_turn = direct_turn_index
    best_score = direct_score
    for turn_index, chunk_text in session_chunk_texts.items():
        score = _alignment_score(evidence_text, chunk_text)
        if score > best_score:
            best_turn = turn_index
            best_score = score

    # Only override the direct mapping when the alternative is clearly better.
    if best_turn != direct_turn_index and best_score >= 0.35 and best_score >= direct_score + 0.15:
        return best_turn
    return direct_turn_index


def look_for_evidence(
    retrieved_text: str,
    evidence: list[dict],
    session_texts: dict[str, list[str]],
    chunk_line_map: dict[str, dict[int, int]] | None = None,
    chunk_text_map: dict[str, dict[int, str]] | None = None,
    question: str = "",
    shared: set | None = None,
    said_map: dict[str, dict[int, str]] | None = None,
) -> list[dict]:
    """For each piece of evidence, how much of its turn stands in *retrieved_text*.

    A turn is looked for as recall stores it, as the better aligned turn of the same
    session, and as the raw transcript line; the best answer counts, and "none" goes before
    "elsewhere" and "short": the aligned turn is taken only when it fits the evidence clearly
    better, so its absence counts though the direct turn cannot tell. Where something is
    stored, the raw line can only show that the turn was seen: words that the build cut
    cannot come back, so their absence says nothing. ``raw_only`` is True when the raw
    line alone has the words, so what the build cut stays visible.
    *shared* holds the runs of words that stand in more than one turn of the project.
    *said_map* holds the words of each turn that recall can give back (see ``_said``); without
    it the text of *chunk_text_map* is looked for, which else only finds the aligned turn.
    """
    best = (WHOLE, PART, NONE, ELSEWHERE, SHORT)
    looks = []
    for ev in evidence:
        sid, tidx = ev.get("session_id", ""), ev.get("turn_index", -1)
        lines = session_texts.get(sid, [])
        raw = lines[tidx].strip() if 0 <= tidx < len(lines) else ""
        stored = (chunk_text_map or {}).get(sid, {})
        said = stored if said_map is None else said_map.get(sid, {})
        direct = (chunk_line_map or {}).get(sid, {}).get(tidx)
        aligned = _align_evidence_chunk_turn(ev, raw, direct, stored)

        def seen(text: str) -> str:
            return look(text, retrieved_text, shared=shared or (), question=question)

        kept = [seen(said.get(turn, "")) for turn in {direct, aligned} if stored.get(turn)]
        line = seen(raw)
        looks.append({
            "look": min(kept + [line] if line != NONE or not kept else kept, key=best.index),
            "raw_only": line in (WHOLE, PART) and not {WHOLE, PART} & set(kept),
        })
    return looks


def recall_of(looks: list[dict]) -> float | None:
    """The share of evidence turns seen whole or in part; None when no turn could tell."""
    told = [one["look"] for one in looks if one["look"] not in (SHORT, ELSEWHERE)]
    if not told:
        return None if looks else 0.0
    return sum(one in (WHOLE, PART) for one in told) / len(told)


def compute_retrieval_recall(*args, **kwargs) -> float | None:
    """The share of evidence turns whose words stand in the retrieved text."""
    return recall_of(look_for_evidence(*args, **kwargs))


def _evidence_counts(rows: list[dict], returns_transcript: bool = True) -> dict:
    """What stands beside the average: how the evidence was seen, and what could not be told."""
    if not returns_transcript:
        return {"measured": False, "why": "this system rewrites what it stores"}
    looks = [one for row in rows for one in row.get("evidence_looks") or ()]
    return {
        "measured": True,
        **{name: sum(one["look"] == name for one in looks) for name in (WHOLE, PART, NONE, SHORT, ELSEWHERE)},
        "raw_only": sum(one["raw_only"] for one in looks),
        "not_seen_notes_present": sum(
            row.get("retrieval_recall") == 0 and "--- [knowledge" in row.get("context", "") for row in rows),
        "right_but_not_seen": sum(
            row.get("raw_j_score") == 1 and row.get("retrieval_recall") == 0 for row in rows),
    }


def _said(chunk) -> str:
    """The words of a turn that recall can give back.

    Its search text ends in tool names, files and date words. Recall returns no date words, and the look
    leaves out the line of files, so with them a turn of two words would count as long, and as not seen.
    A long turn is stored in parts, and recall returns what the tools gave only with the first one; the
    test for a later part is the one that recall makes when it prints it.
    """
    tools = "" if chunk.user_text.startswith("(context:") else chunk.tool_content
    return "\n".join(part for part in (chunk.user_text, chunk.assistant_text, tools) if part)


def _build_chunk_maps(
    session_dir: Path,
) -> tuple[dict[str, dict[int, int]], dict[str, dict[int, str]], dict[str, dict[int, str]]]:
    """Build raw-line and parsed-chunk maps for retrieval-recall alignment.

    For each session, parses the transcript into chunks and builds a
    line-number → byte-offset map. Then for each raw line, finds which
    chunk's byte range contains it.

    Returns:
        Tuple of:
        - session_id -> {raw_line_number: chunk_turn_index}
        - session_id -> {chunk_turn_index: chunk_text}
        - session_id -> {chunk_turn_index: the words recall can give back}
    """
    from synapt.recall.core import parse_transcript

    line_map_result: dict[str, dict[int, int]] = {}
    chunk_text_result: dict[str, dict[int, str]] = {}
    said_result: dict[str, dict[int, str]] = {}
    for sp in sorted(session_dir.glob("*.jsonl")):
        sid = sp.stem
        chunks = parse_transcript(sp)
        if not chunks:
            continue

        chunk_text_result[sid] = {c.turn_index: c.text for c in chunks}
        said_result[sid] = {c.turn_index: _said(c) for c in chunks}

        # Build line → byte offset map
        line_map: dict[int, int] = {}
        offset = 0
        line_num = 0
        with open(sp, "rb") as f:
            for raw_line in f:
                line_map[line_num] = offset
                offset += len(raw_line)
                line_num += 1

        # Single-pass: iterate sorted lines against sorted chunks
        raw_to_chunk: dict[int, int] = {}
        sorted_chunks = sorted(chunks, key=lambda c: c.byte_offset)
        ci = 0
        for ln in range(line_num):
            byte_off = line_map[ln]
            # Advance chunk pointer past chunks that end before this line
            while ci < len(sorted_chunks) - 1:
                c = sorted_chunks[ci]
                if byte_off < c.byte_offset + c.byte_length:
                    break
                ci += 1
            c = sorted_chunks[ci]
            if c.byte_offset <= byte_off < c.byte_offset + c.byte_length:
                raw_to_chunk[ln] = c.turn_index

        line_map_result[sid] = raw_to_chunk

    return line_map_result, chunk_text_result, said_result


def load_session_texts(session_dir: Path) -> dict[str, list[str]]:
    """Load all session transcripts and return a map of session_id -> turn texts."""
    texts: dict[str, list[str]] = {}
    for sp in sorted(session_dir.glob("*.jsonl")):
        session_id = sp.stem
        turn_texts = []
        for line in open(sp, encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
                content = ""
                if isinstance(msg.get("message"), dict):
                    for block in msg["message"].get("content", []):
                        if isinstance(block, dict) and block.get("type") == "text":
                            content += block.get("text", "")
                        elif isinstance(block, dict) and block.get("type") == "tool_result":
                            tr = block.get("content", "")
                            if isinstance(tr, str):
                                content += tr
                            elif isinstance(tr, list):
                                for sub in tr:
                                    if isinstance(sub, dict) and sub.get("type") == "text":
                                        content += sub.get("text", "")
                                    elif isinstance(sub, str):
                                        content += sub
                        elif isinstance(block, str):
                            content += block
                turn_texts.append(content)
            except json.JSONDecodeError:
                turn_texts.append("")
        texts[session_id] = turn_texts
    return texts


# ---------------------------------------------------------------------------
# Project discovery
# ---------------------------------------------------------------------------

def discover_projects(project_filter: str | None = None) -> list[Path]:
    """Find all project directories under data/."""
    projects = []
    data_dir = _get_data_dir()
    if not data_dir.exists():
        return projects
    for d in sorted(data_dir.iterdir()):
        if not d.is_dir():
            continue
        if not (d / "manifest.json").exists():
            continue
        if not (d / "questions.json").exists():
            continue
        if project_filter and d.name != project_filter:
            continue
        projects.append(d)
    return projects


# ---------------------------------------------------------------------------
# Repeat-run helpers
# ---------------------------------------------------------------------------

def _settings_of(sut, model: str, max_chunks: int, retrieval_only: bool) -> dict:
    """What decides a row's answer and marks, kept in the row so that a resumed run can compare it.

    An adapter keeps its settings in public attributes and its working state in private ones.
    """
    own = {name: value for name, value in vars(sut).items()
           if not name.startswith("_") and (value is None or isinstance(value, (str, int, float)))}
    return {"system": type(sut).__name__, **own, "max_chunks": max_chunks,
            "model": None if retrieval_only else model}


def _result_key(result: dict) -> str:
    """Stable checkpoint key across repeat runs and projects."""
    run = int(result.get("run", 1) or 1)
    project = result.get("project", "")
    qid = result.get("id", "")
    return f"{run}:{project}:{qid}"


def _build_run_summary(
    *,
    run: int,
    project_ids: list[str],
    max_chunks: int,
    model: str,
    pipeline_mode: str,
    provenance: dict,
    retrieval_only: bool,
    category_scores: dict[int, list],
    category_f1: dict[int, list],
    category_recall: dict[int, list],
    total_retrieve_time: float,
    total_generate_time: float,
    total_judge_time: float,
    total_chunks: int,
    total_knowledge: int,
    question_count: int,
    enrich_model_name: str = "",
) -> dict:
    """Build one pass summary without mutating outer state."""
    summary: dict = {
        "benchmark": "codememo",
        "run": run,
        "projects": project_ids,
        "questions_evaluated": question_count,
        "max_chunks": max_chunks,
        "index_chunks": total_chunks,
        "model": model,
        "enrichment_model": enrich_model_name or "none",
        "pipeline_mode": pipeline_mode,
        "provenance": provenance,
    }
    if total_knowledge:
        summary["knowledge_nodes"] = total_knowledge
    if question_count:
        summary["avg_retrieve_ms"] = round(total_retrieve_time / question_count * 1000, 1)

    for cat in sorted(ALL_CATEGORIES):
        if category_recall[cat]:
            told = [share for share in category_recall[cat] if share is not None]
            if told:
                summary[f"recall@{max_chunks}_{CATEGORY_NAMES[cat]}"] = round(sum(told) / len(told) * 100, 2)
            summary[f"n_{CATEGORY_NAMES[cat]}"] = len(category_recall[cat])

    if not retrieval_only and category_scores:
        if question_count:
            summary["avg_generate_ms"] = round(total_generate_time / question_count * 1000, 1)
            summary["avg_judge_ms"] = round(total_judge_time / question_count * 1000, 1)

        for cat in sorted(ALL_CATEGORIES):
            if category_scores[cat]:
                j = sum(category_scores[cat]) / len(category_scores[cat]) * 100
                summary[f"j_score_{CATEGORY_NAMES[cat]}"] = round(j, 2)

        all_j = [s for scores in category_scores.values() for s in scores]
        summary["j_score_overall"] = round(sum(all_j) / len(all_j) * 100, 2) if all_j else 0

        for cat in sorted(ALL_CATEGORIES):
            if category_f1[cat]:
                avg_f1 = sum(category_f1[cat]) / len(category_f1[cat]) * 100
                summary[f"f1_{CATEGORY_NAMES[cat]}"] = round(avg_f1, 2)

        all_f1 = [f for scores in category_f1.values() for f in scores]
        summary["f1_overall"] = round(sum(all_f1) / len(all_f1) * 100, 2) if all_f1 else 0

    return summary


# ---------------------------------------------------------------------------
# Main evaluation loop
# ---------------------------------------------------------------------------

def run_evaluation(
    project_dirs: list[Path],
    sut: SystemUnderTest,
    retrieval_only: bool = False,
    max_chunks: int = 20,
    output_path: Path | None = None,
    model: str = "gpt-4o-mini",
    repeat_runs: int = 1,
    reset_working_memory_between_runs: bool = False,
) -> dict:
    """Run the CodeMemo evaluation across one or more projects.

    Args:
        project_dirs: List of project directories to evaluate.
        sut: SystemUnderTest implementation.
        retrieval_only: Skip answer generation and judging.
        max_chunks: Chunks to retrieve per question.
        output_path: Directory for results JSON.
        model: OpenAI model for answer generation and judging.

    Returns:
        Summary dict with per-category and overall scores.
    """
    client = None
    if not retrieval_only:
        try:
            if _is_anthropic_model(model):
                from anthropic import Anthropic
                client = Anthropic()
            else:
                from openai import OpenAI
                client = OpenAI()
        except Exception as e:
            print(f"API client failed: {e}")
            print("Falling back to retrieval-only mode.")
            retrieval_only = True

    # Provenance + audit
    provenance = _get_provenance()
    pipeline_mode = sut.mode if isinstance(sut, SynaptSUT) else "external"
    audit_ts = _audit_start(pipeline_mode, model, provenance)

    all_results: list[dict] = []

    # Resume from checkpoint if available
    made_with = _settings_of(sut, model, max_chunks, retrieval_only)
    checkpoint_dir = output_path if output_path else Path("evaluation/codememo/results")
    checkpoint_path = checkpoint_dir / "codememo_checkpoint.json"
    completed: dict[str, dict] = {}
    if checkpoint_path.exists():
        with open(checkpoint_path) as f:
            checkpoint_data = json.load(f)
        all_results = checkpoint_data
        if any(r.get("made_with") != made_with for r in all_results):
            raise SystemExit(
                f"{checkpoint_path} holds rows made with other settings than this run's. "
                "Move it away, or choose another output folder, and start again."
            )
        completed = {_result_key(r): r for r in all_results}
        print(f"  Resumed from checkpoint: {len(completed)} completed question-runs")

    project_infos: list[dict] = []
    total_chunks = 0
    total_knowledge = 0

    for project_dir in project_dirs:
        project_id = project_dir.name
        print(f"\n{'='*60}")
        print(f"Project: {project_id}")
        print(f"{'='*60}")

        # Load manifest
        with open(project_dir / "manifest.json") as f:
            manifest = json.load(f)
        print(f"  {manifest.get('description', '')}")
        print(f"  Tech: {', '.join(manifest.get('tech_stack', []))}")

        # Load questions
        with open(project_dir / "questions.json") as f:
            questions = json.load(f)
        print(f"  Questions: {len(questions)}")

        # Find session files
        session_dir = project_dir / "sessions"
        session_paths = sorted(session_dir.glob("*.jsonl"))
        if not session_paths:
            print(f"  WARNING: No session transcripts found in {session_dir}")
            print(f"  Skipping project (transcripts not yet generated)")
            continue

        # Load session texts for retrieval recall
        session_texts = load_session_texts(session_dir)

        # Build chunk maps for precise retrieval recall
        chunk_line_map, chunk_text_map, said_map = _build_chunk_maps(session_dir)

        # Ingest sessions into SUT
        print(f"  Ingesting {len(session_paths)} sessions...")
        t0 = time.time()
        sut.ingest(session_paths)
        ingest_time = time.time() - t0
        stats = sut.stats() if hasattr(sut, "stats") else {}
        chunk_count = stats.get("chunk_count", 0)
        kn_count = stats.get("knowledge_count", 0)
        total_chunks += chunk_count
        total_knowledge += kn_count
        kn_msg = f", {kn_count} knowledge nodes" if kn_count else ""
        print(f"  Indexed: {chunk_count} chunks{kn_msg} in {ingest_time:.1f}s")

        project_infos.append({
            "project_id": project_id,
            "questions": questions,
            "session_texts": session_texts,
            "chunk_line_map": chunk_line_map,
            "chunk_text_map": chunk_text_map,
            "said_map": said_map,
            "shared": shared_runs(t for turns in said_map.values() for t in turns.values()),
        })

    # ---------------------------------------------------------------------------
    # Aggregate scores
    # ---------------------------------------------------------------------------
    run_summaries: list[dict] = []
    asked: list[dict] = []  # the rows of this start's questions; the checkpoint can hold other projects too
    total_questions_all = 0
    # Said by the adapter, before a run: False for a system that rewrites what it stores.
    returns_transcript = getattr(sut, "returns_transcript", True)

    # Resolve enrichment model for provenance
    enrich_model_name = ""
    if isinstance(sut, SynaptSUT):
        enrich_model_name = sut.enrich_model
        if not enrich_model_name and sut.mode == "full-pipeline":
            try:
                from synapt.recall._model_router import DEFAULT_DECODER_MODEL
                enrich_model_name = DEFAULT_DECODER_MODEL
            except ImportError:
                enrich_model_name = "(default — unknown)"

    for run in range(1, max(1, repeat_runs) + 1):
        if run > 1 and reset_working_memory_between_runs and hasattr(sut, "reset_working_memory"):
            sut.reset_working_memory()

        category_scores: dict[int, list] = defaultdict(list)
        category_f1: dict[int, list] = defaultdict(list)
        category_recall: dict[int, list] = defaultdict(list)
        total_retrieve_time = 0.0
        total_generate_time = 0.0
        total_judge_time = 0.0
        total_questions = 0

        print(f"\n{'-'*60}")
        print(f"Run {run}/{max(1, repeat_runs)}")
        print(f"{'-'*60}")

        for info in project_infos:
            project_id = info["project_id"]
            questions = info["questions"]
            session_texts = info["session_texts"]
            chunk_line_map = info["chunk_line_map"]
            chunk_text_map = info["chunk_text_map"]

            for i, qa in enumerate(questions):
                qid = qa["id"]
                question = qa["question"]
                gold = str(qa.get("answer_short", qa["answer"]))
                category = qa["category"]
                evidence = qa.get("evidence", [])

                if category not in ALL_CATEGORIES:
                    continue

                key = f"{run}:{project_id}:{qid}"
                if key in completed:
                    # An earlier start answered it: it counts in the averages like the rest.
                    row = completed[key]
                    asked.append(row)
                    category_recall[category].append(row["retrieval_recall"])
                    total_retrieve_time += row["retrieve_time_ms"] / 1000
                    if not retrieval_only:
                        category_scores[category].append(row["j_score"])
                        category_f1[category].append(row["f1"])
                        total_generate_time += row["generate_time_ms"] / 1000
                        total_judge_time += row["judge_time_ms"] / 1000
                    total_questions += 1
                    total_questions_all += 1
                    continue

                t0 = time.time()
                context = sut.query(question, max_chunks=max_chunks)
                retrieve_time = time.time() - t0
                total_retrieve_time += retrieve_time

                looks = look_for_evidence(
                    context,
                    evidence,
                    session_texts,
                    chunk_line_map=chunk_line_map,
                    chunk_text_map=chunk_text_map,
                    question=question,
                    shared=info["shared"],
                    said_map=info["said_map"],
                ) if returns_transcript else None
                recall_at_k = recall_of(looks) if returns_transcript else None
                category_recall[category].append(recall_at_k)

                result_entry = {
                    "run": run,
                    "project": project_id,
                    "id": qid,
                    "question": question,
                    "gold_answer": gold,
                    "category": category,
                    "category_name": CATEGORY_NAMES.get(category, "?"),
                    "context": context,
                    "context_length": len(context),
                    "retrieve_time_ms": round(retrieve_time * 1000, 1),
                    "retrieval_recall": recall_at_k,
                    "evidence_looks": looks,
                    "made_with": made_with,
                }

                if not retrieval_only and client:
                    t0 = time.time()
                    generated = generate_answer(question, context, client, model=model)
                    generate_time = time.time() - t0
                    total_generate_time += generate_time

                    f1 = token_f1(generated, gold)
                    category_f1[category].append(f1)

                    t0 = time.time()
                    label, judge_text = judge_reply(question, gold, generated, client, model=model)
                    raw_j_score = int(label == "CORRECT")
                    judge_time = time.time() - t0
                    total_judge_time += judge_time

                    j_score = _apply_recall_gate(
                        j_score=raw_j_score,
                        recall_at_k=recall_at_k,
                        question=question,
                        gold_answer=gold,
                    )
                    category_scores[category].append(j_score)
                    result_entry.update({
                        "generated_answer": generated,
                        "j_score": j_score,
                        "raw_j_score": raw_j_score,
                        "judge_label": label,
                        "judge_reply": judge_text,
                        "f1": f1,
                        "generate_time_ms": round(generate_time * 1000, 1),
                        "judge_time_ms": round(judge_time * 1000, 1),
                    })

                all_results.append(result_entry)
                asked.append(result_entry)
                completed[key] = result_entry
                total_questions += 1
                total_questions_all += 1

                if (i + 1) % 10 == 0 or i == len(questions) - 1:
                    elapsed = total_retrieve_time + total_generate_time + total_judge_time
                    if not retrieval_only and category_scores:
                        all_j = [s for scores in category_scores.values() for s in scores]
                        running_j = sum(all_j) / len(all_j) * 100 if all_j else 0
                        print(
                            f"  Run {run} [{i+1}/{len(questions)}] "
                            f"J={running_j:.1f}% ({elapsed:.0f}s elapsed)"
                        )
                    else:
                        print(
                            f"  Run {run} [{i+1}/{len(questions)}] retrieval done "
                            f"({elapsed:.0f}s elapsed)"
                        )

                    checkpoint_dir.mkdir(parents=True, exist_ok=True)
                    with open(checkpoint_path, "w") as f:
                        json.dump(all_results, f)

        run_summaries.append(_build_run_summary(
            run=run,
            project_ids=[d.name for d in project_dirs],
            max_chunks=max_chunks,
            model=model,
            pipeline_mode=sut.mode if isinstance(sut, SynaptSUT) else "external",
            provenance=provenance,
            retrieval_only=retrieval_only,
            category_scores=category_scores,
            category_f1=category_f1,
            category_recall=category_recall,
            total_retrieve_time=total_retrieve_time,
            total_generate_time=total_generate_time,
            total_judge_time=total_judge_time,
            total_chunks=total_chunks,
            total_knowledge=total_knowledge,
            question_count=total_questions,
            enrich_model_name=enrich_model_name,
        ))
        run_summaries[-1]["evidence"] = _evidence_counts(
            [row for row in asked if row.get("run") == run], returns_transcript)

    summary = dict(run_summaries[-1]) if run_summaries else {
        "benchmark": "codememo",
        "projects": [d.name for d in project_dirs],
        "questions_evaluated": 0,
        "max_chunks": max_chunks,
        "model": model,
        "pipeline_mode": sut.mode if isinstance(sut, SynaptSUT) else "external",
        "provenance": provenance,
    }
    summary["repeat_runs"] = max(1, repeat_runs)
    summary["questions_per_run"] = run_summaries[-1]["questions_evaluated"] if run_summaries else 0
    summary["questions_evaluated_total"] = total_questions_all
    if run_summaries:
        summary["run_summaries"] = run_summaries
        if len(run_summaries) > 1:
            deltas: list[dict] = []
            for prev, curr in zip(run_summaries, run_summaries[1:]):
                delta = {"from_run": prev["run"], "to_run": curr["run"]}
                if "j_score_overall" in prev and "j_score_overall" in curr:
                    delta["j_score_overall_delta"] = round(
                        curr["j_score_overall"] - prev["j_score_overall"], 2
                    )
                deltas.append(delta)
            summary["run_deltas"] = deltas
    summary = _add_validity_metadata(summary)

    # Print summary
    if not retrieval_only:
        summary["judge_replies_unread"] = count_unread(asked)

    print("\n" + "=" * 60)
    print("CODEMEMO BENCHMARK RESULTS")
    print("=" * 60)
    for k, v in summary.items():
        print(f"  {k}: {v}")
    if summary.get("validity_notes"):
        print("  benchmark_validity:")
        for note in summary["validity_notes"]:
            print(f"    - {note}")
    print("=" * 60)

    # Save results
    if output_path is None:
        output_path = Path("evaluation/codememo/results")
    output_path.mkdir(parents=True, exist_ok=True)

    with open(output_path / "codememo_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    with open(output_path / "codememo_detailed.json", "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved to {output_path}/")

    _audit_finish(audit_ts, summary)

    return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="CodeMemo benchmark for coding-assistant memory systems")
    parser.add_argument(
        "--project", type=str, default=None,
        help="Evaluate a single project (directory name under data/)",
    )
    parser.add_argument(
        "--retrieval-only", action="store_true",
        help="Only measure retrieval quality (no API key needed)",
    )
    parser.add_argument(
        "--max-chunks", type=int, default=20,
        help="Number of chunks to retrieve per question (default: 20)",
    )
    parser.add_argument(
        "--output", type=Path, default=None,
        help="Output directory for results",
    )
    parser.add_argument(
        "--recalldb", action="store_true",
        help="Use RecallDB + FTS5 + embeddings (fast, no MLX enrichment)",
    )
    parser.add_argument(
        "--full-pipeline", action="store_true",
        help="Use full pipeline: RecallDB + enrich + consolidate + knowledge graph",
    )
    parser.add_argument(
        "--enrich-model", type=str, default="",
        help="MLX model for enrichment/consolidation",
    )
    parser.add_argument(
        "--max-knowledge", type=int, default=None,
        help="Maximum knowledge blocks per query",
    )
    parser.add_argument(
        "--knowledge-boost", type=float, default=None,
        help="Override knowledge node boost factor",
    )
    # Load default judge model from eval_config.json if available
    _eval_config_model = "gpt-4o-mini"
    _eval_config_path = Path(__file__).parent.parent / "eval_config.json"
    if _eval_config_path.exists():
        try:
            _eval_config_model = json.loads(_eval_config_path.read_text()).get(
                "codememo", {}
            ).get("judge_model", _eval_config_model)
        except Exception:
            pass
    parser.add_argument(
        "--model", type=str, default=_eval_config_model,
        help=f"OpenAI model for answer generation and judging (default: {_eval_config_model} from eval_config.json)",
    )
    parser.add_argument(
        "--work-dir", type=str, default="",
        help="Persistent work directory for index/enrichment data. "
             "If set, reused across runs (GPU enrich, then CPU eval).",
    )
    parser.add_argument(
        "--use-enriched", type=str, default="", metavar="DIR",
        help="With --full-pipeline: take the finished notes of an earlier --work-dir run. "
             "Enriches nothing and writes nothing in that folder.",
    )
    parser.add_argument(
        "--repeat-runs", type=int, default=1,
        help="Run the same question set multiple times against the same ingested DB. "
             "Useful for measuring persistent access-frequency effects.",
    )
    parser.add_argument(
        "--reset-working-memory-between-runs", action="store_true",
        help="Clear only session-scoped working memory between repeat passes while "
             "keeping persistent access-frequency boosts intact.",
    )
    args = parser.parse_args()

    # Discover projects
    project_dirs = discover_projects(args.project)
    if not project_dirs:
        print(f"No projects found in {_get_data_dir()}")
        if args.project:
            print(f"  (filtered for: {args.project})")
        sys.exit(1)

    print(f"Found {len(project_dirs)} project(s): "
          f"{', '.join(d.name for d in project_dirs)}")

    if args.use_enriched:
        if not args.full_pipeline or args.work_dir:
            parser.error("--use-enriched goes with --full-pipeline and without --work-dir")
        require_finished(args.use_enriched, args.enrich_model, [d.name for d in project_dirs])
    makes_notes = args.full_pipeline and args.work_dir
    if makes_notes:
        remove_mark(args.work_dir)

    # Set up SUT
    if args.full_pipeline:
        mode = "full-pipeline"
    elif args.recalldb:
        mode = "recalldb"
    else:
        mode = "baseline"

    sut = SynaptSUT(
        mode=mode,
        enrich_model=args.enrich_model,
        max_knowledge=args.max_knowledge,
        knowledge_boost=args.knowledge_boost,
        work_dir=args.work_dir,
        enriched_from=args.use_enriched,
    )

    try:
        run_evaluation(
            project_dirs=project_dirs,
            sut=sut,
            retrieval_only=args.retrieval_only,
            max_chunks=args.max_chunks,
            output_path=args.output,
            model=args.model,
            repeat_runs=args.repeat_runs,
            reset_working_memory_between_runs=args.reset_working_memory_between_runs,
        )
        if makes_notes:
            write_mark(args.work_dir, sut._recall_dirs, args.enrich_model)
    except Exception as e:
        # Audit failure — find the most recent RUNNING entry's timestamp
        _audit_log({
            "type": "eval", "eval_type": "codememo",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "outcome": "FAILED",
            "error": str(e)[:200],
        })
        raise
    finally:
        sut.close()


if __name__ == "__main__":
    main()

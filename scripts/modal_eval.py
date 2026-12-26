"""Run CodeMemo and LOCOMO ablations on Modal — fire and forget.

Usage:
    # Run all ablations
    modal run scripts/modal_eval.py

    # Run a single config
    modal run scripts/modal_eval.py --config cm_full

    # Run all LOCOMO configs
    modal run scripts/modal_eval.py --config lm_

    # Run full-pipeline with GPU enrichment
    modal run scripts/modal_eval.py --config full_pipeline

    # Check results
    modal volume get synapt-eval-vol results/ablation_results.json /tmp/results.json
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import modal

# ---------------------------------------------------------------------------
# Modal setup
# ---------------------------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parent.parent
# Path to a locally-checked-out premium extension package, if present (private,
# not part of this public repo). Override via SYNAPT_PREMIUM_LOCAL_DIR if your
# checkout uses a different directory name.
_PREMIUM_LOCAL_DIR = os.environ.get("SYNAPT_PREMIUM_LOCAL_DIR", "premium")
PRIVATE_REPO = REPO_ROOT.parent / _PREMIUM_LOCAL_DIR
LOCOMO_DATASET = PRIVATE_REPO / "evaluation" / "dataset" / "locomo10.json"

app = modal.App("synapt-eval")

volume = modal.Volume.from_name("synapt-eval-vol", create_if_missing=True)

# CPU image — search + judge via OpenAI API
image = (
    modal.Image.debian_slim(python_version="3.13")
    .add_local_dir(
        REPO_ROOT,
        remote_path="/root/synapt",
        copy=True,
        ignore=[".git", "__pycache__", "*.egg-info", ".claude/worktrees"],
    )
    .pip_install(
        "openai>=1.0",
        "huggingface_hub",
    )
    .run_commands("pip install -q /root/synapt")
)

# GPU image — vLLM + Ministral-8B for enrichment
gpu_image = (
    modal.Image.debian_slim(python_version="3.13")
    .add_local_dir(
        REPO_ROOT,
        remote_path="/root/synapt",
        copy=True,
        ignore=[".git", "__pycache__", "*.egg-info", ".claude/worktrees"],
    )
    .pip_install(
        "openai>=1.0",
        "huggingface_hub",
        "vllm",
    )
    .run_commands("pip install -q /root/synapt")
)

# Bundle LOCOMO dataset if available (lives in private repo)
if LOCOMO_DATASET.exists():
    image = image.add_local_file(
        LOCOMO_DATASET,
        remote_path="/root/synapt/evaluation/dataset/locomo10.json",
        copy=True,
    )
    gpu_image = gpu_image.add_local_file(
        LOCOMO_DATASET,
        remote_path="/root/synapt/evaluation/dataset/locomo10.json",
        copy=True,
    )

RESULTS_DIR = "/results"
CODE_DIR = "/root/synapt"
LOCOMO_DATA = Path(CODE_DIR) / "evaluation" / "dataset" / "locomo10.json"
ENRICH_MODEL = "mistralai/Ministral-8B-Instruct-2410"

# ---------------------------------------------------------------------------
# Environment configs (subtractive ablations)
# ---------------------------------------------------------------------------

FULL = {
    "SYNAPT_SUBCHUNK_MIN_TEXT": "1200",
    "SYNAPT_CROSS_LINK_MAX_EXPAND": "3",
    "SYNAPT_MAX_PER_SESSION": "4",
    "SYNAPT_MAX_SUBCHUNKS_PER_SESSION": "2",
}


def minus(feature: str) -> dict:
    env = {**FULL}
    env[f"SYNAPT_DISABLE_{feature.upper()}"] = "1"
    return env


def _work_dir(name: str, enrich_model: str) -> Path:
    """Where the enriched notes of a config lie; another model or code version gets another folder."""
    code = os.environ.get("SYNAPT_CODE_REF") or "unknown"
    return Path(RESULTS_DIR) / name / "work" / re.sub(r"[^A-Za-z0-9._-]", "-", f"{enrich_model}-{code}")


SCORE = "j_score_overall"


def _judged_dir(name: str, enrich_model: str) -> Path:
    """Where the judged results of a two-step config lie, beside the notes they were made from."""
    return Path(RESULTS_DIR) / name / "judged" / _work_dir(name, enrich_model).name


def _finished_result(output_dir: Path, benchmark: str) -> dict | None:
    """The summary of a judged run in this folder, or None."""
    path = output_dir / f"{benchmark}_summary.json"
    if not path.exists():
        return None
    result = json.loads(path.read_text())
    return result if result.get("questions_evaluated", 0) > 0 and SCORE in result else None


def _code_on_path() -> None:
    """The benchmarks are not part of the installed package: their copy is at CODE_DIR."""
    if CODE_DIR not in sys.path:
        sys.path.insert(0, CODE_DIR)


def _judge_model(benchmark: str) -> str:
    """The judge named in eval_config.json for this benchmark."""
    _code_on_path()
    from evaluation.enriched_work import judge_named

    return judge_named(benchmark)


def _data_hash(benchmark: str) -> str:
    """A short hash of the data a benchmark reads: of its file, or of each file's name and hash in its folder."""
    if benchmark == "locomo":
        path = LOCOMO_DATA
    else:
        _code_on_path()
        from evaluation.codememo.eval import _get_data_dir
        path = _get_data_dir()
    if path.is_file():
        return hashlib.sha256(path.read_bytes()).hexdigest()[:12]
    files = [f"{p.relative_to(path).as_posix()} {hashlib.sha256(p.read_bytes()).hexdigest()}\n"
             for p in sorted(path.rglob("*")) if p.is_file()]
    return hashlib.sha256("".join(files).encode()).hexdigest()[:12] if files else "none"


def _run_child(cmd: list[str], on_line=lambda: None) -> int:
    """Run a benchmark and pass its output on. Errors share the stream: a pipe nobody reads fills up and stalls it."""
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=CODE_DIR)
    for line in proc.stdout:
        print(line, end="", flush=True)
        on_line()
    return proc.wait()


# (description, env_overrides, extra_args, benchmark, gpu)
CONFIGS = {
    # CodeMemo ablations
    "cm_full": ("Full (all features ON)", FULL, [], "codememo", False),
    "cm_-reranker": ("- reranker", minus("reranker"), [], "codememo", False),
    "cm_-intent": ("- intent classification", minus("intent"), [], "codememo", False),
    "cm_-dedup": ("- deduplication", minus("dedup"), [], "codememo", False),
    "cm_-boosts": ("- working memory boosts", minus("boosts"), [], "codememo", False),
    "cm_-clusters": ("- cluster summaries", minus("clusters"), [], "codememo", False),
    "cm_-content_profile": ("- content profile", minus("content_profile"), [], "codememo", False),
    "cm_-subchunks": ("- sub-chunk splitting", {**FULL, "SYNAPT_SUBCHUNK_MIN_TEXT": "999999999"}, [], "codememo", False),
    "cm_-links": ("- cross-session links", {**FULL, "SYNAPT_CROSS_LINK_MAX_EXPAND": "0"}, [], "codememo", False),
    "cm_full_pipeline": ("Full pipeline (+ enrich)", {**FULL, "SYNAPT_SUMMARY_BACKEND": "vllm"}, ["--full-pipeline", "--enrich-model", ENRICH_MODEL], "codememo", True),
    # LOCOMO ablations
    "lm_full": ("Full (all features ON)", FULL, [], "locomo", False),
    "lm_-reranker": ("- reranker", minus("reranker"), [], "locomo", False),
    "lm_-intent": ("- intent classification", minus("intent"), [], "locomo", False),
    "lm_-dedup": ("- deduplication", minus("dedup"), [], "locomo", False),
    "lm_-boosts": ("- working memory boosts", minus("boosts"), [], "locomo", False),
    "lm_-clusters": ("- cluster summaries", minus("clusters"), [], "locomo", False),
    "lm_-content_profile": ("- content profile", minus("content_profile"), [], "locomo", False),
    "lm_-subchunks": ("- sub-chunk splitting", {**FULL, "SYNAPT_SUBCHUNK_MIN_TEXT": "999999999"}, [], "locomo", False),
    "lm_-links": ("- cross-session links", {**FULL, "SYNAPT_CROSS_LINK_MAX_EXPAND": "0"}, [], "locomo", False),
    "lm_full_pipeline": ("Full pipeline (+ enrich)", {**FULL, "SYNAPT_SUMMARY_BACKEND": "vllm"}, ["--full-pipeline", "--enrich-model", ENRICH_MODEL], "locomo", True),
}


# ---------------------------------------------------------------------------
# GPU function — enrichment only (Ministral-8B via vLLM on A10G)
#
# Runs --retrieval-only --full-pipeline to ingest + enrich + build index
# without any OpenAI API calls. Saves work dir to volume so the CPU step
# can reuse the enriched index.
# ---------------------------------------------------------------------------

@app.function(
    image=gpu_image,
    secrets=[modal.Secret.from_name("openai-secret")],
    volumes={RESULTS_DIR: volume},
    timeout=3600 * 2,
    gpu="A10G",
    memory=32768,
)
def run_enrich(name: str, benchmark: str, env_overrides: dict,
               enrich_model: str, extra_args: list[str] | None = None) -> None:
    """Enrich on the GPU and keep the finished notes on the volume. Raises if they are not finished."""
    os.environ.update(env_overrides)
    volume.reload()
    _code_on_path()
    from evaluation.enriched_work import say_what_was_made, why_unusable

    work_dir = _work_dir(name, enrich_model)
    if not why_unusable(work_dir, enrich_model):
        print(f"SKIP enrichment for {name}: finished in {work_dir}")
        say_what_was_made(work_dir)
        return

    # Its results get a folder of their own, one for each model and code version: a summary beside the judged ones
    # reads as a finished run, and rows begun with another model stop this one.
    output_dir = Path(RESULTS_DIR) / name / "enrich" / work_dir.name
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"=== ENRICH {name} ({benchmark}) on GPU ===")
    print(f"Model: {enrich_model}")
    module = "evaluation.locomo_eval" if benchmark == "locomo" else "evaluation.codememo.eval"
    code = _run_child([
        sys.executable, "-m", module,
        "--full-pipeline", "--retrieval-only",
        "--enrich-model", enrich_model,
        "--work-dir", str(work_dir),
        "--output", str(output_dir),
    ])
    volume.commit()
    reason = f"exit code {code}" if code else why_unusable(work_dir, enrich_model)
    if reason:
        raise RuntimeError(f"Enrichment of {name} did not finish: {reason}")
    print(f"Enrichment saved to {work_dir}")
    say_what_was_made(work_dir)


# ---------------------------------------------------------------------------
# CPU function — eval (retrieve + generate + judge via OpenAI API)
# ---------------------------------------------------------------------------

@app.function(
    image=image,
    secrets=[modal.Secret.from_name("openai-secret")],
    volumes={RESULTS_DIR: volume},
    timeout=3600 * 8,  # 8 hours — rate limits make it slow
    cpu=1,
    memory=2048,
)
def run_ablation(
    name: str, desc: str, env_overrides: dict,
    extra_args: list[str] | None = None, benchmark: str = "codememo",
    use_work_dir: bool = False,
) -> dict:
    """Run a single ablation config (CodeMemo or LOCOMO)."""
    os.environ.update(env_overrides)
    volume.reload()

    if use_work_dir:
        output_dir = _judged_dir(name, ENRICH_MODEL)
    else:
        # Another judge, code version or data gets a folder of its own: a summary found there was made by this one
        output_dir = _judged_dir(name, f"{_judge_model(benchmark)}-data-{_data_hash(benchmark)}")
        old = _finished_result(Path(RESULTS_DIR) / name, benchmark)
        if old:
            print(f"OLD LAYOUT kept, not reused: {Path(RESULTS_DIR) / name / f'{benchmark}_summary.json'} "
                  f"(J={old[SCORE]})")
    output_dir.mkdir(parents=True, exist_ok=True)

    if benchmark == "locomo":
        module = "evaluation.locomo_eval"
    else:
        module = "evaluation.codememo.eval"

    summary_path = output_dir / f"{benchmark}_summary.json"
    finished = _finished_result(output_dir, benchmark)
    if finished:
        print(f"SKIP {name}: already complete, J={finished[SCORE]}%")
        volume.commit()
        return finished

    print(f"=== {name}: {desc} ({benchmark}) ===")
    print(f"Env: {json.dumps(env_overrides, indent=2)}")

    cmd = [sys.executable, "-m", module, "--recalldb", "--output", str(output_dir)]
    cmd += extra_args or []
    if use_work_dir:
        # The notes of the GPU step: read, never written, never made again here
        cmd += ["--use-enriched", str(_work_dir(name, ENRICH_MODEL))]

    checkpoint_path = output_dir / f"{benchmark}_checkpoint.json"
    last_size = checkpoint_path.stat().st_size if checkpoint_path.exists() else 0

    def keep_checkpoint() -> None:
        nonlocal last_size
        cur_size = checkpoint_path.stat().st_size if checkpoint_path.exists() else last_size
        if cur_size != last_size:
            last_size = cur_size
            volume.commit()

    code = _run_child(cmd, keep_checkpoint)
    volume.commit()
    if code or not summary_path.exists():
        return {"error": f"exit code {code}, summary {'there' if summary_path.exists() else 'missing'}"}
    return json.loads(summary_path.read_text())


@app.function(
    image=image,
    secrets=[modal.Secret.from_name("openai-secret")],
    timeout=600,
    cpu=1,
    memory=1024,
)
def check_judge(benchmark: str) -> None:
    """One small call to the judge before a GPU is paid for. Raises if it does not answer."""
    model = _judge_model(benchmark)
    if _run_child([sys.executable, "-m", "evaluation.enriched_work", "--check-judge", model]):
        raise RuntimeError(f"The judge {model} does not answer; nothing was enriched")


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

@app.function(
    image=image,
    secrets=[modal.Secret.from_name("openai-secret")],
    volumes={RESULTS_DIR: volume},
    timeout=3600 * 24,
    cpu=1,
    memory=512,
)
def run_all(config_filter: str | None = None, code_ref: str = ""):
    """Run ablation configs serially, dispatching to CPU or GPU as needed."""
    t_start = time.time()
    if code_ref:
        os.environ["SYNAPT_CODE_REF"] = code_ref

    configs_to_run = CONFIGS
    if config_filter:
        filters = [f.strip() for f in config_filter.split(",")]
        configs_to_run = {
            k: v for k, v in CONFIGS.items()
            if any(f in k for f in filters)
        }

    results = {}
    for name, (desc, env, extra, bench, needs_gpu) in configs_to_run.items():
        print(f"\n{'='*60}")
        print(f"Launching: {name} — {desc} {'[GPU→CPU]' if needs_gpu else '[CPU]'}")
        print(f"{'='*60}")

        # Inject code_ref into env overrides for provenance
        run_env = {**env}
        if code_ref:
            run_env["SYNAPT_CODE_REF"] = code_ref

        finished = None
        if needs_gpu:
            volume.reload()
            finished = _finished_result(_judged_dir(name, ENRICH_MODEL), bench)
        if finished:  # by this model and code version: nothing is paid again
            print(f"  SKIP: already complete in {_judged_dir(name, ENRICH_MODEL)}")
            result = finished
        elif needs_gpu:
            check_judge.remote(bench)
            # Step 1: GPU enrichment (minutes, no OpenAI calls)
            print(f"  Step 1: GPU enrichment ({ENRICH_MODEL})")
            run_enrich.remote(name, bench, run_env, ENRICH_MODEL, extra)
            print(f"  Step 1: done — enrichment cached on volume")
            # Step 2: CPU eval reusing enriched work dir (hours, OpenAI calls only)
            result = run_ablation.remote(name, desc, run_env, extra, bench, use_work_dir=True)
        else:
            result = run_ablation.remote(name, desc, run_env, extra, bench)
        results[name] = result

        j = result.get("j_score_overall", "?")
        n = result.get("questions_evaluated", "?")
        print(f">> {name}: J={j}% (n={n})")

    # Save combined results
    elapsed = time.time() - t_start
    combined = {
        "elapsed_min": round(elapsed / 60, 1),
        "configs": {},
    }
    for name, (desc, *_) in configs_to_run.items():
        if name in results and "error" not in results[name]:
            combined["configs"][name] = {
                "description": desc,
                **results[name],
            }

    combined_path = Path(RESULTS_DIR) / "ablation_results.json"
    with open(combined_path, "w") as f:
        json.dump(combined, f, indent=2)
    volume.commit()

    print(f"\n\n{'='*70}")
    print(f"ABLATION RESULTS ({elapsed/60:.0f}min)")
    print(f"{'='*70}")
    print(f"{'Config':<25s} {'J-Score':>8s}  Description")
    print("-" * 70)
    for name, (desc, *_) in configs_to_run.items():
        if name in results and "j_score_overall" in results[name]:
            print(f"{name:<25s} {results[name]['j_score_overall']:>8}  {desc}")
        else:
            print(f"{name:<25s} {'FAILED':>8}  {desc}")

    print(f"\nSaved to {combined_path}")
    return combined


# ---------------------------------------------------------------------------
# Local entrypoint
# ---------------------------------------------------------------------------

@app.local_entrypoint()
def main(config: str = "", ref: str = ""):
    """Run ablations on Modal.

    Args:
        config: Optional filter — run only configs matching this string.
                Empty = run all.
        ref: Git commit SHA for provenance. Auto-detected if not set.
    """
    # Results are kept by code version, so a run must name a committed one: two different uncommitted
    # edits would share a folder, and the second would be given the score of the first.
    try:
        head = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=5, check=True,
        ).stdout.strip()
        changes = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "status", "--porcelain"],
            capture_output=True, text=True, timeout=5, check=True,
        ).stdout.strip()
    except Exception:
        head, changes = "", ""
    if not head or changes:
        raise SystemExit(f"Code version {'with uncommitted changes' if head else 'unknown'}: commit first, "
                         "so the scores name the code they were made with. Nothing was run.")
    ref = ref or head

    print(f"Code ref: {ref}")

    if config:
        print(f"Running configs matching: {config}")
        result = run_all.remote(config_filter=config, code_ref=ref)
    else:
        print("Running all ablation configs")
        result = run_all.remote(code_ref=ref)

    print(f"\nDone! Results on Modal volume 'synapt-eval-vol'")
    print(f"  modal volume get synapt-eval-vol results/ablation_results.json ./results.json")

"""Hand the notes one machine paid for to another: write a mark when they are finished, check it, copy them.

The search database is not handed over. It is built again from the notes, which needs no GPU.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

MARK = "finished.json"  # all parts of a run
PART_MARK = "part-finished.json"  # one part, for a benchmark that keeps finished parts when a run dies
SETTINGS = Path(__file__).parent / "eval_config.json"  # the one place every reader finds the judges


def judge_named(benchmark: str) -> str:
    """The judge the settings file names for this benchmark."""
    return json.loads(SETTINGS.read_text())[benchmark]["judge_model"]


def code_ref() -> str:
    return os.environ.get("SYNAPT_CODE_REF") or "unknown"


def count_notes(recall_dir: Path) -> dict[str, int]:
    """Sessions, how many of them were enriched, and knowledge notes under one project's recall folder."""
    def rows(path: Path) -> list[dict]:
        if not path.is_file():
            return []
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

    sessions = {row.get("session_id") for journal in recall_dir.glob("worktrees/*/journal.jsonl")
                for row in rows(journal) if row.get("enriched")}
    return {"sessions": len(sessions), "of": len(list(recall_dir.glob("worktrees/*/transcripts/*.jsonl"))),
            "notes": len({row.get("id") for row in rows(recall_dir / "knowledge.jsonl")})}


def say_what_was_made(work_dir: Path) -> None:
    """Print what each part got, so a person can stop a thin run before the judge is paid."""
    for name, found in json.loads((Path(work_dir) / MARK).read_text(encoding="utf-8"))["parts"].items():
        print(f"  {name}: {found['sessions']} of {found['of']} sessions enriched, {found['notes']} notes")


def _made_by(enrich_model: str) -> dict[str, str]:
    return {"enrich_model": enrich_model, "code_ref": code_ref()}


def clear_unfinished_part(part_dir: Path, enrich_model: str) -> None:
    """Remove a part that this model and code version did not finish: its files look like a whole one."""
    mark = Path(part_dir) / PART_MARK
    if mark.is_file() and json.loads(mark.read_text(encoding="utf-8")) == _made_by(enrich_model):
        return
    if Path(part_dir).exists():
        found = mark.read_text(encoding="utf-8").strip() if mark.is_file() else "none"
        print(f"Removed {part_dir}: not finished by {enrich_model} at {code_ref()} (its mark: {found})")
        shutil.rmtree(part_dir)


def mark_part(part_dir: Path, recall_dir: Path, enrich_model: str) -> None:
    """Say that one part is finished, unless it has no notes: then the next start must make it again."""
    found = count_notes(recall_dir)
    if found["sessions"] and found["notes"]:
        (Path(part_dir) / PART_MARK).write_text(json.dumps(_made_by(enrich_model)), encoding="utf-8")


def remove_mark(work_dir: Path) -> None:
    (Path(work_dir) / MARK).unlink(missing_ok=True)


def write_mark(work_dir: Path, recall_dirs: dict[str, Path], enrich_model: str) -> bool:
    """Say that the work is finished, as the last thing. Returns False, and writes nothing, if a part has no notes."""
    parts = {name: count_notes(path) for name, path in recall_dirs.items()}
    empty = [name for name, found in parts.items() if not (found["sessions"] and found["notes"])]
    if empty or not parts:
        print(f"  NOT FINISHED, no mark written. Without enriched sessions or notes: {', '.join(empty) or 'all'}")
        return False
    mark = Path(work_dir) / MARK
    half = mark.with_suffix(".part")
    half.write_text(json.dumps({**_made_by(enrich_model), "parts": parts}, indent=2), encoding="utf-8")
    os.replace(half, mark)
    return True


def why_unusable(work_dir: Path, enrich_model: str, parts=()) -> str:
    """Why the work in this folder cannot be used for this run, or '' if it can."""
    mark = Path(work_dir) / MARK
    if not mark.is_file():
        return f"{work_dir} holds no finished enrichment"
    found = json.loads(mark.read_text(encoding="utf-8"))
    for name, wanted in _made_by(enrich_model).items():
        if found.get(name) != wanted:
            return f"{work_dir} was enriched with {name} {found.get(name)!r}, this run has {wanted!r}"
    missing = [part for part in parts if part not in found["parts"]]
    return f"{work_dir} lacks {', '.join(missing)}" if missing else ""


def require_finished(work_dir: Path, enrich_model: str, parts=()) -> None:
    reason = why_unusable(work_dir, enrich_model, parts)
    if reason:
        raise SystemExit(f"{reason}. Nothing was asked of the judge.")


def copy_notes(recall_dir: Path, target: Path) -> None:
    """Copy one project's transcripts, journal and notes, without its search database."""
    shutil.copytree(recall_dir, target, ignore=shutil.ignore_patterns("index"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask the judge one small question; fail if it does not answer.")
    parser.add_argument("--check-judge", required=True, metavar="MODEL")
    model = parser.parse_args().check_judge
    from evaluation.codememo.eval import _api_call_with_retry, _is_anthropic_model
    try:
        if _is_anthropic_model(model):
            from anthropic import Anthropic as Client
        else:
            from openai import OpenAI as Client
        _api_call_with_retry(Client(), [{"role": "user", "content": "Reply with OK."}], retries=1, model=model)
    except Exception as error:
        sys.exit(f"The judge {model} does not answer: {error}")
    print(f"The judge {model} answers.")


if __name__ == "__main__":
    main()

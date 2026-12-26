"""Capture user corrections as benchmark data and knowledge updates.

When a user corrects a wrong answer, this module:
1. Logs the correction to `.synapt/recall/corrections.jsonl` for benchmark use
2. Triggers a knowledge contradiction to supersede the wrong information

See issue #347 for design.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path

from synapt.recall.core import project_data_dir

logger = logging.getLogger(__name__)


def _corrections_path(project: Path | None = None) -> Path:
    """Return the path to the corrections JSONL file."""
    data_dir = project_data_dir(project)
    return data_dir / "recall" / "corrections.jsonl"


def log_correction(
    question: str,
    wrong_answer: str,
    correct_answer: str,
    category: str = "",
    project: Path | None = None,
) -> Path:
    """Append a correction entry to the corrections log.

    Args:
        question: The question that was answered incorrectly.
        wrong_answer: The incorrect answer that was given.
        correct_answer: The correct answer from the user.
        category: Optional category (e.g., "convention", "factual", "temporal").
        project: Project root. Defaults to cwd.

    Returns:
        Path to the corrections file.
    """
    path = _corrections_path(project)
    path.parent.mkdir(parents=True, exist_ok=True)

    from synapt.recall.scrub import scrub_to_save

    (question, wrong_answer, correct_answer, category), _ = scrub_to_save(
        question, wrong_answer, correct_answer, category)
    entry = {
        "question": question,
        "wrong_answer": wrong_answer,
        "correct_answer": correct_answer,
        "category": category,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "source": "user_correction",
    }

    from synapt.recall._filelock import lock_exclusive, write_line
    with open(path, "a+", encoding="utf-8") as f:
        lock_exclusive(f)
        write_line(f, json.dumps(entry, ensure_ascii=False))

    logger.info("Logged correction: %s", question[:80])
    return path


def read_corrections(project: Path | None = None) -> list[dict]:
    """Read all corrections from the log file.

    Returns:
        List of correction entries, newest last.
    """
    path = _corrections_path(project)
    if not path.exists():
        return []
    return _read_corrections_file(path)[0]


def damaged_line_numbers(path: Path) -> list[int]:
    """The numbers of the lines of the corrections file at *path* that :func:`read_corrections` passes over."""
    return _read_corrections_file(path)[1]


def _read_corrections_file(path: Path) -> tuple[list[dict], list[int]]:
    entries, damaged = [], []
    with open(path, encoding="utf-8", errors="replace") as f:  # a line cut inside a letter fails as JSON below
        for number, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                entries.append(json.loads(line))
            except json.JSONDecodeError:
                damaged.append(number)
    return entries, damaged

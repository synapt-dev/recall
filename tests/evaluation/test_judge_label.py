"""What the judge's reply counts as, in both evaluations."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from evaluation import locomo_eval
from evaluation.codememo import eval as codememo_eval
from evaluation.judge_label import count_unread, read_label

ROOT = Path(__file__).resolve().parents[2]

REPLIES = [
    ('{"label": "CORRECT"}', "CORRECT"),
    ('{"label": "WRONG"}', "WRONG"),
    ('{"label": "correct"}', "CORRECT"),
    ('```json\n{"label": "WRONG"}\n```', "WRONG"),
    ('The date is not correct.\n{"label": "WRONG"}', "WRONG"),
    ("It names the same date.\n{'label': 'CORRECT'}", "CORRECT"),
    ("CORRECT", "CORRECT"),
    ("It gives the same version. CORRECT", "CORRECT"),
    ("The path is not the correct one. WRONG", "WRONG"),
    ("Not the correct date.\n\n**WRONG**", "WRONG"),
    ("INCORRECT", None),
    ("The version is INCORRECT", None),
    ("The answer is not CORRECT.", None),
    ("The answer isn't CORRECT", None),
    ("The answer is not **CORRECT**.", None),
    ('It is not "CORRECT"', None),
    ("It is not  CORRECT", None),
    ("not\tCORRECT", None),
    ("It can never be CORRECT", None),
    ("PARTIALLY CORRECT", None),
    ("WRONG. CORRECT", None),
    ("CORRECT\nWRONG", None),
    ("The answer is CORRECT", None),
    ("The answer is WRONG", None),
    ("It names the same date.\nCORRECT", "CORRECT"),
    ("Label: WRONG", "WRONG"),
    ("Same date. **CORRECT**.", "CORRECT"),
    ("It is the correct one, I think", None),
    ('{"label": "INCORRECT"}', None),
    ('{"label": null}', None),
    ('["CORRECT"]', None),
    ('{"label": "CORRECT"} or {"label": "WRONG"}', None),
    ('{"label": "CORRECT"}\nActually, WRONG.', None),
    ('{"label": "CORRECT"}\nCorrection: this is WRONG', None),
    ('{"label": "CORRECT"}\nIt names the same date.', "CORRECT"),
    ('{"label": "CORRECT"}\n**CORRECT**', "CORRECT"),
    ('It is not CORRECT.\n{"label": "WRONG"}', "WRONG"),
    ('{"label": "CORRECT", "reason": "nothing in it is WRONG"}', "CORRECT"),
    ('```json\n{"label": "WRONG", "reason": "it is not CORRECT"}\n```', "WRONG"),
    ('{"label": "CORRECT", "reason": "same date"}\nOn reflection, WRONG', None),
    ("", None),
    (None, None),
]


@pytest.mark.parametrize("reply, label", REPLIES)
def test_the_label_is_read_and_not_the_sentence_before_it(reply, label):
    assert read_label(reply) == label


@pytest.mark.parametrize("module", [codememo_eval, locomo_eval], ids=["codememo", "locomo"])
def test_a_judge_that_ends_with_wrong_is_not_counted_right(module, monkeypatch):
    reply = "It does not give the correct date. WRONG"
    monkeypatch.setattr(module, "_api_call_with_retry", lambda *a, **k: reply)
    assert module.judge_reply("q", "g", "a", client=None) == ("WRONG", reply)


def test_unread_replies_are_counted_and_said(capsys):
    rows = [
        {"judge_reply": "INCORRECT", "judge_label": None},
        {"judge_reply": "WRONG", "judge_label": "WRONG"},
        {"question": "a row that no judge saw"},
    ]
    assert count_unread(rows) == 1
    assert "1 judge replies" in capsys.readouterr().out
    assert count_unread(rows[1:]) == 0
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("script", ["evaluation/codememo/eval.py", "evaluation/locomo_eval.py"])
def test_the_scripts_still_start_by_path(script, tmp_path):
    done = subprocess.run(
        [sys.executable, str(ROOT / script), "--help"], cwd=tmp_path, capture_output=True, text=True, timeout=120,
        env={**os.environ, "PYTHONIOENCODING": "cp1252"},  # what Windows writes into a pipe
    )
    assert done.returncode == 0, done.stderr

"""The context for an agent is written as UTF-8, also where stdout has the code page of a Windows machine."""

import io
import json
import os
import subprocess
import sys

import pytest

from synapt.recall import cli

SESSION = "11111111-2222-4333-8444-555555555555"
SAID = "caf\u00e9 \u2192 \u6771\u4eac"  # of these, cp1252 holds the first word alone


@pytest.fixture
def project(tmp_path, monkeypatch):
    """A project with a journal entry, under a home of its own, and a stdout of code page 1252."""
    for name in list(os.environ):
        if name.startswith(("SYNAPT_", "GRIPSPACE", "CLAUDE", "CODEX", "GIT_")) or name == "AGENT_NAME":
            monkeypatch.delenv(name)
    for name in ("HOME", "USERPROFILE"):
        monkeypatch.setenv(name, str(tmp_path / "home"))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("PYTHONIOENCODING", "utf-8")
    monkeypatch.delenv("PYTHONUTF8", raising=False)
    project = tmp_path / "project"
    project.mkdir()
    subprocess.run(["git", "-C", str(project), "init", "-q"], check=True)
    recall(project, "journal", "--write", "--focus", SAID)
    monkeypatch.setenv("PYTHONIOENCODING", "cp1252")
    return project


def recall(project, *args):
    event = {"source": "startup", "session_id": SESSION, "cwd": str(project)}
    done = subprocess.run([sys.executable, "-m", "synapt.recall.cli", *args], cwd=project,
                          input=json.dumps(event).encode(), capture_output=True, timeout=60)
    assert done.returncode == 0, done.stderr.decode("utf-8", "replace")
    return done.stdout


@pytest.mark.parametrize("command", [("hook", "session-start"), ("startup",), ("startup", "--compact")], ids=" ".join)
def test_what_an_agent_reads_at_its_start_is_utf8(project, command):
    assert SAID in recall(project, *command).decode("utf-8")


def test_what_utf8_cannot_hold_is_replaced(monkeypatch):
    sent = io.BytesIO()
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(sent, encoding="cp1252"))
    cli._write_stdout_as_utf8()
    sys.stdout.write("half \ud83d \u2192")
    sys.stdout.flush()
    assert sent.getvalue().decode("utf-8") == "half ? \u2192"


def test_a_stdout_that_cannot_change_its_encoding_is_left_as_it_is(monkeypatch):
    monkeypatch.setattr(sys, "stdout", object())
    cli._write_stdout_as_utf8()

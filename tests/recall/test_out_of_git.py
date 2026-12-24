"""A store that recall makes by itself stays out of the user's git, also where setup never ran."""

import json
import os
import subprocess
import sys

import pytest

from synapt.checkpoint import write_periodic_checkpoint
from synapt.recall.core import project_slug

SESSION = "11111111-2222-4333-8444-555555555555"
LINE = {"type": "user", "uuid": "u1", "sessionId": SESSION, "timestamp": "2026-12-20T10:00:00Z",
        "message": {"role": "user", "content": "hello zebra"}}


@pytest.fixture
def project(tmp_path, monkeypatch):
    """A git repository with one Claude Code session, under a home of its own. Setup never ran in it."""
    for name in list(os.environ):
        if name.startswith(("SYNAPT_", "GRIPSPACE", "CLAUDE", "CODEX", "GIT_")) or name == "AGENT_NAME":
            monkeypatch.delenv(name)
    home, project = tmp_path / "home", tmp_path / "project"
    for name in ("HOME", "USERPROFILE"):
        monkeypatch.setenv(name, str(home))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    project.mkdir()
    git(project, "init", "-q")
    folder = home / ".claude" / "projects" / project_slug(project)
    folder.mkdir(parents=True)
    (folder / f"{SESSION}.jsonl").write_text(json.dumps(LINE) + "\n", encoding="utf-8")
    monkeypatch.chdir(project)
    return project


def git(project, *args):
    return subprocess.run(["git", "-C", str(project), *args], capture_output=True, text=True, check=True).stdout


def seen_by_git(project):
    return git(project, "status", "--porcelain", "-uall").splitlines()


def recall(project, *args):
    event = {"source": "startup", "session_id": SESSION, "cwd": str(project)}
    done = subprocess.run([sys.executable, "-m", "synapt.recall.cli", *args], cwd=project, input=json.dumps(event),
                          capture_output=True, encoding="utf-8", errors="replace", timeout=60)
    assert done.returncode == 0, done.stderr
    assert (project / ".synapt" / "recall").is_dir(), done.stderr  # it did make a store


@pytest.mark.parametrize("command", [
    ("hook", "session-start"), ("hook", "precompact"), ("checkpoint", "--event-json", "-"),
    ("catchup", "--no-build"), ("archive",), ("build",),
], ids=" ".join)
def test_a_store_made_without_setup_is_not_seen_by_git(project, command):
    recall(project, *command)
    if command[0] in ("catchup", "archive", "build"):
        assert list(project.glob(f".synapt/recall/worktrees/*/transcripts/{SESSION}.jsonl"))
    assert seen_by_git(project) == []


def test_a_build_of_a_codex_session_alone_is_not_seen_by_git(project, tmp_path):
    for claude in (tmp_path / "home").rglob("*.jsonl"):
        claude.unlink()
    folder = tmp_path / "home" / ".codex" / "sessions" / "2026" / "12" / "20"
    folder.mkdir(parents=True)
    text = {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hello zebra"}]}
    lines = [{"timestamp": "2026-12-20T10:00:00Z", "type": "session_meta", "payload": {"id": SESSION, "cwd": str(project)}},
             {"timestamp": "2026-12-20T10:00:01Z", "type": "response_item", "payload": text}]
    name = f"rollout-2026-12-20T10-00-00-{SESSION}.jsonl"
    (folder / name).write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")
    recall(project, "build")
    assert list(project.glob(f".synapt/recall/worktrees/*/transcripts/{name}"))
    assert seen_by_git(project) == []


def test_a_periodic_checkpoint_is_not_seen_by_git(project):
    path, _ = write_periodic_checkpoint({"session_id": SESSION, "cwd": str(project)})
    assert path.is_file()
    assert seen_by_git(project) == []


def test_what_else_is_in_the_folder_stays_visible(project):
    (project / ".synapt").mkdir()
    (project / ".synapt" / "team.toml").write_text("a = 1\n")
    git(project, "add", ".synapt/team.toml")
    git(project, "-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-qm", "team")
    recall(project, "archive")
    (project / ".synapt" / "team.toml").write_text("a = 2\n")
    (project / ".synapt" / "new.toml").write_text("b = 1\n")
    assert seen_by_git(project) == [" M .synapt/team.toml", "?? .synapt/new.toml"]


def test_what_an_import_keeps_beside_the_store_is_not_seen_by_git(project):
    recall(project, "archive")
    recall(project, "export", str(project.parent / "a.synapt-archive"))
    recall(project, "import", str(project.parent / "a.synapt-archive"), "--replace")
    assert [p for p in (project / ".synapt").iterdir() if p.name.startswith("recall.")]
    assert seen_by_git(project) == []


def test_an_older_store_without_an_ignore_file_gets_one_at_the_next_archive(project):
    recall(project, "archive")
    (project / ".synapt" / ".gitignore").unlink()
    assert seen_by_git(project)
    recall(project, "archive")
    assert seen_by_git(project) == []


def test_an_ignore_file_that_says_something_stays(project):
    (project / ".synapt").mkdir()
    (project / ".synapt" / ".gitignore").write_text("*.db\n")
    recall(project, "archive")
    assert (project / ".synapt" / ".gitignore").read_text() == "*.db\n"


def test_a_store_that_git_has_files_of_is_left_alone(project):
    notes = project / ".synapt" / "recall" / "reminders.json"
    notes.parent.mkdir(parents=True)
    notes.write_text("[]\n")
    git(project, "add", ".synapt/recall/reminders.json")
    recall(project, "archive")
    assert not (project / ".synapt" / ".gitignore").exists()
    assert any(line.startswith("??") for line in seen_by_git(project))

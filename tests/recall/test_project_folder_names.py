"""A project whose path holds a space, a dot or an underscore has its Claude Code sessions found."""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
from pathlib import PureWindowsPath

import pytest

from synapt.recall import claude_memory_source, cli, core, server


@pytest.fixture
def home(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    for name in ("HOME", "USERPROFILE"):
        monkeypatch.setenv(name, str(home))
    for name in ("CLAUDE_CONFIG_DIR", "SYNAPT_RECALL_ROOT", "GRIPSPACE_ROOT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex"))
    return home


def a_project(tmp_path, name="a b/my_app.x"):
    project = tmp_path / name
    project.mkdir(parents=True)
    return project


def session(home, folder, cwd, name="one", before=0):
    """One transcript in the Claude Code folder *folder*, started in *cwd* (None: it does not say)."""
    path = home / ".claude" / "projects" / folder / f"{name}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    turn = {"type": "user", "uuid": name, "sessionId": name, "timestamp": "2026-12-01T10:00:00Z",
            "message": {"role": "user", "content": "where is the blue kettle"}}
    lines = ["not json"] + ['["cwd"]'] * bool(before) + ['{"type":"progress"}'] * before + [json.dumps(turn | ({"cwd": str(cwd)} if cwd else {}))]
    lines.append(json.dumps({"type": "assistant", "uuid": f"{name}-a", "sessionId": name, "timestamp": "2026-12-01T10:00:05Z",
                             "message": {"role": "assistant", "content": [{"type": "text", "text": "on the top shelf"}]}}))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path.parent


def old_name(project):
    return str(project.resolve()).replace("\\", "/").replace(":", "/").replace("/", "-")


# The endings are written down from Claude Code's own rule, worked out apart from recall's code.
LONG = "/u/" + "x" * 197


@pytest.mark.skipif(os.name == "nt", reason="POSIX paths")
@pytest.mark.parametrize("path, name", [
    (LONG, "-u-" + "x" * 197),
    (LONG + "y", "-u-" + "x" * 197 + "-ncq96y"),
    (LONG + "/web", "-u-" + "x" * 197 + "-kwgsq4"),
    (LONG + "z", "-u-" + "x" * 197 + "-ncq96z"),
    (LONG[:-1] + "\U0001f989", "-u-" + "x" * 196 + "--nds650"),
    ("/Users/me/dev/my-app", "-Users-me-dev-my-app"),
    ("/Users/me/my app/web_ui.v2", "-Users-me-my-app-web-ui-v2"),
    ("/Users/me/.config/x", "-Users-me--config-x"),
    ("/u/caf\u00e9+(1)", "-u-caf---1-"),
    ("/u/\U0001f989", "-u---"),
])
def test_the_name_is_the_one_claude_code_gives(tmp_path, monkeypatch, path, name):
    monkeypatch.setattr(core.Path, "resolve", lambda self, strict=False: self)
    assert core.project_slug(core.Path(path)) == name


def test_the_name_of_a_windows_path(monkeypatch):
    class Here:
        @staticmethod
        def resolve():
            return PureWindowsPath(r"C:\Users\Ann Lee\my_app")

    assert core.project_slug(Here) == "C--Users-Ann-Lee-my-app"


def test_a_first_build_finds_the_sessions(home, tmp_path, monkeypatch, capsys):
    project = a_project(tmp_path)
    session(home, core.project_slug(project), project)
    monkeypatch.chdir(project)
    cli.cmd_setup(argparse.Namespace(no_embeddings=True, no_hook=False, global_scope=False, sync=None))
    assert "No transcripts found" not in capsys.readouterr().out
    db = sqlite3.connect(core.project_index_dir(project) / "recall.db")
    held = [text for (text,) in db.execute("SELECT user_text FROM chunks")]
    db.close()
    assert "where is the blue kettle" in held


def test_a_folder_with_the_earlier_name_is_still_found(home, tmp_path):
    project = a_project(tmp_path)
    earlier = session(home, old_name(project), project)
    assert core.project_transcript_dirs(project) == [earlier]
    new = session(home, core.project_slug(project), project)
    assert core.project_transcript_dirs(project) == [new, earlier]
    assert core.project_transcript_dir(project) == new


def test_the_folder_of_a_project_that_only_shares_the_name_is_left_out(home, tmp_path):
    project, other = a_project(tmp_path, "my_app"), a_project(tmp_path, "my-app")
    folder = session(home, core.project_slug(project), other, before=20)
    assert core.project_transcript_dirs(project) == [] and core.project_transcript_dir(project) is None
    assert core.project_transcript_dirs(other) == [folder]
    session(home, folder.name, project, "two")
    for either in (project, other):
        assert core.project_transcript_dirs(either) == [], "it holds sessions of both, so neither may take it"


def test_a_file_that_names_no_directory_does_not_bring_another_projects_sessions_in(home, tmp_path):
    ours, theirs = a_project(tmp_path, "my_app"), a_project(tmp_path, "my-app")
    folder = session(home, core.project_slug(ours), theirs)
    for name in ("a-silent", "z-silent"):  # read before it and after it
        session(home, folder.name, None, name=name)
    assert core.project_transcript_dirs(ours) == []
    assert core.project_transcript_dirs(theirs) == [folder]


def test_the_same_directory_in_another_case_is_the_project(home, tmp_path):
    project = a_project(tmp_path, "my_app")
    other_case = project.with_name("MY_APP")
    if not other_case.exists():
        pytest.skip("this disk tells the two apart")
    folder = session(home, core.project_slug(project), other_case)
    assert core.project_transcript_dirs(project) == [folder]


def test_the_memory_of_another_project_with_the_same_long_name_is_not_read(home, tmp_path):
    project = a_long_project(tmp_path)
    folder = session(home, core.project_slug(project), tmp_path / "elsewhere")
    (folder / "memory").mkdir()
    found = claude_memory_source._claude_memory_dir(project)
    assert not found.is_dir() and found != folder / "memory"


def test_a_folder_that_does_not_say_whose_it_is_is_taken(home, tmp_path):
    project = a_project(tmp_path)
    folder = session(home, core.project_slug(project), None)
    assert core.project_transcript_dirs(project) == [folder]


def test_two_repos_of_a_workspace_that_share_a_folder_are_read_once(home, tmp_path):
    grip = a_project(tmp_path, "grip")
    (grip / ".gitgrip").mkdir()
    (grip / ".gitgrip" / "griptrees.json").write_text('{"griptrees": {}}')
    for name in ("my_app", "my-app"):
        (grip / name / ".git").mkdir(parents=True)
    folder = session(home, core.project_slug(grip / "my_app"), grip / "my_app")
    session(home, folder.name, grip / "my-app", name="two")
    for name in ("my_app", "my-app"):
        assert core.project_transcript_dirs_any_root(grip / name) == [folder], "both repos take it"
    assert core.project_transcript_dirs(grip) == [folder]


def test_the_memory_files_of_the_project_are_found(home, tmp_path, monkeypatch):
    project = a_project(tmp_path)
    memory = home / ".claude" / "projects" / core.project_slug(project) / "memory"
    memory.mkdir(parents=True)
    (memory / "note.md").write_text("---\nname: kettle\ndescription: the kettle is blue\n---\nThe kettle is blue.\n")
    assert claude_memory_source._claude_memory_dir(project) == memory
    monkeypatch.chdir(project)
    assert "No Claude Code memory directory found" not in server.recall_sync_memory()


def a_long_project(tmp_path, last="one"):
    return a_project(tmp_path, "/".join(["deep" * 12] * 4 + [last]))


def test_the_sessions_of_a_project_with_a_very_long_path_are_found(home, tmp_path):
    project, near = a_long_project(tmp_path), a_long_project(tmp_path, "two")
    names = [core.project_slug(p) for p in (project, near)]
    assert names[0] != names[1] and names[0][:201] == names[1][:201]
    ours, theirs = (session(home, n, p) for n, p in zip(names, (project, near)))
    assert core.project_transcript_dirs(project) == [ours]
    assert core.project_transcript_dirs(near) == [theirs]


def test_a_long_name_with_another_ending_is_found_when_a_session_says_so(home, tmp_path):
    project = a_long_project(tmp_path)
    start = core.project_slug(project)[:201]
    ours = session(home, start + "0lder", project)
    session(home, start + "0ther", a_long_project(tmp_path, "two"))
    session(home, start + "s1lent", None)
    assert core.project_transcript_dirs(project) == [ours]


def test_a_path_too_long_for_one_file_name_is_no_error(home, tmp_path, monkeypatch):
    project = a_project(tmp_path, "/".join(["deep" * 12] * 6))
    monkeypatch.chdir(project)
    assert len(str(project)) > 255
    assert core.project_transcript_dirs(project) == []
    assert cli._check_legacy_index() is None

"""`synapt setup` builds the project index and gitignores .synapt/; anything outside the project needs its own flag.

A stranger ran `synapt setup` from PyPI and it, without asking, called the real `claude` program, wrote three hooks
into ~/.claude/settings.json (commands that name a bare `synapt`, which fails when Claude Code starts without the
venv on PATH) and copied a team workflow skill into ~/.codex. These rows pin the new default: nothing outside the
project, each edit behind a flag that says what it writes, hooks that call an absolute path, and a settings file that
is never overwritten when it cannot be merged into.
"""

from __future__ import annotations

import argparse
import json
import shlex
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from synapt.recall.cli import HookSettingsError, _install_global_hooks
from synapt.starting import on_path


def _fake_synapt(root: Path, name: str = "synapt", venv: str = "bin") -> str:
    exe = root / venv / name
    exe.parent.mkdir(parents=True, exist_ok=True)
    exe.write_text("#!/bin/sh\n")
    exe.chmod(0o755)
    return str(exe)


def _settings(home: Path) -> Path:
    return home / ".claude" / "settings.json"


def _hook_commands(home: Path) -> list[str]:
    data = json.loads(_settings(home).read_text())
    return [
        h["command"]
        for matchers in data["hooks"].values()
        for m in matchers
        for h in m.get("hooks", [])
    ]


def _args(**over) -> argparse.Namespace:
    base = dict(no_embeddings=True, no_hook=False, global_scope=False, sync=None)
    base.update(over)
    return argparse.Namespace(**base)


class _Setup:
    """Run cmd_setup in an empty HOME and an empty project, recording every subprocess call."""

    def __init__(self, tmp_path: Path, exe: str | None = "AUTO"):
        self.home = tmp_path / "home"
        self.project = tmp_path / "proj"
        self.home.mkdir()
        self.project.mkdir()
        self.exe = _fake_synapt(tmp_path) if exe == "AUTO" else exe
        self.run = MagicMock(return_value=MagicMock(returncode=0, stderr="", stdout=""))
        self.program = lambda name: name  # claude is found, whether or not this machine has it

    def __call__(self, **flags) -> None:
        from synapt.recall.cli import cmd_setup

        with patch("synapt.recall.core.Path.home", return_value=self.home), \
             patch("synapt.recall.core.Path.cwd", return_value=self.project), \
             patch("synapt.recall.cli.Path.cwd", return_value=self.project), \
             patch("synapt.recall.cli.subprocess.run", self.run), \
             patch("synapt.recall.cli.program", side_effect=self.program), \
             patch("synapt.recall.cli.shutil.which", return_value="/usr/bin/claude"), \
             patch("synapt.recall.cli._synapt_executable", return_value=self.exe):
            cmd_setup(_args(**flags))

    def claude_calls(self) -> list[list[str]]:
        return [c[0][0] for c in self.run.call_args_list if c[0][0] and c[0][0][0] == "claude"]


# Row 1 (red on dev): the stranger's finding. Nothing is written outside the project, and nothing launches claude.
def test_default_setup_writes_nothing_outside_the_project(tmp_path, capsys) -> None:
    setup = _Setup(tmp_path)

    setup()

    assert list(setup.home.rglob("*")) == [], "setup wrote under HOME without a flag"
    assert setup.claude_calls() == [], "setup launched the claude program without --register-mcp"
    assert (setup.project / ".gitignore").exists()  # inside the project: still done
    out = capsys.readouterr().out
    assert "synapt recall setup --register-mcp" in out and "synapt recall setup --install-hooks" in out
    assert "not registered" in out and "not installed" in out


# Row 2 (red on dev): --register-mcp is the only path that runs claude, and it says what it runs first.
def test_register_mcp_is_the_only_path_that_runs_claude(tmp_path, capsys) -> None:
    setup = _Setup(tmp_path)

    setup(register_mcp=True)

    calls = setup.claude_calls()
    assert len(calls) == 1 and calls[0][:3] == ["claude", "mcp", "add"]
    assert "Running: claude mcp add" in capsys.readouterr().out
    assert list(setup.home.rglob("*")) == []  # only claude (mocked here) would have written; setup itself did not


@pytest.mark.parametrize("there, registered", [("claude.exe", True), ("claude.cmd", False)])
def test_register_mcp_with_the_lookup_windows_gets(tmp_path, capsys, there, registered) -> None:
    """claude.exe is started by its full path. With claude.cmd alone nothing is started: setup says so and goes on."""
    setup = _Setup(tmp_path)
    folder = tmp_path / "bin with claude"
    folder.mkdir()
    (folder / there).touch()
    setup.program = lambda name: on_path(name + ".exe", str(folder))

    setup(register_mcp=True)

    started = [c[0][0] for c in setup.run.call_args_list if "mcp" in c[0][0]]
    told = capsys.readouterr()
    if registered:
        assert [c[:3] for c in started] == [[str(folder / there), "mcp", "add"]]
        assert "Registered MCP server" in told.out
    else:
        assert started == []
        assert "MCP registration failed" in told.err and "not registered" in told.out
    assert "setup complete" in told.out


# Row 3 (red on dev): --install-hooks writes three hooks whose command starts with an absolute path to a file.
def test_install_hooks_writes_absolute_commands(tmp_path) -> None:
    setup = _Setup(tmp_path)

    setup(install_hooks=True)

    commands = _hook_commands(setup.home)
    assert len(commands) == 3
    for command in commands:
        first = shlex.split(command)[0]
        assert Path(first).is_absolute() and Path(first).is_file(), command
    assert not (setup.home / ".codex").exists()


# Row 4 (red on dev): no packaged team skill is installed and the package carries none.
def test_no_team_skill_is_installed_or_packaged(tmp_path) -> None:
    setup = _Setup(tmp_path)

    setup(register_mcp=True, install_hooks=True)

    assert not (setup.home / ".codex").exists()
    import synapt.recall

    resources = Path(synapt.recall.__file__).resolve().parent.parent / "resources"
    assert not list(resources.rglob("SKILL.md")), "the package still ships a skill file"
    assert "dev-loop" not in (Path(__file__).resolve().parents[2] / "pyproject.toml").read_text()


# Row 5 (red on dev): re-installing after the old bare-command hooks leaves three hooks, not six.
def test_reinstall_after_bare_commands_replaces_them(tmp_path) -> None:
    home = tmp_path / "home"
    home.mkdir()
    exe = _fake_synapt(tmp_path)
    with patch("synapt.recall.core.Path.home", return_value=home):
        _install_global_hooks()  # the old bare form
        assert all(c.startswith("synapt ") for c in _hook_commands(home))
        _install_global_hooks(exe)

    commands = _hook_commands(home)
    assert len(commands) == 3, commands
    assert all(shlex.split(c)[0] == exe for c in commands), commands


# Row 6 (red on dev): a hook under a DIFFERENT absolute synapt path is replaced, and the same path again is a no-op.
def test_a_second_venv_replaces_the_first_and_the_same_path_is_a_no_op(tmp_path) -> None:
    home = tmp_path / "home"
    home.mkdir()
    first = _fake_synapt(tmp_path, venv="venv-a/bin")
    second = _fake_synapt(tmp_path, venv="venv-b/bin")
    with patch("synapt.recall.core.Path.home", return_value=home):
        assert _install_global_hooks(first) == 3
        assert _install_global_hooks(second) == 0
        moved = _hook_commands(home)
        before = _settings(home).read_bytes()
        assert _install_global_hooks(second) == 0

    assert len(moved) == 3 and all(shlex.split(c)[0] == second for c in moved), moved
    assert _settings(home).read_bytes() == before


# Row 7 (red on dev): a settings file that does not parse is left byte for byte, and says so.
def test_an_unparsable_settings_file_is_left_untouched(tmp_path) -> None:
    home = tmp_path / "home"
    (home / ".claude").mkdir(parents=True)
    raw = b'{"permissions": {"allow": ["Bash(ls)"]}, "model": "x",}\n'  # a trailing comma, as a hand edit leaves
    _settings(home).write_bytes(raw)

    with patch("synapt.recall.core.Path.home", return_value=home), pytest.raises(HookSettingsError) as err:
        _install_global_hooks(_fake_synapt(tmp_path))

    assert _settings(home).read_bytes() == raw
    assert str(_settings(home)) in str(err.value)


def test_a_settings_file_that_is_not_an_object_is_left_untouched(tmp_path) -> None:
    home = tmp_path / "home"
    (home / ".claude").mkdir(parents=True)
    raw = b'["not", "an", "object"]'
    _settings(home).write_bytes(raw)

    with patch("synapt.recall.core.Path.home", return_value=home), pytest.raises(HookSettingsError):
        _install_global_hooks(_fake_synapt(tmp_path))

    assert _settings(home).read_bytes() == raw


# Row 7b (pin): a valid file keeps every key it had.
def test_a_valid_settings_file_keeps_every_other_key(tmp_path) -> None:
    home = tmp_path / "home"
    (home / ".claude").mkdir(parents=True)
    _settings(home).write_text(json.dumps({"permissions": {"allow": ["Bash(ls)"]}, "model": "x"}))

    with patch("synapt.recall.core.Path.home", return_value=home):
        assert _install_global_hooks(_fake_synapt(tmp_path)) == 3

    data = json.loads(_settings(home).read_text())
    assert data["permissions"] == {"allow": ["Bash(ls)"]} and data["model"] == "x"
    assert set(data["hooks"]) == {"SessionStart", "SessionEnd", "PreCompact"}


# Row 8 (red on dev): where `which synapt` finds nothing there is no write and the manual line is printed.
def test_no_synapt_on_path_means_no_hook_write(tmp_path, capsys) -> None:
    setup = _Setup(tmp_path, exe=None)

    setup(install_hooks=True)

    assert not _settings(setup.home).exists()
    err = capsys.readouterr().err
    assert "no synapt executable found" in err and "synapt recall setup --install-hooks" in err


def test_a_broken_settings_file_stops_setup_without_a_write(tmp_path, capsys) -> None:
    setup = _Setup(tmp_path)
    (setup.home / ".claude").mkdir(parents=True)
    raw = b'{"model": "x",}'
    _settings(setup.home).write_bytes(raw)

    setup(install_hooks=True)

    assert _settings(setup.home).read_bytes() == raw
    assert "Nothing was changed" in capsys.readouterr().err


# Row 9 (red on dev): the MCP tool follows the same defaults and its text names both flags as not done.
def test_recall_setup_names_both_edits_as_not_done(tmp_path) -> None:
    from synapt.recall.server import recall_setup

    home = tmp_path / "home"
    project = tmp_path / "proj"
    home.mkdir()
    project.mkdir()
    with patch("synapt.recall.core.Path.home", return_value=home), \
         patch("synapt.recall.core.Path.cwd", return_value=project), \
         patch("synapt.recall.cli.Path.cwd", return_value=project):
        result = recall_setup()

    assert "--register-mcp" in result and "--install-hooks" in result
    assert result.count("Not done:") == 2
    assert not _settings(home).exists()


def test_recall_setup_installs_hooks_only_when_asked(tmp_path) -> None:
    from synapt.recall.server import recall_setup

    home = tmp_path / "home"
    project = tmp_path / "proj"
    home.mkdir()
    project.mkdir()
    exe = _fake_synapt(tmp_path)
    with patch("synapt.recall.core.Path.home", return_value=home), \
         patch("synapt.recall.core.Path.cwd", return_value=project), \
         patch("synapt.recall.cli.Path.cwd", return_value=project), \
         patch("synapt.recall.cli._synapt_executable", return_value=exe):
        result = recall_setup(install_hooks=True)

    assert len(_hook_commands(home)) == 3
    assert "Not done: the three global hooks" not in result
    assert "--register-mcp" in result  # MCP registration is never done from inside a session


# Row 10 (the boundary, as worded): the index lives at project_data_dir, which can sit ABOVE the directory setup is
# run in (a git worktree's main root, a gripspace root, an explicit root). So "outside the project" means outside
# project_data_dir plus the working directory; here an explicit root above the project holds the index and nothing
# else is written outside the two.
def test_setup_from_a_member_writes_only_the_data_root_and_the_cwd(tmp_path) -> None:
    setup = _Setup(tmp_path)
    root = tmp_path / "workspace-root"
    member = root / "member"
    member.mkdir(parents=True)
    setup.project = member

    with patch.dict("os.environ", {"SYNAPT_RECALL_ROOT": str(root)}):
        setup()

    assert list(setup.home.rglob("*")) == []
    written = {p.relative_to(tmp_path).parts[0] for p in tmp_path.rglob("*") if p.is_file()}
    assert written <= {"workspace-root", "bin"}, written  # bin is the fake executable the test made
    assert (member / ".gitignore").exists()

"""The session-start catch-up starts git only for an entry it will write, and once a run.

An auto entry is written only when the session changed a project file, but the catch-up used to ask
git for the branch and the recent commits of every un-journaled transcript first, two programs a
file, and threw both answers away for every session that changed nothing. In a linked checkout the
griptree and agent id started git as well. Those answers are about the project folder, the same for
every file of one run, so now they are asked once a run, and only when an entry will be written.
Every other caller of auto_extract_entry gets the same entry as before.

Programs are counted by stand-ins for subprocess.run and subprocess.Popen, never by the clock.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from synapt.recall import cli
from synapt.recall import journal
from synapt.recall.config import clear_config_cache
from synapt.recall.core import project_data_dir, project_slug, project_transcript_dirs
from synapt.recall.transcript_copy import CopyBudget

_REAL_RUN = subprocess.run
_REAL_POPEN = subprocess.Popen


def _git(cwd: Path, *argv: str) -> str:
    """git in *cwd*, with no housekeeping and nothing from the person's own settings."""
    return _REAL_RUN(
        ["git", "-c", "maintenance.auto=false", "-c", "gc.auto=0", "-c", "user.name=Tester",
         "-c", "user.email=tester@example.invalid", "-c", "commit.gpgsign=false", *argv],
        cwd=cwd, capture_output=True, text=True, check=True, encoding="utf-8",
    ).stdout


def _checkout(folder: Path, *, separate: Path | None = None) -> list[str]:
    """A git checkout on branch trunk with three commits; its log as auto_extract_entry reads it."""
    if separate:
        separate.parent.mkdir(parents=True)
    where = ["--separate-git-dir", str(separate)] if separate else []
    _git(folder, "init", "-q", *where)
    _git(folder, "checkout", "-q", "-b", "trunk")
    for i in range(3):
        (folder / f"c{i}.txt").write_text(f"{i}\n", encoding="utf-8", newline="\n")
        _git(folder, "add", f"c{i}.txt")
        _git(folder, "commit", "-q", "-m", f"commit {i}")
    return _git(folder, "log", "--oneline", "-5").strip().split("\n")


@pytest.fixture
def home(tmp_path, monkeypatch):
    """A made-up home inside the row's own folder, and nothing set that a person would not have set."""
    for name in ("SYNAPT_RECALL_ROOT", "SYNAPT_RECALL_WORKTREE", "GRIPSPACE_ROOT", "SYNAPT_AGENT_ID",
                 "CLAUDE_CONFIG_DIR", "CODEX_HOME", "GIT_DIR", "GIT_WORK_TREE"):
        monkeypatch.delenv(name, raising=False)
    home = tmp_path / "home" / "pat"
    home.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(home / ".claude"))
    if sys.platform == "win32":
        monkeypatch.setenv("SYSTEMROOT", os.environ.get("SYSTEMROOT", r"C:\Windows"))
    clear_config_cache()
    yield home
    clear_config_cache()


@pytest.fixture
def project(tmp_path, home, monkeypatch):
    root = tmp_path / "work" / "proj"
    root.mkdir(parents=True)
    monkeypatch.chdir(root)
    return root.resolve()


@pytest.fixture
def store(tmp_path, project, monkeypatch):
    """A store root of the row's own, named by SYNAPT_RECALL_ROOT, and checked before anything is written."""
    root = tmp_path / "store"
    root.mkdir()
    monkeypatch.setenv("SYNAPT_RECALL_ROOT", str(root))
    monkeypatch.setenv("SYNAPT_RECALL_WORKTREE", "proj")
    assert project_data_dir(Path.cwd()).is_relative_to(tmp_path)
    return root


def _is_git(started) -> bool:
    """On Windows recall starts git by its full path, ending in git.exe."""
    return Path(started).stem.lower() == "git"


class Programs:
    """Every program started through subprocess.run or subprocess.Popen, by its argument list.

    *fail* stands in for git: an exception to raise for each git program, or None to run it.
    """

    def __init__(self) -> None:
        self.started: list[list[str]] = []
        self.fail: BaseException | None = None
        self._in_run = False

    def run(self, args, *a, **k):
        self.started.append([str(x) for x in args])
        if self.fail is not None and _is_git(args[0]):
            raise self.fail
        self._in_run = True
        try:
            return _REAL_RUN(args, *a, **k)
        finally:
            self._in_run = False

    def popen(self, args, *a, **k):
        if not self._in_run:  # run starts its program through Popen, and is counted once
            self.started.append([str(x) for x in args])
        return _REAL_POPEN(args, *a, **k)

    def git(self, word: str) -> int:
        return sum(1 for argv in self.started if _is_git(argv[0]) and word in argv)


@pytest.fixture
def programs(monkeypatch):
    spy = Programs()
    monkeypatch.setattr(subprocess, "run", spy.run)
    monkeypatch.setattr(subprocess, "Popen", spy.popen)
    return spy


@pytest.fixture
def reads(monkeypatch):
    """The transcripts auto_extract_entry read, in order."""
    seen: list[str] = []
    real = journal.auto_extract_entry

    def counting(transcript_path=None, *a, **k):
        seen.append(Path(transcript_path).name)
        return real(transcript_path, *a, **k)

    monkeypatch.setattr(journal, "auto_extract_entry", counting)
    return seen


def _folder(project: Path, home: Path) -> Path:
    folder = home / ".claude" / "projects" / project_slug(project)
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def _session(folder: Path, name: str, session_id: str, edits: tuple[str, ...] = ()) -> Path:
    """A Claude Code transcript; it is worth a journal entry only when it edits a file."""
    lines = [{"type": "progress", "sessionId": session_id},
             {"type": "user", "message": {"content": "look around"}}]
    for edit in edits:
        lines.append({"type": "assistant", "message": {"content": [
            {"type": "tool_use", "name": "Edit", "input": {"file_path": edit}}]}})
    path = folder / f"{name}.jsonl"
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("".join(json.dumps(line) + "\n" for line in lines))
    return path


def _codex(folder: Path, name: str, session_id: str, project: Path, edit: str | None) -> Path:
    lines = [{"timestamp": "2026-03-01T10:00:00Z", "type": "session_meta",
              "payload": {"id": session_id, "cwd": str(project)}},
             {"timestamp": "2026-03-01T10:00:01Z", "type": "response_item",
              "payload": {"role": "user", "content": [{"type": "input_text", "text": "look around"}]}}]
    if edit:
        lines.append({"timestamp": "2026-03-01T10:00:02Z", "type": "response_item",
                      "payload": {"type": "function_call", "name": "exec_command",
                                  "arguments": json.dumps({"cmd": f"sed -n 1,20p {edit}"}), "call_id": "c1"}})
    path = folder / f"rollout-{name}.jsonl"
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("".join(json.dumps(line) + "\n" for line in lines))
    return path


def _entries() -> list[journal.JournalEntry]:
    path = journal._journal_path()
    return journal._read_all_entries(path) if path.exists() else []


def _session_start(project: Path, budget: CopyBudget | None = None) -> None:
    """The catch-up over every transcript folder; the session start hands in the real copy budget."""
    cli._catchup_archive_and_journal(project, *project_transcript_dirs(project), budget=budget)


def _identity() -> tuple[str, str]:
    """The griptree and agent id an entry carried before this change, worked out the same way."""
    from synapt.recall.channel import _agent_id, _resolve_griptree
    resolved = _agent_id()
    return _resolve_griptree(), "" if resolved.startswith("s_") else resolved


def test_catchup_real_defaults_starts_no_git_for_sessions_without_edits(tmp_path, project, home, programs, reads):
    """3,000 sessions that changed nothing, the store a person gets with nothing set: no git at all.

    The journal walks the transcript folder itself as well as the archive, so a copy budget that runs
    out on a slow machine leaves files uncopied but still read: all 3,000 are read either way."""
    _checkout(project)  # outside a checkout recall asks git nothing, whatever the sessions hold
    assert project_data_dir(Path.cwd()).is_relative_to(tmp_path)
    folder = _folder(project, home)
    names = [_session(folder, f"s{i:04d}", f"sid-{i:04d}").name for i in range(3000)]
    programs.started.clear()

    _session_start(project, CopyBudget())

    assert sorted(reads) == names
    assert len(programs.started) <= 2, f"{len(programs.started)} programs started"
    assert programs.git("branch") == programs.git("log") == 0
    assert _entries() == []


def test_fifty_sessions_with_edits_ask_branch_and_log_once(project, home, store, programs, reads):
    log = _checkout(project)
    folder = _folder(project, home)
    for i in range(50):
        _session(folder, f"s{i:02d}", f"sid-{i:02d}", (str(project / f"f{i}.py"),))
    programs.started.clear()

    _session_start(project)

    entries = _entries()
    assert [(e.session_id, e.files_modified) for e in entries] == [(f"sid-{i:02d}", [f"f{i}.py"]) for i in range(50)]
    assert all(e.branch == "trunk" and e.git_log == log for e in entries)
    assert programs.git("branch") == 1 and programs.git("log") == 1, programs.started
    assert len(reads) == 50


def test_mixed_sessions_write_the_same_entries_in_order_with_the_same_lines(project, home, store, programs, capsys):
    log = _checkout(project)
    folder = _folder(project, home)
    with_edits = {3, 4, 9, 15}
    for i in range(20):
        _session(folder, f"s{i:02d}", f"sid-{i:02d}aaaaaaaa", (str(project / f"m{i}.py"),) if i in with_edits else ())
    capsys.readouterr()
    programs.started.clear()

    _session_start(project)

    err = capsys.readouterr().err.splitlines()
    assert err == ["  Catch-up: archived 20 transcript(s)"] + [
        f"  Catch-up: journaled session sid-{i:02d}aa" for i in sorted(with_edits)
    ] + ["  Catch-up: wrote 4 journal entry(ies)"]
    griptree, agent_id = _identity()
    assert [(e.session_id, e.files_modified, e.branch, e.git_log, e.griptree, e.agent_id, e.auto) for e in _entries()] == [
        (f"sid-{i:02d}aaaaaaaa", [f"m{i}.py"], "trunk", log, griptree, agent_id, True) for i in sorted(with_edits)]
    assert programs.git("branch") == 1 and programs.git("log") == 1, programs.started

    capsys.readouterr()
    _session_start(project)  # a second start: nothing new
    assert capsys.readouterr().err == ""
    assert len(_entries()) == 4


def _fields(entry: journal.JournalEntry) -> dict:
    d = entry.to_dict()
    d.pop("timestamp")
    return d


def _expected(session_id: str, files: list[str], log: list[str], **more) -> dict:
    griptree, agent_id = _identity()
    return _fields(journal.JournalEntry(
        timestamp="", session_id=session_id, branch="trunk", files_modified=files, git_log=log,
        auto=True, griptree=griptree, agent_id=agent_id, **more))


@pytest.mark.parametrize("edits", [True, False])
def test_auto_extract_entry_by_itself_still_carries_branch_and_log(project, home, store, edits):
    log = _checkout(project)
    path = _session(_folder(project, home), "one", "sid-one", (str(project / "a.py"),) if edits else ())

    entry = journal.auto_extract_entry(transcript_path=str(path), cwd=str(project))

    assert _fields(entry) == _expected("sid-one", ["a.py"] if edits else [], log)


def test_session_end_writes_the_entry_it_wrote_before(project, home, store):
    log = _checkout(project)
    _session(_folder(project, home), "one", "sid-end", (str(project / "a.py"),))

    cli.cmd_journal(argparse.Namespace(read=False, write=True, list=False, show=None,
                                       focus=None, done=None, decisions=None, next=None))

    assert [_fields(e) for e in _entries()] == [_expected("sid-end", ["a.py"], log)]


def test_precompact_writes_the_entry_it_wrote_before(project, home, store):
    log = _checkout(project)
    _session(_folder(project, home), "one", "sid-pre", (str(project / "a.py"),))

    cli._precompact_journal_write(project)

    assert [_fields(e) for e in _entries()] == [_expected("sid-pre", ["a.py"], log)]


def test_the_server_tool_writes_the_entry_it_wrote_before(project, home, store):
    server = pytest.importorskip("synapt.recall.server")
    log = _checkout(project)
    _session(_folder(project, home), "one", "sid-mcp", (str(project / "a.py"),))

    server.recall_journal(action="write", focus="the focus")

    [entry] = _entries()
    griptree, agent_id = _identity()
    assert (entry.session_id, entry.files_modified, entry.branch, entry.git_log, entry.griptree, entry.agent_id,
            entry.focus) == ("sid-mcp", ["a.py"], "trunk", log, griptree, agent_id, "the focus")


def test_a_linked_checkout_keeps_its_identity_and_asks_it_once(tmp_path, project, home, programs):
    """A checkout whose .git is a file: finding the store starts git, once a run, whatever the number of files."""
    log = _checkout(project, separate=tmp_path / "gitdirs" / "proj.git")
    assert (project / ".git").is_file()
    assert project_data_dir(Path.cwd()).is_relative_to(tmp_path)
    griptree, agent_id = _identity()
    folder = _folder(project, home)
    counts = []
    for start, count in ((0, 3), (3, 30)):
        for i in range(start, start + count):
            _session(folder, f"s{i:02d}", f"sid-{i:02d}", (str(project / f"f{i}.py"),))
            _session(folder, f"q{i:02d}", f"sid-q{i:02d}")
        programs.started.clear()
        _session_start(project)
        counts.append(len(programs.started))
    entries = _entries()
    assert len(entries) == 33
    assert all((e.griptree, e.agent_id, e.branch, e.git_log) == (griptree, agent_id, "trunk", log) for e in entries)
    assert counts[0] == counts[1], counts


@pytest.mark.parametrize("by", ["itself", "catchup"])
def test_a_griptree_found_before_the_agent_id_fails_is_kept(project, home, store, monkeypatch, by):
    from synapt.recall import channel

    def no_agent_id():
        raise RuntimeError("no agent id")

    monkeypatch.setattr(channel, "_resolve_griptree", lambda: "tree-one")
    monkeypatch.setattr(channel, "_agent_id", no_agent_id)
    _checkout(project)
    path = _session(_folder(project, home), "one", "sid-one", (str(project / "a.py"),))

    if by == "itself":
        entries = [journal.auto_extract_entry(transcript_path=str(path), cwd=str(project))]
    else:
        _session_start(project)
        entries = _entries()

    assert [(e.session_id, e.griptree, e.agent_id) for e in entries] == [("sid-one", "tree-one", "")]


@pytest.mark.parametrize("fault", [FileNotFoundError("git"), subprocess.TimeoutExpired(["git"], 5)],
                         ids=["missing", "hangs"])
def test_a_failing_git_still_writes_entries_and_is_asked_once(project, home, store, programs, fault):
    _checkout(project)
    folder = _folder(project, home)
    for i in range(5):
        _session(folder, f"s{i}", f"sid-{i}", (str(project / f"f{i}.py"),))
    programs.fail = fault
    programs.started.clear()

    _session_start(project)

    assert [(e.session_id, e.branch, e.git_log) for e in _entries()] == [(f"sid-{i}", "", []) for i in range(5)]
    assert programs.git("branch") == 1 and programs.git("log") == 1, programs.started


@pytest.mark.parametrize("sep", ["/", "\\"], ids=["slash", "backslash"])
def test_a_nested_folder_in_a_changed_path(project, home, store, programs, sep):
    _checkout(project)
    folder = _folder(project, home)
    _session(folder, "deep", "sid-deep", (str(project) + sep + sep.join(["pkg", "sub", "x.py"]),))
    _session(folder, "quiet", "sid-quiet")
    programs.started.clear()

    _session_start(project)

    assert [(e.session_id, e.files_modified) for e in _entries()] == [("sid-deep", ["pkg/sub/x.py"])]
    assert programs.git("branch") == 1 and programs.git("log") == 1, programs.started


def test_codex_transcripts_with_and_without_edits(tmp_path, project, home, store, programs):
    _checkout(project)
    codex = tmp_path / "codex"
    codex.mkdir()
    paths = [_codex(codex, "quiet", "codex-quiet", project, None),
             _codex(codex, "edits", "codex-edits", project, str(project / "lib" / "y.py"))]
    programs.started.clear()

    cli._journal_unjournaled(project, [paths[0]])
    assert programs.started == [] and _entries() == []

    cli._journal_unjournaled(project, paths)
    assert [(e.session_id, e.files_modified) for e in _entries()] == [("codex-edits", ["lib/y.py"])]
    assert programs.git("branch") == 1 and programs.git("log") == 1, programs.started

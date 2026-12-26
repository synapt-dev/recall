"""The session-start catch-up remembers which transcripts it read and that gave no entry, and opens them no more.

Every start read again every transcript of a session that changed no project file, since such a session never gets
an entry to mark it done. The catch-up now keeps, in the folder's own store beside its transcripts (not beside the
journal, which a root variable can send to another store), one line per transcript that gave nothing:
the folder it was read for, its path, its size and its time, both taken before the read. A transcript whose size or
time has changed is read again, and so is one that could not be read. The memory may never cost an entry: when its
file cannot be read or written, the catch-up works as before.

Reads are counted by a stand-in for open, only while the journal part runs, never by the clock.
"""
from __future__ import annotations

import builtins
import json
import os
import sys
from pathlib import Path

import pytest

from synapt.recall import cli
from synapt.recall import codex
from synapt.recall import journal
from synapt.recall.config import clear_config_cache
from synapt.recall.core import (
    project_data_dir, project_slug, project_transcript_dirs, project_worktree_dir, working_folder,
)
from synapt.recall.transcript_copy import CopyBudget

_REAL_OPEN = builtins.open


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
    # The session start's copy step makes this folder; rows that call the journal part alone make it here.
    journal._journal_path().parent.mkdir(parents=True)
    project_worktree_dir(project).mkdir(parents=True)
    return root


@pytest.fixture
def opens(monkeypatch):
    """The transcripts opened while the journal part runs, by name, one item per open; the copy step is not in it."""
    seen: list[str] = []
    active = [False]
    real_part = cli._journal_unjournaled

    def counting_open(file, *a, **k):
        name = os.path.basename(os.fspath(file)) if isinstance(file, (str, os.PathLike)) else ""
        if active[0] and name.endswith(".jsonl") and name != "journal.jsonl":
            seen.append(name)
        return _REAL_OPEN(file, *a, **k)

    def part(*a, **k):
        active[0] = True
        try:
            return real_part(*a, **k)
        finally:
            active[0] = False

    monkeypatch.setattr(builtins, "open", counting_open)
    monkeypatch.setattr(cli, "_journal_unjournaled", part)
    return seen


def _folder(project: Path, home: Path) -> Path:
    folder = home / ".claude" / "projects" / project_slug(project)
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def _session(folder: Path, name: str, session_id: str, edits: tuple[str, ...] = (), stamp: int = 1_700_000_000) -> Path:
    """A Claude Code transcript with a whole-second time; it is worth a journal entry only when it edits a file."""
    path = folder / f"{name}.jsonl"
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps({"type": "progress", "sessionId": session_id}) + "\n")
        f.write(json.dumps({"type": "user", "message": {"content": "look around"}}) + "\n")
        for edit in edits:
            f.write(_edit_line(edit))
    os.utime(path, ns=(stamp * 10**9, stamp * 10**9))
    return path


def _edit_line(edit: str) -> str:
    return json.dumps({"type": "assistant", "message": {"content": [
        {"type": "tool_use", "name": "Edit", "input": {"file_path": edit}}]}}) + "\n"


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
    os.utime(path, ns=(1_700_000_000 * 10**9, 1_700_000_000 * 10**9))
    return path


def _append(path: Path, text: str, stamp: int) -> None:
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        f.write(text)
    os.utime(path, ns=(stamp * 10**9, stamp * 10**9))


def _ids() -> list[str]:
    path = journal._journal_path()
    return [e.session_id for e in journal._read_all_entries(path)] if path.exists() else []


def _memory() -> Path:
    return project_worktree_dir(Path.cwd().resolve()) / journal.GAVE_NOTHING_FILE


def _journal(project: Path, paths: list[Path]) -> None:
    cli._journal_unjournaled(project, paths)


# a. The real defaults, as the session start calls it.

def test_catchup_real_defaults_opens_no_transcript_twice_that_gave_nothing(tmp_path, project, home, opens):
    """3,000 sessions that changed nothing, the store a person gets with nothing set: read once, then never opened.

    Opens are counted only inside the journal part, so the copy step's own opens are not in the count."""
    assert project_data_dir(Path.cwd()).is_relative_to(tmp_path)
    folder = _folder(project, home)
    names = [_session(folder, f"s{i:04d}", f"sid-{i:04d}").name for i in range(3000)]

    cli._catchup_archive_and_journal(project, *project_transcript_dirs(project), budget=CopyBudget())
    assert sorted(set(opens)) == names
    assert _ids() == []

    opens.clear()
    cli._catchup_archive_and_journal(project, *project_transcript_dirs(project), budget=CopyBudget())
    assert opens == []
    assert _ids() == []


# b. A changed transcript is read again.

def test_a_transcript_that_grows_with_an_edit_is_read_again_and_journaled(project, home, store, opens):
    folder = _folder(project, home)
    quiet = _session(folder, "quiet", "sid-quiet")
    _journal(project, [quiet])
    assert set(opens) == {"quiet.jsonl"}
    opens.clear()
    _journal(project, [quiet])
    assert opens == []

    _append(quiet, _edit_line(str(project / "lib" / "a.py")), 1_700_000_100)
    _journal(project, [quiet])
    assert "quiet.jsonl" in opens
    assert _ids() == ["sid-quiet"]


def test_a_transcript_rewritten_at_the_same_size_with_another_time_is_read_again(project, home, store, opens):
    folder = _folder(project, home)
    quiet = _session(folder, "quiet", "sid-quiet")
    size = quiet.stat().st_size
    _journal(project, [quiet])
    opens.clear()
    _session(folder, "quiet", "sid-quier", stamp=1_700_000_007)
    assert quiet.stat().st_size == size
    _journal(project, [quiet])
    assert "quiet.jsonl" in opens


# c. The answer belongs to the folder it was learned for.

@pytest.mark.parametrize("a_first", [True, False], ids=["nothing-for-a-first", "entry-for-b-first"])
def test_one_store_two_folders_nothing_for_one_is_not_nothing_for_the_other(tmp_path, project, home, store,
                                                                             monkeypatch, a_first):
    """A checkout and its subfolder share one store and one memory file; the folder in each line keeps them apart."""
    (project / ".git").mkdir()
    sub = project / "sub"
    sub.mkdir()
    t = _session(_folder(project, home), "shared", "sid-shared", edits=(str(project / "lib" / "b.py"),))
    order = [sub, project] if a_first else [project, sub]
    memories, journals = set(), set()
    for folder in order:
        monkeypatch.chdir(folder)
        memories.add(project_worktree_dir(working_folder()) / journal.GAVE_NOTHING_FILE)
        journals.add(journal._journal_path())
        _journal(working_folder(), [t])
    assert len(memories) == 1 and len(journals) == 1  # one store for both folders
    assert _ids() == ["sid-shared"]
    entries = journal._read_all_entries(journal._journal_path())
    assert entries[0].files_modified == ["lib/b.py"]


# c2. A root variable can send the journal to another store; the memory stays in the folder's own.

def _catchup(project: Path) -> None:
    cli._catchup_archive_and_journal(project, *project_transcript_dirs(project), budget=CopyBudget())


def _other_store(tmp_path: Path, var: str, monkeypatch) -> Path:
    """Another store, named by *var*, that already holds a journal."""
    other = tmp_path / "other"
    other.mkdir()
    monkeypatch.setenv(var, str(other))
    clear_config_cache()
    assert journal._journal_path().is_relative_to(other)
    journal.append_entry(journal.JournalEntry(timestamp="2026-01-01T00:00:00Z", session_id="sid-old", focus="before"), journal._journal_path())
    return other


@pytest.mark.parametrize("var", ["GRIPSPACE_ROOT", "SYNAPT_RECALL_ROOT"])
def test_a_variable_naming_another_store_gets_no_byte_of_the_memory(tmp_path, project, home, opens, monkeypatch,
                                                                     var):
    assert project_data_dir(Path.cwd()).is_relative_to(tmp_path)
    other = _other_store(tmp_path, var, monkeypatch)
    folder = _folder(project, home)
    _session(folder, "quiet", "sid-quiet")
    _session(folder, "edits", "sid-edits", edits=(str(project / "lib" / "a.py"),))

    _catchup(project)
    assert [p for p in other.rglob("*") if p.is_file() and b"quiet.jsonl" in p.read_bytes()] == []
    assert "quiet.jsonl" in _memory().read_text(encoding="utf-8")
    assert not _memory().is_relative_to(other)
    assert _ids() == ["sid-old", "sid-edits"]  # the journal is where it was

    opens.clear()
    _catchup(project)
    assert "quiet.jsonl" not in opens
    assert _ids() == ["sid-old", "sid-edits"]


@pytest.mark.parametrize("set_first", [True, False], ids=["set-then-gone", "gone-then-set"])
@pytest.mark.parametrize("var", ["GRIPSPACE_ROOT", "SYNAPT_RECALL_ROOT"])
def test_the_memory_counts_when_the_variable_comes_or_goes(tmp_path, project, home, opens, monkeypatch, var,
                                                            set_first):
    assert project_data_dir(Path.cwd()).is_relative_to(tmp_path)
    other = tmp_path / "other"
    other.mkdir()
    _session(_folder(project, home), "quiet", "sid-quiet")
    for n, on in enumerate([set_first, not set_first]):
        if on:
            monkeypatch.setenv(var, str(other))
        else:
            monkeypatch.delenv(var, raising=False)
        clear_config_cache()
        opens.clear()
        _catchup(project)
        assert ("quiet.jsonl" in opens) == (n == 0)
    assert not any(p.name == journal.GAVE_NOTHING_FILE for p in other.rglob("*"))


# d. A transcript that could not be read is not one that gave nothing.

def _failing(module, reader: str, bad: set[str], monkeypatch):
    """A stand-in for open in *module* that raises OSError when *reader* opens a file named in *bad*."""
    def fake(file, *a, **k):
        if os.path.basename(os.fspath(file)) in bad and sys._getframe(1).f_code.co_name == reader:
            raise PermissionError(13, "stand-in: not readable", os.fspath(file))
        return builtins.open(file, *a, **k)
    monkeypatch.setattr(module, "open", fake, raising=False)


@pytest.mark.parametrize("kind", ["claude", "codex"])
def test_an_unreadable_transcript_gets_no_line_and_is_journaled_once_readable(tmp_path, project, home, store,
                                                                            opens, monkeypatch, kind):
    edit = str(project / "lib" / "c.py")
    if kind == "claude":
        t = _session(_folder(project, home), "locked", "sid-locked", edits=(edit,))
        _failing(journal, "auto_extract_entry", {t.name}, monkeypatch)
    else:
        (tmp_path / "codex").mkdir()
        t = _codex(tmp_path / "codex", "locked", "sid-locked", project, edit)
        _failing(codex, "parse_codex_transcript", {t.name}, monkeypatch)

    _journal(project, [t])
    assert _ids() == [] and not _memory().exists()
    opens.clear()
    _journal(project, [t])
    assert t.name in opens  # read again next start
    monkeypatch.delattr(journal if kind == "claude" else codex, "open")
    _journal(project, [t])
    assert _ids() == ["sid-locked"]


# e. Killed in the middle of a write.

def test_a_torn_last_line_keeps_the_lines_before_it_and_the_next_line_is_whole(project, home, store, opens):
    folder = _folder(project, home)
    a, b = _session(folder, "a", "sid-a"), _session(folder, "b", "sid-b")
    _journal(project, [a])
    with open(_memory(), "ab") as f:
        f.write(b'["' + str(project).encode("utf-8")[:5])  # cut in the middle
    opens.clear()
    _journal(project, [a, b])
    assert set(opens) == {"b.jsonl"}
    lines = _memory().read_bytes().split(b"\n")
    assert lines[-1] == b""
    assert json.loads(lines[-2]) [1] == str(b)
    opens.clear()
    _journal(project, [a, b])
    assert opens == []


# f. A broken memory costs no entry, no order and no printed line.

def _broken_memory(case: str, path: Path, monkeypatch) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if case == "torn":
        path.write_bytes(b"# rule 1: transcripts the session-start")
    elif case == "another-rule":
        path.write_bytes(b"# rule 0: something else\n[\"x\", \"y\", 1, 2]\n")
    elif case == "not-utf8":
        path.write_bytes(journal._GAVE_NOTHING_HEADER + b"\n\xff\xfe[\x80\n")
    elif case == "a-folder":
        path.mkdir()
    elif case == "unreadable":
        real = Path.read_bytes

        def read_bytes(self):
            if self == path:
                raise PermissionError(13, "stand-in: not readable", str(self))
            return real(self)
        monkeypatch.setattr(Path, "read_bytes", read_bytes)
    elif case in ("disk-full", "no-right"):
        err = OSError(28, "stand-in: no space left") if case == "disk-full" else PermissionError(13, "stand-in")
        real_open = builtins.open

        def fake(file, mode="r", *a, **k):
            name = os.path.basename(os.fspath(file)) if isinstance(file, (str, os.PathLike)) else ""
            if name.startswith(journal.GAVE_NOTHING_FILE) and ("a" in mode or "w" in mode):
                raise err
            return real_open(file, mode, *a, **k)
        monkeypatch.setattr(journal, "open", fake, raising=False)


@pytest.mark.parametrize("case", ["missing", "torn", "another-rule", "not-utf8", "a-folder", "unreadable",
                                  "disk-full", "no-right", "deep"])
def test_a_broken_memory_gives_the_same_entries_order_and_lines(project, home, store, monkeypatch, capsys, opens,
                                                                 case):
    folder = _folder(project, home)
    paths = [_session(folder, "q1", "sid-q1"), _session(folder, "e1", "sid-e1", edits=(str(project / "x.py"),)),
             _session(folder, "q2", "sid-q2"), _session(folder, "e2", "sid-e2", edits=(str(project / "y.py"),))]
    if case == "deep":
        # Too deep for the JSON reader, which raises RecursionError, not ValueError; the good lines around it count.
        good = [json.dumps([str(project), str(p), p.stat().st_size, p.stat().st_mtime_ns]).encode()
                for p in (paths[0], paths[2])]
        _memory().write_bytes(b"\n".join([journal._GAVE_NOTHING_HEADER, good[0], b"[" * 200_000, good[1], b""]))
    else:
        _broken_memory(case, _memory(), monkeypatch)
    capsys.readouterr()

    _journal(project, paths)
    if case == "deep":
        assert not {"q1.jsonl", "q2.jsonl"} & set(opens)
    assert _ids() == ["sid-e1", "sid-e2"]
    assert capsys.readouterr().err.splitlines() == [
        "  Catch-up: journaled session sid-e1", "  Catch-up: journaled session sid-e2",
        "  Catch-up: wrote 2 journal entry(ies)"]
    _journal(project, paths)
    assert _ids() == ["sid-e1", "sid-e2"]
    assert capsys.readouterr().err == ""


# g. Another rule number: everything is read once more.

def test_a_changed_rule_number_reads_everything_once_more(project, home, store, opens):
    folder = _folder(project, home)
    paths = [_session(folder, f"q{i}", f"sid-q{i}") for i in range(3)]
    _journal(project, paths)
    data = _memory().read_bytes()
    _memory().write_bytes(data.replace(b"# rule 1:", b"# rule 2:", 1))
    opens.clear()
    _journal(project, paths)
    assert set(opens) == {p.name for p in paths}
    opens.clear()
    _journal(project, paths)
    assert opens == []


# h. A transcript that grows while it is read.

def test_a_transcript_that_grows_during_the_read_is_read_again(project, home, store, opens, monkeypatch):
    t = _session(_folder(project, home), "busy", "sid-busy")
    real = cli.extract_session_id

    def growing(path, *a, **k):  # after the size is taken, before the read that makes the answer
        sid = real(path, *a, **k)
        _append(Path(path), json.dumps({"type": "user", "message": {"content": "more"}}) + "\n", 1_700_000_050)
        return sid
    monkeypatch.setattr(cli, "extract_session_id", growing)
    _journal(project, [t])
    monkeypatch.setattr(cli, "extract_session_id", real)
    opens.clear()
    _journal(project, [t])
    assert "busy.jsonl" in opens
    opens.clear()
    _journal(project, [t])
    assert opens == []


# i. Names a line must carry whole.

def _odd_names() -> list[str]:
    names = ["with space", "caf\u00e9 \u65e5\u672c"]
    if sys.platform != "win32":
        names += ["with\ttab", "with\nnewline"]
    return names


def test_names_with_space_tab_newline_and_letters_outside_ascii(project, home, store, opens):
    folder = _folder(project, home)
    paths = [_session(folder, name, f"sid-{i}") for i, name in enumerate(_odd_names())]
    _journal(project, paths)
    assert set(opens) == {p.name for p in paths}
    opens.clear()
    _journal(project, paths)
    assert opens == []


# j. The file stays bounded and keeps its right lines.

def test_the_memory_does_not_grow_without_end_and_loses_no_right_line(project, home, store, opens):
    folder = _folder(project, home)
    paths = [_session(folder, f"q{i}", f"sid-q{i}") for i in range(10)]
    _journal(project, paths)
    for start in range(1, 41):
        touched = {paths[(start + k) % 10] for k in range(4)}
        for p in touched:
            os.utime(p, ns=((1_700_000_000 + start) * 10**9,) * 2)
        opens.clear()
        _journal(project, paths)
        assert set(opens) == {p.name for p in touched}, start
        lines = _memory().read_bytes().split(b"\n")
        assert len(lines) - 2 <= 2 * len(paths), (start, len(lines))
    opens.clear()
    _journal(project, paths)
    assert opens == []

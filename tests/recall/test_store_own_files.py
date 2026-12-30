"""A subfolder whose recall folder holds only a person's own files is that subfolder's store.

The walk up, the look down and the line for a store further up ask one question: does the folder hold history, or one
of the person's own files (the file that switches capture off, reminders, settings, copied transcripts)? Files other
tools or recall's own machinery leave there (spawn_state.json, hook-runs.jsonl, ...) do not make a store, and the
notice that a store is empty still asks only for history.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from synapt.recall import core
from synapt.recall.core import project_data_dir
from tests.recall.test_store_root_checkout import (  # noqa: F401  (base is a fixture)
    SRC, base, checkout, drive, hook_payload, seed_store, wait_quiet,
)


@pytest.fixture
def home(base, monkeypatch):
    for name in [n for n in os.environ if n.startswith("SYNAPT_")] + ["GRIPSPACE_ROOT"]:
        monkeypatch.delenv(name, raising=False)
    core._gripspace_cache.clear()
    core._other_stores_said.clear()
    core._TOPS_LOOKED_BELOW.clear()
    return base.parent


def recall_folder(folder: Path) -> Path:
    store = folder / ".synapt" / "recall"
    store.mkdir(parents=True, exist_ok=True)
    return store


def resolved(cwd: Path, monkeypatch) -> Path:
    monkeypatch.chdir(cwd)
    store = project_data_dir()
    print(f"ROW from {cwd}: resolved {store}")
    return store


def own_file(store: Path, name: str) -> None:
    if name == "transcripts":
        copied = store / "worktrees" / "pkg" / "transcripts" / "copied.jsonl"
        copied.parent.mkdir(parents=True)
        copied.write_text('{"type": "user"}\n', encoding="utf-8")
    elif name == "damaged reminders.json":
        (store / "reminders.json").write_text("{not json", encoding="utf-8")
    elif name == "no-auto-capture written in text mode":
        with open(store / "no-auto-capture", "w") as f:  # \r\n on Windows
            f.write("no\n")
    else:
        (store / name).write_text("" if name == "no-auto-capture" else "{}", encoding="utf-8")


# ---------------------------------------------------------------------------
# The walk up
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name", ["no-auto-capture", "reminders.json", "config.json", "transcripts",
                                  "damaged reminders.json", "no-auto-capture written in text mode"])
def test_a_subfolder_holding_one_own_file_is_its_store(base, home, monkeypatch, name):
    repo = checkout(base / "repo")
    seed_store(repo)
    sub = recall_folder(repo / "pkg")
    own_file(sub, name)
    assert resolved(repo / "pkg", monkeypatch) == sub
    assert not core._is_initialized_store(sub)  # still holds no history


@pytest.mark.parametrize("names", [["catch-up-gave-nothing.txt"], ["spawn_state.json"],
                                   ["hook-runs.jsonl", "build-deferrals.jsonl", "locks/"]])
def test_files_other_tools_leave_do_not_make_a_store(base, home, monkeypatch, names):
    repo = checkout(base / "repo")
    sub = recall_folder(repo / "pkg")
    for name in names:
        if name.endswith("/"):
            (sub / name).mkdir()
        else:
            (sub / name).write_text("{}", encoding="utf-8")
    assert resolved(repo / "pkg", monkeypatch) == repo / ".synapt" / "recall"


@pytest.mark.parametrize("name", ["no-auto-capture", "config.json"])
def test_a_folder_by_one_of_the_names_does_not_make_a_store(base, home, monkeypatch, name):
    repo = checkout(base / "repo")
    (recall_folder(repo / "pkg") / name).mkdir()
    assert resolved(repo / "pkg", monkeypatch) == repo / ".synapt" / "recall"


@pytest.mark.skipif(sys.platform == "win32", reason="a link needs a privilege on Windows")
def test_a_dangling_link_by_one_of_the_names_does_not_make_a_store(base, home, monkeypatch):
    repo = checkout(base / "repo")
    os.symlink(base / "gone", recall_folder(repo / "pkg") / "no-auto-capture")
    assert resolved(repo / "pkg", monkeypatch) == repo / ".synapt" / "recall"


@pytest.mark.skipif(sys.platform == "win32" or os.geteuid() == 0, reason="permission bits; root reads everything")
def test_a_folder_of_transcripts_that_cannot_be_read_raises_nothing(base, home, monkeypatch):
    repo = checkout(base / "repo")
    sub = recall_folder(repo / "pkg")
    own_file(sub, "transcripts")
    (sub / "worktrees").chmod(0)
    try:
        assert resolved(repo / "pkg", monkeypatch) == repo / ".synapt" / "recall"
        assert resolved(repo, monkeypatch) == repo / ".synapt" / "recall"
    finally:
        (sub / "worktrees").chmod(0o755)


@pytest.mark.skipif(sys.platform != "win32", reason="the other separator is one only on Windows")
def test_on_windows_a_working_folder_given_with_the_other_separator_finds_the_same_store(base, home, monkeypatch):
    repo = checkout(base / "repo")
    sub = recall_folder(repo / "pkg")
    own_file(sub, "no-auto-capture written in text mode")
    monkeypatch.chdir(str(repo / "pkg").replace("\\", "/"))
    assert project_data_dir() == sub


# ---------------------------------------------------------------------------
# The other stores named: on stderr, and at session start
# ---------------------------------------------------------------------------

def test_at_the_top_a_subfolder_holding_only_the_opt_out_is_named(base, home, monkeypatch, capsys):
    repo = checkout(base / "repo")
    sub = recall_folder(repo / "pkg")
    own_file(sub, "no-auto-capture")
    used = resolved(repo, monkeypatch)
    assert used == repo / ".synapt" / "recall"
    assert f"using the store at {used}; another store is at {sub}" in capsys.readouterr().err


def test_from_a_full_store_a_top_holding_only_settings_is_named(base, home, monkeypatch, capsys):
    repo = checkout(base / "repo")
    top = recall_folder(repo)
    own_file(top, "config.json")
    sub = seed_store(repo / "pkg")
    assert resolved(repo / "pkg", monkeypatch) == sub
    assert f"another store is at {top}." in capsys.readouterr().err


def session_start(base: Path, cwd: Path):
    _, done = drive(base, cwd, "cli", ["hook", "session-start"], hook_payload("SessionStart"))
    assert done.returncode == 0, done.stderr[-1500:]
    return done


def test_session_start_names_the_store_further_up(base, home):
    repo = checkout(base / "repo")
    top, sub = seed_store(repo), seed_store(repo / "pkg")
    done = session_start(base, repo / "pkg")
    assert (f"INFO: recall is using the store at {sub}, the nearest on the way up. Another store is at {top}."
            in done.stdout)
    assert f"another store is at {top}." in done.stderr  # the stderr line stays


def test_session_start_at_the_top_names_a_store_below(base, home):
    repo = checkout(base / "repo")
    top, sub = seed_store(repo), seed_store(repo / "pkg")
    done = session_start(base, repo)
    assert (f"INFO: recall is using the store at {top}. Another store is at {sub}; recall uses that one from "
            f"{repo / 'pkg'} and the folders below it.") in done.stdout


def test_many_stores_below_do_not_push_the_journal_out_of_session_start(base, home):
    repo = checkout(base / "repo")
    journal = seed_store(repo) / "worktrees" / "repo" / "journal.jsonl"
    journal.write_text(json.dumps({"timestamp": "2026-12-26T00:00:00Z", "session_id": "s1",
                                   "focus": "the entry that must stand at session start"}) + "\n")
    for n in range(120):
        seed_store(repo / f"sub{n:03d}")
    done = session_start(base, repo)
    print(f"ROW stdout {len(done.stdout.encode())} bytes, store lines {done.stdout.count('Another store is at')}")
    assert "the entry that must stand at session start" in done.stdout
    assert done.stdout.count("Another store is at") <= 2
    assert "and 118 more below this folder." in done.stdout


def test_three_stores_below_are_two_named_and_one_more(base, home):
    repo = checkout(base / "repo")
    top = seed_store(repo)
    subs = [seed_store(repo / name) for name in ("a", "b", "c")]
    done = session_start(base, repo)
    assert (f"INFO: recall is using the store at {top}. Another store is at {subs[0]}; recall uses that one from "
            f"{repo / 'a'} and the folders below it. Another store is at {subs[1]}; recall uses that one from "
            f"{repo / 'b'} and the folders below it. Recall found these and 1 more below this folder.") in done.stdout
    assert str(subs[2]) not in done.stdout
    assert f"another store is at {subs[2]}" in done.stderr  # the stderr lines stay, one for each store


def test_a_store_holding_only_settings_is_still_called_empty_beside_an_earlier_one(base, home):
    repo = checkout(base / "repo")
    seed_store(repo)
    sub = recall_folder(repo / "pkg")
    own_file(sub, "config.json")
    (sub.parent / f"{core.BEFORE_IMPORT_PREFIX}20261226T000000Z").mkdir()
    done = session_start(base, repo / "pkg")
    assert "INFO: this store is empty. An earlier one is at" in done.stdout


# ---------------------------------------------------------------------------
# Import, and the hook as Claude Code runs it
# ---------------------------------------------------------------------------

def test_import_into_a_subfolder_holding_only_settings_goes_into_its_store(base, home):
    repo = checkout(base / "repo")
    drive(base, repo, "mcp", ["recall_save", json.dumps({"content": "a fact to carry"})])
    archive = base / "a.synapt-archive"
    _, made = drive(base, repo, "cli", ["export", str(archive)])
    assert made.returncode == 0, made.stderr[-1500:]
    sub = recall_folder(repo / "pkg")
    own_file(sub, "config.json")
    _, done = drive(base, base, "cli", ["import", str(archive), "--merge", "--path", str(repo / "pkg")])
    print(f"ROW import --path pkg: exit {done.returncode}; {done.stderr[-400:]}")
    assert done.returncode == 0, done.stderr[-1500:]
    assert (sub / "config.json").read_text(encoding="utf-8") == "{}"
    assert "a fact to carry" in (sub / "knowledge.jsonl").read_text(encoding="utf-8")


@pytest.mark.parametrize("above", ["nothing above", "a store above the checkout"])
def test_the_hook_as_claude_code_runs_it_captures_nothing_under_a_subfolder_opt_out(base, home, above):
    if above == "a store above the checkout":  # the look stops at the checkout's top; a store further up is not reached
        seed_store(base)
    before = {p: p.read_bytes() if p.is_file() else None for p in (base / ".synapt").rglob("*")}
    repo = checkout(base / "repo")
    sub = recall_folder(repo / "pkg")
    own_file(sub, "no-auto-capture")
    talk = home / ".claude" / "projects" / "row" / "s-row.jsonl"
    talk.parent.mkdir(parents=True)
    talk.write_text(json.dumps({"type": "user", "sessionId": "s-row", "cwd": str(repo / "pkg"),
                                "message": {"role": "user", "content": "rename the parser"}}) + "\n",
                    encoding="utf-8")
    payload = json.dumps({"session_id": "s-row", "hook_event_name": "SessionStart", "source": "startup",
                          "transcript_path": str(talk), "cwd": str(repo / "pkg")})
    env = {"PATH": os.environ.get("PATH", ""), ("USERPROFILE" if sys.platform == "win32" else "HOME"): str(home)}
    if "SYSTEMROOT" in os.environ:  # Windows Python cannot start without it
        env["SYSTEMROOT"] = os.environ["SYSTEMROOT"]
    run = (f"import sys; sys.path.insert(0, {SRC!r}); sys.argv = ['synapt', 'hook', 'session-start'];"
           "from synapt.recall.cli import main; main()")
    done = subprocess.run([sys.executable, "-c", run], cwd=repo / "pkg", input=payload, text=True,
                          capture_output=True, timeout=300, env=env)
    wait_quiet(base)
    time.sleep(0.5)
    assert done.returncode == 0, done.stderr[-1500:]
    assert not (repo / ".synapt").exists()
    assert sorted(p.name for p in sub.rglob("*")) == ["no-auto-capture"]
    assert {p: p.read_bytes() if p.is_file() else None for p in (base / ".synapt").rglob("*")} == before


def test_the_look_down_asks_a_plain_folder_few_questions(base, home, monkeypatch):
    # The look down runs at every start over up to LOOK_DOWN_FOLDERS folders, most of them without a store: a
    # folder with no .synapt costs three: its .git look, its store look and the read of what lies below it. The bound
    # leaves one spare; before the store look asked is_dir first it took six.
    top = checkout(base / "repo")
    for i in range(50):
        (top / f"d{i:02d}").mkdir()
    asked = []
    with monkeypatch.context() as m:
        for name in ("stat", "lstat", "scandir"):
            real = getattr(os, name)

            def counted(path=".", *a, _real=real, _name=name, **k):
                if isinstance(path, (str, bytes, os.PathLike)) and os.fsdecode(path).startswith(str(top)):
                    asked.append(_name)
                return _real(path, *a, **k)

            m.setattr(os, name, counted)
        found = core._stores_below(top)
    print(f"ROW look down over 50 plain folders: {len(asked)} file questions, found {found}")
    assert found == []
    assert len(asked) <= 4 * 50


def test_a_start_shows_only_the_notices_of_the_store_it_uses(home, monkeypatch):
    """One process can meet several projects. A notice about another project's stores is not this one's news."""
    found = {}
    for name in ("one", "two"):
        top = checkout(home / name)
        seed_store(top)
        sub = top / "sub"
        seed_store(sub)
        found[name] = (resolved(sub, monkeypatch), top / ".synapt" / "recall")
    for name, (used, above) in found.items():
        shown = core.other_store_notices(used)
        assert len(shown) == 1 and str(above) in shown[0], (name, shown)

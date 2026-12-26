"""The two roads that wrote a person's words under a no-auto-capture without being asked now ask it too.

The SessionEnd checkpoint (`synapt recall checkpoint`, started by the installed hooks and both plugins) and the
memory sync at the start of the MCP server. Each row runs the road in a process of its own, as the hook or the
client starts it, and compares every file under HOME by content before and after.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from synapt.recall.source_index import SOURCE_INDEX_SUPPORTED
from tests.recall.test_no_capture_below import said, say_no
from tests.recall.test_store_root_checkout import (  # noqa: F401  (base and home are fixtures)
    _env, base, checkout, home, linked_worktree, seed_store,
)

WORDS = "the last words a person said before the session ended"


def contents(home: Path) -> dict[str, str]:
    """Every file under *home* with a hash of its content (a link: of where it points), git's own folders left out."""
    found = {}
    for path in home.rglob("*"):
        rel = path.relative_to(home)
        if ".git" in rel.parts or "__pycache__" in rel.parts or (path.is_dir() and not path.is_symlink()):
            continue
        data = os.readlink(path).encode() if path.is_symlink() else path.read_bytes()
        found[rel.as_posix()] = hashlib.sha256(data).hexdigest()
    return found


def changed(before: dict[str, str], after: dict[str, str]) -> list[str]:
    return sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))


# ---------------------------------------------------------------------------
# the SessionEnd checkpoint
# ---------------------------------------------------------------------------

def transcript(home: Path) -> Path:
    path = home / ".codex" / "sessions" / "s-row.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [("user", WORDS), ("assistant", "an answer")]
    path.write_text("".join(json.dumps({
        "type": "response_item", "timestamp": "2026-01-01T00:00:00Z",
        "payload": {"type": "message", "role": role,
                    "content": [{"type": "input_text" if role == "user" else "output_text", "text": text}]},
    }) + "\n" for role, text in rows), encoding="utf-8")
    return path


def checkpoint(base: Path, cwd: Path, shape: str = "hook") -> tuple[list[str], subprocess.CompletedProcess]:
    """`synapt recall checkpoint --event-json -` as the SessionEnd hook starts it: its own process, the payload on
    stdin. *shape*: "hook" names the event; "unnamed" is the same payload without it; "empty" is {}; "none" sends
    nothing on stdin."""
    home = base.parent
    payload = {"session_id": "s-row", "transcript_path": str(transcript(home)), "cwd": str(cwd), "reason": "other"}
    if shape == "hook":
        payload["hook_event_name"] = "SessionEnd"
    stdin = {"hook": json.dumps(payload), "unnamed": json.dumps(payload), "empty": "{}", "none": ""}[shape]
    before = contents(home)
    run = ("import sys; sys.argv = ['synapt', 'recall', 'checkpoint', '--event-json', '-']; "
           "from synapt.cli import main; main()")
    done = subprocess.run([sys.executable, "-c", run], cwd=cwd, input=stdin, text=True,
                          capture_output=True, timeout=120, env=_env(base))
    written = changed(before, contents(home))
    print(f"ROW checkpoint in {cwd}: exit {done.returncode}, stdout {done.stdout!r}, stderr {done.stderr!r}, "
          f"written {written}")
    return written, done


def holds_words(home: Path, written: list[str]) -> bool:
    return any(w.endswith("checkpoint.json") and WORDS in (home / w).read_text(encoding="utf-8") for w in written)


def test_checkpoint_hook_under_a_no_in_the_folder_writes_nothing(base, home):
    repo = checkout(base / "repo")
    no = say_no(repo)
    written, done = checkpoint(base, repo)
    assert (done.returncode, done.stdout, done.stderr) == (0, "", said(no) + "\n")
    assert written == []


def test_checkpoint_hook_under_a_no_at_the_top_writes_nothing_in_a_subfolder_with_its_own_store(base, home):
    repo = checkout(base / "repo")
    no = say_no(repo)
    seed_store(repo / "pkg")
    written, done = checkpoint(base, repo / "pkg")
    assert (done.returncode, done.stdout, done.stderr) == (0, "", said(no) + "\n")
    assert written == []


def test_checkpoint_hook_under_a_no_in_the_store_it_writes_to_writes_nothing(base, home):
    # A linked worktree writes into its main folder's store, which lies off the way up from the worktree.
    main = checkout(base / "main")
    no = say_no(main)
    linked_worktree(main, base / "linked")
    written, done = checkpoint(base, base / "linked")
    assert (done.returncode, done.stdout, done.stderr) == (0, "", said(no) + "\n")
    assert written == []


def test_checkpoint_hook_without_a_no_still_writes_the_last_words(base, home):
    repo = checkout(base / "repo")
    seed_store(repo / "pkg")
    written, done = checkpoint(base, repo / "pkg")
    assert (done.returncode, done.stdout, done.stderr) == (0, "", "")
    assert holds_words(home, written), written


@pytest.mark.parametrize("shape", ["unnamed", "empty", "none"])
def test_checkpoint_under_a_no_writes_nothing_when_no_event_is_named(base, home, shape):
    # A payload that names no event cannot tell a hook from a person; the no holds.
    repo = checkout(base / "repo")
    no = say_no(repo)
    written, done = checkpoint(base, repo, shape)
    assert (done.returncode, done.stdout, done.stderr) == (0, "", said(no) + "\n")
    assert written == []


@pytest.mark.parametrize("shape", ["unnamed", "empty", "none"])
def test_checkpoint_without_a_no_still_writes_when_no_event_is_named(base, home, shape):
    repo = checkout(base / "repo")
    written, done = checkpoint(base, repo, shape)
    assert (done.returncode, done.stdout, done.stderr) == (0, "", "")
    assert any(w.endswith("checkpoint.json") for w in written), written
    if shape == "unnamed":
        assert holds_words(home, written), written


def build(base: Path, cwd: Path) -> tuple[list[str], subprocess.CompletedProcess]:
    """`synapt recall build --no-embeddings` typed by hand, in its own process, over one transcript."""
    home = base.parent
    source = home / "sources"
    source.mkdir(exist_ok=True)
    rows = [{"type": "user", "sessionId": "s-build", "uuid": "u0", "timestamp": "2026-01-01T00:00:00Z",
             "message": {"role": "user", "content": WORDS}},
            {"type": "assistant", "sessionId": "s-build", "uuid": "a0", "parentUuid": "u0",
             "timestamp": "2026-01-01T00:00:30Z",
             "message": {"role": "assistant", "content": [{"type": "text", "text": "an answer"}]}}]
    (source / "s-build.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    before = contents(home)
    run = (f"import sys; sys.argv = ['synapt', 'recall', 'build', '--no-embeddings', '--source', {str(source)!r}]; "
           "from synapt.cli import main; main()")
    done = subprocess.run([sys.executable, "-c", run], cwd=cwd, text=True, capture_output=True, timeout=300,
                          env=_env(base))
    written = changed(before, contents(home))
    print(f"ROW build in {cwd}: exit {done.returncode}, written {written}, stderr {done.stderr[-400:]!r}")
    return written, done


def test_build_typed_by_hand_under_a_no_writes_what_it_writes_without_one(base, home):
    # What still works by hand under a no: the README names `synapt recall build`.
    (base / "a").mkdir()
    (base / "b").mkdir()
    with_no, without = checkout(base / "a" / "repo"), checkout(base / "b" / "repo")
    say_no(with_no)
    written_no, done_no = build(base, with_no)
    written, done = build(base, without)
    assert (done_no.returncode, done.returncode) == (0, 0)
    assert any("recall.db" in w for w in written), written
    assert sorted(w.split("/", 2)[2] for w in written_no if w.startswith("work/a/")) == \
        sorted(w.split("/", 2)[2] for w in written if w.startswith("work/b/"))


# ---------------------------------------------------------------------------
# the memory sync at the start of the MCP server
# ---------------------------------------------------------------------------

def workspace_with_memory(folder: Path) -> Path:
    """A gr2 workspace in a checkout, and a memory file Claude Code wrote for it under HOME."""
    from synapt.recall.claude_memory_source import _claude_memory_dir

    checkout(folder)
    (folder / ".grip").mkdir()
    memory = _claude_memory_dir(folder)
    memory.mkdir(parents=True)
    (memory / "MEMORY.md").write_text(f"# Memory\n\n{WORDS}\n", encoding="utf-8")
    return memory


def server_start(base: Path, cwd: Path) -> tuple[list[str], subprocess.CompletedProcess]:
    """`synapt server` as a client starts it, in its own process; stdin at its end, so it stops after starting."""
    home = base.parent
    before = contents(home)
    run = "import sys; sys.argv = ['synapt', 'server']; from synapt.cli import main; main()"
    done = subprocess.run([sys.executable, "-c", run], cwd=cwd, stdin=subprocess.DEVNULL, text=True,
                          capture_output=True, timeout=300, env=_env(base))
    written = changed(before, contents(home))
    print(f"ROW server in {cwd}: exit {done.returncode}, stderr {done.stderr[-600:]!r}, written {written}")
    return written, done


needs_source_index = pytest.mark.skipif(not SOURCE_INDEX_SUPPORTED, reason="no memory sync on this platform")


@needs_source_index
def test_server_start_under_a_no_in_the_folder_syncs_no_memory(base, home):
    repo = base / "repo"
    workspace_with_memory(repo)
    no = say_no(repo)
    written, done = server_start(base, repo)
    assert done.stderr.splitlines().count(said(no)) == 1
    assert "[claude_memory]" not in done.stderr
    assert written == []


@needs_source_index
def test_server_start_under_a_no_at_the_top_syncs_no_memory_in_a_subfolder_with_its_own_store(base, home):
    repo = base / "repo"
    workspace_with_memory(repo)
    no = say_no(repo)
    seed_store(repo / "pkg")
    written, done = server_start(base, repo / "pkg")
    assert done.stderr.splitlines().count(said(no)) == 1
    assert "[claude_memory]" not in done.stderr
    assert written == []


@needs_source_index
def test_server_start_without_a_no_still_syncs_the_memory(base, home):
    repo = base / "repo"
    workspace_with_memory(repo)
    seed_store(repo / "pkg")
    written, done = server_start(base, repo / "pkg")
    assert "[claude_memory] complete: 1 file(s)" in done.stderr
    assert [w for w in written if w.endswith("source_index/claude_memory.db")], written

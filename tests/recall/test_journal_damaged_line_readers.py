"""A damaged journal line stops neither the index build, the enrichment nor an import.

The build, the enrichment and the merge of an imported journal each read
journal.jsonl on their own.  A line that is no UTF-8, JSON that is a list, an
entry whose time is a number, a list holding an item that is not text, or half
of an emoji alone (recall writes one from a text cut inside it) raised there
and ended the whole command.  The build and the enrichment now read through the
journal's own line reader, which passes over such a line, drops such an item
and reads the half as U+FFFD; the merge carries a line over as the bytes it is.
Each row checks that the good entry is still read.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from synapt.recall.archive import _merge_jsonl_lines
from synapt.recall.core import parse_journal_entries, project_worktree_dir
from synapt.recall.enrich import enrich_all, enrich_transcript_segments, iter_enrichable_entries
from synapt.recall.journal import JournalEntry

DAMAGED = {
    "no-utf8": b'{"timestamp": "2026-03-02T10:00:00Z", "session_id": "s-bad", "focus": "caf\xe9 beds"}',
    "json-list": b'["2026-03-02T10:00:00Z", "a list"]',
    "number-time": b'{"timestamp": 1772445600, "focus": "number time beds"}',
}

# Read, not passed over: half of an emoji alone is U+FFFD, in the session too.
HALF = (b'{"timestamp": "2026-03-02T08:00:00Z", "session_id": "s-half\\ud83d", "focus": "runner beans \\ud83d",'
        b' "done": ["staked the \\ude00 runner beans"], "files_modified": ["beds.md"]}')

# Read, not passed over: each list item that is not text is dropped.
NOT_TEXT = (b'{"timestamp": "2026-03-02T09:00:00Z", "session_id": "s-items", "focus": "items",'
            b' "done": ["kept item", 5, null, {"task": "a"}], "decisions": [[]],'
            b' "next_steps": [true, "water"], "files_modified": ["beds.md", 3], "git_log": [1.5]}')


def _line(**fields) -> bytes:
    return json.dumps(JournalEntry(**fields).to_dict()).encode()


GOOD = _line(timestamp="2026-03-01T10:00:00Z", session_id="s-good", focus="garden plan", done=["dug the beds"])
STUB = _line(timestamp="2026-03-01T11:00:00Z", session_id="s-stub", auto=True, files_modified=["beds.md"])


def _journal(path: Path, *lines: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\n".join(lines) + b"\n")
    return path


@pytest.mark.parametrize("kind", sorted(DAMAGED))
def test_build_reader_passes_over_a_damaged_line(tmp_path, kind):
    path = _journal(tmp_path / "journal.jsonl", DAMAGED[kind], GOOD)
    chunks = parse_journal_entries(path)
    assert [c.session_id for c in chunks] == ["s-good"]
    assert "dug the beds" in chunks[0].assistant_text


def test_build_reader_drops_items_that_are_not_text(tmp_path):
    path = _journal(tmp_path / "journal.jsonl", NOT_TEXT, GOOD)
    chunks = {c.session_id: c for c in parse_journal_entries(path)}
    assert sorted(chunks) == ["s-good", "s-items"]
    text = chunks["s-items"].assistant_text
    assert "Done: kept item" in text and "Next steps: water" in text and "Decisions" not in text
    assert chunks["s-items"].files_touched == ["beds.md"]


def test_build_reader_reads_half_an_emoji_as_u_fffd(tmp_path):
    path = _journal(tmp_path / "journal.jsonl", HALF, GOOD)
    chunks = {c.session_id: c for c in parse_journal_entries(path)}
    assert sorted(chunks) == ["s-good", "s-half\ufffd"]
    text = chunks["s-half\ufffd"].user_text + chunks["s-half\ufffd"].assistant_text
    assert "runner beans \ufffd" in text and "staked the \ufffd runner beans" in text


def test_enrichment_readers_pass_over_damaged_lines(tmp_path):
    project = tmp_path / "project"
    path = _journal(project_worktree_dir(project) / "journal.jsonl", *DAMAGED.values(), STUB, GOOD)
    assert [e.session_id for e in iter_enrichable_entries(path)] == ["s-stub"]
    with patch("synapt.recall._model_router.get_client", return_value=MagicMock()):
        assert enrich_all(project, dry_run=True) == 1  # the stub, nothing else
    transcript = tmp_path / "transcript.jsonl"
    transcript.write_bytes(b"")
    assert enrich_transcript_segments(transcript, project, dry_run=True) == 0


@pytest.mark.parametrize("flag", ["false", "true", 1], ids=repr)
def test_enrichment_reads_a_flag_as_the_journal_does(tmp_path, flag):
    # A line whose auto flag is not true counts as the session's manual entry,
    # so its stub is not enriched, as the tidy would remove it.
    project = tmp_path / "project"
    odd = json.dumps({"timestamp": "2026-03-01T12:00:00Z", "session_id": "s-stub",
                      "focus": "my own words", "auto": flag}).encode()
    path = _journal(project_worktree_dir(project) / "journal.jsonl", STUB, odd, GOOD)
    assert [e.session_id for e in iter_enrichable_entries(path)] == ["s-stub"]
    with patch("synapt.recall._model_router.get_client", return_value=MagicMock()):
        assert enrich_all(project, dry_run=True) == 0


def test_enrichment_readers_read_half_an_emoji_as_u_fffd(tmp_path):
    project = tmp_path / "project"
    stub = b'{"timestamp": "2026-03-02T08:00:00Z", "session_id": "s-half\\ud83d", "auto": true}'
    path = _journal(project_worktree_dir(project) / "journal.jsonl", stub, GOOD)
    assert [e.session_id for e in iter_enrichable_entries(path)] == ["s-half\ufffd"]
    with patch("synapt.recall._model_router.get_client", return_value=MagicMock()):
        assert enrich_all(project, dry_run=True) == 1


@pytest.mark.parametrize("journal", [True, False], ids=["journal", "channel"])
def test_merge_carries_a_line_that_is_no_utf8_once(tmp_path, journal):
    bad = DAMAGED["no-utf8"]
    other = b'{"timestamp": "2026-03-03T10:00:00Z", "focus": "\xff only here"}'
    src = _journal(tmp_path / "src.jsonl", bad, GOOD, STUB)
    dst = _journal(tmp_path / "dst.jsonl", GOOD, other)
    assert _merge_jsonl_lines(src, dst, journal=journal) == 2
    assert _merge_jsonl_lines(src, dst, journal=journal) == 0
    # Text mode writes the platform's line end: "\r\n" on Windows.
    assert dst.read_bytes().replace(b"\r\n", b"\n").split(b"\n") == [GOOD, other, bad, STUB, b""]


@pytest.mark.parametrize("journal", [True, False], ids=["journal", "channel"])
def test_merge_carries_lines_apart_only_in_which_half_they_hold(tmp_path, journal):
    other = HALF.replace(b"\\ud83d", b"\\ud83e")
    src = _journal(tmp_path / "src.jsonl", HALF, other, GOOD)
    dst = _journal(tmp_path / "dst.jsonl", GOOD)
    assert _merge_jsonl_lines(src, dst, journal=journal) == 2
    assert _merge_jsonl_lines(src, dst, journal=journal) == 0
    assert dst.read_bytes().replace(b"\r\n", b"\n").split(b"\n") == [GOOD, HALF, other, b""]


def test_entry_written_with_half_an_emoji_is_shown_at_session_start(tmp_path):
    """append_entry writes half an emoji as an escape; recall's own session start shows the entry."""
    import os
    import subprocess
    import sys

    import synapt.recall.journal as journal_mod

    project = tmp_path / "project"
    project.mkdir()
    subprocess.run(["git", "-C", str(project), "init", "-q"], check=True)
    path = journal_mod._journal_path(project)
    half = "bean beds \ud83d"
    journal_mod.append_entry(JournalEntry(timestamp="2026-03-02T10:00:00Z", session_id="s-half", focus=half,
                                          done=[half], next_steps=[half]), path)
    assert b"bean beds \\ud83d" in path.read_bytes()
    (entry,) = journal_mod._read_all_entries(path)
    read = "bean beds \ufffd"
    assert (entry.focus, entry.done, entry.next_steps) == (read, [read], [read])
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("SYNAPT_", "GRIPSPACE", "CLAUDE", "CODEX", "GIT_")) and k != "AGENT_NAME"}
    src = str(Path(journal_mod.__file__).resolve().parents[2])
    env.update(HOME=str(tmp_path / "home"), USERPROFILE=str(tmp_path / "home"), HF_HUB_OFFLINE="1",
               PYTHONPATH=src + os.pathsep + env.get("PYTHONPATH", ""))
    event = {"source": "startup", "session_id": "s-start", "cwd": str(project)}
    done = subprocess.run([sys.executable, "-m", "synapt.recall.cli", "hook", "session-start"], cwd=project,
                          env=env, input=json.dumps(event).encode(), capture_output=True, timeout=120)
    assert done.returncode == 0, done.stderr.decode("utf-8", "replace")[-2000:]
    out = done.stdout.decode("utf-8")
    assert "Last session (2026-03-02T10:00): bean beds \ufffd" in out
    assert out.count("  - bean beds \ufffd") == 2


def test_build_command_indexes_the_good_entry_beside_a_damaged_line(tmp_path):
    """recall's own build, in a child, with its real defaults: the journal entry is found after."""
    from _store_text import _COMMAND, _run, store_steps

    store = None
    for store in store_steps(tmp_path, "shed-label-xyz"):
        if store.steps and store.steps[-1].name == "journal":
            break
    assert [s.returncode for s in store.steps] == [0] * 5, [(s.name, s.stderr[-400:]) for s in store.steps]
    (path,) = store.store.glob("worktrees/*/journal.jsonl")
    path.write_bytes(DAMAGED["no-utf8"] + b"\n" + HALF + b"\n" + NOT_TEXT + b"\n"
                     + path.read_bytes())
    built = _run(store, "build-damaged", [*_COMMAND, "build", "--no-embeddings"], None)
    assert built.returncode == 0, built.stderr[-2000:]
    found = _run(store, "search-after", [*_COMMAND, "search", "planned the beds"], None)
    assert found.returncode == 0, found.stderr[-2000:]
    assert "planned the beds" in found.stdout
    for line in (DAMAGED["no-utf8"], HALF, NOT_TEXT):
        assert path.read_bytes().count(line) == 1
    items = _run(store, "search-items", [*_COMMAND, "search", "kept item"], None)
    assert items.returncode == 0, items.stderr[-2000:]
    assert "kept item" in items.stdout
    beans = _run(store, "search-half", [*_COMMAND, "search", "staked runner beans"], None)
    assert beans.returncode == 0, beans.stderr[-2000:]
    assert "staked the \ufffd runner beans" in beans.stdout

"""`recall why FILE:LINE`: blame joined to the sessions that touched the file near each blame commit.

Each row builds a real git repository with commits at fixed dates and a small TranscriptIndex whose chunks carry
``files_touched`` and fixed timestamps, so the join is checked end to end with no network and no stored index.
"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from synapt.recall import TranscriptChunk, TranscriptIndex
from synapt.recall.why import parse_target, why


def _git(repo: Path, *args: str, date: str | None = None) -> None:
    env = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_SYSTEM": os.devnull}
    if date:
        env["GIT_AUTHOR_DATE"] = date
        env["GIT_COMMITTER_DATE"] = date
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, env=env)


def _repo(tmp_path: Path) -> Path:
    """app.py: lines 1-2 written 2026-03-10, line 3 written 2026-03-20."""
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "config", "user.name", "Writer")
    _git(repo, "config", "user.email", "writer@example.invalid")
    (repo / "app.py").write_text("a = 1\nb = 2\n")
    _git(repo, "add", "app.py")
    _git(repo, "commit", "-q", "-m", "first", date="2026-03-10T12:00:00Z")
    (repo / "app.py").write_text("a = 1\nb = 2\nc = 3\n")
    _git(repo, "commit", "-q", "-am", "second", date="2026-03-20T12:00:00Z")
    return repo


def _chunk(cid: str, session: str, ts: str, files: list[str], text: str) -> TranscriptChunk:
    return TranscriptChunk(id=cid, session_id=session, timestamp=ts, turn_index=0, user_text=text,
                           assistant_text=f"reply to {text}", files_touched=files)


def _index() -> TranscriptIndex:
    return TranscriptIndex([
        _chunk("s1:t0", "session-near-first", "2026-03-10T09:00:00Z", ["src/app.py"], "why a and b are set"),
        _chunk("s2:t0", "session-near-second", "2026-03-20T15:00:00Z", ["src/app.py"], "adding c"),
        _chunk("s3:t0", "session-other-file", "2026-03-20T13:00:00Z", ["src/other.py"], "unrelated work"),
        _chunk("s4:t0", "session-far", "2026-04-30T09:00:00Z", ["src/app.py"], "much later edit"),
    ])


def test_parse_target_forms_and_refusals():
    assert parse_target("a/b.py:12") == ("a/b.py", 12, 12)
    assert parse_target("a/b.py:12-30") == ("a/b.py", 12, 30)
    for bad in ("a/b.py", "a/b.py:", "a/b.py:x", "a/b.py:0", "a/b.py:9-3"):
        with pytest.raises(ValueError):
            parse_target(bad)


def test_each_blame_commit_shows_only_sessions_inside_its_window(tmp_path):
    repo = _repo(tmp_path)
    (repo / "src").mkdir()
    _git(repo, "mv", "app.py", "src/app.py")
    _git(repo, "commit", "-q", "-m", "move", date="2026-03-25T12:00:00Z")
    text = why(_index(), repo, "src/app.py:1-3")
    assert "why a and b are set" in text
    assert "adding c" in text
    assert "unrelated work" not in text   # another file, same window
    assert "much later edit" not in text  # same file, outside every window


def test_a_window_with_no_session_is_printed_as_empty_not_filled(tmp_path):
    repo = _repo(tmp_path)
    index = TranscriptIndex([_chunk("s4:t0", "session-far", "2026-04-30T09:00:00Z", ["app.py"], "much later edit")])
    text = why(index, repo, "app.py:1-3")
    assert text.count("no recorded session with a touched file matching this path within 48 h of the commit") == 2
    assert "much later edit" not in text


def test_the_range_chooses_the_blame_commits(tmp_path):
    repo = _repo(tmp_path)
    one = why(_index(), repo, "app.py:3")      # line 3 only: the second commit
    assert "1 blame commit)" in one and "adding c" in one and "why a and b are set" not in one
    two = why(_index(), repo, "app.py:1-3")
    assert "2 blame commits)" in two


def test_no_index_says_so(tmp_path):
    repo = _repo(tmp_path)
    assert "no session index here" in why(None, repo, "app.py:1")


def test_a_range_starting_past_the_end_of_the_file_raises(tmp_path):
    repo = _repo(tmp_path)
    with pytest.raises(ValueError):
        why(_index(), repo, "app.py:9-12")


def test_the_window_is_a_parameter_not_a_constant(tmp_path):
    repo = _repo(tmp_path)
    index = TranscriptIndex([_chunk("s5:t0", "session-ten-days", "2026-03-30T12:00:00Z", ["app.py"], "ten days after")])
    assert "ten days after" not in why(index, repo, "app.py:3", window_hours=48)
    assert "ten days after" in why(index, repo, "app.py:3", window_hours=24 * 11)


def test_the_window_widens_on_both_sides(tmp_path):
    repo = _repo(tmp_path)
    index = TranscriptIndex([_chunk("s6:t0", "session-ten-days-before", "2026-03-10T12:00:00Z", ["app.py"], "ten days before")])
    assert "ten days before" not in why(index, repo, "app.py:3", window_hours=48)
    assert "ten days before" in why(index, repo, "app.py:3", window_hours=24 * 11)


def test_the_commit_time_is_printed_in_utc(tmp_path):
    repo = _repo(tmp_path)
    text = why(_index(), repo, "app.py:3")
    assert "2026-03-20 12:00 UTC" in text

def test_the_printed_line_says_match_not_touched_because_lookup_is_a_partial_path_match(tmp_path):
    repo = _repo(tmp_path)
    index = TranscriptIndex([_chunk("s7:t0", "session-other-dir", "2026-03-20T13:00:00Z", ["docs/app.py"], "same basename elsewhere")])
    text = why(index, repo, "app.py:3")
    assert "same basename elsewhere" in text            # the index's partial match does return it
    assert "whose touched files match this path" in text
    assert "touched this file" not in text


def test_a_negative_window_is_refused_not_printed(tmp_path):
    repo = _repo(tmp_path)
    with pytest.raises(ValueError):
        why(_index(), repo, "app.py:3", window_hours=-1)

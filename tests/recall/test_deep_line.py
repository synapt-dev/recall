"""A line that is nested too deep for json.loads is left out, and the rest of the session is read.

json.loads raises RecursionError for such a line, not JSONDecodeError. How deep is too deep depends on the
Python: about a thousand on 3.10 and 3.11, more than a hundred thousand on 3.14. DEEP is past all of them.
"""

from __future__ import annotations

import json

import pytest

from synapt.recall import codex, compaction, core
from synapt.recall.transcript_copy import take_in

DEEP = '{"type": "user", "cwd": "/deep", "more": ' + "[" * 400_000 + "]" * 400_000 + "}"


def _file(path, *lines, end="\n"):
    path.write_text("\n".join(x if isinstance(x, str) else json.dumps(x) for x in lines) + end, encoding="utf-8")
    return path


def _said(role, text):
    return {"type": role, "timestamp": "2026-03-01T10:00:00Z", "sessionId": "s1", "cwd": "/home/me/project",
            "message": {"role": role, "content": text if role == "user" else [{"type": "text", "text": text}]}}


META = {"type": "session_meta", "timestamp": "2026-03-01T10:00:00Z", "payload": {"id": "c1", "cwd": "/home/me/project"}}


def _codex(role, text):
    kind = "input_text" if role == "user" else "output_text"
    return {"type": "response_item", "timestamp": "2026-03-01T10:00:01Z",
            "payload": {"type": "message", "role": role, "content": [{"type": kind, "text": text}]}}


def test_the_line_is_too_deep_for_this_python():
    with pytest.raises(RecursionError):
        json.loads(DEEP)


def test_a_claude_session_is_read_past_it(tmp_path):
    path = _file(tmp_path / "s1.jsonl", _said("user", "the first question"), DEEP, _said("assistant", "the last answer"))
    (chunk,) = core.parse_transcript(path)
    assert (chunk.user_text, chunk.assistant_text) == ("the first question", "the last answer")


def test_a_codex_session_is_read_past_it(tmp_path):
    path = _file(tmp_path / "rollout-1.jsonl", META, _codex("user", "the first question"), DEEP,
                 _codex("assistant", "the last answer"))
    (chunk,) = codex.parse_codex_transcript(path)
    assert "the first question" in chunk.user_text and "the last answer" in chunk.assistant_text


def test_a_codex_file_that_begins_with_it_is_known(tmp_path):
    assert codex.is_codex_transcript(_file(tmp_path / "rollout-1.jsonl", DEEP, META))


def test_the_id_of_a_codex_session_is_found_past_it(tmp_path):
    assert codex.transcript_session_id(_file(tmp_path / "rollout-1.jsonl", DEEP, META)) == "c1"


def test_the_folder_of_a_codex_session_is_found_past_it(tmp_path):
    meta = {**META, "payload": {"id": "c1", "cwd": str(tmp_path)}}
    assert codex._session_cwd_uncached(_file(tmp_path / "rollout-1.jsonl", DEEP, meta)) == tmp_path.resolve()


def test_the_folder_of_a_claude_session_is_found_past_it(tmp_path):
    assert core._first_cwd(_file(tmp_path / "s1.jsonl", DEEP, _said("user", "hello"))) == "/home/me/project"


def test_a_summary_counts_only_when_no_such_line_parts_it_from_its_boundary(tmp_path):
    """What follows a line that cannot be read may be the user's own words, so it is not taken for a summary."""
    boundary = {"type": "system", "subtype": "compact_boundary"}
    first, second = (_said("user", f"{compaction._CLAUDE_PREFIX}\n\nSummary:\n{n}") for n in ("the first", "the second"))
    path = _file(tmp_path / "s1.jsonl", boundary, DEEP, first, boundary, second)
    assert [found["summary"] for found in compaction.extract_compaction_summaries(path)] == ["the second"]


def test_a_last_line_too_deep_to_compare_is_not_taken_for_a_cut_one(tmp_path):
    """A last line without an end may be half a line, which another file may hold whole. This one is not that."""
    here, there = tmp_path / "here", tmp_path / "there"
    here.mkdir(), there.mkdir()
    copy = _file(here / "s1.jsonl", _said("user", "hello"), DEEP, end="")
    other = _file(there / "s1.jsonl", _said("user", "hello"), _said("assistant", "another answer"))
    assert take_in(other, copy)
    kept = [p.read_text(encoding="utf-8") for p in sorted(here.glob("*.jsonl"))]
    assert len(kept) == 2
    assert any("[[[[" in text for text in kept) and any("another answer" in text for text in kept)

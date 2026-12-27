"""A search reads only the end of the running chat that the index does not hold yet, newest first.

Before, the whole chat was parsed at every search (a running chat grows, so a cache by size always
missed), and when the index held the chat at all the parse was thrown away: words typed a minute ago
were not found. Each row builds its store with recall's own refresh, then writes after it.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import pytest

from synapt.recall import live
from synapt.recall import query_freshness as qf
from synapt.recall.core import TranscriptIndex
from synapt.recall.query_freshness import QueryFreshnessPolicy, QueryFreshnessState, refresh_current_session
from synapt.recall.resume import CallerTranscript

SESSION = "bbbbbbbb-0000-4000-8000-000000000000"


def _line(kind: str, text: str, stamp: str, uuid: str) -> dict:
    content = text if kind == "user" else [{"type": "text", "text": text}]
    return {"type": kind, "message": {"role": kind, "content": content}, "sessionId": SESSION,
            "uuid": uuid, "timestamp": stamp}


def _turn(path: Path, user: str, assistant: str, minute: int, end: str = "\n", stream=None) -> None:  # noqa: ANN001
    lines = [_line("user", user, f"2026-08-30T10:{minute:02d}:00Z", f"u-{minute}"),
             _line("assistant", assistant, f"2026-08-30T10:{minute:02d}:30Z", f"a-{minute}")]
    data = "".join(json.dumps(line) + end for line in lines).encode("utf-8")
    if stream is not None:
        stream.write(data)
        stream.flush()
        return
    with path.open("ab") as out:
        out.write(data)


def _codex(stamp: str, role: str, text: str) -> str:
    kind = "input_text" if role == "user" else "output_text"
    return json.dumps({"timestamp": stamp, "type": "response_item",
                       "payload": {"role": role, "content": [{"type": kind, "text": text}]}}) + "\n"


def _policy() -> QueryFreshnessPolicy:
    return QueryFreshnessPolicy(age_threshold_seconds=0, byte_trigger=1, step_bytes=1024 * 1024,
                                byte_cap=32 * 1024 * 1024, wall_seconds=5)


def _bind(monkeypatch, path: Path) -> None:  # noqa: ANN001
    def sources(root):  # noqa: ANN001, ANN202
        stat = path.stat()
        return [CallerTranscript(SESSION, path, stat.st_mtime, stat.st_size, "2026-08-30T10:20:30Z")]

    monkeypatch.setattr(qf, "caller_transcripts", sources)
    monkeypatch.setattr(live, "latest_transcript_path", lambda *a, **k: str(path))


def _indexed(tmp_path: Path, monkeypatch, turns, *, name: str | None = None, end: str = "\n") -> tuple[Path, Path]:  # noqa: ANN001
    """A chat whose every turn so far the store holds, through recall's own refresh (the query tail)."""
    path = tmp_path / (name or f"{SESSION}.jsonl")
    for minute, (user, assistant) in enumerate(turns):
        _turn(path, user, assistant, minute, end=end)
    index_dir = tmp_path / "index"
    index_dir.mkdir(exist_ok=True)
    _bind(monkeypatch, path)
    result = refresh_current_session(index_dir, tmp_path, policy=_policy())
    assert result.state is QueryFreshnessState.REFRESHED, result
    return path, index_dir


def _search(index_dir: Path, query: str, **kwargs) -> str:
    index = TranscriptIndex.load(index_dir, use_embeddings=False)
    try:
        assert SESSION in index.sessions
        return live.search_live_transcript(query, index=index, min_score=0, **kwargs)
    finally:
        index._db.close()


OLD = [("we planned the garden beds", "beds planned"), ("lanternword one is the first", "noted")]


def test_words_after_the_indexed_byte_are_found_while_the_chat_is_in_the_index(tmp_path, monkeypatch):
    path, index_dir = _indexed(tmp_path, monkeypatch, OLD)
    _turn(path, "typed a minute ago: quillfenwick", "kept quillfenwick", 30)

    result = _search(index_dir, "quillfenwick")

    assert "quillfenwick" in result
    assert "--- [current session, not indexed yet]" in result


def test_the_whole_file_parser_is_not_called(tmp_path, monkeypatch):
    path, index_dir = _indexed(tmp_path, monkeypatch, OLD)
    _turn(path, "typed a minute ago: quillfenwick", "kept", 30)
    from synapt.recall import core

    real = core.parse_transcript
    whole = []

    def stand_in(p, *args, **kwargs):  # noqa: ANN001, ANN202
        if not kwargs.get("start_offset") and kwargs.get("stop_offset") is None:
            whole.append(p)
            raise AssertionError("the whole chat was parsed")
        return real(p, *args, **kwargs)

    monkeypatch.setattr(core, "parse_transcript", stand_in)

    result = _search(index_dir, "quillfenwick")

    assert whole == []
    assert "quillfenwick" in result


def test_a_found_line_goes_through_the_parser_and_its_masking(tmp_path, monkeypatch):
    secret = "gh" + "p_" + "A1b2C3d4" * 5
    path, index_dir = _indexed(tmp_path, monkeypatch, OLD)
    _turn(path, f"zephyrquill token {secret} here", "ok", 30)
    from synapt.recall.core import parse_transcript

    built = [c for c in parse_transcript(path) if "zephyrquill" in c.user_text]

    result = _search(index_dir, "zephyrquill")

    assert built and built[0].user_text in result
    assert secret not in result
    assert '"sessionId"' not in result and '"type"' not in result


def test_no_turn_stands_twice(tmp_path, monkeypatch):
    path, index_dir = _indexed(tmp_path, monkeypatch, OLD)
    _turn(path, "lanternword two is new", "noted", 30)

    result = _search(index_dir, "lanternword")

    assert "lanternword two" in result
    assert "lanternword one" not in result


def test_a_last_line_half_written_is_left_out(tmp_path, monkeypatch):
    path, index_dir = _indexed(tmp_path, monkeypatch, OLD)
    _turn(path, "whole turn quillfenwick", "kept", 30)
    with path.open("ab") as out:
        out.write(json.dumps(_line("user", "half quillfenwick halfword", "2026-08-30T10:31:00Z", "u-31"))[:60].encode())

    result = _search(index_dir, "quillfenwick")

    assert "whole turn quillfenwick" in result
    assert "halfword" not in result
    # A line with no line end yet is not taken, even when what is there reads whole, and one longer than a
    # block does not hide the whole lines before it.
    with path.open("ab") as out:
        out.write(b"\n" + json.dumps(_line("user", "unended quillfenwick " + "pad " * 40, "2026-08-30T10:32:00Z", "u-32")).encode())
    monkeypatch.setattr(live, "_BLOCK", 64)
    result = _search(index_dir, "quillfenwick")
    assert "unended quillfenwick" not in result and "whole turn quillfenwick" in result


def test_codex_chat_end_is_found_while_in_the_index(tmp_path, monkeypatch):
    path = tmp_path / "rollout-running.jsonl"
    path.write_text(
        json.dumps({"timestamp": "2026-08-30T10:20:00Z", "type": "session_meta", "payload": {"id": SESSION}}) + "\n"
        + _codex("2026-08-30T10:20:01Z", "user", "codex base turn")
        + _codex("2026-08-30T10:20:02Z", "assistant", "base answer"),
        encoding="utf-8",
    )
    index_dir = tmp_path / "index"
    index_dir.mkdir()
    _bind(monkeypatch, path)
    assert refresh_current_session(index_dir, tmp_path, policy=_policy()).state is QueryFreshnessState.REFRESHED
    with path.open("a", encoding="utf-8") as out:
        out.write(_codex("2026-08-30T10:21:01Z", "user", "codex quillfenwick turn"))
        out.write(_codex("2026-08-30T10:21:02Z", "assistant", "tail answer"))
    from synapt.recall import codex

    real = codex.parse_codex_transcript

    def stand_in(p, *args, **kwargs):  # noqa: ANN001, ANN202
        if not kwargs.get("start_offset") and kwargs.get("stop_offset") is None:
            raise AssertionError("the whole chat was parsed")
        return real(p, *args, **kwargs)

    monkeypatch.setattr(codex, "parse_codex_transcript", stand_in)

    result = _search(index_dir, "quillfenwick")

    assert "codex quillfenwick turn" in result
    assert "codex base turn" not in result


def _two_new(path: Path) -> None:
    _turn(path, "early quillfenwick", "a", 30)
    _turn(path, "late quillfenwick", "b", 40)


def test_after_holds_for_end_hits(tmp_path, monkeypatch):
    path, index_dir = _indexed(tmp_path, monkeypatch, OLD)
    _two_new(path)

    result = _search(index_dir, "quillfenwick", after="2026-08-30T10:35:00Z")

    assert "late quillfenwick" in result and "early quillfenwick" not in result


def test_before_holds_for_end_hits(tmp_path, monkeypatch):
    path, index_dir = _indexed(tmp_path, monkeypatch, OLD)
    _two_new(path)

    result = _search(index_dir, "quillfenwick", before="2026-08-30T10:35:00Z")

    assert "early quillfenwick" in result and "late quillfenwick" not in result


@pytest.mark.parametrize("max_sessions, shown", [(0, False), (1, True), (None, True)])
def test_max_sessions_counts_the_running_chat_as_one(tmp_path, monkeypatch, max_sessions, shown):
    from synapt.recall import server

    path, index_dir = _indexed(tmp_path, monkeypatch, OLD)
    _turn(path, "typed a minute ago: quillfenwick", "kept", 30)
    index = TranscriptIndex.load(index_dir, use_embeddings=False)
    monkeypatch.setattr(server, "_get_index", lambda: index)
    monkeypatch.setattr(server, "project_index_dir", lambda: index_dir)
    monkeypatch.setattr(server, "_query_freshness_line", lambda d: "")
    try:
        result = server.recall_search("quillfenwick", max_sessions=max_sessions)
    finally:
        index._db.close()

    assert ("not indexed yet" in result) is shown


def test_a_shorter_file_is_not_trusted(tmp_path, monkeypatch):
    path, index_dir = _indexed(tmp_path, monkeypatch, OLD + [("a long turn " + "pad " * 400, "x")])
    # The same file, cut short and written again: the indexed byte now lies past its end.
    with path.open("r+b") as out:
        out.truncate(0)
    _turn(path, "after the cut quillfenwick", "kept", 30)

    result = _search(index_dir, "quillfenwick")

    assert "after the cut quillfenwick" in result


def test_a_replaced_file_is_not_trusted(tmp_path, monkeypatch):
    path, index_dir = _indexed(tmp_path, monkeypatch, OLD)
    other = tmp_path / "other.jsonl"
    for minute, (user, assistant) in enumerate(OLD):
        _turn(other, user, assistant, minute)
    _turn(other, "lanternword two in the new file", "kept", 30)
    os.replace(other, path)

    result = _search(index_dir, "lanternword")

    assert "lanternword two" in result
    assert "lanternword one" not in result


def test_a_limit_says_how_far_back_it_looked(tmp_path, monkeypatch):
    path, index_dir = _indexed(tmp_path, monkeypatch, OLD)
    _turn(path, "oldest new quillfenwick", "a", 30)
    for minute in range(31, 50):
        _turn(path, f"filler turn {minute} " + "pad " * 50, "b", minute)
    monkeypatch.setattr(live, "_BLOCK", 512)
    monkeypatch.setattr(live, "TAIL_SCAN_BYTES", 1024)

    result = _search(index_dir, "quillfenwick")

    assert "oldest new quillfenwick" not in result
    assert "Not indexed yet: looked back to 2026-08-30 10:4" in result


def test_a_line_across_two_blocks_is_read_whole(tmp_path, monkeypatch):
    path, index_dir = _indexed(tmp_path, monkeypatch, OLD)
    _turn(path, "pad " * 40 + "quillfenwick" + " pad" * 40, "kept", 30)
    _turn(path, "a later turn " + "pad " * 30, "b", 31)
    monkeypatch.setattr(live, "_BLOCK", 97)

    result = _search(index_dir, "quillfenwick")

    assert "quillfenwick" in result


def test_a_word_across_two_blocks_is_found(tmp_path, monkeypatch):
    path, index_dir = _indexed(tmp_path, monkeypatch, OLD)
    _turn(path, "pad " * 60 + "quillfenwick" + " pad" * 60, "kept", 30)
    # Some of these sizes cut the word itself between two blocks.
    for block in range(40, 64):
        monkeypatch.setattr(live, "_BLOCK", block)
        assert "quillfenwick" in _search(index_dir, "quillfenwick"), block


def test_a_turn_longer_than_the_first_window_keeps_its_start(tmp_path, monkeypatch):
    path, index_dir = _indexed(tmp_path, monkeypatch, OLD)
    _turn(path, "turnstart marker", "first step", 30)
    with path.open("ab") as out:
        for n in range(6):
            stamp = f"2026-08-30T10:30:{40 + n}Z"
            out.write((json.dumps(_line("assistant", f"step {n} " + "pad " * 40, stamp, f"s-{n}")) + "\n").encode())
        out.write((json.dumps(_line("assistant", "quillfenwick at the end", "2026-08-30T10:30:50Z", "s-9")) + "\n").encode())
    monkeypatch.setattr(live, "_TURN_BACK", 128)

    result = _search(index_dir, "quillfenwick")

    assert "turnstart marker" in result and "quillfenwick at the end" in result


def test_the_rest_of_a_turn_whose_start_is_indexed_is_left_to_the_index(tmp_path, monkeypatch):
    path = tmp_path / f"{SESSION}.jsonl"
    with path.open("ab") as out:
        out.write((json.dumps(_line("user", "lanternword question", "2026-08-30T10:00:00Z", "u-0")) + "\n").encode())
    index_dir = tmp_path / "index"
    index_dir.mkdir()
    _bind(monkeypatch, path)
    assert refresh_current_session(index_dir, tmp_path, policy=_policy()).state is QueryFreshnessState.REFRESHED
    with path.open("ab") as out:
        out.write((json.dumps(_line("assistant", "continued lanternword answer", "2026-08-30T10:00:30Z", "a-0")) + "\n").encode())
    _turn(path, "lanternword new turn", "kept", 30)

    result = _search(index_dir, "lanternword")

    assert "lanternword new turn" in result
    assert "continued lanternword answer" not in result


def _rewrite_to_end_at(path: Path, observed: int, text: str, session: str = SESSION, more: str = "",
                       head: bytes = b"") -> bytes:
    """Bytes for the chat's place: *head*, then one line of *session* holding *text* that ends exactly at *observed*."""
    def line(pad: str) -> bytes:
        entry = _line("user", f"{text} {pad}", "2026-08-30T11:00:00Z", "u-rw")
        entry["sessionId"] = session
        return (json.dumps(entry) + "\n").encode()

    data = head + line("x" * (observed - len(head) - len(line(""))))
    assert len(data) == observed
    return data + more.encode()


def _observed(index_dir: Path) -> tuple[int, int]:
    from synapt.recall.sharded_db import ShardedRecallDB

    db = ShardedRecallDB.open(index_dir)
    try:
        cursor = db.load_query_tail_cursor_for_session(SESSION)
        return int(cursor["observed_complete_offset"]), int(cursor["source_size"])
    finally:
        db.close()



def test_a_file_cut_below_what_the_cursor_saw_is_not_trusted(tmp_path, monkeypatch):
    path = tmp_path / f"{SESSION}.jsonl"
    for minute, (user, assistant) in enumerate(OLD * 3):
        _turn(path, user, assistant, minute)
    index_dir = tmp_path / "index"
    index_dir.mkdir()
    _bind(monkeypatch, path)
    # A refresh stopped by its byte cap: the cursor saw the whole file and holds only its start.
    capped = QueryFreshnessPolicy(age_threshold_seconds=0, byte_trigger=1, step_bytes=400, byte_cap=400, wall_seconds=5)
    refresh_current_session(index_dir, tmp_path, policy=capped)
    observed, seen = _observed(index_dir)
    assert observed < seen
    # Written again in place: no longer than the cursor saw, yet not shorter than its byte.
    with path.open("r+b") as out:
        out.truncate(0)
        out.write(_rewrite_to_end_at(path, observed, "rewritten quillfenwick"))

    result = _search(index_dir, "quillfenwick")

    assert "rewritten quillfenwick" in result


def test_another_file_under_the_name_is_not_trusted(tmp_path, monkeypatch):
    path, index_dir = _indexed(tmp_path, monkeypatch, OLD)
    observed, _ = _observed(index_dir)
    other = tmp_path / "other.jsonl"
    other.write_bytes(_rewrite_to_end_at(path, observed, "replaced quillfenwick", more="\n"))
    os.replace(other, path)

    result = _search(index_dir, "quillfenwick")

    assert "replaced quillfenwick" in result


def test_a_line_of_another_chat_at_the_byte_is_not_trusted(tmp_path, monkeypatch):
    path, index_dir = _indexed(tmp_path, monkeypatch, OLD)
    observed, seen = _observed(index_dir)
    # Written again in place, its first line still of this chat: the line ending at the byte is another chat's.
    head = (json.dumps(_line("user", "first", "2026-08-30T10:00:00Z", "u-0")) + "\n").encode()
    with path.open("r+b") as out:
        out.truncate(0)
        out.write(_rewrite_to_end_at(path, observed, "foreign quillfenwick", session="cccccccc-0000-4000-8000-000000000000",
                                     more="\n" * (seen - observed + 1), head=head))

    result = _search(index_dir, "quillfenwick")

    assert "foreign quillfenwick" in result


def test_the_time_limit_holds_and_says_so(tmp_path, monkeypatch):
    path, index_dir = _indexed(tmp_path, monkeypatch, OLD)
    _turn(path, "newest quillfenwick", "a", 30)
    monkeypatch.setattr(live, "TAIL_SCAN_SECONDS", 0)
    monkeypatch.setattr(live, "_BLOCK", 64)

    result = _search(index_dir, "quillfenwick")

    # One whole line is read (the newest answer), then the time is up.
    assert "newest quillfenwick" not in result
    assert "Not indexed yet: looked back to 2026-08-30 10:30" in result


def test_found_while_another_handle_writes(tmp_path, monkeypatch):
    path, index_dir = _indexed(tmp_path, monkeypatch, OLD)
    with path.open("ab") as writer:
        _turn(path, "written through an open handle quillfenwick", "kept", 30, stream=writer)
        result = _search(index_dir, "quillfenwick")

    assert "open handle quillfenwick" in result


def test_crlf_line_ends(tmp_path, monkeypatch):
    path, index_dir = _indexed(tmp_path, monkeypatch, OLD, end="\r\n")
    _turn(path, "crlf turn quillfenwick", "kept", 30, end="\r\n")

    result = _search(index_dir, "quillfenwick")

    assert "crlf turn quillfenwick" in result


def test_callers_real_settings(tmp_path, monkeypatch):
    """recall_search with no setting changed: the chat partly indexed, the newest turn typed just now."""
    from synapt.recall import core, server

    home, project = tmp_path / "home", tmp_path / "project"
    project.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.chdir(project)
    folder = core.claude_project_folders()[0]
    folder.mkdir(parents=True)
    path = folder / f"{SESSION}.jsonl"
    # A chat in use: its indexed turns are minutes old, so the refresh in front of the search leaves the gap.
    with path.open("a", encoding="utf-8") as out:
        for n, (user, assistant) in enumerate(OLD):
            stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() - 120 + n))
            out.write(json.dumps(_line("user", user, stamp, f"u-{n}")) + "\n")
            out.write(json.dumps(_line("assistant", assistant, stamp, f"a-{n}")) + "\n")
    index_dir = server.project_index_dir()
    index_dir.mkdir(parents=True)
    from synapt.recall.resume import caller_transcripts

    assert caller_transcripts(project)[0].path == path
    assert refresh_current_session(index_dir, project, policy=_policy()).state is QueryFreshnessState.REFRESHED
    now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    with path.open("a", encoding="utf-8") as out:
        out.write(json.dumps(_line("user", "typed just now quillfenwick", now, "u-now")) + "\n")
    server._invalidate_cache()

    result = server.recall_search("quillfenwick")

    assert "typed just now quillfenwick" in result
    assert "not indexed yet" in result


def test_the_refresh_waits_only_briefly_for_the_prefix_proof(tmp_path, monkeypatch):
    path, index_dir = _indexed(tmp_path, monkeypatch, OLD)
    _turn(path, "a new turn", "kept", 30)
    real = qf._prefix_digest
    calls = []

    def slow(p, end):  # noqa: ANN001, ANN202
        calls.append(end)
        time.sleep(1.5)
        return real(p, end)

    monkeypatch.setattr(qf, "_prefix_digest", slow)

    began = time.monotonic()
    first = refresh_current_session(index_dir, tmp_path, policy=_policy())
    waited = time.monotonic() - began

    assert waited < 1.0
    assert first.state is QueryFreshnessState.PARTIAL and first.reason == "prefix_proof_pending"
    time.sleep(2.0)
    second = refresh_current_session(index_dir, tmp_path, policy=_policy())
    assert second.state is QueryFreshnessState.REFRESHED
    assert second.observed_complete_offset == path.stat().st_size
    assert len(calls) == 1


def test_a_proof_does_not_outlive_a_change_before_the_byte(tmp_path, monkeypatch):
    path, index_dir = _indexed(tmp_path, monkeypatch, OLD)
    _turn(path, "a new turn", "kept", 30)
    real = qf._prefix_digest
    calls = []

    def slow(p, end):  # noqa: ANN001, ANN202
        calls.append(end)
        time.sleep(0.5)
        return real(p, end)

    monkeypatch.setattr(qf, "_prefix_digest", slow)
    assert refresh_current_session(index_dir, tmp_path, policy=_policy()).reason == "prefix_proof_pending"
    time.sleep(1.0)
    # The proof stands now. The same file, the same size, a word changed inside what the index holds.
    data = bytearray(path.read_bytes())
    at = data.index(b"lanternword")
    data[at:at + 11] = b"LANTERNWORD"
    with path.open("r+b") as out:
        out.write(bytes(data))

    refresh_current_session(index_dir, tmp_path, policy=QueryFreshnessPolicy(
        age_threshold_seconds=0, byte_trigger=1, wall_seconds=5, prefix_wait_seconds=2))

    assert len(calls) == 2

"""What was said just before a compaction is shown after it.

The words are not lost at a compaction: they stand in the client's own chat
file, whose path the client hands to the SessionStart hook. What was missing
is somebody who shows them. A start with ``source: compact`` used to return
before doing anything, so the agent woke into the client's summary alone and
the person's last words (often the very order being worked on) were gone from
its view. These rows drive the real ``cmd_hook`` over made-up chat files.

The PreCompact half: the hook took its project from the process folder, so a
session that had run ``cd sub`` rebuilt nothing and left no row, and the
rebuild's progress went to stdout, which Claude Code hands to the summarizer
as instructions.
"""
from __future__ import annotations

import io
import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from synapt.recall import cli
from synapt.recall.config import clear_config_cache
from synapt.recall.session_start import CLIENT_HOOK_LIMIT_CHARS, chars

REPO = Path(__file__).resolve().parents[2]
SUMMARY = (
    "This session is being continued from a previous conversation that ran "
    "out of context. The summary below covers the earlier portion of the "
    "conversation.\n\nSummary:\nThe client's own summary text."
)


@pytest.fixture(autouse=True)
def _isolated_home(tmp_path, monkeypatch):
    home = tmp_path / "home"
    (home / ".synapt").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    # Windows: expanduser reads USERPROFILE, not HOME.
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.delenv("CLAUDE_PROJECT_DIR", raising=False)
    monkeypatch.delenv("CODEX_THREAD_ID", raising=False)
    clear_config_cache()
    yield home
    clear_config_cache()


def _ts(minute: int, second: int = 0) -> str:
    return f"2026-03-04T05:{minute:02d}:{second:02d}.000Z"


def person(text, minute, second=0):
    return {"type": "user", "message": {"role": "user", "content": text},
            "timestamp": _ts(minute, second), "sessionId": "s-made-up"}


def agent(text, minute, second=0):
    return {"type": "assistant", "timestamp": _ts(minute, second), "sessionId": "s-made-up",
            "message": {"role": "assistant", "content": [{"type": "text", "text": text}]}}


def tool_use(minute):
    return {"type": "assistant", "timestamp": _ts(minute), "message": {"role": "assistant", "content": [
        {"type": "tool_use", "id": "t1", "name": "Bash", "input": {"command": "ls"}}]}}


def tool_result(text, minute):
    return {"type": "user", "timestamp": _ts(minute), "message": {"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": "t1", "content": text}]}}


def boundary(minute, second=0):
    return {"type": "system", "subtype": "compact_boundary", "content": "Conversation compacted",
            "timestamp": _ts(minute, second), "compactMetadata": {"trigger": "auto", "preTokens": 1}}


def summary(minute, second=0):
    return {"type": "user", "isCompactSummary": True, "timestamp": _ts(minute, second),
            "message": {"role": "user", "content": SUMMARY}}


def write_chat(path: Path, rows, end: str = "\n") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        for row in rows:
            f.write((row if isinstance(row, str) else json.dumps(row)) + end)
    return path


def start(monkeypatch, capsys, chat: Path | str | None, source="compact"):
    payload = {"hook_event_name": "SessionStart", "source": source, "session_id": "s-made-up"}
    if chat is not None:
        payload["transcript_path"] = str(chat)
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(payload)))
    with patch.object(cli, "_spawn_session_start_catchup") as catchup, \
         patch.object(cli, "generate_startup_context") as context:
        cli.cmd_hook(type("A", (), {"event": "session-start"})())
    catchup.assert_not_called()
    context.assert_not_called()
    return capsys.readouterr().out


def _chat_with_new_boundary(tmp_path):
    return write_chat(tmp_path / "chat.jsonl", [
        person("OLDWORD before the previous compaction", 1),
        boundary(2), summary(2),
        person("first order after the first compaction: PELICAN", 3),
        tool_use(4), tool_result("TOOLNOISE output of ls", 4),
        agent("an agent reply in the middle", 5),
        person("second order: HERON, and keep the tests red first", 6),
        agent("AGENTLAST my last words before the compaction", 7),
        person("LASTMINUTE: one more thing, said seconds before", 7, 50),
        boundary(8), summary(8),
    ])


# --- R3: the start after a compaction shows what was said before it ---------

def test_r3_compact_start_prints_the_words_before_the_boundary(tmp_path, monkeypatch, capsys):
    chat = _chat_with_new_boundary(tmp_path)
    out = start(monkeypatch, capsys, chat)
    assert out.splitlines()[0].startswith("recall: what was said before this compaction")
    assert "not a new instruction" in out.splitlines()[0]
    assert "first order after the first compaction: PELICAN" in out
    assert "second order: HERON, and keep the tests red first" in out
    assert "AGENTLAST my last words before the compaction" in out
    assert "an agent reply in the middle" not in out, "only the agent's last text is shown"
    assert "TOOLNOISE" not in out and "The client's own summary text" not in out
    assert _ts(7, 50) in out, "the block names the time of the newest message"
    assert chars(out) <= CLIENT_HOOK_LIMIT_CHARS


def test_r3_last_minute_words_before_the_boundary_are_there(tmp_path, monkeypatch, capsys):
    out = start(monkeypatch, capsys, _chat_with_new_boundary(tmp_path))
    assert "LASTMINUTE: one more thing, said seconds before" in out
    assert out.index("HERON") < out.index("LASTMINUTE"), "oldest first, newest last"


def test_r3_boundary_not_yet_written(tmp_path, monkeypatch, capsys):
    """The other order: the start runs before the new boundary reaches the file."""
    chat = write_chat(tmp_path / "chat.jsonl", [
        person("OLDWORD before the previous compaction", 1),
        boundary(2), summary(2),
        person("first order: PELICAN", 3),
        agent("AGENTLAST still working", 4),
        person("LASTMINUTE said just now", 5),
    ])
    out = start(monkeypatch, capsys, chat)
    assert "first order: PELICAN" in out and "LASTMINUTE said just now" in out
    assert "AGENTLAST still working" in out
    assert "OLDWORD" not in out


def test_r3_no_boundary_anywhere(tmp_path, monkeypatch, capsys):
    chat = write_chat(tmp_path / "chat.jsonl", [person("only order: PELICAN", 1), agent("AGENTLAST", 2)])
    out = start(monkeypatch, capsys, chat)
    assert "only order: PELICAN" in out and "AGENTLAST" in out


def test_r3_kept_rows_after_the_boundary_are_not_printed_again(tmp_path, monkeypatch, capsys):
    """A marker without preservedMessages (an older client): kept rows after it are matched by text."""
    chat = write_chat(tmp_path / "chat.jsonl", [
        person("first order: PELICAN", 3),
        person("KEPTROW said while the summary was being written", 6),
        boundary(8), summary(8),
        person("KEPTROW said while the summary was being written", 6),
    ])
    out = start(monkeypatch, capsys, chat)
    assert "first order: PELICAN" in out
    assert "KEPTROW" not in out


# --- K: the marker names what is kept (compactMetadata.preservedMessages.uuids) -----
# Read on real markers (Claude Code 2.1.355): in a session that simply went on, the kept rows stand
# BEFORE the marker and are not written again; in a file made when a session was resumed as a copy,
# they stand AFTER it. The ids say which rows they are, wherever they stand.

def with_id(row, uuid):
    return {**row, "uuid": uuid}


def kept_boundary(minute, uuids, second=0):
    row = boundary(minute, second)
    row["compactMetadata"] = {"trigger": "auto", "preTokens": 1,
                              "preservedSegment": {"headUuid": uuids[0], "tailUuid": uuids[-1]},
                              "preservedMessages": {"uuids": list(uuids)}}
    return row


def attachment(minute, second=0):
    return {"type": "attachment", "timestamp": _ts(minute, second), "attachment": {"type": "hook"}}


def test_k1_went_on_kept_rows_before_the_marker_are_not_printed_again(tmp_path, monkeypatch, capsys):
    chat = write_chat(tmp_path / "chat.jsonl", [
        with_id(person("first order: PELICAN", 3), "u1"),
        with_id(agent("AGENTBEFORE my last words that were summarized", 4), "u2"),
        with_id(person("KEPTPERSON said in the kept part", 6), "u3"),
        with_id(agent("KEPTAGENT still in view after the summary", 7), "u4"),
        kept_boundary(8, ["u3", "u4"]), summary(8), attachment(8), attachment(8, 1),
    ])
    out = start(monkeypatch, capsys, chat)
    assert "first order: PELICAN" in out
    assert "AGENTBEFORE my last words that were summarized" in out, "the agent's last text before headUuid"
    assert "KEPTPERSON" not in out and "KEPTAGENT" not in out, "kept rows are still in view"


def test_k2_resumed_copy_kept_rows_after_the_marker_by_id_not_text(tmp_path, monkeypatch, capsys):
    """A summarized message with the same words as a kept one is still shown: ids decide, not text."""
    chat = write_chat(tmp_path / "chat.jsonl", [
        with_id(person("yes, go on", 3), "u1"),
        with_id(agent("AGENTBEFORE summarized", 4), "u2"),
        kept_boundary(8, ["k1", "k2"]), summary(8),
        with_id(person("yes, go on", 6), "k1"),
        with_id(agent("KEPTAGENT kept as it was", 7), "k2"),
    ])
    out = start(monkeypatch, capsys, chat)
    assert "yes, go on" in out and _ts(3) in out, "the summarized message is shown"
    assert _ts(6) not in out and "KEPTAGENT" not in out
    assert "AGENTBEFORE summarized" in out


def test_k3_field_not_a_list_falls_back_to_the_rule_as_built(tmp_path, monkeypatch, capsys):
    chat = write_chat(tmp_path / "chat.jsonl", [
        with_id(person("first order: PELICAN", 3), "u1"),
        with_id(person("KEPTROW said while the summary was being written", 6), "u3"),
        dict(boundary(8), compactMetadata={"preservedMessages": {"uuids": "u3"}}), summary(8),
        with_id(person("KEPTROW said while the summary was being written", 6), "u3"),
    ])
    out = start(monkeypatch, capsys, chat)
    assert "first order: PELICAN" in out
    assert "KEPTROW" not in out


def test_k4_new_marker_not_yet_written_says_kept_is_unknown(tmp_path, monkeypatch, capsys):
    chat = write_chat(tmp_path / "chat.jsonl", [
        person("OLDWORD before the previous compaction", 1),
        kept_boundary(2, ["u0"]), summary(2),
        person("first order: PELICAN", 3),
        person("LASTMINUTE said just now", 5),
    ])
    out = start(monkeypatch, capsys, chat)
    assert "first order: PELICAN" in out and "LASTMINUTE said just now" in out
    lines = [l for l in out.splitlines() if "not yet" in l]
    assert len(lines) == 1 and "kept" in lines[0], out


def test_k4_unknown_line_stays_when_the_message_is_cut(tmp_path, monkeypatch, capsys):
    chat = write_chat(tmp_path / "chat.jsonl", [
        kept_boundary(1, ["u0"]), summary(1),
        person("HEAD " + "é" * 30_000 + " TAIL", 2),
    ])
    out = start(monkeypatch, capsys, chat)
    assert chars(out) <= CLIENT_HOOK_LIMIT_CHARS and "cut" in out
    assert len([l for l in out.splitlines() if "not yet" in l]) == 1


def test_k4_marker_in_the_file_no_unknown_line(tmp_path, monkeypatch, capsys):
    out = start(monkeypatch, capsys, _chat_with_new_boundary(tmp_path))
    assert "not yet" not in out


def test_r3b_words_before_the_previous_compaction_are_not_printed(tmp_path, monkeypatch, capsys):
    out = start(monkeypatch, capsys, _chat_with_new_boundary(tmp_path))
    assert "OLDWORD" not in out


def test_r3d_policy_off_prints_nothing(tmp_path, monkeypatch, capsys):
    config = type("Config", (), {"get_session_start_continuity": lambda self: "off"})()
    with patch("synapt.recall.config.load_config", return_value=config):
        out = start(monkeypatch, capsys, _chat_with_new_boundary(tmp_path))
    assert out == ""


def test_r3e_no_path_prints_nothing(tmp_path, monkeypatch, capsys):
    assert start(monkeypatch, capsys, None) == ""


def test_r3e_empty_chat_prints_nothing(tmp_path, monkeypatch, capsys):
    chat = tmp_path / "empty.jsonl"
    chat.write_bytes(b"")
    assert start(monkeypatch, capsys, chat) == ""


def test_r3e_missing_chat_says_so_in_one_line(tmp_path, monkeypatch, capsys):
    gone = tmp_path / "gone.jsonl"
    out = start(monkeypatch, capsys, gone)
    assert len(out.strip().splitlines()) == 1
    assert str(gone) in out and "not found" in out


# --- R5: masked as the chat copies are --------------------------------------

def test_r5_secret_is_masked(tmp_path, monkeypatch, capsys):
    key = "ghp_" + "Q" * 36
    chat = write_chat(tmp_path / "chat.jsonl", [person(f"use this key {key} for the run", 1), boundary(2)])
    out = start(monkeypatch, capsys, chat)
    assert "use this key" in out
    assert key not in out and "[REDACTED" in out


# --- R8: inside the client's limit, oldest left out first -------------------

def test_r8_many_messages_oldest_left_out_with_count_and_path(tmp_path, monkeypatch, capsys):
    rows = [person(f"MSG{i:03d} " + "w" * 400, 10 + i // 60, i % 60) for i in range(60)]
    chat = write_chat(tmp_path / "chat.jsonl", rows + [boundary(30)])
    out = start(monkeypatch, capsys, chat)
    assert chars(out) <= CLIENT_HOOK_LIMIT_CHARS
    assert "MSG059" in out and "MSG000" not in out
    kept = sum(f"MSG{i:03d}" in out for i in range(60))
    assert f"{60 - kept} older message(s) left out" in out
    assert str(chat) in out


def test_r8_one_long_message_is_cut_inside_the_limit(tmp_path, monkeypatch, capsys):
    chat = write_chat(tmp_path / "chat.jsonl", [person("HEAD " + "é" * 30_000 + " TAIL", 1), boundary(2)])
    out = start(monkeypatch, capsys, chat)
    assert chars(out) <= CLIENT_HOOK_LIMIT_CHARS
    assert "HEAD " in out and "cut" in out and str(chat) in out


# --- R7: a big chat file is read from its end, in bounded memory ------------

# Peak Python allocation during the read (tracemalloc), in KiB. The process high-water mark is no use here:
# importing recall already peaks above what the read needs, so its growth reads 0 whatever the reader does.
_RSS_PROBE = (
    "import sys, time, tracemalloc\n"
    "from synapt.recall import compact_start\n"
    "tracemalloc.start()\n"
    "t = time.time()\n"
    "out = compact_start.render_before_compaction(sys.argv[1])\n"
    "took = time.time() - t\n"
    "peak = tracemalloc.get_traced_memory()[1] // 1024\n"
    "print(peak, took, 'LASTWORDS' in out)\n"
)


@pytest.mark.parametrize("shape", ["one_long_line_last", "many_lines"])
def test_r7_big_chat_bounded(tmp_path, shape):
    chat = tmp_path / "big.jsonl"
    block = json.dumps(tool_result("x" * (1 << 20), 1)) + "\n"
    with open(chat, "w", encoding="utf-8") as f:
        f.write(json.dumps(person("OLDEST", 0)) + "\n")
        if shape == "many_lines":
            for _ in range(96):
                f.write(block)
            f.write(json.dumps(person("LASTWORDS here", 2)) + "\n")
        else:
            f.write(json.dumps(person("LASTWORDS here", 2)) + "\n")
            f.write("{" + "y" * (40 << 20))  # one 40 MiB line with no newline, worst shape
    proc = subprocess.run(
        [sys.executable, "-c", _RSS_PROBE, str(chat)], capture_output=True, text=True, timeout=120,
        env={**__import__("os").environ, "PYTHONPATH": str(REPO / "src")},
    )
    assert proc.returncode == 0, proc.stderr
    peak_kib, took, found = proc.stdout.split()
    assert found == "True", "the words of the last lines are missing"
    assert int(peak_kib) < 32 * 1024, f"the read held {peak_kib} KiB at its peak"
    assert float(took) < 10


def test_r7_read_limit_is_named(tmp_path):
    from synapt.recall import compact_start
    chat = write_chat(tmp_path / "chat.jsonl", [person(f"EARLY{i} " + "z" * 200, 1, i) for i in range(20)]
                      + [person("LASTWORDS here", 2)])
    found = compact_start.read_before_compaction(chat, limit=1000, block=64)
    out = compact_start.render(found, str(chat), CLIENT_HOOK_LIMIT_CHARS)
    assert "LASTWORDS here" in out and "EARLY0 " not in out
    assert "Older messages were not read" in out and str(chat) in out


# --- R11: Windows line ends and the client's counting -----------------------

def test_r11_crlf_lines_and_unicode_separators(tmp_path, monkeypatch, capsys):
    chat = write_chat(tmp_path / "chat.jsonl", [
        person("line one still the same message: PELICAN", 1), boundary(2),
    ], end="\r\n")
    out = start(monkeypatch, capsys, chat)
    assert "still the same message: PELICAN" in out


# --- R13: Codex, its own file, its smaller limit -----------------------------

def _codex(kind, msg, minute):
    return {"timestamp": _ts(minute), "type": "event_msg", "payload": {"type": kind, "message": msg}}


def test_r13_codex_rollout_inside_its_limit(tmp_path, monkeypatch, capsys):
    rows = [{"timestamp": _ts(0), "type": "session_meta", "payload": {"id": "c-made-up"}},
            _codex("user_message", "OLDWORD", 1),
            {"timestamp": _ts(2), "type": "compacted", "payload": {"message": ""}}]
    rows += [_codex("user_message", f"CMSG{i:02d} " + "v" * 300, 3 + i) for i in range(20)]
    rows += [_codex("agent_message", "AGENTLAST codex reply", 30),
             {"timestamp": _ts(31), "type": "compacted", "payload": {"message": ""}}]
    chat = write_chat(tmp_path / "rollout-made-up.jsonl", rows)
    out = start(monkeypatch, capsys, chat)
    assert chars(out) <= 3000
    assert "CMSG19" in out and "AGENTLAST codex reply" in out
    assert "OLDWORD" not in out and "older message(s) left out" in out


# --- R4, R9: the hook before a compaction ------------------------------------

class _Rec:
    def __init__(self):
        self.built = []

    def build(self, project, **kw):
        self.built.append(project)
        print("Archived 1 new transcript(s)")  # the real rebuild prints its progress
        return None


@pytest.fixture
def precompact(tmp_path, monkeypatch):
    root = tmp_path / "proj"
    sub = root / "sub"
    sub.mkdir(parents=True)
    rec = _Rec()
    monkeypatch.setattr(cli, "project_transcript_dirs",
                        lambda project: [tmp_path] if Path(project).resolve() == root.resolve() else [])
    monkeypatch.setattr(cli, "project_index_dir", lambda project: tmp_path / "index")
    monkeypatch.setattr(cli, "_refuse_if_index_disagrees_with_source", lambda *a, **k: None)
    monkeypatch.setattr(cli, "_configure_codex_cwd_cache", lambda *a, **k: None)
    monkeypatch.setattr(cli, "_archive_and_build", rec.build)
    monkeypatch.setattr(cli, "_sync_after_rebuild", lambda project: None)
    monkeypatch.setattr(cli, "_precompact_journal_write", lambda project: None)
    import synapt.recall.channel as channel
    monkeypatch.setattr(channel, "channel_heartbeat", lambda *a, **k: None, raising=False)
    monkeypatch.setattr(cli, "_host_synapt_dir", lambda: tmp_path / "hostsynapt")
    monkeypatch.setenv("SYNAPT_RECALL_MEM_FAKE", "100:7168:20.0:9")
    rec.root, rec.sub = root, sub
    return rec


def _precompact(monkeypatch, payload: dict):
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(payload)))
    cli.cmd_hook(type("A", (), {"event": "precompact"})())


def _rows(store_parent: Path):
    return [json.loads(line) for p in store_parent.rglob("hook-runs.jsonl")
            for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_r4_subfolder_uses_claude_project_dir(precompact, monkeypatch):
    monkeypatch.chdir(precompact.sub)
    monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(precompact.root))
    _precompact(monkeypatch, {"hook_event_name": "PreCompact", "cwd": str(precompact.sub)})
    assert [Path(p).resolve() for p in precompact.built] == [precompact.root.resolve()]
    assert any(r.get("event") == "precompact" for r in _rows(precompact.root))


def test_r4b_no_env_payload_cwd_used(precompact, monkeypatch):
    monkeypatch.chdir(precompact.sub)
    _precompact(monkeypatch, {"hook_event_name": "PreCompact", "cwd": str(precompact.root)})
    assert [Path(p).resolve() for p in precompact.built] == [precompact.root.resolve()]


def test_r4c_nothing_to_rebuild_still_leaves_a_row_and_a_line(precompact, monkeypatch, capsys):
    monkeypatch.chdir(precompact.sub)
    _precompact(monkeypatch, {"hook_event_name": "PreCompact", "cwd": str(precompact.sub)})
    assert precompact.built == []
    assert "no transcripts" in capsys.readouterr().err
    rows = [r for r in _rows(precompact.sub.parent.parent) if r.get("event") == "precompact"]
    assert rows, "the hook left without a row"


def test_r4d_no_store_minted_in_the_subfolder(precompact, monkeypatch):
    monkeypatch.chdir(precompact.sub)
    monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(precompact.root))
    _precompact(monkeypatch, {"hook_event_name": "PreCompact", "cwd": str(precompact.sub)})
    assert not (precompact.sub / ".synapt").exists()


def test_r9_precompact_stdout_is_empty(precompact, monkeypatch, capsys):
    monkeypatch.chdir(precompact.root)
    _precompact(monkeypatch, {"hook_event_name": "PreCompact"})
    assert precompact.built
    out = capsys.readouterr()
    assert out.out == "", f"PreCompact stdout steers the client's summary: {out.out!r}"
    assert "Archived 1 new transcript(s)" in out.err


# --- R10: installs made before, and the plugins ------------------------------

def test_r10_installer_adds_compact_and_keeps_the_users_hooks(tmp_path):
    settings_dir = tmp_path / ".claude"
    settings_dir.mkdir()
    own = {"matcher": "startup", "hooks": [{"type": "command", "command": "echo mine"}]}
    (settings_dir / "settings.json").write_text(json.dumps({"hooks": {"SessionStart": [
        own,
        {"matcher": "startup|resume|clear|fork", "hooks": [
            {"type": "command", "command": "synapt recall hook session-start", "timeout": 60}]},
    ]}}))
    with patch("synapt.recall.cli.Path.home", return_value=tmp_path):
        cli._install_global_hooks()
    groups = json.loads((settings_dir / "settings.json").read_text())["hooks"]["SessionStart"]
    ours = [g["matcher"] for g in groups for h in g["hooks"] if h["command"] == "synapt recall hook session-start"]
    assert len(ours) == 1 and "compact" in ours[0].split("|")
    assert own in groups


@pytest.mark.parametrize("plugin", ["claude-plugin", "codex-plugin"])
def test_r10_plugin_hooks_run_after_a_compaction(plugin):
    hooks = json.loads((REPO / plugin / "hooks" / "hooks.json").read_text())["hooks"]
    assert "compact" in hooks["SessionStart"][0]["matcher"].split("|")


def _notice(tmp_path, monkeypatch, matcher):
    settings = tmp_path / "home" / ".claude" / "settings.json"
    settings.parent.mkdir(parents=True, exist_ok=True)
    settings.write_text(json.dumps({"hooks": {"SessionStart": [{"matcher": matcher, "hooks": [
        {"type": "command", "command": "synapt recall hook session-start"}]}]}}))
    return cli._compact_matcher_notice()


def test_r10b_startup_notice_when_compact_is_missing(tmp_path, monkeypatch):
    line = _notice(tmp_path, monkeypatch, "startup|resume|clear|fork")
    assert line and "synapt recall setup --install-hooks" in line and "compaction" in line


def test_r10b_no_notice_when_compact_is_there(tmp_path, monkeypatch):
    assert _notice(tmp_path, monkeypatch, "startup|resume|clear|compact|fork") is None

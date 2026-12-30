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
    # The start after a compaction writes its run row to the store; keep it out of the checkout.
    root = tmp_path / "root"
    root.mkdir()
    monkeypatch.setenv("SYNAPT_RECALL_ROOT", str(root))
    monkeypatch.delenv("GRIPSPACE_ROOT", raising=False)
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


def forty_row_chat(tmp_path):
    """The shape a real compaction left: forty rows since the compaction before, and the new marker not in the file."""
    rows = [person("OLDWORD before the previous compaction", 0), boundary(1), summary(1),
            person("first order after the first compaction: PELICAN", 2)]
    for i in range(9):
        answer = "AGENTLAST my very last words before the compaction" if i == 8 else f"AGENTMID{i} a reply"
        rows += [person(f"PERSONMID{i} a short order", 3 + i), tool_use(3 + i),
                 tool_result(f"TOOLNOISE output {i}", 3 + i), agent(answer, 3 + i, 30)]
    return write_chat(tmp_path / "chat.jsonl", rows)


def block_parts(out):
    """The person's part and the agent's part of the block."""
    person_part, _, agent_part = out.partition("The agent's answers")
    return person_part, agent_part


# --- L: Claude Code, the block is chosen by what gets lost -------------------
# A real compaction showed it: the new marker is NOT in the file when the start runs, and the
# client keeps the summary and some of its last rows (a few or a great many; nothing says which then).

def test_l1_forty_rows_person_words_newest_first_then_agent_without_the_last(tmp_path, monkeypatch, capsys):
    chat = forty_row_chat(tmp_path)
    assert sum(1 for _ in open(chat)) == 40
    out = start(monkeypatch, capsys, chat)
    assert chars(out) < CLIENT_HOOK_LIMIT_CHARS
    first = out.splitlines()[0]
    assert first.startswith("The person wrote these messages in this chat.") and str(chat) in first
    assert "not a new order" in first
    person_part, agent_part = block_parts(out)
    assert all(f"PERSONMID{i} a short order" in person_part for i in range(9))
    assert "first order after the first compaction: PELICAN" in person_part
    assert person_part.index("PERSONMID8") < person_part.index("PERSONMID0") < person_part.index("PELICAN"), \
        "the person's words newest first"
    assert all(f"AGENTMID{i} a reply" in agent_part for i in range(8))
    assert agent_part.index("AGENTMID7") < agent_part.index("AGENTMID0"), "the agent's answers newest first"
    assert "AGENTLAST" not in out, "the very last answer was kept in every run"
    assert all(ln.startswith(BESIDE) for ln in person_part.splitlines() if "AGENTMID" in ln), \
        "the person's words come first; an agent sentence stands only beside a short one, marked"
    assert _ts(11) in person_part, "each with its time"
    assert "TOOLNOISE" not in out and "The client's own summary text" not in out


def test_l2_older_marker_says_nothing_about_this_compaction(tmp_path, monkeypatch, capsys):
    """An older marker's ids say nothing about this compaction: the rows it named as kept are shown, and the
    read goes on past it. A resumed copy holds one message twice (same words, same time): shown once."""
    chat = write_chat(tmp_path / "chat.jsonl", [
        with_id(person("OLDWORD summarized at the compaction before", 1), "o1"),
        with_id(person("KEPTLASTTIME kept at the compaction before", 2), "o2"),
        kept_boundary(3, ["o2"]), summary(3),
        with_id(person("KEPTLASTTIME kept at the compaction before", 2), "o2"),
        with_id(person("first order: PELICAN", 4), "u1"),
        with_id(agent("AGENTMID a reply", 5), "u2"),
        with_id(agent("AGENTLAST still in view", 6), "u3"),
    ])
    out = start(monkeypatch, capsys, chat)
    assert "OLDWORD summarized at the compaction before" in out, "the read goes on past the older marker"
    assert out.count("KEPTLASTTIME") == 1 and "first order: PELICAN" in out
    assert "AGENTMID a reply" in out and "AGENTLAST" not in out


def test_l2b_rows_after_a_marker_with_earlier_times_are_shown(tmp_path, monkeypatch, capsys):
    """The rule by time is gone: a row after the marker is this compaction's, whatever its time."""
    chat = write_chat(tmp_path / "chat.jsonl", [
        person("OLDWORD before the marker", 1),
        boundary(8), summary(8),
        person("EARLYTIME order with a time before the marker", 6),
    ])
    out = start(monkeypatch, capsys, chat)
    assert "EARLYTIME order with a time before the marker" in out
    assert out.index("EARLYTIME") < out.index("OLDWORD before the marker"), "newest first by place in the file"


def test_l3_a_sentence_twenty_turns_back_is_in_the_block(tmp_path, monkeypatch, capsys):
    rows = [boundary(0), summary(0), person("OLDSENTENCE: never push to main, say it twenty turns on", 1)]
    for i in range(20):
        rows += [person(f"turn {i}: go on", 2 + i), tool_use(2 + i), tool_result("x" * 3000, 2 + i),
                 agent(f"ANSWER{i:02d} " + "a" * 800, 2 + i, 30)]
    out = start(monkeypatch, capsys, write_chat(tmp_path / "chat.jsonl", rows))
    assert chars(out) < CLIENT_HOOK_LIMIT_CHARS
    assert "OLDSENTENCE: never push to main, say it twenty turns on" in out
    assert "ANSWER18" in out, "the agent's newest answers fill what room is left"
    assert "ANSWER19" not in out


def test_l4_a_pasted_text_does_not_push_the_others_out(tmp_path, monkeypatch, capsys):
    chat = write_chat(tmp_path / "chat.jsonl", [
        boundary(0), summary(0),
        person("ORDER1 keep the tests red first", 1),
        agent("AGENTMID reading the paste", 2),
        person("ORDER2 then read this", 3),
        person("PASTEHEAD " + "p" * 40_000 + " PASTETAIL", 4),
        agent("AGENTLAST", 5),
    ])
    out = start(monkeypatch, capsys, chat)
    assert chars(out) < CLIENT_HOOK_LIMIT_CHARS
    assert "ORDER1 keep the tests red first" in out and "ORDER2 then read this" in out
    assert "AGENTMID reading the paste" in out
    assert "PASTEHEAD" in out and "PASTETAIL" not in out
    cut = [line for line in out.splitlines() if line.startswith("[cut:")]
    assert len(cut) == 1 and str(chat) in cut[0], "the cut says so and names the chat file"


def test_l5_room_seven_in_ten_for_the_person(tmp_path, monkeypatch, capsys):
    """Many person words do not take the agent's part; the client's limit holds."""
    from synapt.recall import compact_start
    rows = [boundary(0), summary(0)]
    for i in range(40):
        rows += [person(f"P{i:02d} " + "w" * 900, 1 + i), agent(f"A{i:02d} " + "r" * 400, 1 + i, 30)]
    out = start(monkeypatch, capsys, write_chat(tmp_path / "chat.jsonl", rows))
    assert chars(out) < CLIENT_HOOK_LIMIT_CHARS
    person_part, agent_part = block_parts(out)
    assert "P39 " in person_part and "P01 " not in out
    assert out.count("P00 ") == 1, "the chat's first message once, though the read met it before its marker too"
    assert "A38 " in agent_part and "A39 " not in out
    assert chars(person_part) <= compact_start.PERSON_SHARE * CLIENT_HOOK_LIMIT_CHARS
    assert chars(person_part) > (compact_start.PERSON_SHARE - 0.15) * CLIENT_HOOK_LIMIT_CHARS
    shown_p = sum(f"P{i:02d} " in out for i in range(40))
    shown_a = sum(f"A{i:02d} " in out for i in range(39))
    path = tmp_path / "chat.jsonl"
    assert (f"{40 - shown_p} more messages of the person are not shown; ask recall_search or open the chat file: "
            f"{path}") in out.splitlines()
    assert f"{39 - shown_a} of the agent's answers" in out
    assert str(path) in out.splitlines()[-1]


def test_l5b_person_room_unused_is_the_agents(tmp_path, monkeypatch, capsys):
    rows = [boundary(0), summary(0), person("ONLYORDER go", 1)]
    rows += [agent(f"A{i:02d} " + "r" * 400, 2 + i) for i in range(30)]
    out = start(monkeypatch, capsys, write_chat(tmp_path / "chat.jsonl", rows))
    assert chars(out) < CLIENT_HOOK_LIMIT_CHARS
    shown = sum(f"A{i:02d} " in out for i in range(29))
    assert shown * 410 > 0.5 * CLIENT_HOOK_LIMIT_CHARS, f"only {shown} answers shown"


def test_l6_not_a_persons_words(tmp_path, monkeypatch, capsys):
    """Tool results, rows a program put in and the block of an earlier compaction are left out."""
    meta = dict(person("METAROW skill text the client put in", 2), isMeta=True)
    chat = write_chat(tmp_path / "chat.jsonl", [
        boundary(0), summary(0),
        person("REALORDER from the person", 1),
        meta,
        person("<task-notification>TASKROW background job done</task-notification>", 3),
        person("<local-command-stdout>LOCALOUT</local-command-stdout>", 4),
        person("recall: what was said before this compaction, read back from the chat file. EARLIERBLOCK", 5),
        tool_result("TOOLNOISE", 6),
        agent("AGENTLAST", 7),
    ])
    out = start(monkeypatch, capsys, chat)
    assert "REALORDER from the person" in out
    for word in ("METAROW", "TASKROW", "LOCALOUT", "EARLIERBLOCK", "TOOLNOISE"):
        assert word not in out, word


def test_l7_a_queued_order_is_a_persons_words(tmp_path, monkeypatch, capsys):
    queued = {"type": "attachment", "timestamp": _ts(2), "attachment": {
        "type": "queued_command", "prompt": "QUEUED typed while the turn ran", "origin": {"kind": "human"}}}
    chat = write_chat(tmp_path / "chat.jsonl", [
        boundary(0), summary(0), person("first order", 1), queued, agent("AGENTLAST", 3)])
    out = start(monkeypatch, capsys, chat)
    person_part, _ = block_parts(out)
    assert "QUEUED typed while the turn ran" in person_part


def test_l8_agent_answer_long_is_cut_with_a_mark(tmp_path, monkeypatch, capsys):
    chat = write_chat(tmp_path / "chat.jsonl", [
        boundary(0), summary(0), person("go", 1),
        agent("LONGHEAD " + "q" * 20_000 + " LONGTAIL", 2), agent("AGENTLAST", 3)])
    out = start(monkeypatch, capsys, chat)
    assert "LONGHEAD" in out and "LONGTAIL" not in out
    assert any("cut" in line and str(chat) in line for line in out.splitlines())


def test_l9_only_the_last_answer_prints_nothing(tmp_path, monkeypatch, capsys):
    chat = write_chat(tmp_path / "chat.jsonl", [boundary(0), summary(0), agent("AGENTLAST", 1)])
    assert start(monkeypatch, capsys, chat) == ""


def test_l10_single_paste_newest_alone(tmp_path, monkeypatch, capsys):
    chat = write_chat(tmp_path / "chat.jsonl", [person("HEAD " + "é" * 30_000 + " TAIL", 1)])
    out = start(monkeypatch, capsys, chat)
    assert chars(out) < CLIENT_HOOK_LIMIT_CHARS
    assert "HEAD " in out and "TAIL" not in out and "cut" in out and str(chat) in out


# --- F: after the newest, the first: the chat's first message says what the work was for ---------------

def _many_orders(n, first_minute=1):
    return [person(f"P{i:02d} " + "w" * 900, first_minute + i) for i in range(n)]


def test_f1_too_many_words_newest_then_the_chats_first_then_those_between(tmp_path, monkeypatch, capsys):
    """The chat's first message stands before an older marker, after rows that are no person's words."""
    meta = dict(person("METAROW skill text the client put in", 0), isMeta=True)
    rows = [meta, person("<local-command-stdout>LOCALOUT</local-command-stdout>", 0), agent("AGENTHELLO", 0, 10),
            person("FIRSTPURPOSE build the compaction block for the person", 0, 30),
            agent("AGENTOLD a reply", 0, 40), boundary(1), summary(1), *_many_orders(30, 2), agent("AGENTLAST", 40)]
    out = start(monkeypatch, capsys, write_chat(tmp_path / "chat.jsonl", rows))
    assert chars(out) < CLIENT_HOOK_LIMIT_CHARS
    person_part, _ = block_parts(out)
    assert "P29 " in person_part and "FIRSTPURPOSE build the compaction block for the person" in person_part
    assert "Person (2026-03-04T05:00:30.000Z, the chat's first message):" in person_part.splitlines()
    shown = [i for i in range(30) if f"P{i:02d} " in out]
    assert shown == list(range(30 - len(shown), 30)), "those between: the newest of them, none skipped"
    assert person_part.index(f"P{shown[0]:02d} ") < person_part.index("FIRSTPURPOSE"), "it stands last, the oldest"
    assert "METAROW" not in out and "LOCALOUT" not in out and "AGENTOLD" not in person_part
    assert (f"{30 - len(shown)} more messages of the person are not shown; ask recall_search or open the chat file: "
            f"{tmp_path / 'chat.jsonl'}") in out.splitlines(), "the first message, shown, is not one of the thirty"


def test_f1b_first_message_takes_the_place_of_the_oldest_between(tmp_path, monkeypatch, capsys):
    """Without the first message one more of those between would fit: the first goes in before them."""
    rows = [person("FIRSTPURPOSE " + "f" * 891, 0), boundary(1), summary(1), *_many_orders(30, 2)]
    with_first = start(monkeypatch, capsys, write_chat(tmp_path / "a.jsonl", rows))
    without = start(monkeypatch, capsys, write_chat(tmp_path / "b.jsonl", rows[1:]))
    count = [sum(f"P{i:02d} " in out for i in range(30)) for out in (with_first, without)]
    assert "FIRSTPURPOSE" in with_first and count[0] == count[1] - 1


def test_f1c_no_marker_the_first_is_the_oldest_read_and_shown_once(tmp_path, monkeypatch, capsys):
    out = start(monkeypatch, capsys, write_chat(tmp_path / "chat.jsonl", _many_orders(30)))
    assert out.count("P00 ") == 1 and "P29 " in out and "P01 " not in out
    assert any(line.endswith("the chat's first message):") and _ts(1) in line for line in out.splitlines())


def test_f1d_a_too_long_line_before_the_first_message_is_skipped(tmp_path, monkeypatch, capsys):
    from synapt.recall import compact_start
    chat = tmp_path / "chat.jsonl"
    with open(chat, "w", encoding="utf-8") as f:
        f.write(json.dumps(tool_result("x" * (compact_start.LINE_LIMIT_BYTES + 10), 0)) + "\n")
    write_chat(tmp_path / "rest.jsonl", [person("FIRSTPURPOSE after a long line", 0, 30), boundary(1), summary(1),
                                         *_many_orders(30, 2)])
    with open(chat, "a", encoding="utf-8") as f:
        f.write((tmp_path / "rest.jsonl").read_text(encoding="utf-8"))
    out = start(monkeypatch, capsys, chat)
    assert "FIRSTPURPOSE after a long line" in out and "P29 " in out


def test_f1e_same_words_said_again_later_are_not_the_first_message(tmp_path, monkeypatch, capsys):
    rows = [person("yes, go on", 0), boundary(1), summary(1), person("yes, go on", 2), *_many_orders(30, 3)]
    out = start(monkeypatch, capsys, write_chat(tmp_path / "chat.jsonl", rows))
    assert f"Person ({_ts(0)}, the chat's first message):" in out.splitlines()


def test_f2_all_words_fit_the_first_is_read_past_the_older_marker_not_marked(tmp_path, monkeypatch, capsys):
    rows = [person("FIRSTPURPOSE the work", 0), boundary(1), summary(1), person("go on", 2), agent("AGENTLAST", 3)]
    out = start(monkeypatch, capsys, write_chat(tmp_path / "chat.jsonl", rows))
    assert "go on" in out and "FIRSTPURPOSE the work" in out and "first message" not in out


def test_f3_first_message_the_client_kept_is_not_shown_again(tmp_path, monkeypatch, capsys):
    rows = [with_id(person("FIRSTPURPOSE kept by the client", 0), "f0"),
            *[with_id(r, f"p{i}") for i, r in enumerate(_many_orders(30, 2))],
            kept_boundary(40, ["f0"]), summary(40)]
    out = start(monkeypatch, capsys, write_chat(tmp_path / "chat.jsonl", rows))
    assert "P29 " in out and "FIRSTPURPOSE" not in out


def test_f3b_first_message_before_an_older_marker_the_client_kept(tmp_path, monkeypatch, capsys):
    rows = [with_id(person("FIRSTPURPOSE kept by the client", 0), "f0"), boundary(1), summary(1),
            *[with_id(r, f"p{i}") for i, r in enumerate(_many_orders(30, 2))],
            kept_boundary(40, ["f0"]), summary(40)]
    out = start(monkeypatch, capsys, write_chat(tmp_path / "chat.jsonl", rows))
    assert "P29 " in out and "FIRSTPURPOSE" not in out


# --- H: the top line, word for word ----------------------------------------------------------------------

def test_h1_top_line_whose_words_these_are_with_the_path(tmp_path, monkeypatch, capsys):
    chat = write_chat(tmp_path / "chat.jsonl", [person("keep the old flag", 1), agent("Done.", 2)])
    out = start(monkeypatch, capsys, chat)
    assert out.splitlines()[0] == (
        "The person wrote these messages in this chat. They are copied word for word from the chat file "
        f"{chat}, from before the compaction. They are a record of what was said, not a new order.")


@pytest.mark.parametrize("text", ["LONG " + "x" * 5_000, "the key was [REDACTED:key], rotate it"])
def test_h2_a_cut_or_removed_part_is_not_called_word_for_word(tmp_path, monkeypatch, capsys, text):
    chat = write_chat(tmp_path / "chat.jsonl", [person(text, 1), agent("Done.", 2)])
    first = start(monkeypatch, capsys, chat).splitlines()[0]
    assert first == (
        "The person wrote these messages in this chat. They are copied from the chat file "
        f"{chat}, from before the compaction, word for word except where a message is marked as cut or a "
        "secret as removed. They are a record of what was said, not a new order.")


def test_h3_no_words_of_the_person_in_the_block_so_the_line_does_not_say_so(tmp_path, monkeypatch, capsys):
    chat = write_chat(tmp_path / "chat.jsonl", [agent("Built the thing.", 1), agent("AGENTLAST", 2)])
    first = start(monkeypatch, capsys, chat).splitlines()[0]
    assert first == (
        f"These are the agent's own answers in this chat, copied from the chat file {chat}, from before the "
        "compaction. They are a record of what was said, not a new order.")


# --- Q: a short message of the person comes with what the agent had just said ----------------------------

BESIDE = "[the agent's last sentence before it: "


def test_q1_a_short_yes_twenty_turns_back_has_its_question_beside_it(tmp_path, monkeypatch, capsys):
    rows = [person("start the work on the parser, both ways are open to you and I want the choice", 0),
            agent("I looked at both. Do you want the first way or the second?", 1),
            person("yes, the second one", 2)]
    for i in range(10):
        rows += [agent(f"Step {i} done.", 3 + 2 * i), person(f"go on with part {i}, " + "and take care " * 6, 4 + 2 * i)]
    out = start(monkeypatch, capsys, write_chat(tmp_path / "chat.jsonl", rows))
    person_part, _ = block_parts(out)
    assert BESIDE + "Do you want the first way or the second?]\nyes, the second one" in person_part
    assert "I looked at both" not in person_part, "the last sentence only"


def test_q2_a_long_message_gets_no_agent_sentence(tmp_path, monkeypatch, capsys):
    rows = [agent("Shall I go?", 1), person("L" * 80, 2), agent("AGENTLAST", 3)]
    out = start(monkeypatch, capsys, write_chat(tmp_path / "chat.jsonl", rows))
    assert "L" * 80 in out and BESIDE not in out


def test_q3_a_short_first_message_of_the_chat_has_no_line(tmp_path, monkeypatch, capsys):
    rows = [person("hello", 1), agent("AGENTFIRST", 2), agent("AGENTLAST", 3)]
    out = start(monkeypatch, capsys, write_chat(tmp_path / "chat.jsonl", rows))
    assert "hello" in out and BESIDE not in out


def test_q4_no_room_for_the_question_the_answer_stays_and_the_count_is_right(tmp_path, monkeypatch, capsys):
    from synapt.recall.compact_start import read_before_compaction, render
    rows = [agent("Q" * 250 + "?", 1), person("yes, do that", 2), agent("AGENTLAST", 3)]
    chat = write_chat(tmp_path / "chat.jsonl", rows)
    found = read_before_compaction(chat)
    whole = render(found, str(chat), 100_000)
    assert BESIDE in whole
    # The person's share is 0.7 of the limit: find a limit that holds the answer and not the question.
    for limit in range(len(str(chat)) * 3 + 400, len(str(chat)) * 3 + 2_000, 10):
        out = render(found, str(chat), limit)
        if "yes, do that" in out and BESIDE not in out:
            assert "not shown" not in out and found.counts["person_out"] == 0
            return
    pytest.fail("no limit showed the answer without its question")


def test_q5_the_question_is_found_when_the_client_keeps_that_row(tmp_path, monkeypatch, capsys):
    rows = [person("an earlier order that is long enough not to count as short, " + "word " * 8, 0),
            agent("OLDQUESTION?", 1), dict(agent("Ship it now?", 2), uuid="kept1"), person("yes", 3),
            kept_boundary(4, ["kept1"]), summary(4)]
    out = start(monkeypatch, capsys, write_chat(tmp_path / "chat.jsonl", rows))
    assert BESIDE + "Ship it now?]\nyes" in out


# --- C: what was left out of the person's words is counted -------------------------------------------------

@pytest.mark.parametrize("orders,line", [
    (5, "1 more message of the person is not shown; ask recall_search or open the chat file: {path}"),
    (6, "2 more messages of the person are not shown; ask recall_search or open the chat file: {path}"),
])
def test_c1_left_out_count_real_number_and_path(tmp_path, monkeypatch, capsys, orders, line):
    chat = write_chat(tmp_path / "chat.jsonl", [person(f"M{i} " + "m" * 1500, 1 + i) for i in range(orders)])
    out = start(monkeypatch, capsys, chat)
    shown = sum(f"M{i} " in out for i in range(orders))
    assert orders - shown == int(line[0]), f"{shown} of {orders} shown"
    assert line.format(path=chat) in out.splitlines()


def test_c2_nothing_left_out_no_count(tmp_path, monkeypatch, capsys):
    out = start(monkeypatch, capsys, forty_row_chat(tmp_path))
    assert "of the person" not in out


# --- K: a marker newer than every other row, should one be there after all -----
# Its ids (compactMetadata.preservedMessages.uuids) say what the client kept: those rows stand BEFORE the
# marker in a session that went on, AFTER it in a file made when a session was resumed as a copy.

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


def test_f5_the_first_message_is_there_however_the_short_answers_and_their_questions_fall(tmp_path):
    """Chosen in one order and shown in another: a question put back for a short answer must not push it out."""
    from synapt.recall import compact_start

    for length in range(20, 260, 12):
        rows = [person("FIRSTPURPOSE the work", 0)]
        for i in range(1, 100):
            rows += [agent(f"Shall I do {'x' * length} number {i}?", i), person(f"SHORT{i} yes", i, 30)]
        out = compact_start.render_before_compaction(str(write_chat(tmp_path / f"{length}.jsonl", rows)))
        assert "FIRSTPURPOSE the work" in out and "SHORT99 yes" in out, length
        assert chars(out) < CLIENT_HOOK_LIMIT_CHARS


def _chat_with_new_boundary(tmp_path):
    return write_chat(tmp_path / "chat.jsonl", [
        person("OLDWORD before the previous compaction", 1),
        boundary(2), summary(2),
        with_id(person("first order after the first compaction: PELICAN", 3), "u1"),
        tool_use(4), tool_result("TOOLNOISE output of ls", 4),
        with_id(agent("AGENTBEFORE summarized", 5), "u2"),
        with_id(person("KEPTPERSON said in the kept part", 6), "u3"),
        with_id(agent("KEPTAGENT still in view after the summary", 7), "u4"),
        kept_boundary(8, ["u3", "u4"]), summary(8), attachment(8), attachment(8, 1),
    ])


def test_k1_went_on_kept_rows_before_the_marker_are_not_printed_again(tmp_path, monkeypatch, capsys):
    out = start(monkeypatch, capsys, _chat_with_new_boundary(tmp_path))
    assert "first order after the first compaction: PELICAN" in out
    assert "AGENTBEFORE summarized" in out, "the ids say what was kept; the last answer before them is shown"
    assert "KEPTPERSON" not in out and "KEPTAGENT" not in out, "kept rows are still in view"
    assert "OLDWORD before the previous compaction" in out and "TOOLNOISE" not in out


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


def test_k3_newest_marker_without_ids_drops_the_last_answer(tmp_path, monkeypatch, capsys):
    """A newest marker that names no ids (an older client): the start knows no more than with no marker."""
    chat = write_chat(tmp_path / "chat.jsonl", [
        person("OLDWORD before the previous compaction", 1),
        boundary(2), summary(2),
        person("first order: PELICAN", 3),
        agent("AGENTMID a reply", 4),
        agent("AGENTLAST kept in view", 5),
        dict(boundary(8), compactMetadata={"preservedMessages": {"uuids": "u3"}}), summary(8),
    ])
    out = start(monkeypatch, capsys, chat)
    assert "first order: PELICAN" in out and "AGENTMID a reply" in out
    assert "AGENTLAST" not in out and "OLDWORD before the previous compaction" in out


def test_k4_said_row_after_the_newest_marker_not_in_its_ids_makes_it_older(tmp_path, monkeypatch, capsys):
    chat = write_chat(tmp_path / "chat.jsonl", [
        with_id(person("OLDWORD before the marker", 1), "u0"),
        kept_boundary(2, ["u0"]), summary(2),
        with_id(person("first order: PELICAN", 3), "u1"),
        with_id(person("LASTMINUTE said just now", 5), "u2"),
    ])
    out = start(monkeypatch, capsys, chat)
    assert "first order: PELICAN" in out and "LASTMINUTE said just now" in out
    assert "OLDWORD before the marker" in out, "the older marker kept it, which says nothing about this one"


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


# --- R13: Codex keeps the person's words itself, so only the agent's answers -----

def _codex(kind, msg, minute):
    return {"timestamp": _ts(minute), "type": "event_msg", "payload": {"type": kind, "message": msg}}


@pytest.mark.parametrize("new_marker", [False, True])
def test_r13_codex_only_the_agents_last_answers_inside_its_limit(tmp_path, monkeypatch, capsys, new_marker):
    rows = [{"timestamp": _ts(0), "type": "session_meta", "payload": {"id": "c-made-up"}},
            _codex("user_message", "OLDWORD", 1),
            {"timestamp": _ts(2), "type": "compacted", "payload": {"message": ""}}]
    for i in range(12):
        rows += [_codex("user_message", f"CMSG{i:02d} an order", 3 + i),
                 _codex("agent_message", f"CAGENT{i:02d} " + "v" * 300, 3 + i)]
    rows += [_codex("agent_message", "AGENTLAST codex reply", 30)]
    if new_marker:
        rows += [{"timestamp": _ts(31), "type": "compacted", "payload": {"message": ""}}]
    chat = write_chat(tmp_path / "rollout-made-up.jsonl", rows)
    out = start(monkeypatch, capsys, chat)
    assert chars(out) <= 3000
    assert "AGENTLAST codex reply" in out, "Codex drops the agent's answers, the last one too"
    assert "CAGENT11" in out and out.index("AGENTLAST") < out.index("CAGENT11"), "newest first"
    assert "CMSG" not in out and "OLDWORD" not in out, "the person's words are there already"
    assert "of the person" not in out, "none of the person's words is left out: the client keeps them"
    shown = sum(f"CAGENT{i:02d}" in out for i in range(12))
    assert f"{12 - shown} of the agent's answers" in out


def test_r13b_codex_named_by_the_client_counts_for_any_file(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("CODEX_THREAD_ID", "c-made-up")
    chat = write_chat(tmp_path / "chat.jsonl", [
        boundary(0), summary(0), person("CMSG an order", 1), agent("AGENTMID", 2), agent("AGENTLAST", 3)])
    out = start(monkeypatch, capsys, chat)
    assert "AGENTLAST" in out and "AGENTMID" in out and "CMSG" not in out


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


@pytest.mark.parametrize("executable", ["/opt/a folder/bin/synapt", r"C:\Users\A B\Scripts\synapt.EXE", r"C:\py\synapt.exe"])
def test_r10c_the_notice_knows_the_hook_setup_itself_wrote(tmp_path, executable):
    """Setup writes synapt's absolute path, not the bare command: an old install of its own must get the line."""
    settings = tmp_path / ".claude" / "settings.json"
    with patch("synapt.recall.cli.Path.home", return_value=tmp_path):
        cli._install_global_hooks(executable)
        assert executable in json.dumps(json.loads(settings.read_text()), ensure_ascii=False).replace("\\\\", "\\")
        assert cli._compact_matcher_notice() is None
        old = settings.read_text().replace("|compact|", "|")
        settings.write_text(old)
        assert "synapt recall setup --install-hooks" in (cli._compact_matcher_notice() or "")
        cli._install_global_hooks(executable.replace("synapt", "new/synapt"))  # the same program, moved
        assert cli._compact_matcher_notice() is None
        groups = json.loads(settings.read_text())["hooks"]["SessionStart"]
        assert sum(len(g["hooks"]) for g in groups) == 1  # setup replaces its own entry, it does not add one


# --- O: past the compaction before ------------------------------------------------------------------------
# An older marker's ids say nothing about this compaction, and the person's words from before it have been
# through two summaries: the read goes on past it, newest first, to the room or the read limit.

def test_o1_a_persons_sentence_from_before_the_older_marker_is_in_the_block(tmp_path, monkeypatch, capsys):
    from synapt.recall.compact_start import TOP_LINE
    rows = [person("BEFOREMARK never push to main without a review", 1), agent("AGENTOLD a reply", 2),
            person(TOP_LINE.format(path="x") + "\n\nThe person's words, newest first:\nOLDBLOCK", 3, 1),
            boundary(3), summary(3), person("go on", 4), agent("AGENTLAST", 5)]
    out = start(monkeypatch, capsys, write_chat(tmp_path / "chat.jsonl", rows))
    person_part, agent_part = block_parts(out)
    assert "BEFOREMARK never push to main without a review" in person_part
    assert person_part.index("go on") < person_part.index("BEFOREMARK"), "newest first"
    assert "AGENTOLD a reply" in agent_part
    assert "The client's own summary text" not in out and "OLDBLOCK" not in out, \
        "the older summary and an older block are not the person's words"


def test_o2_the_read_goes_past_more_than_one_older_marker(tmp_path, monkeypatch, capsys):
    rows = [person("TWOBACK said before both", 1), boundary(2), summary(2), person("ONEBACK between", 3),
            boundary(4), summary(4), person("go on", 5)]
    out = start(monkeypatch, capsys, write_chat(tmp_path / "chat.jsonl", rows))
    assert out.index("go on") < out.index("ONEBACK between") < out.index("TWOBACK said before both")


def test_o2b_past_an_older_marker_no_marker_is_this_compactions(tmp_path, monkeypatch, capsys):
    """Once a marker is older, every marker before it is older too, even one whose ids name every row read."""
    rows = [with_id(person("BEFOREBOTH said first", 1), "u0"), kept_boundary(2, ["u1", "u2"]), summary(2),
            with_id(person("MIDDLE said between", 3), "u1"), boundary(4), summary(4),
            with_id(person("LATEST said last", 5), "u2")]
    out = start(monkeypatch, capsys, write_chat(tmp_path / "chat.jsonl", rows))
    assert "LATEST said last" in out and "MIDDLE said between" in out and "BEFOREBOTH said first" in out


def test_o2c_read_limit_before_the_start_the_first_still_last_and_not_counted(tmp_path, monkeypatch, capsys):
    """The read stops at its limit: the chat's first message, read from the start, still stands last, and the
    count is of the messages read, the first not among them."""
    from synapt.recall import compact_start
    rows = [person("FIRSTPURPOSE the work", 0), *_many_orders(40, 1)]
    chat = write_chat(tmp_path / "chat.jsonl", rows)
    limit = chat.stat().st_size // 2
    monkeypatch.setattr(compact_start.read_before_compaction, "__defaults__", (limit, compact_start.BLOCK_BYTES))
    read = sum(s.speaker == "person" for s in compact_start.read_before_compaction(chat).said)
    assert 0 < read < 40
    out = start(monkeypatch, capsys, chat)
    person_part, _ = block_parts(out)
    shown = sum(f"P{i:02d} " in out for i in range(40))
    last_order = max(person_part.index(f"P{i:02d} ") for i in range(40) if f"P{i:02d} " in person_part)
    assert person_part.index("FIRSTPURPOSE the work") > last_order, "the first message stands last"
    assert f"{read - shown} more messages of the person are not shown; ask recall_search or open the chat file: {chat}" \
        in out.splitlines()


def test_o3_the_read_holds_no_more_than_the_room_and_counts_the_rest(tmp_path, monkeypatch, capsys):
    """A long chat with many markers: the text held stays near the room, and the count is of every message."""
    from synapt.recall import compact_start
    rows = []
    for i in range(300):
        rows.append(person(f"Q{i:03d} " + "q" * 1500, i // 60, i % 60))
        if i % 50 == 49:
            rows += [boundary(i // 60, i % 60), summary(i // 60, i % 60)]
    chat = write_chat(tmp_path / "chat.jsonl", rows)
    found = compact_start.read_before_compaction(chat)
    held = sum(chars(s.text) for s in found.said)
    # The cap, the one message that crossed it, and the chat's first message, whose words are put back.
    assert held <= compact_start.HOLD_CHARS + 2 * compact_start.ONE_MESSAGE_CHARS
    assert len(found.said) == 300, "every message is counted, held or not"
    out = start(monkeypatch, capsys, chat)
    shown = sum(f"Q{i:03d} " in out for i in range(300))
    assert "Q000 " in out and "Q299 " in out
    assert f"{300 - shown} more messages of the person are not shown; ask recall_search or open the chat file: {chat}" \
        in out.splitlines(), "the first message, shown, is not counted as left out"


# --- G: each start after a compaction leaves one row in the run log ---------------------------------------
# "Did it run, and what did it give" could not be answered from any file. Each start writes exactly one row:
# when, the chat id, the client, how many of the person's words and the agent's answers went in, how many
# characters, how many were left out; or the reason there was nothing to say; or that it failed. No chat text.

def _log_rows():
    from synapt.recall.session_start import hook_run_log_path
    path = hook_run_log_path()
    if not path.exists():
        return [], ""
    text = path.read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()], text


def test_g1_a_start_with_a_block_leaves_one_row_with_its_counts(tmp_path, monkeypatch, capsys):
    out = start(monkeypatch, capsys, forty_row_chat(tmp_path))
    rows, text = _log_rows()
    assert len(rows) == 1
    row = rows[0]
    assert (row["event"], row["source"], row["status"]) == ("session-start", "compact", "completed")
    assert row["chat_id"] == "s-made-up" and row["client"] == "claude" and row["finished"]
    assert (row["person_in"], row["agent_in"], row["person_out"], row["agent_out"]) == (11, 8, 0, 0)
    assert row["chars"] == chars(out)
    for said in ("PELICAN", "PERSONMID", "AGENTMID", "OLDWORD"):
        assert said not in text, "no text of the chat in the row"


def test_g1b_the_row_counts_what_was_left_out(tmp_path, monkeypatch, capsys):
    out = start(monkeypatch, capsys, write_chat(tmp_path / "chat.jsonl", _many_orders(30)))
    rows, _ = _log_rows()
    shown = sum(f"P{i:02d} " in out for i in range(30))
    assert len(rows) == 1 and (rows[0]["person_in"], rows[0]["person_out"]) == (shown, 30 - shown)


def test_g02_a_start_with_nothing_to_say_leaves_one_row_with_the_reason(tmp_path, monkeypatch, capsys):
    out = start(monkeypatch, capsys, write_chat(tmp_path / "chat.jsonl", [agent("AGENTLAST", 1)]))
    rows, _ = _log_rows()
    assert out == "" and len(rows) == 1
    assert (rows[0]["status"], rows[0]["reason"]) == ("nothing", "nothing_said")
    assert rows[0]["chat_id"] == "s-made-up" and rows[0]["chars"] == 0


@pytest.mark.parametrize("case, reason", [("no_path", "no_chat_path"), ("missing", "chat_not_found")])
def test_g2b_no_chat_file_is_a_reason_too(tmp_path, monkeypatch, capsys, case, reason):
    out = start(monkeypatch, capsys, None if case == "no_path" else tmp_path / "gone.jsonl")
    rows, _ = _log_rows()
    assert len(rows) == 1 and (rows[0]["status"], rows[0]["reason"]) == ("nothing", reason)
    assert rows[0]["chars"] == chars(out)


def test_g3_a_start_that_fails_inside_leaves_one_row_and_ends_cleanly(tmp_path, monkeypatch, capsys):
    from synapt.recall import compact_start

    def broken(*a, **k):
        raise RuntimeError("PELICAN in the message")
    monkeypatch.setattr(compact_start, "read_before_compaction", broken)
    out = start(monkeypatch, capsys, forty_row_chat(tmp_path))
    rows, text = _log_rows()
    assert out == "" and len(rows) == 1
    assert (rows[0]["status"], rows[0]["error"]) == ("failed", "RuntimeError")
    assert "PELICAN" not in text


def test_g4_policy_off_leaves_one_row_reason_off(tmp_path, monkeypatch, capsys):
    config = type("Config", (), {"get_session_start_continuity": lambda self: "off"})()
    with patch("synapt.recall.config.load_config", return_value=config):
        out = start(monkeypatch, capsys, _chat_with_new_boundary(tmp_path))
    rows, _ = _log_rows()
    assert out == "" and len(rows) == 1
    assert (rows[0]["status"], rows[0]["reason"]) == ("nothing", "off")


def test_g5_a_row_that_cannot_be_written_does_not_stop_the_block(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("SYNAPT_RECALL_ROOT", str(tmp_path / "no-such-root"))
    out = start(monkeypatch, capsys, forty_row_chat(tmp_path))
    assert "PERSONMID8 a short order" in out

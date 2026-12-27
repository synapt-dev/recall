"""A word a tool call takes and then drops is refused, and nothing is done.

recall_journal(done=..., next_steps=...) with no action was a read: the notes were
dropped and an old entry came back. recall_remind(action="clear", text=...) cleared
every reminder, sticky ones too. recall_save(retract=True, content=...) hid the fact
and dropped the new words. Each call now answers with an error that names the word,
and the store is byte for byte what it was.

Every row goes through the server's own dispatch (ValidatingFastMCP + register_tools),
on a made-up project with its own HOME.
"""

from __future__ import annotations

import asyncio
import subprocess

import pytest

import synapt.recall.server as server
from synapt.recall.server import ValidatingFastMCP, register_tools


@pytest.fixture
def mcp():
    server = ValidatingFastMCP("test-word-not-used")
    register_tools(server)
    return server


@pytest.fixture
def proj(tmp_path, monkeypatch):
    root = tmp_path / "proj"
    (root / ".synapt" / "recall").mkdir(parents=True)
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("SYNAPT_RECALL_ROOT", str(root))
    monkeypatch.chdir(root)
    return tmp_path


def call(mcp, tool, **args) -> str:
    blocks, _ = asyncio.run(mcp.call_tool(tool, args))
    return "\n".join(b.text for b in blocks)


def snapshot(top) -> dict:
    """Every file under *top* with its bytes; the git folder of the made-up project is left out."""
    return {str(p.relative_to(top)): p.read_bytes() for p in sorted(top.rglob("*"))
            if p.is_file() and ".git" not in p.relative_to(top).parts}


def seed_journal(mcp):
    said = call(mcp, "recall_journal", action="write", focus="an old made-up focus", done="an old made-up item")
    assert "Journal entry written" in said, said


def seed_reminders(mcp) -> tuple[str, str]:
    plain = call(mcp, "recall_remind", action="add", text="water the made-up plants")
    sticky = call(mcp, "recall_remind", action="add", text="the made-up standing note", sticky=True)
    return plain.split("(id: ")[1].split(")")[0], sticky.split("(id: ")[1].split(")")[0]


def seed_fact(mcp) -> str:
    said = call(mcp, "recall_save", content="the made-up kettle is blue", node_id="kettle-1")
    assert "kettle-1" in said, said
    return "kettle-1"


def refused(mcp, proj, tool, words, **args) -> str:
    before = snapshot(proj)
    said = call(mcp, tool, **args)
    assert snapshot(proj) == before, said
    assert said.startswith("Error: "), said
    assert "Nothing was done." in said, said
    for word in words:
        assert word in said, said
    return said


# --- recall_journal -----------------------------------------------------------------------------------------------


def test_journal_notes_without_an_action_are_refused_not_read(mcp, proj):
    seed_journal(mcp)
    said = refused(mcp, proj, "recall_journal", ["done", "next_steps"],
                   done="shipped the made-up widget", next_steps="test the made-up widget")
    assert said.startswith("Error: no action was given, so this was taken as 'read'"), said
    assert "an old made-up focus" not in said, said
    assert "action='write'" in said, said


@pytest.mark.parametrize("action,word", [("read", "focus"), ("list", "focus"), ("pending", "decisions"),
                                         ("list", "done"), ("read", "next_steps")])
def test_journal_notes_on_a_read_action_are_refused(mcp, proj, action, word):
    seed_journal(mcp)
    said = refused(mcp, proj, "recall_journal", [word, f"'{action}'"], action=action, **{word: "a made-up note"})
    assert "Your notes were NOT written." in said, said


def test_journal_value_is_never_printed_back(mcp, proj):
    said = refused(mcp, proj, "recall_journal", ["done"], action="list", done="zq-made-up-private-words")
    assert "zq-made-up-private-words" not in said, said


def own_writes(mcp, **args) -> int:
    """How many times one recall_journal call marked an own-write (the next read reloads the index)."""
    before = server._write_generation
    call(mcp, "recall_journal", **args)
    return server._write_generation - before


@pytest.mark.parametrize("args", [{}, {"action": "read"}, {"action": "list"}, {"action": "pending"},
                                  {"done": "a made-up note"}], ids=["no-action", "read", "list", "pending", "refused"])
def test_journal_read_or_refusal_marks_no_own_write(mcp, proj, args):
    seed_journal(mcp)
    assert own_writes(mcp, **args) == 0


def test_journal_write_marks_an_own_write(mcp, proj):
    assert own_writes(mcp, action="write", focus="a made-up focus") == 1


# --- recall_remind ------------------------------------------------------------------------------------------------


def test_remind_clear_with_text_clears_nothing(mcp, proj):
    seed_reminders(mcp)
    said = refused(mcp, proj, "recall_remind", ["text", "'clear'", "No reminder was cleared."],
                   action="clear", text="water the made-up plants")
    assert "water the made-up plants" not in said, said
    assert "the made-up standing note" in call(mcp, "recall_remind", action="list")


def test_remind_clear_with_sticky_clears_nothing(mcp, proj):
    seed_reminders(mcp)
    refused(mcp, proj, "recall_remind", ["sticky", "Clear them by id."], action="clear", sticky=True)
    assert "water the made-up plants" in call(mcp, "recall_remind", action="list")


@pytest.mark.parametrize("action", ["list", "pending"])
def test_remind_text_on_list_or_pending_is_refused(mcp, proj, action):
    seed_reminders(mcp)
    refused(mcp, proj, "recall_remind", ["text", f"'{action}'", "action='add'"], action=action, text="a made-up note")


def test_remind_clear_with_an_empty_id_clears_nothing(mcp, proj):
    seed_reminders(mcp)
    before = snapshot(proj)
    said = call(mcp, "recall_remind", action="clear", reminder_id="")
    assert snapshot(proj) == before, said
    assert "Cleared" not in said, said


# --- recall_save --------------------------------------------------------------------------------------------------


def test_save_retract_with_content_neither_hides_nor_saves(mcp, proj):
    node = seed_fact(mcp)
    said = refused(mcp, proj, "recall_save", ["content", "'retract'", "The fact was not hidden"],
                   node_id=node, retract=True, content="the made-up kettle is red")
    assert "the made-up kettle is red" not in said, said
    assert "the made-up kettle is blue" in call(mcp, "recall_search", query="made-up kettle")


@pytest.mark.parametrize("word", ["restore", "restore_retracted"])
def test_save_retract_with_a_restore_is_refused(mcp, proj, word):
    node = seed_fact(mcp)
    refused(mcp, proj, "recall_save", [word, "Send one of them."], node_id=node, retract=True, **{word: True})


# --- what stays ---------------------------------------------------------------------------------------------------


def test_journal_calls_the_docs_show_answer_as_before(mcp, proj):
    seed_journal(mcp)
    assert "an old made-up focus" in call(mcp, "recall_journal")
    assert "an old made-up focus" in call(mcp, "recall_journal", action="read")
    assert "an old made-up focus" in call(mcp, "recall_journal", action="list")
    assert not call(mcp, "recall_journal", action="pending").startswith("Error")
    wrote = call(mcp, "recall_journal", action="write", focus="f2", done="d2", decisions="c2", next_steps="n2")
    assert "Journal entry written" in wrote, wrote


def test_remind_calls_the_docs_show_answer_as_before(mcp, proj):
    plain, _ = seed_reminders(mcp)
    assert "water the made-up plants" in call(mcp, "recall_remind", action="list")
    assert call(mcp, "recall_remind", action="clear", reminder_id=plain).startswith("Cleared 1")
    assert "water the made-up plants" in call(mcp, "recall_remind", text="water the made-up plants")
    assert call(mcp, "recall_remind", action="clear").startswith("Cleared 2")


def test_save_calls_the_docs_show_answer_as_before(mcp, proj):
    node = seed_fact(mcp)
    assert "Error" not in call(mcp, "recall_save", content="the made-up kettle is green", node_id=node)
    retracted = call(mcp, "recall_save", node_id=node, retract=True)
    assert "Error" not in retracted, retracted


def test_every_field_at_its_default_passes(mcp, proj):
    seed_journal(mcp)
    plain, _ = seed_reminders(mcp)
    node = seed_fact(mcp)
    said = call(mcp, "recall_journal", action="read", focus=None, done=None, decisions=None, next_steps=None)
    assert "an old made-up focus" in said, said
    said = call(mcp, "recall_journal", action="list", focus="", done="", decisions="", next_steps="")
    assert "an old made-up focus" in said, said
    said = call(mcp, "recall_remind", action="clear", text=None, reminder_id=plain, sticky=False)
    assert said.startswith("Cleared 1"), said
    said = call(mcp, "recall_remind", action="list", text="", reminder_id=None, sticky=False)
    assert "the made-up standing note" in said, said
    said = call(mcp, "recall_save", node_id=node, retract=True, content="", category=None, confidence=None, tags=None,
                source_sessions=None, source_turns=None, restore_retracted=False, restore=False)
    assert "Error" not in said, said

"""The session start fits what the client puts before the model.

Claude Code takes up to 10,000 characters of a hook's stdout whole. Over that it saves the output to a file, gives the
model a preview of the first 2,000 characters and does not ask it to read the file (code.claude.com/docs/en/hooks).
The wake used to allow itself 24,000 bytes: a long start lost its facts, reminders and open steps without a word, and a
one-time reminder in the lost part was taken out as shown. The client counts UTF-16 units, as JavaScript does.
"""

import argparse
import io
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import pytest

from synapt.recall import cli
from synapt.recall import session_start as wake
from synapt.recall.journal import JournalEntry, append_entry
from synapt.recall.session_start import chars, client_shown, render_wake

STAMP = "2026-01-02T03:04:05+00:00"

# The client's numbers, from outside this code: what Claude Code takes whole, and what the wake alone may use of it
# once the line printed after it (about 450) has its room.
LIMIT = 10_000
WAKE_ROOM = 9_500


@pytest.fixture
def project(monkeypatch):
    """A project in a fresh system temp folder, with a home of its own and no setting from outside."""
    root = Path(tempfile.mkdtemp(prefix="wake-client-limit-")).resolve()
    for name in list(os.environ):
        if name.startswith(("SYNAPT_", "GRIPSPACE", "CLAUDE", "CODEX", "GIT_")) or name in ("AGENT_NAME", "HF_TOKEN"):
            monkeypatch.delenv(name)
    home = root / "h0"
    home.mkdir()
    for name in ("HOME", "USERPROFILE"):
        monkeypatch.setenv(name, str(home))
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(home / "cc"))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setattr(cli, "_spawn_session_start_catchup", lambda project: False)
    project = root / "p0"
    (project / ".synapt" / "recall").mkdir(parents=True)
    monkeypatch.chdir(project)
    yield project
    monkeypatch.chdir(root.parent)
    shutil.rmtree(root, ignore_errors=True)


def reminders_file(project):
    return project / ".synapt" / "recall" / "reminders.json"


def put(project, *items):
    """Write reminders as (id, text, sticky, shown_count)."""
    entries = [{"id": i, "text": t, "created_at": STAMP, "sticky": s, "shown_count": n} for i, t, s, n in items]
    with open(reminders_file(project), "w", encoding="utf-8", newline="\n") as f:
        json.dump(entries, f)


def held(project):
    with open(reminders_file(project), encoding="utf-8", newline="") as f:
        return {d["id"]: d["shown_count"] for d in json.load(f)}


def session_start(monkeypatch):
    out = io.StringIO()
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps({"source": "startup", "session_id": "s0"})))
    monkeypatch.setattr(sys, "stdout", out)
    cli.cmd_hook(argparse.Namespace(event="session-start"))
    monkeypatch.setattr(sys, "stdout", sys.__stdout__)
    return out.getvalue()


def big_store(project):
    """A store whose whole wake runs past 24,000 characters: a long entry, older ones, reminders."""
    for n in range(4):
        append_entry(JournalEntry(
            timestamp=f"2026-01-0{n + 1}T03:04:05+00:00", session_id=f"j{n}", focus=f"focus {n} " + "f" * 300,
            done=[f"done {n}-{i} " + "d" * 200 for i in range(40)],
            next_steps=[f"NEXT-STEP-{n}-{i:03d} " + "n" * 200 for i in range(40)],
        ))
    put(project, *((f"r{i:07d}", f"REMINDER-{i:02d} " + "r" * 400, False, 0) for i in range(8)))


def test_a_store_that_would_print_24000_gives_at_most_the_budget_with_reminders_and_open_steps(project, monkeypatch):
    big_store(project)
    monkeypatch.setenv("AGENT_NAME", "tester")
    out = session_start(monkeypatch)
    full = session_start_full(project)
    assert chars(full) > 24_000, "the store must be one that would print 24,000"
    assert chars(out) <= LIMIT  # the whole stdout, the line after the wake too
    assert "SessionStart:startup context loaded: Agent tester" in out
    assert "NEXT-STEP-3-000" in out  # the newest entry's first open step
    assert "REMINDER-00" in out and "Reminders (8; 0 sticky; showing" in out


def session_start_full(project):
    from synapt.recall.session_start import wake_file_path

    return wake_file_path().read_text(encoding="utf-8")


def test_the_wake_alone_stays_inside_its_budget(project):
    blocks = ["Next steps:\n" + "\n".join(f"  - step {i} " + "s" * 150 for i in range(200)),
              "Recent #dev:\n" + "\n".join(f"  m{i} " + "c" * 150 for i in range(200)),
              *(f"Other {i}\n" + "\n".join("o" * 90 for _ in range(10)) for i in range(30))]
    text = render_wake(blocks, source="startup", full_path=project / "latest.md")
    assert chars(text) <= WAKE_ROOM  # the footer included
    assert "step 0 " in text


def test_a_reminder_that_did_not_fit_is_there_at_the_next_start(project, monkeypatch):
    put(project, *((f"r{i:07d}", f"REMINDER-{i:02d} " + "r" * 400, False, 0) for i in range(8)))
    first = session_start(monkeypatch)
    shown = [i for i in range(8) if f"(id: r{i:07d})" in first]
    assert 0 < len(shown) < 8, "the cap must withhold some of them or this row proves nothing"
    assert held(project) == {f"r{i:07d}": 0 for i in range(8) if i not in shown}
    second = session_start(monkeypatch)
    again = [i for i in range(8) if f"(id: r{i:07d})" in second]
    assert again and again[0] == min(set(range(8)) - set(shown)) and not set(again) & set(shown)
    assert held(project) == {f"r{i:07d}": 0 for i in range(8) if i not in shown + again}


def test_a_reminder_past_the_preview_is_not_taken_out(project, monkeypatch):
    """A client limit under the wake: only the preview is before the model, so the reminders past it stay."""
    monkeypatch.setattr(wake, "CLIENT_HOOK_LIMIT_CHARS", 3_000)
    big_store(project)
    put(project, ("a0000001", "pay the bill", False, 0))
    out = session_start(monkeypatch)
    assert chars(out) > 3_000 and "(id: a0000001)" in out
    assert "(id: a0000001)" not in client_shown(out)
    assert held(project) == {"a0000001": 0}


def test_a_character_of_more_than_one_byte_counts_as_one():
    assert chars("é" * 10) == 10  # two bytes each in UTF-8
    assert chars("中" * 10) == 10  # three bytes each
    assert chars("\U0001F600") == 2  # the client counts UTF-16 units: outside the BMP, a pair


def test_the_clip_counts_characters_not_bytes(project):
    entry = "Next steps:\n" + "\n".join(f"  - étape {i} " + "é" * 100 for i in range(20))
    assert len(entry.encode("utf-8")) > wake._CAP_JOURNAL_LATEST >= chars(entry)
    text = render_wake([entry], source="startup", full_path=project / "latest.md")
    assert "étape 19 " in text and "withheld" not in text


def test_client_shown_is_all_within_the_limit_and_the_preview_over_it():
    assert client_shown("x" * LIMIT) == "x" * LIMIT
    assert client_shown("x" * (LIMIT + 1)) == "x" * 2_000
    assert client_shown("\U0001F600" * 6_000) == "\U0001F600" * 1_000  # 12,000 units over; a pair is never split


@pytest.mark.parametrize("name_len", [1_200, 5_000])
def test_the_wake_leaves_room_for_the_line_after_it(project, monkeypatch, name_len):
    big_store(project)
    monkeypatch.setenv("AGENT_NAME", "a" * name_len)
    out = session_start(monkeypatch)
    assert chars(out) <= LIMIT
    assert f"Agent {'a' * name_len}" in out and "NEXT-STEP-3-000" in out and "REMINDER-00" in out


def every_source_full():
    """One block of every kind the wake knows, each far over its cap: more than 24,000 characters in all."""
    def full(head, n=60):
        return head + "\n" + "\n".join(f"  {head.split()[0].lower()} line {i} " + "z" * 120 for i in range(n))

    return [full("UNCLEAN END x"), full("TRANSCRIPT GAP x"), full("LAST CHECKPOINT x"),
            full("LAST COMPACTION SUMMARY"), full("Branch context x"), full("Open PR x"),
            "Next steps:\n" + "\n".join(f"  - OPEN-STEP-{i:03d} " + "n" * 120 for i in range(60)),
            *(full(f"Last session older {k}") for k in range(5)),
            full("Recent #dev"), full("Pending directives"), full("Knowledge:"),
            "Reminders:\n" + "\n".join(f"  - REMINDER-{i:02d} {'r' * 60} (id: r{i:07d})" for i in range(8)),
            full("Pending contradictions (60)"), *(full(f"Other {k}") for k in range(5))]


def test_the_hook_with_every_source_full_prints_within_the_limit(project, monkeypatch):
    lines = every_source_full()
    assert sum(chars(b) for b in lines) > 24_000
    monkeypatch.setenv("AGENT_NAME", "tester")
    monkeypatch.setattr(cli, "generate_startup_context", lambda *a, **k: list(lines))
    out = session_start(monkeypatch)
    assert chars(out) <= LIMIT
    assert "SessionStart:startup context loaded: Agent tester" in out
    assert "OPEN-STEP-000" in out and "REMINDER-00" in out


def test_the_final_guard_cuts_by_characters(project):
    """A source outside the table (a banner) is cut by the last guard, in the client's units."""
    banner = "\n".join("é" * 99 for _ in range(200))
    text = render_wake([], source="startup", banners=[banner], full_path=project / "latest.md")
    assert "(truncated to budget)" in text
    assert 8_000 < chars(text) <= WAKE_ROOM


def test_a_line_after_too_long_to_leave_the_wake_its_room_is_dropped(project, monkeypatch):
    big_store(project)
    monkeypatch.setenv("AGENT_NAME", "a" * 9_000)
    out = session_start(monkeypatch)
    assert chars(out) <= LIMIT
    assert "SessionStart:startup context loaded" not in out
    assert "NEXT-STEP-3-000" in out and "REMINDER-00" in out


def test_with_every_source_full_the_reminders_and_open_steps_keep_their_room(project):
    text = render_wake(every_source_full(), source="startup", full_path=project / "latest.md")
    assert chars(text) <= WAKE_ROOM
    assert "OPEN-STEP-000" in text
    assert "REMINDER-00" in text and "(truncated to budget)" not in text
    assert "not shown, no room:" in text  # the sources squeezed out are named


def test_what_the_clip_withheld_names_the_tool_that_gives_it(project):
    entry = "Next steps:\n" + "\n".join(f"  - step {i} " + "s" * 150 for i in range(100))
    text = render_wake([entry], source="startup", full_path=project / "latest.md")
    assert "line(s) withheld; recall_journal)" in text

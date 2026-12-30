"""The session start fits what the client puts before the model.

Claude Code takes up to 10,000 characters of a hook's stdout whole. Over that it saves the output to a file, shows the
model only its first 2,000 characters and does not ask it to read the file (code.claude.com/docs/en/hooks).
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


# A reminder too long for the reminders' room. It used to stop the list, so every one behind it was never shown, and
# as it was never shown whole it was never taken out: it stood first again at every start.
def long(i, sticky=False):
    return (f"L{i:07d}", f"LONG-{i} " + "l" * 1_500, sticky, 0)


def short(i):
    return (f"s{i:07d}", f"SHORT-{i} pay the bill", False, 0)


def begun(out, i):
    """The long reminder *i* is printed as its beginning, an ellipsis and the tool, not whole."""
    lines = [l for l in out.splitlines() if f"LONG-{i} lll" in l]
    assert len(lines) == 1, lines
    assert lines[0].endswith("… (cut; recall_remind list)") and "(id: L" not in lines[0] and len(lines[0]) <= 120
    return True


@pytest.mark.parametrize("order", [
    "long first", "long in the middle", "two long", "sticky long",
])
def test_a_long_reminder_is_printed_as_its_beginning_and_the_short_ones_go(project, monkeypatch, order):
    items = {
        "long first": [long(0), short(1), short(2)],
        "long in the middle": [short(1), long(0), short(2)],
        "two long": [long(0), short(1), long(3), short(2)],
        "sticky long": [long(0, sticky=True), short(1), short(2)],
    }[order]
    put(project, *items)
    longs = [i for i, t, _, _ in items if i.startswith("L")]
    first = session_start(monkeypatch)
    assert "(id: s0000001)" in first and "(id: s0000002)" in first  # shown whole
    for rid in longs:
        assert begun(first, int(rid[1:]))
    assert held(project) == {rid: 0 for rid in longs}  # the short ones went; the long ones stay
    second = session_start(monkeypatch)
    assert "SHORT-" not in second
    for rid in longs:
        assert begun(second, int(rid[1:]))
    assert held(project) == {rid: 0 for rid in longs}


def test_eight_long_reminders_never_taken_out_leave_places_for_the_short_ones(project, monkeypatch):
    """Eight long one-time reminders would fill every place for good; a short one behind them is shown and goes."""
    put(project, *(long(i) for i in range(8)), short(1), short(2))
    first = session_start(monkeypatch)
    assert "(id: s0000001)" in first and "(id: s0000002)" in first
    assert "Reminders (10; 0 sticky; showing 8):" in first
    assert held(project) == {f"L{i:07d}": 0 for i in range(8)}
    second = session_start(monkeypatch)
    assert "SHORT-" not in second and sum(f"LONG-{i} lll" in second for i in range(8)) == 8


NOTE = "  … ({} withheld; recall_remind list)"


@pytest.mark.parametrize("written, marked", [
    # The clip left two out and says so: the one after them is found.
    ("Reminders (3; 0 sticky; showing 1):\n  - c (id: c0000003)\n" + NOTE.format("+2"), {"c0000003"}),
    # Its heading says one was left out, the walk needs two: not the clip's list.
    ("Reminders (3; 0 sticky; showing 2):\n  - c (id: c0000003)\n" + NOTE.format("+1"), set()),
    # No withheld note after it: a quote of the heading, not the clip's list.
    ("Reminders (3; 0 sticky; showing 1):\n  - c (id: c0000003)\n", set()),
    # A plain list leaves none out, a note after it or not.
    ("Reminders:\n  - c (id: c0000003)\n", set()),
    ("Reminders:\n  - c (id: c0000003)\n" + NOTE.format("+2"), set()),
])
def test_the_walk_passes_by_only_what_the_clip_says_it_left_out(project, written, marked):
    from synapt.recall.reminders import get_pending, mark_written

    put(project, ("a0000001", "a", False, 0), ("b0000002", "b", False, 0), ("c0000003", "c", False, 0))
    mark_written(get_pending(), written)
    assert set(held(project)) == {"a0000001", "b0000002", "c0000003"} - marked


def test_a_left_out_reminder_of_several_lines_is_not_the_start_of_the_next(project):
    """Its first line is the start of the next one's: matched there, the walk would lose the next one."""
    from synapt.recall.reminders import get_pending, mark_written

    put(project, ("a0000001", "foo\nmore", False, 0), ("b0000002", "foo bar", False, 0))
    mark_written(get_pending(), "Reminders (2; 0 sticky; showing 1):\n  - foo bar (id: b0000002)\n" + NOTE.format("+1"))
    assert held(project) == {"a0000001": 0}


def test_beginnings_take_only_the_room_a_whole_one_left():
    block = "Reminders:\n" + "\n".join(
        ["  - WHOLE " + "w" * 880 + " (id: w0000001)", *(f"  - LONG-{i} " + "l" * 1_500 + f" (id: L{i:07d})" for i in range(3))])
    text, total, withheld = wake._clip_reminders(block, wake._CAP_REMINDER_ITEMS)
    assert chars(text) <= wake._CAP_REMINDERS
    assert "(id: w0000001)" in text and "LONG-0 lll" in text
    assert "LONG-2 lll" not in text and (total, withheld) == (4, 3 - text.count("LONG-"))


def test_startup_compact_prints_the_beginning_and_takes_out_the_short_ones(project, monkeypatch, capsys):
    put(project, long(0), short(1), short(2))
    monkeypatch.setattr("synapt.recall.journal.compact_journal", lambda *a, **k: 0)
    cli.cmd_startup(argparse.Namespace(json=False, compact=True))
    out = capsys.readouterr().out
    assert len(out.splitlines()) == 1
    assert "(id: s0000001)" in out and "(id: s0000002)" in out
    assert "LONG-0 lll" in out and "… (cut; recall_remind list)" in out and "(id: L0000000)" not in out
    assert held(project) == {"L0000000": 0}


# A second reader's cases, each over three starts, with what is left in the file after each.
def three_starts(project, monkeypatch):
    got = []
    for _ in range(3):
        out = session_start(monkeypatch)
        got.append((out, held(project)))
    return got


def cut_line(out, word):
    """The one line that holds *word*, printed as its beginning and the cut tail, not whole."""
    lines = [l for l in out.splitlines() if word in l]
    assert len(lines) == 1, lines
    assert lines[0].endswith("… (cut; recall_remind list)") and "(id: " not in lines[0] and len(lines[0]) <= 120
    return lines[0]


def test_case_a_a_long_one_time_reminder_then_two_short_ones(project, monkeypatch):
    put(project, ("a0000001", "ONCE-A " + "a" * 1_593, False, 0), short(1), short(2))
    (first, after1), (second, after2), (third, after3) = three_starts(project, monkeypatch)
    assert "(id: s0000001)" in first and "(id: s0000002)" in first
    for out in (first, second, third):
        cut_line(out, "ONCE-A aaa")
    assert "SHORT-" not in second and "SHORT-" not in third
    assert after1 == after2 == after3 == {"a0000001": 0}


def test_case_b_two_sticky_notes_then_a_short_one_time_one(project, monkeypatch):
    put(project, ("k0000001", "STICKY-1 " + "k" * 721, True, 0), ("k0000002", "STICKY-2 " + "k" * 721, True, 0),
        short(1))
    (first, after1), (second, after2), (third, after3) = three_starts(project, monkeypatch)
    assert "(id: s0000001)" in first  # the short one comes, whole, at the first start
    for out in (first, second, third):
        assert "(id: k0000001)" in out  # the first sticky whole
        cut_line(out, "STICKY-2 kkk")  # the second shown as its beginning, never left without a word
        assert "Reminders (" in out and "1 cut; recall_remind list)" in out
    assert "SHORT-" not in second and "SHORT-" not in third
    assert after1 == {"k0000001": 1, "k0000002": 0}
    assert after2 == {"k0000001": 2, "k0000002": 0} and after3 == {"k0000001": 3, "k0000002": 0}


def test_case_d_a_one_time_reminder_of_ten_lines_counts_as_cut(project, monkeypatch):
    text = "\n".join(f"D-LINE-{i} " + "d" * 141 for i in range(10))
    assert 1_490 <= len(text) <= 1_510
    put(project, ("d0000001", text, False, 0))
    got = three_starts(project, monkeypatch)
    for out, after in got:
        cut_line(out, "D-LINE-0 ddd")
        assert "D-LINE-1 " not in out  # the rest is not printed as if it were the whole
        assert "(+0 withheld, 1 cut; recall_remind list)" in out
        assert after == {"d0000001": 0}


def test_a_reminder_of_several_lines_that_fits_is_shown_whole_and_goes(project, monkeypatch):
    put(project, long(0), ("m0000001", "MULTI first\n  - a line of its own list\nthird line", False, 0), short(1))
    first = session_start(monkeypatch)
    assert "MULTI first\n  - a line of its own list\nthird line (id: m0000001)" in first
    assert "Reminders (3; 0 sticky; showing 3):" in first  # its own list is not counted as reminders
    assert held(project) == {"L0000000": 0}


def test_a_reminder_of_several_lines_too_long_is_cut_on_its_first_line(project, monkeypatch):
    put(project, ("h0000001", "HEAD-H1\n" + "t" * 1_500, False, 0), short(1))
    first = session_start(monkeypatch)
    assert cut_line(first, "HEAD-H1").endswith("- HEAD-H1 … (cut; recall_remind list)")
    assert "ttt" not in first
    assert held(project) == {"h0000001": 0}


def test_one_time_reminders_take_their_room_before_sticky_ones(project, monkeypatch):
    """A one-time one shown goes; a sticky one passed over now is there at the next start."""
    put(project, ("k0000001", "STICKY-1 " + "k" * 721, True, 0), ("o0000001", "ONCE-O " + "o" * 723, False, 0),
        short(1))
    first = session_start(monkeypatch)
    assert "(id: o0000001)" in first and "(id: s0000001)" in first
    cut_line(first, "STICKY-1 kkk")
    assert held(project) == {"k0000001": 0}
    second = session_start(monkeypatch)
    assert "(id: k0000001)" in second and "ONCE-O" not in second
    assert held(project) == {"k0000001": 1}


def test_startup_compact_keeps_the_budget_it_had(project, monkeypatch, capsys):
    """Its runtime embeds it in a prompt and never had the client's limit, so it keeps its 24,000."""
    lines = every_source_full()
    monkeypatch.setattr(cli, "generate_startup_context", lambda *a, **k: list(lines))
    monkeypatch.setattr("synapt.recall.journal.compact_journal", lambda *a, **k: 0)
    cli.cmd_startup(argparse.Namespace(json=False, compact=True))
    out = capsys.readouterr().out
    assert 10_000 < len(out.encode("utf-8")) <= 24_000
    assert "not shown, no room:" not in out and "OPEN-STEP-000" in out

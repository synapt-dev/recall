"""A reminder is marked shown only after the text that holds it was written out.

`remind --pending` and the session start used to take the reminders out of the file first and print after: a print
that failed lost every reminder it was about to show, and one the session start's clip withheld was taken out too.
"""

import argparse
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

from synapt.recall import cli
from synapt.recall.reminders import add_reminder

STAMP = "2026-01-02T03:04:05+00:00"


@pytest.fixture
def project(monkeypatch):
    """A project in a fresh system temp folder, with a home of its own and no setting from outside."""
    root = Path(tempfile.mkdtemp(prefix="reminders-marked-")).resolve()
    for name in list(os.environ):
        if name.startswith(("SYNAPT_", "GRIPSPACE", "CLAUDE", "CODEX", "GIT_")) or name in ("AGENT_NAME", "HF_TOKEN"):
            monkeypatch.delenv(name)
    home = root / "h0"
    home.mkdir()
    for name in ("HOME", "USERPROFILE"):
        monkeypatch.setenv(name, str(home))
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(home / "cc"))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    project = root / "p0"
    (project / ".synapt" / "recall").mkdir(parents=True)
    monkeypatch.chdir(project)
    yield project
    monkeypatch.chdir(root.parent)
    shutil.rmtree(root, ignore_errors=True)


def store(project):
    return project / ".synapt" / "recall" / "reminders.json"


def put(project, *items):
    """Write reminders as (id, text, sticky, shown_count)."""
    entries = [{"id": i, "text": t, "created_at": STAMP, "sticky": s, "shown_count": n} for i, t, s, n in items]
    with open(store(project), "w", encoding="utf-8", newline="\n") as f:
        json.dump(entries, f)
    return entries


def held(project):
    with open(store(project), encoding="utf-8", newline="") as f:
        return {d["id"]: d["shown_count"] for d in json.load(f)}


class BrokenOut:
    """A stdout whose every write fails, as a pipe closed by the reader does."""

    def write(self, text):
        raise BrokenPipeError(32, "Broken pipe")

    def flush(self):
        pass


class SideOut(io.StringIO):
    """A stdout that runs *then* on its first write, as another session would at that moment."""

    def __init__(self, then):
        super().__init__()
        self.then = then

    def write(self, text):
        then, self.then = self.then, None
        if then:
            then()
        return super().write(text)


def pending(monkeypatch, out):
    monkeypatch.setattr(sys, "stdout", out)
    cli.cmd_remind(argparse.Namespace(pending=True, list=False, clear=None, add=None, text=None, sticky=False))


def session_start(monkeypatch, out):
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps({"source": "startup", "session_id": "s0"})))
    monkeypatch.setattr(sys, "stdout", out)
    cli.cmd_hook(argparse.Namespace(event="session-start"))


TWO = (("a0000001", "pay the bill", False, 0), ("b0000002", "keep the door shut", True, 2))


def test_pending_whose_print_fails_leaves_every_reminder(project, monkeypatch):
    put(project, *TWO)
    with pytest.raises(BrokenPipeError):
        pending(monkeypatch, BrokenOut())
    assert held(project) == {"a0000001": 0, "b0000002": 2}


def test_session_start_whose_print_fails_leaves_every_reminder(project, monkeypatch):
    put(project, *TWO)
    with pytest.raises(BrokenPipeError):
        session_start(monkeypatch, BrokenOut())
    assert held(project) == {"a0000001": 0, "b0000002": 2}


def test_pending_after_a_good_print_takes_the_once_only_and_counts_the_sticky(project, monkeypatch):
    put(project, *TWO)
    out = io.StringIO()
    pending(monkeypatch, out)
    assert "pay the bill (id: a0000001)" in out.getvalue()
    assert "[sticky] keep the door shut (id: b0000002)" in out.getvalue()
    assert held(project) == {"b0000002": 3}


def test_session_start_after_a_good_print_takes_the_once_only_and_counts_the_sticky(project, monkeypatch):
    put(project, *TWO)
    out = io.StringIO()
    session_start(monkeypatch, out)
    assert "(id: a0000001)" in out.getvalue() and "(id: b0000002)" in out.getvalue()
    assert held(project) == {"b0000002": 3}


def test_session_start_leaves_the_reminders_its_clip_withheld(project, monkeypatch):
    put(project, *((f"c{i:07d}", f"note {i}", False, 0) for i in range(10)))
    out = io.StringIO()
    session_start(monkeypatch, out)
    shown = {f"c{i:07d}" for i in range(10) if f"(id: c{i:07d})" in out.getvalue()}
    assert len(shown) == 8  # the clip lets eight through
    assert held(project) == {f"c{i:07d}": 0 for i in range(10) if f"c{i:07d}" not in shown}


@pytest.mark.parametrize("show", [pending, session_start], ids=["pending", "session-start"])
def test_a_reminder_added_while_printing_stays(project, monkeypatch, show):
    put(project, *TWO)
    added = []
    show(monkeypatch, SideOut(lambda: added.append(add_reminder("added meanwhile", path=store(project)))))
    assert held(project) == {"b0000002": 3, added[0].id: 0}


def test_pending_on_a_code_page_terminal_prints_what_it_cannot_show_as_escapes(project, monkeypatch):
    put(project, ("e0000001", "ship it \U0001F680", False, 0), ("e0000002", "half \ud83d pair", False, 0))
    sent = io.BytesIO()
    pending(monkeypatch, io.TextIOWrapper(sent, encoding="cp1252"))
    said = sent.getvalue().decode("cp1252")
    assert "ship it \\U0001f680 (id: e0000001)" in said and "half \\ud83d pair (id: e0000002)" in said
    assert held(project) == {}


def test_server_pending_is_as_before(project):
    from synapt.recall.server import recall_remind

    put(project, *TWO)
    said = recall_remind(action="pending")
    assert "pay the bill (id: a0000001)" in said and "[sticky] keep the door shut (id: b0000002)" in said
    assert held(project) == {"b0000002": 3}


def test_pending_with_nothing_set(project):
    """A bare environment: no encoding, no store root, no setting named; only what a system must have."""
    put(project, *TWO)
    home = os.environ["HOME"]
    env = {"PATH": os.environ.get("PATH", ""), "HOME": home, "USERPROFILE": home, "HF_HUB_OFFLINE": "1"}
    if "SYSTEMROOT" in os.environ:  # Windows cannot start a process without it
        env["SYSTEMROOT"] = os.environ["SYSTEMROOT"]
    src = str(Path(cli.__file__).resolve().parents[2])
    env["PYTHONPATH"] = src
    done = subprocess.run([sys.executable, "-m", "synapt.recall.cli", "remind", "--pending"], cwd=project, env=env,
                          capture_output=True, timeout=120)
    assert done.returncode == 0, done.stderr.decode("utf-8", "replace")
    assert b"pay the bill (id: a0000001)" in done.stdout
    assert held(project) == {"b0000002": 3}


def startup(monkeypatch, out, **form):
    monkeypatch.setattr(sys, "stdout", out)
    cli.cmd_startup(argparse.Namespace(**{"json": False, "compact": False, **form}))


@pytest.mark.parametrize("first", ["see (id: w0000001) first", "Added reminder: withheld words (id: w0000001)"])
def test_a_withheld_reminder_whose_id_another_one_quotes_stays(project, monkeypatch, first):
    """Nine wait and the clip lets eight through; the first one names the id of the ninth."""
    put(project, ("a0000001", first, False, 0), *ONCE[:7],
        ("w0000001", "withheld words", False, 0))
    out = io.StringIO()
    session_start(monkeypatch, out)
    assert "a0000001" not in held(project)  # the clip did print the first one
    assert "- withheld words" not in out.getvalue() and held(project)["w0000001"] == 0


@pytest.mark.parametrize("form", [{}, {"json": True}, {"compact": True}], ids=["plain", "json", "compact"])
@pytest.mark.parametrize("text", ['caf\u00e9 "bill" C:\\x', "first line\n\n  second line", "\n starts with a line end"],
                         ids=["letters json escapes", "two lines", "a line end first"])
def test_startup_takes_out_what_it_printed_in_every_form(project, monkeypatch, form, text):
    put(project, ("a0000001", text, False, 0))
    out = io.StringIO()
    startup(monkeypatch, out, **form)
    assert "(id: a0000001)" in out.getvalue()
    assert held(project) == {}


@pytest.mark.parametrize("show", [pending, session_start], ids=["pending", "session-start"])
def test_a_reminder_of_two_lines_is_taken_out_after_a_good_print(project, monkeypatch, show):
    put(project, ("a0000001", "first line\n  second line", False, 0))
    show(monkeypatch, io.StringIO())
    assert held(project) == {}


STICKY = [(f"s{i:07d}", f"sticky {i}", True, 0) for i in range(8)]
# The clip gives one-time reminders their places before sticky ones: one is left out only behind eight one-time ones.
ONCE = [(f"o{i:07d}", f"once {i}", False, 0) for i in range(8)]


def test_a_withheld_reminder_whose_whole_line_another_one_quotes_stays(project, monkeypatch):
    put(project, ("a0000001", "copied:  - withheld words (id: w0000001)", False, 0), *ONCE[:7],
        ("w0000001", "withheld words", False, 0))
    session_start(monkeypatch, io.StringIO())
    assert "a0000001" not in held(project)
    assert held(project).get("w0000001") == 0


@pytest.mark.parametrize("form", ["session-start", "compact"])
@pytest.mark.parametrize("quote", ["- withheld words (id: w0000001)",
                                   "copied:\nReminders:\n  - withheld words (id: w0000001)"],
                         ids=["the line", "the heading and the line"])
def test_a_withheld_reminder_the_journal_quotes_stays(project, monkeypatch, form, quote):
    """The journal is printed before the reminders, and a line of it may be copied from an earlier session."""
    from synapt.recall.journal import JournalEntry, append_entry

    append_entry(JournalEntry(timestamp=STAMP, session_id="j1", focus="deploy day", next_steps=[quote]))
    put(project, *ONCE, ("w0000001", "withheld words", False, 0))
    out = io.StringIO()
    session_start(monkeypatch, out) if form == "session-start" else startup(monkeypatch, out, compact=True)
    assert "withheld words (id: w0000001)" in out.getvalue()  # the quote did reach the text
    assert held(project) == {"w0000001": 0}


@pytest.mark.parametrize("long", ["first line\nsecond line", "first line\n- second line", "\nsecond line"],
                         ids=["two lines", "a list", "a line end first"])
def test_one_of_several_lines_the_clip_kept_whole_is_taken_out_and_those_after_it(project, monkeypatch, long):
    """Over eight, the clip prints a reminder of several lines whole when it fits, every line of it."""
    put(project, ("m0000001", long, False, 0), ("a0000001", "whole words", False, 0), *STICKY)
    out = io.StringIO()
    session_start(monkeypatch, out)
    assert "whole words (id: a0000001)" in out.getvalue() and "second line (id: m0000001)" in out.getvalue()
    assert "a0000001" not in held(project) and "m0000001" not in held(project)


@pytest.mark.parametrize("show", [pending, session_start], ids=["pending", "session-start"])
def test_a_reminder_that_holds_the_heading_is_taken_out(project, monkeypatch, show):
    put(project, ("a0000001", "call back\nReminders:\nnone", False, 0), ("a0000002", "after it", False, 0))
    show(monkeypatch, io.StringIO())
    assert held(project) == {}


def test_a_quoted_heading_before_the_list_does_not_stand_for_the_list(project, monkeypatch):
    """The journal quotes the heading and the first reminder only; the list below it shows both."""
    from synapt.recall.journal import JournalEntry, append_entry

    append_entry(JournalEntry(timestamp=STAMP, session_id="j1", focus="deploy day",
                              next_steps=["copied:\nReminders:\n  - pay the bill (id: a0000001)"]))
    put(project, ("a0000001", "pay the bill", False, 0), ("a0000002", "call back", False, 0))
    session_start(monkeypatch, io.StringIO())
    assert held(project) == {}


def test_one_that_does_not_follow_in_order_is_not_the_list(project):
    """The list was cut away and what is left is a quote of the heading with a later reminder under it."""
    from synapt.recall.reminders import get_pending, mark_written

    put(project, ("a0000001", "pay the bill", False, 0), ("w0000001", "withheld words", False, 0))
    mark_written(get_pending(), "Reminders:\n  - withheld words (id: w0000001)\n")
    assert held(project) == {"a0000001": 0, "w0000001": 0}

"""Stats and the build name each store file with lines recall cannot read; the session start says nothing.

A line is counted when the file's own reader passes over it, by that reader's
own numbering, so the count and what is read cannot drift apart. The line's
content is never said, only its number: it may hold anything.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import sys
import sysconfig
from pathlib import Path

import pytest

from synapt.recall import corrections
from synapt.recall.channel import ChannelMessage
from synapt.recall.journal import JournalEntry
from synapt.recall.knowledge import read_nodes, unreadable_lines

ALL_READ = "store files: all lines read"
try:
    from synapt.recall.journal import _parse_journal_bytes, damaged_line_numbers
    from synapt.recall.store_damage import damage_sentences, damaged_lines
except ImportError:  # each row goes red on its own where the count is not built
    _parse_journal_bytes = damaged_line_numbers = damage_sentences = damaged_lines = None

# Never to be printed: it stands for whatever a damaged line may hold.
SECRET = "PLUMSECRET"
CUT = ('{"id": "k-cut", "content": "' + SECRET + ' half').encode()


def _journal_line(n: int) -> bytes:
    return json.dumps(JournalEntry(timestamp=f"2026-03-0{n % 9 + 1}T10:00:00Z", session_id=f"s{n}",
                                   focus=f"garden plan {n}").to_dict()).encode()


def _knowledge_line(n: int) -> bytes:
    return json.dumps({"id": f"k{n}", "content": f"stake the tomatoes {n}", "category": "garden",
                       "confidence": 0.8}).encode()


def _corrections_line(n: int) -> bytes:
    return json.dumps({"question": f"when {n}", "wrong_answer": "May", "right_answer": "June"}).encode()


def _channel_line(n: int) -> bytes:
    return json.dumps(ChannelMessage(timestamp="2026-03-01T10:00:00Z", channel="dev", type="message",
                                     body=f"beds dug {n}", from_agent="gardener").to_dict()).encode()


def _inbox_line(n: int) -> bytes:
    return json.dumps({"message_id": f"d{n}", "from": "gardener", "to": "planner",
                       "timestamp": "2026-03-01T10:00:00Z", "body": f"seed order {n}"}).encode()


def _write(path: Path, lines: list[bytes], end: bytes = b"\n") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(end.join(lines) + end)
    return path


@pytest.fixture
def store(owned_recall_root, tmp_path, monkeypatch):
    """Where each store file lives in this test's own store."""
    monkeypatch.setenv("SYNAPT_SHARED_CHANNELS_DIR", str(tmp_path / "channels"))
    data = owned_recall_root / ".synapt" / "recall"
    return {
        "journal": (data / "worktrees" / "pytest-owned" / "journal.jsonl", _journal_line),
        "knowledge": (data / "knowledge.jsonl", _knowledge_line),
        "corrections": (corrections._corrections_path(), _corrections_line),
        "channel": (tmp_path / "channels" / "dev.jsonl", _channel_line),
        "inbox": (tmp_path / "channels" / "_cross-org" / "direct" / "planner.jsonl", _inbox_line),
    }


def _said(found=None) -> list[str]:
    return damage_sentences(damaged_lines() if found is None else found)


@pytest.mark.parametrize("kind", ["journal", "knowledge", "corrections", "channel", "inbox"])
def test_a_damaged_middle_line_is_named_for_each_store_file(store, kind):
    for other, (path, good) in store.items():
        _write(path, [good(1), good(2), good(3)])
    path, good = store[kind]
    _write(path, [good(1), CUT, good(3)])
    assert _said() == [f"{path.name}: 1 line can't be read (line 2); it is skipped, not deleted"]


def _set_aside_file(store) -> tuple[Path, list[bytes]]:
    """A made-up file of set-aside facts beside this test's facts file: two entries round two damaged lines and a blank."""
    path = store["knowledge"][0].with_name("knowledge-set-aside.jsonl")
    entry = [json.dumps({"key": f"key{n}", "id": f"k{n}", "new_id": f"n{n}", "status": "active",
                         "text": f"{SECRET} prune the figs {n}"}).encode() for n in (1, 2)]
    return path, [entry[0], CUT, b"", b'{"key": 5}', entry[1]]


@pytest.mark.parametrize("end", [b"\n", b"\r\n"])
def test_a_damaged_line_among_the_set_aside_facts_is_named(store, end):
    """It may be the last saved copy of a fact, so stats must not say that all lines were read."""
    from synapt.recall.knowledge import drop_set_aside, set_aside_facts

    path, lines = _set_aside_file(store)
    _write(path, lines, end=end)
    assert _said() == [f"{path.name}: 2 lines can't be read (lines 2 and 4); they are skipped, not deleted"]
    assert [e["new_id"] for e in set_aside_facts()] == ["n1", "n2"]  # the reader passes over the lines that are named
    # "Not deleted": taking an entry out of the file keeps both.
    assert drop_set_aside("n1")
    assert [len(numbers) for p, numbers in damaged_lines() if p == path] == [2]
    assert CUT in path.read_bytes() and b'{"key": 5}' in path.read_bytes()


def test_a_whole_set_aside_file_is_not_named(store):
    path, lines = _set_aside_file(store)
    _write(path, [lines[0], lines[4]])
    assert (path, []) in damaged_lines() and _said() == []


@pytest.mark.parametrize("kind", ["journal", "knowledge", "corrections", "channel", "inbox"])
def test_crlf_line_ends_count_the_same_lines(store, kind):
    path, good = store[kind]
    _write(path, [good(1), CUT, good(3), CUT], end=b"\r\n")
    crlf = damaged_lines()
    _write(path, [good(1), CUT, good(3), CUT])
    assert crlf == damaged_lines() == [(path, [2, 4])]


@pytest.mark.parametrize(("bad", "sentence"), [
    ([2], "1 line can't be read (line 2); it is skipped, not deleted"),
    ([2, 4], "2 lines can't be read (lines 2 and 4); they are skipped, not deleted"),
    ([2, 3, 4], "3 lines can't be read (lines 2, 3 and 4); they are skipped, not deleted"),
    ([2, 3, 5, 7, 8], "5 lines can't be read (lines 2, 3, 5 and 2 more); they are skipped, not deleted"),
])
def test_the_count_and_the_numbers_are_said_as_ruled(store, bad, sentence):
    path, good = store["journal"]
    _write(path, [CUT if n in bad else good(n) for n in range(1, 10)])
    assert _said() == [f"journal.jsonl: {sentence}"]


def test_the_journal_count_is_the_journal_readers_own_list(store):
    """The numbered lines are exactly those the journal's reader passes over, kind for kind."""
    path, good = store["journal"]
    lines = [good(1), b"", CUT, b'["2026-03-02T10:00:00Z", "a list"]', b'{"timestamp": 1772445600}',
             b'{"timestamp": "2026-03-02T10:00:00Z", "focus": "caf\xe9 beds"}', b"   ", good(2),
             b'{"timestamp": "2026-03-02T10:00:00Z", "done": 5, "auto": "yes"}', b'"just text"']
    _write(path, lines, end=b"\r\n")
    numbers = damaged_line_numbers(path)
    _, damaged, _ = _parse_journal_bytes(path.read_bytes())
    on_disk = path.read_bytes().split(b"\n")
    assert [on_disk[n - 1] for n in numbers] == damaged
    assert numbers == [3, 4, 5, 6, 10]


def test_the_knowledge_count_is_the_fact_readers_own_list(store):
    path, good = store["knowledge"]
    _write(path, [good(1), CUT, b'{"id": ""}', good(2), b"[1]"])
    found = dict(damaged_lines())[path]
    assert len(found) == len(unreadable_lines(path)) == 3
    assert found == [2, 3, 5]


def test_a_fact_line_with_a_value_of_the_wrong_kind_is_named_and_left_out(store):
    """JSON that is a fact with a value of the wrong kind: the reader leaves it out, and the count names it.

    An older line of that fact can be read; the reader leaves it out with the newer one, but it is not named.
    """
    path, good = store["knowledge"]
    older = json.dumps({"id": "k-kind", "content": "water at dawn", "category": "garden", "confidence": 0.8,
                        "revision": 1}).encode()
    wrong = json.dumps({"id": "k-kind", "content": "water at dusk", "category": "garden", "confidence": "high",
                        "revision": 2}).encode()
    _write(path, [good(1), older, wrong, good(2)])
    assert sorted(n.id for n in read_nodes(path)) == ["k1", "k2"]
    assert unreadable_lines(path) == [wrong]
    assert _said() == ["knowledge.jsonl: 1 line can't be read (line 3); it is skipped, not deleted"]


def test_the_knowledge_count_says_nothing_and_a_reader_after_it_still_warns(store, caplog):
    """The count names the lines in its own words; the fact reader's warning is left to the reader."""
    path, good = store["knowledge"]
    _write(path, [good(1), CUT, good(2)])
    with caplog.at_level(logging.WARNING, logger="synapt.recall.knowledge"):
        assert _said() == ["knowledge.jsonl: 1 line can't be read (line 2); it is skipped, not deleted"]
        counted = [r.getMessage() for r in caplog.records if r.name == "synapt.recall.knowledge"]
        assert unreadable_lines(path) == [CUT]
    read = [r.getMessage() for r in caplog.records if r.name == "synapt.recall.knowledge"]
    assert counted == []
    assert len(read) == 1 and "1 line(s) could not be read (first at line 2)" in read[0]


def test_a_clean_store_says_all_lines_read(store):
    for path, good in store.values():
        _write(path, [good(1), good(2)])
    assert _said() == []
    assert [p for p, numbers in damaged_lines()] == [p for p, _ in store.values()]


def test_a_missing_or_empty_file_is_not_named(store):
    path, _ = store["journal"]
    assert damaged_lines() == []
    _write(store["knowledge"][0], [])
    store["knowledge"][0].write_bytes(b"")
    assert damaged_lines() == [(store["knowledge"][0], [])]
    assert _said() == []


@pytest.mark.skipif(os.name != "posix" or os.geteuid() == 0, reason="needs a file its owner cannot read")
def test_a_file_that_cannot_be_opened_is_named_without_a_count(store):
    path, good = store["journal"]
    _write(path, [good(1), CUT])
    path.chmod(0)
    try:
        assert _said() == ["journal.jsonl: can't be read, so its lines were not counted"]
    finally:
        path.chmod(0o600)


def test_two_files_of_one_name_are_named_by_their_paths(store, owned_recall_root):
    path, good = store["journal"]
    other = owned_recall_root / ".synapt" / "recall" / "worktrees" / "second" / "journal.jsonl"
    _write(path, [good(1), CUT])
    _write(other, [CUT, good(1)])
    assert sorted(_said()) == sorted([
        f"{other}: 1 line can't be read (line 1); it is skipped, not deleted",
        f"{path}: 1 line can't be read (line 2); it is skipped, not deleted",
    ])


def test_no_content_of_a_damaged_line_is_said(store):
    for path, good in store.values():
        _write(path, [good(1), CUT, CUT, CUT, CUT, CUT])
    said = "\n".join(_said())
    assert said.count("5 lines can't be read") == 5
    assert SECRET not in said and "k-cut" not in said


def test_stats_counts_the_store_of_the_index_it_reads(store, owned_recall_root, tmp_path, monkeypatch):
    from synapt.recall.store_damage import said_for_index

    path, good = store["journal"]
    _write(path, [good(1), CUT])
    sentence = "journal.jsonl: 1 line can't be read (line 2); it is skipped, not deleted"
    assert said_for_index(owned_recall_root / ".synapt" / "recall" / "index") == [sentence]
    other = tmp_path / "other"
    (other / ".synapt" / "recall").mkdir(parents=True)
    monkeypatch.chdir(other)  # the working directory names no store that matters
    assert said_for_index(other / ".synapt" / "recall" / "index") == [ALL_READ]
    assert said_for_index(tmp_path / "odd-index") == []


def test_a_count_that_fails_costs_nothing_else(store, owned_recall_root, monkeypatch):
    from synapt.recall import store_damage as sd

    def broken(*a, **k):
        raise RuntimeError("cannot count")

    monkeypatch.setattr(sd, "damaged_lines", broken)
    assert sd.said_for_index(owned_recall_root / ".synapt" / "recall" / "index") == []
    assert sd.said_after_build(owned_recall_root) == []


# ---------------------------------------------------------------------------
# Real defaults: recall's own commands in a child, nothing patched
# ---------------------------------------------------------------------------

sys.path.insert(0, str(Path(__file__).parent))
from _store_text import _COMMAND, _run, made_up_store  # noqa: E402


def test_stats_build_and_start_on_a_store_with_one_damaged_line(tmp_path):
    store = made_up_store(tmp_path / "s", "harmless", stop_after="journal")
    assert [s.returncode for s in store.steps] == [0] * 5, [(s.name, s.stderr[-400:]) for s in store.steps]
    clean_stats = _run(store, "stats-clean", [*_COMMAND, "stats"], None)
    clean_build = _run(store, "build-clean", [*_COMMAND, "build", "--no-embeddings"], None)
    assert clean_stats.returncode == 0 and clean_build.returncode == 0
    assert "  " + ALL_READ in clean_stats.stdout.splitlines()
    assert "can't be read" not in clean_build.stdout and ALL_READ not in clean_build.stdout

    [journal] = store.store.glob("worktrees/*/journal.jsonl")
    lines = journal.read_bytes().split(b"\n")
    journal.write_bytes(b"\n".join([lines[0], CUT, *lines[1:]]))
    sentence = "journal.jsonl: 1 line can't be read (line 2); it is skipped, not deleted"

    stats = _run(store, "stats", [*_COMMAND, "stats"], None)
    build = _run(store, "build", [*_COMMAND, "build", "--no-embeddings"], None)
    start = _run(store, "start", [*_COMMAND, "hook", "session-start"], None)
    tool = _run(store, "tool", [sys.executable, "-c",
                                "from synapt.recall.server import recall_stats; print(recall_stats())"], None)
    assert (stats.returncode, build.returncode, start.returncode, tool.returncode) == (0, 0, 0, 0)
    assert "  " + sentence in stats.stdout.splitlines() and ALL_READ not in stats.stdout
    assert "  " + sentence in build.stdout.splitlines()
    assert sentence in tool.stdout.splitlines()
    assert "can't be read" not in start.stdout + start.stderr and ALL_READ not in start.stdout
    for step in (stats, build, start, tool):
        assert SECRET not in step.stdout + step.stderr
    assert CUT in journal.read_bytes().split(b"\n")


def test_stats_says_a_damaged_fact_line_once_and_not_as_a_warning_too(tmp_path):
    store = made_up_store(tmp_path / "s", "harmless", stop_after="save")
    assert [s.returncode for s in store.steps] == [0] * 4, [(s.name, s.stderr[-400:]) for s in store.steps]
    facts = store.store / "knowledge.jsonl"
    facts.write_bytes(facts.read_bytes() + CUT + b"\n")
    sentence = "knowledge.jsonl: 1 line can't be read (line 2); it is skipped, not deleted"

    stats = _run(store, "stats", [*_COMMAND, "stats"], None)
    assert stats.returncode == 0, stats.stderr[-400:]
    assert stats.stdout.splitlines().count("  " + sentence) == 1
    assert "could not be read" not in stats.stderr and "can't be read" not in stats.stderr
    assert SECRET not in stats.stdout + stats.stderr
    assert CUT in facts.read_bytes().split(b"\n")


def test_stats_of_an_index_of_another_shape_says_nothing_of_store_files(tmp_path):
    store = made_up_store(tmp_path / "s", "harmless", stop_after="build")
    odd = tmp_path / "odd-index"
    shutil.copytree(store.store / "index", odd)
    stats = _run(store, "stats-odd", [*_COMMAND, "stats", "--index", str(odd)], None)
    assert stats.returncode == 0, stats.stderr[-400:]
    assert ALL_READ not in stats.stdout and "can't be read" not in stats.stdout


# ---------------------------------------------------------------------------
# A look makes nothing: in a workspace whose manifest has an address, the rooms
# live in a folder under HOME that only opening a room should make
# ---------------------------------------------------------------------------


def _address(workspace: Path) -> Path:
    """Make *workspace* a gripspace whose manifest has an address; return its rooms folder under HOME."""
    (workspace / ".gitgrip" / "spaces" / "main").mkdir(parents=True, exist_ok=True)
    (workspace / ".gitgrip" / "griptrees.json").write_text("{}\n")
    (workspace / ".gitgrip" / "spaces" / "main" / "gripspace.yml").write_text(
        "version: 2\nmanifest:\n  url: git@github.com:example-org/garden.git\nrepos: {}\n")
    return Path.home() / ".synapt" / "channels" / "example-org" / "garden"


def _listing(*folders: Path) -> set[str]:
    return {str(p) for folder in folders for p in folder.rglob("*")}


@pytest.fixture
def addressed(tmp_path, monkeypatch):
    """A workspace with an address and a HOME of its own, no shared rooms folder; the workspace, HOME and rooms folder."""
    home, workspace = tmp_path / "home", tmp_path / "ws"
    home.mkdir()
    workspace.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.delenv("SYNAPT_SHARED_CHANNELS_DIR", raising=False)
    monkeypatch.chdir(workspace)
    rooms = _address(workspace)
    _write(workspace / ".synapt" / "recall" / "knowledge.jsonl", [_knowledge_line(1)])
    return workspace, home, rooms


def test_a_look_at_the_counts_makes_no_rooms_folder(addressed):
    from synapt.recall.store_damage import said_after_build, said_for_index

    workspace, home, rooms = addressed
    before = _listing(home, workspace)
    assert said_for_index(workspace / ".synapt" / "recall" / "index") == [ALL_READ]
    assert said_after_build(workspace) == []
    assert _listing(home, workspace) == before
    assert not rooms.exists() and not (home / ".synapt").exists()


def test_a_damaged_room_line_in_the_rooms_folder_under_home_is_still_named(addressed):
    from synapt.recall.store_damage import said_for_index

    workspace, home, rooms = addressed
    _write(rooms / "dev.jsonl", [_channel_line(1), CUT, _channel_line(3)])
    sentence = "dev.jsonl: 1 line can't be read (line 2); it is skipped, not deleted"
    assert said_for_index(workspace / ".synapt" / "recall" / "index") == [sentence]


@pytest.mark.parametrize("case", ["shared", "global", "local"])
def test_the_named_rooms_folder_is_the_one_opening_a_room_uses_and_only_that_makes_it(addressed, tmp_path,
                                                                                     monkeypatch, case):
    from synapt.recall import channel

    workspace, home, rooms = addressed
    if case == "shared":  # in the workspace with an address, so the shared folder must outrank it
        monkeypatch.setenv("SYNAPT_SHARED_CHANNELS_DIR", str(tmp_path / "shared"))
        project, folder = workspace, tmp_path / "shared"
    elif case == "global":
        project, folder = workspace, rooms
    else:
        project = tmp_path / "plain"
        project.mkdir()
        folder = project / ".synapt" / "recall" / "channels"
    assert channel._named_channels_dir(project) == (folder, case == "global")
    assert not folder.exists()
    assert channel._channels_dir(project) == folder
    assert folder.is_dir() == (case == "global")


def test_opening_a_room_by_a_post_still_makes_its_folder(addressed):
    from synapt.recall.channel import channel_post

    workspace, home, rooms = addressed
    channel_post("dev", "beds dug", agent_name="gardener", project_dir=workspace)
    assert (rooms / "dev.jsonl").is_file()


def _addressed_store(folder: Path):
    """A store built in a plain project, which is then given an address; its rooms folder under HOME is not made."""
    store = made_up_store(folder, "harmless", stop_after="build")
    assert [s.returncode for s in store.steps] == [0] * 2, [(s.name, s.stderr[-400:]) for s in store.steps]
    rooms = store.home / ".synapt" / "channels" / "example-org" / "garden"
    shutil.rmtree(store.home / ".synapt", ignore_errors=True)  # the build makes it; this is a person who never did
    (store.project / ".gitgrip" / "spaces" / "main").mkdir(parents=True)
    (store.project / ".gitgrip" / "griptrees.json").write_text("{}\n")
    (store.project / ".gitgrip" / "spaces" / "main" / "gripspace.yml").write_text(
        "version: 2\nmanifest:\n  url: git@github.com:example-org/garden.git\nrepos: {}\n")
    return store, rooms


# The installed command when there is one beside this Python, else the module.
_INSTALLED = shutil.which("synapt", path=sysconfig.get_path("scripts"))


def test_stats_by_the_installed_command_makes_no_rooms_folder(tmp_path):
    store, rooms = _addressed_store(tmp_path / "s")
    before = _listing(store.home, store.project)
    stats = _run(store, "stats", [_INSTALLED, "recall", "stats"] if _INSTALLED else [*_COMMAND, "stats"], None)
    assert stats.returncode == 0, stats.stderr[-400:]
    assert "  " + ALL_READ in stats.stdout.splitlines()
    new = _listing(store.home, store.project) - before
    # Stats opens the index, and the base's stats leaves these two beside it too.
    assert new <= {str(store.store / "index" / "recall.db-shm"), str(store.store / "index" / "recall.db-wal")}, new
    assert not rooms.exists() and not (store.home / ".synapt").exists()


def test_stats_leaves_out_a_rooms_folder_the_store_path_policy_refuses(tmp_path, monkeypatch, capsys,
                                                                      register_protected_root):
    from synapt.cli import main
    from synapt.recall import core

    store, rooms = _addressed_store(tmp_path / "s")
    _write(rooms / "dev.jsonl", [_channel_line(1), CUT, _channel_line(3)])
    _write(store.store / "knowledge.jsonl", [_knowledge_line(1), CUT])
    # Planted as the guard's own rows plant it: the policy now refuses this HOME's rooms.
    register_protected_root(store.home / ".synapt" / "channels")
    monkeypatch.setattr(Path, "home", staticmethod(lambda: store.home))
    for name, value in store.env().items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv("SYNAPT_SHARED_CHANNELS_DIR", raising=False)
    monkeypatch.chdir(store.project)
    monkeypatch.setattr(sys, "argv", ["synapt", "recall", "stats"])
    core._gripspace_cache.clear()
    before = _listing(store.home, store.project)
    try:
        main()
    except SystemExit as stop:
        assert not stop.code, capsys.readouterr().err[-400:]
    out = capsys.readouterr().out
    assert "  knowledge.jsonl: 1 line can't be read (line 2); it is skipped, not deleted" in out.splitlines()
    assert "dev.jsonl" not in out and SECRET not in out
    new = _listing(store.home, store.project) - before
    assert new <= {str(store.store / "index" / "recall.db-shm"), str(store.store / "index" / "recall.db-wal")}, new


def test_a_build_in_an_addressed_workspace_makes_only_its_store_and_the_rooms_folder_it_made_before(tmp_path):
    store, rooms = _addressed_store(tmp_path / "s")
    before = _listing(store.home, store.project)
    build = _run(store, "build-again", [*_COMMAND, "build", "--no-embeddings"], None)
    assert build.returncode == 0, build.stderr[-400:]
    new = _listing(store.home, store.project) - before
    # The build on the base makes the rooms folder itself, when it notes what it must not change.
    folders = [store.home / ".synapt", store.home / ".synapt" / "channels", rooms.parent, rooms]
    assert {p for p in new if not p.startswith(str(store.store) + os.sep)} == {str(p) for p in folders}

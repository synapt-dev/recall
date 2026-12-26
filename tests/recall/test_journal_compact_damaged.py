"""compact_journal keeps a line it cannot read, byte for byte.

A tidy dedups the journal and writes it again.  A line the reader could not
read (no UTF-8, no JSON, JSON but no object, an object with a needed field
missing) is not an entry it can sort or dedup, but it is the person's line:
it goes into the new file unchanged, after the good lines, and alone it never
causes a rewrite.  Each row checks the count of good lines first.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

import synapt.recall.journal as journal_mod
from synapt.recall.journal import JournalEntry, compact_journal

DAMAGED = [
    b'{"timestamp": "2026-01-09T10:00:00+00:00", "focus": "caf\xe9"}',  # no UTF-8
    b"[1]",
    b"3",
    b'{"session_id": "no-time", "focus": "lacks timestamp"}',
    b'{"timestamp": "2026-01-0',  # cut short
]


def _good(i: int, day: int) -> bytes:
    return json.dumps(JournalEntry(
        timestamp=f"2026-01-{day:02d}T10:00:00+00:00",
        session_id=f"s{i}", focus=f"entry {i}").to_dict()).encode()


def _journal(tmp_path: Path, dup: bool = True) -> Path:
    good = [_good(0, 5), _good(1, 2), _good(2, 7)]
    lines = [good[0], DAMAGED[0], good[1], DAMAGED[1], DAMAGED[2],
             good[2], DAMAGED[3], DAMAGED[4]]
    if dup:
        lines.insert(3, good[0])  # an exact copy: the tidy removes it
    path = tmp_path / "journal.jsonl"
    path.write_bytes(b"\n".join(lines) + b"\n")
    return path


def _good_count(path: Path) -> int:
    return len(journal_mod._parse_journal_bytes(path.read_bytes())[0])


def _damaged_in(path: Path) -> list[bytes]:
    return [l for l in path.read_bytes().split(b"\n") if l in DAMAGED]


def test_damaged_lines_kept_byte_for_byte_after_the_good(tmp_path):
    path = _journal(tmp_path)
    assert compact_journal(path) == 1
    lines = path.read_bytes().split(b"\n")
    good = [json.loads(l)["session_id"] for l in lines[:3]]
    assert good == ["s1", "s0", "s2"]  # sorted by time, the copy gone
    assert lines[3:] == DAMAGED + [b""]  # in their own order, at the end


def test_damaged_line_alone_causes_no_rewrite(tmp_path):
    path = _journal(tmp_path, dup=False)
    before = path.read_bytes()
    assert _good_count(path) == 3
    assert compact_journal(path) == 0
    assert path.read_bytes() == before


def test_tidy_twice_gives_the_same_bytes(tmp_path):
    path = _journal(tmp_path)
    assert compact_journal(path) == 1
    once = path.read_bytes()
    assert _good_count(path) == 3
    assert compact_journal(path) == 0
    assert path.read_bytes() == once


def test_windows_branch_keeps_damaged_lines(tmp_path, monkeypatch):
    path = _journal(tmp_path)
    monkeypatch.setattr(journal_mod, "_RENAME_OVER_OPEN", False)

    def refuse(*a, **k):
        raise AssertionError("the in-place branch renames nothing")

    monkeypatch.setattr(os, "replace", refuse)
    assert compact_journal(path) == 1
    lines = path.read_bytes().split(b"\n")
    assert _good_count(path) == 3
    assert lines[3:] == DAMAGED + [b""]


def test_second_file_left_by_a_stop_is_met_and_damaged_lines_survive(tmp_path):
    path = _journal(tmp_path)
    half = tmp_path / ".journal.jsonl.tmp"
    half.write_bytes(b'{"timestamp": "2026-01-01T00:00:00+00:00", "session_id": "half"}\n')
    assert compact_journal(path) == 1
    assert not half.exists()
    data = path.read_bytes()
    assert _good_count(path) == 3
    assert b'"half"' not in data
    assert _damaged_in(path) == DAMAGED


@pytest.mark.parametrize("bad", DAMAGED, ids=["no-utf8", "list", "number", "no-field", "cut"])
def test_each_kind_alone_is_kept(tmp_path, bad):
    path = tmp_path / "journal.jsonl"
    path.write_bytes(b"\n".join([_good(0, 3), bad, _good(0, 3), _good(1, 1)]) + b"\n")
    assert compact_journal(path) == 1
    lines = path.read_bytes().split(b"\n")
    assert [json.loads(l)["session_id"] for l in lines[:2]] == ["s1", "s0"]
    assert lines[2:] == [bad, b""]


# Readers: one damaged line of any kind must not stop a reading of the journal.
BIG_NUMBER = b'{"n": ' + b"1" * 5000 + b"}"  # json.loads: plain ValueError
DEEP = b"[" * 100000 + b"]" * 100000  # json.loads: RecursionError
ALL_KINDS = DAMAGED + [BIG_NUMBER, DEEP]


def _one_kind(tmp_path: Path, bad: bytes) -> Path:
    path = tmp_path / "journal.jsonl"
    path.write_bytes(b"\n".join([_good(0, 5), bad, _good(1, 2), _good(2, 7)]) + b"\n")
    return path


@pytest.mark.parametrize("bad", ALL_KINDS, ids=lambda b: repr(b[:20]))
def test_read_entries_skips_each_kind(tmp_path, bad):
    entries = journal_mod.read_entries(_one_kind(tmp_path, bad), n=10)
    assert len(entries) == 3
    assert [e.session_id for e in entries] == ["s2", "s0", "s1"]


@pytest.mark.parametrize("bad", ALL_KINDS, ids=lambda b: repr(b[:20]))
def test_session_ids_skip_each_kind(tmp_path, bad):
    ids = journal_mod._read_all_session_ids(_one_kind(tmp_path, bad))
    assert {"s0", "s1", "s2"} <= ids
    assert ids - {"s0", "s1", "s2"} == ({"no-time"} if b"no-time" in bad else set())


@pytest.mark.parametrize("bad", ALL_KINDS, ids=lambda b: repr(b[:20]))
def test_repair_journal_reads_past_each_kind(tmp_path, bad):
    report = journal_mod.repair_journal(_one_kind(tmp_path, bad), dry_run=True)
    assert report["total_entries"] == 3
    assert report["line_count"] == 4


@pytest.mark.parametrize("bad", [BIG_NUMBER, DEEP], ids=["big_number", "deep"])
def test_compact_keeps_line_json_cannot_convert(tmp_path, bad):
    path = tmp_path / "journal.jsonl"
    path.write_bytes(b"\n".join([_good(0, 5), _good(0, 5), bad, _good(1, 2)]) + b"\n")
    assert compact_journal(path) == 1
    lines = path.read_bytes().split(b"\n")
    assert len(journal_mod._read_all_entries(path)) == 2
    assert bad in lines


# A readable object whose time is not text, or whose session is a list or an
# object: the readers sort by the time and hash the session, so it is skipped.
WRONG_TYPE = [
    b'{"timestamp": 5, "focus": "number time"}',
    b'{"timestamp": null, "focus": "null time"}',
    b'{"timestamp": ["x"], "focus": "list time"}',
    b'{"timestamp": {"a": 1}, "focus": "object time"}',
    b'{"timestamp": "2026-01-09T10:00:00+00:00", "session_id": ["x"]}',
    b'{"timestamp": "2026-01-09T10:00:00+00:00", "session_id": {"a": 1}}',
]

# Every other wrong type is read: (line, field, value read).  The time is the
# oldest, so the newest entry is still entry 2.
_T = '{"timestamp": "2026-01-01T10:00:00+00:00", "session_id": "w", '
READ_AS = [
    (_T + '"done": "one text"}', "done", ["one text"]),
    (_T + '"next_steps": "go on"}', "next_steps", ["go on"]),
    (_T + '"focus": null}', "focus", ""),
    (_T + '"done": null}', "done", []),
    (_T + '"auto": null}', "auto", False),
    # A flag is true only when it is true.
    (_T + '"auto": "false"}', "auto", False),
    (_T + '"auto": "true"}', "auto", False),
    (_T + '"auto": 1}', "auto", False),
    (_T + '"enriched": "true"}', "enriched", False),
    (_T + '"repair": [1]}', "repair", False),
    (_T + '"auto": true}', "auto", True),
    (_T + '"focus": 9}', "focus", ""),
    (_T + '"focus": true}', "focus", ""),
    (_T + '"focus": ["x"]}', "focus", ""),
    (_T + '"focus": {"a": 1}}', "focus", ""),
    (_T + '"decisions": 5}', "decisions", []),
    (_T + '"decisions": {"a": 1}}', "decisions", []),
    ('{"timestamp": "2026-01-01T10:00:00+00:00", "session_id": 7}', "session_id", ""),
    ('{"timestamp": "2026-01-01T10:00:00+00:00", "session_id": null}', "session_id", ""),
    # An item of a list that is not text is dropped; the text items stay.
    (_T + '"done": [5]}', "done", []),
    (_T + '"decisions": [null]}', "decisions", []),
    (_T + '"next_steps": [{"task": "a"}]}', "next_steps", []),
    (_T + '"files_modified": ["a", 3]}', "files_modified", ["a"]),
    (_T + '"git_log": [true, "abc1234 first"]}', "git_log", ["abc1234 first"]),
    # Half of an emoji alone, as recall writes it from a cut text, is U+FFFD;
    # two halves side by side are the emoji.
    (_T + '"focus": "bean beds \\ud83d"}', "focus", "bean beds \ufffd"),
    (_T + '"done": ["\\ude00 sown"]}', "done", ["\ufffd sown"]),
    ('{"timestamp": "2026-01-01T10:00:00+00:00", "session_id": "\\ud800"}', "session_id", "\ufffd"),
    (_T + '"focus": "bean \\ud83d\\ude00"}', "focus", "bean \U0001f600"),
]
_READ_IDS = [f"{field}={line[len(_T):][:24]}" for line, field, _ in READ_AS]


@pytest.mark.parametrize("line,field,value", READ_AS, ids=_READ_IDS)
def test_read_entries_reads_wrong_type_as(tmp_path, line, field, value):
    entries = journal_mod.read_entries(_one_kind(tmp_path, line.encode()), n=10)
    assert len(entries) == 4
    assert [e.focus for e in entries[:3]] == ["entry 2", "entry 0", "entry 1"]
    assert getattr(entries[3], field) == value
    assert type(getattr(entries[3], field)) is type(value)


@pytest.mark.parametrize("line,field,value", READ_AS, ids=_READ_IDS)
def test_repair_journal_reads_wrong_type_as(tmp_path, line, field, value):
    report = journal_mod.repair_journal(_one_kind(tmp_path, line.encode()), dry_run=True)
    assert report["total_entries"] == 4
    assert report["line_count"] == 4


@pytest.mark.parametrize("line,field,value", READ_AS, ids=_READ_IDS)
def test_session_start_reads_wrong_type_as(tmp_path, line, field, value, capsys, monkeypatch):
    from synapt.recall import cli

    path = _one_kind(tmp_path, line.encode())
    monkeypatch.setattr("sys.argv", ["synapt", "journal", "--read", "--path", str(path)])
    try:
        cli.main()
    except SystemExit as stop:
        assert stop.code in (0, None)
    assert "Last session (2026-01-07T10:00): entry 2" in capsys.readouterr().out


@pytest.mark.parametrize("line,field,value", READ_AS, ids=_READ_IDS)
def test_compact_writes_wrong_type_line_as_it_was(tmp_path, line, field, value):
    bad = line.encode()
    path = tmp_path / "journal.jsonl"
    path.write_bytes(b"\n".join([_good(0, 5), _good(0, 5), bad, _good(1, 2)]) + b"\n")
    assert compact_journal(path) == 1
    assert len(journal_mod._read_all_entries(path)) == 3
    assert path.read_bytes() == b"\n".join([bad, _good(1, 2), _good(0, 5)]) + b"\n"


def test_compact_writes_each_kept_line_own_bytes(tmp_path):
    odd = [
        b'{"timestamp": "2026-01-03T10:00:00+00:00", "session_id": "f", "focus": 5}',
        b'{"timestamp": "2026-01-04T10:00:00+00:00", "session_id": "d", "done": "text"}',
        b'{"timestamp": "2026-01-06T10:00:00+00:00", "session_id": "u", "focus": "x", "later": 1}',
    ]
    path = tmp_path / "journal.jsonl"
    path.write_bytes(b"\n".join([_good(0, 5), _good(0, 5)] + odd + [_good(1, 2)]) + b"\n")
    assert compact_journal(path) == 1
    assert path.read_bytes() == b"\n".join(
        [_good(1, 2), odd[0], odd[1], _good(0, 5), odd[2]]) + b"\n"


def test_lines_apart_only_in_items_that_are_not_text_are_no_copies(tmp_path):
    odd = [(_T + '"done": ["x", 5]}').encode(), (_T + '"done": ["x", 6]}').encode(),
           (_T + '"done": ["x"]}').encode()]
    path = tmp_path / "journal.jsonl"
    path.write_bytes(b"\n".join([_good(0, 5), _good(0, 5)] + odd + [_good(1, 2)]) + b"\n")
    assert [e.done for e in journal_mod._read_all_entries(path)[2:5]] == [["x"]] * 3
    assert compact_journal(path) == 1
    assert path.read_bytes() == b"\n".join(odd + [_good(1, 2), _good(0, 5)]) + b"\n"


def _session(day: int, **kw) -> bytes:
    d = {"timestamp": f"2026-01-{day:02d}T10:00:00+00:00", "session_id": "m"}
    d.update(kw)
    return json.dumps(d).encode()


@pytest.mark.parametrize("flag", ["false", "true", 1, [1], {"a": 1}], ids=repr)
def test_flag_that_is_not_true_or_false_keeps_its_line_beside_a_manual_entry(tmp_path, flag):
    manual = _session(3, focus="mine", done=["sowed"])
    odd = _session(2, focus="also mine", auto=flag)
    path = tmp_path / "journal.jsonl"
    path.write_bytes(b"\n".join([manual, odd, manual]) + b"\n")
    assert len(journal_mod._read_all_entries(path)) == 3
    assert compact_journal(path) == 1  # the copy of the manual entry
    assert path.read_bytes() == b"\n".join([odd, manual]) + b"\n"


def test_auto_entry_beside_a_manual_one_is_still_removed(tmp_path):
    manual = _session(3, focus="mine")
    stub = _session(4, auto=True, files_modified=["beds.md"])
    path = tmp_path / "journal.jsonl"
    path.write_bytes(b"\n".join([stub, manual]) + b"\n")
    assert len(journal_mod._read_all_entries(path)) == 2
    assert compact_journal(path) == 1
    assert path.read_bytes() == manual + b"\n"


def test_auto_entry_beside_a_flag_read_as_false_is_removed(tmp_path):
    # The line whose flag cannot be read counts as written by a person.
    odd = _session(3, focus="mine", auto="true")
    stub = _session(4, auto=True, files_modified=["beds.md"])
    path = tmp_path / "journal.jsonl"
    path.write_bytes(b"\n".join([stub, odd]) + b"\n")
    assert len(journal_mod._read_all_entries(path)) == 2
    assert compact_journal(path) == 1
    assert path.read_bytes() == odd + b"\n"


def test_storage_keeps_the_entry_objects_it_was_given(tmp_path):
    # compact_journal finds each kept entry's own line by id(entry).
    lines = [_session(3, focus="mine"), _session(3, focus="mine"), _session(4, auto=True),
             _good(0, 5), _good(1, 2), _session(5, focus="later")]
    entries, _, own = journal_mod._parse_journal_bytes(b"\n".join(lines))
    lost = [journal_mod._lost_in_reading(e, line) for e, line in zip(entries, own)]
    kept = journal_mod._compact_for_storage(entries, lost)
    assert len(kept) == 4
    assert all(any(k is e for e in entries) for k in kept)


def test_half_an_emoji_is_read_as_u_fffd_in_keys_and_nested_values():
    line = (b'{"timestamp": "2026-01-01T10:00:00+00:00", "k\\ud83d": {"n": ["\\udc00 x", {"\\ud83d": 1}]},'
            b' "w": "\\ud83d\\ude00"}')
    assert journal_mod._journal_line_object(line) == {
        "timestamp": "2026-01-01T10:00:00+00:00", "k\ufffd": {"n": ["\ufffd x", {"\ufffd": 1}]}, "w": "\U0001f600"}


def test_lines_apart_only_in_which_half_they_hold_are_no_copies(tmp_path):
    odd = [(_T + f'"focus": "bean {half}"}}').encode() for half in ("\\ud83d", "\\ude00", "\\ud83e")]
    path = tmp_path / "journal.jsonl"
    path.write_bytes(b"\n".join([_good(0, 5), _good(0, 5)] + odd + [_good(1, 2)]) + b"\n")
    assert [e.focus for e in journal_mod._read_all_entries(path)[2:5]] == ["bean \ufffd"] * 3
    assert compact_journal(path) == 1
    assert path.read_bytes() == b"\n".join(odd + [_good(1, 2), _good(0, 5)]) + b"\n"


@pytest.mark.parametrize("bad", WRONG_TYPE, ids=lambda b: repr(b[:40]))
def test_read_entries_skips_wrong_type(tmp_path, bad):
    entries = journal_mod.read_entries(_one_kind(tmp_path, bad), n=10)
    assert [e.session_id for e in entries] == ["s2", "s0", "s1"]


@pytest.mark.parametrize("bad", WRONG_TYPE, ids=lambda b: repr(b[:40]))
def test_repair_journal_reads_past_wrong_type(tmp_path, bad):
    report = journal_mod.repair_journal(_one_kind(tmp_path, bad), dry_run=True)
    assert report["total_entries"] == 3
    assert report["line_count"] == 4


@pytest.mark.parametrize("bad", WRONG_TYPE, ids=lambda b: repr(b[:40]))
def test_compact_keeps_wrong_type_line(tmp_path, bad):
    path = tmp_path / "journal.jsonl"
    path.write_bytes(b"\n".join([_good(0, 5), _good(0, 5), bad, _good(1, 2)]) + b"\n")
    assert compact_journal(path) == 1
    lines = path.read_bytes().split(b"\n")
    assert len(journal_mod._read_all_entries(path)) == 2
    assert lines[2:] == [bad, b""]


@pytest.mark.parametrize("bad", WRONG_TYPE, ids=lambda b: repr(b[:40]))
def test_session_start_read_past_wrong_type(tmp_path, bad, capsys, monkeypatch):
    from synapt.recall import cli

    path = _one_kind(tmp_path, bad)
    monkeypatch.setattr("sys.argv", ["synapt", "journal", "--read", "--path", str(path)])
    try:
        cli.main()
    except SystemExit as stop:
        assert stop.code in (0, None)
    assert "Last session (2026-01-07T10:00): entry 2" in capsys.readouterr().out


def test_session_start_hook_tidies_and_keeps_damaged_lines(tmp_path):
    """Through recall's own session start: the copy goes, every damaged line stays."""
    import subprocess
    import sys

    project = tmp_path / "project"
    project.mkdir()
    subprocess.run(["git", "-C", str(project), "init", "-q"], check=True)
    path = journal_mod._journal_path(project)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_journal(tmp_path).read_bytes())
    def copies() -> int:
        return sum(b'"s0"' in line for line in path.read_bytes().split(b"\n"))

    assert copies() == 2
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("SYNAPT_", "GRIPSPACE", "CLAUDE", "CODEX", "GIT_")) and k != "AGENT_NAME"}
    src = str(Path(journal_mod.__file__).resolve().parents[2])
    env.update(HOME=str(tmp_path / "home"), USERPROFILE=str(tmp_path / "home"), HF_HUB_OFFLINE="1",
               PYTHONPATH=src + os.pathsep + env.get("PYTHONPATH", ""))
    event = {"source": "startup", "session_id": "s-start", "cwd": str(project)}
    done = subprocess.run([sys.executable, "-m", "synapt.recall.cli", "hook", "session-start"], cwd=project,
                          env=env, input=json.dumps(event).encode(), capture_output=True, timeout=120)
    assert done.returncode == 0, done.stderr.decode("utf-8", "replace")[-2000:]
    assert copies() == 1, "the session start did not tidy this journal"
    assert _damaged_in(path) == DAMAGED

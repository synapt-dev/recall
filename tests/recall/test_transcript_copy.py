"""Archived transcripts are scrubbed copies, and stay so. The key is made up."""

import argparse
import contextlib
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import time

import pytest

import synapt.recall.cli as cli
import synapt.recall.codex as codex
import synapt.recall.generations as generations
import synapt.recall.transcript_copy as tc
from synapt.recall.archive import _merge_transcript_archives, archive_transcripts
from synapt.recall.codex import archive_codex_transcripts
from synapt.recall.core import project_archive_dir
from synapt.recall.freshness import check_index_freshness
from synapt.recall.scrub import scrub_jsonl

KEY = "ghp_" + "Ab1" * 12


def _line(i, text=KEY):
    """One turn as the programs write it: no space after a comma or a colon."""
    return json.dumps({"type": "user", "uuid": f"u{i}", "sessionId": "s1",
                       "timestamp": f"2026-01-01T00:{i:02d}:00Z",
                       "message": {"role": "user", "content": f"question {i} {text}"}},
                      separators=(",", ":")) + "\n"


def _write(path, data, at):
    """Its own clock: two writes in one tick must still have two times."""
    path.write_bytes(data.encode("utf-8") if isinstance(data, str) else data)
    os.utime(path, ns=(at * 10**9, at * 10**9))


@pytest.fixture(params=["claude", "codex"])
def step(request, tmp_path, monkeypatch):
    """The source file, its copy, and one archive step, for each of the two programs."""
    monkeypatch.delenv("SYNAPT_RECALL_ROOT", raising=False)
    monkeypatch.delenv("GRIPSPACE_ROOT", raising=False)
    project, sources = tmp_path / "project", tmp_path / "sources"
    project.mkdir()
    sources.mkdir()
    source = sources / "s1.jsonl"
    if request.param == "claude":
        run = lambda: archive_transcripts(project, sources)  # noqa: E731
    else:
        monkeypatch.setattr(codex, "list_codex_transcripts", lambda *a, **k: [source])
        run = lambda: archive_codex_transcripts(project)  # noqa: E731
    folder = project_archive_dir(project)
    folder.mkdir(parents=True, exist_ok=True)
    return source, folder / "s1.jsonl", run


def test_a_copy_is_scrubbed_when_it_is_made_and_the_source_is_left_alone(step):
    source, copy, run = step
    _write(source, _line(1), 100)
    assert run() == [copy]
    assert KEY not in copy.read_text() and "question 1" in copy.read_text()
    assert source.read_text() == _line(1)


def test_a_copy_has_the_time_of_its_source(step):
    source, copy, run = step
    _write(source, _line(1), 100)
    run()
    assert copy.stat().st_mtime_ns == 100 * 10**9


def test_a_copy_that_is_gone_is_made_again(step):
    source, copy, run = step
    _write(source, _line(1), 100)
    run()
    copy.unlink()
    assert tc._record_path(copy).exists(), "the case: the record is still there"
    assert run() == [copy] and "question 1" in copy.read_text()


def test_a_copy_is_written_under_the_lock(step, monkeypatch):
    source, copy, run = step
    order = []
    monkeypatch.setattr(tc, "lock_exclusive", lambda f: order.append("lock"))
    real = tc._copy
    monkeypatch.setattr(tc, "_copy", lambda *a: order.append("copy") or real(*a))
    _write(source, _line(1), 100)
    run()
    assert order == ["lock", "copy"]


def test_a_cleaned_copy_stays_as_it_is_over_two_more_steps(step):
    source, copy, run = step
    _write(source, _line(1), 100)
    run()
    before = copy.read_bytes(), copy.stat().st_mtime_ns
    assert len(before[0]) < source.stat().st_size, "the case: the copy is the smaller one"
    assert (run(), run()) == ([], [])
    assert (copy.read_bytes(), copy.stat().st_mtime_ns) == before


def test_a_copy_that_a_rescrub_cleaned_with_later_patterns_is_not_copied_over(step, monkeypatch):
    source, copy, run = step
    _write(source, _line(1, "a phrase only a later pattern takes out"), 100)
    run()
    later = lambda path: path.write_text(path.read_text().replace("only a later pattern", "X"))  # noqa: E731
    with monkeypatch.context() as patch:
        patch.setattr(tc, "scrub_jsonl", later)
        tc.scrub_again(copy)
    after = copy.read_bytes()
    assert b"phrase X takes" in after and copy.stat().st_mtime_ns == 100 * 10**9
    assert run() == [] and copy.read_bytes() == after


def test_a_rescrub_works_under_the_lock(step, monkeypatch):
    source, copy, run = step
    _write(source, _line(1), 100)
    run()
    order = []
    real = tc.scrub_jsonl
    monkeypatch.setattr(tc, "lock_exclusive", lambda f: order.append("lock"))
    monkeypatch.setattr(tc, "scrub_jsonl", lambda path: order.append("scrub") or real(path))
    tc.scrub_again(copy)
    assert order == ["lock", "scrub"]


def test_a_source_that_grows_after_a_rescrub_is_copied_whole(step, monkeypatch):
    source, copy, run = step
    _write(source, _line(1, "a phrase only a later pattern takes out") + _line(2, "plain")[:-20], 100)
    run()
    line, whole = tc.scrub_line, tc.scrub_jsonl
    later = lambda text: text.replace("only a later pattern", "X")  # noqa: E731
    monkeypatch.setattr(tc, "scrub_line", lambda text: later(line(text)))
    monkeypatch.setattr(tc, "scrub_jsonl", lambda path: path.write_text(later(whole(path).read_text())))
    tc.scrub_again(copy)
    _write(source, _line(1, "a phrase only a later pattern takes out") + _line(2, "plain") + _line(3), 200)
    assert run() == [copy]
    assert [json.loads(text)["uuid"] for text in copy.read_text().splitlines()] == ["u1", "u2", "u3"]
    assert "phrase X takes" in copy.read_text() and not list(copy.parent.glob("*.other-*"))


def test_a_copy_that_an_older_version_wrote_over_raw_is_scrubbed_again(step):
    """An older version sees a copy smaller than the original, and copies the raw file over it."""
    source, copy, run = step
    _write(source, _line(1) + _line(2), 100)
    run()
    clean = copy.read_bytes()
    _write(copy, source.read_bytes(), 100)
    run()
    assert copy.read_bytes() == clean and tc.read_record(copy)


def test_a_copy_that_was_cut_from_outside_is_made_whole_again(step):
    source, copy, run = step
    _write(source, _line(1) + _line(2) + _line(3), 100)
    run()
    whole = copy.read_bytes()
    for cut in (len(whole) // 2, whole.index(b"\n") + 1, 0):
        copy.write_bytes(whole[:cut])
        assert run() == [copy] and copy.read_bytes() == whole
    assert not list(copy.parent.glob("*.other-*"))


def test_a_source_that_grew_is_copied_whole_and_scrubbed(step):
    source, copy, run = step
    _write(source, _line(1), 100)
    run()
    _write(source, _line(1) + _line(2) + _line(3), 200)
    assert run() == [copy]
    lines = [json.loads(line)["message"]["content"] for line in copy.read_text().splitlines()]
    assert [text.split()[1] for text in lines] == ["1", "2", "3"] and KEY not in copy.read_text()


def test_only_the_new_lines_of_a_grown_source_are_scrubbed(step, monkeypatch):
    source, copy, run = step
    _write(source, _line(1) + _line(2), 100)
    run()
    seen, real = [], tc.scrub_line
    monkeypatch.setattr(tc, "scrub_line", lambda raw: seen.append(raw) or real(raw))
    _write(source, _line(1) + _line(2) + _line(3), 200)
    run()
    assert seen == [_line(3)]


def test_a_last_line_that_was_not_finished_is_read_again_when_it_is(step):
    source, copy, run = step
    whole = _line(1) + _line(2)
    half = whole[:-25]
    assert half.endswith(KEY[:19]), "the case: the source ends inside the key"
    _write(source, half, 100)
    run()
    _write(source, whole + _line(3), 200)
    run()
    assert [json.loads(line)["uuid"] for line in copy.read_text().splitlines()] == ["u1", "u2", "u3"]
    assert KEY not in copy.read_text()


def test_a_source_that_was_replaced_by_a_longer_one_is_read_from_the_start(step):
    source, copy, run = step
    _write(source, _line(1), 100)
    run()
    _write(source, _line(7) + _line(8), 200)
    run()
    assert [json.loads(line)["uuid"] for line in copy.read_text().splitlines()] == ["u7", "u8"]


def test_a_copy_changed_since_its_record_is_made_anew_when_the_source_grows(step):
    source, copy, run = step
    _write(source, _line(1) + _line(2), 100)
    run()
    copy.write_text(copy.read_text()[40:])
    _write(source, _line(1) + _line(2) + _line(3), 200)
    run()
    assert [json.loads(line)["uuid"] for line in copy.read_text().splitlines()] == ["u1", "u2", "u3"]


@pytest.mark.parametrize("left", [_line(9), _line(1)[:50]], ids=["replaced", "cut"])
def test_a_shorter_source_does_not_take_the_place_of_a_longer_copy(step, left):
    source, copy, run = step
    whole = _line(1) + _line(2)
    _write(source, whole, 100)
    run()
    before = copy.read_bytes()
    # longer than the scrubbed copy or not, it is shorter than what the copy was made from
    for text in (left, whole[:len(before) + 5]):
        _write(source, text, 200)
        assert len(text) < len(whole)
        assert run() == [] and copy.read_bytes() == before


def test_the_second_shorter_source_above_is_longer_than_the_copy(step):
    source, copy, run = step
    _write(source, _line(1) + _line(2), 100)
    run()
    assert copy.stat().st_size + 5 < len(_line(1) + _line(2))


def test_an_edit_that_keeps_the_length_is_copied(step):
    source, copy, run = step
    _write(source, _line(1, "aaaa"), 100)
    run()
    _write(source, _line(1, "bbbb"), 200)
    assert run() == [copy] and "bbbb" in copy.read_text()


@pytest.mark.parametrize("source_now", ["same", "cut", "grown"])
def test_an_archive_from_before_the_records_is_kept_and_scrubbed(step, source_now):
    source, copy, run = step
    whole = _line(1) + _line(2)
    _write(copy, whole, 100)
    _write(source, {"same": whole, "cut": _line(1), "grown": whole + _line(3)}[source_now], 100)
    run()
    kept = [json.loads(line)["uuid"] for line in copy.read_text().splitlines()]
    assert kept == {"same": ["u1", "u2"], "cut": ["u1", "u2"], "grown": ["u1", "u2", "u3"]}[source_now]
    assert not list(copy.parent.glob("*.other-*"))
    assert KEY not in copy.read_text()
    after = copy.read_bytes()
    assert run() == [] and copy.read_bytes() == after


def test_an_old_copy_with_nothing_to_take_out_is_not_written_again(step):
    source, copy, run = step
    _write(copy, _line(1, "plain"), 100)
    _write(source, _line(1, "plain"), 100)
    before = copy.stat()
    run()
    assert (copy.stat().st_ino, copy.stat().st_mtime_ns) == (before.st_ino, before.st_mtime_ns)


def test_bytes_that_are_no_text_go_through_and_stop_nothing(step):
    source, copy, run = step
    odd = b'{"type":"x","n":"\xff\xfe"}\n'
    _write(source, odd + _line(1).encode(), 100)
    run()
    assert copy.read_bytes().startswith(odd) and KEY.encode() not in copy.read_bytes()


def test_a_rescrub_goes_on_past_bytes_that_are_no_text(tmp_path):
    odd = b'{"type":"x","n":"\xff\xfe"}\n'
    path = tmp_path / "s.jsonl"
    path.write_bytes(odd + _line(1).encode())
    scrub_jsonl(path)
    assert path.read_bytes().startswith(odd) and KEY.encode() not in path.read_bytes()


def test_an_unreadable_record_counts_as_none(step):
    source, copy, run = step
    _write(source, _line(1), 100)
    run()
    good = json.loads(tc._record_path(copy).read_text())
    odd = [json.dumps({**good, "size": None}), json.dumps({**good, "mtime_ns": "9"}), json.dumps({**good, "sha256": 1})]
    for text in ("", "[]", '{"size": 1}', *odd):
        tc._record_path(copy).write_text(text)
        assert tc.read_record(copy) is None
    _write(source, _line(1) + _line(2), 200)
    assert run() == [copy] and KEY not in copy.read_text()


def test_a_copy_that_fails_part_way_leaves_the_old_one_and_no_part(step, monkeypatch):
    source, copy, run = step
    _write(source, _line(1), 100)
    run()
    before = copy.read_bytes()
    _write(source, _line(1) + _line(2), 200)
    monkeypatch.setattr(tc, "scrub_line", lambda raw: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        run()
    assert copy.read_bytes() == before and not list(copy.parent.glob("*.tmp")) and not list(copy.parent.glob(".*.tmp"))
    monkeypatch.undo()


def test_an_unchanged_source_waits_for_no_lock_and_writes_nothing(step, monkeypatch):
    source, copy, run = step
    _write(source, _line(1), 100)
    run()
    monkeypatch.setattr(tc, "lock_exclusive", lambda f: pytest.fail("waited for the lock"))
    assert run() == []


# An import, or an older version, can leave a copy that was not made from the original here. One takes the
# place of the other only when it begins with it, both scrubbed. The keys are in the early turns, so a raw size says too much.

SHORT = _line(1, f"{KEY} " * 6) + _line(2, f"{KEY} " * 6)
LONG = SHORT + _line(3, "plain")


@pytest.fixture
def both(tmp_path):
    """An archive with the copy of an original, and one import into it."""
    source, archive, there = tmp_path / "s1.jsonl", tmp_path / "archive", tmp_path / "there"
    archive.mkdir()
    there.mkdir()

    def take(text, clean=False):
        _write(there / "s1.jsonl", text, 150)
        if clean:
            scrub_jsonl(there / "s1.jsonl")
            os.utime(there / "s1.jsonl", ns=(150 * 10**9, 150 * 10**9))
        return _merge_transcript_archives(there, archive)

    return source, archive / "s1.jsonl", take


def _turns(copy):
    """The numbers of the turns in *copy*, which must be clean and have no unfinished file beside it."""
    text = copy.read_text()
    assert KEY not in text
    assert {f.name for f in copy.parent.iterdir()} <= {"s1.jsonl", "s1.jsonl.source", ".copy.lock"}
    return [int(json.loads(line)["message"]["content"].split()[1]) for line in text.splitlines()]


@pytest.mark.parametrize("clean", [False, True])
def test_a_longer_import_is_taken_and_stays_until_the_original_is_longer(both, clean):
    source, copy, take = both
    _write(source, SHORT, 100)
    tc.update_copy(source, copy)
    assert take(LONG, clean) == 1 and _turns(copy) == [1, 2, 3]
    assert copy.stat().st_mtime_ns == 150 * 10**9
    assert not tc.update_copy(source, copy) and _turns(copy) == [1, 2, 3]
    assert tc.original_size(copy, 0) == source.stat().st_size, "so the index counts as up to date with the original"
    _write(source, LONG[:-9], 200)
    assert not tc.update_copy(source, copy) and _turns(copy) == [1, 2, 3]
    _write(source, LONG + _line(4) + _line(5), 300)
    assert tc.update_copy(source, copy) and _turns(copy) == [1, 2, 3, 4, 5]


@pytest.mark.parametrize("clean", [False, True])
def test_a_shorter_import_does_not_take_the_place_of_a_longer_copy(both, clean):
    source, copy, take = both
    _write(source, LONG, 100)
    tc.update_copy(source, copy)
    source.unlink()
    assert len(SHORT) > copy.stat().st_size, "the case: raw, the shorter one is the larger file"
    assert take(SHORT, clean) == 0 and _turns(copy) == [1, 2, 3]
    assert take(LONG, clean) == 0, "nor does the same talk again"


def test_a_longer_clean_import_takes_the_place_of_a_raw_copy_that_is_the_larger_file(both):
    _source, copy, take = both
    _write(copy, SHORT, 100)
    assert take(LONG, clean=True) == 1 and _turns(copy) == [1, 2, 3]


def test_a_rescrubbed_copy_from_an_older_version_stays_when_its_original_was_cut(both):
    source, copy, _take = both
    _write(copy, LONG, 100)
    scrub_jsonl(copy)
    _write(source, SHORT, 100)
    assert not tc.update_copy(source, copy) and _turns(copy) == [1, 2, 3]


def test_a_raw_copy_from_an_older_version_does_not_count_as_longer_than_its_grown_original(both):
    source, copy, _take = both
    _write(copy, SHORT, 100)
    _write(source, LONG, 200)
    assert tc.update_copy(source, copy) and _turns(copy) == [1, 2, 3]


def test_an_edit_is_copied_also_when_less_is_left_of_it_after_scrubbing(both):
    source, copy, _take = both
    _write(source, _line(1, "x" * len(KEY)), 100)
    tc.update_copy(source, copy)
    held = copy.stat().st_size
    _write(source, _line(1), 200)
    assert tc.update_copy(source, copy) and _turns(copy) == [1] and copy.stat().st_size < held


def _parted(copy):
    """The turns of every version that is kept, that under the first name first. All are clean."""
    files = [copy, *sorted(copy.parent.glob("*.other-*.jsonl"))]
    assert not any(KEY in f.read_text() for f in files)
    return [[json.loads(line)["message"]["content"].split()[1] for line in f.read_text().splitlines() if line] for f in files]


def _kept(copy):
    """The turns of the only version there is."""
    [turns] = _parted(copy)
    return turns


PART, OTHER = SHORT + _line(7) + _line(8), SHORT + _line(9)


@pytest.mark.parametrize("here, there", [(PART, OTHER), (OTHER, PART)])
def test_an_import_that_parts_from_the_copy_is_kept_beside_it(both, here, there, capsys):
    source, copy, take = both
    turns = {PART: ["1", "2", "7", "8"], OTHER: ["1", "2", "9"]}
    _write(source, here, 100)
    tc.update_copy(source, copy)
    assert take(there) == 1 and _parted(copy) == [turns[here], turns[there]]
    assert "Both are kept" in capsys.readouterr().err
    assert take(there) == take(there[: there.rindex("{")]) == 0, "it is held already, and so is its beginning"
    assert take(there + _line(11)) == 1 and _parted(copy) == [turns[here], turns[there] + ["11"]]
    _write(source, here + _line(12), 200)
    assert tc.update_copy(source, copy) and _parted(copy) == [turns[here] + ["12"], turns[there] + ["11"]]
    assert capsys.readouterr().err == "", "said once"


@pytest.mark.parametrize("held, now, when", [
    (PART, OTHER, 200), (OTHER, PART, 200),
    (PART, OTHER, 100),  # shorter and no newer: only the lines say that something is missing
    (OTHER, OTHER.replace("question 9", "question 8"), 200),  # the same size: only the time says it
], ids=["shorter", "longer", "shorter and no newer", "same size"])
def test_a_copy_from_an_older_version_that_parts_from_its_original_is_kept_beside_it(both, held, now, when, capsys):
    source, copy, _take = both
    turns = {PART: ["1", "2", "7", "8"], OTHER: ["1", "2", "9"]}
    turns.setdefault(now, ["1", "2", "8"])
    _write(copy, held, 100)
    _write(source, now, when)
    assert tc.update_copy(source, copy) and _parted(copy) == [turns[now], turns[held]]
    assert "Both are kept" in capsys.readouterr().err
    assert not tc.update_copy(source, copy) and _parted(copy) == [turns[now], turns[held]]


def test_the_turns_of_two_versions_that_part_are_both_in_the_index(tmp_path, monkeypatch):
    project, archive, sources = _old_archive(tmp_path, monkeypatch, 1)
    _hook(monkeypatch, project, sources)
    _write(archive / "s1.jsonl", PART, 100)
    _write(sources / "s1.jsonl", OTHER, 200)
    cli._archive_and_build(project, use_embeddings=False, incremental=True)
    text = _indexed(project)
    assert all(f"question {i} " in text for i in (1, 2, 7, 8, 9)) and KEY not in text


def _cleaned_by_0_30(path, text, at):
    """0.30 wrote every line anew, with spaces and with letters for their escapes, and left out empty lines."""
    _write(path, text, at)
    scrub_jsonl(path)
    lines = [json.loads(line) for line in path.read_text().splitlines() if line]
    _write(path, "".join(json.dumps(line, ensure_ascii=False) + "\n" for line in lines), at)


def test_a_copy_that_an_older_version_cleaned_is_no_second_version(both, capsys):
    source, copy, take = both
    talk = _line(1) + "\n" + _line(2, "caf\u00e9") + _line(3)
    _cleaned_by_0_30(copy, talk, 100)
    assert "\\u00e9" in talk and "\\u00e9" not in copy.read_text(encoding="utf-8"), "the case"
    _write(source, talk + _line(4), 200)
    assert tc.update_copy(source, copy) and _kept(copy) == ["1", "2", "3", "4"]
    _cleaned_by_0_30(copy, talk, 100)
    assert take(talk) == 0 and _kept(copy) == ["1", "2", "3"]
    assert take(talk + _line(4)) == 1 and _kept(copy) == ["1", "2", "3", "4"]
    assert capsys.readouterr().err == ""


@pytest.mark.parametrize("one, other, same", [
    (b'{"a":1,"b":[2]}\n', b'{"a": 1, "b": [2]}\r\n', True), (b"no json\n", b"no json", True),
    (b'{"a":1}', b'{"a":true}', False), (b'{"a":1}', b'{"a":2}', False), (b"no json", b"nor this", False),
    (b"[" * 200_000, b"[" * 200_001, False), (b'{"a":1}', b"", False),
], ids=["spaces", "no json", "one and true", "other value", "other text", "too deep", "nothing"])
def test_two_lines_are_the_same_when_they_say_the_same(one, other, same):
    assert tc._same(one, other) is same and tc._same(other, one) is same


def test_two_machines_that_import_from_each_other_hold_each_version_once(tmp_path):
    here, there = tmp_path / "here", tmp_path / "there"
    talks = {here: ["1", "2", "7", "8"], there: ["1", "2", "9"]}
    for folder, text in ((here, PART), (there, OTHER)):
        folder.mkdir()
        _write(folder / "s1.jsonl", text, 100)

    def give(giver, taker):
        pack = tmp_path / "pack"
        shutil.copytree(giver, pack, ignore=shutil.ignore_patterns(".copy.lock"))
        _merge_transcript_archives(pack, taker)
        shutil.rmtree(pack)

    for turn in ("31", "32", "33"):
        give(here, there)
        give(there, here)
        assert _parted(here / "s1.jsonl") == [talks[here], talks[there]]
        assert _parted(there / "s1.jsonl") == [talks[there], talks[here]]
        for folder in (here, there):  # what is said later on one machine reaches both
            with open(folder / "s1.jsonl", "a") as talk:
                talk.write(_line(int(turn)))
            talks[folder].append(turn)


def test_an_unfinished_last_line_does_not_make_two_versions(both):
    source, copy, _take = both
    whole = _line(1, "plain") + _line(2, "plain")
    _write(copy, whole[:-20], 100)
    _write(source, whole + _line(3, "plain"), 200)
    assert tc.update_copy(source, copy) and _turns(copy) == [1, 2, 3]


def test_a_last_line_that_only_lacks_its_end_is_a_line(both):
    source, copy, _take = both
    _write(copy, (SHORT + _line(7)).rstrip("\n"), 100)
    _write(source, SHORT + _line(9), 200)
    assert tc.update_copy(source, copy) and _parted(copy) == [["1", "2", "9"], ["1", "2", "7"]]


def test_an_import_of_a_new_transcript_is_scrubbed(both):
    _source, copy, take = both
    assert take(LONG) == 1 and _turns(copy) == [1, 2, 3]


def test_an_import_waits_for_the_lock(both, monkeypatch):
    _source, copy, take = both
    held = []
    monkeypatch.setattr(tc, "lock_exclusive", lambda f: held.append(copy.exists()))
    take(LONG)
    assert held == [False] and copy.exists()


@pytest.mark.parametrize("command", ["rescrub", "build --rescrub"])
def test_both_ways_to_rescrub_keep_the_record_with_the_copy(tmp_path, monkeypatch, command):
    project, archive, _sources = _old_archive(tmp_path, monkeypatch, 2)
    monkeypatch.chdir(project)
    cleaned = []
    monkeypatch.setattr(tc, "scrub_again", lambda copy: cleaned.append(copy.name))
    if command == "rescrub":
        cli.cmd_rescrub(argparse.Namespace(no_rebuild=True))
    else:
        monkeypatch.setattr(cli, "_check_legacy_index", lambda: sys.exit("the archives are done"))
        with pytest.raises(SystemExit, match="the archives are done"):
            cli.cmd_build(argparse.Namespace(rescrub=True, no_embeddings=True, incremental=True))
    assert cleaned == ["s1.jsonl", "s2.jsonl"] and _raw(archive) == cleaned


def test_a_rescrub_lasts_while_the_original_is_still_there_and_the_index_is_fresh(tmp_path, monkeypatch, capsys):
    """The whole way: a build, an old raw archive, the real rescrub, two ordinary builds, and the deep check."""
    monkeypatch.delenv("SYNAPT_RECALL_ROOT", raising=False)
    monkeypatch.delenv("GRIPSPACE_ROOT", raising=False)
    project, sources = tmp_path / "project", tmp_path / "sources"
    project.mkdir()
    sources.mkdir()
    monkeypatch.chdir(project)
    monkeypatch.setattr(cli, "project_transcript_dirs", lambda *a, **k: [sources])
    monkeypatch.setattr(codex, "list_codex_transcripts", lambda *a, **k: [])
    monkeypatch.setattr("synapt.recall.freshness._live_source_files", lambda *a, **k: sorted(sources.glob("*.jsonl")))
    source = sources / "s1.jsonl"
    _write(source, _line(1) + _line(2), 100)
    build = lambda: cli._archive_and_build(project, use_embeddings=False, incremental=True)  # noqa: E731
    build()
    copy = project_archive_dir(project) / "s1.jsonl"
    copy.write_bytes(source.read_bytes())  # as an older version left it
    cli.cmd_rescrub(argparse.Namespace(no_rebuild=False, no_embeddings=True))
    assert KEY not in copy.read_text()
    for _ in range(2):
        build()
        assert KEY not in copy.read_text()
    assert copy.stat().st_size < source.stat().st_size
    assert not check_index_freshness(project, deep=True).stale
    _write(source, _line(1) + _line(2) + _line(3), 200)
    assert check_index_freshness(project, deep=True).stale
    build()
    assert KEY not in copy.read_text() and "question 3" in copy.read_text()
    assert not check_index_freshness(project, deep=True).stale


# A step that nobody asked for, as in a hook, has a time budget.


@pytest.fixture(params=["claude", "codex"])
def many(request, tmp_path, monkeypatch):
    """Three sources, their raw copies from before the records, and one step with a budget."""
    project, archive, sources = _old_archive(tmp_path, monkeypatch, 3)
    if request.param == "claude":
        run = lambda budget=None: archive_transcripts(project, sources, budget=budget)  # noqa: E731
    else:
        monkeypatch.setattr(codex, "list_codex_transcripts", lambda *a, **k: sorted(sources.glob("*.jsonl")))
        run = lambda budget=None: archive_codex_transcripts(project, budget=budget)  # noqa: E731
    return archive, sources, run


def _old_archive(tmp_path, monkeypatch, count):
    monkeypatch.delenv("SYNAPT_RECALL_ROOT", raising=False)
    monkeypatch.delenv("GRIPSPACE_ROOT", raising=False)
    project, sources = tmp_path / "project", tmp_path / "sources"
    project.mkdir()
    sources.mkdir()
    archive = project_archive_dir(project)
    archive.mkdir(parents=True)
    for i in range(1, count + 1):
        for folder in (sources, archive):
            _write(folder / f"s{i}.jsonl", _line(i).replace('"s1"', f'"s{i}"'), 100 + i)
    return project, archive, sources


def _raw(archive):
    return sorted(f.name for f in archive.glob("*.jsonl") if KEY in f.read_text())


def test_a_budget_of_nothing_cleans_one_file_and_records_it(many):
    archive, _sources, run = many
    budget = tc.CopyBudget(0)
    run(budget)
    assert _raw(archive) == ["s1.jsonl", "s2.jsonl"] and budget.waiting == 2  # the newest was first
    assert tc.read_record(archive / "s3.jsonl") and not tc.read_record(archive / "s1.jsonl")


def test_three_short_runs_finish_what_one_build_would(many):
    archive, _sources, run = many
    waited = []
    for _ in range(4):
        budget = tc.CopyBudget(0)
        run(budget)
        waited.append(budget.waiting)
    assert waited == [2, 1, 0, 0] and _raw(archive) == []


def test_a_step_with_enough_time_or_without_a_budget_does_every_file(many):
    archive, _sources, run = many
    budget = tc.CopyBudget(60)
    run(budget)
    assert _raw(archive) == [] and budget.waiting == 0 and budget.words() == ""


def test_no_budget_means_every_file(many):
    archive, _sources, run = many
    run()
    assert _raw(archive) == []


def test_what_a_copy_lacks_goes_before_old_copies_and_the_newest_first(many):
    archive, sources, run = many
    _write(sources / "s1.jsonl", _line(1) + _line(4), 50)  # grown, though its time is the oldest
    assert run(tc.CopyBudget(0)) == [archive / "s1.jsonl"]
    _write(sources / "s0.jsonl", _line(5), 300)
    _write(sources / "s9.jsonl", _line(6), 200)
    assert run(tc.CopyBudget(0)) == [archive / "s0.jsonl"]
    assert run(tc.CopyBudget(0)) == [archive / "s9.jsonl"]


def test_what_a_source_got_since_its_record_is_copied_in_a_step_with_a_budget(many):
    archive, sources, run = many
    run()
    _write(sources / "s2.jsonl", _line(2) + _line(7), 400)
    assert run(tc.CopyBudget(60)) == [archive / "s2.jsonl"]
    assert "question 7" in (archive / "s2.jsonl").read_text()


def test_one_budget_covers_several_steps_and_its_clock_starts_with_the_first_file(many, monkeypatch):
    archive, _sources, run = many
    now = [1000.0]
    monkeypatch.setattr(tc.time, "monotonic", lambda: now[0])
    budget = tc.CopyBudget(20)
    now[0] = 5000.0  # what came before the first file does not count
    real = tc.update_copy
    monkeypatch.setattr(tc, "update_copy", lambda *pair: (now.__setitem__(0, now[0] + 11), real(*pair))[1])
    run(budget)
    assert _raw(archive) == ["s1.jsonl"] and budget.waiting == 1
    run(budget)
    assert _raw(archive) == ["s1.jsonl"] and budget.waiting == 2


def _hook(monkeypatch, project, sources, seconds=0):
    monkeypatch.chdir(project)
    monkeypatch.setattr(cli, "project_transcript_dirs", lambda *a, **k: [sources])
    monkeypatch.setattr(codex, "list_codex_transcripts", lambda *a, **k: [])
    monkeypatch.setattr(cli, "CopyBudget", lambda: tc.CopyBudget(seconds))


def _indexed(project):
    """The text of every turn in the live index, as it is stored there."""
    index = cli.project_index_dir(project)
    live = generations.read_current_generation(index)
    folder = generations.generation_dir(index, live) if live else index
    rows = []
    for name in folder.glob("*.db"):
        with contextlib.closing(sqlite3.connect(name)) as db:
            if db.execute("SELECT 1 FROM sqlite_master WHERE name='chunks'").fetchone():
                rows += db.execute("SELECT * FROM chunks WHERE id LIKE '%:t%'").fetchall()
    return " ".join(str(row) for row in rows)


def test_the_rebuild_a_hook_runs_stops_in_time_says_so_and_indexes_no_raw_text(tmp_path, monkeypatch, capsys):
    project, archive, sources = _old_archive(tmp_path, monkeypatch, 3)
    _hook(monkeypatch, project, sources)
    cli.cmd_rebuild(argparse.Namespace())
    assert _raw(archive) == ["s1.jsonl", "s2.jsonl"], "the case: two copies still wait"
    assert capsys.readouterr().err.strip().splitlines()[-1].startswith("synapt: 2 archived transcript(s) still wait")
    text = _indexed(project)
    assert all(f"question {i} " in text for i in (1, 2, 3)) and KEY not in text
    cli.cmd_rebuild(argparse.Namespace())
    cli.cmd_rebuild(argparse.Namespace())
    assert _raw(archive) == [] and "still wait" not in capsys.readouterr().err.strip().splitlines()[-1]
    text = _indexed(project)
    assert all(text.count(f"question {i} ") == 1 for i in (1, 2, 3)) and KEY not in text


def test_a_build_that_was_asked_for_does_every_file(tmp_path, monkeypatch):
    project, archive, sources = _old_archive(tmp_path, monkeypatch, 3)
    _hook(monkeypatch, project, sources)
    cli._archive_and_build(project, use_embeddings=False, incremental=True)
    assert _raw(archive) == []


@pytest.mark.parametrize("split", [False, True])
def test_the_budget_of_a_build_holds_for_codex_transcripts_too(tmp_path, monkeypatch, split):
    project, archive, sources = _old_archive(tmp_path, monkeypatch, 3)
    monkeypatch.setattr(cli, "project_transcript_dirs", lambda *a, **k: [])
    monkeypatch.setattr(codex, "list_codex_transcripts", lambda *a, **k: sorted(sources.glob("*.jsonl")))
    budget = tc.CopyBudget(0)
    cli._archive_and_build_locked(project, None, use_embeddings=False, incremental=True, chatgpt_archive=None,
                                  source_dir=sources if split else None, copy_budget=budget)
    assert _raw(archive) == ["s1.jsonl", "s2.jsonl"] and budget.waiting == 2


@pytest.mark.parametrize("no_build, left", [(True, ["s1.jsonl", "s2.jsonl"]), (False, [])])
def test_catch_up_has_a_budget_at_session_start_only(tmp_path, monkeypatch, capsys, no_build, left):
    project, archive, sources = _old_archive(tmp_path, monkeypatch, 3)
    _hook(monkeypatch, project, sources)
    monkeypatch.setattr(cli, "_host_memory_verdict", lambda: ("refuse", "made up"))
    cli.cmd_catchup(argparse.Namespace(no_build=no_build))
    assert _raw(archive) == left
    assert ("2 archived transcript(s) still wait" in capsys.readouterr().err) is no_build


def test_the_precompact_hook_has_a_budget_and_says_what_waits(tmp_path, monkeypatch, capsys):
    project, archive, sources = _old_archive(tmp_path, monkeypatch, 3)
    _hook(monkeypatch, project, sources)
    monkeypatch.setattr(cli, "_host_memory_verdict", lambda: ("pass", "made up"))
    monkeypatch.setattr(cli, "_host_synapt_dir", lambda: tmp_path / "host")
    (tmp_path / "host").mkdir()
    monkeypatch.setattr(cli, "_sync_after_rebuild", lambda *a: None)
    monkeypatch.setattr(cli, "_precompact_journal_write", lambda *a: None)
    cli.cmd_hook(argparse.Namespace(event="precompact"))
    assert _raw(archive) == ["s1.jsonl", "s2.jsonl"]
    assert "2 archived transcript(s) still wait" in capsys.readouterr().err


def test_two_processes_at_once_leave_whole_clean_copies_and_records_that_fit(tmp_path):
    sources, archive = tmp_path / "sources", tmp_path / "archive"
    sources.mkdir()
    archive.mkdir()
    lines = [_line(i % 60, f"n{i} {KEY}") for i in range(400)]
    for name in ("a", "b", "c"):
        _write(sources / f"{name}.jsonl", "".join(lines), 200)
        _write(archive / f"{name}.jsonl", "".join(lines[:200]), 100)
    go = tmp_path / "go"
    script = """
import sys, time
from pathlib import Path
import synapt.recall.transcript_copy as tc
sources, archive, go, ready, seconds = [Path(a) for a in sys.argv[1:5]] + [float(sys.argv[5])]
ready.touch()
while not go.exists():
    time.sleep(0.001)
for _ in range(4):
    tc.update_copies([(s, archive / s.name) for s in sorted(sources.iterdir())],
                     tc.CopyBudget(0) if seconds == 0 else None)
"""
    both = [subprocess.Popen([sys.executable, "-c", script, str(sources), str(archive), str(go),
                              str(tmp_path / f"ready{n}"), str(n)], cwd=tmp_path) for n in (0, 1)]
    end = time.monotonic() + 30
    while not all((tmp_path / f"ready{n}").exists() for n in (0, 1)) and time.monotonic() < end:
        time.sleep(0.005)
    go.touch()
    assert [p.wait(timeout=60) for p in both] == [0, 0]
    for name in ("a", "b", "c"):
        text, record = (archive / f"{name}.jsonl").read_text(), tc.read_record(archive / f"{name}.jsonl")
        assert KEY not in text and [f"n{i} " in line for i, line in enumerate(text.splitlines())] == [True] * 400
        assert record["copy_size"] == record["copy_to"] == (archive / f"{name}.jsonl").stat().st_size
        assert record["size"] == record["read_to"] == (sources / f"{name}.jsonl").stat().st_size
    assert not list(archive.glob("*.tmp"))

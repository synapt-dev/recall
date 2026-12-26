"""`recall pack repair --drop-damaged`: a damaged pack index line beside
bytes of a session cut short stops a repair, since the line may be that
session's row. The stop stays the default and names the step; the step,
asked for by name with --write, sets the old index aside and drops the
line. Every store here is made through the real seal; all but the three of
the control row hold both faults."""
import os
import shlex
import shutil
import stat
import subprocess
import sys

import pytest

from synapt.recall import journal
from synapt.recall import transcript_pack as tp
from synapt.recall import transcript_pack_origin as tpo

from tests.recall.test_pack_repair import (  # noqa: F401
    STOPPER, cut, names, needs_rename_over_open, run, world)


def both_faults(world):
    """Cut the last packed session short in the pack and damage its row."""
    last = tp.read_idx(world["index"])[-1]
    with tp.pack_path(world["index"]).open("r+b") as f:
        f.truncate(last["pack_offset"] + last["compressed_length"] // 2)
    data = cut(world, 3)
    return data, (last["pack_offset"], tp.pack_path(world["index"]).stat().st_size)


def files(world):
    return {n: (tp.pack_dir(world["index"]) / n).read_bytes() for n in names(world)}


def asides(world):
    return sorted(n for n in names(world) if ".damaged-" in n)


def step_in(stderr):
    return stderr.split("run: ", 1)[1].strip()


# on Windows the stop names no step (its --write is refused there), and the
# step is a line for sh; the Windows row below holds what is said there
@needs_rename_over_open
@pytest.mark.parametrize("how", ["index", "space", "remote", "no-index"])
def test_the_stop_names_the_step_and_it_runs_as_printed(world, how):
    if how == "space":
        moved = world["tmp"] / "a folder" / "index"
        moved.parent.mkdir()
        shutil.move(world["index"], moved)
        world["index"], world["idx"] = moved, tp.idx_path(moved)
    if how == "no-index":
        from synapt.recall.core import project_index_dir
        home = project_index_dir(world["project"])
        home.parent.mkdir(parents=True)
        shutil.move(world["index"], home)
        world["index"], world["idx"] = home, tp.idx_path(home)
    extra = []
    if how == "remote":
        remote = world["tmp"] / "the remote"
        remote.mkdir()
        tpo.push_to_remote(world["index"], remote)
        extra = [str(remote)]
    damaged, (begin, end) = both_faults(world)
    before = files(world)
    argv = [sys.executable, "-m", "synapt.recall.cli", "pack", "repair", *extra, "--write"]
    if how != "no-index":
        argv += ["--index", str(world["index"])]
    stopped = subprocess.run(argv, cwd=world["project"], env=world["env"], stdin=subprocess.DEVNULL,
                             capture_output=True, text=True, timeout=120)
    assert stopped.returncode == 1, stopped.stdout + stopped.stderr
    assert "Stopped: a damaged line may be the row of a session in those bytes, so nothing was changed" \
        in stopped.stderr
    assert files(world) == before
    step = step_in(stopped.stderr)
    assert "--drop-damaged --write" in step
    assert ("--index" in step) == (how != "no-index")

    # run it exactly as printed, `synapt` being this checkout's
    shim = world["tmp"] / "bin"
    shim.mkdir()
    (shim / "synapt").write_text(f'#!/bin/sh\nexec {shlex.quote(sys.executable)} -m synapt.cli "$@"\n')
    (shim / "synapt").chmod(0o755)
    env = dict(world["env"], PATH=f"{shim}{os.pathsep}{world['env'].get('PATH', '')}")
    done = subprocess.run(step, shell=True, cwd=world["project"], env=env, stdin=subprocess.DEVNULL,
                          capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stdout + done.stderr
    assert f"bytes {begin} to {end}" in done.stdout
    assert [r["session_id"] for r in tp.read_idx(world["index"])] == ["aaaa1111", "bbbb2222"]
    assert [(tp.pack_dir(world["index"]) / n).read_bytes() for n in asides(world)] == [damaged]


def test_without_write_the_step_changes_nothing_and_says_what_it_would_drop(world):
    _, (begin, end) = both_faults(world)
    before = files(world)
    done = run(world, "--drop-damaged")
    assert done.returncode == 1, done.stdout + done.stderr
    assert (f"--drop-damaged would drop 1 damaged line(s) although they may be the rows of sessions in bytes "
            f"{begin} to {end} of the pack") in done.stdout
    assert "set aside beside it under a new name, never deleted" in done.stdout
    assert "Stopped" not in done.stderr
    assert files(world) == before


@needs_rename_over_open
def test_with_write_the_step_sets_the_old_index_aside_and_drops_the_line(world):
    damaged, (begin, end) = both_faults(world)
    world["idx"].chmod(0o640)
    pack = tp.pack_path(world["index"]).read_bytes()
    done = run(world, "--drop-damaged", "--write")
    assert done.returncode == 0, done.stdout + done.stderr
    [aside] = asides(world)
    copy = tp.pack_dir(world["index"]) / aside
    assert copy.read_bytes() == damaged
    assert stat.S_IMODE(copy.stat().st_mode) == 0o640
    assert (f"The 1 dropped line(s) may have been the rows of sessions in bytes {begin} to {end} of the pack; "
            f"the pack index as it was lies at {copy}") in done.stdout
    assert world["idx"].read_bytes() == b"".join(l + b"\n" for l in world["whole"].split(b"\n")[:2])
    assert tp.pack_path(world["index"]).read_bytes() == pack


@needs_rename_over_open
def test_after_the_step_seal_packs_the_dropped_session_once_and_verify_push_fetch_go_on(world):
    both_faults(world)
    assert run(world, "--drop-damaged", "--write").returncode == 0

    def pack(*a):
        return subprocess.run([sys.executable, "-m", "synapt.recall.cli", "pack", *a, "--index", str(world["index"])],
                              cwd=world["project"], env=world["env"], stdin=subprocess.DEVNULL,
                              capture_output=True, text=True, timeout=120)

    first, second = pack(), pack()
    assert first.returncode == 0 and "sealed cccc3333" in first.stdout, first.stdout + first.stderr
    assert second.returncode == 0 and "Sealed 0 session(s)" in second.stdout, second.stdout + second.stderr
    assert [r["session_id"] for r in tp.read_idx(world["index"])].count("cccc3333") == 1
    verify = pack("--verify")
    assert verify.returncode == 0 and "Verified 3 OK, 0 failed." in verify.stdout, verify.stdout + verify.stderr
    remote = world["tmp"] / "remote"
    remote.mkdir()
    pushed, fetched = pack("push", str(remote)), pack("fetch", str(remote))
    assert pushed.returncode == 0 and "pushed 3 segment(s)" in pushed.stdout, pushed.stderr
    assert fetched.returncode == 0 and "3 already present" in fetched.stdout, fetched.stderr


@needs_rename_over_open
def test_a_second_run_makes_a_second_name_and_keeps_the_first(world):
    first_damaged, _ = both_faults(world)
    assert run(world, "--drop-damaged", "--write").returncode == 0
    [first] = asides(world)
    held = world["idx"].read_bytes().split(b"\n")
    second_damaged = held[0] + b"\n" + held[1][:30] + b"\n"
    world["idx"].write_bytes(second_damaged)
    done = run(world, "--drop-damaged", "--write")
    assert done.returncode == 0, done.stdout + done.stderr
    copies = asides(world)
    assert len(copies) == 2 and first in copies
    assert (tp.pack_dir(world["index"]) / first).read_bytes() == first_damaged
    [second] = [n for n in copies if n != first]
    assert (tp.pack_dir(world["index"]) / second).read_bytes() == second_damaged


@needs_rename_over_open
@pytest.mark.parametrize("step", [False, True], ids=["plain", "step"])
def test_the_step_still_stops_for_sessions_with_no_name(world, step):
    damaged, _ = both_faults(world)
    shutil.move(world["transcripts"] / "bbbb2222.jsonl", world["tmp"] / "bbbb2222.jsonl")
    lines = damaged.split(b"\n")
    lines[1] = lines[1][:30]
    world["idx"].write_bytes(b"\n".join(lines))
    before = files(world)
    done = run(world, *(["--drop-damaged"] if step else []), "--write")
    assert done.returncode == 1, done.stdout + done.stderr
    assert "Stopped: 1 packed session(s) have no name, so nothing was changed." in done.stderr
    assert ("The damaged line(s) beside bytes cut short are not what is left" in done.stderr) == step
    # without the step, both reasons are said at once
    assert ("Stopped: a damaged line may be the row of a session" in done.stderr) == (not step)
    assert files(world) == before


@needs_rename_over_open
@pytest.mark.parametrize("fault", ["none", "damaged-line", "cut-short"])
def test_without_that_fault_the_step_does_what_plain_repair_does(world, fault):
    if fault == "damaged-line":
        cut(world, 2)
    if fault == "cut-short":
        last = tp.read_idx(world["index"])[-1]
        with tp.pack_path(world["index"]).open("r+b") as f:
            f.truncate(last["pack_offset"] + last["compressed_length"] // 2)
    start = files(world)
    seen = {}
    for step in (False, True):
        for name in names(world):
            if name not in start:
                os.remove(tp.pack_dir(world["index"]) / name)
        for name, data in start.items():
            (tp.pack_dir(world["index"]) / name).write_bytes(data)
        said = []
        for extra in ([], ["--write"]):
            done = run(world, *(["--drop-damaged"] if step else []), *extra)
            out = done.stdout
            for name in asides(world):
                out = out.replace(name, "ASIDE")
            said.append((done.returncode, out, done.stderr))
        seen[step] = (said, {("ASIDE" if ".damaged-" in n else n): d for n, d in files(world).items()})
    assert seen[True] == seen[False]


@needs_rename_over_open
@pytest.mark.parametrize("point", ["copy", "half"])
def test_stopped_between_setting_aside_and_the_new_index_reads_as_before(world, point):
    damaged, _ = both_faults(world)
    pack = tp.pack_path(world["index"]).read_bytes()
    said = run(world)
    stopper = world["tmp"] / "stopper.py"
    stopper.write_text(STOPPER)
    stopped = run(world, "--drop-damaged", "--write", argv0=[sys.executable, str(stopper), point])
    assert stopped.returncode == 9, stopped.stderr
    assert world["idx"].read_bytes() == damaged
    assert tp.pack_path(world["index"]).read_bytes() == pack
    again = run(world)
    assert (again.returncode, again.stdout, again.stderr) == (said.returncode, said.stdout, said.stderr)
    [aside] = asides(world)
    assert (tp.pack_dir(world["index"]) / aside).read_bytes() == damaged


@pytest.mark.parametrize("step", [False, True], ids=["plain", "step"])
def test_on_windows_the_stop_names_no_step_that_is_refused_there(world, monkeypatch, capsys, step):
    # runs on every system: the Windows line is held where --write rows skip
    both_faults(world)
    before = files(world)
    monkeypatch.setattr(journal, "_RENAME_OVER_OPEN", False)
    monkeypatch.chdir(world["project"])
    for k, v in world["env"].items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(sys, "argv", ["synapt", "pack", "repair", "--index", str(world["index"]),
                                      *(["--drop-damaged"] if step else [])])
    from synapt.recall import cli
    with pytest.raises(SystemExit) as stop:
        cli.main()
    said = capsys.readouterr()
    assert stop.value.code == 1
    if step:
        assert "--write cannot mend it on Windows yet; nothing was changed." in said.out
        assert "run again with --write" not in said.out
    else:
        assert "so nothing was changed; --write cannot mend it on Windows yet." in said.err
        assert "--drop-damaged" not in said.err and "run:" not in said.err
    assert files(world) == before


def test_the_step_is_in_help():
    done = subprocess.run([sys.executable, "-m", "synapt.recall.cli", "pack", "--help"],
                          capture_output=True, text=True, timeout=120, stdin=subprocess.DEVNULL)
    assert "--drop-damaged" in done.stdout

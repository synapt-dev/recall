"""Four holes in `recall pack repair`: a torn member in the middle of the
pack, a missing or empty pack index, a seal running beside a repair, and the
line a person reads on Windows."""
import gzip
import subprocess
import sys
import time

import pytest

from synapt.recall import journal
from synapt.recall import transcript_pack as tp

from tests.recall.test_pack_repair import cut, names, needs_rename_over_open, run, world  # noqa: F401


def tear_then_seal(world, *new):
    """Leave what a seal stopped in the middle of its pack write leaves (half
    a member, no row), then seal ``new`` sessions after it."""
    whole = gzip.compress(b'{"turn": 1, "s": "torn"}\n' * 50)
    with tp.pack_path(world["index"]).open("ab") as f:
        f.write(whole[: len(whole) // 2])
    for name in new:
        (world["transcripts"] / f"{name}.jsonl").write_text(f'{{"turn": 1, "s": "{name} said hello"}}\n')
    tp.seal_closed_sessions(world["transcripts"], world["index"])
    return tp.idx_path(world["index"]).read_bytes()


def test_a_seal_after_a_torn_member_packs_after_it(world):
    torn_at = tp.pack_path(world["index"]).stat().st_size
    tear_then_seal(world, "eeee5555")
    row = tp.session_pack_row(world["index"], "eeee5555")
    assert row["pack_offset"] > torn_at
    assert tp.verify_pack(world["index"]).all_ok


@needs_rename_over_open
def test_damaged_line_after_a_torn_member_stops_and_changes_nothing(world):
    data = tear_then_seal(world, "eeee5555")
    lines = data.split(b"\n")
    lines[-2] = lines[-2][:30]
    damaged = b"\n".join(lines)
    world["idx"].write_bytes(damaged)
    before = names(world)
    done = run(world, "--write")
    assert done.returncode == 1, done.stdout
    assert "hold a session that was cut short; they are left as they are" in done.stdout
    assert "nothing was changed" in done.stderr
    assert world["idx"].read_bytes() == damaged
    assert names(world) == before


@needs_rename_over_open
def test_a_lost_row_after_a_torn_member_is_made_again(world):
    data = tear_then_seal(world, "eeee5555")
    world["idx"].write_bytes(b"".join(l + b"\n" for l in data.split(b"\n")[:-2]))
    done = run(world, "--write")
    assert done.returncode == 0, done.stdout + done.stderr
    assert "session eeee5555: row lost, made again whole" in done.stdout
    assert world["idx"].read_bytes() == data


@needs_rename_over_open
@pytest.mark.parametrize("empty", [False, True], ids=["missing", "empty"])
def test_no_pack_index_says_so_and_write_makes_every_row(world, empty):
    if empty:
        world["idx"].write_bytes(b"")
    else:
        world["idx"].unlink()
    done = run(world)
    assert done.returncode == 1, done.stdout
    assert "There is no pack index" in done.stdout
    assert done.stdout.count("row lost, made again whole") == 3
    done = run(world, "--write")
    assert done.returncode == 0, done.stdout + done.stderr
    assert "aside" not in done.stdout
    assert sorted(world["idx"].read_bytes().splitlines()) == sorted(world["whole"].splitlines())
    assert names(world) == ["sessions.idx.jsonl", "sessions.pack"]


@needs_rename_over_open
def test_a_stopped_write_with_no_pack_index_leaves_the_folder_as_it_was(world):
    world["idx"].unlink()
    sorted(world["transcripts"].glob("*.jsonl"))[0].unlink()
    before = names(world)
    done = run(world, "--write")
    assert done.returncode == 1, done.stdout
    assert "nothing was changed" in done.stderr
    assert names(world) == before == ["sessions.pack"]


CHILD = """
import sys, time
from pathlib import Path
from synapt.recall import transcript_pack as tp
ready, go = Path(sys.argv[3]), Path(sys.argv[4])
real = tp._append_idx_row
def paused(idx_file, row):
    ready.touch()
    while not go.exists():
        time.sleep(0.05)
    return real(idx_file, row)
tp._append_idx_row = paused
tp.seal_closed_sessions(Path(sys.argv[1]), Path(sys.argv[2]))
"""


@needs_rename_over_open
def test_a_running_seal_and_a_repair_leave_one_row(world):
    (world["transcripts"] / "eeee5555.jsonl").write_text('{"turn": 1}\n')
    script = world["tmp"] / "child.py"
    script.write_text(CHILD)
    ready, go = world["tmp"] / "ready", world["tmp"] / "go"
    seal = subprocess.Popen([sys.executable, str(script), str(world["transcripts"]), str(world["index"]),
                             str(ready), str(go)], env=world["env"], stdin=subprocess.DEVNULL)
    try:
        for _ in range(400):
            if ready.exists():
                break
            time.sleep(0.05)
        assert ready.exists()
        done = run(world, "--write")
        assert "session eeee5555: row lost, made again whole" in done.stdout
        go.touch()
        assert seal.wait(timeout=60) == 0
    finally:
        go.touch()
        seal.kill()
    ids = [r["session_id"] for r in tp.read_idx(world["index"])]
    assert ids.count("eeee5555") == 1
    assert tp.verify_pack(world["index"]).all_ok


def test_on_windows_the_line_says_what_is_true(world, monkeypatch, capsys):
    cut(world, 3)
    monkeypatch.setattr(journal, "_RENAME_OVER_OPEN", False)
    monkeypatch.chdir(world["project"])
    for k, v in world["env"].items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(sys, "argv", ["synapt", "pack", "repair", "--index", str(world["index"])])
    from synapt.recall import cli
    with pytest.raises(SystemExit) as stop:
        cli.main()
    out = capsys.readouterr().out
    assert stop.value.code == 1
    assert "run again with --write" not in out
    assert "cannot mend it on Windows yet" in out


def test_on_windows_write_refuses_and_changes_nothing(world, monkeypatch, capsys):
    # runs on every system, so the refusal is held where --write rows skip
    cut(world, 3)
    before = {n: (tp.pack_dir(world["index"]) / n).read_bytes() for n in names(world)}
    monkeypatch.setattr(journal, "_RENAME_OVER_OPEN", False)
    monkeypatch.chdir(world["project"])
    for k, v in world["env"].items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(sys, "argv", ["synapt", "pack", "repair", "--index", str(world["index"]), "--write"])
    from synapt.recall import cli
    with pytest.raises(SystemExit) as stop:
        cli.main()
    err = capsys.readouterr().err
    assert stop.value.code == 1
    assert "pack repair --write cannot rename over an open pack index on Windows yet" in err
    assert {n: (tp.pack_dir(world["index"]) / n).read_bytes() for n in names(world)} == before

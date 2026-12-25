"""Every index row with no whole session at its offset is named, whatever
the reason; what was looked at is said, never "lost"; the gunzip line is
quoted and never writes over a file."""
import hashlib
import os
import subprocess

import pytest

from synapt.recall import transcript_pack as tp
from synapt.recall import transcript_pack_origin as tpo

from tests.recall.test_pack_repair import run, world  # noqa: F401


def cut_at(world, at):
    pfile = tp.pack_path(world["index"])
    pfile.write_bytes(pfile.read_bytes()[:at])


def offset(world, session):
    return tp.session_pack_row(world["index"], session)["pack_offset"]


@pytest.mark.parametrize("where", ["start_of_last", "inside_middle", "pack_empty", "pack_missing"])
def test_every_row_past_the_pack_is_named(world, where):
    last, middle = offset(world, "cccc3333"), offset(world, "bbbb2222")
    if where == "start_of_last":
        cut_at(world, last)
        named = ["cccc3333"]
    elif where == "inside_middle":
        cut_at(world, middle + 5)
        named = ["bbbb2222", "cccc3333"]
    elif where == "pack_empty":
        cut_at(world, 0)
        named = ["aaaa1111", "bbbb2222", "cccc3333"]
    else:
        tp.pack_path(world["index"]).unlink()
        named = ["aaaa1111", "bbbb2222", "cccc3333"]
    done = run(world)
    assert done.returncode == 1, done.stdout
    assert "Nothing to mend" not in done.stdout + done.stderr
    assert "Traceback" not in done.stderr
    for session in named:
        assert f"session {session}: no whole session is at its row's place in the pack" in done.stdout
    assert f"{len(named)} session(s) cannot be read from the pack" in done.stderr


def test_a_row_whose_bytes_hash_to_another_sha_is_named(world):
    idx = tp.idx_path(world["index"])
    row = tp.session_pack_row(world["index"], "bbbb2222")
    idx.write_bytes(idx.read_bytes().replace(row["sha256"].encode(), b"0" * 64))
    # with its loose copy the session is made again and the row dropped
    (world["transcripts"] / "bbbb2222.jsonl").unlink()
    done = run(world)
    assert done.returncode == 1, done.stdout
    assert "session bbbb2222: no whole session is at its row's place in the pack" in done.stdout


def test_no_copy_says_what_was_looked_at_not_lost(world):
    cut_at(world, offset(world, "cccc3333"))
    (world["transcripts"] / "cccc3333.jsonl").unlink()
    done = run(world)
    assert done.returncode == 1
    assert " lost" not in done.stdout
    assert f"no loose transcript with its sha256 in {world['transcripts']}" in done.stdout
    assert "no remote was named, and a remote may hold it" in done.stdout


@pytest.mark.parametrize("holds", [True, False])
def test_a_longer_loose_file_of_that_name_is_named(world, holds):
    row = tp.session_pack_row(world["index"], "cccc3333")
    loose = world["transcripts"] / "cccc3333.jsonl"
    body = loose.read_bytes()
    assert hashlib.sha256(body).hexdigest() == row["sha256"]
    loose.write_bytes((body if holds else b"x" + body[1:]) + b'{"resumed": true}\n')
    cut_at(world, row["pack_offset"])
    done = run(world)
    assert done.returncode == 1
    if holds:
        assert f"{loose} has another sha256; its first {row['raw_length']} bytes hash to the row, so it holds the session" in done.stdout
    else:
        assert f"{loose} has another sha256 and its first {row['raw_length']} bytes do not hash to the row" in done.stdout


@pytest.mark.skipif(os.name != "posix", reason="runs the printed line in sh with gunzip, which a POSIX system has")
def test_printed_gunzip_line_runs_in_sh_and_never_overwrites(world, tmp_path):
    remote = tmp_path / "a remote"
    tpo.push_to_remote(world["index"], remote)
    cut_at(world, offset(world, "cccc3333"))
    (world["transcripts"] / "cccc3333.jsonl").unlink()
    there = world["project"] / "cccc3333.jsonl"
    there.write_text("mine\n")
    done = run(world, str(remote))
    assert done.returncode == 1, done.stdout + done.stderr
    line = done.stdout.split("get it back with: ", 1)[1].splitlines()[0]
    ran = subprocess.run(["sh", "-c", line], cwd=world["project"], capture_output=True, text=True, timeout=60)
    assert ran.returncode == 0, ran.stderr
    assert there.read_text() == "mine\n"
    made = [p for p in world["project"].iterdir() if p.name.startswith("cccc3333") and p != there]
    assert len(made) == 1
    sha = tp.session_pack_row(world["index"], "cccc3333")["sha256"]
    assert hashlib.sha256(made[0].read_bytes()).hexdigest() == sha

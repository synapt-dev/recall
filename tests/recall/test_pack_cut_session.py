"""A pack cut short, or with a flipped byte, while its index is whole: repair
names the session it cannot read and where a whole copy is, and verify says
it in one line and checks the rest."""
import shlex
import subprocess
import sys

import pytest

from synapt.recall import cli
from synapt.recall import transcript_pack as tp
from synapt.recall import transcript_pack_origin as tpo

from tests.recall.test_pack_repair import needs_rename_over_open, run, world  # noqa: F401


def verify(world):
    return subprocess.run([sys.executable, "-m", "synapt.recall.cli", "pack", "--verify",
                           "--index", str(world["index"])],
                          cwd=world["project"], env=world["env"], stdin=subprocess.DEVNULL,
                          capture_output=True, text=True, timeout=120)


def cut_pack_end(world):
    pfile = tp.pack_path(world["index"])
    pfile.write_bytes(pfile.read_bytes()[:-8])


def flip_in(world, session):
    row = tp.session_pack_row(world["index"], session)
    pfile = tp.pack_path(world["index"])
    data = bytearray(pfile.read_bytes())
    data[row["pack_offset"] + row["compressed_length"] // 2] ^= 0xFF
    pfile.write_bytes(bytes(data))


def test_repair_names_a_cut_session_and_its_loose_copy(world):
    cut_pack_end(world)
    done = run(world)
    assert done.returncode == 1, done.stdout
    loose = world["transcripts"] / "cccc3333.jsonl"
    assert f"session cccc3333: no whole session is at its row's place in the pack (cut, past its end, or bytes that hash to another sha256), so it cannot be read from the pack; a whole copy is the loose transcript {loose}" in done.stdout
    assert "Nothing to mend" not in done.stdout + done.stderr
    assert "1 session(s) cannot be read from the pack" in done.stderr


@needs_rename_over_open
def test_repair_says_when_no_whole_copy_is_left(world):
    cut_pack_end(world)
    (world["transcripts"] / "cccc3333.jsonl").unlink()
    done = run(world, "--write")
    assert done.returncode == 1, done.stdout
    assert "session cccc3333: no whole session is at its row's place in the pack (cut, past its end, or bytes that hash to another sha256), so it cannot be read from the pack; no loose transcript with its sha256 in " in done.stdout
    assert "Traceback" not in done.stderr


def test_repair_names_a_copy_at_the_remote_and_how_to_get_it(world, tmp_path):
    remote = tmp_path / "remote"
    tpo.push_to_remote(world["index"], remote)
    cut_pack_end(world)
    (world["transcripts"] / "cccc3333.jsonl").unlink()
    done = run(world, str(remote))
    assert done.returncode == 1, done.stdout
    sha = tp.session_pack_row(world["index"], "cccc3333")["sha256"]
    seg = remote / f"{sha}.gz"
    if cli._SH_LINE:
        assert (f"a whole copy is at {seg}; get it back with: "
                f"(set -C; gunzip -c -- {shlex.quote(str(seg))} > cccc3333.jsonl)") in done.stdout
    else:
        assert f"a whole copy is at {seg}, a gzip file of the session; no command" in done.stdout


def test_on_windows_the_copy_is_named_with_no_command(world, tmp_path, monkeypatch, capsys):
    remote = tmp_path / "remote"
    tpo.push_to_remote(world["index"], remote)
    cut_pack_end(world)
    (world["transcripts"] / "cccc3333.jsonl").unlink()
    monkeypatch.setattr(cli, "_SH_LINE", False)
    monkeypatch.chdir(world["project"])
    for k, v in world["env"].items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(sys, "argv", ["synapt", "pack", "repair", "--index", str(world["index"]), str(remote)])
    with pytest.raises(SystemExit) as stop:
        cli.main()
    out = capsys.readouterr().out
    assert stop.value.code == 1
    seg = remote / f"{tp.session_pack_row(world['index'], 'cccc3333')['sha256']}.gz"
    assert (f"a whole copy is at {seg}, a gzip file of the session; no command to get it back "
            f"is printed, as none has been run on Windows") in out
    assert "gunzip" not in out and "set -C" not in out


def test_verify_names_a_cut_session_and_checks_the_rest(world):
    cut_pack_end(world)
    done = verify(world)
    assert done.returncode == 1
    assert "Traceback" not in done.stderr
    assert "verify cccc3333 UNREADABLE: the pack ends before this session does" in done.stderr
    assert "verify aaaa1111 OK" in done.stdout and "verify bbbb2222 OK" in done.stdout


def test_a_flipped_byte_is_one_line_in_verify_and_repair(world):
    flip_in(world, "bbbb2222")
    done = verify(world)
    assert done.returncode == 1
    assert "Traceback" not in done.stderr
    assert "verify bbbb2222 UNREADABLE: " in done.stderr or "verify bbbb2222 SHA_MISMATCH" in done.stderr
    assert "verify cccc3333 OK" in done.stdout
    done = run(world)
    assert done.returncode == 1
    assert "Traceback" not in done.stderr
    assert "session bbbb2222: no whole session is at its row's place in the pack (cut, past its end, or bytes that hash to another sha256)" in done.stdout

"""`recall pack repair` and `recall pack --verify` agree on every row: after
--write, repair ends with 0 exactly when --verify does. Beside it: a fetched
store with no transcript folder, a remote that cannot be read, the mode of
the copy set aside, a member found across a chunk edge, and a session name
no file can have."""
import gzip
import hashlib
import json
import os
import shutil
import subprocess
import sys

import pytest

from synapt.recall import transcript_pack as tp
from synapt.recall import transcript_pack_origin as tpo

from tests.recall.test_pack_repair import needs_rename_over_open, run, world  # noqa: F401
from tests.recall.test_pack_cut_session import cut_pack_end, verify


def fetched(world):
    """The store as a fetch leaves it on a desk with no transcript folder of
    the project: every row has source_path None."""
    remote = world["tmp"] / "remote"
    tpo.push_to_remote(world["index"], remote)
    world["index"] = world["tmp"] / "fetched"
    tpo.fetch_from_remote(remote, world["index"])
    shutil.rmtree(world["transcripts"])
    return remote


@pytest.mark.parametrize("named", [False, True])
def test_a_fetched_store_with_no_transcript_folder_says_what_it_can(world, named):
    remote = fetched(world)
    cut_pack_end(world)
    done = run(world, *([str(remote)] if named else []))
    assert "Traceback" not in done.stderr, done.stderr
    assert done.returncode == 1
    assert "session cccc3333: no whole session is at its row's place in the pack" in done.stdout
    if named and os.name == "nt":
        assert "a whole copy is at " in done.stdout
        assert "no command to get it back is printed, as none has been run on Windows" in done.stdout
        assert "gunzip" not in done.stdout
    elif named:
        assert "(set -C; gunzip -c -- " in done.stdout
    else:
        assert "no remote was named, and a remote may hold it" in done.stdout


def test_a_remote_list_with_a_cut_line_is_one_sentence(world):
    remote = fetched(world)
    manifest = tpo._remote_manifest_path(remote)
    manifest.write_bytes(manifest.read_bytes()[:-20])
    cut_pack_end(world)
    done = run(world, str(remote))
    assert done.returncode == 1
    assert "Traceback" not in done.stderr
    assert done.stderr.startswith("Error: a line of the remote's list at ")
    assert len(done.stderr.strip().splitlines()) == 1


def test_a_remote_folder_that_is_not_there_is_one_sentence(world):
    cut_pack_end(world)
    done = run(world, str(world["tmp"] / "no-such-remote"))
    assert done.returncode == 1
    assert "Traceback" not in done.stderr
    assert done.stderr.strip() == f"Error: the remote {world['tmp'] / 'no-such-remote'} is not a folder that exists; nothing was changed"


def _damage(row, other, field, damage):
    row = dict(row)
    value = row[field]
    if damage == "absent":
        del row[field]
    elif damage == "wrong_type":
        row[field] = 7 if isinstance(value, str) else float(value)
    elif damage == "bool":
        row[field] = bool(value)
    elif damage == "off_by_one":
        if field == "sha256":
            row[field] = value[:-1] + ("0" if value[-1] != "0" else "1")
        elif field == "session_id":
            row[field] = value + "x"
        else:
            row[field] = value + 1
    elif damage == "minus_one":
        row[field] = value - 1
    else:
        row[field] = other[field] if field != "sha256" else hashlib.sha256(b"other").hexdigest()
        if field == "session_id" and row[field] == value:
            row[field] = "other"
    return row


FIELDS = ("session_id", "sha256", "pack_offset", "compressed_length", "raw_length")
DAMAGES = ("absent", "wrong_type", "bool", "off_by_one", "minus_one", "other_value")
CASES = [(f, d) for f in FIELDS for d in DAMAGES
         if not (d in ("bool", "minus_one") and f in ("session_id", "sha256"))]


@needs_rename_over_open
@pytest.mark.parametrize("which", ["aaaa1111", "cccc3333"])
@pytest.mark.parametrize("field,damage", CASES)
@pytest.mark.parametrize("loose", [True, False])
def test_repair_ends_0_exactly_when_verify_does(world, field, damage, which, loose):
    lines = world["whole"].decode().splitlines()
    rows = [json.loads(line) for line in lines]
    at = [r["session_id"] for r in rows].index(which)
    other = rows[1]
    bad = json.dumps(_damage(rows[at], other, field, damage))
    lines[at] = bad
    world["idx"].write_text("".join(line + "\n" for line in lines))
    if not loose:
        (world["transcripts"] / f"{which}.jsonl").unlink()

    mended = run(world, "--write")
    checked = verify(world)
    assert "Traceback" not in mended.stderr + checked.stderr
    assert (mended.returncode == 0) == (checked.returncode == 0), (mended.stdout, mended.stderr, checked.stderr)
    if loose:
        # a loose copy of every session is there: the index is whole again
        assert checked.returncode == 0, (mended.stdout, mended.stderr, checked.stderr)
    else:
        # a row is never dropped before its replacement is in the index
        assert bad in world["idx"].read_text()
    again = run(world)
    assert (again.returncode == 0) == (checked.returncode == 0), again.stdout + again.stderr


def test_false_is_not_an_offset(world):
    # the first row's offset is 0, so false reads the same bytes; still not a number
    world["idx"].write_bytes(world["whole"].replace(b'"pack_offset": 0,', b'"pack_offset": false,', 1))
    done = verify(world)
    assert done.returncode == 1
    assert "Traceback" not in done.stderr
    assert "line 1 of " in done.stderr and " is damaged and cannot be read" in done.stderr


@pytest.mark.parametrize("offset", [10**30, 2**63])
def test_an_offset_no_file_can_reach_is_a_wrong_shape(world, offset):
    # no file offset reaches 2**63: seek once ended verify in a traceback there
    lines = world["whole"].split(b"\n")
    row = json.loads(lines[1])
    row["pack_offset"] = offset
    lines[1] = json.dumps(row).encode()
    world["idx"].write_bytes(b"\n".join(lines))
    done = verify(world)
    assert done.returncode == 1
    assert "Traceback" not in done.stderr, done.stderr
    assert "line 2 of " in done.stderr and " is damaged and cannot be read" in done.stderr


@pytest.mark.parametrize("length", [2**63, 2**63 - 1])
def test_a_raw_length_no_file_has_is_one_line_beside_a_changed_transcript(world, length):
    lines = world["whole"].splitlines()
    row = json.loads(lines[1])
    row["raw_length"] = length
    lines[1] = json.dumps(row).encode()
    world["idx"].write_bytes(b"\n".join(lines) + b"\n")
    loose = world["transcripts"] / f"{row['session_id']}.jsonl"
    loose.write_bytes(b"another text of the same name\n")
    done = run(world)
    assert "Traceback" not in done.stderr, done.stderr
    assert done.returncode == 1
    assert f"session {row['session_id']}" in done.stdout, done.stdout


def test_a_loose_file_is_matched_by_its_first_bytes_in_chunks(world, monkeypatch):
    """The first raw_length bytes and no more, with the length off a chunk edge and on one."""
    monkeypatch.setattr(tp, "CHUNK_SIZE", 16)
    p = world["transcripts"] / "grown.jsonl"
    for length in (1, 15, 16, 17, 32, 40):
        sealed = bytes(range(65, 65 + length))
        row = {"session_id": "grown", "raw_length": length, "sha256": hashlib.sha256(sealed).hexdigest()}
        for text, want in ((sealed, True), (sealed + b"more", True), (b"x" + sealed, False), (sealed[:-1], False)):
            p.write_bytes(text)
            assert tp._same_name(row, [world["transcripts"]])[1] == [(p, want)], (length, text)


@needs_rename_over_open
@pytest.mark.skipif(os.name == "nt", reason="Windows has no 0600 mode bits to keep")
def test_the_copy_set_aside_has_the_index_mode(world):
    lines = world["whole"].split(b"\n")
    lines[1] = lines[1][:30]
    world["idx"].write_bytes(b"\n".join(lines))
    os.chmod(world["idx"], 0o600)
    old = os.umask(0o022)
    try:
        result = tp.repair_idx(world["index"], [world["transcripts"]], write=True)
    finally:
        os.umask(old)
    assert result.written and result.set_aside is not None
    assert oct(os.stat(world["idx"]).st_mode & 0o777) == oct(0o600)
    assert oct(os.stat(result.set_aside).st_mode & 0o777) == oct(0o600)


@pytest.mark.parametrize("past_edge", [1, 2])
def test_a_member_across_a_chunk_edge_is_found(tmp_path, monkeypatch, past_edge):
    monkeypatch.setattr(tp, "CHUNK_SIZE", 64)
    # a torn member at 0, then filler with no gzip start in it, then a whole
    # member whose first three bytes begin ``past_edge`` bytes before the
    # end of the first chunk read (which starts at byte 1)
    start = 1 + 64 - past_edge
    pack = tmp_path / "sessions.pack"
    pack.write_bytes(b"\x1f\x8b\x08" + b"\x00" * (start - 3) + gzip.compress(b'{"turn": 1}\n'))
    assert tp._next_member_start(pack, 0) == start


def test_a_name_no_file_can_have_gets_no_gunzip_line(world):
    idx = world["idx"]
    idx.write_bytes(idx.read_bytes().replace(b'"session_id": "cccc3333"', b'"session_id": "../../up"'))
    remote = world["tmp"] / "remote"
    tpo.push_to_remote(world["index"], remote)
    cut_pack_end(world)
    (world["transcripts"] / "cccc3333.jsonl").unlink()
    done = run(world, str(remote))
    assert done.returncode == 1
    assert "Traceback" not in done.stderr
    assert "gunzip" not in done.stdout and "set -C" not in done.stdout
    if os.name == "nt":  # no command is printed there for any name
        assert "no command to get it back is printed, as none has been run on Windows" in done.stdout
    else:
        assert "its session name '../../up' is not one a file can have, so no command to get it back is printed" in done.stdout

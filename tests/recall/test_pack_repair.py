"""`recall pack repair` on a damaged pack idx. Without --write it changes
nothing; with --write it holds the idx lock, sets the old idx aside under a
new name, and renames a new idx over it. A lost row comes back only whole;
while one packed session has no name, nothing changes. Most rows run the
verb as a person does: a separate process from the command line."""
import json
import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from synapt.recall import journal
from synapt.recall import transcript_pack as tp
from synapt.recall import transcript_pack_origin as tpo
from synapt.recall.core import project_slug

# --write refuses on Windows by design (a pack index cannot be renamed over
# while it is open there), so a row that expects a mend cannot run there
needs_rename_over_open = pytest.mark.skipif(
    not journal._RENAME_OVER_OPEN,
    reason="pack repair --write refuses on Windows: the pack index cannot be renamed over while it is open")

SESSIONS = ("aaaa1111", "bbbb2222", "cccc3333")


@pytest.fixture
def world(tmp_path):
    project = tmp_path / "proj"
    project.mkdir()
    config = tmp_path / "cc"
    transcripts = config / "projects" / project_slug(project.resolve())
    transcripts.mkdir(parents=True)
    for name in SESSIONS:
        (transcripts / f"{name}.jsonl").write_text(f'{{"turn": 1, "s": "{name} said hello"}}\n{{"turn": 2}}\n')
    index = tmp_path / "index"
    tp.seal_closed_sessions(transcripts, index)
    env = {k: v for k, v in os.environ.items()
           if k not in ("CLAUDE_CODE_SESSION_ID", "CODEX_THREAD_ID", "SYNAPT_SESSION_ID")}
    env.update(CLAUDE_CONFIG_DIR=str(config), HOME=str(tmp_path),
               PYTHONPATH=str(Path(tp.__file__).parents[2]))
    idx = tp.idx_path(index)
    return {"project": project, "index": index, "idx": idx, "transcripts": transcripts,
            "whole": idx.read_bytes(), "env": env, "tmp": tmp_path}


def cut(world, *numbers, tail=b""):
    """Cut each named line (1-based) in half, plus ``tail`` on the last one."""
    lines = world["whole"].split(b"\n")[:-1]
    for n in numbers:
        lines[n - 1] = lines[n - 1][: len(lines[n - 1]) // 2] + (tail if n == len(lines) else b"")
    data = b"\n".join(lines) + (b"" if numbers and numbers[-1] == len(lines) else b"\n")
    world["idx"].write_bytes(data)
    return data


def run(world, *extra, argv0=None):
    argv = argv0 or [sys.executable, "-m", "synapt.recall.cli"]
    return subprocess.run([*argv, "pack", "repair", *extra, "--index", str(world["index"])],
                          cwd=world["project"], env=world["env"], stdin=subprocess.DEVNULL,
                          capture_output=True, text=True, timeout=120)


def names(world):
    return sorted(p.name for p in tp.pack_dir(world["index"]).iterdir())


def rows(data):
    return sorted(data.decode().splitlines())


def test_without_write_nothing_changes_not_even_a_file(world):
    cut(world, 3)
    before = {n: (tp.pack_dir(world["index"]) / n).read_bytes() for n in names(world)}
    done = run(world)
    assert done.returncode == 1, done.stderr
    assert "session cccc3333: row lost, made again whole from" in done.stdout
    assert "line 3: damaged" in done.stdout
    if journal._RENAME_OVER_OPEN:
        assert "run again with --write" in done.stdout
    else:
        assert "--write cannot mend it on Windows yet; nothing was changed." in done.stdout
        assert "run again" not in done.stdout
    assert {n: (tp.pack_dir(world["index"]) / n).read_bytes() for n in names(world)} == before


@needs_rename_over_open
def test_write_sets_aside_then_mends_and_a_seal_and_verify_follow(world):
    damaged = cut(world, 3)
    pack = tp.pack_path(world["index"]).read_bytes()
    done = run(world, "--write")
    assert done.returncode == 0, done.stderr
    copies = [n for n in names(world) if ".damaged-" in n]
    assert len(copies) == 1 and copies[0] in done.stdout
    assert (tp.pack_dir(world["index"]) / copies[0]).read_bytes() == damaged
    assert world["idx"].read_bytes() == world["whole"]
    assert tp.pack_path(world["index"]).read_bytes() == pack
    assert len(list(world["transcripts"].iterdir())) == 3

    (world["transcripts"] / "dddd4444.jsonl").write_text('{"turn": 1}\n')
    sealed = tp.seal_closed_sessions(world["transcripts"], world["index"])
    assert [r.session_id for r in sealed.receipts] == ["dddd4444"]
    ids = [r["session_id"] for r in tp.read_idx(world["index"])]
    assert sorted(ids) == sorted(SESSIONS + ("dddd4444",))
    assert tp.verify_pack(world["index"]).all_ok


@needs_rename_over_open
def test_second_write_changes_nothing(world):
    cut(world, 3)
    assert run(world, "--write").returncode == 0
    after_first = (names(world), world["idx"].read_bytes())
    done = run(world, "--write")
    assert done.returncode == 0 and "Nothing to mend." in done.stdout
    assert (names(world), world["idx"].read_bytes()) == after_first


@needs_rename_over_open
@pytest.mark.parametrize("lines", [(2,), (1, 3)], ids=["middle", "two"])
def test_middle_and_two_damaged_lines(world, lines):
    cut(world, *lines)
    done = run(world, "--write")
    assert done.returncode == 0, done.stderr
    assert rows(world["idx"].read_bytes()) == rows(world["whole"])


@needs_rename_over_open
def test_cut_inside_a_letter(world):
    cut(world, 3, tail=b'"\xc3')
    sentence = subprocess.run([sys.executable, "-m", "synapt.recall.cli", "pack", "--index", str(world["index"])],
                              cwd=world["project"], env=world["env"], stdin=subprocess.DEVNULL,
                              capture_output=True, text=True, timeout=120)
    assert sentence.returncode == 1 and "Traceback" not in sentence.stderr
    assert "line 3 of" in sentence.stderr
    assert run(world, "--write").returncode == 0
    assert world["idx"].read_bytes() == world["whole"]


@needs_rename_over_open
def test_one_nameless_session_stays_stopped(world):
    damaged = cut(world, 3)
    away = world["tmp"] / "away"
    away.mkdir()
    shutil.move(world["transcripts"] / "cccc3333.jsonl", away / "cccc3333.jsonl")
    sha = json.loads(world["whole"].split(b"\n")[2])["sha256"]
    done = run(world, "--write")
    assert done.returncode == 1
    assert "Stopped" in done.stderr and "nothing was changed" in done.stderr
    assert f"bytes, sha256 {sha}" in done.stdout and "sealed 20" in done.stdout
    assert "said hello" not in done.stdout
    assert world["idx"].read_bytes() == damaged
    assert not [n for n in names(world) if ".damaged-" in n]
    shown = run(world, "--show-text")
    assert "cccc3333 said hello" in shown.stdout


@needs_rename_over_open
def test_named_remote_names_the_session(world):
    remote = world["tmp"] / "remote"
    remote.mkdir()
    tpo.push_to_remote(world["index"], remote)
    cut(world, 3)
    shutil.move(world["transcripts"] / "cccc3333.jsonl", world["tmp"] / "cccc3333.jsonl")
    assert run(world, "--write").returncode == 1
    done = run(world, str(remote), "--write")
    assert done.returncode == 0, done.stderr
    row = [r for r in tp.read_idx(world["index"]) if r["session_id"] == "cccc3333"][0]
    assert row["source_path"] is None
    assert sorted(p.name for p in remote.iterdir()) == sorted(
        [tpo.MANIFEST_FILENAME] + [f"{r['sha256']}.gz" for r in tp.read_idx(world["index"])])


@needs_rename_over_open
def test_seal_append_waiting_on_the_lock_lands_in_the_new_idx(world, monkeypatch):
    cut(world, 3)
    copied, go = threading.Event(), threading.Event()
    real = tp._set_aside

    def slow(*a):
        path = real(*a)
        copied.set()
        go.wait(10)
        return path

    monkeypatch.setattr(tp, "_set_aside", slow)
    repair = threading.Thread(target=tp.repair_idx, args=(world["index"], [world["transcripts"]]),
                              kwargs={"write": True})
    repair.start()
    assert copied.wait(10)
    newcomer = {"kind": "transcript", "sha256": "e" * 64, "source_path": None, "session_id": "eeee5555",
                "raw_length": 0, "line_count": 0, "pack_offset": 10 ** 9, "compressed_length": 0,
                "indexed_by": None, "parser_version": None}
    append = threading.Thread(target=tp._append_idx_row, args=(world["idx"], newcomer))
    append.start()
    append.join(0.5)
    assert append.is_alive()  # waits on the lock the repair holds
    go.set()
    repair.join(10)
    append.join(10)
    ids = sorted(r["session_id"] for r in tp.read_idx(world["index"]))
    assert ids == sorted(SESSIONS + ("eeee5555",))


STOPPER = '''import os, sys
from synapt.recall import transcript_pack as tp
point, real_aside, real_replace = sys.argv.pop(1), tp._set_aside, os.replace
def aside(*a):
    path = real_aside(*a)
    os._exit(9)
def replace(*a):
    if point == "renamed":
        real_replace(*a)
    os._exit(9)
if point == "copy":
    tp._set_aside = aside
else:
    os.replace = replace
from synapt.recall.cli import main
main()
'''


@needs_rename_over_open
@pytest.mark.parametrize("point", ["copy", "half", "renamed"])
def test_a_stop_after_each_write_leaves_old_or_new(world, point):
    damaged = cut(world, 3)
    stopper = world["tmp"] / "stopper.py"
    stopper.write_text(STOPPER)
    stopped = run(world, "--write", argv0=[sys.executable, str(stopper), point])
    assert stopped.returncode == 9, stopped.stderr
    assert world["idx"].read_bytes() == (world["whole"] if point == "renamed" else damaged)
    again = run(world, "--write")
    assert again.returncode == 0, again.stderr
    assert world["idx"].read_bytes() == world["whole"]
    copies = [n for n in names(world) if ".damaged-" in n]
    assert len(copies) == (1 if point == "renamed" else 2)
    for name in copies:
        assert (tp.pack_dir(world["index"]) / name).read_bytes() == damaged

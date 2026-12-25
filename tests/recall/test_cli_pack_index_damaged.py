"""A pack idx whose last line was cut in the middle stops every pack verb.
The person must see the sentence alone, no traceback, and a non-zero exit;
the pack and the idx are left byte for byte as they were. Each verb runs as
a person runs it: a separate process from the command line."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

from synapt.recall import transcript_pack as tp
from synapt.recall.core import project_slug

SESSIONS = ("aaaa1111", "bbbb2222", "cccc3333")


@pytest.fixture
def world(tmp_path):
    project = tmp_path / "proj"
    project.mkdir()
    config = tmp_path / "cc"
    transcripts = config / "projects" / project_slug(project.resolve())
    transcripts.mkdir(parents=True)
    for name in SESSIONS:
        (transcripts / f"{name}.jsonl").write_text(f'{{"turn": 1, "s": "{name}"}}\n{{"turn": 2}}\n')
    index = tmp_path / "index"
    tp.seal_closed_sessions(transcripts, index)
    idx = tp.idx_path(index)
    whole = idx.read_bytes()
    last = len(whole.splitlines(keepends=True)[-1])
    idx.write_bytes(whole[: len(whole) - last // 2])
    # a session added after the cut, so a seal has something new to pack
    (transcripts / "dddd4444.jsonl").write_text('{"turn": 1}\n')
    remote = tmp_path / "remote"
    remote.mkdir()
    env = {k: v for k, v in os.environ.items()
           if k not in ("CLAUDE_CODE_SESSION_ID", "CODEX_THREAD_ID", "SYNAPT_SESSION_ID")}
    env.update(
        CLAUDE_CONFIG_DIR=str(config),
        HOME=str(tmp_path),
        PYTHONPATH=str(Path(tp.__file__).parents[2]),
    )
    return {"project": project, "index": index, "remote": remote, "env": env}


VERBS = {
    "seal": lambda w: ["pack"],
    "verify": lambda w: ["pack", "--verify"],
    "push": lambda w: ["pack", "push", str(w["remote"])],
    "fetch": lambda w: ["pack", "fetch", str(w["remote"])],
}


@pytest.mark.parametrize("verb", list(VERBS))
def test_damaged_idx_prints_the_sentence_alone(world, verb):
    pack, idx = tp.pack_path(world["index"]), tp.idx_path(world["index"])
    before = (pack.read_bytes(), idx.read_bytes())
    argv = [sys.executable, "-m", "synapt.recall.cli", *VERBS[verb](world), "--index", str(world["index"])]
    done = subprocess.run(argv, cwd=world["project"], env=world["env"],
                          stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=120)

    assert done.returncode == 1, (done.stdout, done.stderr)
    assert done.stderr == (
        f"Error: line 3 of {idx} is damaged and cannot be read; the packed "
        f"sessions are not touched, so keep the pack folder as it is and run "
        f"`synapt recall pack repair` to see what can be mended\n"
    )
    assert "Traceback" not in done.stdout + done.stderr
    assert done.stdout == ""
    assert (pack.read_bytes(), idx.read_bytes()) == before
    assert list(world["remote"].iterdir()) == []

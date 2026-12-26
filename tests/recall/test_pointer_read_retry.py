"""A read of the CURRENT pointer meets the switch of a build on Windows: it is tried again on the switch's own
schedule, and a pointer that still cannot be read is said in one sentence, never taken for "no generation".

Every row here runs on any system: the Windows side is the helper's own test of the system, patched, and the
read is refused by a stand-in. The row that holds the file as the switch does is in
test_pointer_read_windows.py and runs on Windows alone."""

from __future__ import annotations

import errno
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from conftest import assistant_entry, user_text_entry, write_jsonl
from synapt.recall import cli, generations, storage
from synapt.recall.sharded_db import ShardedRecallDB
from synapt.recall.storage import RecallDB


@pytest.fixture
def windows(monkeypatch):
    """The helper takes this system for Windows; its sleeps are noted, and none is slept."""
    slept: list[float] = []
    monkeypatch.setattr(generations, "_on_windows", lambda: True)
    monkeypatch.setattr(generations.time, "sleep", slept.append)
    return slept


@pytest.fixture
def refuse(monkeypatch):
    """refuse(times): the next *times* reads of any CURRENT are refused as the switch refuses them (errno 13 and
    no winerror); None refuses them all. Returns the list of the reads, refused or not. Other files read as ever."""
    real = Path.read_text
    reads: list[Path] = []
    left = {"n": 0}

    def arm(times):
        left["n"] = times

        def read_text(self, *a, **k):
            if self.name != generations.CURRENT_FILENAME:
                return real(self, *a, **k)
            reads.append(self)
            if left["n"] is None or left["n"] > 0:
                if left["n"] is not None:
                    left["n"] -= 1
                raise PermissionError(errno.EACCES, "Permission denied", str(self))
            return real(self, *a, **k)

        monkeypatch.setattr(Path, "read_text", read_text)
        return reads

    return arm


def _pointer(index_dir: Path, name: str) -> Path:
    index_dir.mkdir(parents=True, exist_ok=True)
    (index_dir / generations.CURRENT_FILENAME).write_text(name, encoding="utf-8")
    return index_dir / generations.CURRENT_FILENAME


def _sentence(path: Path, tries: int, seconds: str) -> str:
    return (
        f"could not read the index pointer {path} after {tries} tries over {seconds} s (Permission denied). "
        f"If a build is running, search again in a moment; if not, check who may read this file."
    )


# -- the read itself ----------------------------------------------------------------------------------------


def test_a_refused_read_is_tried_again_and_returns_the_name(tmp_path, windows, refuse):
    _pointer(tmp_path, "gen-a")
    reads = refuse(3)
    assert generations.read_current_generation(tmp_path) == "gen-a"
    assert len(reads) == 4
    assert windows == [0.01, 0.02, 0.04]


def test_a_pointer_that_never_reads_raises_after_the_last_try(tmp_path, windows, refuse):
    path = _pointer(tmp_path, "gen-a")
    reads = refuse(None)
    with pytest.raises(generations.PointerUnreadable) as err:
        generations.read_current_generation(tmp_path)
    assert len(reads) == generations.RETRY_ATTEMPTS == 10
    assert len(windows) == 9 and sum(windows) == pytest.approx(1.11)
    assert isinstance(err.value, PermissionError) and err.value.errno == errno.EACCES
    assert str(err.value) == _sentence(path, 10, "1.11")


def test_the_sentence_counts_what_the_helper_ran(tmp_path, windows, refuse, monkeypatch):
    path = _pointer(tmp_path, "gen-a")
    monkeypatch.setattr(generations, "RETRY_ATTEMPTS", 4)
    monkeypatch.setattr(generations, "RETRY_BASE_DELAY", 0.1)
    reads = refuse(None)
    with pytest.raises(generations.PointerUnreadable) as err:
        generations.read_current_generation(tmp_path)
    assert len(reads) == 4 and windows == [0.1, 0.2, 0.2]
    assert str(err.value) == _sentence(path, 4, "0.5")


def test_each_try_reads_the_pointer_anew(tmp_path, windows, refuse):
    path = _pointer(tmp_path, "gen-a")
    refuse(0)
    assert generations.read_current_generation(tmp_path) == "gen-a"
    path.write_text("gen-b", encoding="utf-8")
    reads = refuse(2)
    assert generations.read_current_generation(tmp_path) == "gen-b"
    assert len(reads) == 1 + 3 and windows == [0.01, 0.02]
    refuse(None)
    with pytest.raises(generations.PointerUnreadable):
        generations.read_current_generation(tmp_path)


def test_off_windows_a_refusal_is_raised_at_once(tmp_path, refuse, monkeypatch):
    slept: list[float] = []
    monkeypatch.setattr(generations, "_on_windows", lambda: False)
    monkeypatch.setattr(generations.time, "sleep", slept.append)
    path = _pointer(tmp_path, "gen-a")
    reads = refuse(1)
    with pytest.raises(generations.PointerUnreadable) as err:
        generations.read_current_generation(tmp_path)
    assert len(reads) == 1 and slept == []
    want = f"could not read the index pointer {path} (Permission denied); check who may read this file."
    assert str(err.value) == want


def test_a_missing_pointer_is_no_generation_and_is_not_tried_again(tmp_path, windows, refuse):
    reads = refuse(0)
    assert generations.read_current_generation(tmp_path) is None
    assert len(reads) == 1 and windows == []


# -- what holds it open, and what it stops -------------------------------------------------------------------


def _store_with_shards(index_dir: Path, shards: int) -> list[Path]:
    """A sharded store whose CURRENT names a generation of *shards* empty data shards."""
    index_dir.mkdir(parents=True)
    RecallDB(index_dir / "index.db").close()
    gen = generations.generation_dir(index_dir, "gen-a")
    gen.mkdir(parents=True)
    paths = [gen / f"data_{i:03d}.db" for i in range(1, shards + 1)]
    for p in paths:
        RecallDB(p).close()
    _pointer(index_dir, "gen-a")
    return paths


@pytest.fixture
def closes(monkeypatch):
    """The names of the files each RecallDB.close closed, in order."""
    closed: list[str] = []
    real = RecallDB.close

    def close(self):
        closed.append(Path(self.path).name)
        return real(self)

    monkeypatch.setattr(RecallDB, "close", close)
    return closed


@pytest.mark.parametrize("how", ["open", "open_readonly"])
def test_an_open_refused_by_the_pointer_closes_the_index_it_opened(tmp_path, windows, refuse, closes, how):
    _store_with_shards(tmp_path / "index", 1)
    closes.clear()
    refuse(None)
    with pytest.raises(generations.PointerUnreadable):
        getattr(ShardedRecallDB, how)(tmp_path / "index")
    assert closes == ["index.db"]


@pytest.mark.parametrize("how,opener", [("open", "__init__"), ("open_readonly", "open_readonly")])
def test_an_open_that_fails_on_a_shard_closes_the_shards_it_opened(tmp_path, closes, monkeypatch, how, opener):
    _store_with_shards(tmp_path / "index", 2)
    closes.clear()
    real = RecallDB.__dict__[opener]

    if opener == "__init__":
        def fail(self, path, *a, **k):
            if Path(path).name == "data_002.db":
                raise storage.sqlite3.OperationalError("disk I/O error")
            return real(self, path, *a, **k)
    else:
        def fail(cls, path, *a, **k):
            if Path(path).name == "data_002.db":
                raise storage.sqlite3.OperationalError("disk I/O error")
            return real.__func__(cls, path, *a, **k)
        fail = classmethod(fail)

    monkeypatch.setattr(RecallDB, opener, fail)
    with pytest.raises(storage.sqlite3.OperationalError, match="disk I/O"):
        getattr(ShardedRecallDB, how)(tmp_path / "index")
    assert sorted(closes) == ["data_001.db", "index.db"]


def _chunk(i: int):
    from synapt.recall.core import TranscriptChunk

    return TranscriptChunk(
        id=f"aaaaaaaa:t{i}", session_id="aaaaaaaa-0000-4000-8000-000000000000", timestamp=f"2026-03-01T10:{i:02d}:00Z",
        turn_index=i, user_text=f"owl question {i}", assistant_text=f"owl answer {i}", tools_used=[], files_touched=[],
    )


def test_a_stop_whose_cleanup_cannot_read_the_pointer_keeps_the_copy_and_raises_the_stop(
    tmp_path, monkeypatch, caplog
):
    index_dir = tmp_path / "index"
    index_dir.mkdir()
    RecallDB(index_dir / "index.db").close()
    before = generations.generations_root(index_dir)
    real_read = generations.read_current_generation
    reads = {"n": 0}

    def read(d):
        reads["n"] += 1
        if reads["n"] == 1:
            return real_read(d)  # the parent, at the top of the loop
        raise generations.PointerUnreadable(d / generations.CURRENT_FILENAME, [])

    def stop(self, *a, **k):
        raise KeyboardInterrupt

    monkeypatch.setattr(generations, "read_current_generation", read)
    monkeypatch.setattr(RecallDB, "save_chunks", stop)
    with pytest.raises(KeyboardInterrupt):
        generations.rebuild_and_publish(index_dir, [_chunk(1)])
    assert reads["n"] == 2, "the cleanup never asked the pointer, so this row shows nothing"
    kept = [p.name for p in before.iterdir()]
    assert len(kept) == 1 and kept[0].startswith("gen-")
    assert f"Kept the part copy {kept[0]}: the index pointer could not be read" in caplog.text


# -- what a person and a model are told -----------------------------------------------------------------------


def _session(name: str) -> list[dict]:
    out = []
    for i in range(4):
        out.append(user_text_entry(f"{name} owl feathers question {i}", uuid=f"{name}-u{i}",
                                   ts=f"2026-03-01T10:{i:02d}:00Z"))
        out.append(assistant_entry(text=f"{name} owl feathers answer {i}", uuid=f"{name}-a{i}",
                                   ts=f"2026-03-01T10:{i:02d}:30Z"))
    return out


@pytest.fixture
def built(tmp_path, monkeypatch):
    """A sharded store with a published generation, built from one made-up session."""
    from synapt.recall.core import project_index_dir

    project = tmp_path / "proj"
    project.mkdir()
    source = tmp_path / "source"
    source.mkdir()
    write_jsonl(source / "s.jsonl", _session("first"))
    index_dir = project_index_dir(project)
    assert index_dir.resolve().is_relative_to(tmp_path.resolve()), f"the store is outside the test: {index_dir}"
    index_dir.mkdir(parents=True, exist_ok=True)
    RecallDB(index_dir / "index.db").close()
    assert cli._archive_and_build(project, source_dirs=[source], use_embeddings=False, incremental=True)
    assert generations.read_current_generation(index_dir), "no generation was published; this store is not sharded"
    return index_dir


def test_a_search_at_the_prompt_says_the_sentence_and_ends_with_code_1(built, windows, refuse, monkeypatch, capsys):
    monkeypatch.setattr(generations, "RETRY_ATTEMPTS", 3)
    refuse(None)
    capsys.readouterr()
    monkeypatch.setattr("sys.argv", ["synapt-recall", "search", "owl feathers", "--index", str(built)])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 1
    out, err = capsys.readouterr()
    assert err == f"Error: {_sentence(built / 'CURRENT', 3, '0.03')}\n"
    assert out == ""


def test_the_server_reply_holds_only_our_words_and_the_pointer(built, windows, refuse, monkeypatch):
    import asyncio

    from mcp.server.fastmcp.exceptions import ToolError

    from synapt.recall import server

    monkeypatch.setattr(server, "project_index_dir", lambda: built)
    monkeypatch.setattr(server, "_cached_index", None)
    mcp = server.ValidatingFastMCP("test-pointer-read")
    server.register_tools(mcp)
    refuse(None)
    # A load that fails is raised by the tool, and the reply a model reads is the error's text.
    with pytest.raises(ToolError) as err:
        asyncio.run(mcp.call_tool("recall_search", {"query": "owl feathers"}))
    sentence = _sentence(built / "CURRENT", 10, "1.11")
    assert str(err.value) == f"Error executing tool recall_search: recall store {built} could not be read ({sentence})"
    assert server._cached_index is None


def test_a_store_that_reads_answers_as_before_with_nothing_patched(tmp_path):
    """A child process: a fresh sharded store, a build, a search, through the real defaults."""
    project = tmp_path / "proj"
    project.mkdir()
    source = tmp_path / "source"
    source.mkdir()
    write_jsonl(source / "s.jsonl", _session("plain"))
    child = textwrap.dedent("""
        import json, sys, time
        from pathlib import Path
        from synapt.recall import cli, generations
        from synapt.recall.core import project_index_dir
        from synapt.recall.storage import RecallDB
        index_dir = project_index_dir(Path.cwd())
        index_dir.mkdir(parents=True, exist_ok=True)
        RecallDB(index_dir / "index.db").close()
        assert cli._archive_and_build(Path.cwd(), source_dirs=[Path(sys.argv[1])], use_embeddings=False,
                                      incremental=True)
        t0 = time.perf_counter()
        name = generations.read_current_generation(index_dir)
        took = time.perf_counter() - t0
        sys.argv = ["synapt-recall", "search", "plain owl feathers", "--index", str(index_dir)]
        print("SEEN " + json.dumps({"name": name, "took": took}))
        cli.main()
    """)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("SYNAPT_", "GRIPSPACE", "CLAUDE", "CODEX"))}
    env.update(HOME=str(tmp_path / "home"), USERPROFILE=str(tmp_path / "home"), HF_HUB_OFFLINE="1",
               PYTHONIOENCODING="utf-8")
    done = subprocess.run([sys.executable, "-c", child, str(source)], cwd=project, env=env,
                          capture_output=True, text=True, encoding="utf-8", timeout=120)
    assert done.returncode == 0, done.stderr
    _, rest = done.stdout.split("SEEN ", 1)
    seen = json.loads(rest.split("\n", 1)[0])
    assert seen["name"].startswith("gen-")
    assert seen["took"] < 0.5, f"one read of a pointer no one holds took {seen['took']:.2f} s"
    assert "plain owl feathers question" in rest
    assert "could not read the index pointer" not in done.stderr

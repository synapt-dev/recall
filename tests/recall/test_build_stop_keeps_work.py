"""A build stopped part way for memory: what stays, what the next build does, and what the user is told.

The stop is made at a named step, not by a timer: the step is replaced by one that does what the
watchdog does (sets its reason, then raises), so each row stops at the same place every time.
"""
from __future__ import annotations

import itertools
import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest

from conftest import assistant_entry, user_text_entry, write_jsonl
from synapt.recall import build_deferrals, cli, clustering, core, generations, storage
from synapt.recall.build_deferrals import DEFERRALS_FILENAME, deferral_notice, record_deferral, record_stop
from synapt.recall.core import project_data_dir, project_index_dir
from synapt.recall.sharded_db import ShardedRecallDB
from synapt.recall.storage import RecallDB

NOT_CHANGED = (
    "The index was not changed: searches use the one from before. Run the same command again when more memory is free."
)
SAVED = (
    "The new index is saved and searchable. Topic groups and links may be incomplete until the next build; "
    "run it again when more memory is free."
)
NOTHING_YET = (
    "No index was saved yet, so there is nothing to search. Run the same command again when more memory is free."
)
READ_A_FILE = " turns\n"  # build_index prints "<name>: N turns" for each transcript it reads


def _entries(prefix: str, turns: int = 8) -> list[dict]:
    out = []
    for i in range(turns):
        out.append(user_text_entry(f"{prefix} owl feathers question {i}", uuid=f"{prefix}-u{i}",
                                   ts=f"2026-03-01T10:{i:02d}:00Z"))
        out.append(assistant_entry(text=f"{prefix} owl feathers answer {i}", uuid=f"{prefix}-a{i}",
                                   ts=f"2026-03-01T10:{i:02d}:30Z"))
    return out


class Store:
    def __init__(self, root: Path, sharded: bool):
        self.project = root / "proj"
        self.project.mkdir()
        self.source = root / "source"
        self.source.mkdir()
        self.index = project_index_dir(self.project)
        self.data = project_data_dir(self.project)
        assert self.index.resolve().is_relative_to(root.resolve()), f"the store is outside the test: {self.index}"
        if sharded:
            self.index.mkdir(parents=True, exist_ok=True)
            RecallDB(self.index / "index.db").close()

    def add(self, name: str, entries: list[dict] | None = None) -> None:
        write_jsonl(self.source / f"{name}.jsonl", _entries(name) if entries is None else entries)

    def build(self, *, full: bool = False, progress=None):
        return cli._archive_and_build(self.project, source_dirs=[self.source], use_embeddings=False,
                                      incremental=not full, progress=progress)

    def text(self) -> str:
        db = ShardedRecallDB.open(self.index)
        try:
            return "\n".join(c.user_text for c in db.load_chunks())
        finally:
            db.close()

    def copies(self) -> set[str]:
        root = generations.generations_root(self.index)
        return {p.name for p in root.iterdir()} if root.is_dir() else set()

    def stops(self) -> list[dict]:
        path = self.data / DEFERRALS_FILENAME
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []
        return [r for r in rows if r.get("event") == "stopped"]


@pytest.fixture
def sharded(tmp_path):
    return Store(tmp_path, sharded=True)


@pytest.fixture
def stop_at(monkeypatch):
    """stop_at(owner, name): replace owner.name with a step that stops the build. Returns an undo."""
    made: list[cli._PressureWatchdog] = []

    class Quiet(cli._PressureWatchdog):
        def __init__(self) -> None:
            super().__init__(interval=3600)
            made.append(self)

    monkeypatch.setattr(cli, "_PressureWatchdog", Quiet)

    def arm(owner, name, after=False, when=lambda *a: True):
        real = getattr(owner, name)

        def stop(*a, **k):
            if not when(*a):
                return real(*a, **k)
            if after:
                real(*a, **k)
            made[-1].stopped_because = "pressure_level=4"
            raise cli.BuildStoppedByPressure("pressure_level=4")

        monkeypatch.setattr(owner, name, stop)
        return lambda: monkeypatch.setattr(owner, name, real)

    return arm


def test_a_stop_while_writing_leaves_the_old_index_and_no_part_copy(sharded, stop_at, capsys, monkeypatch):
    sharded.add("first")
    assert sharded.build() is not None
    live, copies = generations.read_current_generation(sharded.index), sharded.copies()
    assert live in copies, "the store is not on the sharded path; this row would prove nothing"
    sharded.add("second")
    capsys.readouterr()
    phases: list[str] = []
    seen: list[set[str]] = []
    real_save = RecallDB.save_chunks

    def note(self, *a, **k):
        seen.append(sharded.copies())
        return real_save(self, *a, **k)

    monkeypatch.setattr(RecallDB, "save_chunks", note)
    stop_at(RecallDB, "save_chunks", after=True)
    assert sharded.build(progress=phases.append) is None

    assert seen and seen[-1] - copies, "no part copy was ever on disk, so its removal is not shown"
    assert sharded.copies() == copies
    assert generations.read_current_generation(sharded.index) == live
    assert "second owl" not in sharded.text() and "first owl" in sharded.text()
    err = capsys.readouterr().err
    assert NOT_CHANGED in err and SAVED not in err
    assert phases[-1] == "stopped_before_save"
    assert [r["saved"] for r in sharded.stops()] == [False]


def test_a_stop_after_the_save_keeps_the_chunks_and_reads_no_file_twice(sharded, stop_at, capsys, monkeypatch):
    sharded.add("first")
    sharded.add("second")
    phases: list[str] = []
    undo = stop_at(clustering, "cluster_chunks")
    assert sharded.build(progress=phases.append) is None
    got = capsys.readouterr()
    assert got.out.count(READ_A_FILE) == 2
    assert SAVED in got.err and NOT_CHANGED not in got.err
    assert phases[-1] == "stopped_after_save"
    assert [r["saved"] for r in sharded.stops()] == [True]
    assert "first owl" in sharded.text() and "second owl" in sharded.text()

    undo()
    grouped: list[int] = []
    real = clustering.cluster_chunks
    monkeypatch.setattr(clustering, "cluster_chunks", lambda chunks: grouped.append(len(chunks)) or real(chunks))
    assert sharded.build() is not None
    out = capsys.readouterr().out
    assert READ_A_FILE not in out, f"a finished file was read again:\n{out}"
    assert "Up to date" not in out
    assert grouped == [16], "the next build did not group the chunks the stopped one saved"


def test_a_stop_between_the_switch_and_the_end_of_the_save_counts_as_saved(sharded, stop_at, capsys):
    sharded.add("first")
    assert sharded.build() is not None
    live = generations.read_current_generation(sharded.index)
    sharded.add("second")
    stop_at(generations, "gc_old_generations")
    capsys.readouterr()
    assert sharded.build() is None
    now = generations.read_current_generation(sharded.index)
    assert now != live and now in sharded.copies(), "the live copy was removed as if it were a part copy"
    assert "second owl" in sharded.text()
    assert SAVED in capsys.readouterr().err


def test_a_full_build_stopped_after_the_save_is_not_followed_by_up_to_date(sharded, stop_at, capsys):
    """Same inputs as the finished build before it, so only a removed mark can make the next one work."""
    sharded.add("first")
    assert sharded.build() is not None
    capsys.readouterr()
    assert sharded.build() is not None
    assert "Up to date" in capsys.readouterr().out, "control: an unchanged store skips"
    undo = stop_at(clustering, "cluster_chunks")
    assert sharded.build(full=True) is None
    undo()
    capsys.readouterr()
    assert sharded.build() is not None
    assert "Up to date" not in capsys.readouterr().out


def test_compaction_summaries_survive_a_stop_after_the_save(sharded, stop_at):
    from synapt.recall.compaction import compaction_index_path

    codex = [{"type": "session_meta", "payload": {"id": "handoff"}},
             {"type": "compacted", "timestamp": "2026-03-01T11:00:00Z"}]
    sharded.add("first", _entries("first") + codex)
    undo = stop_at(clustering, "cluster_chunks")
    assert sharded.build() is None
    undo()
    assert sharded.build() is not None
    saved = json.loads(compaction_index_path(sharded.project).read_text(encoding="utf-8"))
    assert [s["session_id"] for s in saved["summaries"]] == ["handoff"]


def test_words_added_after_a_file_was_read_reach_the_next_build(sharded, monkeypatch, capsys):
    sharded.add("first")
    real, grown = core.build_index, []

    def read_then_grow(source, **k):
        index = real(source, **k)
        if not grown:
            path = next(Path(source).glob("*.jsonl"))
            with open(path, "a", encoding="utf-8") as fh:
                for entry in _entries("late", turns=1):
                    fh.write(json.dumps(entry) + "\n")
            grown.append(path)
        return index

    monkeypatch.setattr(cli, "build_index", read_then_grow)
    assert sharded.build() is not None
    assert grown and "late owl" not in sharded.text()
    assert sharded.build() is not None
    assert "late owl" in sharded.text()


def test_a_stop_in_a_single_file_store_leaves_its_chunks_as_they_were(tmp_path, stop_at, capsys):
    """Stopped with every row written and none committed, the point where the old rows are already deleted."""
    store = Store(tmp_path, sharded=False)
    store.add("first")
    assert store.build() is not None
    assert not store.copies()
    store.add("second")
    undo = stop_at(storage.logger, "info", when=lambda msg, *a: msg.startswith("FTS5 index: %d/%d chunks"))
    assert store.build() is None
    assert "first owl" in store.text() and "second owl" not in store.text()
    assert NOT_CHANGED in capsys.readouterr().err
    undo()
    assert store.build() is not None, "the stopped build still held the store"
    assert "second owl" in store.text()


def test_a_stop_after_a_single_file_store_committed_says_saved(tmp_path, stop_at, capsys):
    """That kind of store has no pointer to ask, so only the save itself can say the chunks are in."""
    store = Store(tmp_path, sharded=False)
    store.add("first")
    assert store.build() is not None
    store.add("second")
    stop_at(RecallDB, "retire_absorbed_query_tails")
    phases: list[str] = []
    capsys.readouterr()
    assert store.build(progress=phases.append) is None
    assert "second owl" in store.text()
    err = capsys.readouterr().err
    assert SAVED in err and NOT_CHANGED not in err
    assert phases[-1] == "stopped_after_save"


@pytest.mark.parametrize("is_sharded", [True, False])
def test_a_first_build_stopped_before_the_save_says_there_is_nothing_to_search(tmp_path, stop_at, capsys, is_sharded):
    store = Store(tmp_path, sharded=is_sharded)
    store.add("first")
    stop_at(RecallDB, "save_chunks")
    phases: list[str] = []
    assert store.build(progress=phases.append) is None
    err = capsys.readouterr().err
    assert NOTHING_YET in err and NOT_CHANGED not in err and SAVED not in err
    assert phases[-1] == "stopped_first_build"
    assert [r["saved"] for r in store.stops()] == [False]


@pytest.mark.parametrize("phase,says_no_chunks", [
    ("stopped_before_save", False), ("stopped_first_build", False), ("stopped_after_save", False), ("lock_timeout", False), ("parsing", True),
])
def test_build_says_no_chunks_only_when_there_were_none(tmp_path, monkeypatch, capsys, phase, says_no_chunks):
    def ended(*a, progress=None, **k):
        progress(phase)

    source = tmp_path / "source"
    source.mkdir()
    write_jsonl(source / "s.jsonl", _entries("s"))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "_archive_and_build", ended)
    monkeypatch.setattr("sys.argv", ["synapt-recall", "build", "--source", str(source), "--no-embeddings"])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 1
    assert ("no chunks found" in capsys.readouterr().err) is says_no_chunks


@pytest.mark.parametrize("phase,words", [
    ("stopped_before_save", NOT_CHANGED), ("stopped_first_build", NOTHING_YET), ("stopped_after_save", SAVED),
])
def test_the_setup_tool_says_the_build_did_not_finish(tmp_path, monkeypatch, phase, words):
    from synapt.recall import server

    def ended(*a, progress=None, **k):
        progress(phase)

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "_archive_and_build", ended)
    said = server.recall_setup()
    assert f"The index build did not finish. {words}" in said
    assert "No transcripts found yet" not in said


MADE_UP_KEY = "sk-ant-api03-" + "Zq9" * 31 + "AA"
OLD_TEXT_STAYS = (
    "The archived files are scrubbed, but the index still holds the old text. Run `synapt recall rescrub` again "
    "when {}; `synapt recall build` keeps the old text."
)


@pytest.mark.parametrize("words", [["rescrub", "--no-embeddings"], ["build", "--rescrub", "--no-embeddings"]])
@pytest.mark.parametrize("is_sharded", [True, False])
def test_a_stopped_rescrub_sends_the_user_to_the_command_that_removes_the_text(
    tmp_path, monkeypatch, stop_at, capsys, is_sharded, words
):
    """The index was built before the key's shape was known. An ordinary build would keep that text."""
    import synapt.scrub

    def run():
        monkeypatch.setattr("sys.argv", ["synapt-recall", *words])
        try:
            cli.main()
        except SystemExit:
            pass
        return capsys.readouterr().err

    store = Store(tmp_path, sharded=is_sharded)
    monkeypatch.chdir(store.project)
    store.add("s", [user_text_entry(f"my key is {MADE_UP_KEY} ok", uuid="u1", ts="2026-03-01T10:00:00Z"),
                    assistant_entry(text="noted", uuid="a1", ts="2026-03-01T10:00:30Z")])
    known = list(synapt.scrub.PATTERNS)
    synapt.scrub.PATTERNS[:] = []
    try:
        assert store.build() is not None
    finally:
        synapt.scrub.PATTERNS[:] = known
    (store.source / "s.jsonl").unlink()
    assert MADE_UP_KEY in store.text(), "the index does not hold the key, so this row would prove nothing"

    undo = stop_at(RecallDB, "save_chunks")
    err = run()
    assert NOT_CHANGED in err
    if words[0] == "rescrub":
        assert OLD_TEXT_STAYS.format("more memory is free") in err
    assert MADE_UP_KEY in store.text()
    assert (deferral_notice(store.data, store.index) or "").endswith("; run synapt recall rescrub")

    undo()
    run()
    assert "my key is" in store.text() and MADE_UP_KEY not in store.text()
    assert deferral_notice(store.data, store.index) is None


@pytest.mark.parametrize("phase,has_index,words", [
    ("lock_timeout", True, OLD_TEXT_STAYS.format("the other build has ended")),
    ("stopped_after_save", True, SAVED),
    ("stopped_first_build", False, NOTHING_YET),
    ("lock_timeout", False, "Another build is running, so this one did not start."),
])
def test_rescrub_names_the_old_text_only_when_an_index_still_holds_it(
    tmp_path, monkeypatch, capsys, phase, has_index, words
):
    def ended(*a, progress=None, **k):
        progress(phase)

    monkeypatch.setattr(cli, "all_worktree_archive_dirs", lambda project: [tmp_path / "archive"])
    monkeypatch.setattr(cli, "_archive_and_build", ended)
    monkeypatch.setattr(cli, "_has_saved_chunks", lambda index_dir: has_index)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.argv", ["synapt-recall", "rescrub", "--no-embeddings"])
    cli.main()
    assert capsys.readouterr().err.strip() == f"[rescrub] Warning: the rebuild did not finish. {words}"


def test_a_scrub_without_the_rebuild_does_not_name_an_ordinary_build_as_the_way_out(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "all_worktree_archive_dirs", lambda project: [tmp_path / "archive"])
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.argv", ["synapt-recall", "rescrub", "--no-rebuild"])
    cli.main()
    out = capsys.readouterr().out
    assert "still holds the old text until you run 'synapt recall rescrub' without this flag" in out
    assert "Run 'synapt recall build'" not in out


def test_the_notice_counts_stops_and_refusals_apart(tmp_path, monkeypatch):
    # The rows are told apart by their time, and a coarse clock (Windows) can give two of them the same one.
    clock = itertools.count(1_700_000_000.0)
    monkeypatch.setattr(build_deferrals, "time", SimpleNamespace(time=lambda: next(clock)))
    index = tmp_path / "index"
    index.mkdir()
    record_stop(tmp_path, "pressure_level=4", saved=False)
    assert "build stopped part way 1 time (memory); run" in deferral_notice(tmp_path, index)
    assert "deferred" not in deferral_notice(tmp_path, index)
    record_stop(tmp_path, "pressure_level=4", saved=True)
    record_deferral(tmp_path, "catchup", "free=1")
    assert ("automatic build deferred 1 time (memory floor); build stopped part way 2 times (memory); run"
            in deferral_notice(tmp_path, index))
    build_deferrals.record_build(tmp_path, caller={})
    assert deferral_notice(tmp_path, index) is None
    record_stop(tmp_path, "pressure_level=4", saved=True, rescrub=True)
    assert "rescrub" not in deferral_notice(tmp_path, index), "its new index is live, so the old text is gone"


def test_a_pointer_that_cannot_be_read_still_releases_the_build_lock(sharded, monkeypatch):
    released = []
    real = cli._release_build_lock
    monkeypatch.setattr(cli, "_release_build_lock", lambda fd: (released.append(fd), real(fd)))

    def refuse(index_dir):
        raise PermissionError("CURRENT")

    monkeypatch.setattr(generations, "read_current_generation", refuse)
    with pytest.raises(PermissionError):
        sharded.build()
    assert len(released) == 1


def test_a_stop_whose_pointer_cannot_be_read_is_still_said_as_a_stop(sharded, stop_at, capsys, monkeypatch):
    sharded.add("first")
    assert sharded.build() is not None
    sharded.add("second")
    capsys.readouterr()
    live, copies = generations.read_current_generation(sharded.index), sharded.copies()
    real_read = generations.read_current_generation
    stopped: list[bool] = []

    def read(index_dir):
        if stopped:
            raise generations.PointerUnreadable(index_dir / generations.CURRENT_FILENAME, [])
        return real_read(index_dir)

    monkeypatch.setattr(generations, "read_current_generation", read)
    landed: list[RecallDB] = []

    def when(db, *a):
        landed.append(db)
        return not stopped.append(True)

    undo = stop_at(RecallDB, "save_chunks", after=True, when=when)
    phases: list[str] = []
    assert sharded.build(progress=phases.append) is None

    assert stopped, "the build never reached the stop, so this row shows nothing"
    # Closed by the stop itself, on every system: an open copy cannot be removed on Windows.
    assert len(landed) == 1
    with pytest.raises(sqlite3.ProgrammingError):
        landed[0]._conn.execute("SELECT 1")
    err = capsys.readouterr().err
    assert "Build STOPPED mid-run" in err and cli.BUILD_NOT_FINISHED["stopped_unsure_save"] in err
    assert NOT_CHANGED not in err and SAVED not in err and "Traceback" not in err
    assert phases[-1] == "stopped_unsure_save"
    assert [r["saved"] for r in sharded.stops()] == [False]

    # Its copy may have been the live one, so it stayed; it was not, and the next build that ends removes it.
    part = sharded.copies() - copies
    assert len(part) == 1 and real_read(sharded.index) == live
    monkeypatch.setattr(generations, "read_current_generation", real_read)
    undo()
    assert sharded.build(full=True) is not None
    assert not part & sharded.copies()
    assert "second owl" in sharded.text()


def test_a_stop_in_a_step_that_catches_errors_is_not_followed_by_up_to_date(sharded, stop_at, capsys):
    """The timeline step catches every ``Exception`` and goes on. The stop is not one, so it must still end the build."""
    from synapt.recall import timeline

    sharded.add("first")
    undo = stop_at(timeline, "build_timeline_clusters")
    phases: list[str] = []
    assert sharded.build(progress=phases.append) is None
    assert phases[-1] == "stopped_after_save"
    undo()
    capsys.readouterr()
    assert sharded.build() is not None
    assert "Up to date" not in capsys.readouterr().out


def test_a_stop_in_the_summary_step_reads_the_file_again_and_gets_its_summary(sharded, stop_at):
    """That step runs before the list of files read is saved, so a stop there must not leave the file marked as done."""
    from synapt.recall import compaction

    codex = [{"type": "session_meta", "payload": {"id": "handoff"}},
             {"type": "compacted", "timestamp": "2026-03-01T11:00:00Z"}]
    sharded.add("first", _entries("first") + codex)
    undo = stop_at(compaction, "update_compaction_summary_index")
    assert sharded.build() is None
    undo()
    assert sharded.build() is not None
    saved = json.loads(compaction.compaction_index_path(sharded.project).read_text(encoding="utf-8"))
    assert [s["session_id"] for s in saved["summaries"]] == ["handoff"]

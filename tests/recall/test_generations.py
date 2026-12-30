"""Contract tests for the immutable-generation / CAS publish path that
fixes save_chunks()'s non-atomic full-rebuild (R3.1, PR two)."""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

import pytest

from synapt.recall.core import TranscriptChunk
from synapt.recall.generations import (
    current_generation_dir,
    generation_dir,
    generations_root,
    publish_generation,
    read_current_generation,
    rebuild_and_publish,
)
from synapt.recall.sharded_db import ShardedRecallDB
from synapt.recall.sharding import list_shards
from synapt.recall.storage import RecallDB


def _read_generation_chunks(gen_path: Path) -> list[TranscriptChunk]:
    """Read every chunk out of a generation's own shard files directly.

    A generation directory holds only data_NNN.db shards, no index.db --
    ShardedRecallDB.open()'s sharded/monolithic auto-detection is keyed on
    index.db's presence, and index.db lives in the PARENT index_dir, not
    inside any one generation. ShardedRecallDB.open(index_dir) correctly
    follows CURRENT to the right generation's shards (see
    test_sharded_db.py and the real cross-process demonstration below);
    opening a bare generation directory on its own was never meant to be
    supported and still isn't -- this helper verifies generation content
    directly for tests that only need the primitive, without needing the
    parent index_dir's own index.db to exist.
    """
    chunks: list[TranscriptChunk] = []
    for shard_path in list_shards(gen_path):
        db = RecallDB(shard_path)
        try:
            chunks.extend(db.load_chunks())
        finally:
            db.close()
    return chunks


def _chunk(session: str, turn: int, text: str) -> TranscriptChunk:
    return TranscriptChunk(
        id=f"{session}:t{turn}",
        session_id=session,
        timestamp=f"2026-09-03T10:{turn % 60:02d}:00Z",
        turn_index=turn,
        user_text=f"question {turn}: {text}",
        assistant_text=f"answer {turn}: {text}",
    )


def test_read_current_generation_is_none_before_any_publish(tmp_path):
    assert read_current_generation(tmp_path) is None
    assert current_generation_dir(tmp_path) is None


def test_publish_generation_succeeds_against_a_matching_parent(tmp_path):
    ok = publish_generation(tmp_path, "gen-a", expected_parent=None)
    assert ok is True
    assert read_current_generation(tmp_path) == "gen-a"

    ok2 = publish_generation(tmp_path, "gen-b", expected_parent="gen-a")
    assert ok2 is True
    assert read_current_generation(tmp_path) == "gen-b"


def test_publish_generation_fails_the_cas_against_a_stale_parent(tmp_path):
    assert publish_generation(tmp_path, "gen-a", expected_parent=None) is True

    # A stale expected_parent (someone else already published gen-a) must
    # be refused -- publishing over it would silently discard gen-a.
    refused = publish_generation(tmp_path, "gen-b", expected_parent="not-gen-a")
    assert refused is False
    assert read_current_generation(tmp_path) == "gen-a", (
        "a failed CAS must never have moved CURRENT"
    )


def test_rebuild_and_publish_writes_a_real_readable_generation(tmp_path):
    chunks = [_chunk("s1", 0, "hello"), _chunk("s1", 1, "world")]

    name = rebuild_and_publish(tmp_path, chunks)

    assert read_current_generation(tmp_path) == name
    gen_path = generation_dir(tmp_path, name)
    assert gen_path.is_dir()
    loaded = _read_generation_chunks(gen_path)
    assert {c.id for c in loaded} == {"s1:t0", "s1:t1"}


def _wait_for(condition, what: str) -> None:
    """Poll *condition* until it holds. The deadline only stops a hang; no row needs it to pass."""
    import time as time_module

    deadline = time_module.monotonic() + 30.0
    while not condition():
        assert time_module.monotonic() < deadline, f"never happened: {what}"
        time_module.sleep(0.001)


def _write_generation(index_dir: Path, chunks: list[TranscriptChunk]) -> str:
    from synapt.recall.generations import new_generation_name
    from synapt.recall.sharding import shard_name_for_index

    name = new_generation_name()
    db = RecallDB(generation_dir(index_dir, name) / shard_name_for_index(1))
    try:
        db.save_chunks(chunks)
    finally:
        db.close()
    return name


def test_publish_generation_lets_exactly_one_of_two_children_of_one_parent_win(tmp_path):
    """The CAS alone: two folders built on the same parent publish at one moment (a barrier).
    Exactly one answer is True, CURRENT names it, and the loser's folder is left standing:
    publish_generation never removes what it refuses, that is its caller's job.
    """
    import threading

    parent = rebuild_and_publish(tmp_path, [_chunk("parent", i, "from the parent") for i in range(5)])
    children = {key: _write_generation(tmp_path, [_chunk(key, i, f"from {key}") for i in range(5)])
                for key in ("a", "b")}

    answers: dict[str, bool] = {}
    errors: list[BaseException] = []
    barrier = threading.Barrier(2)

    def _publish(key: str) -> None:
        try:
            barrier.wait()
            answers[key] = publish_generation(tmp_path, children[key], expected_parent=parent)
        except BaseException as exc:  # pragma: no cover - failure path
            errors.append(exc)

    threads = [threading.Thread(target=_publish, args=(key,)) for key in children]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30.0)

    assert errors == []
    assert sorted(answers.values()) == [False, True], f"both children of one parent were told: {answers}"
    winner = next(key for key, won in answers.items() if won)
    loser = next(key for key, won in answers.items() if not won)
    assert read_current_generation(tmp_path) == children[winner]
    loser_dir = generation_dir(tmp_path, children[loser])
    assert loser_dir.is_dir(), "a refused publish removed the loser's folder"
    assert {c.id for c in _read_generation_chunks(loser_dir)} == {f"{loser}:t{i}" for i in range(5)}


def test_two_writers_inside_the_build_lock_build_one_on_the_other(tmp_path, monkeypatch):
    """Two rebuilds, each inside build.lock the way every road to rebuild_and_publish takes it
    (cli._archive_and_build, the background worker). The first to hold the lock keeps it until the
    second is seen waiting for it (or, if the lock does not hold, until the second is building), so
    the two overlap every run. The second must build on the first's generation and win first try;
    a reader polling CURRENT throughout never meets a missing or unreadable folder; the content at
    the end is the second's.
    """
    import threading

    from synapt.recall import generations
    from synapt.recall.cli import _acquire_build_lock, _release_build_lock, build_lock_has_waiter

    index_dir = tmp_path / "data" / "index"
    data_dir = index_dir.parent
    start = rebuild_and_publish(index_dir, [_chunk("start", i, "from the start") for i in range(20)])

    real_new_name = generations.new_generation_name
    real_publish = generations.publish_generation
    building: set[str] = set()
    publishes: list[tuple[str, str | None, str, bool]] = []

    def _new_name() -> str:
        building.add(threading.current_thread().name)
        return real_new_name()

    def _publish(index_dir, new_name, *, expected_parent, **kwargs):
        me = threading.current_thread().name
        if not publishes:
            _wait_for(lambda: build_lock_has_waiter(data_dir) or bool(building - {me}),
                      "the other writer waiting for build.lock or building")
        won = real_publish(index_dir, new_name, expected_parent=expected_parent, **kwargs)
        publishes.append((me, expected_parent, new_name, won))
        return won

    monkeypatch.setattr(generations, "new_generation_name", _new_name)
    monkeypatch.setattr(generations, "publish_generation", _publish)

    chunks = {key: [_chunk(f"writer-{key}", i, f"from {key}") for i in range(50)] for key in ("a", "b")}
    errors: list[BaseException] = []
    seen: list[str] = []
    good_reads: list[str] = []
    stop_reading = threading.Event()

    def _reader() -> None:
        while not stop_reading.is_set():
            published_before = sum(won for *_, won in publishes)
            seen_before = len(seen)
            name = None
            try:
                # CURRENT is read inside the try too: a raise here would end the thread and leave the row green.
                name = read_current_generation(index_dir)
                gen_path = generation_dir(index_dir, name)
                if gen_path.is_dir():
                    _read_generation_chunks(gen_path)
                    good_reads.append(name)
                else:
                    seen.append(f"MISSING:{name}")
            except Exception as exc:  # pragma: no cover - failure path
                seen.append(f"UNREADABLE:{name}:{exc!r}")
            if len(seen) > seen_before and sum(won for *_, won in publishes) - published_before >= 2:
                # Two publishes since CURRENT was read: gc keeps one parent, so the folder may be gone or half gone.
                seen.pop()

    def _writer(key: str) -> None:
        try:
            fd = _acquire_build_lock(data_dir, timeout=30.0)
            assert fd is not None, "build.lock was not taken in 30 s"
            try:
                rebuild_and_publish(index_dir, chunks[key])
            finally:
                _release_build_lock(fd)
        except BaseException as exc:  # pragma: no cover - failure path
            errors.append(exc)

    reader = threading.Thread(target=_reader)
    reader.start()
    writers = [threading.Thread(target=_writer, args=(key,), name=key) for key in chunks]
    for thread in writers:
        thread.start()
    for thread in writers:
        thread.join(timeout=60.0)
    stop_reading.set()
    reader.join(timeout=10.0)

    assert errors == [], f"a writer failed: {errors!r}"
    assert len(publishes) == 2, f"a writer lost the CAS and retried: {publishes}"
    (first, first_parent, first_name, first_won), (second, second_parent, second_name, second_won) = publishes
    assert first != second and first_won and second_won
    assert first_parent == start
    assert second_parent == first_name, "the second writer did not build on the first one's generation"
    assert seen == [], f"the reader met a half-published generation {len(seen)} times: {seen[:3]}"
    assert good_reads and not reader.is_alive(), "the reader never read a generation, or never stopped"
    assert read_current_generation(index_dir) == second_name
    final = {c.id for c in _read_generation_chunks(generation_dir(index_dir, second_name))}
    assert final == {c.id for c in chunks[second]}
    assert {c.id for c in _read_generation_chunks(generation_dir(index_dir, first_name))} == {c.id for c in chunks[first]}
    # On Windows a folder somebody holds open is not removed, so the start one may be left behind.
    assert {first_name, second_name} <= {p.name for p in generations_root(index_dir).iterdir()} <= {start, first_name, second_name}


@pytest.mark.parametrize("road", ["archive_and_build", "background_worker", "server_build_job"])
def test_build_lock_is_held_when_rebuild_and_publish_is_reached(tmp_path, monkeypatch, road):
    """Each real road into a sharded save, with rebuild_and_publish wrapped by a probe that tries to
    take build.lock without waiting. The probe must be refused: the caller already holds it. Only
    the transcript folder lookup is replaced (it would read the real ~/.claude), and the worker's
    host lock folder; the probe then calls the real rebuild_and_publish.
    """
    from conftest import assistant_entry, user_text_entry, write_jsonl
    from synapt.recall import cli, generations
    from synapt.recall.core import project_data_dir, project_index_dir

    project = tmp_path / "proj"
    project.mkdir()
    source = tmp_path / "source"
    source.mkdir()
    index_dir = project_index_dir(project)
    assert index_dir.resolve().is_relative_to(tmp_path.resolve()), f"the store is outside the test: {index_dir}"
    index_dir.mkdir(parents=True)
    RecallDB(index_dir / "index.db").close()
    entries = []
    for i in range(4):
        entries.append(user_text_entry(f"owl question {i}", uuid=f"u{i}", ts=f"2026-03-01T10:{i:02d}:00Z"))
        entries.append(assistant_entry(text=f"owl answer {i}", uuid=f"a{i}", ts=f"2026-03-01T10:{i:02d}:30Z"))
    write_jsonl(source / "session.jsonl", entries)
    monkeypatch.setattr(cli, "project_transcript_dirs", lambda *args, **kwargs: [source])
    monkeypatch.setattr(cli, "_host_synapt_dir", lambda: tmp_path / "host")

    real = generations.rebuild_and_publish
    probes: list[tuple[Path, bool]] = []

    def _probe(probe_dir, chunks, **kwargs):
        fd = cli._acquire_build_lock(Path(probe_dir).parent, timeout=0.0)
        if fd is not None:
            cli._release_build_lock(fd)
        probes.append((Path(probe_dir), fd is None))
        return real(probe_dir, chunks, **kwargs)

    monkeypatch.setattr(generations, "rebuild_and_publish", _probe)

    if road == "archive_and_build":
        cli._archive_and_build(project, source_dirs=[source], use_embeddings=False)
    elif road == "background_worker":
        # The worker's own body, run here rather than in a spawned process so the probe sees it.
        monkeypatch.setattr("sys.argv", ["-c", str(project), str(project)])
        exec(compile(cli._BACKGROUND_COLD_REFRESH_SCRIPT, "<background worker>", "exec"), {"__name__": "__worker__"})
    else:
        from synapt.recall import server

        server._run_build_job(project, {"build_id": "build_000000000001"}, incremental=False)

    assert probes, f"{road} never reached rebuild_and_publish"
    assert all(Path(d).parent == project_data_dir(project) for d, _ in probes)
    assert [held for _, held in probes] == [True] * len(probes), f"{road} reached rebuild_and_publish without build.lock"


def test_old_layout_reader_finds_rebuilt_content_via_the_flat_mirror(tmp_path):
    """The mixed-version witness (PR two, Stromus 2026-09-03):
    an OLDER recall build shares this same index_dir on the same host --
    every teammate's MCP plugin and every dev-tip checkout do, today. Old
    code has no notion of CURRENT or generations/; it globs data_*.db
    directly in index_dir. Without a flat mirror, a rebuild through this
    system would make an old reader's glob find nothing and silently
    return empty results -- the silent-wrong-answer class, not mere
    staleness. This simulates exactly that old reader (list_shards on the
    bare index_dir, no CURRENT awareness at all) against a store that HAS
    been rebuilt via rebuild_and_publish, and asserts it finds the real,
    current content.
    """
    chunks = [_chunk("legacy-check", i, f"legacy-visible-marker-{i}") for i in range(30)]

    rebuild_and_publish(tmp_path, chunks)

    # The "old reader": exactly what pre-generation code did -- glob
    # data_*.db directly in index_dir, no CURRENT, no generations/.
    old_reader_shards = list_shards(tmp_path)
    assert old_reader_shards, (
        "an old-layout reader found ZERO shards after a rebuild -- this "
        "is the exact silent-empty-results regression the flat mirror "
        "exists to prevent"
    )
    old_reader_chunks: list[TranscriptChunk] = []
    for shard_path in old_reader_shards:
        db = RecallDB(shard_path)
        try:
            old_reader_chunks.extend(db.load_chunks())
        finally:
            db.close()

    assert {c.id for c in old_reader_chunks} == {c.id for c in chunks}, (
        "old-layout reader's content does not match the real rebuilt "
        "generation -- stale or partial mirror"
    )


def test_old_layout_reader_opens_every_flat_shard_read_only(tmp_path):
    """A read-only open (mode=ro, what open_readonly uses) is a supported read
    path for a flat-mirror shard. A shard copied from a WAL-mode generation
    keeps WAL in its header, and the mirror removes its -wal/-shm, so a mode=ro
    open had no -shm and could not create one: "unable to open database file".
    The mirror copy is now in rollback-journal mode, which needs no sidecar to
    read; the generation shards themselves stay WAL."""
    chunks = [_chunk("readonly", i, f"readonly-marker-{i}") for i in range(30)]

    rebuild_and_publish(tmp_path, chunks)

    flat = list_shards(tmp_path)
    assert flat, "test setup invalid: the rebuild left no flat shard"
    read: list[TranscriptChunk] = []
    for shard_path in flat:
        db = RecallDB.open_readonly(shard_path)
        try:
            read.extend(db.load_chunks())
        finally:
            db.close()
    assert {c.id for c in read} == {c.id for c in chunks}
    # The file header's read/write version bytes (offsets 18 and 19) are 2 for WAL and 1 for a rollback journal;
    # reading them opens nothing, so the check cannot itself change or fail on the file.
    for shard_path in list_shards(current_generation_dir(tmp_path)):
        assert shard_path.read_bytes()[18:20] == b"\x02\x02", f"{shard_path.name}: a generation shard left WAL mode"
    for shard_path in flat:
        assert shard_path.read_bytes()[18:20] == b"\x01\x01", f"{shard_path.name}: the flat copy is still WAL"


def test_a_rebuild_leaves_no_temp_copy_in_the_index_dir(tmp_path):
    """Opening the temp copy to change its journal mode creates the temp name's -shm, and the atomic replace
    moves only the main file, so the sidecars have to be removed; otherwise every rebuild leaves one per shard."""
    rebuild_and_publish(tmp_path, [_chunk("litter", i, "first") for i in range(3)])
    rebuild_and_publish(tmp_path, [_chunk("litter", i, "second") for i in range(3)])

    left = sorted(p.name for p in tmp_path.iterdir() if ".copy-tmp-" in p.name)
    assert left == [], f"temp copies left in the index dir: {left}"


def test_a_sqlite_error_in_the_mirror_does_not_fail_the_publish(tmp_path, monkeypatch):
    """The flat mirror is best-effort: a failure there must never fail the publish a current reader depends on.
    The journal-mode switch opens a connection, so a sqlite3.Error (not an OSError) can come from it."""
    import synapt.recall.generations as generations_mod

    real_connect = sqlite3.connect

    def failing_connect(target, *args, **kwargs):
        if ".copy-tmp-" in str(target):
            raise sqlite3.OperationalError("disk I/O error")
        return real_connect(target, *args, **kwargs)

    monkeypatch.setattr(generations_mod.sqlite3, "connect", failing_connect)
    chunks = [_chunk("mirror-error", 0, "still-published")]

    rebuild_and_publish(tmp_path, chunks)

    assert {c.id for c in _read_generation_chunks(current_generation_dir(tmp_path))} == {"mirror-error:t0"}
    left = sorted(p.name for p in tmp_path.iterdir() if ".copy-tmp-" in p.name)
    assert left == [], f"temp copies left after a failed mirror copy: {left}"


@pytest.mark.skipif(sys.platform == "win32",
                    reason="Windows refuses to replace a file another handle holds open, so the mirror keeps the "
                           "old shard there and logs it; this row is about the POSIX replace")
def test_a_reader_holding_a_flat_shard_keeps_its_rows_across_a_rebuild(tmp_path):
    """The flat mirror swaps each shard in with one atomic replace. A reader
    that opened a flat shard before a rebuild keeps reading the file it opened
    (the old rows), and a fresh open reads the new rows."""
    first = [_chunk("held", 0, "first-gen")]
    second = [_chunk("fresh", 0, "second-gen")]

    rebuild_and_publish(tmp_path, first)
    (shard_path,) = list_shards(tmp_path)
    held = RecallDB.open_readonly(shard_path)
    try:
        assert {c.id for c in held.load_chunks()} == {"held:t0"}
        rebuild_and_publish(tmp_path, second)
        assert {c.id for c in held.load_chunks()} == {"held:t0"}, "the held reader saw the file change under it"
    finally:
        held.close()

    fresh = RecallDB.open_readonly(shard_path)
    try:
        assert {c.id for c in fresh.load_chunks()} == {"fresh:t0"}
    finally:
        fresh.close()


def test_old_layout_reader_survives_a_second_rebuild_with_fewer_shards(tmp_path):
    """The flat mirror must not leave a stale extra shard behind when a
    later rebuild has FEWER shards than the one before it -- an old
    reader's glob would otherwise pick up a leftover file from the prior
    generation and mix it into results."""
    big = [_chunk("first", i, "first-gen") for i in range(2000)]
    small = [_chunk("second", 0, "second-gen-only")]

    import synapt.recall.sharding as sharding_mod
    original_threshold = sharding_mod.SHARD_CHUNK_THRESHOLD
    sharding_mod.SHARD_CHUNK_THRESHOLD = 500
    try:
        rebuild_and_publish(tmp_path, big)
        first_flat_count = len(list_shards(tmp_path))
        assert first_flat_count > 1, "test setup invalid: need multiple shards first"

        rebuild_and_publish(tmp_path, small)
    finally:
        sharding_mod.SHARD_CHUNK_THRESHOLD = original_threshold

    flat_shards = list_shards(tmp_path)
    assert len(flat_shards) == 1, (
        f"expected exactly 1 flat shard after the smaller rebuild, found "
        f"{len(flat_shards)}: {[p.name for p in flat_shards]} -- a stale "
        f"extra shard from the bigger first generation was not cleaned up"
    )
    db = RecallDB(flat_shards[0])
    try:
        ids = {c.id for c in db.load_chunks()}
    finally:
        db.close()
    assert ids == {"second:t0"}


def test_gc_keeps_only_current_and_previous_generation(tmp_path):
    """A full rebuild every session start on a large store must not
    accumulate one full-size generation directory per rebuild forever --
    disk fills. After N rebuilds, only the current generation and the one
    it superseded may remain on disk; everything older is collected."""
    for i in range(5):
        rebuild_and_publish(tmp_path, [_chunk(f"round{i}", 0, f"round {i}")])

    remaining = {p.name for p in generations_root(tmp_path).iterdir() if p.is_dir()}
    assert len(remaining) <= 2, (
        f"expected at most 2 generations (current + previous) after 5 "
        f"rebuilds, found {len(remaining)}: {sorted(remaining)}"
    )
    current = read_current_generation(tmp_path)
    assert current in remaining, "CURRENT itself must never be GC'd"


def test_gc_prunes_cached_overview_rows_for_collected_generations(tmp_path):
    """The symmetric claim to the test above, and the one that was missing.

    ``shard_overview_cache`` is keyed on the generation NAME, so bounding the
    generation DIRECTORIES does not bound the rows: without the prune, one dead
    generation's rows survive every rebuild, and a rebuild happens every session
    start. Measured 2026-09-27 (R3.1): five rebuilds left two directories and
    five generation names in the cache, three of them gone.
    """
    # index.db and its schema, as the build path creates it. The cache table
    # lives here, not inside any generation -- and without index.db the cache
    # write is a silent best-effort no-op, which would make this pass for the
    # wrong reason.
    store = RecallDB(tmp_path / "index.db")
    store.close()

    for i in range(4):
        rebuild_and_publish(tmp_path, [_chunk(f"round{i}", 0, f"round {i}")])
        db = ShardedRecallDB.open(tmp_path)
        try:
            db.session_overview()  # what a session start does
        finally:
            db.close()

    live = {p.name for p in generations_root(tmp_path).iterdir() if p.is_dir()}
    assert len(live) <= 2, (
        f"premise: gc must bound the generation directories first, found {sorted(live)}"
    )

    con = sqlite3.connect(tmp_path / "index.db")
    try:
        named = {
            row[0]
            for row in con.execute(
                "SELECT DISTINCT generation_name FROM shard_overview_cache"
            )
        }
    finally:
        con.close()

    # Controls, so this cannot pass on an untested path: a table empty for both
    # live and dead proves nothing, and neither does one that never cached the
    # generation still on disk.
    assert named, "control: the cache must hold rows at all, or this proves nothing"
    assert named & live, f"control: the live generation must be cached, named={sorted(named)}"

    assert named <= live, (
        f"shard_overview_cache names generation(s) that no longer exist on disk: "
        f"{sorted(named - live)} -- gc collected the directories and left the rows"
    )


def test_prune_survives_an_index_db_that_is_not_a_database(tmp_path):
    """A file that is not a database at all raises ``DatabaseError``, which is
    the PARENT of ``OperationalError`` -- so a handler scoped to the child lets
    the raise escape and breaks the docstring's "never to an error in the
    caller". Reported in review and measured here.

    Reachable on the product path, not only here: the prune runs inside
    ``rebuild_and_publish`` AFTER the generation is published, so an escaping
    raise surfaces on a build whose new generation is already live.
    """
    from synapt.recall.storage import prune_cached_shard_overviews

    index_db = tmp_path / "index.db"
    index_db.write_bytes(b"<!DOCTYPE html>\nnot a database at all\n")

    # Control, and it is the load-bearing one: the file must ACTUALLY raise, and
    # raise the parent rather than the child. If it raised an OperationalError
    # the old child-scoped handler would already have caught it, and this test
    # would pass without proving anything about the fix.
    raised: BaseException | None = None
    try:
        con = sqlite3.connect(index_db)
        try:
            con.execute(
                "DELETE FROM shard_overview_cache WHERE generation_name IN (?)",
                ["gen-dead"],
            )
        finally:
            con.close()
    except sqlite3.Error as exc:
        raised = exc
    assert raised is not None, "control: a non-database index.db must raise"
    assert isinstance(raised, sqlite3.DatabaseError), (
        f"control: expected DatabaseError, got {type(raised).__name__}"
    )
    assert not isinstance(raised, sqlite3.OperationalError), (
        "control: an OperationalError here would be caught by the OLD handler, "
        "so this witness could not tell the fix from the bug it fixes"
    )

    # The claim: the prune is a courtesy and degrades to 0, never raises.
    assert prune_cached_shard_overviews(index_db, ["gen-dead"]) == 0
    # And the empty-list short circuit, which returns before opening anything.
    assert prune_cached_shard_overviews(index_db, []) == 0


def test_cache_write_accessor_survives_an_index_db_that_is_not_a_database(tmp_path):
    """The write accessor opens its OWN short-lived connection, so it reaches the
    same non-database file the prune does, and ``executescript`` validates the
    header -- raising ``DatabaseError``, the PARENT of ``OperationalError``,
    which a child-scoped handler lets escape.

    NOT asserted here: the READ accessor's handler was widened on the same class
    argument, but its exposure was not reproduced -- it queries through the
    already-open ``self._conn``, whose page cache serves the row, so the raise
    was never reached in this shape. That line is precautionary and labelled so.
    """
    idx = tmp_path / "index.db"
    RecallDB(idx).close()

    db = RecallDB(idx)
    try:
        # Control: the write path WORKS on a valid index.db, so a later
        # non-raise is the handler and not a method that never did anything.
        db.set_cached_shard_overview("gen-ok", "shard", 1, {"s1": {"activity": (1, "0001"), "agent_ids": frozenset()}})
        assert db.get_cached_shard_overview("gen-ok", "shard", 1) is not None, (
            "control: the write/read round trip must work before corruption"
        )

        idx.write_bytes(b"<!DOCTYPE html>\ncorrupted under the open store\n")

        # Control: the file really is unreadable now, and it raises the PARENT.
        raised: BaseException | None = None
        c = None
        try:
            c = sqlite3.connect(idx)
            c.executescript("CREATE TABLE IF NOT EXISTS probe (a TEXT)")
        except sqlite3.Error as exc:
            raised = exc
        finally:
            if c is not None:
                try:
                    c.close()
                except sqlite3.Error:
                    pass
        assert raised is not None, "control: a non-database index.db must raise"
        assert isinstance(raised, sqlite3.DatabaseError), (
            f"control: expected DatabaseError, got {type(raised).__name__}"
        )
        assert not isinstance(raised, sqlite3.OperationalError), (
            "control: an OperationalError here would be caught by the OLD handler, "
            "so this witness could not tell the fix from the bug it fixes"
        )

        # The claim: the cache write is a courtesy and degrades, never raises.
        db.set_cached_shard_overview("gen-dead", "shard", 1, {"s1": {"activity": (1, "0001"), "agent_ids": frozenset()}})
    finally:
        try:
            db.close()
        except sqlite3.Error:
            # Closing a deliberately corrupted store is not the claim under test.
            pass


def test_real_concurrent_build_and_search_across_two_processes(tmp_path):
    """The real product-path proof, not just the primitive (Stromus,
    2026-09-03): a genuine SUBPROCESS running a full ShardedRecallDB
    rebuild while THIS process concurrently runs ShardedRecallDB.open()
    + fts_search() in a tight loop -- exactly what a real build and a
    real recall search do, end to end. The two-writer thread-based proof
    above exercises the generations.py primitive directly; this
    exercises save_chunks() and open() actually wired to it, across a
    real process boundary, which is the thing that ships.

    The reader must see only two states: the pre-rebuild content and the
    post-rebuild content -- never a missing/empty/exception state in
    between, across a rebuild large enough (tens of thousands of chunks)
    to take multiple real seconds, giving hundreds of genuine polls a
    real chance to land mid-rebuild.
    """
    import subprocess
    import sys
    import time as time_module

    from synapt.recall.storage import RecallDB

    RecallDB(tmp_path / "index.db").close()
    RecallDB(tmp_path / "data_001.db").close()
    seed_db = ShardedRecallDB.open(tmp_path)
    seed_chunks = [_chunk("seed", i, "quality curve seed") for i in range(10)]
    seed_db.save_chunks(seed_chunks)
    seed_count = seed_db.chunk_count()
    seed_db.close()
    assert seed_count == 10

    worker = str(Path(__file__).resolve().parent / "_generation_rebuild_worker.py")
    n_chunks, threshold = 20_000, 500

    proc = subprocess.Popen(
        [sys.executable, worker, str(tmp_path), str(n_chunks), str(threshold)],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )

    observed_states: set[tuple[int, bool]] = set()
    errors: list[str] = []
    polls = 0
    started = time_module.monotonic()
    while proc.poll() is None:
        polls += 1
        try:
            db = ShardedRecallDB.open(tmp_path)
            hits = db.fts_search("quality curve")
            count = db.chunk_count()
            db.close()
            observed_states.add((count, len(hits) > 0))
            if len(hits) == 0:
                errors.append(f"poll {polls}: fts_search found nothing at chunk_count={count}")
        except Exception as exc:  # pragma: no cover - failure path
            errors.append(f"poll {polls}: {type(exc).__name__}: {exc}")
        time_module.sleep(0.02)
    elapsed = time_module.monotonic() - started

    stdout, _ = proc.communicate(timeout=30)
    assert proc.returncode == 0, f"builder subprocess failed: {stdout}"
    # Bound by the monotonic elapsed wall time directly, not a poll-count
    # proxy: `polls > 10` assumed each iteration costs ~= the bare 0.02s
    # sleep, so 10 polls implied ~0.2s of real elapsed time. That coupling
    # breaks in both directions -- a heavier per-poll round trip (DB open +
    # fts_search + close under CI disk contention) makes poll count
    # under-report a genuinely long elapsed window, and a faster future CI
    # image finishing this subprocess's rebuild quickly could legitimately
    # produce <=10 polls even though real work happened throughout. `elapsed`
    # is already computed above and is the actual quantity of interest; a
    # 0.15s floor is comfortably under the old proxy's effective ~0.2s
    # threshold while measuring the real thing instead of a stand-in for it.
    min_concurrent_window_seconds = 0.15
    assert elapsed > min_concurrent_window_seconds, (
        f"rebuild finished too fast to be a real concurrency test "
        f"({elapsed:.2f}s, {polls} polls)"
    )
    assert errors == [], f"reader observed a bad state: {errors}"
    assert observed_states <= {(seed_count, True), (n_chunks, True)}, (
        f"reader observed an unexpected state not in {{before, after}}: {observed_states}"
    )

    final_db = ShardedRecallDB.open(tmp_path)
    final_count = final_db.chunk_count()
    final_hits = final_db.fts_search("quality curve")
    final_db.close()
    assert final_count == n_chunks, f"build did not land: {final_count} != {n_chunks}"
    assert len(final_hits) > 0

    # Hardening (Stromus, 2026-09-03 R2): the cross-process proof above
    # shows the reader's view; assert the writer's own side effects too
    # -- a real build through the real product path must leave CURRENT
    # published and GC must have already run, not just "the content is
    # readable" (which a leftover un-GC'd generation would also satisfy).
    assert read_current_generation(tmp_path) is not None, "build did not publish a CURRENT"
    remaining = [p for p in generations_root(tmp_path).iterdir() if p.is_dir()]
    assert len(remaining) <= 2, f"GC did not run after the real build: {[p.name for p in remaining]}"

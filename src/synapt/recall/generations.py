"""Immutable generation directories + an atomically-swapped CURRENT
pointer, for the one write path that was never safe under concurrency:
a sharded index's full rebuild (``ShardedRecallDB.save_chunks``'s
data-shard-recreation branch), which today closes every shard
connection, deletes every shard file, then rebuilds from scratch with
no atomicity spanning those steps -- a reader mid-rebuild can see a
missing or partial shard set.

The fix, ratified by Layne: each rebuild writes a brand-new, complete,
self-contained generation of data shards under
``<index_dir>/generations/<name>/`` before it is ever visible to a
reader. Publishing is one atomic ``os.replace`` of a ``CURRENT``
pointer file, guarded by a compare-and-swap on the parent generation a
writer read before it started rebuilding: if some other writer has
already published since then, the CAS fails and the caller rebuilds
again against the new parent (bounded retry), rather than clobbering
newer work or racing to publish over it.

This module covers only the DATA SHARDS (``data_NNN.db``) that
``save_chunks`` currently deletes-and-recreates in place. ``index.db``
(knowledge, clusters, query_tail overlay, shard_metadata) is untouched
and stays outside the generation system for now -- see the module
docstring in ``sharded_db.py`` for the disclosed follow-up scope.
"""

from __future__ import annotations

import errno
import logging
import os
import re
import shutil
import sqlite3
import time
import uuid
from collections.abc import Sequence
from pathlib import Path

from synapt._models._utils import ShownError, ShownRuntimeError, error_reason, error_trace

logger = logging.getLogger(__name__)

GENERATIONS_DIRNAME = "generations"
CURRENT_FILENAME = "CURRENT"


RETRY_ATTEMPTS = 10
RETRY_BASE_DELAY = 0.01
RETRY_MAX_DELAY = 0.2


def _on_windows() -> bool:
    return os.name == "nt"


def _retry_delays(
    attempts: int | None = None, base_delay: float | None = None, max_delay: float | None = None
) -> list[float]:
    """The sleeps between the tries of ``_retry_on_windows``: one fewer than the tries, and none off Windows.

    The module constants are read here, at the call, so the count a message names is the count that ran."""
    if not _on_windows():
        return []
    attempts = RETRY_ATTEMPTS if attempts is None else attempts
    base_delay = RETRY_BASE_DELAY if base_delay is None else base_delay
    max_delay = RETRY_MAX_DELAY if max_delay is None else max_delay
    return [min(base_delay * (2 ** i), max_delay) for i in range(attempts - 1)]


def _retry_on_windows(fn, **schedule):
    """``fn()`` with a bounded retry on Windows PermissionError, for both sides of the CURRENT switch.

    On Windows a handle on CURRENT makes the other side fail with access-denied: a reader's makes the
    ``os.replace`` fail (seen as ``WinError 5`` in CI on the ``.CURRENT.tmp -> CURRENT`` switch), and the
    switch's own makes a reader's open fail (errno 13, a sharing violation, with no winerror to test). Retry
    with capped exponential backoff, then re-raise so a genuinely stuck file fails LOUDLY -- never a silent
    skip. On POSIX a PermissionError is a real permission problem and is raised at once. Each try calls *fn*
    anew and returns what that try got; nothing is kept between tries.
    """
    for delay in _retry_delays(**schedule):
        try:
            return fn()
        except PermissionError:
            time.sleep(delay)
    return fn()


def _atomic_replace_with_retry(src, dst, **schedule) -> None:
    """``os.replace(src, dst)`` with the bounded Windows retry of ``_retry_on_windows``."""
    _retry_on_windows(lambda: os.replace(src, dst), **schedule)


class PointerUnreadable(ShownError, PermissionError):
    """CURRENT could not be read on any try. Never None in its place: None means "no generation yet", and a
    reader that took it would search the flat layout, an empty or an older store, without a word.

    Its text is ours alone (the pointer's path and the counts the retry used) because it reaches a person at
    the prompt and, through the server's reply, a model."""

    def __init__(self, path: Path, delays: Sequence[float], why: str = "") -> None:
        if why:
            text = f"could not use the index pointer {path}: {why}."
        elif delays:
            text = (
                f"could not read the index pointer {path} after {len(delays) + 1} tries over "
                f"{round(sum(delays), 2):g} s (Permission denied). If a build is running, search again in a "
                f"moment; if not, check who may read this file."
            )
        else:
            text = f"could not read the index pointer {path} (Permission denied); check who may read this file."
        super().__init__(errno.EACCES, text)

    def __str__(self) -> str:
        return self.strerror


def generations_root(index_dir: Path) -> Path:
    """Directory holding every generation, published or orphaned."""
    return index_dir / GENERATIONS_DIRNAME


def new_generation_name() -> str:
    """A fresh, sortable-by-time, collision-safe generation name."""
    return f"gen-{int(time.time())}-{uuid.uuid4().hex[:12]}"


# Every name new_generation_name has ever made, and nothing else.
_GENERATION_NAME = re.compile(r"gen-[0-9]+-[0-9a-f]{12}")


def generation_dir(index_dir: Path, name: str) -> Path:
    return generations_root(index_dir) / name


def read_current_generation(index_dir: Path) -> str | None:
    """Read the CURRENT pointer. None if this index has never published
    a generation (a fresh index, or one not yet migrated onto this
    system -- both are indistinguishable to a reader, and both are
    correctly "no generation yet").

    On Windows the switch holds CURRENT for a moment, and a read in that moment is refused: it is tried
    again on the writer's schedule. A pointer that still cannot be read raises ``PointerUnreadable``."""
    current_path = index_dir / CURRENT_FILENAME
    try:
        content = _retry_on_windows(lambda: current_path.read_text(encoding="utf-8")).strip()
    except FileNotFoundError:
        return None
    except PermissionError as exc:
        raise PointerUnreadable(current_path, _retry_delays()) from exc
    if content and (Path(content).name != content or content == ".."):
        raise PointerUnreadable(current_path, (), "it does not hold a plain name")  # a name from us is a plain one; this may lead out of the index
    return content or None


def current_generation_dir(index_dir: Path) -> Path | None:
    """The directory a reader should open right now, or None if no
    generation has ever been published (caller falls back to whatever
    it did before generations existed)."""
    name = read_current_generation(index_dir)
    if name is None:
        return None
    return generation_dir(index_dir, name)


def _drop_sidecars(db_path: Path) -> None:
    """Remove the -wal, -shm and -journal files SQLite may have made beside *db_path*."""
    for suffix in ("-wal", "-shm", "-journal"):
        (db_path.parent / (db_path.name + suffix)).unlink(missing_ok=True)


def _sync_flat_layout_for_legacy_readers(index_dir: Path, gen_path: Path, only: "set[str] | None" = None) -> None:
    """Mirror the newly-published generation's shards into the flat
    ``index_dir/data_NNN.db`` location too, so a reader running an OLDER
    recall version -- one built before this system existed, which globs
    ``data_*.db`` directly in ``index_dir`` and has no notion of CURRENT
    -- keeps finding real, current shards instead of silently finding
    none and returning empty results (the silent-wrong-answer class,
    not a mere staleness class: multiple recall versions read the same
    store concurrently on this host today).

    A real COPY, not a hard link. Hard links were tried first (cheaper:
    same filesystem, near-instant, no duplicated bytes) and measured
    unsafe: even with the WAL fully checkpointed before closing the
    writer's connection (this module does that -- see rebuild_and_publish),
    two independent PATHS sharing one inode each get their OWN, separate
    ``-wal``/``-shm`` sidecar files under SQLite's WAL mode, which is a
    documented hazard for concurrent access to what SQLite believes are
    two different databases occupying the same bytes -- reproduced
    directly: a concurrent reader hit "disk I/O error" opening a
    hard-linked shard under real contention (the two-writer proof test,
    under full-suite load). A copy has no shared inode and no shared
    WAL-mode bookkeeping at all, so this hazard cannot occur; the cost is
    real I/O instead of a syscall, accepted for correctness.

    Each shard's swap into place is a full copy under a temp name, then
    one atomic ``os.replace`` over the real name, so an old reader's glob
    never observes a partially-written file at any single shard name.
    Across MULTIPLE shard names in one sync, an old reader's own glob
    (which was never atomic to begin with -- a rebuild-in-progress under
    the pre-generation code could already show a partial set) can still
    observe a brief mix of some updated and some still-stale names; this
    is strictly better than the alternative it replaces (returning
    nothing at all), and is the accepted, disclosed bound.

    Best-effort: a failure here (e.g. a disk-full mid-copy) must never
    fail the publish a NEW reader depends on, so it is not raised. It
    must not leave an OLD reader on old data either: the flat set is
    removed (an old reader cannot see a stale marker, only the files its
    glob finds) and one warning names the failure.
    """
    import shutil as _shutil

    from synapt.recall.sharding import list_shards

    try:
        new_shards = list_shards(gen_path)
        new_names = {p.name for p in new_shards}

        for shard_path in new_shards:
            if only is not None and shard_path.name not in only:
                continue
            target = index_dir / shard_path.name
            tmp_copy = index_dir / f".{shard_path.name}.copy-tmp-{os.getpid()}-{uuid.uuid4().hex[:8]}"
            try:
                _shutil.copyfile(shard_path, tmp_copy)
                # The copy keeps WAL in its header, and the cleanup below removes its -wal/-shm, so a read-only
                # (mode=ro) open could neither find a -shm nor create one and failed. A rollback-journal file needs
                # no sidecar to be read, so the copy is switched before it goes live. The generation shard it came
                # from is not touched and stays WAL.
                conn = sqlite3.connect(tmp_copy)
                try:
                    conn.execute("PRAGMA journal_mode=DELETE")
                finally:
                    conn.close()
                # Opening the temp copy created sidecars under ITS name (a -shm for the WAL header), and the replace
                # below moves only the main file, so they are removed here or every rebuild would leave them behind.
                _drop_sidecars(tmp_copy)
                os.replace(tmp_copy, target)
                # SQLite's WAL header carries a salt that invalidates a
                # stale -wal against a base file it wasn't written
                # against, but don't rely on that alone: an old reader
                # may have left -wal/-shm sidecars here from a PRIOR
                # flat-mirror incarnation. Clear them so the next open at
                # this path starts clean against the file we just wrote.
                for suffix in ("-wal", "-shm"):
                    (index_dir / (shard_path.name + suffix)).unlink(missing_ok=True)
            except (OSError, sqlite3.Error):
                tmp_copy.unlink(missing_ok=True)
                _drop_sidecars(tmp_copy)
                raise

        # A smaller new generation must not leave a stale extra shard
        # behind for an old reader's glob to pick up.
        for old_path in list_shards(index_dir):
            if old_path.name not in new_names:
                for suffix in ("", "-wal", "-shm", ".schema.lock"):
                    p = old_path.parent / (old_path.name + suffix)
                    p.unlink(missing_ok=True)
    except (OSError, sqlite3.Error) as exc:
        # sqlite3.Error is not an OSError: the journal-mode switch opens a connection, and its failure must stay as
        # best-effort as a copy failure.
        _remove_flat_layout(index_dir)
        logger.warning(
            "Failed to sync flat-layout shard mirror for legacy readers at %s; flat shards removed: %s",
            index_dir, error_reason(exc, ": "),
        )


def _remove_flat_layout(index_dir: Path) -> None:
    """Remove every flat ``index_dir/data_NNN.db`` mirror shard and its sidecars, so a legacy reader finds no
    shards rather than shards older than CURRENT. Only called while CURRENT exists, when the flat set is a mirror."""
    from synapt.recall.sharding import list_shards

    for old_path in list_shards(index_dir):
        for suffix in ("", "-wal", "-shm", "-journal", ".schema.lock"):
            try:
                (old_path.parent / (old_path.name + suffix)).unlink(missing_ok=True)
            except OSError:
                logger.warning("Failed to remove flat-layout shard %s", old_path.name + suffix)


def resync_flat_layout(
    index_dir: Path, *, lock_timeout: float = 30.0, not_checkpointed: Sequence[str] = (),
    only: "set[str] | None" = None,
) -> None:
    """Re-mirror CURRENT's shards into the flat layout after they were written in place (e.g. embeddings saved
    into the live generation), under the same ``generation.lock`` a publish holds. No-op with no CURRENT: the flat
    files are then the live shards themselves.

    ``not_checkpointed`` names shards whose write is still in the WAL: their main files are not current, so the
    flat set is removed with the same warning as a failed copy rather than mirrored stale."""
    from synapt.recall.cli import _acquire_build_lock, _release_build_lock

    if read_current_generation(index_dir) is None:
        return
    lock_fd = _acquire_build_lock(index_dir, timeout=lock_timeout, name="generation.lock")
    if lock_fd is None:
        logger.warning(
            "Failed to sync flat-layout shard mirror for legacy readers at %s; generation.lock busy", index_dir,
        )
        return
    try:
        if not_checkpointed:
            _remove_flat_layout(index_dir)
            logger.warning(
                "Failed to sync flat-layout shard mirror for legacy readers at %s; flat shards removed: "
                "WAL not checkpointed for %s", index_dir, ", ".join(not_checkpointed),
            )
            return
        current = current_generation_dir(index_dir)
        if current is not None:
            _sync_flat_layout_for_legacy_readers(index_dir, current, only)
    finally:
        _release_build_lock(lock_fd)


def publish_generation(
    index_dir: Path,
    new_name: str,
    *,
    expected_parent: str | None,
    lock_timeout: float = 30.0,
) -> bool:
    """Atomically make *new_name* the CURRENT generation -- but only if
    CURRENT is still *expected_parent* (the generation this writer read
    before it started building *new_name*).

    Returns True on success. Returns False if the CAS failed: some
    other writer already published a different generation since
    *expected_parent* was read, and the caller must rebuild against the
    new parent and retry rather than overwrite newer work.

    The compare-then-replace is not atomic on its own (two writers
    could both read the same old CURRENT before either publishes, and
    both believe they should win) -- the lock is what makes the whole
    read-compare-write one atomic step, which is the entire point of a
    CAS. Held across this fast operation AND the flat-layout mirror
    sync below, so a second writer's own publish can't interleave with
    this one's shard-by-shard mirror update.
    """
    from synapt.recall.cli import _acquire_build_lock, _release_build_lock

    lock_fd = _acquire_build_lock(index_dir, timeout=lock_timeout, name="generation.lock")
    if lock_fd is None:
        return False
    try:
        actual_parent = read_current_generation(index_dir)
        if actual_parent != expected_parent:
            return False

        current_path = index_dir / CURRENT_FILENAME
        tmp_path = index_dir / f".{CURRENT_FILENAME}.tmp-{os.getpid()}-{uuid.uuid4().hex[:8]}"
        tmp_path.write_text(new_name, encoding="utf-8")
        try:
            # atomic: same dir, same filesystem; Windows-retry on the open-handle
            # race so a reader holding CURRENT does not fail the switch.
            _atomic_replace_with_retry(tmp_path, current_path)
        except OSError:
            tmp_path.unlink(missing_ok=True)
            raise

        _sync_flat_layout_for_legacy_readers(index_dir, generation_dir(index_dir, new_name))
        return True
    finally:
        _release_build_lock(lock_fd)


def gc_old_generations(index_dir: Path, *, keep: set[str]) -> list[str]:
    """Delete every generation directory under *index_dir* NOT named in
    *keep*. Returns the names actually removed.

    Only a folder with a name of ours goes. The folder looked in can be
    another one than ours, through a link in the store, and then what is in
    it is somebody's own.

    Bound, not a guarantee: a reader that read CURRENT a moment before
    it changed needs that generation to still exist while it opens and
    uses it. Keeping both the current AND the immediately-previous
    generation (the caller's job -- pass both in *keep*) covers the
    realistic case (a reader opens, searches, and closes within one
    call, well inside the time between two rebuilds). A reader that
    stays open across MULTIPLE further rebuilds is not covered -- no
    call pattern in this codebase does that today, and it is the
    residual risk this bound accepts rather than pretends to close.
    """
    root = generations_root(index_dir)
    if not root.is_dir():
        return []
    removed = []
    for entry in root.iterdir():
        if entry.name not in keep and _GENERATION_NAME.fullmatch(entry.name) and entry.is_dir():
            shutil.rmtree(entry, ignore_errors=True)
            removed.append(entry.name)
    return removed


def rebuild_and_publish(
    index_dir: Path,
    chunks: list,  # list["TranscriptChunk"], avoiding the import cycle
    *,
    max_retries: int = 3,
) -> str:
    """Build a fresh generation from *chunks* and publish it, retrying
    against a newer parent if another writer wins the race first.

    Returns the name of the generation that ended up CURRENT (this
    writer's own, on any attempt that wins).

    Raises RuntimeError if *max_retries* consecutive CAS failures occur
    -- under real contention this bounds how long one writer can be
    starved by a stream of competing publishes, rather than retrying
    forever.

    A stop (memory pressure, Ctrl-C) or an error removes the part copy it
    interrupts: no reader can see it, and each one is the size of the store.
    When CURRENT cannot be read then, the copy is kept and the stop is raised.

    On a successful publish, also garbage-collects every generation
    except the new CURRENT and the one it superseded (see
    ``gc_old_generations``) -- a full rebuild every session start must
    not accumulate one full-size generation per rebuild forever.
    """
    part: dict = {}
    try:
        return _rebuild_and_publish(index_dir, chunks, max_retries, part)
    except BaseException:
        # Asked of CURRENT and not of a flag: the stop can land just after the switch, and then this
        # copy is the live one.
        if part:
            # Our own writing handle, closed whatever CURRENT says: Windows cannot delete an open file, so a kept copy
            # left open here would outlive the next build's gc_old_generations. A copy that went live closed it
            # already, and a second close does nothing.
            if part.get("db") is not None:
                part["db"].close()
            try:
                live = read_current_generation(index_dir)
            except OSError as exc:
                # It may be the live one, so it stays, and the stop below is raised and not this error. If it is
                # not live, the next build's gc_old_generations removes it.
                logger.warning("Kept the part copy %s: the index pointer could not be read: %s", part["name"], exc)
            else:
                if live != part["name"]:
                    shutil.rmtree(generation_dir(index_dir, part["name"]), ignore_errors=True)
        raise


def _rebuild_and_publish(index_dir: Path, chunks: list, max_retries: int, part: dict) -> str:
    """The body of ``rebuild_and_publish``; *part* names the copy being written, for its cleanup."""
    from synapt.recall.sharding import (
        SHARD_CHUNK_THRESHOLD,
        list_shards,
        shard_name_for_index,
    )
    from synapt.recall.storage import RecallDB, vectors_by_chunk_id

    generations_root(index_dir).mkdir(parents=True, exist_ok=True)

    attempt = 0
    while True:
        attempt += 1
        parent = read_current_generation(index_dir)
        new_name = new_generation_name()
        gen_path = generation_dir(index_dir, new_name)
        part.update(name=new_name, db=None)
        gen_path.mkdir(parents=True, exist_ok=False)

        # The new shards start empty, so the vectors of unchanged chunks come from the shards being replaced.
        carried: dict = {}
        lost = 0
        for old_path in list_shards(generation_dir(index_dir, parent) if parent else index_dir):
            try:
                old = sqlite3.connect(old_path.resolve().as_uri() + "?mode=ro", uri=True)
                try:
                    carried.update(vectors_by_chunk_id(old))
                finally:
                    old.close()
            except sqlite3.Error as exc:
                lost += 1
                logger.warning("Could not read the vectors in %s; they will be rebuilt: %s", old_path, error_trace(exc))

        sorted_chunks = sorted(chunks, key=lambda c: c.timestamp or "")
        shard_idx = 1
        for offset in range(0, len(sorted_chunks), SHARD_CHUNK_THRESHOLD):
            batch = sorted_chunks[offset:offset + SHARD_CHUNK_THRESHOLD]
            shard_path = gen_path / shard_name_for_index(shard_idx)
            shard_db = part["db"] = RecallDB(shard_path)
            lost += shard_db.save_chunks(batch, carried=carried)
            # Force everything out of the WAL into the main file before
            # closing: RecallDB.close() does not checkpoint on its own,
            # and a shard file with pending WAL data is not a complete,
            # self-contained database -- reading it via a SEPARATE path
            # later (the flat legacy mirror below) would see incomplete
            # content, or worse, hit SQLite's documented WAL-mode hazard
            # of two independent -wal/-shm sidecars coordinating access
            # to the same underlying bytes. TRUNCATE also empties the WAL
            # file itself, so nothing is left to go stale.
            try:
                shard_db._conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            except Exception as exc:
                logger.warning("wal_checkpoint failed for %s: %s", shard_path, error_trace(exc))
            shard_db.close()
            shard_idx += 1

        if lost:
            # The content hash does not cover every embedded column: forget it, so the next open embeds what is
            # missing. Before the publish, so a process killed here costs one resume pass and nothing else.
            meta = sqlite3.connect(index_dir / "index.db", timeout=30.0)
            try:
                with meta:
                    meta.execute("DELETE FROM metadata WHERE key = 'embedding_hash'")
            finally:
                meta.close()

        if publish_generation(index_dir, new_name, expected_parent=parent):
            keep = {new_name} | ({parent} if parent else set())
            removed = gc_old_generations(index_dir, keep=keep)
            if removed:
                # Cached shard-overview rows are keyed on the generation NAME, so
                # collecting a generation's directory leaves its rows behind and
                # one dead generation's worth survives every rebuild. This call
                # is the only place that knows which generations just died, so it
                # is where the prune belongs. Function-local import to match the
                # other storage import below and keep the module graph flat.
                from synapt.recall.storage import prune_cached_shard_overviews

                prune_cached_shard_overviews(index_dir / "index.db", removed)
            return new_name

        # Lost the race: CURRENT moved since `parent` was read. Our
        # generation was never published, so no reader can see it --
        # safe to discard and retry against whatever is CURRENT now.
        shutil.rmtree(gen_path, ignore_errors=True)
        if attempt >= max_retries:
            raise ShownRuntimeError(
                f"rebuild_and_publish: lost the CAS race {attempt} times in a "
                f"row against {index_dir} -- giving up rather than retrying forever"
            )

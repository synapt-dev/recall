"""synapt.recall MCP server — expose transcript search as tools for Claude Code.

Provides recall tools via the Model Context Protocol, including:
  - recall_search: Search past session transcripts by keyword/topic
  - recall_quick: Fast, low-cost knowledge-only search for speculative checks
  - recall_context: Drill down into a search result for full raw content
  - recall_files: Find file history when you need prior context or rationale
  - recall_sessions: List recent sessions with summaries
  - recall_timeline: View chronological timeline of work arcs
  - recall_build: Build or rebuild the transcript index
  - recall_build_status: Read a durable background-build receipt
  - recall_setup: Initialize synapt recall for the current project
  - recall_stats: Get index statistics
  - recall_journal: Read or write session journal entries
  - recall_save: Explicitly save durable knowledge nodes
  - recall_remind: Manage cross-session reminders
  - recall_enrich: Enrich chunks with LLM-generated summaries
  - recall_consolidate: Extract durable knowledge from journal entries
  - recall_contradict: Manage pending knowledge contradictions

Can run standalone (synapt-recall-server) or be composed into the
unified synapt server via register_tools(mcp).
"""

from __future__ import annotations

import atexit
import contextlib
import functools
import hashlib
import io
import json
import logging
import math
import os
import re
import sqlite3
import threading
import time
import weakref
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import synapt.recall as _synapt_pkg
from synapt.recall.config import load_config
from synapt.recall.date_bound import DateBoundError, read_bounds, with_zone
from synapt.recall.usage import (
    UsageEvent,
    current_session_ref,
    emit_usage_event,
    now_iso as usage_now_iso,
)

# Capture version at server startup for stale-process detection
_STARTUP_VERSION = getattr(_synapt_pkg, "__version__", "unknown")
from synapt.recall.core import (
    TranscriptIndex,
    atomic_json_write,
    backfill_knowledge_embeddings,
    capture_stop,
    describe_root_source,
    format_size,
    project_data_dir,
    project_index_dir,
    SAVED_FACTS_UNREADABLE,
    saved_facts_note,
    working_folder,
)
from synapt._models._utils import (
    STORE_HINT,
    KindOnlyError,
    ShownError,
    ShownRuntimeError,
    ShownValueError,
    error_kind_line,
    error_reason,
    error_trace,
    kind_and_line,
    setting_number,
    sqlite_error_text,
)
from synapt.recall.embeddings import EmbeddingUnavailable, get_embedding_provider
from synapt.recall.hybrid import classify_query_intent, intent_search_params
from synapt.recall.session_start import _pid_alive

# How many knowledge rows ONE healthy save will backfill.
#
# Bounded so a save stays cheap on a store with a long backlog: a save that
# walked the whole queue would make the cost of keeping a fact depend on how
# many other facts are missing vectors. Repeated saves walk it forward, because
# the accessor orders by rowid and a filled row leaves the queue -- so a
# first-user store heals a batch at a time instead of never.
KNOWLEDGE_BACKFILL_PER_SAVE = 32


def _cap_tokens(requested: int) -> int:
    """Apply the user-configured max_tokens cap."""
    limit = load_config().get_max_tokens()
    return min(requested, limit)


# How long a search waits for the source token counter (tiktoken's o200k
# encoding) before it leaves the source part out. tiktoken's first load fetches
# a file with no time limit of its own (a dead network held it for as long as
# we watched), so the load runs in a daemon thread and only the search that
# started it waits, this long at most. A later search uses it once ready.
SOURCE_COUNTER_WAIT_S = 5.0
# A failed counter load is remembered this long, then tried again, for the same
# reason and the same bound as a failed embedding model load: without it every
# search would make a network attempt. A load still running after this long
# counts as lost, and the next search starts one new load.
SOURCE_COUNTER_RETRY_S = 600.0
_source_clock = time.monotonic  # a test seam
_source_counter_lock = threading.Lock()
_source_counter: Any = None
_source_counter_load: threading.Thread | None = None  # the current load; only it writes a failure or its end
_source_counter_load_began_at = 0.0
_source_counter_failed_at: float | None = None
_source_counter_failed_reason = ""


class SourceCounterUnavailable(ShownRuntimeError):
    """The source token counter cannot be had now; the message is the line a search shows instead of the source part."""


def _note_source_counter_failure(reason: str) -> None:
    """Remember a failed load of the current load; the caller holds _source_counter_lock.

    The reason is the error's type name or a fixed sentence, never its text: a proxy address that requests cannot
    parse goes into its error whole, password and all.
    """
    global _source_counter_load, _source_counter_failed_at, _source_counter_failed_reason
    _source_counter_failed_at = _source_clock()
    _source_counter_failed_reason = reason
    _source_counter_load = None
    logging.getLogger(__name__).warning(
        "source token counter did not load (%s); source results are off for %.0fs, transcript search continues",
        _source_counter_failed_reason, SOURCE_COUNTER_RETRY_S)


def _load_source_counter(tiktoken: Any) -> None:
    global _source_counter, _source_counter_load
    load = threading.current_thread()
    try:
        # Not tiktoken.get_encoding: it holds tiktoken's module lock across the fetch, so a load lost in the fetch
        # would hold every later load back with it.
        from tiktoken_ext import openai_public

        encoding = tiktoken.Encoding(**openai_public.o200k_base())
    except BaseException as exc:  # a panic in a Rust extension is no Exception; the load must mark its end
        with _source_counter_lock:
            if _source_counter_load is load:  # a lost load's failure leaves the newer load's state alone
                _note_source_counter_failure(type(exc).__name__)
        return
    with _source_counter_lock:
        _source_counter = encoding  # taken even from a lost load that comes back
        if _source_counter_load is load:
            _source_counter_load = None


def _source_token_encoding() -> Any:
    """Return the o200k encoding, or raise SourceCounterUnavailable within SOURCE_COUNTER_WAIT_S.

    A load that raises, or whose thread cannot start, is remembered for SOURCE_COUNTER_RETRY_S: within that bound
    this raises at once instead of loading again. A load running for less than that bound is not started twice, and
    a search that finds one running does not wait; once older, it counts as lost and this starts one new load.
    """
    global _source_counter_load, _source_counter_load_began_at, _source_counter_failed_at
    try:
        import tiktoken
    except ImportError as exc:
        raise SourceCounterUnavailable(
            "their token counter is not installed. To get them, run: pip install \"synapt[source-render]\""
        ) from exc
    with _source_counter_lock:
        if _source_counter is not None:
            return _source_counter
        now = _source_clock()
        if _source_counter_failed_at is not None:
            age = now - _source_counter_failed_at
            if age < SOURCE_COUNTER_RETRY_S:
                raise SourceCounterUnavailable(_source_counter_failed_line(age))
            _source_counter_failed_at = None
        load = _source_counter_load
        if load is not None and now - _source_counter_load_began_at >= SOURCE_COUNTER_RETRY_S:
            load = None  # lost: its thread may still come back, but it no longer holds the state
        started = load is None
        if started:
            load = threading.Thread(
                target=_load_source_counter, args=(tiktoken,), name="synapt-source-counter", daemon=True)
            _source_counter_load = load
            _source_counter_load_began_at = now
            try:
                load.start()
            except Exception:  # "can't start new thread" is a failed load too, and the search stands
                _note_source_counter_failure("its loading thread could not start")
                raise SourceCounterUnavailable(_source_counter_failed_line(0.0)) from None
    if started:
        load.join(SOURCE_COUNTER_WAIT_S)
    with _source_counter_lock:
        if _source_counter is not None:
            return _source_counter
        if _source_counter_failed_at is not None:
            raise SourceCounterUnavailable(_source_counter_failed_line(_source_clock() - _source_counter_failed_at))
        age = _source_clock() - _source_counter_load_began_at
    raise SourceCounterUnavailable(
        f"their token counter has been loading for {age:.0f}s, next try in {SOURCE_COUNTER_RETRY_S - age:.0f}s if it "
        "is not ready by then; recall will use it by itself once it is ready, no command needed."
    )


def _source_counter_failed_line(age: float) -> str:
    return (
        f"their token counter load failed {age:.0f}s ago, next try in {SOURCE_COUNTER_RETRY_S - age:.0f}s: "
        f"{_source_counter_failed_reason}; recall will try again by itself, no command needed."
    )


def _truncate_source_to_tokens(text: str, max_tokens: int) -> str:
    """Return a source render whose o200k token count cannot exceed its share.

    Raises SourceCounterUnavailable when the counter cannot be had; the caller leaves the source part out.
    """
    tokens = _source_token_encoding().encode(text, disallowed_special=())
    if len(tokens) <= max_tokens:
        return text
    return _source_token_encoding().decode(tokens[:max_tokens])


def _with_source_note(text: str, note: str) -> str:
    return f"{text}\n\n{note}" if note else text

# ---------------------------------------------------------------------------
# MCP instructions — shared with the unified server (synapt.server)
# ---------------------------------------------------------------------------

MCP_INSTRUCTIONS = (
    "You have access to synapt recall — persistent memory across sessions. "
    "Search BEFORE you act, not after.\n"
    "\n"
    "WHEN TO SEARCH (do this automatically, without being asked):\n"
    "- When you need file history or design rationale for a specific path -> recall_files\n"
    "- When you need to know where something is defined in the code AND why it is that way -> recall_code\n"
    "- Before making a design decision -> recall_search for prior discussion\n"
    "- When debugging an error -> recall_search for past fixes\n"
    "- When user references past work -> recall_search immediately\n"
    "- Starting a session -> recall_journal to read recent entries\n"
    "- When unsure if something was discussed before -> recall_quick\n"
    "- Before proposing a new approach -> recall_quick to check for prior attempts\n"
    "\n"
    "WHICH TOOL:\n"
    "- recall_quick: Fast, cheap knowledge check. Use speculatively when unsure.\n"
    "- recall_search: Full search with transcript chunks. Use when you need detail.\n"
    "- recall_files: Use for file history questions like 'who changed this and why?'\n"
    "- recall_code: Code symbols (where defined, file:line) plus the team's memory of them, one result. Ask it in plain words.\n"
    "- recall_journal: Read/write session notes. Check at session start.\n"
    "- recall_remind: Set/check cross-session reminders.\n"
    "\n"
    "DO NOT search for: general programming questions, syntax help, "
    "API docs, or anything not specific to this project's history.\n"
    "\n"
    "IMPORTANT: When in doubt, search. A quick recall_quick check costs ~500 tokens "
    "and takes <100ms. Missing relevant past context costs far more in wasted work "
    "and repeated mistakes. Err on the side of searching too much, not too little.\n"
    "\n"
    "KNOWLEDGE (persistent facts across sessions):\n"
    "- Save durable facts, decisions, and preferences with recall_save. Keep the returned node id.\n"
    "- Use recall_save to update an existing node rather than saving a duplicate. Use it to retract on request.\n"
    "- For disagreeing saved facts, use recall_contradict.\n"
    "- Save facts in the words a later question will use."
)

# ---------------------------------------------------------------------------
# Cached index singleton — avoids reloading on every tool call.
# Invalidated when recall.db mtime changes (e.g., after a rebuild).
# ---------------------------------------------------------------------------

_cached_index: TranscriptIndex | None = None
_cached_mtime: tuple[tuple[str, int, int], ...] = ()
_cached_dir: Path | None = None
_cached_has_embeddings: bool = False
# What the cached index's own connections saw: see _cache_token. The file stamp above still decides for
# files no connection holds (chunks.jsonl, a recall.db the sharded layout does not read).
_cached_token: tuple | None = None
# Set while our own caller-tail refresh writes over a cache that matched the store just before it:
# a read in that window keeps the cached index instead of reloading over our half-taken write.
_own_refresh_in_flight: bool = False
# FRESHNESS RULE (reversible): a loaded index is reused while it is younger than
# RELOAD_MIN_AGE_S, whatever OTHER seats write to the shared store. Why: every seat writes that store all day, and
# each write used to make every server reload the whole index (about 1 GB) on its next call, 183-210 s under swap;
# a lookup of the team record minutes old is right far more often than a three-minute wait for the newest line.
# It reloads at once only when THIS server wrote (its own save, build or journal: _note_own_write), the caller
# asks for fresh results (recall_quick fresh=True), a full build was published (_new_build_published), or a file
# the index holds was replaced under its name, as an import does (_index_replaced).
RELOAD_MIN_AGE_S = 300.0
# Every registered tool is one of these two, and a test holds the lists equal to what register_tools registers,
# so a new tool cannot be added without deciding whether it writes the index.
TOOLS_THAT_WRITE_THE_INDEX = frozenset({
    "recall_build", "recall_save", "recall_journal", "recall_correct", "recall_contradict", "recall_import",
    "recall_sync_memory", "recall_enrich", "recall_consolidate", "recall_setup",
})
TOOLS_THAT_ONLY_READ_THE_INDEX = frozenset({
    "recall_search", "recall_quick", "recall_files", "recall_code", "recall_sessions", "recall_resume",
    "recall_build_status", "recall_export", "recall_stats", "recall_remind", "recall_context", "recall_timeline",
    "recall_channel", "speak_to_agent", "recall_reload",
})


def _reload_min_age_seconds() -> float:
    """``RECALL_RELOAD_MIN_AGE_S`` (0 restores reload-on-every-outside-write), default RELOAD_MIN_AGE_S; a value
    that is not a finite number >= 0 is refused (ValueError)."""
    raw = os.environ.get("RECALL_RELOAD_MIN_AGE_S", "").strip()
    if not raw:
        return RELOAD_MIN_AGE_S
    value = setting_number(raw)
    if not value >= 0 or value == float("inf"):
        raise ShownValueError(f"RECALL_RELOAD_MIN_AGE_S must be a finite number >= 0, got {raw!r}")
    return value
_cached_loaded_at: float | None = None
_reload_requested: bool = False


def _note_own_write() -> None:
    """This server wrote new content to its store (a save, a build, a journal entry): the next read reloads."""
    global _reload_requested, _write_generation
    _reload_requested = True
    _write_generation += 1  # a late recall_quick answer from before this write is no longer served


def _index_cache_stamp(index_dir: Path) -> tuple[tuple[str, int, int], ...]:
    """Fingerprint base and WAL files that can change searchable results."""
    paths = [index_dir / "chunks.jsonl", index_dir / "recall.db", index_dir / "index.db"]
    paths.extend(sorted(index_dir.glob("data_*.db")))
    stamp = []
    for path in paths:
        for candidate in (path, Path(f"{path}-wal")):
            try:
                stat = candidate.stat()
            except OSError:
                continue
            stamp.append((candidate.name, stat.st_size, stat.st_mtime_ns))
    return tuple(stamp)


def _adopt_post_load_stamp(stamp, post):
    """Pick the stamp to cache after a load.

    Opening index.db creates an empty index.db-wal, which moves the stamp and
    would make the next call reload for no reason. Take the post-load stamp only
    when that empty -wal is the single change; anything else keeps the pre-load
    stamp, so a write that landed during the load still reloads next call.
    """
    added = set(post) - set(stamp)
    if not set(stamp) <= set(post) or len(added) != 1:
        return stamp
    name, size, _ = added.pop()
    if name == "index.db-wal" and size == 0 and all(e[0] != name for e in stamp):
        return post
    return stamp


@contextlib.contextmanager
def _own_write(index_dir: Path):
    """Wrap a write this server makes to its own index (access tracking, promotions).

    The write moves the WAL, so the stamp moves, and without this the next call
    reloads the whole index as if another writer had changed it. The cache is
    re-stamped only when it matched just before the write: a change by another
    writer before ours still reloads.
    """
    global _cached_mtime, _cached_token
    before = _index_cache_stamp(index_dir)
    matched = _cache_matches(index_dir)
    held = _cached_token
    try:
        yield
    finally:
        if matched:
            token = _cache_token(_cached_index)
            # The token asks the NAME for the inode. A file an import put there while we wrote, or a name that is
            # gone just now, is not the file the index holds: the old token stays, and _index_replaced sees the
            # other file at the next call. An index with no connection has no token and goes by the stamp alone.
            if not held or (token and _token_files(token) == _token_files(held)):
                _cached_mtime = _index_cache_stamp(index_dir)
                _cached_token = token
        elif index_dir == _cached_dir and before == _cached_mtime:
            _cached_mtime = _index_cache_stamp(index_dir)


def _held_dbs(index: TranscriptIndex | None) -> list:
    """The RecallDB connections the index reads: index.db (or recall.db) and each data shard."""
    db = getattr(index, "_db", None)
    if db is None:
        return []
    if hasattr(db, "_data_dbs"):
        return [db._index, *db._data_dbs]
    return [db]


def _cache_token(index: TranscriptIndex | None, *, at_open: bool = False):
    """Whether the files the cached index reads have changed, by its own connections, or None if unreadable.

    PRAGMA data_version on each connection moves when ANOTHER connection commits to that file or runs a
    TRUNCATE (or RESTART) checkpoint on it, and never on a close or a PASSIVE checkpoint, which move a file
    stamp with no write at all (a checkpoint on close rewrites the main file, and on Linux removes -wal). So
    another connection's TRUNCATE checkpoint reloads once. The inode catches a file replaced underneath its
    connection, and the CURRENT generation name catches a published generation. at_open takes each
    connection's value from the moment it opened, so a commit that landed during a load still reloads.
    """
    dbs = _held_dbs(index)
    if not dbs:
        return None
    parts = []
    for db in dbs:
        version = db.data_version_at_open if at_open else db.data_version()
        if version is None:
            return None
        try:
            # At open, the file the connection opened: a file put under the name during a long load is not it.
            inode = db.inode_at_open if at_open else os.stat(db.path).st_ino
        except OSError:
            return None
        parts.append((str(db.path), inode, version))
    from synapt.recall.generations import read_current_generation

    return read_current_generation(Path(dbs[0].path).parent), tuple(parts)


def _token_files(token) -> list:  # noqa: ANN001
    """The files a cache token names, each as (path, inode), without their data_version."""
    return [(path, inode) for path, inode, _version in token[1]]


def _unheld(stamp, index: TranscriptIndex | None):  # noqa: ANN001, ANN201
    """The stamp's entries for files none of the index's connections holds (with their -wal)."""
    held = set()
    for db in _held_dbs(index):
        held.update({Path(db.path).name, f"{Path(db.path).name}-wal"})
    return tuple(e for e in stamp if e[0] not in held)


def _cache_matches(index_dir: Path) -> bool:
    """The cached index still stands for the store at index_dir."""
    if _cached_index is None or index_dir != _cached_dir:
        return False
    if not _held_dbs(_cached_index):
        # No connection to ask (a chunks.jsonl index, a stub): the file stamp decides, as before.
        return _index_cache_stamp(index_dir) == _cached_mtime
    token = _cache_token(_cached_index)
    if token is None or token != _cached_token:
        return False
    return _unheld(_index_cache_stamp(index_dir), _cached_index) == _unheld(_cached_mtime, _cached_index)


def _new_build_published(index_dir: Path) -> bool:
    """A full build has replaced the base chunks that the cached index reads.

    In a store split into shards the build publishes new ones, moves the side table's turns into them and deletes
    them from index.db, which every server shares, so an index on the older shards finds them in neither place.
    In a store in one file it writes every chunk again under a new row number, so an index with the old numbers
    finds no text and drops the hits. What the index opened is asked, not _cached_token: the token is taken at the
    END of a load, and a build can publish during one.
    """
    from synapt.recall.sharded_db import ShardedRecallDB
    from synapt.recall.sharding import list_shards

    main, *shards = _held_dbs(_cached_index) or [None]
    if main is None:
        return False
    if Path(main.path).name == "index.db":
        current = list_shards(ShardedRecallDB._data_shard_dir(index_dir))
        return bool(current) and (not shards or Path(shards[0].path) != current[0])
    first = main.first_chunk_row()
    return None not in (first, main.first_chunk_row_at_open) and first != main.first_chunk_row_at_open


def _index_replaced() -> bool:
    """A file the cached index holds is now another file (an import moved the folder aside or renamed over it).

    An index that only grew keeps its inode and keeps the RELOAD_MIN_AGE_S wait; a replaced one reloads at once,
    or the server would search the old store and write into it. Two stats must agree: some network and FUSE
    mounts give a new inode at every stat (journal._LOOKS), and there the wait holds instead of a reload per call.
    A file that is only gone is not replaced: an import may not have put the new one there yet, and a load now
    would make an empty database in its place. But a split or a merge of shards takes the old name away for
    good, so a main file (recall.db, index.db) the index does not hold, standing in the folder, reloads too.
    """
    if not _cached_token:
        return False
    held = [Path(path) for path, _inode, _version in _cached_token[1]]
    for path, inode, _version in _cached_token[1]:
        looks = []
        for _ in range(2):
            try:
                looks.append(os.stat(path).st_ino)
            except OSError:
                looks.append(None)
        if looks[0] == looks[1] and looks[0] not in (None, inode):
            return True
        if looks[0] is None and any(
            (held[0].parent / name) not in held and (held[0].parent / name).exists()
            for name in ("recall.db", "index.db")
        ):
            return True
    return False


def _get_index(use_embeddings: bool = True) -> TranscriptIndex | None:
    """Load per-project index with caching. Reloads if recall.db was modified.

    Args:
        use_embeddings: If False, skip embedding model loading for faster
            startup. Use for recall_quick which only needs BM25/knowledge.
    """
    global _cached_index, _cached_mtime, _cached_dir, _cached_has_embeddings, _cached_token, _index_loading_since
    global _cached_loaded_at, _reload_requested
    import time as _time
    index_dir = project_index_dir()

    stamp = _index_cache_stamp(index_dir)
    if not stamp:
        return None

    try:
        needs_reload = (
            _cached_index is None
            or index_dir != _cached_dir
            or (use_embeddings and not _cached_has_embeddings)
            or (
                not _own_refresh_in_flight
                and (
                    _new_build_published(index_dir)
                    or _index_replaced()
                    or not _cache_matches(index_dir)
                    and (
                        _reload_requested
                        or _cached_loaded_at is None
                        or _time.monotonic() - _cached_loaded_at >= _reload_min_age_seconds()
                    )
                )
            )
        )
        if needs_reload:
            # Let go of the old index BEFORE loading the new one, then hand its heap back: holding it
            # through TranscriptIndex.load kept two whole indexes at once, and nothing trimmed after a
            # reload, so a server whose seat wrote and searched grew from ~1.5 to ~3 GB in minutes
            # (measured 2026-12-21). A load that fails leaves no index, and the next call loads again.
            if _cached_index is not None:
                if getattr(_cached_index, '_db', None) is not None:
                    with contextlib.suppress(Exception):
                        _cached_index._db.close()
                _cached_index = None
                import gc

                gc.collect()
                _trim_allocator()
            _load_t0 = _time.monotonic()
            logging.getLogger("synapt.recall").info("Loading index from %s ...", index_dir)
            _index_loading_since = _time.monotonic()
            try:
                _cached_index = TranscriptIndex.load(index_dir, use_embeddings=use_embeddings)
            finally:
                _index_loading_since = None
            logging.getLogger("synapt.recall").info(
                "Index loaded: %d chunks in %.1fs",
                len(_cached_index.chunks), _time.monotonic() - _load_t0,
            )
            _cached_has_embeddings = use_embeddings
            _cached_loaded_at = _time.monotonic()
            _reload_requested = False
            _cached_mtime = _adopt_post_load_stamp(stamp, _index_cache_stamp(index_dir))
            _cached_token = _cache_token(_cached_index, at_open=True)
            _cached_dir = index_dir
            _cached_index._own_write = lambda: _own_write(index_dir)
            # Set current session ID for access tracking (distinct_sessions)
            try:
                from synapt.recall.journal import (
                    extract_session_id, latest_transcript_path,
        )
                live_path = latest_transcript_path()
                if live_path:
                    _cached_index._current_session_id = extract_session_id(live_path)
            except Exception:
                pass
        return _cached_index
    except Exception as e:
        # Nothing is cached for an error: _cached_index None makes the next call load again.
        _cached_index = None
        unavailable = _store_unavailable(index_dir, e)
        # The log says what the caller gets, so a text left out of the one is left out of the other.
        logging.getLogger("synapt.recall").warning("Index load failed: %s", unavailable)
        if unavailable.keeps_cause:
            raise unavailable from e
    # Past the except block: an error whose text is left out is not chained either, as a traceback would print it.
    raise unavailable


def _store_unavailable(index_dir: Path, e: Exception) -> "RecallStoreUnavailable":
    """Name the store (and for a stale quarantine lock, the lock file, which e's message names) a load failed on."""
    from synapt.recall.generations import PointerUnreadable
    from synapt.recall.storage import QuarantineLockStale

    if isinstance(e, sqlite3.Error):
        # Cut first, so no branch reads or shows a stored text the error quotes (one holding "busy" would look locked),
        # and the error is not chained where it was cut, as a traceback would print it whole.
        text = sqlite_error_text(e)
        unavailable = _sqlite_store_unavailable(index_dir, e, text)
        unavailable.keeps_cause = text == str(e)
        return unavailable
    if isinstance(e, QuarantineLockStale):
        return RecallStoreUnavailable(f"recall store {index_dir} was not moved aside: {e}")
    # An unreadable index pointer is shown whole: its text is ours alone (the pointer's path and the counts the retry
    # used) and tells a person to search again in a moment. Any other error shows its kind only (its text can hold a
    # proxy address), unless the text is recall's own.
    if isinstance(e, PointerUnreadable):
        return RecallStoreUnavailable(f"recall store {index_dir} could not be read ({e})")
    unavailable = RecallStoreUnavailable(f"recall store {index_dir} could not be read ({error_kind_line(e, STORE_HINT)})")
    unavailable.keeps_cause = isinstance(e, KindOnlyError)
    return unavailable


def _sqlite_store_unavailable(index_dir: Path, e: sqlite3.Error, text: str) -> "RecallStoreUnavailable":
    """The store reply for a sqlite3 error, from text, what sqlite_error_text gives of it.

    SQLite's words (such as a full disk) say what to do; the one error known to quote a stored text is cut before the
    quote.
    """
    if isinstance(e, sqlite3.OperationalError) and ("locked" in text or "busy" in text):
        return RecallStoreUnavailable(f"recall store {index_dir} is locked ({text}); try again in a moment")
    if isinstance(e, sqlite3.DatabaseError) and not isinstance(e, sqlite3.OperationalError):
        return RecallStoreUnavailable(f"recall store {index_dir} is damaged ({text}); nothing was moved or deleted")
    return RecallStoreUnavailable(f"recall store {index_dir} could not be read ({text})")


class RecallStoreUnavailable(ShownRuntimeError):
    """The store at the named path is locked or damaged; the server stays up and the next call loads again."""

    # Whether the error it was made from may be chained to it: not where that error's text was left out.
    keeps_cause = True


def _failure_text(exc: Exception) -> str:
    """What a failed search shows of its error: the whole text where it is ours or the store's, else the kind alone.

    A library that cannot parse a proxy address puts the address into its error whole, password and all, and such a
    text cannot be told from a harmless one. A store fault (sqlite3, or the store named unavailable) and recall's own
    fixed lines tell a person what to do; the one sqlite3 error known to quote a stored text is cut before the quote.
    """
    if isinstance(exc, sqlite3.Error):
        return sqlite_error_text(exc)
    if isinstance(exc, (RecallStoreUnavailable, EmbeddingUnavailable, SourceCounterUnavailable)):
        return str(exc)
    return f"{type(exc).__name__} (its text is left out, as it can hold a network address)"


def _invalidate_cache() -> None:
    """Reset cached index so next search reloads from disk."""
    global _cached_index, _cached_mtime, _cached_dir, _cached_has_embeddings, _cached_token
    if _cached_index is not None and getattr(_cached_index, '_db', None) is not None:
        with contextlib.suppress(Exception):
            _cached_index._db.close()
    _cached_index = None
    _cached_mtime = ()
    _cached_token = None
    _cached_dir = None
    _cached_has_embeddings = False


# ---------------------------------------------------------------------------
# Idle release.
# A server that has searched holds its index (about 510 MB on a 30,000-chunk store, measured)
# for its whole life. After RECALL_IDLE_RELEASE_S with no tool call, the cache is dropped and the
# allocator trimmed; the next search reloads. A release never runs while a call is in flight:
# every tool call is counted (ValidatingFastMCP.call_tool), and the release checks the count
# under the same lock. Torch is not this release's to free: the server embeds through a child
# (embeddings.ChildEmbeddings), so torch never enters this process.
# ---------------------------------------------------------------------------

DEFAULT_IDLE_RELEASE_S = 600.0
_activity_lock = threading.Lock()
_calls_in_flight = 0
_last_activity = 0.0


def _idle_release_seconds() -> float:
    """The interval from ``RECALL_IDLE_RELEASE_S``; a missing value is the default, and anything
    that is not a positive finite number is refused (ValueError), never read as "release now"."""
    raw = os.environ.get("RECALL_IDLE_RELEASE_S", "").strip()
    if not raw:
        return DEFAULT_IDLE_RELEASE_S
    value = setting_number(raw)
    if not value > 0 or value == float("inf"):
        raise ShownValueError(f"RECALL_IDLE_RELEASE_S must be a positive finite number, got {raw!r}")
    return value


def _call_started() -> None:
    global _calls_in_flight, _last_activity
    import time as _time

    with _activity_lock:
        _calls_in_flight += 1
        _last_activity = _time.monotonic()


def _call_finished() -> None:
    global _calls_in_flight, _last_activity
    import time as _time

    with _activity_lock:
        _calls_in_flight -= 1
        _last_activity = _time.monotonic()


# ---------------------------------------------------------------------------
# ONE OWNER THREAD for the index. Tools used to run on the event loop, so a whole-index
# load (TranscriptIndex.load, about 1 GB of SQLite read page by page) froze the server for minutes under swap
# (12-19: recall_quick call_wall 183-210 s, refresh 3-5 s; stack samples showed the loop thread in pread). Every
# recall tool now runs on this single-worker executor instead. It is ONE thread, not a pool, because the index
# holds sqlite3 connections and this interpreter's sqlite3.threadsafety is 1: a connection may not cross threads.
# One thread also means at most one load is in flight, by construction.
# ---------------------------------------------------------------------------

_index_executor_obj = None
_index_executor_lock = threading.Lock()
_index_loading_since: float | None = None   # set around TranscriptIndex.load, read by the budget's label
_quick_running_since: float | None = None   # set while a recall_quick is on the owner thread
# question key -> (answer, finished at), for lookups that finished after their caller had the PARTIAL label
_quick_late: dict = {}
QUICK_LATE_MAX = 8
_write_generation = 0  # bumped by _note_own_write; a kept answer is served only within its own generation

DEFAULT_QUICK_BUDGET_S = 2.0
DEFAULT_QUICK_LATE_KEEP_S = 600.0


SLOW_LOOKUP_LOG = "slow-lookups.log"


def _record_slow_lookup(took: float, budget: float, outcome: str, key: object) -> None:
    """Append one line for a recall_quick lookup that ran past its budget to ``<recall data dir>/logs/``.

    The server sets up no logging handler, and an MCP client keeps a server's stderr only around connection
    (measured 2026-12-19: a live slow lookup left no line in any log a person reads), so the warning alone
    reached nobody. The line carries the time, the duration, the budget, what became of the answer, and a
    short hash of the question so repeats can be matched; never the question text. A failure to write is
    swallowed: this record must never disturb a lookup.
    """
    try:
        import hashlib

        qhash = hashlib.sha256(repr(key).encode("utf-8", "replace")).hexdigest()[:12]
        stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        logs = project_data_dir() / "logs"
        logs.mkdir(parents=True, exist_ok=True)
        with open(logs / SLOW_LOOKUP_LOG, "a", encoding="utf-8") as handle:
            handle.write(f"{stamp} took={took:.1f}s budget={budget:g}s outcome={outcome} q={qhash}\n")
    except Exception as exc:  # pragma: no cover - the record never disturbs a lookup
        logging.getLogger("synapt.recall").debug("slow-lookup record failed: %s", error_trace(exc))


def _quick_late_keep_seconds() -> float:
    """``RECALL_QUICK_LATE_KEEP_S``, default 600 s: how long a late answer waits for its question to come back (a lookup that itself takes about 105 s left only seconds of a 120 s window, measured live 2026-12-19)."""
    raw = os.environ.get("RECALL_QUICK_LATE_KEEP_S", "").strip()
    if not raw:
        return DEFAULT_QUICK_LATE_KEEP_S
    value = setting_number(raw)
    if not value >= 0 or value == float("inf"):
        raise ShownValueError(f"RECALL_QUICK_LATE_KEEP_S must be a non-negative finite number, got {raw!r}")
    return value


def _index_executor():
    global _index_executor_obj
    with _index_executor_lock:
        if _index_executor_obj is None:
            from concurrent.futures import ThreadPoolExecutor

            _index_executor_obj = ThreadPoolExecutor(max_workers=1, thread_name_prefix="recall-index")
        return _index_executor_obj


def _quick_budget_seconds() -> float:
    """``RECALL_QUICK_BUDGET_S``, default 2 s; a value that is not a positive finite number is refused (ValueError)."""
    raw = os.environ.get("RECALL_QUICK_BUDGET_S", "").strip()
    if not raw:
        return DEFAULT_QUICK_BUDGET_S
    value = setting_number(raw)
    if not value > 0 or value == float("inf"):
        raise ShownValueError(f"RECALL_QUICK_BUDGET_S must be a positive finite number, got {raw!r}")
    return value


def _run_on_index_thread(fn, *args):
    """Run ``fn`` on the index owner thread and wait for it; called from another thread (the build job), never
    from a tool. On the owner thread itself it runs directly, so it can never wait on itself."""
    if threading.current_thread().name.startswith("recall-index"):
        return fn(*args)
    return _index_executor().submit(fn, *args).result()


def _on_index_thread(fn):
    """An async tool that runs the sync ``fn`` on the index owner thread, so the event loop never blocks on it."""
    import asyncio
    import inspect

    if inspect.iscoroutinefunction(fn):
        return fn

    @functools.wraps(fn)
    async def run(*args, **kwargs):
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(_index_executor(), functools.partial(fn, *args, **kwargs))

    return run


def _partial_label(budget: float) -> str:
    now = time.monotonic()
    if _index_loading_since is not None:
        reason = f"the index is loading (started {now - _index_loading_since:.0f} s ago)"
    elif _quick_running_since is not None:
        reason = f"a lookup is still running (started {now - _quick_running_since:.0f} s ago)"
    else:
        reason = "the lookup is slow"
    return (
        f"PARTIAL: recall_quick passed its {budget:g} s budget and has no results yet: {reason}. "
        "The work goes on in the background; ask again shortly."
    )


def _marks_write(fn, *, read_actions: frozenset = frozenset(), read_flag: str | None = None):
    """A tool that writes new content to this server's store: after it runs, the next read reloads the index
    (the freshness rule's own-write trigger). A call whose ``action`` is one of ``read_actions``, or whose
    ``read_flag`` argument (for example ``dry_run``) is true, writes nothing."""

    import inspect

    sig = inspect.signature(fn)

    @functools.wraps(fn)
    def run(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        finally:
            bound = sig.bind_partial(*args, **kwargs)
            bound.apply_defaults()  # an omitted action is the function's own default, not a write
            is_read = bound.arguments.get("action", "") in read_actions or (
                read_flag is not None and bool(bound.arguments.get(read_flag))
            )
            if not is_read:
                _note_own_write()

    return run


def _budgeted_quick(fn):
    """recall_quick under a call budget: past it, a labelled PARTIAL answer instead of a hang; a second call while
    one is still running gets that label at once instead of queueing behind it. A lookup that finishes after its
    caller had the label keeps its answer for the next call asking the same question (up to
    ``QUICK_LATE_MAX`` questions, each for ``RECALL_QUICK_LATE_KEEP_S``), so a question slower than the budget is answered on its second asking."""
    import asyncio
    import inspect

    owned = _on_index_thread(fn)
    signature = inspect.signature(fn)

    def _key(args, kwargs):
        # The same question asked again, whatever the caller left at its default; `fresh` asks for a new
        # lookup, so it is not part of the question.
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        return tuple(sorted((k, repr(v)) for k, v in bound.arguments.items() if k != "fresh"))

    @functools.wraps(fn)
    async def run(*args, **kwargs):
        global _quick_running_since
        budget = _quick_budget_seconds()
        key = _key(args, kwargs)
        wants_fresh = bool(signature.bind(*args, **kwargs).arguments.get("fresh", False))
        now = time.monotonic()
        keep = _quick_late_keep_seconds()
        for stale in [k for k, (_a, at, _g) in _quick_late.items() if now - at > keep]:
            del _quick_late[stale]
        late = None if wants_fresh else _quick_late.pop(key, None)
        if late is not None and late[2] != _write_generation:
            late = None  # this server wrote since that lookup began: run a new one
        if late is not None:
            return (
                f"(Answer from a lookup of this same question that finished {now - late[1]:.0f} s ago, after an "
                f"earlier call's {budget:g} s budget had passed.)\n" + late[0]
            )
        if _quick_running_since is not None:
            return _partial_label(budget)
        started = _quick_running_since = time.monotonic()
        generation = _write_generation  # read when the lookup starts: a write during it voids its answer
        caller_left = False
        task = asyncio.ensure_future(owned(*args, **kwargs))

        def _done(t) -> None:
            global _quick_running_since
            _quick_running_since = None
            took = time.monotonic() - started
            failure = None if t.cancelled() else t.exception()  # reading it also marks it retrieved
            keeps = caller_left and not t.cancelled() and failure is None and generation == _write_generation
            if took > budget or (failure is not None and caller_left):
                _record_slow_lookup(
                    took, budget, "failed" if failure is not None else ("kept" if keeps else "answered"), key,
                )
            if failure is not None and caller_left:
                # The caller already holds the PARTIAL label, so nobody else will ever see this error.
                logging.getLogger("synapt.recall").warning(
                    "recall_quick lookup took %.1f s (budget %g s) and then failed: %s", took, budget, error_trace(failure),
                )
            elif took > budget:
                logging.getLogger("synapt.recall").warning(
                    "recall_quick lookup took %.1f s (budget %g s)%s", took, budget,
                    "; its answer is kept for the next identical call" if keeps else "",
                )
            if keeps:
                _quick_late.pop(key, None)
                _quick_late[key] = (t.result(), time.monotonic(), generation)
                while len(_quick_late) > QUICK_LATE_MAX:
                    del _quick_late[next(iter(_quick_late))]  # the oldest goes first

        task.add_done_callback(_done)
        try:
            return await asyncio.wait_for(asyncio.shield(task), budget)
        except asyncio.TimeoutError:
            if task.done():
                # The budget ran out only while the lookup was still going. A finished task means this
                # TimeoutError is the lookup's own (a socket, a lock, a provider call; on Python 3.11 and later
                # asyncio.TimeoutError is the builtin), so hand its outcome to the caller as the error it is.
                return task.result()
            caller_left = True
            return _partial_label(budget)

    return run


def _trim_allocator() -> None:
    """Hand freed heap back to the OS: without it the index's share stayed resident (950 to 539
    MB, against 442 with the trim, measured on Linux)."""
    import ctypes
    import sys as _sys

    try:
        if _sys.platform.startswith("linux"):
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        elif _sys.platform == "darwin":
            libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
            libc.malloc_zone_pressure_relief(None, ctypes.c_size_t(0))
    except Exception:  # noqa: BLE001 - a trim is an optimisation, never a failure
        pass


def _release_if_idle(interval: float, now: float | None = None) -> bool:
    """Drop the cached index when no call is in flight and none started for `interval` seconds."""
    import gc
    import time as _time

    now = _time.monotonic() if now is None else now
    with _activity_lock:
        if _calls_in_flight or _cached_index is None or now < _last_activity + interval:
            return False
        # A running chunk-embedding build holds the index in memory either way, so dropping the
        # cache would free nothing and the next call would load a second whole index.
        build = getattr(_cached_index, "_embedding_build_thread", None)
        if isinstance(build, threading.Thread) and build.is_alive():
            return False
        _invalidate_cache()
    gc.collect()
    _trim_allocator()
    logging.getLogger("synapt.recall").info("Idle %.0fs: index released", interval)
    return True


def _start_idle_release(interval: float) -> threading.Thread:
    import time as _time

    def loop() -> None:
        while True:
            _time.sleep(min(interval / 4, 30.0))
            # On the index owner thread: the cached index's connections belong to it (see _index_executor).
            _index_executor().submit(_release_if_idle, interval).result()

    thread = threading.Thread(target=loop, name="synapt-idle-release", daemon=True)
    thread.start()
    return thread


def _index_missing_message(index_dir: Path, *, historical: bool = False) -> str:
    """Message for a caller-visible "no index" state.

    ``_get_index()`` (and the explicit file-existence checks a few callers
    use instead) cannot distinguish a genuinely absent index from one that
    is merely unreadable for a moment because another process holds the
    build lock -- the index files can vanish from disk mid-write during a
    concurrent ``recall_build``. Telling the caller to run setup in that
    case is wrong: setup is not the remedy, waiting is. Check the lock
    directly (cheap: one non-blocking flock attempt) so the sentence agrees
    with what the Freshness trailer already reports as reason=build_lock.
    """
    from synapt.recall.cli import (
        _acquire_build_lock,
        _build_lock_busy_message,
        _release_build_lock,
    )

    lock_fd = _acquire_build_lock(index_dir.parent, timeout=0)
    if lock_fd is None:
        holder = _build_lock_busy_message(index_dir.parent)
        detail = (
            "Cannot satisfy the date-filtered query while a build is in "
            "progress; " if historical else ""
        )
        return (
            f"Index build in progress ({holder}) at {index_dir}. {detail}"
            "The index is not missing, it is locked -- retry the query in a moment."
        )
    _release_build_lock(lock_fd)
    if historical:
        return (
            f"Historical search unavailable: no index found at {index_dir}. "
            f"Run `synapt recall setup` first. "
            f"Cannot satisfy date-filtered query without an index."
        )
    return f"No index found at {index_dir}. Run `synapt recall setup` first."


class _FreshnessLine(str):
    """The freshness label, carrying its result and the call's start so the
    footer can add call_wall when the call ends."""

    result: object
    started: float
    unfinished: str = ""


def _query_freshness_line(index_dir: Path) -> str:
    """Run the bounded caller-tail preflight and return its stable label."""
    started = time.monotonic()
    from synapt.recall.query_freshness import (
        QueryFreshnessResult,
        QueryFreshnessState,
        format_query_freshness,
        refresh_current_session,
    )

    # Read before the refresh: only a cache that matched the store just before our own write may
    # take the tail in place. A change by another writer before ours still reloads.
    from synapt.recall.query_freshness import REFRESH_PROBE

    matched = _cache_matches(index_dir)
    before = _cached_token
    held = _cached_index
    probe = {"token": lambda: _cache_token(held)} if matched else None
    global _own_refresh_in_flight
    _own_refresh_in_flight = matched
    token = REFRESH_PROBE.set(probe)
    try:
        try:
            result = refresh_current_session(index_dir, Path.cwd())
        except Exception as exc:
            result = QueryFreshnessResult(
                state=QueryFreshnessState.ERROR,
                reason=error_reason(exc),
            )
        ours = _only_our_write(before, probe)
        if result.index_changed:
            _take_tail(index_dir, ours)
        elif ours is not None:
            _rebaseline(index_dir, ours)
    finally:
        REFRESH_PROBE.reset(token)
        _own_refresh_in_flight = False
    line = _FreshnessLine(format_query_freshness(result))
    line.result = result
    line.started = started
    from synapt.recall.cli import unfinished_build_line

    line.unfinished = unfinished_build_line(index_dir)
    return line


def _only_our_write(before, probe: dict | None):  # noqa: ANN001, ANN201
    """The cache token our own refresh left, or None when another connection may have committed.

    The refresh reads its own connection's data_version, THEN the cached token, when it opens; and the
    cached token, THEN its data_version again, just before it releases the build lock. None unless the
    cached token at open still equals the one the cache matched (no commit since that check), and the
    refresh's data_version never moved (no other connection committed to its file while it ran, up to
    the last token read), and nothing in the token moved but that file's data_version (no data shard, no
    generation, and not its path or inode). Then the last token read is the new baseline: it differs only
    by our own commits.
    """
    if not probe or "open" not in probe or "after" not in probe:
        return None
    (v_open, at_open), (base, v_after) = probe["open"], probe["after"]
    if before is None or at_open != before or v_open is None or v_open != v_after or base is None:
        return None
    # Only the data_version of the token's first part (the refresh's own file) may move. Any other part (a
    # data shard), the CURRENT generation, or the first part's path or inode that moved inside the window
    # was another writer: a file replaced under the refresh does not move its connection's data_version.
    if at_open[0] != base[0] or at_open[1][1:] != base[1][1:] or at_open[1][0][:2] != base[1][0][:2]:
        return None
    return base


def _rebaseline(index_dir: Path, token) -> None:  # noqa: ANN001
    """Our own refresh committed and changed no searchable rows: the cache still stands, at a new baseline."""
    global _cached_mtime, _cached_token
    _cached_token = token
    _cached_mtime = _index_cache_stamp(index_dir)


def _take_tail(index_dir: Path, token) -> None:  # noqa: ANN001
    """After our own refresh changed the query tail: swap in the cached index with the new tail, or reload.

    The swap is one assignment of a NEW index (TranscriptIndex.with_tail), so a reader holding the
    old one keeps a whole index, and the new one starts with an empty query cache. It is built
    without embeddings, so a semantic call after it loads again.
    """
    global _cached_index, _cached_mtime, _cached_has_embeddings
    fresh = None
    if token is not None:
        try:
            fresh = TranscriptIndex.with_tail(_cached_index)
        except Exception as e:
            # The store could not be read just now, or a tail row went between two reads. The held
            # index no longer knows the rows our refresh wrote, so it is dropped and the call loads again.
            logging.getLogger("synapt.recall").warning("Tail swap failed, loading again: %s", error_reason(e, ": "))
    if fresh is None:
        _invalidate_cache()
        return
    fresh._own_write = lambda: _own_write(index_dir)
    fresh._current_session_id = _cached_index._current_session_id
    _cached_index = fresh
    _cached_has_embeddings = False
    _rebaseline(index_dir, token)


def _with_query_freshness(result: str, freshness_line: str) -> str:
    # A build that did not finish is said above the freshness line, on hits and misses alike.
    unfinished = getattr(freshness_line, "unfinished", "")
    if unfinished:
        result = f"{result}\n\n{unfinished}"
    if isinstance(freshness_line, _FreshnessLine):
        from synapt.recall.query_freshness import format_query_freshness

        freshness_line = format_query_freshness(
            freshness_line.result,
            call_wall_seconds=time.monotonic() - freshness_line.started,
        )
    return f"{result}\n\n{freshness_line}"


def _resolved_index_dir() -> Path:
    """The exact index root the MCP server has resolved for this request."""
    return _cached_dir or project_index_dir()


def _label_empty_result(result: str, index_dir: Path) -> str:
    """Attach scoped freshness to an MCP result that otherwise says nothing.

    A successful search or context read is already evidence about the specific
    content it returned. An empty result is different: without a freshness
    verdict it can be read as a claim that the requested history does not
    exist. Check the archive first and pay for live-source enumeration only
    when that cheap result is fresh.
    """
    from synapt.recall.freshness import check_index_freshness

    try:
        verdict = check_index_freshness(index_dir=index_dir)
        if not verdict.stale:
            verdict = check_index_freshness(index_dir=index_dir, deep=True)
    except Exception:
        return (
            f"{result}\n\n"
            f"Index freshness was not checked for root: {index_dir}. "
            "This does not establish that the requested history is absent."
        )

    if verdict.stale:
        behind = []
        if verdict.new_files:
            behind.append(f"{len(verdict.new_files)} file(s) not yet indexed")
        if verdict.changed_files:
            behind.append(f"{len(verdict.changed_files)} indexed file(s) grown since build")
        detail = "; ".join(behind) if behind else "the index is behind"
        status = (
            f"Index freshness: STALE ({detail}). Built "
            f"{verdict.build_timestamp or 'at an unrecorded time'}, "
            f"checked: {verdict.scanned}.\n"
            f"To index newer content: {verdict.remedy}"
        )
    else:
        status = (
            f"Index freshness: CURRENT. Built "
            f"{verdict.build_timestamp or 'at an unrecorded time'}, "
            f"checked: {verdict.scanned}."
        )
    if verdict.skipped_oversize:
        # Deliberately printed regardless of stale/current above: a
        # skipped-oversize file was examined and rejected, not merely
        # unindexed, so it belongs in neither branch above and must not be
        # silent just because everything ELSE is current.
        skipped_desc = "; ".join(
            f"{s.get('name', '?')} ({s.get('size', 0):,} bytes)"
            for s in verdict.skipped_oversize
        )
        status += (
            f"\nSkipped (oversize, not searchable): {len(verdict.skipped_oversize)} "
            f"file(s) -- {skipped_desc}. Raise SYNAPT_MAX_TRANSCRIPT_FILE_BYTES to include."
        )
    if verdict.skipped_lines:
        # Same reasoning as skipped_oversize above, one level down: a
        # skipped LINE was examined and rejected too, and stays true on the
        # next build with the same ceiling -- it belongs in neither the
        # stale nor the current branch above.
        skipped_line_desc = "; ".join(
            f"{s.get('session_id', '?')} ({s.get('size', 0):,} bytes)"
            for s in verdict.skipped_lines
        )
        status += (
            f"\nSkipped (oversize line, not searchable): {len(verdict.skipped_lines)} "
            f"line(s) -- {skipped_line_desc}. Raise SYNAPT_MAX_TRANSCRIPT_LINE_BYTES to include."
        )
    return f"{result}\n\nIndex root: {index_dir}\n{status}"


# Clean up the DB connection before Python's module teardown begins.
# Without this, __del__ runs during shutdown when sqlite3 may already
# be partially torn down, causing a non-zero exit code that Claude Code
# reports as "MCP tool failed."
atexit.register(_invalidate_cache)


# ---------------------------------------------------------------------------
# Tool implementations — usable both as MCP tools and as plain functions.
# ---------------------------------------------------------------------------


_usage_logger = logging.getLogger(__name__)


def _memory_op_tap(op: str):
    """TAP 2: one UsageEvent per public memory operation.

    ``detail`` is the FIXED public operation name, taken from the wrapped
    function, and is the same string on every call. That is a structural
    guarantee rather than a convention: there is no expression here that could
    interpolate a query, a content body, or the opaque ``session_ref``, so the
    free-text field cannot come to carry any of them by a later edit that
    "just adds a bit of context".

    Emission is in a ``finally``, so a failed operation is still metered --
    a failure consumed work, and a meter that only counts successes
    under-reports exactly when something is wrong. The construct-and-emit is
    additionally guarded: ``emit_usage_event`` already swallows sink failures,
    but building the event is the tap's own code, and the never-disrupt rule
    applies to the tap as much as to a sink.
    """

    def decorate(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            started = time.monotonic()
            try:
                return fn(*args, **kwargs)
            finally:
                try:
                    emit_usage_event(
                        UsageEvent(
                            ts=usage_now_iso(),
                            session_ref=current_session_ref(),
                            op=op,
                            detail=fn.__name__,
                            duration_ms=int((time.monotonic() - started) * 1000),
                        )
                    )
                except Exception as exc:  # pragma: no cover - defence in depth
                    _usage_logger.debug("usage tap failed to emit: %s", error_trace(exc))

        return wrapper

    return decorate


@_memory_op_tap("mem_search")
def recall_search(
    query: str,
    max_chunks: int = 5,
    max_tokens: int = 1500,
    max_sessions: int | None = None,
    after: str | None = None,
    before: str | None = None,
    half_life: float = 60.0,
    threshold_ratio: float = 0.2,
    min_score: float | None = None,
    depth: str = "full",
    include_archived: bool = False,
    include_historical: bool = False,
    context: int = 0,
    min_confidence: float = 0.0,
    top_k: int = 0,
    detect_contradictions: bool = True,
) -> str:
    """Search past coding sessions for relevant context. USE PROACTIVELY.

    Call this BEFORE starting work to check for prior decisions, bugs, or
    approaches. Returns relevant conversation chunks sorted by relevance.

    Works like grep: returns matching chunks with optional surrounding context.

    When to use (without being asked):
    - User mentions past work → search for it
    - Debugging an error → search for similar past errors
    - Making a design decision → check if it was discussed before
    - Starting a new feature → check for prior attempts or related work

    RESULT QUALITY:
        Use min_score to filter by relevance instead of fixed chunk counts.
        Results scoring below min_score × (best match score) are dropped.
        - min_score=0.2 (default): keep results ≥20% as relevant as the best match
        - min_score=0.5: stricter — only strong matches
        - min_score=0.0: return everything up to max_chunks (no quality filter)
        Combine with max_tokens to control context budget: "give me everything
        relevant, up to 2000 tokens."

    Args:
        query: Natural language query or keywords to search for.
        max_chunks: Maximum number of result chunks to return.
        max_tokens: Approximate token budget for the response.
        max_sessions: If set, only search the N most recent sessions.
        after: A day (2026-12-26) or a time (2026-12-26T14:00:00Z, or with an offset such as -06:00).
            after: from this day on, the day itself included.
            Anything else is refused and nothing is searched. Chunks are bounded by their own time; saved
            knowledge by its validity window and by the dates of the sessions it came from (a node whose newest
            session is before this date is left out). A node with no date information is kept.
        before: up to this day, the day itself not included. Days are UTC. Read as after is. A node whose oldest session
            is at or after this date is left out.
        half_life: Days for recency decay to reach ~50%. 0 disables decay.
                   Default 60: a session from 2 months ago scores ~50% of today's,
                   making work from past quarters still discoverable.
                   Passed as None to lookup() so intent classification can
                   override when the caller uses the MCP default.
        min_score: Minimum relevance threshold (0.0-1.0). Results scoring below
                   min_score × (top result score) are dropped. Default 0.2 via
                   threshold_ratio. Higher = fewer, more relevant results.
                   Lower = more results, potentially noisy. 0 = no filter.
        threshold_ratio: Deprecated — use min_score instead. Same behavior.
        depth: "full" returns knowledge + journal + transcript results.
               "summary" returns only knowledge nodes + journal entries.
               "concise" returns knowledge + cluster summaries (no raw chunks).
        context: Number of surrounding chunks to include per match (like grep -C).
                 0 = just the matching chunk. 2 = matching chunk + 2 before/after.
        min_confidence: Minimum confidence for knowledge node results (0.0-1.0).
                       Filters out low-quality extractions. 0 = no filter.
        top_k: If set >0, return only the top K results regardless of other limits.
               Like grep -m K. 0 = use max_chunks (default behavior).
        include_archived: If True, include archived clusters in concise mode results.
                          In full mode, individual chunks are always searchable regardless.
        include_historical: If True, include superseded/contradicted knowledge nodes
                            in results. When multiple versions exist in the same lineage,
                            the highest-confidence one is kept (confidence-based fallback).
        detect_contradictions: If False, skip co-retrieval contradiction
                               detection, so the search queues no pending
                               contradictions. For background searches.
    """
    try:
        after, before = read_bounds(after, before)
    except DateBoundError as exc:
        return str(exc)
    index_dir = project_index_dir()
    freshness_line = _query_freshness_line(index_dir)
    # min_score takes precedence over threshold_ratio when explicitly set
    if min_score is not None:
        threshold_ratio = min_score
    max_tokens = _cap_tokens(max_tokens)
    effective_max_chunks = top_k if top_k > 0 else max_chunks

    source_result = ""
    source_note = ""
    if max_tokens > 0 and effective_max_chunks > 0:
        from synapt.recall.source_index import (
            SourceSearchRequest,
            render_source_results,
            search_registered_sources,
        )

        source_results = search_registered_sources(
            SourceSearchRequest(
                query=query,
                limit=effective_max_chunks,
                after=with_zone(after),
                before=with_zone(before),
                include_historical=include_historical,
            )
        )
        if source_results:
            source_budget = min(500, max_tokens // 3)
            try:
                source_result = _truncate_source_to_tokens(
                    render_source_results(source_results), source_budget
                )
            except SourceCounterUnavailable as exc:
                # No guessed count: the source part is left out and says why. Its share was never taken from the
                # transcript budget below, so the transcript results are the same as a search with no source.
                source_note = f"[Note: Source results left out: {exc}]"
    index = _get_index()

    # Search the live transcript for current-session context.
    # Skip when: (a) max_tokens=0, (b) `before` is set (the current session
    # is by definition "now" and cannot satisfy a historical cutoff).
    # Fixes recall#634: before-filtered queries no longer leak current-session
    # context that postdates the requested time window.
    historical_filter = before is not None or after is not None
    from synapt.recall.live import search_live_transcript

    live_budget = min(500, max_tokens // 3)
    live_result = ""
    # The running chat counts as one session for max_sessions, the newest.
    if live_budget > 0 and not before and (max_sessions is None or max_sessions >= 1):
        live_result = search_live_transcript(
            query,
            index=index,
            max_chunks=min(3, max_chunks),
            max_tokens=live_budget,
            after=after,
        )
    # Reserve budget for indexed search.  Floor is min(500, max_tokens) so
    # indexed search always gets a meaningful allocation without exceeding the
    # caller's total budget (a bare floor of 500 would exceed max_tokens when
    # max_tokens < 500, e.g. in tests or constrained callers).
    indexed_budget = max_tokens
    if live_result:
        # Ceiling division avoids rounding to 0 for very short live results
        # (len < 4 chars), which would deduct nothing from the indexed budget
        # despite emitting output.  In practice live blocks are always >100
        # chars, but the approximation should be accurate in all cases.
        live_consumed = (len(live_result) + 3) // 4
        budget_floor = min(500, max_tokens)
        indexed_budget = max(max_tokens - live_consumed, budget_floor)

    if index is None:
        if historical_filter:
            if source_result:
                return _with_query_freshness(source_result, freshness_line)
            index_dir = project_index_dir()
            return _with_query_freshness(
                _with_source_note(_index_missing_message(index_dir, historical=True), source_note),
                freshness_line,
            )
        if live_result or source_result:
            return _with_query_freshness(
                _with_source_note(
                    "\n\n".join(part for part in (live_result, source_result) if part), source_note
                ),
                freshness_line,
            )
        index_dir = project_index_dir()
        return _with_query_freshness(
            _with_source_note(_index_missing_message(index_dir), source_note),
            freshness_line,
        )

    try:
        # Pass half_life=None when caller used the MCP default (60.0) so
        # intent classification can override it. When the user explicitly
        # sets a value, pass it through as-is to honour their choice.
        effective_hl: float | None = None if half_life == 60.0 else half_life
        # min_confidence filters knowledge nodes post-retrieval
        effective_min_confidence = min_confidence
        result = index.lookup(
            query,
            max_chunks=effective_max_chunks,
            max_tokens=indexed_budget,
            max_sessions=max_sessions,
            after=after,
            before=before,
            half_life=effective_hl,
            threshold_ratio=threshold_ratio,
            depth=depth,
            include_archived=include_archived,
            include_historical=include_historical,
            min_confidence=effective_min_confidence,
            context=context,
            detect_contradictions=detect_contradictions,
        )
        # Combine live (current session) + indexed (past sessions) results
        parts = []
        if live_result:
            parts.append(live_result)
        if result:
            parts.append(result)
        if source_result:
            parts.append(source_result)

        # Surface contradiction warnings from co-retrieval detection
        conflicts = getattr(index, "_last_conflicts", [])
        if conflicts:
            warn_lines = [f"\n⚠ Conflicting information detected ({len(conflicts)} conflict(s)):"]
            for old, new in conflicts[:3]:  # Cap at 3 to avoid noise
                warn_lines.append(
                    f"  • \"{old.get('content', '')[:80]}\" vs \"{new.get('content', '')[:80]}\""
                )
            warn_lines.append("Use recall_contradict(action='list') to review and resolve.")
            parts.append("\n".join(warn_lines))

        # Surface embedding status when search is degraded
        if index._embedding_status == "unavailable":
            parts.append(
                f"\n[Note: Search is using keyword matching only (BM25). "
                f"{index._embedding_reason}]"
            )
        build_note = getattr(index, "take_embedding_build_note", lambda: None)()
        if build_note and parts:
            parts.append(f"\n[Note: {build_note}]")

        if parts:
            return _with_query_freshness(_with_source_note("\n\n".join(parts), source_note), freshness_line)
        # Surface diagnostics explaining why search returned nothing
        diag = index._last_diagnostics
        if diag:
            # A date bound or min_confidence narrows the facts the search looked at; it gets no list and no count.
            narrowed = bool(after or before) or bool(min_confidence and min_confidence > 0)
            facts_note = "" if narrowed else _miss_facts_note(index, diag)
            msg = diag.format_message(facts_note=facts_note) if facts_note else diag.format_message()
            if index._embedding_status == "unavailable":
                msg += (
                    f"\n[Note: Embeddings unavailable — semantic search disabled. "
                    f"{index._embedding_reason}]"
                )
            if build_note:
                msg += f"\n[Note: {build_note}]"
            return _with_query_freshness(
                _with_source_note(_label_empty_result(msg, _resolved_index_dir()), source_note),
                freshness_line,
            )
        empty = "No results found." + (f"\n[Note: {build_note}]" if build_note else "")
        return _with_query_freshness(
            _with_source_note(_label_empty_result(empty, _resolved_index_dir()), source_note),
            freshness_line,
        )
    except Exception as exc:
        return _with_query_freshness(
            _with_source_note(f"Search failed: {_failure_text(exc)}", source_note), freshness_line)


@_memory_op_tap("mem_read")
def recall_quick(query: str, detect_contradictions: bool = True, fresh: bool = False) -> str:
    """Quick, low-cost memory check. Use this speculatively — when you're
    not sure if past context exists but want to check.

    Returns concise results by default, and for pending-work queries it
    switches to summary mode so recent journal ``Next steps:`` entries can
    surface. If you find something relevant, follow up with recall_search
    or recall_context for full detail.

    Cost: ~500 tokens, <100ms. Cheaper than guessing wrong. A miss on a
    store with saved facts may list them (up to 4000 characters more).
    Use BEFORE making assumptions about past work, decisions, or conventions.

    Args:
        query: Natural language query or keywords to search for.
        detect_contradictions: If False, skip co-retrieval contradiction
                               detection, so the search queues no pending
                               contradictions. For background searches.
        fresh: If True, reload the index first so the answer includes the
               newest writes. By default an index loaded in the last
               five minutes is reused (fast); ask fresh right after
               another agent saved something you need.
    """
    if fresh:
        _note_own_write()
    # The tool's contract includes the knowledge-semantic fallback (measured
    # live: a paraphrase query misses keyword-wise and only the embeddings
    # reach the saved fact). The grep-intercept hook calls the same body
    # through _recall_quick_impl with semantic_fallback=False — it runs
    # inside a 500 ms budget and must never start a model load on a miss.
    return _recall_quick_impl(
        query, semantic_fallback=True,
        detect_contradictions=detect_contradictions,
    )


def _bind_quick_no_fallback():
    """The grep-intercept hook's recall binding: the same quick body with the
    knowledge-semantic fallback OFF (it runs inside a 500 ms budget and must
    never start a model load on a keyword miss)."""
    return functools.partial(_recall_quick_impl, semantic_fallback=False)


def _recall_quick_impl(
    query: str, semantic_fallback: bool, detect_contradictions: bool = True,
) -> str:
    index_dir = project_index_dir()
    freshness_line = _query_freshness_line(index_dir)
    quick_budget = _cap_tokens(500)
    intent = classify_query_intent(query)
    # Route depth by intent:
    # - status: summary (knowledge + journal next-steps)
    # - code: full (raw transcript chunks with file associations)
    # - everything else: concise (knowledge + cluster summaries)
    if intent == "status":
        depth = "summary"
    elif intent == "code":
        depth = "full"
    else:
        depth = "concise"
    params = intent_search_params(intent)
    index = _get_index(use_embeddings=False)
    if index is None:
        index_dir = project_index_dir()
        return _with_query_freshness(
            _index_missing_message(index_dir),
            freshness_line,
        )

    try:
        result = index.lookup(
            query,
            max_chunks=5,
            max_tokens=quick_budget,
            half_life=params.get("half_life"),
            depth=depth,
            threshold_ratio=0.2,
            knowledge_boost=params.get("knowledge_boost"),
            max_knowledge=params.get("max_knowledge"),
            detect_contradictions=detect_contradictions,
        )
        if result:
            return _with_query_freshness(result, freshness_line)
        # The cheap keyword pass found nothing. recall_quick stays
        # keyword-only for its fast path, but recall_save embeds every
        # knowledge node regardless, so the store may hold knowledge
        # embeddings the keyword pass cannot reach (measured live: a
        # paraphrase query misses keyword-wise but sits next to the saved
        # fact in vector space). Retry once through an embeddings-enabled
        # index. If that also finds nothing, the miss is reported from THAT
        # index, so "semantic search was also used" reflects what ran.
        # Let go of the keyword index first when the fallback is about to
        # reload: a local reference here kept the old index alive through the
        # load, so this path held two whole indexes even after _get_index
        # dropped its own. The weak reference still tells whether the same
        # index came back, which must not be searched twice.
        keyword_index = weakref.ref(index)
        if semantic_fallback and not _cached_has_embeddings:
            index = None
        sem_index = (
            _get_index(use_embeddings=True) if semantic_fallback else None
        )
        if index is None and sem_index is None:
            return _with_query_freshness(
                _index_missing_message(project_index_dir()), freshness_line,
            )
        if sem_index is not None and sem_index is not keyword_index():
            result = sem_index.lookup(
                query,
                max_chunks=5,
                max_tokens=quick_budget,
                half_life=params.get("half_life"),
                depth=depth,
                threshold_ratio=0.2,
                knowledge_boost=params.get("knowledge_boost"),
                max_knowledge=params.get("max_knowledge"),
                detect_contradictions=detect_contradictions,
            )
            if result:
                return _with_query_freshness(result, freshness_line)
        if sem_index is not None:
            index = sem_index
        # A fresh index holds chunks and no clusters or saved knowledge, and
        # concise/summary depth cannot see a chunk that has no parent cluster.
        # Retry once at full depth (raw chunk keyword search) before saying
        # nothing matched. The fast path (semantic_fallback off: the
        # grep-intercept hook's 500 ms budget) skips the retry and says so.
        # The retry runs on `index`, the one index that is still open: loading
        # the embeddings-enabled index above closes the cached keyword index's
        # database (_get_index), so a retry on that old object raised "Cannot
        # operate on a closed database". When the semantic index was loaded the
        # retry embeds the query once more; the miss line reads the same index.
        chunks_searched = depth == "full"
        pre = index._last_diagnostics
        if (
            not chunks_searched and semantic_fallback
            and pre is not None and pre.total_chunks == 0
        ):
            chunks_searched = True  # an index with no chunks has nothing more to search
        if not chunks_searched and semantic_fallback:
            result = index.lookup(
                query,
                max_chunks=5,
                max_tokens=quick_budget,
                half_life=params.get("half_life"),
                depth="full",
                threshold_ratio=0.2,
                knowledge_boost=params.get("knowledge_boost"),
                max_knowledge=params.get("max_knowledge"),
                detect_contradictions=False,
            )
            if result:
                return _with_query_freshness(result, freshness_line)
            chunks_searched = True
        diag = index._last_diagnostics
        if diag:
            sessions = f"{diag.total_sessions} session"
            if diag.total_sessions != 1:
                sessions += "s"
            chunks = f"{diag.total_chunks} indexed chunk"
            if diag.total_chunks != 1:
                chunks += "s"
            # The hook's fast path (semantic_fallback off) never lists facts: it runs in a 500 ms budget.
            facts_note = _miss_facts_note(index, diag) if semantic_fallback else ""
            # Facts that cannot be read leave today's answer, with a line that says so.
            unreadable = f"\n{facts_note}" if facts_note == SAVED_FACTS_UNREADABLE else ""
            if facts_note and not unreadable:
                coverage = f"searched {sessions} across {chunks}"
                if diag.oldest_indexed_at:
                    coverage += f", indexed back to {diag.oldest_indexed_at}"
                return _with_query_freshness(
                    no_match_message(query, coverage, "semantic search was not used", facts_note),
                    freshness_line,
                )
            if diag.reason == "empty_index":
                return _with_query_freshness((
                    f"No indexed recall corpus available for '{query}'.\n"
                    f"The keyword check had {sessions} across {chunks}.\n"
                    "Verified absence unavailable because there was no indexed "
                    "corpus to search."
                ) + unreadable, freshness_line)
            if diag.reason == "no_matches":
                if not chunks_searched:
                    held = f"the index holds {sessions} across {chunks}"
                    if diag.oldest_indexed_at:
                        held += f", indexed back to {diag.oldest_indexed_at}"
                    return _with_query_freshness(
                        no_chunk_search_message(query, held) + unreadable, freshness_line,
                    )
                coverage = f"searched {sessions} across {chunks}"
                if diag.oldest_indexed_at:
                    coverage += f", indexed back to {diag.oldest_indexed_at}"
                semantic_note = (
                    "semantic search was also used"
                    if diag.semantic_search_used
                    else "semantic search was not used"
                )
                return _with_query_freshness(
                    no_match_message(query, coverage, semantic_note) + unreadable,
                    freshness_line,
                )
            return _with_query_freshness(diag.format_message() + unreadable, freshness_line)
        return _with_query_freshness("No results found.", freshness_line)
    except Exception as exc:
        return _with_query_freshness(f"Search failed: {_failure_text(exc)}", freshness_line)


def no_chunk_search_message(query: str, held: str) -> str:
    """The miss answer for the fast path, which checks saved knowledge and topic
    clusters only. It must not claim a keyword check of transcript chunks."""
    return (
        f"No saved knowledge or topic cluster matched '{query}'.\n"
        f"On this fast path raw transcript chunks were not searched; {held}.\n"
        "Run recall_search for a full keyword search over the transcript chunks "
        "before concluding nothing was discussed."
    )


def _miss_facts_note(index, diag) -> str:
    """saved_facts_note() for a miss of `index`, or "" when the miss was not by
    words alone: a meaning search that ran and missed has already looked past the words.
    A date range taken from the query bounds the facts too, so it gets no list either."""
    if (
        diag.reason not in ("empty_index", "no_matches")
        or diag.semantic_search_used
        or diag.date_filter_active
    ):
        return ""
    return saved_facts_note(getattr(index, "_db", None))


def no_match_message(
    query: str, coverage: str, semantic_note: str, facts_note: str = "",
) -> str:
    """The no-match answer for a saved-knowledge query, composed separately so
    it is testable without touching a store. The last line tells a fresh agent
    what makes the next search useful (cold-pass finding: 'No results found'
    gave no next step). With saved facts (``facts_note``) the answer lists them
    instead: "proceed fresh" and "save it" would send the agent past a fact it has."""
    if facts_note:
        return (
            f"No prior keyword match found for '{query}'.\n"
            f"The keyword check {coverage}; {semantic_note}.\n"
            f"{facts_note}"
        )
    return (
        f"No prior keyword match found for '{query}'.\n"
        f"The keyword check {coverage}; {semantic_note}.\n"
        "Proceeding fresh is reasonable after this keyword check.\n"
        "If you expected a saved fact here, the index may be fresh: search only "
        "sees what was saved. Persist durable facts with recall_save(content=…, "
        "category=…) — a fresh index is normal, and saving is what makes this useful."
    )


def recall_files(
    pattern: str,
    max_chunks: int = 10,
    max_tokens: int = 1500,
    after: str | None = None,
    before: str | None = None,
) -> str:
    """Find past sessions that touched a specific file.

    Searches the files_touched metadata of all indexed conversation turns.
    Supports partial path matching: 'repair.py' matches 'src/graph/repair.py'.
    Best when you need file history or design context, not as a generic
    "before editing" step.

    Args:
        pattern: File path or partial path to search for.
        max_chunks: Maximum number of result chunks to return.
        max_tokens: Approximate token budget for the response.
        after: A day (2026-12-26) or a time (2026-12-26T14:00:00Z).
            after: from this day on, the day itself included. before: up to this day, the day itself not
            included. Days are UTC.
        before: Same reading as after; anything else is refused and nothing is searched.
    """
    try:
        after, before = read_bounds(after, before)
    except DateBoundError as exc:
        return str(exc)
    max_tokens = _cap_tokens(max_tokens)
    index = _get_index()
    if index is None:
        index_dir = project_index_dir()
        return f"No index found at {index_dir}. Run `synapt recall setup` first."

    try:
        result = index.lookup_files(
            pattern,
            max_chunks=max_chunks,
            max_tokens=max_tokens,
            after=after,
            before=before,
        )
        return result if result else f"No sessions found that touched files matching '{pattern}'."
    except Exception as exc:
        return f"File search failed: {exc}"


def _code_hit_lines(result: dict) -> list[str]:
    """The symbol-hit lines of a recall_code answer (or its no-hit line)."""
    lines: list[str] = []
    if result["symbols"]:
        for hit in result["symbols"]:
            span = f"{hit['path']}:{hit['line_start']}-{hit['line_end']}"
            lines.append(
                f"  {hit['kind']} {hit['name']}  {span}  "
                f"[{hit['match_kind']} on \"{hit['matched_token']}\"]"
            )
            sig = (hit.get("signature") or "").strip()
            if sig:
                lines.append(f"      {sig}")
            for note in hit.get("annotation") or []:
                text = note.get("excerpt") if isinstance(note, dict) else str(note)
                if text:
                    lines.append(f"      why: {text}")
            if hit.get("annotation_error"):
                lines.append(f"      (annotation failed: {hit['annotation_error']})")
    else:
        lines.append("  No code symbol matched; memories only.")
    return lines


def _parser_note_lines(stack_missing: bool, missing_parsers: dict[str, str]) -> list[str]:
    """Why some or all code went unindexed, so an empty answer is never a bare no-hit line."""
    if stack_missing:
        return [
            "  (tree-sitter and its parser packages are not installed, so the code index is "
            "empty: uv tool install 'synapt[code-index]', or the extra you installed, or pip install it in a virtualenv)"
        ]
    return [f"  ({reason}; its files are not indexed)" for reason in missing_parsers.values()]


def _format_recall_code(result: dict, root: Path, db: Path, stats) -> str:
    """Render a code_search.recall_code() result as one readable block."""
    lines: list[str] = []
    fresh = (
        f"{stats.files_indexed} files re-parsed, {stats.files_skipped} unchanged, "
        f"{stats.files_pruned} pruned"
    )
    lines.append(f"Code hits for \"{result['query']}\" in {root.name} ({fresh}; index {db}):")
    lines.extend(_code_hit_lines(result))
    lines.extend(
        _parser_note_lines(
            getattr(stats, "parser_stack_missing", False),
            getattr(stats, "missing_parsers", {}),
        )
    )
    lines.append("")
    lines.append("What the team said:")
    lines.append(result["memories"])
    return "\n".join(lines)


def _recall_code_members(query: str, root: Path, members, max_symbols: int, max_chunks: int) -> str:
    """Answer a recall_code question at a gripspace root that DECLARES its members.

    Each cloned member is indexed and searched exactly as a call with
    ``repo_root=<member>`` would be, under that member's own stable tag, so a
    hit never mixes repos and the content-hash cache holds across calls. The
    hits are then ranked together with the single-repo ordering and the member
    directory is put first on each path, so every path is reachable from the root.
    """
    from synapt.recall.code_index import index_repo
    from synapt.recall.code_search import merged_hit_sort_key
    from synapt.recall.code_search import recall_code as _recall_code

    cloned = [m for m in members if m.cloned]
    not_cloned = [m for m in members if not m.cloned and not m.problem]
    unusable = [m for m in members if m.problem]
    if not cloned:
        names = ", ".join(m.rel_path for m in members)
        return (
            f"Gripspace root {root} declares members ({names}) but none of them is "
            "cloned here, so there is no code to search. Clone one, or pass repo_root."
        )

    hits: list[dict] = []
    notes: list[str] = []
    parser_missing = False
    missing_parsers: dict[str, str] = {}
    # A member's tag is its directory name, so a direct call with repo_root=<member> shares
    # its cache. Two members with one directory name would share a tag and prune each other
    # on every call, so those (and only those) are tagged by their path under the root.
    names = [m.path.name for m in cloned]
    tags = {m.rel_path: (m.path.name if names.count(m.path.name) == 1 else m.rel_path) for m in cloned}
    for m in cloned:
        tag = tags[m.rel_path]
        db = project_data_dir(m.path) / "code_index.db"
        db.parent.mkdir(parents=True, exist_ok=True)
        try:
            stats = index_repo(m.path, db, repo=tag)
        except Exception as exc:
            notes.append(f"{m.rel_path}: code index failed: {exc}")
            continue
        parser_missing = parser_missing or getattr(stats, "parser_stack_missing", False)
        missing_parsers.update(getattr(stats, "missing_parsers", {}))
        try:
            result = _recall_code(
                query,
                db_path=str(db),
                repo=tag,
                repo_root=str(m.path),
                max_symbols=max_symbols,
                max_chunks=max_chunks,
                memories=False,
                # each member's own cut must use the order the merge uses, or the symbol that
                # covers most of the question can be dropped before the merge sees it
                sort_key=merged_hit_sort_key,
            )
        except Exception as exc:
            notes.append(f"{m.rel_path}: code search failed: {exc}")
            continue
        notes.append(
            f"{m.rel_path}: {stats.files_indexed} files re-parsed, "
            f"{stats.files_skipped} unchanged, {stats.files_pruned} pruned"
        )
        for hit in result["symbols"]:
            merged = dict(hit)
            merged["path"] = f"{m.rel_path}/{hit['path']}"
            hits.append(merged)
    for m in not_cloned:
        notes.append(f"{m.rel_path}: declared in the manifest but not cloned here; not searched")
    for m in unusable:
        notes.append(f"{m.rel_path}: {m.problem}; not searched")

    hits.sort(key=merged_hit_sort_key)
    try:
        memories = recall_search(query, max_chunks=max_chunks)
    except Exception as exc:
        memories = f"Memory search failed: {_failure_text(exc)}"

    lines = [f"Code hits for \"{query}\" across the {len(cloned)} declared members of {root.name}:"]
    lines.extend(f"  ({n})" for n in notes)
    lines.extend(_code_hit_lines({"symbols": hits[:max_symbols]}))
    lines.extend(_parser_note_lines(parser_missing, missing_parsers))
    lines.append("")
    lines.append("What the team said:")
    lines.append(memories)
    return "\n".join(lines)


def recall_code(
    query: str,
    repo_root: str | None = None,
    max_symbols: int = 5,
    max_chunks: int = 3,
) -> str:
    """Find where something is defined in this repo's code AND what the team
    has said about it, in one result.

    Ask in plain words ("cold no-caller refresh", "where is the build lock
    acquired"). Returns matching symbols (kind, name, file:line span, how the
    match was made) followed by recall_search memories for the same query.
    A query with no code hit says so and returns memories only. The symbol
    index is refreshed first by content hash, so an edited file is re-parsed
    and an unchanged one costs nothing.

    Args:
        query: Plain-language question or a symbol name.
        repo_root: Repository to index and search. Defaults to the current
            working directory -- which, for an MCP server whose cwd is a
            gripspace root (every live caller on this host), IS a
            multi-repo container: the call refuses and names the member
            repos rather than silently merging them. Pass repo_root
            pointing at one specific repo instead.
        max_symbols: Maximum code symbols to return.
        max_chunks: Maximum memory chunks to return.
    """
    from synapt.recall.code_index import SKIP_DIRS, index_repo
    from synapt.recall.code_search import recall_code as _recall_code

    root = Path(repo_root).resolve() if repo_root else working_folder()
    if not root.is_dir():
        return f"Repo root not found: {root}"
    # An ambiguous root -- not itself a git repo, and containing more than
    # one member repo ANYWHERE below it -- must never be walked and
    # indexed as one undifferentiated tree. That merges every member
    # repo's symbols under one "repo" tag: any query becomes answerable
    # from any member (a synapt question answered from a client checkout,
    # or a gitgrip Rust file), and the tag itself is unstable across calls
    # whose effective root varies, which defeats the content-hash re-index
    # cache -- the same root cause underlies both symptoms. The walk below
    # mirrors index_repo's own (same SKIP_DIRS, so a repo hidden inside a
    # vendor tree never counted for indexing doesn't count for ambiguity
    # either) and stops as soon as a second member repo is found -- the
    # question is only ever "one or more than one," never a full census.
    if not (root / ".git").exists():
        # A root that DECLARES its members is searched member by member; only a
        # root that does not is refused below (members are declared, not inferred).
        from synapt.recall.gripspace_members import declared_members

        members = declared_members(root)
        if members:
            return _recall_code_members(query, root, members, max_symbols, max_chunks)
        member_repos: list[str] = []
        for dirpath, dirnames, _filenames in os.walk(root):
            dirnames[:] = [
                d for d in dirnames
                if d not in SKIP_DIRS
                and not d.startswith(".")
                and not os.path.islink(os.path.join(dirpath, d))
            ]
            for d in list(dirnames):
                if (Path(dirpath) / d / ".git").exists():
                    member_repos.append(
                        str((Path(dirpath) / d).relative_to(root))
                    )
                    dirnames.remove(d)  # a repo's own internals are never walked
                    if len(member_repos) > 1:
                        break
            if len(member_repos) > 1:
                break
        if len(member_repos) > 1:
            return (
                f"Repo root {root} is not itself a git repository and contains "
                f"member repos including ({', '.join(sorted(member_repos))}, "
                "and possibly more). "
                "Pass repo_root pointing at exactly one of them."
            )
    db = project_data_dir(root) / "code_index.db"
    db.parent.mkdir(parents=True, exist_ok=True)
    try:
        stats = index_repo(root, db, repo=root.name)
    except Exception as exc:
        return f"Code index failed at {db}: {exc}"
    try:
        result = _recall_code(
            query,
            db_path=str(db),
            repo=root.name,
            repo_root=str(root),
            max_symbols=max_symbols,
            max_chunks=max_chunks,
        )
    except Exception as exc:
        return f"Code search failed: {exc}"
    return _format_recall_code(result, root, db, stats)


def recall_sessions(
    max_sessions: int = 20,
    after: str | None = None,
    before: str | None = None,
) -> str:
    """List recent sessions with date, turn count, and first message.

    Returns a summary of the most recent sessions in the transcript index,
    useful for browsing what past sessions covered.

    Args:
        max_sessions: Maximum number of sessions to list.
        after: A day (2026-12-26) or a time (2026-12-26T14:00:00Z).
            after: from this day on, the day itself included. before: up to this day, the day itself not
            included. Days are UTC.
            A session is kept when its newest turn is not before the after bound and its oldest is before the before
            bound.
        before: Same reading as after; anything else is refused and nothing is searched.
    """
    try:
        after, before = read_bounds(after, before)
    except DateBoundError as exc:
        return str(exc)
    from synapt.recall.resume import load_resume_index
    from synapt.recall.sharding import is_sharded

    index_dir = project_index_dir()
    if (
        not (index_dir / "recall.db").exists()
        and not (index_dir / "chunks.jsonl").exists()
        and not is_sharded(index_dir)
    ):
        return f"No index found at {index_dir}. Run `synapt recall setup` first."

    index = load_resume_index(index_dir)
    try:
        sessions = index.list_sessions(
            max_sessions=max_sessions,
            after=after,
            before=before,
        )
    except Exception as exc:
        return f"Session listing failed: {exc}"
    finally:
        db = getattr(index, "_db", None)
        if db is not None:
            db.close()

    if not sessions:
        return "No sessions found."

    lines = [f"Recent sessions ({len(sessions)}):"]
    for s in sessions:
        lines.append(
            f"  {s['date']}  {s['session_id'][:8]}  "
            f"{s['turn_count']} turns  {s['files_count']} files  "
            f"[{s['source_root']}]  \"{s['first_message']}\""
        )
    return "\n".join(lines)


def recall_resume(
    session_id: str | None = None,
    turns: int = 10,
) -> str:
    """Show the tail of the most recent session so a fresh session can pick up where it stopped.

    Answers by POSITION (the last N turns), not by relevance -- which is what a
    cold "where did we leave off" needs and what search cannot give. Pairs the
    tail with the journal entry that session wrote, if any, and labels the
    index-freshness verdict so a stale view is never mistaken for a complete one.
    With no explicit session ID, the MCP caller is the server process's current
    working directory. Its newest indexed transcript wins before the shared
    store-wide fallback is considered.

    Use at session start, alongside recall_journal: the journal is what the
    previous session chose to write, this is what actually happened last. They
    diverge whenever work continued after the journal was written.

    Same surface as the `synapt resume` CLI.

    Args:
        session_id: Session to resume (prefix accepted). Default: the newest
            session rooted at the MCP server's current working directory.
        turns: Number of tail turns to show (default 10).
    """
    from synapt.recall.journal import _journal_path
    from synapt.recall.resume import (
        ResumeError,
        build_resume_view,
        caller_transcripts,
        format_resume,
        load_resume_index,
    )
    from synapt.recall.sharding import is_sharded

    index_dir = project_index_dir()
    freshness_line = _query_freshness_line(index_dir)
    if (
        not (index_dir / "recall.db").exists()
        and not (index_dir / "chunks.jsonl").exists()
        and not is_sharded(index_dir)
    ):
        return _with_query_freshness(
            _index_missing_message(index_dir),
            freshness_line,
        )

    caller_sources = caller_transcripts(Path.cwd())
    index = load_resume_index(index_dir)
    try:
        try:
            view = build_resume_view(
                index,
                session_id=session_id,
                limit=turns,
                journal_path=_journal_path(),
                caller_sources=caller_sources,
                agent_id=os.environ.get("SYNAPT_AGENT_ID"),
            )
        except ResumeError as exc:
            if not index._session_order:
                return _with_query_freshness(
                    "No sessions indexed yet. Nothing to resume.", freshness_line
                )
            return _with_query_freshness(f"Resume failed: {exc}", freshness_line)
    finally:
        db = getattr(index, "_db", None)
        if db is not None:
            db.close()

    # Freshness is attached after the view is built (same contract as the CLI):
    # it can only change what the reader is told, never what is shown. A failure
    # to compute it leaves the verdict None, rendered as NOT CHECKED, not fresh.
    try:
        import dataclasses

        from synapt.recall.freshness import check_index_freshness

        result = check_index_freshness(None, index_dir=index_dir)
        if not result.stale and not view.turns:
            result = check_index_freshness(None, index_dir=index_dir, deep=True)
        view = dataclasses.replace(view, freshness=result)
    except Exception:
        pass

    from synapt.recall.resume import what_changed_block

    block = what_changed_block(caller_sources, index_dir, None, os.environ.get("SYNAPT_AGENT_ID"))
    return _with_query_freshness(block + "\n\n" + format_resume(view), freshness_line)

_BUILD_RECEIPT_LOCK = threading.Lock()
_BUILD_ID_RE = re.compile(r"^build_[0-9a-f]{12}$")
_BUILD_SERVER_MARKER_RE = re.compile(r"^build-server-[0-9a-f]{32}\.lock$")
_BUILD_SERVER_INSTANCE_RE = re.compile(r"^[0-9a-f]{32}$")
_BUILD_RECEIPT_STATES = {"queued", "running", "completed", "failed", "interrupted"}
_BUILD_RUNNING_PHASES = {
    "starting",
    "waiting_for_lock",
    "lock_timeout",
    "stopped_before_save",
    "stopped_first_build",
    "stopped_after_save",
    "stopped_unsure_save",
    "archiving",
    "parsing",
    "indexing",
    "clustering",
    "finalizing",
}
# What a failed build's receipt says after the error's kind where its text is left out. Our own words.
BUILD_HINT = ("its text is left out, as it can hold a network address or a stored text; run `synapt recall build` "
              "in a terminal to see where it stopped")
_BUILD_SERVER_INSTANCE = uuid.uuid4().hex
_BUILD_THREADS: dict[str, threading.Thread] = {}
# Builds of this server whose last receipt write was refused: build id -> what the receipt could not say.
_BUILD_UNRECORDED: dict[str, dict] = {}
_BUILD_SERVER_MARKERS: dict[str, tuple[str, int]] = {}


def _build_receipts_dir(project: Path) -> Path:
    return project_data_dir(project) / "builds"


def _build_receipt_path(project: Path, build_id: str) -> Path:
    if not isinstance(build_id, str) or not _BUILD_ID_RE.fullmatch(build_id):
        raise ValueError("invalid build id in receipt")
    return _build_receipts_dir(project) / f"{build_id}.json"


def _write_build_receipt(project: Path, receipt: dict) -> None:
    directory = _build_receipts_dir(project)
    directory.mkdir(parents=True, exist_ok=True)
    receipt["updated_at"] = datetime.now(timezone.utc).isoformat()
    atomic_json_write(receipt, _build_receipt_path(project, receipt["build_id"]))


def _receipt_write_error(exc: Exception) -> str:
    """What may be said of a refused receipt write: the kind, and the system's own words for it (a full disk)."""
    if isinstance(exc, OSError) and exc.strerror:
        return f"{type(exc).__name__}: {exc.strerror}"
    return kind_and_line(exc, BUILD_HINT)


def _read_build_receipt(path: Path) -> dict:
    def require_timestamp(field: str) -> None:
        raw = value.get(field)
        if not isinstance(raw, str) or not raw:
            raise ValueError(f"receipt {field} is invalid")
        try:
            parsed = datetime.fromisoformat(raw)
        except ValueError as exc:
            raise ValueError(f"receipt {field} is invalid") from exc
        if parsed.tzinfo is None or parsed.utcoffset() is None:
            raise ValueError(f"receipt {field} is missing a timezone")

    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("receipt is not a JSON object")
    build_id = value.get("build_id")
    if not isinstance(build_id, str) or not _BUILD_ID_RE.fullmatch(build_id):
        raise ValueError("receipt build_id is invalid")
    if build_id != path.stem:
        raise ValueError("receipt build_id does not match its filename")
    state = value.get("state")
    if not isinstance(state, str) or state not in _BUILD_RECEIPT_STATES:
        raise ValueError("receipt state is invalid")
    phase = value.get("phase")
    if not isinstance(phase, str) or not phase:
        raise ValueError("receipt phase is invalid")
    pid = value.get("pid")
    if type(pid) is not int or pid <= 0:
        raise ValueError("receipt pid is invalid")
    instance = value.get("server_instance")
    if not isinstance(instance, str) or not _BUILD_SERVER_INSTANCE_RE.fullmatch(instance):
        raise ValueError("receipt server_instance is invalid")
    marker = value.get("server_marker")
    if not isinstance(marker, str) or not _BUILD_SERVER_MARKER_RE.fullmatch(marker):
        raise ValueError("receipt server_marker is invalid")
    if marker != f"build-server-{instance}.lock":
        raise ValueError("receipt server_marker does not match server_instance")
    if type(value.get("incremental")) is not bool:
        raise ValueError("receipt incremental flag is invalid")
    for field in ("created_at", "updated_at"):
        require_timestamp(field)
    expected_phase = {
        "queued": "queued",
        "completed": "completed",
        "failed": "failed",
        "interrupted": "interrupted",
    }.get(state)
    if expected_phase is not None and phase != expected_phase:
        raise ValueError(f"receipt phase does not match state {state}")
    if state == "running":
        if phase not in _BUILD_RUNNING_PHASES:
            raise ValueError("running receipt phase is invalid")
        require_timestamp("started_at")
    if state in {"completed", "failed", "interrupted"}:
        require_timestamp("finished_at")
    if state == "completed":
        shards = value.get("updated_shards")
        if not isinstance(shards, list) or not all(isinstance(item, str) for item in shards):
            raise ValueError("completed receipt updated_shards is invalid")
        if not isinstance(value.get("stats"), dict):
            raise ValueError("completed receipt stats is invalid")
        if not isinstance(value.get("result"), str) or not value["result"]:
            raise ValueError("completed receipt result is invalid")
    if state in {"failed", "interrupted"}:
        if not isinstance(value.get("error"), str) or not value["error"]:
            raise ValueError(f"{state} receipt error is invalid")
    if "cache_warning" in value and not isinstance(value["cache_warning"], str):
        raise ValueError("receipt cache_warning is invalid")
    # Both are optional: a receipt written before they existed reads as it always did.
    if "warnings" in value and not (
        isinstance(value["warnings"], list) and all(isinstance(item, str) for item in value["warnings"])
    ):
        raise ValueError("receipt warnings is invalid")
    if "index_saved" in value and type(value["index_saved"]) is not bool:
        raise ValueError("receipt index_saved is invalid")
    return value


def _receipt_paths_newest(directory: Path) -> list[Path]:
    return sorted(
        directory.glob("build_*.json"),
        key=lambda path: path.stat().st_mtime_ns,
        reverse=True,
    )


def _ensure_build_server_marker(project: Path) -> str:
    from synapt.recall.cli import _acquire_build_lock

    data_dir = project_data_dir(project)
    key = str(data_dir.resolve())
    existing = _BUILD_SERVER_MARKERS.get(key)
    if existing is not None:
        return existing[0]
    name = f"build-server-{_BUILD_SERVER_INSTANCE}.lock"
    fd = _acquire_build_lock(data_dir, timeout=0, name=name)
    if fd is None:
        raise RuntimeError("could not establish the build-server liveness marker")
    _BUILD_SERVER_MARKERS[key] = (name, fd)
    return name


def _build_server_marker_alive(project: Path, name: str) -> bool:
    from synapt.recall.cli import _acquire_build_lock, _release_build_lock

    if not isinstance(name, str) or not _BUILD_SERVER_MARKER_RE.fullmatch(name):
        raise ValueError("invalid build-server marker name")
    fd = _acquire_build_lock(project_data_dir(project), timeout=0, name=name)
    if fd is None:
        return True
    _release_build_lock(fd)
    return False


def _release_build_server_markers() -> None:
    from synapt.recall.cli import _release_build_lock

    while _BUILD_SERVER_MARKERS:
        _, (_, fd) = _BUILD_SERVER_MARKERS.popitem()
        _release_build_lock(fd)


atexit.register(_release_build_server_markers)


def _receipt_owner_alive(project: Path, receipt: dict) -> bool:
    pid = receipt.get("pid")
    if not _pid_alive(pid):
        return False
    if pid == os.getpid():
        if receipt.get("server_instance") != _BUILD_SERVER_INSTANCE:
            return False
        if receipt.get("state") == "queued":
            return True
        thread = _BUILD_THREADS.get(str(receipt.get("build_id") or ""))
        return thread is not None and thread.is_alive()
    marker = receipt.get("server_marker")
    if isinstance(marker, str) and marker:
        return _build_server_marker_alive(project, marker)
    return False


def _active_build_receipt(project: Path) -> dict | None:
    directory = _build_receipts_dir(project)
    if not directory.exists():
        return None
    for path in _receipt_paths_newest(directory):
        try:
            receipt = _read_build_receipt(path)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            raise RuntimeError(
                f"existing build receipt is unreadable: {path.name}: "
                f"{type(exc).__name__}: {exc}. Remove that file to allow new "
                "builds. It is a stale or corrupt receipt, never the build lock."
            ) from exc
        if receipt.get("state") not in {"queued", "running"}:
            continue
        if _receipt_owner_alive(project, receipt):
            return receipt
        _mark_receipt_unowned(receipt)
        _write_build_receipt(project, receipt)
    return None


def _mark_receipt_unowned(receipt: dict) -> None:
    """A queued or running receipt whose writer is gone. If this server saw the writer's last receipt write
    refused, it says the outcome was not recorded: the build may have finished, so neither failed nor exited."""
    receipt["state"] = "interrupted"
    receipt["phase"] = "interrupted"
    receipt["finished_at"] = datetime.now(timezone.utc).isoformat()
    unrecorded = _BUILD_UNRECORDED.get(str(receipt.get("build_id") or ""))
    if unrecorded is None:
        receipt["error"] = "build process exited before writing a terminal receipt"
        return
    receipt["error"] = (
        f"outcome not recorded: the last receipt write failed after phase {unrecorded['phase']} "
        f"({unrecorded['error']}). recall_stats shows whether the index has it. Running recall_build again is safe."
        + _unrecorded_seen(unrecorded)
    )
    if unrecorded["index_saved"]:
        receipt["index_saved"] = True


def _unrecorded_seen(unrecorded: dict) -> str:
    """What this server saw of the build's end, when its last receipt write was refused."""
    if unrecorded.get("state") == "failed":
        return f" This server saw the build end as failed: {unrecorded.get('outcome') or 'no reason kept'}."
    if unrecorded.get("state") == "completed":
        return " This server saw the build end as completed."
    return ""


def _index_file_snapshot(project: Path) -> dict[str, tuple[int, ...]]:
    index_dir = project_index_dir(project)
    paths = list(index_dir.glob("data_*.db"))
    paths.extend(index_dir / name for name in ("index.db", "recall.db"))
    snapshot = {}
    for path in paths:
        if not path.exists():
            continue
        wal = Path(f"{path}-wal")
        base_stat = path.stat()
        wal_stat = wal.stat() if wal.exists() else None
        snapshot[path.name] = (
            base_stat.st_size,
            base_stat.st_mtime_ns,
            wal_stat.st_size if wal_stat else -1,
            wal_stat.st_mtime_ns if wal_stat else -1,
        )
    return snapshot


def _run_build_job(project: Path, receipt: dict, incremental: bool) -> None:
    from synapt.recall.cli import BUILD_NOT_FINISHED, _archive_and_build

    before = _index_file_snapshot(project)

    reached = [receipt.get("phase", "queued")]

    def report(phase: str) -> None:
        reached.append(phase)
        receipt["state"] = "running"
        receipt["phase"] = phase
        if "started_at" not in receipt:
            receipt["started_at"] = datetime.now(timezone.utc).isoformat()
        # Found in review: this write raced recall_build_status's locked read
        # (and, on Windows, atomic_json_write's rename could collide with an
        # open-for-read handle and raise PermissionError) because it was the
        # only writer in this module not holding _BUILD_RECEIPT_LOCK.
        # Progress is advice and never decides the outcome: a refused write (a full disk, or that
        # Windows rename) is kept as a warning and the build goes on.
        try:
            with _BUILD_RECEIPT_LOCK:
                _write_build_receipt(project, receipt)
        except Exception as exc:
            receipt.setdefault("warnings", []).append(_after_write(
                [], [(f"progress receipt at phase {phase}", _receipt_write_error(exc))],
                "Progress is advice; the build went on.",
            ))

    def on_saved() -> None:
        # Called by the build once a new reader searches the new index, not when the save starts. Only true is ever
        # written: a build with nothing new saves nothing and has lost nothing, and a job killed before its next
        # write cannot say, so "false" would read as a loss.
        receipt["index_saved"] = True

    def closing(step: str, read, fallback):
        # A closing step after the save: an ordinary error there is a warning that names the step, not a failure.
        # Before the save it still fails the build. The stops this job raises itself are not closing steps.
        nonlocal step_error
        try:
            return read()
        except Exception as exc:
            if not receipt.get("index_saved"):
                raise
            step_error = kind_and_line(exc, BUILD_HINT)
            receipt.setdefault("warnings", []).append(_after_write(
                ["the index (a new search reads it)"], [(f"step {step}", step_error)],
                "Running recall_build again is safe.",
            ))
            return fallback

    step_error = ""
    try:
        report("starting")
        try:
            final_index = _archive_and_build(
                project, use_embeddings=True, incremental=incremental, progress=report, on_saved=on_saved,
            )
        except Exception as exc:
            # Only an ordinary error, and only once the index is live: a stop for memory, a cancel or an
            # interrupt is a BaseException and keeps the words and state it has always had.
            if not receipt.get("index_saved"):
                raise
            final_index = None
            step_error = kind_and_line(exc, BUILD_HINT)
            receipt.setdefault("warnings", []).append(_after_write(
                ["the index (a new search reads it)"], [(f"step {receipt['phase']}", step_error)],
                "Running recall_build again is safe.",
            ))
        if receipt.get("phase") == "lock_timeout":
            raise ShownRuntimeError("timed out waiting for the build lock")
        if receipt.get("phase") in BUILD_NOT_FINISHED:
            raise ShownRuntimeError(
                "the build was stopped because the computer ran short of memory. "
                + BUILD_NOT_FINISHED[receipt["phase"]]
            )
        updated_shards = closing("index snapshot", lambda: sorted(
            name for name, fingerprint in _index_file_snapshot(project).items()
            if before.get(name) != fingerprint
        ), [])
        if step_error and final_index is None:
            stats, result = {}, ""
        elif final_index and final_index.chunks:
            stats, result = closing("index stats", lambda: (final_index.stats(), "index built"), ({}, ""))
        else:
            stats, result = {"chunk_count": 0, "session_count": 0}, "no transcripts found"
        receipt["state"] = "completed"
        receipt["phase"] = "completed"
        receipt["finished_at"] = datetime.now(timezone.utc).isoformat()
        receipt["updated_shards"] = updated_shards
        receipt["stats"] = stats if isinstance(stats, dict) else {}
        receipt["result"] = (
            "index saved; a later step did not finish (see warnings)" if step_error else result
        )
        # Visible even on the "no transcripts found" branch: a
        # store whose only source content is one oversize file still needs
        # its skip on the receipt, not just a silent zero-chunk result.
        receipt["skipped_oversize"] = (
            getattr(final_index, "skipped_oversize", []) if final_index is not None else []
        )
        receipt["config_warnings"] = (
            getattr(final_index, "config_warnings", []) if final_index is not None else []
        )
        receipt["skipped_lines"] = (
            getattr(final_index, "skipped_lines", []) if final_index is not None else []
        )
    except BaseException as exc:
        receipt["state"] = "failed"
        receipt["phase"] = "failed"
        receipt["finished_at"] = datetime.now(timezone.utc).isoformat()
        # The receipt stays on disk and recall_build_status reads it out to any later session.
        receipt["error"] = kind_and_line(exc, BUILD_HINT)
    finally:
        try:
            try:
                # The cached index's connections belong to the owner thread; close them there.
                _run_on_index_thread(_invalidate_cache)
            except Exception as exc:
                receipt["cache_warning"] = f"{type(exc).__name__}: {exc}"
            finally:
                with _BUILD_RECEIPT_LOCK:
                    try:
                        _write_build_receipt(project, receipt)
                    except Exception as exc:
                        # The file keeps the last write that held; status says the outcome was not recorded.
                        _BUILD_UNRECORDED[receipt["build_id"]] = {
                            "phase": reached[-1],
                            "error": _receipt_write_error(exc),
                            "index_saved": bool(receipt.get("index_saved")),
                            "state": receipt.get("state"),
                            "outcome": receipt.get("error") if receipt.get("state") == "failed" else "",
                        }
                        logging.getLogger("synapt.recall").warning(
                            "build %s: the last receipt write failed: %s.%s", receipt["build_id"], _receipt_write_error(exc),
                            _unrecorded_seen(_BUILD_UNRECORDED[receipt["build_id"]]),
                        )
                    _BUILD_THREADS.pop(receipt["build_id"], None)
        finally:
            # The guarded terminal write normally removes the thread. Keep the
            # cleanup idempotent if writing the receipt itself raises.
            _BUILD_THREADS.pop(receipt["build_id"], None)


def recall_build(incremental: bool = True) -> str:
    """Start an index build and immediately return its durable build id.

    Use recall_build_status with that id for progress and outcome.
    """
    from synapt.recall.cli import _acquire_build_lock, _release_build_lock

    # None => resolve via SYNAPT_RECALL_ROOT / GRIPSPACE_ROOT + inference
    # (project_data_dir, _archive_and_build, and every downstream helper
    # below already handle None; only this cwd-forcing forwarding
    # suppressed the override).
    project = None
    with _BUILD_RECEIPT_LOCK:
        receipt_lock = _acquire_build_lock(
            project_data_dir(project), timeout=5, name="build-receipt.lock",
        )
        if receipt_lock is None:
            return "Build not started: timed out creating a durable build receipt."
        try:
            try:
                active = _active_build_receipt(project)
            except RuntimeError as exc:
                return f"Build not started: {exc}"
            if active is not None:
                build_id = active["build_id"]
                return (
                    f"Build already running: {build_id}. "
                    f"Check recall_build_status(build_id={build_id!r})."
                )
            build_id = f"build_{uuid.uuid4().hex[:12]}"
            now = datetime.now(timezone.utc).isoformat()
            try:
                server_marker = _ensure_build_server_marker(project)
            except RuntimeError as exc:
                return f"Build not started: {exc}"
            receipt = {
                "build_id": build_id,
                "state": "queued",
                "phase": "queued",
                "pid": os.getpid(),
                "server_instance": _BUILD_SERVER_INSTANCE,
                "server_marker": server_marker,
                "incremental": incremental,
                "created_at": now,
                "updated_at": now,
            }
            _write_build_receipt(project, receipt)
            thread = threading.Thread(
                target=_run_build_job,
                args=(project, receipt, incremental),
                name=f"recall-{build_id}",
                daemon=True,
            )
            _BUILD_THREADS[build_id] = thread
            try:
                thread.start()
            except BaseException as exc:
                _BUILD_THREADS.pop(build_id, None)
                receipt["state"] = "failed"
                receipt["phase"] = "failed"
                receipt["finished_at"] = datetime.now(timezone.utc).isoformat()
                receipt["error"] = f"worker did not start: {kind_and_line(exc, BUILD_HINT)}"
                _write_build_receipt(project, receipt)
                return f"Build not started: {build_id}: {receipt['error']}"
        finally:
            _release_build_lock(receipt_lock)
    return (
        f"Build started: {build_id}. "
        f"Check recall_build_status(build_id={build_id!r})."
    )


def recall_build_status(build_id: str = "") -> str:
    """Return the durable status receipt for one background recall build.

    Omit build_id to read the newest receipt for the current project.
    """
    # Same None-forwarding as recall_build: let SYNAPT_RECALL_ROOT /
    # GRIPSPACE_ROOT take effect instead of a pre-resolved cwd.
    project = None
    if build_id:
        if not _BUILD_ID_RE.fullmatch(build_id):
            return "Invalid build id. Expected build_<12 lowercase hex characters>."
        path = _build_receipt_path(project, build_id)
    else:
        directory = _build_receipts_dir(project)
        paths = _receipt_paths_newest(directory) if directory.exists() else []
        if not paths:
            return "No build receipts found for this project."
        path = paths[0]
    with _BUILD_RECEIPT_LOCK:
        if not path.exists():
            return f"Build receipt not found: {build_id}"
        try:
            receipt = _read_build_receipt(path)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            return f"Build receipt unreadable: {type(exc).__name__}: {exc}"
        if receipt.get("state") in {"queued", "running"} and not _receipt_owner_alive(project, receipt):
            _mark_receipt_unowned(receipt)
            try:
                _write_build_receipt(project, receipt)
            except Exception as exc:
                # The answer still stands; only its copy on disk is missing.
                receipt.setdefault("warnings", []).append(_after_write(
                    [], [("this status in the receipt file", _receipt_write_error(exc))],
                    "The file still holds the last write that held.",
                ))
    return json.dumps(receipt, indent=2, sort_keys=True)


def recall_setup(install_hooks: bool = False, no_hook: bool = False) -> str:
    """Initialize synapt recall for the current project.

    Archives transcripts, builds the search index, and adds .synapt/ to .gitignore. That is all it does by default:
    the result says what it left undone, with the command for each. Only the user's own request should set
    install_hooks, since it edits ~/.claude/settings.json outside the project; MCP registration needs the CLI
    (synapt setup --register-mcp) and is never done here.

    Args:
        install_hooks: If True, also write the three global hooks (SessionStart, SessionEnd, PreCompact) into
            ~/.claude/settings.json, each calling the absolute path of this synapt.
        no_hook: Accepted for older callers; hooks are off by default, so it changes nothing.
    """
    from synapt.recall.cli import (
        BUILD_NOT_FINISHED,
        HookSettingsError,
        _archive_and_build,
        _ensure_gitignore,
        _install_global_hooks,
        _setup_not_done_lines,
        _synapt_executable,
    )

    # Two different concerns, two different roots. .gitignore (step 1) must
    # stay tied to the ACTUAL cwd -- it belongs to the git repo standing
    # here, regardless of where the store lives. The index build (step 2)
    # is store resolution and must honor an env override the same way
    # recall_build does: forward None, never a pre-resolved cwd.
    cwd = Path.cwd().resolve()
    steps: list[str] = []

    # 1. Add .synapt/ to .gitignore, before any transcript is put there
    try:
        store = project_data_dir(None)
    except Exception as e:  # no store may lie here: the home folder, or a root that is not there
        return f"Setup failed: {e}"
    not_ignored = _ensure_gitignore(cwd, store)
    steps.append(f"NOT ignored by git: {not_ignored}"
                 if not_ignored else ".synapt/ ensured in .gitignore")
    with contextlib.suppress(Exception):
        if (stop := capture_stop()) is not None:
            steps.append(f"{stop.line()} Setup goes on: a command asked for still captures.")

    # 2. Archive transcripts + build index
    try:
        phases: list[str] = []
        final_index = _archive_and_build(None, use_embeddings=True, progress=phases.append)
    except Exception as e:
        return f"Setup failed during index build: {e}"
    finally:
        _invalidate_cache()

    if final_index and final_index.chunks:
        stats = final_index.stats()
        steps.append(
            f"Index built: {stats['chunk_count']} chunks from "
            f"{stats['session_count']} sessions"
        )
    elif phases and phases[-1] in BUILD_NOT_FINISHED:
        steps.append(f"The index build did not finish. {BUILD_NOT_FINISHED[phases[-1]]}")
    else:
        steps.append(
            "No transcripts found yet. Start a session, then run recall_setup again to index."
        )

    # 3. Install global hooks (user-level ~/.claude/settings.json), only when asked
    hooks_done = False
    if install_hooks and not no_hook:
        exe = _synapt_executable()
        if exe is None:
            steps.append("No synapt executable found on PATH, so no hook was written")
        else:
            try:
                installed = _install_global_hooks(exe)
            except HookSettingsError as exc:
                steps.append(f"Hooks NOT written: {exc.path} {exc.reason}; nothing was changed")
            else:
                hooks_done = True
                if installed:
                    steps.append(f"Installed {installed} global hook(s), each calling {exe}")
                else:
                    steps.append("Global hooks already registered")

    # Summary: same root as step 2's build -- forward None, never cwd.
    index_dir = project_index_dir(None)
    if index_dir.exists() and any(index_dir.iterdir()):
        total_size = sum(fp.stat().st_size for fp in index_dir.iterdir() if fp.is_file())
        steps.append(f"Index size: {format_size(total_size)}")

    steps.extend(_setup_not_done_lines(False, hooks_done))
    return "Setup complete.\n" + "\n".join(f"  - {s}" for s in steps)


def recall_export(
    output_path: str = "",
    exclude_transcripts: bool = False,
    exclude_channels: bool = False,
) -> str:
    """Export portable recall state to a .synapt-archive file.

    Args:
        output_path: Destination file path. Defaults to <project>.synapt-archive.
        exclude_transcripts: If True, omit archived raw transcript JSONL files.
        exclude_channels: If True, omit channel history files.
    """
    from synapt.recall.archive import export_recall_archive

    # None => resolve via SYNAPT_RECALL_ROOT / GRIPSPACE_ROOT + inference.
    # Forwarding Path.cwd() would suppress the override.
    try:
        archive_path, manifest = export_recall_archive(
            None,
            Path(output_path).expanduser() if output_path else None,
            exclude_transcripts=exclude_transcripts,
            exclude_channels=exclude_channels,
        )
    except Exception as e:
        return f"Export failed: {e}"

    return (
        f"Recall archive exported to {archive_path}\n"
        f"  - store: {manifest.get('data_dir', '?')}\n"
        f"  - chunks: {manifest.get('chunk_count', 0)}\n"
        f"  - knowledge: {manifest.get('knowledge_count', 0)}\n"
        f"  - worktrees: {manifest.get('worktree_count', 0)}"
    )


def recall_import(archive_path: str, mode: str | None = None) -> str:
    """Import portable recall state from a .synapt-archive file.

    Args:
        archive_path: Path to the exported .synapt-archive file.
        mode: Either "replace" or "merge". Needed when the store already holds data;
            ask the user which one they want. A replace keeps the earlier store beside the new one.
    """
    from synapt.recall.archive import import_notes, import_recall_archive

    try:
        summary = import_recall_archive(None, Path(archive_path), mode=mode)
    except Exception as e:
        return f"Import failed: {e}"

    return (
        f"Recall archive imported from {Path(archive_path).expanduser().resolve()}\n"
        f"  - mode: {summary.get('mode', mode)}\n"
        f"  - chunks: {summary.get('chunk_count', 0)}\n"
        f"  - knowledge: {summary.get('knowledge_count', 0)}\n"
        f"  - store: {summary.get('data_dir', '?')}"
        + "".join(f"\n  - {line}" for line in import_notes(summary))
    )


def recall_stats() -> str:
    """Get statistics about the transcript index.

    Returns chunk count, session count, date range, and index size.
    """
    from synapt.recall.sharding import is_sharded

    index_dir = project_index_dir()
    stop = None
    with contextlib.suppress(Exception):
        stop = capture_stop()

    # Check for recall.db, legacy manifest.json, or the sharded layout
    if (
        not (index_dir / "recall.db").exists()
        and not (index_dir / "manifest.json").exists()
        and not is_sharded(index_dir)
    ):
        missing = f"No index found at {index_dir}. Run `synapt recall setup` first."
        return f"{missing}\n{stop.line()}" if stop else missing

    from synapt.recall.sharded_db import ShardedRecallDB, open_for_stats

    # Counts come from the store. Loading the index for them held over 1 GB in this server until the idle release.
    db, stats = open_for_stats(index_dir)
    index = None
    if db is None:
        # An older layout, or a store that does not open read-only: load it, which migrates it or names what is wrong.
        index = _get_index()
        if index is None:
            return f"No index found at {index_dir}."
        db, stats = index._db, index.stats()

    try:
        # Load manifest from DB or legacy file
        manifest: dict = {}
        try:
            if db:
                manifest = db.load_manifest()
            elif (index_dir / "manifest.json").exists():
                with open(index_dir / "manifest.json", encoding="utf-8") as f:
                    manifest = json.load(f)
        except Exception:
            pass

        lines = [
            f"synapt v{_STARTUP_VERSION}",
            f"Chunks: {stats.get('chunk_count', 0)}",
            f"Sessions: {stats.get('session_count', 0)}",
            f"Avg chunks/session: {stats.get('avg_chunks_per_session', 0):.1f}",
        ]
        if stop is not None:
            lines.append(stop.line())
        if stats.get("date_range"):
            dr = stats["date_range"]
            lines.append(f"Date range: {dr['earliest'][:10]} to {dr['latest'][:10]}")
        lines.append(f"Unique tools: {stats.get('total_tools_used', 0)}")
        lines.append(f"Unique files: {stats.get('total_files_touched', 0)}")

        # Embedding status: ask the store, not this load's own flag. The flag says "not
        # requested" for a store with no vectors, whatever the load asked for; the chunk
        # vectors on disk are what search will actually use.
        embedded = None
        building = False
        total_chunks = stats.get("chunk_count", 0)
        waiting = ""
        if db is not None:
            try:
                embedded = db.embedded_chunk_count()
                # The chunks said since the last build are in a side table and get a vector when a build has moved
                # them into the base, so the line counts the base and names them beside it.
                if isinstance(db, ShardedRecallDB) and (side := db._index.query_tail_chunk_count()):
                    total_chunks = db.base_chunk_count()
                    waiting = f"; {side} newer ones get theirs after the next build"
            except Exception:
                embedded = None
        if embedded is not None and waiting and not total_chunks:
            lines.append(f"Embeddings: none yet{waiting}")
        elif embedded is not None and total_chunks:
            from synapt.recall.embeddings import INSTALL_MEANING, get_embedding_provider

            # Naming the provider loads no local model; it says whether search can use these embeddings.
            provider = None
            with contextlib.suppress(Exception):
                provider = get_embedding_provider()
            if embedded == 0:
                from synapt.recall.core import EMBED_CLAIM_STALE_S

                # The claim in the store says whether anyone is building, in this process or another.
                with contextlib.suppress(Exception):
                    building = db.embedding_build_claim(EMBED_CLAIM_STALE_S) is not None
                if building:
                    lines.append(f"Embeddings: building, 0 of {total_chunks} chunks{waiting}")
                elif provider is None:
                    lines.append(
                        f"Embeddings: not built (0 of {total_chunks} chunks{waiting}); search is keyword-only. "
                        f"For search by meaning, {INSTALL_MEANING}, then run `synapt recall build`."
                    )
                else:
                    lines.append(
                        f"Embeddings: not built (0 of {total_chunks} chunks{waiting}); search is keyword-only. "
                        "Run `synapt recall build` (it waits until done) to build them."
                    )
            else:
                name = f" ({type(provider).__name__})" if provider else ""
                unread = ("" if provider else
                          f". Nothing here can read them now; to search by meaning again, {INSTALL_MEANING}")
                lines.append(f"Embeddings: {embedded} of {total_chunks} chunks{name}{waiting}{unread}")
        elif stats.get("embeddings_active"):
            lines.append(f"Embeddings: active ({stats.get('embedding_provider', 'unknown')})")
        elif index is not None and index._embedding_status == "unavailable":
            lines.append(
                f"Embeddings: unavailable — using BM25 keyword search only. "
                f"{index._embedding_reason}"
            )
        else:
            lines.append("Embeddings: inactive (not requested)")

        # Knowledge nodes
        kn_count = stats.get("knowledge_count", 0)
        if kn_count > 0:
            lines.append(f"Knowledge nodes: {kn_count}")

        # Pending contradictions
        if db:
            n_pending = db.pending_contradiction_count()
            if n_pending > 0:
                lines.append(f"Pending contradictions: {n_pending}")

        # Clusters
        if db:
            n_topic = db.cluster_count(cluster_type="topic")
            n_timeline = db.cluster_count(cluster_type="timeline")
            n_archived = db.index_conn.execute(
                "SELECT COUNT(*) FROM clusters WHERE status = 'archived'"
            ).fetchone()[0]
            if n_topic > 0 or n_timeline > 0 or n_archived > 0:
                cluster_parts = []
                if n_topic > 0:
                    cluster_parts.append(f"{n_topic} topic")
                if n_timeline > 0:
                    cluster_parts.append(f"{n_timeline} timeline arcs")
                if n_archived > 0:
                    cluster_parts.append(f"{n_archived} archived")
                lines.append(f"Clusters: {', '.join(cluster_parts)}")

        # Access tracking
        if db:
            access = db.access_summary()
            if access["total_events"] > 0:
                lines.append(
                    f"Access events: {access['total_events']} "
                    f"({access['tracked_items']} items, "
                    f"{access['items_drilled_into']} drilled into)"
                )
                tiers = access.get("promotion_tiers", {})
                if tiers:
                    tier_parts = [
                        f"{count} {tier}"
                        for tier, count in sorted(tiers.items())
                        if count > 0
                    ]
                    if tier_parts:
                        lines.append(f"Promotion tiers: {', '.join(tier_parts)}")
                # Decay distribution
                decay = db.decay_distribution()
                decay_total = sum(decay.values())
                if decay_total > 0:
                    lines.append(
                        f"Decay: {decay['fresh']} fresh, {decay['warm']} warm, "
                        f"{decay['cool']} cool, {decay['cold']} cold"
                    )

        # Storage backend
        backend = stats.get("storage_backend", "memory")
        lines.append(f"Storage: {backend}")

        build_ts = manifest.get("build_timestamp", "unknown")
        if isinstance(build_ts, str):
            lines.append(f"Built: {build_ts[:19]}")

        total_size = sum(fp.stat().st_size for fp in index_dir.iterdir() if fp.is_file())
        lines.append(f"Index size: {format_size(total_size)}")

        from synapt.recall.store_damage import said_for_index

        lines += said_for_index(index_dir)
        return "\n".join(lines)
    except Exception as exc:
        return f"Stats failed: {exc}"
    finally:
        if index is None:  # opened here, not the cached index's own connection
            db.close()


# The MCP result carries the dry-run listing up to this many characters (about
# 10k tokens); the CLI prints it whole. A real journal's listing measured
# 428,688 bytes, larger than a tool result is likely to be delivered whole.
_DRY_RUN_RETURN_CAP = 40_000

# Above this many entries the tool sends nothing until the caller says confirm=true: an agent calls it
# unattended, and a merge or an update can make a whole journal new. 50 is a guess, not measured.
CONSOLIDATE_UNASKED_ENTRIES = 50


def _cap_dry_run_listing(text: str, cap: int = _DRY_RUN_RETURN_CAP) -> str:
    """Return the dry-run listing, cut at an entry boundary when over ``cap``.

    A cut ends with one line naming how many entry lines were not shown, how
    many entries appear nowhere above the cut, and where the whole listing is,
    so a cut never reads as complete.
    """
    if len(text) <= cap:
        return text
    lines = text.splitlines(keepends=True)
    kept: list[str] = []
    size = 0
    k = 0
    while k < len(lines):
        block = [lines[k]]
        if lines[k].startswith("    - #") and k + 1 < len(lines) \
                and lines[k + 1].startswith("      [source:"):
            block.append(lines[k + 1])
        if size + sum(len(b) for b in block) > cap:
            break
        kept.extend(block)
        size += sum(len(b) for b in block)
        k += len(block)
    def _ids(block_lines):
        return {ln[len("    - #"):].split(" ", 1)[0]
                for ln in block_lines if ln.startswith("    - #")}

    entry_lines = [ln for ln in lines[k:] if ln.startswith("    - #")]
    # An entry in two overlapping clusters may print above the cut and below
    # it; count only the entries that appear nowhere in the kept text.
    unseen = _ids(lines[k:]) - _ids(kept)
    return (
        "".join(kept)
        + f"{len(entry_lines)} more entry lines not shown "
        f"({len(unseen)} entries not shown above); "
        "the whole listing: synapt recall consolidate --dry-run\n"
    )


def recall_consolidate(
    dry_run: bool = False,
    force: bool = False,
    model: str = "",
    adapter_path: str = "",
    confirm: bool = False,
) -> str:
    """Consolidate session knowledge — extract durable patterns from journal entries.

    Analyzes enriched journal entries across multiple sessions to distill
    durable knowledge nodes: facts, conventions, decisions, and lessons
    that persist across sessions. Analogous to memory consolidation during sleep.

    Run this periodically (e.g., every few sessions) to build up the
    project's knowledge base. Knowledge nodes appear in search results
    and are surfaced at session start.

    Above 50 entries nothing is sent, and the answer gives the count: up to
    that many entries are read by a model, which can cost money. Ask your
    user first and tell them the count. If they say yes, call
    recall_consolidate again with confirm=true.

    Args:
        dry_run: Preview what would be consolidated without making changes.
        force: Reprocess all journal entries, ignoring last consolidation timestamp.
        model: MLX model to use (default: Ministral-3-3B-Instruct-2512-4bit).
        adapter_path: Optional LoRA adapter path for knowledge extraction.
        confirm: Send more than 50 entries. Set it only after your user said yes to the count.
    """
    try:
        from synapt.recall.consolidate import (
            consolidate, _resolve_consolidation_model, failed_groups_detail, inference_refusal_detail,
            set_aside_detail, taking_line,
        )
        kwargs: dict = {"dry_run": dry_run, "force": force}
        if not confirm:
            kwargs["most_entries"] = CONSOLIDATE_UNASKED_ENTRIES
        if model:
            kwargs["model"] = model
        if adapter_path:
            kwargs["adapter_path"] = adapter_path
        if dry_run:
            # The dry run prints its listing. Under the stdio transport that
            # stdout is the protocol stream, so capture it and return it.
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                result = consolidate(**kwargs)
            return (
                f"Dry run: {result.entries_processed} entries, "
                f"{result.clusters_found} clusters found\n"
                + _cap_dry_run_listing(buf.getvalue(), cap=_DRY_RUN_RETURN_CAP)
            )
        result = consolidate(**kwargs)
        note = f" {result.taken_note}" if result.taken_note else ""
        if result.held_back:
            return (f"{taking_line(result)} Nothing was sent: this is more than {CONSOLIDATE_UNASKED_ENTRIES} "
                    "entries, and up to that many are read by a model, which can cost money. Ask your user first "
                    f"and tell them the count ({result.entries_processed}). If they say yes, call recall_consolidate "
                    f"again with confirm=true.{note}")
        aside = f" {set_aside_detail(result)}{note}" if result.groups_set_aside else note
        if result.inference_unavailable:
            resolved = _resolve_consolidation_model(model or None)
            return f"Consolidation refused: {inference_refusal_detail(result, resolved)}{aside}"
        aside += "".join(f"\n{line}" for line in result.left_alone)
        parts = []
        if result.nodes_created:
            parts.append(f"{result.nodes_created} created")
        if result.nodes_corroborated:
            parts.append(f"{result.nodes_corroborated} corroborated")
        if result.nodes_contradicted:
            parts.append(f"{result.nodes_contradicted} contradicted")
        if result.nodes_contested:
            parts.append(f"{result.nodes_contested} contested")
        if result.nodes_deduped:
            parts.append(f"{result.nodes_deduped} deduped")
        if result.groups_failed:
            nodes = f" Knowledge nodes: {', '.join(parts)}." if parts else ""
            return f"Consolidation incomplete: {failed_groups_detail(result)}{nodes}{aside}"
        if not parts:
            return (
                f"No knowledge extracted ({result.entries_processed} entries, "
                f"{result.clusters_found} clusters){aside}"
            )
        return (
            f"Consolidated: {', '.join(parts)} "
            f"({result.entries_processed} entries, {result.clusters_found} clusters){aside}"
        )
    except Exception as exc:
        return f"Consolidation failed: {exc}"
    finally:
        _invalidate_cache()


def recall_contradict(
    action: str = "list",
    contradiction_id: int | None = None,
    resolution: str = "confirmed",
    claim: str | None = None,
    new_content: str | None = None,
    old_node_id: str | None = None,
    reason: str | None = None,
    limit: int = 5,
    order: str = "oldest",
    successor_node_id: str | None = None,
) -> str:
    """Manage pending knowledge contradictions.

    When the system detects that a new observation contradicts an existing
    knowledge node, it queues a pending contradiction for user review.
    Use this tool to list, confirm, dismiss, or flag new contradictions.

    Args:
        action: "list" (show pending), "resolve" (confirm/dismiss one),
                "flag" (report a new contradiction),
                "forget" (archive a knowledge node — removes from search),
                "correct" (supersede a knowledge node with updated content).
        contradiction_id: ID of the contradiction to resolve (required for "resolve").
        resolution: "confirmed" (supersede old node) or "dismissed" (keep old node) for
                    ordinary contradictions. For a CONTESTED pair (Fix B, internal design
                    spec, section 10.4 --
                    both nodes already exist, both marked "contested"), use "candidate_wins"
                    (candidate promoted, existing superseded), "existing_wins" (existing
                    restored, candidate retired), or "false_positive" (both restored to
                    active, nothing superseded -- the judge's conflict flag was wrong).
        claim: Free-text description of conflicting information (for "flag" and
               "correct"; one of claim or new_content is required for both).
               For "flag", the system searches for matching knowledge nodes with it.
        new_content: The correct/updated information (for "flag" and "correct").
                     If omitted, *claim* is used as both the description and the new content.
        old_node_id: Knowledge node ID: required for "forget" and "correct"; optional
                     for "flag", where the claim contradicts it and, if omitted, the
                     system searches for matching nodes. For "resolve" with
                     "confirmed", the fact that stands now in place of an old fact
                     replaced since the entry was queued: it is taken only when it is
                     that line's active end, and the confirm then supersedes it.
        reason: Why this is a contradiction (for "flag"), or why the node is
                corrected (for "correct"; default "Manual correction").
        limit: Rows to show for "list" (default 5); 0 shows all. A footer names
               shown, pending and withheld when rows are cut.
        order: "oldest" (default) or "newest" for "list", by detected_at then id.
        successor_node_id: For "correct" only: an EXISTING active knowledge node that
                           supersedes old_node_id. No node is minted; the old node is
                           marked contradicted with superseded_by set to it. Give it
                           instead of claim/new_content, not with them.
    """
    if successor_node_id and action != "correct":
        return (
            f"Error: successor_node_id is taken by 'correct' only, not '{action}'. Use "
            "recall_contradict(action='correct', old_node_id=..., successor_node_id=...)."
        )

    index = _get_index()
    if index is None or not index._db:
        return "No index found. Run `synapt recall setup` first."

    from synapt.recall.scrub import scrub_to_save

    (claim, new_content, reason), taken_out = scrub_to_save(claim, new_content, reason)
    taken_out = f" {taken_out}" if taken_out else ""
    try:
        if action == "flag":
            return _handle_flag(
                index, claim=claim, new_content=new_content,
                old_node_id=old_node_id, reason=reason,
            ) + taken_out

        if action == "list":
            if order not in ("oldest", "newest"):
                return f"Error: order must be 'oldest' or 'newest', got '{order}'."
            if limit < 0:
                return f"Error: limit must be >= 0, got {limit}."
            pending = index._db.list_pending_contradictions()
            if not pending:
                return "No pending contradictions."
            total = len(pending)
            pending = sorted(
                pending,
                key=lambda c: (c["detected_at"] or "", c["id"]),
                reverse=(order == "newest"),
            )
            if limit:
                pending = pending[:limit]

            def _one_line(text: str) -> str:
                return " ".join(str(text).split())
            # Build lookup dict once (not per-iteration)
            old_ids = {c["old_node_id"] for c in pending if c["old_node_id"]}
            in_file = _facts_in_file() if any(_has_old_fact(c) for c in pending) else {}
            node_lookup = {
                nid: index._db.get_knowledge_node(nid)
                for nid in old_ids
            }
            lines = [f"Pending contradictions ({total}):"]
            for c in pending:
                old_node = node_lookup.get(c["old_node_id"]) if c["old_node_id"] else None
                old_content = old_node["content"] if old_node else ""
                gone = _queued_old_gone(index._db, c, in_file)
                if gone:
                    old_content = gone
                lines.append(
                    f"\n  #{c['id']} ({c['detected_by']}, {c['detected_at'][:10]})"
                )
                if c.get("claim_text"):
                    lines.append(f"    Claim: {c['claim_text']}")
                if old_content:
                    lines.append(f"    Old: {_one_line(old_content)}")
                elif not c["old_node_id"]:
                    lines.append("    Old: (no matching node — free-text claim)")
                lines.append(f"    New: {_one_line(c['new_content'])}")
                if c["reason"]:
                    lines.append(f"    Reason: {c['reason']}")
            if len(pending) < total:
                lines.append(
                    f"\n{len(pending)} of {total} shown, "
                    f"{total - len(pending)} withheld (limit=0 lists all)"
                )
            return "\n".join(lines)

        if action == "resolve":
            if contradiction_id is None:
                return "Error: contradiction_id is required for 'resolve' action."

            # Fetch BEFORE resolving (Fix B, internal design spec, section 10.4):
            # contest-row detection (new_node_id
            # set) determines how *resolution* maps onto the underlying confirmed/dismissed
            # vocabulary, and that mapping must be known before resolve_contradiction runs.
            # Filtering by status='pending' here is correct (unlike the single post-resolve
            # fetch this replaces, which deliberately read without a status filter because it
            # ran AFTER the row had already flipped away from 'pending').
            pending_row = index._db.index_conn.execute(
                "SELECT * FROM pending_contradictions WHERE id = ? AND status = 'pending'",
                (contradiction_id,),
            ).fetchone()
            if pending_row is None:
                return f"Contradiction #{contradiction_id} not found or already resolved."
            # A client may fill a left-out field with "": that is no id, as in a
            # dismiss. Only the empty text; any other spelling is a wrong id.
            if old_node_id == "":
                old_node_id = None
            is_contest = (
                "new_node_id" in pending_row.keys() and bool(pending_row["new_node_id"])
            )
            if old_node_id and (is_contest or resolution != "confirmed" or not pending_row["old_node_id"]):
                return (
                    f"Error: old_node_id is taken by resolve only to confirm an entry whose old "
                    f"fact was replaced meanwhile. Contradiction #{contradiction_id} stays pending; "
                    "nothing changed."
                )

            if is_contest:
                if resolution not in ("candidate_wins", "existing_wins", "false_positive"):
                    return (
                        f"Error: contradiction #{contradiction_id} is a contested pair -- "
                        "resolution must be 'candidate_wins', 'existing_wins', or "
                        f"'false_positive' (got {resolution!r})."
                    )
                # recall#905 (0.17.0 blocker, Opus 2026-07-22, Part 2 -- CO-PRIMARY, not
                # merely defense-in-depth): the node-level mutation must succeed BEFORE the
                # pending row is marked resolved, never after. The dogfood-found bug: a
                # freshly-created contest's candidate node genuinely doesn't exist in SQLite
                # until some sync has run (Part 1 closes that gap at the source), so
                # _apply_contest_resolution's db.get_knowledge_node silently returned None
                # and no-opped -- but the OLD ordering here marked the row resolved first
                # regardless, so the false no-op still reported "resolved". A resolution that
                # cannot complete must FAIL LOUD, never report success, and must leave the
                # pending row genuinely retryable (still 'pending'), not silently discarded.
                try:
                    applied = _apply_contest_resolution(
                        index._db,
                        old_node_id=pending_row["old_node_id"],
                        new_node_id=pending_row["new_node_id"],
                        resolution=resolution,
                    )
                except _IndexBehind as exc:
                    return (
                        f"Contradiction #{contradiction_id} answered ({resolution}) in "
                        f"knowledge.jsonl, but the index could not be written ({exc}), so "
                        "search can still show the old state until the next sync. The queue "
                        f"still lists #{contradiction_id} as pending; answer it again to finish."
                    )
                if not applied:
                    return (
                        f"Error: contradiction #{contradiction_id} could not be resolved -- "
                        "the candidate or existing node was not found (not yet synced to "
                        "the query index, or deleted). The pending review is UNCHANGED; "
                        "retry once the node is available."
                    )
                # candidate_wins/existing_wins both "decide" (confirmed); false_positive
                # decides nothing (dismissed) -- the shared pending_contradictions.status
                # column and every other caller of resolve_contradiction/
                # list_pending_contradictions/pending_contradiction_count stay untouched.
                underlying_status = (
                    "dismissed" if resolution == "false_positive" else "confirmed"
                )
                ok = index._db.resolve_contradiction(contradiction_id, underlying_status)
                if not ok:
                    return f"Contradiction #{contradiction_id} not found or already resolved."
                if resolution == "candidate_wins":
                    return (
                        f"Contradiction #{contradiction_id} resolved: candidate wins, "
                        "existing node superseded."
                    )
                if resolution == "existing_wins":
                    return (
                        f"Contradiction #{contradiction_id} resolved: existing node wins, "
                        "candidate retired."
                    )
                return (
                    f"Contradiction #{contradiction_id} resolved: false positive, both "
                    "nodes restored to active."
                )

            if resolution == "confirmed":
                # A row queued before flag checked the length must not be
                # marked confirmed when the node it becomes would be refused.
                from synapt.recall.knowledge import check_content_length

                try:
                    check_content_length(pending_row["new_content"])
                except ValueError as exc:
                    return f"Error: {exc} Contradiction #{contradiction_id} stays pending."

            written = _written_fact(index._db, pending_row)
            if resolution == "confirmed" and written in ("retracted", "archived"):
                keep = "to keep the old fact" if pending_row["old_node_id"] else "to close it"
                return (
                    f"Contradiction #{contradiction_id} was not confirmed: its new fact was "
                    f"{written} after a confirm stopped. Dismiss it {keep}. Nothing changed."
                )

            if resolution != "confirmed":
                # A confirm that stopped after its write leaves the entry pending
                # with the new fact already standing; "dismissed, old node
                # retained" would then be false, so look for the fact first.
                # A fact taken back since is gone again, so the dismiss goes through.
                if written == "written":
                    return (
                        f"Contradiction #{contradiction_id} was not dismissed: its change is "
                        "already written. Confirm it again to finish, then use correct or "
                        "retract to undo it. Nothing changed."
                    )
                ok = index._db.resolve_contradiction(contradiction_id, resolution)
                if not ok:
                    return f"Contradiction #{contradiction_id} not found or already resolved."
                if not pending_row["old_node_id"]:
                    return f"Contradiction #{contradiction_id} dismissed — no fact changed."
                state, end, _, _ = _queued_old_fact(index._db, pending_row)
                if state == "active":
                    return f"Contradiction #{contradiction_id} dismissed — old node retained."
                return (
                    f"Contradiction #{contradiction_id} dismissed — no fact changed; its old fact "
                    f"'{pending_row['old_node_id']}' {_queued_state_words(state, end)}."
                )

            # The new fact is written BEFORE the entry is marked confirmed, so a
            # stop between them leaves the entry pending and the person can
            # confirm again. Its id comes from the entry, so confirming again (or
            # two calls at once) finds the fact already there and writes no second one.
            new_id = _contradiction_node_id(pending_row)
            target = pending_row["old_node_id"]
            if target:
                # The old fact may have been corrected, taken back or contested
                # since the entry was queued; superseding it then would leave a
                # second current fact or bring a taken-back one back.
                refusal, target = _confirm_refusal(index._db, pending_row, old_node_id)
                if refusal == "stands":
                    ok = index._db.resolve_contradiction(contradiction_id, resolution)
                    if not ok:
                        return f"Contradiction #{contradiction_id} not found or already resolved."
                    return (
                        f"Contradiction #{contradiction_id} confirmed — nothing written: the fact "
                        f"that stands now, {target}, already says it."
                    )
                if refusal:
                    return refusal
            try:
                if target:
                    applied = _apply_supersession(
                        index._db,
                        old_node_id=target,
                        new_content=pending_row["new_content"],
                        category=pending_row["category"],
                        reason=pending_row["reason"],
                        source_sessions=json.loads(pending_row["source_sessions"]),
                        # BLOCKER 2 fix (Sentinel, 2026-07-15): carry the candidate bounds queued
                        # with this contradiction through to the materialized replacement — the
                        # queue payload only matters if confirm actually reads it.
                        valid_from=pending_row["valid_from"],
                        valid_until=pending_row["valid_until"],
                        new_id=new_id,
                    )
                    if not applied:
                        # Only ids and states: a model reads any words of the
                        # facts as the change having been made.
                        return (
                            f"Nothing was changed. Contradiction #{contradiction_id} is NOT "
                            f"confirmed and stays pending: its old fact "
                            f"'{pending_row['old_node_id']}' is in neither knowledge.jsonl nor "
                            "the index. Dismiss it to close it."
                        )
                else:
                    # Free-text claim confirmed — create a new knowledge node
                    _create_knowledge_from_claim(index._db, pending_row, new_id)
            except _IndexBehind as exc:
                behind = (
                    "search can still show the old fact"
                    if pending_row["old_node_id"]
                    else "search may not find the new fact"
                )
                return (
                    f"Contradiction #{contradiction_id} confirmed in knowledge.jsonl, but the "
                    f"index could not be written ({exc}), so {behind} "
                    f"until the next sync. The queue still lists #{contradiction_id} as pending; "
                    "confirm it again to finish."
                )
            ok = index._db.resolve_contradiction(contradiction_id, resolution)
            if not ok:
                return f"Contradiction #{contradiction_id} not found or already resolved."
            if target and target != pending_row["old_node_id"]:
                return (
                    f"Contradiction #{contradiction_id} confirmed — {target}, the fact that stood "
                    "in its old fact's place, superseded."
                )
            if target:
                return f"Contradiction #{contradiction_id} confirmed — old node superseded."
            if pending_row["old_node_id"]:
                # Only a confirm that stopped after it wrote comes here with an old fact.
                state, end, _, _ = _queued_old_fact(index._db, pending_row)
                return (
                    f"Contradiction #{contradiction_id} confirmed — its fact {new_id} was already "
                    f"written by a confirm that stopped, and nothing stood for it to replace: its "
                    f"old fact '{pending_row['old_node_id']}' {_queued_state_words(state, end)}. "
                    "The entry is settled."
                )
            return f"Contradiction #{contradiction_id} confirmed — new knowledge node created from claim."

        if action == "forget":
            if not old_node_id:
                return "Error: old_node_id is required for 'forget'. Provide the knowledge node ID to archive."
            node = index._db.get_knowledge_node(old_node_id)
            if not node:
                return f"Knowledge node '{old_node_id}' not found."
            from synapt.recall.knowledge import _knowledge_path
            _mark_in_file(node, {"status": "archived"}, _knowledge_path())
            # Same status in the knowledge DB (index.db when sharded, recall.db when monolithic):
            # search and quick read it there, so a jsonl-only archive left the node still being served.
            index._db.upsert_knowledge_node({**node, "status": "archived"})
            # No words of the fact: the person has taken them back, and this answer
            # stands in the session transcript that recall archives and searches.
            return (
                f"Forgotten: node '{old_node_id}' archived."
                f"{_still_hidden_note(old_node_id, _knowledge_path(), 'archived')}"
            )

        if action == "correct":
            if not old_node_id:
                return "Error: old_node_id is required for 'correct'. Provide the knowledge node ID to update."
            if successor_node_id:
                # Every refusal runs before any write, so a refused call leaves
                # the old node exactly as it was.
                if claim or new_content:
                    return "Error: give successor_node_id OR claim/new_content for 'correct', not both."
                node = index._db.get_knowledge_node(old_node_id)
                if not node:
                    return f"Knowledge node '{old_node_id}' not found."
                # Repointing an already-superseded node orphans its first successor.
                refusal, _ = _correct_refusal(index._db, node, successor_id=successor_node_id)
                if refusal:
                    return refusal
                if successor_node_id == old_node_id:
                    return f"Error: a node cannot supersede itself ('{old_node_id}')."
                successor = index._db.get_knowledge_node(successor_node_id)
                if not successor:
                    return f"Error: successor node '{successor_node_id}' not found."
                if successor.get("status", "active") != "active":
                    return (
                        f"Error: successor node '{successor_node_id}' is "
                        f"{successor.get('status')}; name an active node."
                    )
                # NEITHER lineage_id moves: both nodes may already carry a
                # lineage, and superseded_by is the edge a walk follows. The
                # successor itself is not touched.
                _mark_superseded(
                    index._db,
                    node,
                    successor_id=successor_node_id,
                    lineage_id=None,
                    reason=reason or "Manual correction",
                    now=datetime.now(timezone.utc).isoformat(),
                )
                return f"Corrected: '{old_node_id}' superseded by existing node '{successor_node_id}'.{taken_out}"
            if not claim and not new_content:
                return "Error: claim or new_content is required for 'correct'. Provide the corrected information."
            node = index._db.get_knowledge_node(old_node_id)
            if not node:
                return f"Knowledge node '{old_node_id}' not found."
            corrected = new_content or claim
            refusal, standing = _correct_refusal(index._db, node, new_content=corrected)
            if refusal:
                return refusal
            _apply_supersession(
                index._db,
                old_node_id=old_node_id,
                new_content=corrected,
                category=node.get("category", "general"),
                reason=reason or "Manual correction",
                source_sessions=[],
                new_id=standing,
            )
            return f"Corrected: '{old_node_id}' superseded with: {corrected[:100]}{taken_out}"

        return f"Unknown action: {action}. Use 'list', 'resolve', 'flag', 'forget', or 'correct'."
    except _IndexBehind as exc:
        return (
            f"Corrected in knowledge.jsonl, but the index could not be written ({exc}), "
            f"so search can still show the old fact until the next sync.{taken_out}"
        )
    except Exception as exc:
        return f"Contradiction management failed: {exc}"
    finally:
        _invalidate_cache()


def _handle_flag(
    index,
    claim: str | None,
    new_content: str | None,
    old_node_id: str | None,
    reason: str | None,
) -> str:
    """Handle the 'flag' action for recall_contradict.

    Accepts a free-text claim and optionally searches for matching knowledge
    nodes.  If *old_node_id* is provided, uses it directly.  Otherwise,
    searches the knowledge FTS index for candidates.
    """
    if not claim and not new_content:
        return "Error: 'claim' or 'new_content' is required for 'flag' action."

    effective_claim = claim or ""
    effective_content = new_content or claim or ""
    effective_reason = reason or ""

    # A confirmed flag becomes a node, so it is held to the node limit before
    # anything is queued.
    from synapt.recall.knowledge import check_content_length

    try:
        check_content_length(effective_content)
    except ValueError as exc:
        return f"Error: {exc}"

    # If a specific node ID was provided, use it directly
    if old_node_id:
        node = index._db.get_knowledge_node(old_node_id)
        if not node:
            return f"Error: knowledge node '{old_node_id}' not found."
        cid = index._db.add_pending_contradiction(
            old_node_id=old_node_id,
            new_content=effective_content,
            reason=effective_reason,
            detected_by="manual",
            claim_text=effective_claim or None,
        )
        return (
            f"Contradiction #{cid} flagged against node '{old_node_id}': "
            f"\"{node['content'][:80]}\" → \"{effective_content[:80]}\". "
            f"Use recall_contradict(action='resolve', contradiction_id={cid}) to confirm or dismiss."
        )

    # Search for matching knowledge nodes via FTS
    search_text = effective_claim or effective_content
    try:
        # The claim is flagged against the first match, so a match by the end of a sentence alone is not enough
        fts_results = index._db.knowledge_fts_search(search_text, limit=3, sentence_ends=False)
        if fts_results:
            rowids = [r[0] for r in fts_results]
            node_map = index._db.knowledge_by_rowid(rowids)
            matches = [node_map[rid] for rid in rowids if rid in node_map]
        else:
            matches = []
    except Exception:
        matches = []

    if matches:
        # Flag against the best match, mention alternatives
        best = matches[0]
        cid = index._db.add_pending_contradiction(
            old_node_id=best["id"],
            new_content=effective_content,
            reason=effective_reason,
            detected_by="manual",
            claim_text=effective_claim or None,
        )
        lines = [
            f"Contradiction #{cid} flagged against best-matching node '{best['id']}':",
            f"  Old: \"{best['content'][:100]}\"",
            f"  New: \"{effective_content[:100]}\"",
        ]
        if len(matches) > 1:
            lines.append(f"  Other candidates: {', '.join(m['id'] for m in matches[1:])}")
        lines.append(
            f"Use recall_contradict(action='resolve', contradiction_id={cid}) to confirm or dismiss."
        )
        return "\n".join(lines)

    # No matching knowledge nodes — search transcript chunks for context
    # so the agent can see what was discussed and extract properly.
    cid = index._db.add_pending_contradiction(
        old_node_id=None,
        new_content=effective_content,
        reason=effective_reason,
        detected_by="manual",
        claim_text=effective_claim or None,
    )
    lines = [
        f"Contradiction #{cid} flagged as free-text claim (no matching knowledge node found).",
        f"  Claim: \"{effective_content[:100]}\"",
        f"  When confirmed, a new knowledge node will be created.",
    ]

    # Search transcripts for relevant context to help the agent extract
    try:
        transcript_results = index.lookup(
            search_text,
            max_chunks=3,
            max_tokens=500,
            depth="concise",
        )
        if transcript_results:
            lines.append("")
            lines.append("Related transcript context (for extraction):")
            lines.append(transcript_results)
    except Exception:
        pass  # Transcript search is best-effort

    lines.append(
        f"\nUse recall_contradict(action='resolve', contradiction_id={cid}) to confirm or dismiss."
    )
    return "\n".join(lines)


def _contradiction_node_id(pending_row) -> str:
    """The id of the fact a queue entry becomes: the same for every confirm of that entry."""
    basis = f"contradiction:{pending_row['id']}:{pending_row['detected_at']}:{pending_row['new_content']}"
    return hashlib.sha256(basis.encode("utf-8")).hexdigest()[:12]


def _written_fact(db, pending_row) -> str | None:
    """What a stopped confirm left of this entry's fact: None, "written", "retracted" or "archived".

    "retracted" and "archived" are a fact taken back since, while the old fact is
    not yet marked superseded by it in either store; the entry can then still keep
    the old fact.
    """
    from synapt.recall.knowledge import _knowledge_path, read_nodes

    written_id = _contradiction_node_id(pending_row)
    in_file = {n.id: n.to_dict() for n in read_nodes(_knowledge_path())}
    held = [r for r in (db.get_knowledge_node(written_id), in_file.get(written_id)) if r]
    if not held:
        return None
    status = _least_standing(held).get("status", "active")
    if status not in ("retracted", "archived"):
        return "written"
    old_id = pending_row["old_node_id"]
    if old_id and any(
        r and r.get("superseded_by") == written_id
        for r in (db.get_knowledge_node(old_id), in_file.get(old_id))
    ):
        return "written"
    return status


def _create_knowledge_from_claim(db, pending_row, node_id: str | None = None) -> None:
    """Create a new knowledge node from a confirmed free-text claim.

    FILE FIRST, then the index, as `_apply_supersession` does: the fact once
    lived in the index only, so losing the index and building it again lost
    a fact the person had confirmed. A refused index raises `_IndexBehind`.
    """
    from synapt.recall.knowledge import KnowledgeNode, _knowledge_path, append_node, read_nodes

    kn_path = _knowledge_path()
    in_file = None
    if node_id:
        in_file = next((n for n in read_nodes(kn_path) if n.id == node_id), None)
    if in_file is None:
        content = pending_row["new_content"]
        category = pending_row["category"] or "workflow"
        node = KnowledgeNode.create(content, category, node_id=node_id)
        append_node(node, kn_path)
    else:
        node = in_file
    if node_id and db.get_knowledge_node(node_id) is not None:
        return
    try:
        db.upsert_knowledge_node(node.__dict__)
    except sqlite3.Error as exc:
        raise _IndexBehind(exc) from exc


def _apply_supersession(
    db,
    old_node_id: str,
    new_content: str,
    category: str,
    reason: str,
    source_sessions: list[str],
    valid_from: str | None = None,
    valid_until: str | None = None,
    new_id: str | None = None,
) -> bool:
    """Execute a confirmed supersession: mark old node, create replacement.

    *new_id* names the replacement for a caller that may run again (a queue
    entry confirmed twice); a write that is already done is not made twice.

    The old node is taken from the index, else from knowledge.jsonl: consolidate
    queues a contradiction against a fact in the file and copies the file into
    the index only at its end. Returns False, having written nothing, when
    neither store holds it.

    *valid_from*/*valid_until* are the queued contradiction's candidate bounds (BLOCKER 2 fix,
    Sentinel 2026-07-15) — the candidate's bound is preferred over the confirm-time ``now()``
    default, mirroring consolidate.py's create/legacy-contradict preference. Without this, a
    bound that survived all the way to the queue was still lost at the final materialization
    step — the exact "fruit-to-the-dict is not fruit-to-the-database" failure mode.

    Both are re-validated HERE (adversarial verification finding, 2026-07-15) — every other
    bound-consuming site in this feature validates via ``_validate_iso_date`` before a dict
    update or DB write; this was the one that didn't, so a non-string shape reaching this
    function directly (today unreachable via the live MCP surface — every current caller
    validates upstream — but a real landmine for any future caller that doesn't) would raise
    ``sqlite3.ProgrammingError`` on the SECOND of two non-atomic upserts, leaving the old node
    marked contradicted with ``superseded_by`` pointing at a replacement that was never created,
    permanently (the confirm status flip already committed, so there is no retry path).
    """
    from synapt.recall.knowledge import check_content_length

    # The replacement is stored whole, so it is held to the same limit as a
    # save, and the check runs before the old node is touched.
    check_content_length(new_content)
    from synapt.recall.consolidate import _validate_iso_date
    valid_from = _validate_iso_date(valid_from)
    valid_until = _validate_iso_date(valid_until)
    now = datetime.now(timezone.utc).isoformat()

    from synapt.recall.knowledge import (
        KnowledgeNode,
        _knowledge_path,
        append_node,
        read_nodes,
    )

    kn_path = _knowledge_path()
    old_node = db.get_knowledge_node(old_node_id)
    indexed = old_node is not None
    if old_node is None:
        # A fact in the file alone was passed over here, and the caller closed
        # the queue entry with the approved words written nowhere.
        in_file = next((n for n in read_nodes(kn_path) if n.id == old_node_id), None)
        if in_file is None:
            return False
        old_node = in_file.to_dict()

    lineage_id = old_node.get("lineage_id", "") or old_node["id"]
    old_version = old_node.get("version", 1)

    # Mark old node as contradicted — also backfill lineage_id if bootstrapping.
    #
    # DUAL-WRITE, ONE DICT (the dual-store resurrection class, tracked
    # privately). This used to write SQLite only, and
    # knowledge.jsonl is the store the next `_sync_knowledge_to_db` treats as
    # authoritative, so the ordinary background sync read the node's still-active
    # jsonl record and reverted the supersession — for every node superseded.
    # Same class and same seam as the retract branch (recall PR #1215) and the
    # contest path: one update dict applied to both stores, so they cannot drift.
    #
    # The transition also BUMPS THE NODE'S OWN `version`, which is what makes the
    # change survive dedup by construction rather than by append position: the
    # contradicted record is a strictly newer version of this node id, so no
    # ordering question arises even if the records are ever read out of order.
    if new_id is None and old_node.get("status", "active") == "active":
        # A correction stopped before the old fact was marked left its new fact
        # standing; the same words in the same line are that fact, not a new one.
        new_id = next(
            (n.id for n in read_nodes(kn_path)
             if n.status == "active" and n.content == new_content
             and n.lineage_id == lineage_id and n.id != old_node_id),
            None,
        )
    new_id = new_id or uuid.uuid4().hex[:12]

    # Create replacement node
    new_node = {
        "id": new_id,
        "content": new_content,
        "category": category or old_node.get("category", "workflow"),
        "confidence": old_node.get("confidence", 0.5),
        "source_sessions": source_sessions or old_node.get("source_sessions", []),
        "created_at": now,
        "updated_at": now,
        "status": "active",
        "superseded_by": "",
        "contradiction_note": "",
        "tags": old_node.get("tags", []),
        "valid_from": valid_from or now,
        "valid_until": valid_until,
        "version": old_version + 1,
        "lineage_id": lineage_id,
    }
    # The replacement is a NEW node the jsonl has never carried, so it needs an
    # append rather than an update. Leaving it db-only would repeat the defect
    # from the other direction: the sync would not carry it, and the successor
    # would be invisible to every jsonl-derived reader.
    #
    # ORDER: the new fact goes into both stores BEFORE the old one is marked,
    # and each file write comes before its index write. Marking first meant a
    # stop left the old fact superseded by a fact no store held, and marking the
    # old one in the index before the new one is there hid both from search
    # until a sync. A stop after the new fact and before the mark leaves both
    # facts active; nothing is lost, and correcting it again with the same words
    # finishes the change with that one new fact.
    #
    # If the index refuses the new fact, the old one is still marked in the
    # file but left active in the index, so search shows the old state until
    # the next sync, as the reply says.
    #
    # A run again (the same *new_id*, or a correction again with the same words)
    # takes the record the file already has, and leaves the old fact alone if the
    # index already shows it superseded by it.
    in_file = next((n for n in read_nodes(kn_path) if n.id == new_id), None)
    if in_file is None:
        append_node(KnowledgeNode.from_dict(new_node), kn_path)
    else:
        new_node = in_file.__dict__
    index_error = None
    try:
        if db.get_knowledge_node(new_id) is None:
            db.upsert_knowledge_node(new_node)
    except sqlite3.Error as exc:
        index_error = exc
    if old_node.get("superseded_by") == new_id and index_error is None:
        if not indexed:
            # Stopped after the file was marked: the index gets the row it lacks.
            try:
                db.upsert_knowledge_node(old_node)
            except sqlite3.Error as exc:
                raise _IndexBehind(exc) from exc
        return True
    _mark_superseded(
        db, old_node, successor_id=new_id, lineage_id=lineage_id, reason=reason, now=now,
        index=index_error is None,
    )
    if index_error is not None:
        raise _IndexBehind(index_error) from index_error
    return True


def _mark_superseded(
    db, old_node: dict, successor_id: str, lineage_id: str | None, reason: str, now: str,
    index: bool = True,
) -> None:
    """Mark *old_node* contradicted and superseded by *successor_id*, in both stores.

    The one update dict for both supersession paths (a minted replacement, or an
    existing successor named by ``recall_contradict(action="correct",
    successor_node_id=...)``), so the two cannot drift. ``index=False`` writes
    the file only, for a successor the index refused.
    """
    from synapt.recall.knowledge import KnowledgeNode, _knowledge_path, append_node, update_node

    updates = {
        "status": "contradicted",
        "valid_until": now,
        "contradiction_note": reason,
        "updated_at": now,
        "superseded_by": successor_id,
    }
    if lineage_id is not None:
        # None (the existing-successor path) leaves the node's lineage as it is.
        updates["lineage_id"] = lineage_id
    # `version` is left ALONE: it is the node's LINEAGE position (the successor
    # takes old_version + 1, and `knowledge_lineage` orders by it), so
    # bumping the predecessor here would make the two share a number and the
    # lineage would read A v2, B v3, C v3 instead of 1, 2, 3. The newest-record
    # question is `revision`'s job, and `update_node` owns that bump.
    old_node.update(updates)

    # FILE FIRST, then the index: a stop between them leaves the file ahead, and
    # the next sync copies it over the index.
    kn_path = _knowledge_path()
    if not update_node(old_node["id"], updates, kn_path):
        # `update_node` returns False for a node the jsonl does not carry — a
        # db-only node. A confirmed claim is now written to the file first, so
        # new ones should not arise; this stays for the db-only facts older
        # indexes already hold. Ignoring
        # that return silently left the transition in SQLite only, where the next
        # sync decides by the jsonl and cannot see the node at all. Append the
        # full record instead of returning False's version of success.
        #
        # `append_node` stamps the revision from the file, so this transition
        # does not set one itself.
        append_node(KnowledgeNode.from_dict(old_node), kn_path)
    if not index:
        return
    try:
        db.upsert_knowledge_node(old_node)
    except sqlite3.Error as exc:
        raise _IndexBehind(exc) from exc


def _least_standing(records: list) -> dict | None:
    """Of one fact's records, file first, the one that says least that it stands; None when there is none.

    The two stores can disagree after a stop. A fact either of them calls retracted
    was taken back, so its words are not said and no call is printed that a check
    of the other store would refuse.
    """
    def standing(record):
        status = record.get("status", "active")
        return {"retracted": 0, "archived": 1, "contested": 3, "active": 4}.get(status, 2)

    return min((r for r in records if r), key=standing, default=None)


def _correct_refusal(
    db, old_node: dict, successor_id: str | None = None, new_content: str | None = None,
) -> tuple[str | None, str | None]:
    """Why *old_node* may not be corrected, for both correct paths: (refusal, standing).

    A fact that is no longer active is refused: correcting it again repointed it
    and left its first replacement standing beside the new one. The file is asked
    as well as the index, since after a refused index write the file says
    replaced while the index still says active.

    One case goes through: finishing a stopped correction. The same words (or
    the same successor) as the replacement the old fact points at, with that
    replacement still active and in the same line, finish the change instead of
    making a second one; *standing* is that replacement's id. Nothing is written.

    A restore call leaves the words to the person, as recall_save's own refusal
    does: a fact may have been taken back because of its words.
    """
    from synapt.recall.knowledge import _knowledge_path, read_nodes

    in_file = {n.id: n.to_dict() for n in read_nodes(_knowledge_path())}
    old_id = old_node["id"]
    held = [r for r in (in_file.get(old_id), old_node) if r]
    record = _least_standing(held)
    status = record.get("status", "active")
    if status == "active":
        return None, None
    head = f"old node {old_id} is {status}; correct an active node."

    def fact(node_id):
        return _least_standing([in_file.get(node_id), db.get_knowledge_node(node_id)])

    def said(node):
        return " ".join(str(node.get("content", "")).split())[:100]

    # recall_save asks for one flag for a replaced fact and another for a retracted one.
    first = next((r["superseded_by"] for r in (record, *held) if r.get("superseded_by")), "")
    replaced = first or any(r.get("status") in ("contradicted", "superseded") for r in held)
    flags = ["restore=True"] if replaced else []
    flags += ["restore_retracted=True"] if status == "retracted" else []
    bring_back = f"recall_save(node_id={old_id!r}, content=<the fact>, {', '.join(flags)})"

    if status == "retracted" and not first:
        return f"{head} It was retracted. To bring it back, call {bring_back}", None
    if status == "archived":
        return f"{head} It was archived by forget and is out of search.", None
    if status == "contested":
        return f"{head} It is {_contest_text(db, old_id, fact)}", None
    if not first:
        return head, None

    end, node, circle, _ = _line_end(fact, old_id, first)
    end_status = node.get("status", "active") if node else None

    # A retracted fact has no correction to finish: that would make it a replaced one again.
    if status != "retracted" and end == first and end_status == "active":
        unfinished = any(r.get("status", "active") == "active" for r in held)
        same_line = node.get("lineage_id") == (record.get("lineage_id") or old_id)
        if successor_id is not None and end == successor_id:
            if unfinished:
                return None, end
            return f"{head} It was replaced by {end}, the successor you named; nothing is left to do.", None
        if new_content is not None and node.get("content") == new_content and same_line:
            return None, end
        if unfinished and not same_line and db.get_knowledge_node(end) is None:
            # The successor form refuses a successor the index does not hold.
            return (
                f"{head} A correction of it to {end} stopped before it was finished. "
                "The index does not hold that one yet, so it cannot be finished until the next sync."
            ), None
        if unfinished:
            # The replacement may not be in the index yet, so correcting it would
            # not find it; finishing the stopped correction is the call that works.
            if same_line:
                call = f"recall_contradict(action='correct', old_node_id={old_id!r}, new_content={node.get('content', '')!r})"
            else:
                call = f"recall_contradict(action='correct', old_node_id={old_id!r}, successor_node_id={end!r})"
            return (
                f"{head} A correction of it to {end} stopped before it was finished. "
                f"Finish that one first, then correct {end}: {call}"
            ), None

    if end_status == "active":
        if successor_id is not None:
            if successor_id == end:
                return (
                    f"{head} It was replaced, and the fact that stands now is {end}, "
                    "the successor you named; nothing is left to do."
                ), None
            call = f"recall_contradict(action='correct', old_node_id={end!r}, successor_node_id={successor_id!r})"
        else:
            if new_content == node.get("content"):
                return (
                    f"{head} It was replaced, and the fact that stands now, {end}, already says that; "
                    "nothing is left to do."
                ), None
            call = f"recall_contradict(action='correct', old_node_id={end!r}, new_content={new_content!r})"
        if db.get_knowledge_node(end) is None:
            return (
                f"{head} It was replaced, and the fact that stands now is {end}: \"{said(node)}\". "
                "The index does not hold that one yet, so it cannot be corrected until the next sync."
            ), None
        return (
            f"{head} It was replaced, and the fact that stands now is {end}: \"{said(node)}\". "
            f"Correct that one: {call}"
        ), None
    if end_status == "contested":
        return f"{head} It was replaced, and the fact at the end of its line, {end}, is {_contest_text(db, end, fact)}", None

    if node is None:
        gone = "which no store holds"
    elif circle:
        gone = "and the line runs in a circle"
    else:
        gone = f"which is {end_status}"
    where = f"by {end}" if end == first else f"and the last fact of its line is {end}"
    return (
        f"{head} It was replaced {where}, {gone}, so no fact stands in its place. "
        f"To bring this one back, call {bring_back}"
    ), None


def _line_end(fact, old_id: str, first: str) -> tuple[str, dict | None, bool, list[str]]:
    """Walk a replaced fact's line from *first* to the fact that stands now: (end, its record, circle, path).

    *path* is the line in order, *old_id* first. A line that runs in a circle ends.
    """
    end, node, path, circle = first, fact(first), [old_id, first], first == old_id
    while not circle and node and node.get("status", "active") in ("contradicted", "superseded"):
        after = node.get("superseded_by") or ""
        circle = after in path
        if not after or circle:
            break
        path.append(after)
        end, node = after, fact(after)
    return end, node, circle, path


def _facts_in_file(data_dir: Path | None = None) -> dict:
    """Each fact's newest record in knowledge.jsonl (of *data_dir*, else the project's), by id."""
    from synapt.recall.knowledge import _knowledge_path, read_nodes

    path = data_dir / "knowledge.jsonl" if data_dir is not None else _knowledge_path()
    return {n.id: n.to_dict() for n in read_nodes(path)}


def _queued_old_fact(db, pending_row, in_file: dict | None = None) -> tuple[str, str, dict | None, object]:
    """Where a queue entry's old fact is now, by the reading the correct refusal uses: (state, id, record, fact).

    state is "active"; "written" (this entry's own fact is on the old fact's
    line: a confirm stopped after it wrote, and *id* is the fact it replaced);
    "retracted" or "archived" (taken back); "contested"; "replaced" (*id* is the
    active fact at the end of the line); "end contested"; "no fact" (the line
    ends in no active fact); "missing" (no store holds it). *fact* reads one
    fact from both stores, as `_correct_refusal` does.
    """
    if in_file is None:
        in_file = _facts_in_file()

    def fact(node_id):
        return _least_standing([in_file.get(node_id), db.get_knowledge_node(node_id)])

    old_id = pending_row["old_node_id"]
    held = [r for r in (in_file.get(old_id), db.get_knowledge_node(old_id)) if r]
    record = _least_standing(held)
    if record is None:
        return "missing", old_id, None, fact
    status = record.get("status", "active")
    if status == "active":
        return "active", old_id, record, fact
    if status in ("archived", "contested"):
        return status, old_id, record, fact
    first = next((r["superseded_by"] for r in (record, *held) if r.get("superseded_by")), "")
    # A fact retracted after it was replaced still has a line, as for a correction.
    if status == "retracted" and not first:
        return status, old_id, record, fact
    if not first:
        return "no fact", old_id, None, fact
    end, node, _, path = _line_end(fact, old_id, first)
    own = _contradiction_node_id(pending_row)
    if own in path[1:]:
        return "written", path[path.index(own) - 1], fact(own), fact
    end_status = node.get("status", "active") if node else None
    if end_status == "active":
        return "replaced", end, node, fact
    if end_status == "contested":
        return "end contested", end, node, fact
    return "no fact", end, node, fact


def _queued_state_words(state: str, end: str) -> str:
    """What became of a queue entry's old fact, in ids and states only."""
    return {
        "written": f"is replaced by this entry's own fact, by a confirm that stopped (after {end})",
        "retracted": "was taken back (retracted)",
        "archived": "was taken back (archived)",
        "contested": "is contested",
        "replaced": f"was replaced meanwhile, and the fact that stands now is {end}",
        "end contested": f"was replaced, and the fact at the end of its line, {end}, is contested",
        "no fact": "was replaced, and no fact stands in its place",
        "missing": "is in neither knowledge.jsonl nor the index",
    }[state]


def _has_old_fact(pending_row) -> bool:
    """An ordinary entry against a saved fact: not a free-text claim, not a contested pair."""
    return bool(pending_row["old_node_id"]) and not (
        "new_node_id" in pending_row.keys() and pending_row["new_node_id"]
    )


def _queued_old_gone(db, pending_row, in_file: dict | None = None) -> str:
    """For a listed entry whose old fact no longer stands, what to print in place of its words; else ""."""
    if not _has_old_fact(pending_row):
        return ""
    state, end, _, _ = _queued_old_fact(db, pending_row, in_file)
    if state in ("active", "missing"):
        return ""
    return f"({pending_row['old_node_id']} {_queued_state_words(state, end)}; not shown)"


def _confirm_refusal(db, pending_row, old_node_id: str | None) -> tuple[str | None, str | None]:
    """Why a confirm of a queue entry may not write, and the fact it supersedes: (refusal, target).

    refusal is None to go on and supersede *target*, "stands" when the fact
    that stands already says the queued words and *old_node_id* is None or
    names it (the entry settles, nothing is written), or the reply. *old_node_id* is the fact a person names to replace
    when the old fact was replaced meanwhile: taken only when it is the active
    end of the line. A confirm that stopped after it marked the old fact's line
    finishes with or without it; one that stopped after it wrote the queued words
    but before it marked the fact they replace finishes only with it, and the
    reply without it prints that call. When the queued words are written and no
    fact stands in the old fact's place (taken back, a line ending in no fact, or
    in no store), refusal and target are both None: the entry settles without
    old_node_id, and a reply to any other id names that confirm. No reply says
    the queued words or those of a fact taken back.
    """
    cid = pending_row["id"]
    old_id = pending_row["old_node_id"]
    state, end, node, fact = _queued_old_fact(db, pending_row)
    # A confirm stopped after it wrote the queued words, and since then the old
    # fact was taken back, or its line ends in no fact, or no store holds it: no
    # fact stands that a person would have to name, so nothing unnamed is
    # replaced. The entry settles with no target. A fact of its own taken back
    # since never reaches here: the confirm refuses that first.
    own_written = fact(_contradiction_node_id(pending_row)) is not None
    if state in ("retracted", "archived", "no fact", "missing") and old_node_id is None and own_written:
        return None, None
    if state in ("missing", "active", "written") and old_node_id in (None, end):
        return None, end
    from synapt.recall.consolidate import _same_fact

    said_already = state == "replaced" and _same_fact(node.get("content", ""), pending_row["new_content"])
    # The id is checked first: a wrong one settles nothing, even where the
    # fact that stands already says the queued words.
    if said_already and old_node_id in (None, end):
        return "stands", end
    head = f"Nothing was changed. Contradiction #{cid} is NOT confirmed and stays pending: "
    if old_node_id:
        stands = {"active": f"'{old_id}' itself", "replaced": f"'{end}'"}.get(state, "not one")
        head += f"old_node_id '{old_node_id}' is not the fact that stands in the line of '{old_id}' ({stands}). "
    if state == "active":
        return f"{head}its old fact '{old_id}' still stands; confirm without old_node_id.", None
    if state == "written":
        return f"{head}its old fact '{old_id}' {_queued_state_words(state, end)}; confirm without old_node_id to finish.", None
    if state in ("retracted", "archived", "no fact", "missing") and own_written:
        # A dismiss is refused once the queued words are written.
        return (
            f"{head}its old fact '{old_id}' {_queued_state_words(state, end)}, and a confirm that "
            "stopped already wrote the queued words; confirm without old_node_id to finish."
        ), None
    if state == "missing":
        return f"{head}its old fact '{old_id}' {_queued_state_words(state, end)}. Dismiss it to close it.", None
    if said_already:
        call = f"recall_contradict(action='resolve', contradiction_id={cid}, resolution='confirmed')"
        return (
            f"{head}the fact that stands now, {end}, already says the queued words. "
            f"A confirm without old_node_id settles the entry: {call}."
        ), None
    if state == "replaced" and old_node_id == end:
        return None, end
    if state == "replaced":
        said = " ".join(str(node.get("content", "")).split())[:100]
        call = (
            f"recall_contradict(action='resolve', contradiction_id={cid}, resolution='confirmed', "
            f"old_node_id={end!r})"
        )
        if fact(_contradiction_node_id(pending_row)) is not None:
            # A confirm with old_node_id stopped after it wrote the queued words,
            # before it marked the fact they replace; a dismiss is refused then.
            # It is not finished without the id: the fact that stands may have
            # been corrected since the stop, and nobody named that one.
            return (
                f"{head}its old fact '{old_id}' {_queued_state_words(state, end)}: \"{said}\". "
                f"A confirm stopped after it wrote the queued words, before it marked the fact "
                f"they replace. To finish it, putting the queued words in place of {end}: {call}."
            ), None
        return (
            f"{head}its old fact '{old_id}' {_queued_state_words(state, end)}: \"{said}\". "
            f"To put the queued words in its place: {call}. To keep {end}, dismiss #{cid}."
        ), None
    if state == "contested":
        return f"{head}its old fact '{old_id}' is {_contest_text(db, old_id, fact)}", None
    if state == "end contested":
        return (
            f"{head}its old fact '{old_id}' was replaced, and the fact at the end of its line, "
            f"{end}, is {_contest_text(db, end, fact)}"
        ), None
    return (
        f"{head}its old fact '{old_id}' {_queued_state_words(state, end)}. Dismiss #{cid} to close it; "
        "to keep the queued words as a fact of their own: recall_save(content=<queued words>)"
    ), None


def _contest_text(db, node_id: str, fact) -> str:
    """The end of a refusal for a contested fact: the other fact, and the call that settles the pair.

    The other fact may have been retracted or archived since, which leaves the
    review pending. Then its words are not said again, and the one answer named is
    the one that keeps *node_id*. A fact the index lacks cannot be settled at all.
    """
    row = db.index_conn.execute(
        "SELECT id, old_node_id, new_node_id FROM pending_contradictions WHERE status = 'pending' "
        "AND new_node_id IS NOT NULL AND new_node_id != '' AND (old_node_id = ? OR new_node_id = ?) "
        "ORDER BY id LIMIT 1",
        (node_id, node_id),
    ).fetchone()
    if row is None:
        return "contested, and no pending review names it."
    other = row["new_node_id"] if row["old_node_id"] == node_id else row["old_node_id"]
    other_node = fact(other)
    status = other_node.get("status", "active") if other_node else "active"
    taken = status not in ("active", "contested")
    if db.get_knowledge_node(other) is None:
        known = f"which is {status} by now and which" if taken else "which"
        return f"contested with {other}, {known} the index does not hold, so review #{row['id']} cannot be settled now."
    if db.get_knowledge_node(node_id) is None:
        return f"contested with {other}. The index does not hold {node_id}, so review #{row['id']} cannot be settled now."
    if taken:
        keeps = "existing_wins" if row["old_node_id"] == node_id else "candidate_wins"
        return (
            f"contested with {other}, which is {status} by now. Settle the review first; "
            f"this keeps {node_id}: "
            f"recall_contradict(action='resolve', contradiction_id={row['id']}, resolution='{keeps}')"
        )
    other_said = " ".join(str(other_node.get("content", "")).split())[:100]
    return (
        f"contested with {other}: \"{other_said}\". Settle the pair in the review queue first; "
        f"resolution 'existing_wins' keeps {row['old_node_id']}, 'candidate_wins' keeps "
        f"{row['new_node_id']}, 'false_positive' keeps both: "
        f"recall_contradict(action='resolve', contradiction_id={row['id']}, resolution='existing_wins')"
    )


class _IndexBehind(Exception):
    """knowledge.jsonl holds the change but the index write failed; a sync finishes it."""


def _after_write(saved: list[str], not_saved: list[tuple[str, str]], then: str) -> str:
    """The words after a write that held: what is saved, then what is not with its error, then one instruction.

    Never leads with "failed": a reader that stops at the first word must not think the write was lost.
    """
    parts = [f"Saved: {', '.join(saved)}."] if saved else []
    parts.extend(f"Not saved: {what} ({error})." for what, error in not_saved)
    if then:
        parts.append(then)
    return " ".join(parts)


def _apply_contest_resolution(
    db,
    old_node_id: str,
    new_node_id: str,
    resolution: str,
) -> bool:
    """Execute a resolved Fix B contest: promote/restore/retire the two ALREADY-MATERIALIZED
    nodes from a contested pair (internal design spec, section 10.4).

    Returns ``True`` if the mutation actually happened, ``False`` otherwise (recall#905,
    0.17.0 blocker, Opus 2026-07-22 -- Part 2, co-primary). The caller MUST check this before
    marking the pending row resolved: a resolution that cannot complete must fail loud, never
    report success. ``None`` was the original return type — always, whether the mutation
    happened or silently no-opped — which is exactly how the caller's old ordering (mark
    resolved, then attempt the mutation) produced a false "resolved" success message for a
    contest whose candidate node hadn't been synced to SQLite yet.

    Deliberately separate from ``_apply_supersession`` — that function always CREATES a fresh
    node from queued text; a contest row already has both nodes persisted (the candidate was
    materialized at contest time, section 10.5), so this function only PROMOTES, RESTORES, or
    RETIRES existing rows. Entangling the two risked pulling this new mutation shape into
    ``_apply_supersession``'s own hardened, already-subtle bound-carrying logic (its docstring
    documents a real non-atomic-upsert landmine) that this shape doesn't need at all.

    *resolution* is one of "candidate_wins" / "existing_wins" / "false_positive" — the 3-way
    vocabulary contest resolution needs that the underlying confirmed/dismissed
    ``pending_contradictions.status`` column does not carry (section 10.4's deliberate
    layering: the caller maps this onto confirmed/dismissed for the shared column, and calls
    this function separately for the node-level mutation).

    Confidence is RECOMPUTED via ``compute_confidence`` on every node returning to active
    status, not preserved from its pre-contest value — simpler, avoids two more schema
    columns, matches how confidence is computed everywhere else a node returns to active
    (section 10.4's deliberate simplification, not an oversight).

    No-ops (mutates neither store, returns ``False``) if either node is missing -- but this
    is no longer SILENT the way it originally was (recall#905): the caller surfaces the
    ``False`` return as a loud, honest error and leaves the pending row unresolved, rather
    than treating a missing node the way ``_apply_supersession`` treats a deleted one (quiet
    tolerance is correct there because that path never claims a mutation succeeded when it
    didn't; this path's caller used to make exactly that false claim).

    BOTH STORES, FILE FIRST: ``_sync_knowledge_to_db`` copies ``knowledge.jsonl`` over the
    index, so an index-only answer was reverted by the next sync, and a stop between an
    index write and its file write did the same. Both facts go to the file, then both to the
    index, each from one update dict; the fact that stays or becomes active goes before the
    one taken down, so no stop hides both. A write a store already holds is not made again,
    so answering again after a stop finishes the change. A refused index raises
    ``_IndexBehind``; the caller leaves the queue entry pending.
    """
    from synapt.recall.consolidate import compute_confidence
    from synapt.recall.knowledge import KnowledgeNode, _knowledge_path, append_node, read_nodes, update_node

    candidate = db.get_knowledge_node(new_node_id)
    existing = db.get_knowledge_node(old_node_id)
    if candidate is None or existing is None:
        return False

    now = datetime.now(timezone.utc).isoformat()

    if resolution == "candidate_wins":
        candidate_updates = {
            "status": "active",
            "confidence": compute_confidence(len(candidate.get("source_sessions", []))),
            "updated_at": now,
        }
        existing_updates = {
            "status": "superseded", "superseded_by": new_node_id, "updated_at": now,
        }
        order = [(candidate, candidate_updates), (existing, existing_updates)]
    elif resolution == "existing_wins":
        # superseded_by is cleared: a candidate_wins stopped halfway may have set it.
        existing_updates = {
            "status": "active",
            "confidence": compute_confidence(len(existing.get("source_sessions", []))),
            "superseded_by": "",
            "updated_at": now,
        }
        candidate_updates = {"status": "stale", "updated_at": now}
        order = [(existing, existing_updates), (candidate, candidate_updates)]
    elif resolution == "false_positive":
        candidate_updates = {
            "status": "active",
            "confidence": compute_confidence(len(candidate.get("source_sessions", []))),
            "updated_at": now,
        }
        existing_updates = {
            "status": "active",
            "confidence": compute_confidence(len(existing.get("source_sessions", []))),
            "superseded_by": "",
            "updated_at": now,
        }
        order = [(candidate, candidate_updates), (existing, existing_updates)]
    else:
        return False  # unknown resolution -- caller already validated, defensive only

    def holds(record, updates):
        return record is not None and all(
            record.get(k) == v or (not record.get(k) and not v)
            for k, v in updates.items() if k != "updated_at"
        )

    kn_path = _knowledge_path()
    in_file = {n.id: n.to_dict() for n in read_nodes(kn_path)}
    for node, updates in order:
        if holds(in_file.get(node["id"]), updates):
            continue
        if not update_node(node["id"], updates, kn_path):
            # A fact the file lacks is appended whole, as _mark_superseded does.
            append_node(KnowledgeNode.from_dict({**node, **updates}), kn_path)
    try:
        for node, updates in order:
            if not holds(node, updates):
                node.update(updates)
                db.upsert_knowledge_node(node)
    except sqlite3.Error as exc:
        raise _IndexBehind(exc) from exc
    return True


def format_contradictions_for_session_start(limit: int = 5) -> str:
    """Format pending contradictions for the SessionStart hook.

    Returns a string to print to stdout (which becomes the system-reminder
    the model sees). The model should then ask the user about each one.
    Returns empty string if no pending contradictions.

    Reads through ``RecallDB.open_readonly``: no schema DDL, short busy
    timeout, cannot queue behind a concurrent build (the writer-path connect
    measured 13.9s under a live build; the query 0.00s). Fixes #119's
    remaining half.

    Shows at most *limit* rows and always states the TOTAL, so a backlog
    reads as a number rather than as a wall of text that the ~2KB startup
    preview truncates anyway (Ref #856).
    """
    from synapt.recall.sharding import live_store_path
    from synapt.recall.storage import RecallDB

    index_dir = project_index_dir()
    db_path = live_store_path(index_dir)
    if not db_path.exists():
        return ""

    try:
        db = RecallDB.open_readonly(db_path)
        # Closed even when a read raises: Windows cannot remove an open database.
        try:
            total = db.pending_contradiction_count()
            if not total:
                return ""
            pending = db.list_pending_contradictions()[:max(0, limit)]
            # Build node lookup for old content
            old_ids = {c["old_node_id"] for c in pending}
            node_lookup = {
                nid: db.get_knowledge_node(nid)
                for nid in old_ids
            }
            # The file of the store whose index this read: project_index_dir is its data dir's "index".
            in_file = _facts_in_file(index_dir.parent) if any(_has_old_fact(c) for c in pending) else {}
            gone = {c["id"]: _queued_old_gone(db, c, in_file) for c in pending}
        finally:
            db.close()
        shown = f"; showing {len(pending)}" if total > len(pending) else ""
        lines = [f"Pending contradictions ({total}{shown}) — ask the user to resolve:"]
        for c in pending:
            old_node = node_lookup.get(c["old_node_id"])
            old_content = old_node["content"][:120] if old_node else "(deleted node)"
            old_content = gone[c["id"]] or old_content
            new_content = c["new_content"][:120]
            lines.append(f"  #{c['id']}: \"{old_content}\"")
            lines.append(f"    -> \"{new_content}\"")
            if c["reason"]:
                lines.append(f"    Reason: {c['reason']}")
        lines.append("Use recall_contradict to confirm or dismiss each one based on user input.")
        return "\n".join(lines)
    except Exception:
        return ""


def recall_correct(
    question: str,
    wrong_answer: str,
    correct_answer: str,
    category: str = "",
) -> str:
    """Capture a user correction as benchmark data and update knowledge.

    Call this when a user corrects a wrong answer from recall. It does
    three things in one call:

    1. Logs the correction to `.synapt/recall/corrections.jsonl` for
       benchmark use (question + wrong + correct + category + timestamp)
    2. Immediately creates a high-confidence knowledge node with the
       correct answer (no contradiction queue — corrections are pre-confirmed)
    3. Supersedes any existing knowledge node containing the wrong answer

    Args:
        question: The question that was answered incorrectly.
        wrong_answer: The incorrect answer that was given.
        correct_answer: The correct/updated answer from the user.
        category: Optional category (e.g., "convention", "factual",
                  "temporal", "debug", "architecture").
    """
    from synapt.recall.corrections import log_correction
    from synapt.recall.knowledge import check_content_length
    from synapt.recall.scrub import scrub_text, scrub_to_save

    given_wrong_answer = wrong_answer  # step 3 looks for it in nodes saved before they were cleaned
    (question, wrong_answer, correct_answer, category), taken_out = scrub_to_save(
        question, wrong_answer, correct_answer, category)

    # The node is checked before the correction is logged, so a refuse
    # leaves corrections.jsonl untouched.
    node_content = f"{correct_answer} (re: {question})"
    try:
        check_content_length(node_content)
    except ValueError as exc:
        return f"Error: {exc}"

    try:
        # Step 1: Log the correction for benchmark data
        path = log_correction(
            question=question,
            wrong_answer=wrong_answer,
            correct_answer=correct_answer,
            category=category,
        )

        # Step 2: Immediately create a knowledge node (bypass contradiction queue)
        # User corrections are already confirmed — no need for a second confirmation step.
        from synapt.recall.knowledge import KnowledgeNode, append_node
        node_category = category if category else "fact"
        node = KnowledgeNode.create(
            content=node_content,
            category=node_category,
            confidence=0.9,  # High confidence — human-verified correction
        )
        kn_path = append_node(node)

        # Step 3: Supersede any matching wrong knowledge node. It runs BEFORE the sync below, which copies
        # knowledge.jsonl into the search index: run after it, the old node stayed active in the index
        # while this call reported it superseded.
        supersede_note = ""
        try:
            from synapt.recall.knowledge import read_nodes, update_node
            existing = read_nodes(kn_path, status="active")
            for existing_node in existing:
                if existing_node.id == node.id:
                    continue
                # Check if existing node matches the wrong answer
                # Require minimum length to avoid overly broad substring matches
                if len(wrong_answer) >= 5 and any(
                    wrong.lower() in existing_node.content.lower() for wrong in (wrong_answer, given_wrong_answer)
                ):
                    update_node(
                        existing_node.id,
                        {
                            "status": "contradicted",
                            "superseded_by": node.id,
                            "contradiction_note": f"Corrected by user: {correct_answer}",
                        },
                        kn_path,
                    )
                    supersede_note = f"\n  Superseded old node: {scrub_text(existing_node.content)[:60]}"
                    break
        except Exception:
            pass

        # Step 4: Sync to DB so the new node, and the superseded one, are searchable as they now stand
        try:
            from synapt.recall.consolidate import _sync_knowledge_to_db
            from synapt.recall.core import project_index_dir
            from synapt.recall.sharding import live_store_path
            # None => resolve via SYNAPT_RECALL_ROOT / GRIPSPACE_ROOT + inference,
            # the same pattern recall_save uses (project_data_dir's own docstring).
            # Passing project_data_dir()'s OWN return value here was the bug: that
            # value is already the resolved DATA dir (<root>/.synapt/recall), and
            # _sync_knowledge_to_db's project_index_dir(project_dir) applies
            # project_data_dir() to it a SECOND time, doubling the suffix onto a
            # path that never exists -- silently no-opping the sync while this
            # function still reported success (tracked privately, no number here).
            db_path = live_store_path(project_index_dir(None))
            if not db_path.exists():
                # Not an assert: assert is stripped under python -O, which would
                # silently drop this refusal and let the false success message
                # through on an optimized interpreter (Stromus R2, v1).
                raise FileNotFoundError(
                    f"no recall index at {db_path}; refusing to claim a sync "
                    "that cannot happen"
                )
            _sync_knowledge_to_db(None, kn_path)
            synced = "  Synced to search index."
        except Exception:
            synced = "  (Will sync on next consolidation.)"

        return (
            f"Correction captured:\n"
            f"  Q: {question}\n"
            f"  Wrong: {wrong_answer}\n"
            f"  Correct: {correct_answer}\n"
            f"  Logged to: {path.name}\n"
            f"  Knowledge node created: {node.id}\n"
            f"{synced}{supersede_note}"
            + (f"\n  {taken_out}" if taken_out else "")
        )
    except Exception as exc:
        return f"Failed to capture correction: {exc}"


def recall_context(
    chunk_id: str | None = None,
    cluster_id: str | None = None,
) -> str:
    """Drill down into a search result to see full raw transcript content.

    Two modes:
    - chunk_id: Show full raw transcript for a single turn (e.g., "a1b2c3d4:t5")
    - cluster_id: Show all chunks in a topic cluster (e.g., "clust-abcd1234")

    If both are provided, cluster_id takes precedence.

    Use after recall_search finds a relevant turn/cluster but you need
    the complete detail.

    Args:
        chunk_id: The chunk identifier from a search result.
        cluster_id: A cluster identifier to show all member chunks.
    """
    try:
        idx = _get_index()
        if idx is None:
            return "No index found. Run recall_build first."

        if cluster_id:
            if cluster_id.startswith("tl-"):
                return (
                    f"Timeline arc {cluster_id} is a session-level grouping, "
                    "not a chunk cluster. Use `recall_timeline` to view it."
                )
            result = _format_cluster_context(idx, cluster_id)
            if "not found" not in result:
                _record_context_access(idx, "cluster", cluster_id)
                return result
            return _label_empty_result(result, _resolved_index_dir())
        if chunk_id:
            result = idx.read_turn_context(chunk_id)
            if result:
                _record_context_access(idx, "chunk", chunk_id)
                return result
            return _label_empty_result(
                f"Chunk {chunk_id} not found.", _resolved_index_dir()
            )
        return "Provide either chunk_id or cluster_id."
    except Exception as exc:
        return f"Error reading context: {exc}"


def _record_context_access(idx, item_type: str, item_id: str) -> None:
    """Record an explicit drill-down access and check promotions (fire-and-forget)."""
    try:
        if idx._db:
            with getattr(idx, "_own_write", contextlib.nullcontext)():
                idx._db.record_access(
                    [{"item_type": item_type, "item_id": item_id, "score": 1.0}],
                    context="context",
                )
                from synapt.recall.promotion import (
                    check_promotions, execute_cheap_promotions,
                )
                actions = check_promotions(idx._db, item_type, item_id)
                if actions:
                    execute_cheap_promotions(idx._db, item_type, item_id, actions)
    except Exception:
        pass


def _format_cluster_context(idx, cluster_id: str) -> str:
    """Format all chunks in a cluster for drill-down context."""
    db = idx._db
    if db is None:
        return "No database available for cluster lookup."

    chunk_ids = db.get_cluster_chunks(cluster_id)
    if not chunk_ids:
        return f"Cluster {cluster_id} not found or has no chunks."

    cluster_info = db.get_cluster(cluster_id)
    topic = cluster_info["topic"] if cluster_info else "unknown"

    parts = [f"Cluster: {topic} ({len(chunk_ids)} chunks)\n"]
    for cid in chunk_ids:
        context = idx.read_turn_context(cid)
        parts.append(context)
        parts.append("")  # blank line separator

    return "\n".join(parts)


def _word_not_used(action: str, given: dict, takes: str, hint: str, default: str | None = None) -> str:
    """The refusal for words *action* does not use, or "" when none of *given* is set.

    A word is set when it is not None, "", [], 0 or False: a client that sends every field at its default passes.
    Only the names of the words are said, never what they hold. *default* is the action taken when none was given.
    """
    words = " and ".join(name for name, value in given.items() if value not in (None, "", [], 0, False))
    if not words:
        return ""
    if default:
        lead = f"Error: no action was given, so this was taken as '{default}', which does not use {words}. It takes"
    else:
        lead = f"Error: '{action}' does not use {words}; it takes"
    return f"{lead} {takes}. Nothing was done. {hint}"


def recall_journal(
    action: str | None = None,
    focus: str | None = None,
    done: str | None = None,
    decisions: str | None = None,
    next_steps: str | None = None,
) -> str:
    """Read or write session journal entries.

    The journal tracks what happened each session: focus, done items,
    decisions, and next steps. Use "write" at end of session to persist
    context for next time. Use "read" to see the latest entry.

    Args:
        action: "read" (latest entry, the default), "write" (create entry), "list" (recent entries),
            or "pending" (unresolved carry-forward next steps only). Read, list and pending
            refuse focus, done, decisions and next_steps and write nothing: send action="write".
        focus: What this session was about (write only).
        done: Accomplishments, ONE PER LINE (write only).
        decisions: Key decisions, ONE PER LINE (write only).
        next_steps: Next steps, ONE PER LINE (write only).

    Item separation: these three fields split on NEWLINES, so a semicolon inside
    a multi-line field is ordinary punctuation and the sentence stays whole. If a
    field contains NO newline it falls back to splitting on semicolons, which
    keeps older single-line callers working -- so a semicolon inside a
    single-line item WILL still split it. Write one item per line and this never
    bites you.

    Ordering: the session-start read is TRUNCATED, and it leads with next_steps.
    Put what is unresolved there; completed work is recoverable from version
    control and the tracker, an unrecorded open question is not.
    """
    default = "read" if action is None else None
    action = default or action
    if action in ("read", "list", "pending"):
        refused = _word_not_used(
            action, {"focus": focus, "done": done, "decisions": decisions, "next_steps": next_steps},
            "no other words", "Your notes were NOT written. To write them: action='write' with the same words.",
            default=default,
        )
        if refused:
            return refused
    try:
        from synapt.recall.journal import (
            append_entry,
            auto_extract_entry,
            format_entry_full,
            format_for_session_start,
            format_write_confirmation,
            latest_transcript_path,
            merge_carried_forward_with_report,
            pending_next_steps,
            read_entries,
            read_latest,
            read_previous_meaningful,
            session_done_items,
            split_journal_field,
        )

        if action == "read":
            entry = read_latest(meaningful=True)
            if not entry:
                return "No journal entries yet."
            return format_for_session_start(entry)

        if action == "pending":
            items = pending_next_steps()
            if not items:
                return "No pending next steps."
            lines = ["Pending next steps:"]
            for item in items:
                lines.append(f"  - {item}")
            return "\n".join(lines)

        if action == "list":
            entries = read_entries(n=5)
            if not entries:
                return "No journal entries yet."
            return "\n\n---\n\n".join(format_entry_full(e) for e in entries)

        if action == "write":
            project = Path.cwd().resolve()
            transcript_path = latest_transcript_path(project)
            entry = auto_extract_entry(transcript_path=transcript_path, cwd=str(project))
            previous_entry = read_previous_meaningful(entry.session_id)

            if focus:
                entry.focus = focus
            if done:
                entry.done = split_journal_field(done)
            if decisions:
                entry.decisions = split_journal_field(decisions)
            explicit_next_steps = list(entry.next_steps)
            if next_steps:
                entry.next_steps = split_journal_field(next_steps)
                explicit_next_steps = list(entry.next_steps)
            entry.next_steps, carry_report = merge_carried_forward_with_report(
                entry.next_steps,
                entry.done,
                previous_entry,
                same_session_done=session_done_items(entry.session_id),
                # What this session already retired in its earlier writes
                # previous_entry is from before the session by
                # design, so without this a step retired earlier in the same
                # session comes back on the next write.
            )

            # Clear auto flag when user provides rich content
            if entry.has_rich_content():
                entry.auto = False

            # Skip auto entries with no rich content
            if entry.auto and not entry.has_rich_content():
                return "No rich content to journal (auto-extract only)."
            if not entry.has_content():
                return "No content to journal (no files modified, no fields provided)."

            append_entry(entry)
            return (
                "Journal entry written.\n\n"
                f"{format_write_confirmation(entry, explicit_next_steps, report=carry_report)}"
            )

        return f"Unknown action: {action}. Use 'read', 'write', 'list', or 'pending'."
    except Exception as exc:
        return f"Journal failed: {exc}"


def _stored_list(value) -> list[str]:
    """The words of a list field as read back from a stored node (it may be JSON text).

    An item that is no word is dropped, and so is a value that is no list: written again, either would keep the fact
    out of every listing.
    """
    if isinstance(value, str):
        try:
            value = json.loads(value) if value else []
        except ValueError:
            return []
    return [v for v in value if v and isinstance(v, str)] if isinstance(value, list) else []


def _mark_in_file(row: dict, updates: dict, path: Path) -> bool:
    """Write *updates* for the fact of the index row *row* to the facts file. True when the file has a line of them.

    ``update_node`` does not find a fact that a line of the wrong kind leaves out. The state would then be in the index
    alone, and the fact would be back once that line is put right. The row is written whole for it, at a higher
    revision than the bad line. A fact the file has no line of stays in the index alone, as before.
    """
    from synapt.recall.knowledge import KnowledgeNode, _max_revision_for_id, append_node, update_node

    if update_node(row["id"], updates, path):
        return True
    if _max_revision_for_id(row["id"], path) is None:
        return False
    lists = {name: _stored_list(row.get(name)) for name in ("tags", "source_sessions", "source_turns")}
    now = datetime.now(timezone.utc).isoformat()
    append_node(KnowledgeNode.from_dict({**row, **lists, "updated_at": now, **updates}), path)
    return True


def _still_hidden_note(node_id: str, path: Path, status: str) -> str:
    """What to say when a bad line whose revision is no number goes on hiding the fact, or ""."""
    from synapt.recall.knowledge import left_out

    if not path.exists() or left_out(path).get(node_id) != math.inf:
        return ""
    return (f" A line of it in {path.name} holds a revision that is no number: if you put that line right by hand, "
            f"set its status to {status} too, or it can show the fact again.")


# What recall_sync_memory says of a file it could not sync, in our words only: its failure is raised and shown whole.
SAVE_FAILED_PREFIX = "Knowledge save failed: "
# What a failed save says after the error's kind where its text is left out. Our own words.
SAVE_HINT = ("its text is left out, as it can hold a network address or a stored text; check that the store's folder "
             "can be read and written, then save again")
SYNC_SAVE_FAILED_LINE = ("the save failed (its words are left out, as they can hold a network address or a stored "
                         "text); sync again in a moment.")
SYNC_FILE_HINT = ("check that the file is UTF-8 text whose frontmatter between the --- lines is YAML (a value holding "
                  "': ' needs quotes), then sync again.")


@_memory_op_tap("mem_write")
def recall_save(
    content: str = "",
    category: str | None = None,
    confidence: float | None = None,
    tags: list[str] | None = None,
    source_sessions: list[str] | None = None,
    source_turns: list[str] | None = None,
    node_id: str | None = None,
    retract: bool = False,
    restore_retracted: bool = False,
    restore: bool = False,
) -> str:
    """Create, update, or retract a knowledge node.

    Args:
        content: Durable fact, convention, or decision to save.
            Required for create/update. A retract refuses it and does nothing:
            to replace a fact, send node_id and content without retract.
        category: Knowledge category (workflow, tooling, decision, etc.).
            Omitted on an update keeps the node's existing category (an
            omitted category is not "workflow"); on a create it defaults to
            "workflow". An explicit category always wins.
        confidence: Confidence score from 0.0 to 1.0. Omitted on an update
            keeps the node's existing confidence; on a create it is 0.8.
        tags: Optional search tags. Omitted on an update keeps the node's
            existing tags; an explicit [] clears them.
        source_sessions: Optional originating session IDs (omitted on an
            update keeps the existing ones, as tags do).
        source_turns: Optional originating turn refs ("session_id:turn_num"),
            kept on an update when omitted, as tags do.
        node_id: Optional stable knowledge-node ID to upsert. If omitted,
            recall_save derives a stable ID from the saved content.
        retract: If True, mark the node as retracted (hidden from search
            but preserved for audit). Requires node_id; refused with content,
            restore or restore_retracted.
        restore_retracted: Explicit deliberate restore of a retracted node
            (requires node_id). An update on a retracted node is REFUSED
            without it — retraction is load-bearing and a buried fact is not
            revived silently; restore says "re-activated" and returns the
            node to search under the new content.
        restore: Explicit deliberate restore of a contradicted or superseded
            node (requires node_id). An update on such a node is REFUSED
            without it and the refusal names the successor node; restore
            makes the node active again under the new content.
    """
    outcome, text = _save_knowledge(
        content, category, confidence, tags, source_sessions, source_turns,
        node_id, retract, restore_retracted, restore,
    )
    return SaveReply(text, outcome)


# What a save did, handed to a caller as a status: a word in the reply decides nothing.
SAVE_CREATED = "created"
SAVE_UPDATED = "updated"
SAVE_RESTORED = "restored"
SAVE_RETRACTED = "retracted"
SAVE_RETRACTED_FILE_ONLY = "retracted-file-only"
SAVE_REFUSED = "refused"
SAVE_FAILED = "failed"
# The outcomes in which the fact as given is now in the store. Any other, or none, is a failure.
SAVE_WROTE_THE_FACT = frozenset({SAVE_CREATED, SAVE_UPDATED, SAVE_RESTORED})


class SaveReply(str):
    """recall_save's reply, word for word, carrying what the save did as ``outcome``.

    A str, so every reader of the text sees what it saw before. The memory sync calls
    recall_save itself (one metered write per file, as before) and reads ``outcome``;
    a plain str, from a wrapper or a stand-in, has none and counts as a failure.
    """

    outcome: str

    def __new__(cls, text: str, outcome: str):
        reply = super().__new__(cls, text)
        reply.outcome = outcome
        return reply


def _save_knowledge(
    content, category, confidence, tags, source_sessions, source_turns,
    node_id, retract, restore_retracted, restore,
) -> tuple[str, str]:
    """recall_save's work: returns (outcome, the reply). Every return names one SAVE_* outcome."""
    if retract:
        refused = _word_not_used(
            "retract", {"content": content}, "node_id",
            "The fact was not hidden and the new words were not saved. To replace it, send node_id and content "
            "without retract. To hide it, send node_id and retract alone.",
        ) or _word_not_used(
            "retract", {"restore": restore, "restore_retracted": restore_retracted}, "node_id",
            "You asked to hide the fact and to bring it back. Send one of them.",
        )
        if refused:
            return SAVE_REFUSED, refused
    try:
        import hashlib
        from datetime import datetime, timezone

        from synapt.recall.knowledge import (
            VALID_CATEGORIES,
            KnowledgeNode,
            field_the_reader_refuses,
            save_knowledge_node,
        )
        from synapt.recall.sharding import live_store_path
        from synapt.recall.storage import RecallDB

        if not retract and category is not None and category not in VALID_CATEGORIES:
            return SAVE_REFUSED, (
                f"Error: unrecognized category {category!r}. "
                f"Valid categories: {', '.join(sorted(VALID_CATEGORIES))}."
            )
        # A number that is no number ("nan", "inf") was clamped to 1.0 and saved as fully sure.
        if not retract and isinstance(confidence, float) and not math.isfinite(confidence):
            return SAVE_REFUSED, f"Error: confidence {confidence!r} is not a number from 0.0 to 1.0. Nothing was saved."
        # One word given where a list is asked for was split into its letters.
        for name, given in (("tags", tags), ("source_sessions", source_sessions), ("source_turns", source_turns)):
            if not retract and isinstance(given, str):
                return SAVE_REFUSED, f"Error: {name} must be a list of words, like [{given!r}], not one word. Nothing was saved."
            # An item that is no word was written, and the fact was then left out of every listing.
            for item in () if retract else given or ():
                if item and not isinstance(item, str):
                    return SAVE_REFUSED, f"Error: {name} must be a list of words; {item!r} is not one. Nothing was saved."

        # None => resolve via SYNAPT_RECALL_ROOT / GRIPSPACE_ROOT + inference.
        # Forwarding Path.cwd() would suppress the override, same pattern as
        # recall_export's existing fix for the same class of bug.
        project = None
        db = RecallDB(live_store_path(project_index_dir(project)))
        try:
            # --- Retract path ---
            if retract:
                if not node_id:
                    return SAVE_REFUSED, "Error: node_id is required for retract."
                existing = db.get_knowledge_node(node_id)
                if not existing:
                    return SAVE_REFUSED, f"Error: node {node_id} not found."
                now = datetime.now(timezone.utc).isoformat()
                # DUAL STORE. The retract branch used to write SQLite
                # only, and `_sync_knowledge_to_db` treats knowledge.jsonl as
                # authoritative and writes it over SQLite for every node it carries --
                # so the next ordinary consolidation sync put the node back in search.
                # Measured: after this branch returned, db=retracted and
                # jsonl=active; after a sync, db=active again. Deterministic, no
                # crash window. The SAME class was fixed on the contest path
                # (_apply_contest_resolution, PR#903) by applying ONE update dict to
                # both stores so the two writes cannot drift -- that is copied here
                # rather than restated, and the dict is what both writes read.
                updates = {
                    "status": "retracted",
                    "valid_until": now,
                    "updated_at": now,
                }
                existing.update(updates)
                # FILE FIRST. The sync copies knowledge.jsonl over the index, so a
                # process stopped between the two writes must leave the file ahead:
                # index first meant the next sync made the fact active again.
                from synapt.recall.knowledge import _knowledge_path
                in_file = _mark_in_file(existing, updates, _knowledge_path())
                try:
                    db.upsert_knowledge_node(existing)
                except sqlite3.Error as exc:
                    if not in_file:
                        # A node the file lacks: nothing was written, as before.
                        raise
                    return SAVE_RETRACTED_FILE_ONLY, (
                        f"Knowledge node {node_id} is retracted in knowledge.jsonl, but the "
                        f"index could not be written ({exc}), so search can still show it "
                        f"until the next sync."
                    )
                # db.close() handled by finally below
                _invalidate_cache()
                return SAVE_RETRACTED, (
                    f"Knowledge node retracted: {node_id}. Hidden from search, preserved for audit."
                    f"{_still_hidden_note(node_id, _knowledge_path(), 'retracted')}"
                )

            # --- Create/update path ---
            from synapt.recall.scrub import scrub_text, scrub_to_save

            (content, *clean_tags), taken_out = scrub_to_save(content, *(tags or []))
            tags = clean_tags if tags else tags
            clean_content = (content or "").strip()
            if not clean_content:
                return SAVE_REFUSED, "Error: content is required."

            from synapt.recall.knowledge import check_content_length

            try:
                check_content_length(clean_content)
            except ValueError as exc:
                return SAVE_REFUSED, f"Error: {exc}"

            resolved_node_id = node_id or hashlib.sha1(
                clean_content.encode("utf-8")
            ).hexdigest()[:12]
            existing = db.get_knowledge_node(resolved_node_id)
            # Omitted is not "workflow": an update keeps the node's own
            # category instead of re-filing it under the signature default;
            # a create with no category defaults to "workflow".
            if category is None:
                category = (
                    existing.get("category", "workflow")
                    if existing and existing.get("category")
                    else "workflow"
                )
            # A forgotten fact is buried the same way: an update kept it hidden while it
            # answered "updated", and no call brought it back.
            buried = {"retracted": "retracted", "archived": "forgotten"}
            replaced = existing and (
                existing.get("status") in ("contradicted", "superseded")
                or existing.get("superseded_by")
            )
            if (
                existing
                and existing.get("status") in buried
                and not restore_retracted
            ):
                # An update must not silently un-retract a node
                # another agent deliberately buried. Refuse and name the
                # explicit restore path (no restore path existed before this
                # parameter; the refusal is what makes the state load-bearing).
                return SAVE_REFUSED, (
                    f"Error: node {resolved_node_id} is {buried[existing.get('status')]} (hidden from "
                    "search, preserved for audit); updates are refused so a "
                    "buried fact is not revived silently. To restore it "
                    f"deliberately, call recall_save(node_id='{resolved_node_id}', "
                    "content=<the fact>, category=<its category>, "
                    # Corrected first and buried later: the call needs both flags.
                    + ("restore=true, " if replaced else "")
                    + "restore_retracted=true) — or file the corrected fact as a "
                    "new node."
                )
            if replaced and not restore:
                # An update must not silently revive a node a newer fact
                # replaced. Refuse and name the successor.
                successor = existing.get("superseded_by") or "(none recorded)"
                return SAVE_REFUSED, (
                    f"Error: node {resolved_node_id} is "
                    f"{existing.get('status')}; its successor is {successor}. "
                    "Update the successor instead, or to revive this node "
                    f"deliberately call recall_save(node_id='{resolved_node_id}', "
                    "content=<the fact>, restore=true"
                    + (", restore_retracted=true)." if existing.get("status") in buried else ").")
                )
            # Same rule as category: an omitted (None) tags/sources/confidence
            # on an update keeps the existing node's value instead of resetting
            # it to [] / 0.8; an explicit value, including [], always wins.
            if existing:
                if tags is None:
                    tags = _stored_list(existing.get("tags"))
                if source_sessions is None:
                    source_sessions = _stored_list(existing.get("source_sessions"))
                if source_turns is None:
                    source_turns = _stored_list(existing.get("source_turns"))
                if confidence is None and existing.get("confidence") is not None:
                    confidence = existing.get("confidence")
            if confidence is None:
                confidence = 0.8
            node = KnowledgeNode.create(
                content=clean_content,
                category=category,
                source_sessions=[s for s in (source_sessions or []) if s],
                confidence=confidence,
                tags=[t for t in (tags or []) if t],
                source_turns=[t for t in (source_turns or []) if t],
                node_id=resolved_node_id,
            )
            if existing:
                node.created_at = existing.get("created_at", node.created_at)
                node.version = existing.get("version", 1) + 1
                node.lineage_id = existing.get("lineage_id", "") or existing["id"]
                if not replaced and existing.get("status") not in buried:
                    # An update keeps the node's lifecycle fields; only a
                    # restore (or restore_retracted) makes it active again.
                    node.status = existing.get("status") or "active"
                    node.superseded_by = existing.get("superseded_by") or ""
                    node.contradiction_note = existing.get("contradiction_note") or ""
            # Before anything is written: a fact the readers would leave out is refused, not saved out of sight.
            wrong = field_the_reader_refuses(node)
            if wrong:
                return SAVE_REFUSED, f"Error: {wrong} holds the wrong kind of value ({getattr(node, wrong)!r}). Nothing was saved."
            # COMPUTE AND PACK THE VECTOR BEFORE THE NODE IS COMMITTED.
            # The operation that FAILS is the PACK, not the embed: on a width
            # mismatch embed() SUCCEEDS and returns a vector of the wrong width,
            # and struct.pack against this store's fixed-width format is what
            # raises ("pack expected 384 items for packing (got 1024)"). That pack
            # lives inside save_knowledge_embeddings, which runs AFTER
            # save_knowledge_node, so a failure there leaves the node behind.
            # Packing here moves the real failure ahead of the write that cannot
            # be undone. The result is discarded ON PURPOSE: this is the same
            # operation the store will run, executed early. Do not remove it as an
            # unused value.
            from synapt.recall.storage import pack_embedding

            provider = get_embedding_provider()
            embedding = None
            if provider:
                # A TRANSIENT PROVIDER FAILURE MUST NOT LOSE THE KNOWLEDGE.
                # An unreachable Ollama, a timeout, or a model being pulled is a
                # temporary condition; failing the save over it discards a fact
                # the caller asked to keep. Degrade instead: the node lands with
                # no vector and the save reports "saved without embeddings".
                #
                # THE VECTOR MAY STAY EMPTY HERE, BUT NOT FOREVER.
                # The degradation above leaves this node with no vector, and on a
                # fresh first-user store nothing else fills it: the other filler,
                # the background chunk-embedding build, does not run where there
                # are no chunk embeddings. Measured in a two-process probe: two
                # later runs with a healthy provider left the vector absent,
                # twice. The bounded backfill at the end of this function is the
                # answer to that -- after a HEALTHY save it fills up to
                # KNOWLEDGE_BACKFILL_PER_SAVE rows this path left empty, so the
                # store heals in the flow a first user actually runs rather than
                # waiting on an embedding rebuild that never comes.
                #
                # THE PACK STAYS OUTSIDE THIS try, DELIBERATELY. A provider that
                # succeeds but returns the wrong WIDTH is not a transient
                # condition, and that is the case the pack rejects; folding it in
                # here would silently degrade it instead.
                try:
                    embedding = provider.embed_single(node.content[:500])
                except Exception as exc:  # noqa: BLE001 - see above
                    logging.getLogger("synapt.recall").warning(
                        "Knowledge node %s saved WITHOUT an embedding: the provider "
                        "failed transiently (%s). The node is saved and keyword "
                        "search finds it; vector search does not see it.",
                        node.id, error_reason(exc, ": "),
                    )
                    embedding = None

            if embedding is not None:
                pack_embedding(embedding)

            save_knowledge_node(
                node, project_data_dir(project) / "knowledge.jsonl", project_index_dir(project)
            )

            embedded = False
            if embedding is not None:
                rowid = db.get_knowledge_rowid(node.id)
                if rowid is not None:
                    # Another save of this node may have replaced the text since: then the vector is not its.
                    stored_text = scrub_text(node.content)
                    embedded = db.save_knowledge_embeddings({rowid: embedding}, {rowid: stored_text}) > 0
                # A HEALTHY SAVE HEALS WHAT AN UNHEALTHY ONE LEFT BEHIND.
                # Placed AFTER this node's own vector is written, so the node
                # just saved is not in the queue this drains. It runs only when
                # the provider just worked: a provider that failed a moment ago
                # would fail again here and log noise on every save.
                # Bounded, so the cost of keeping one fact does not depend on how
                # many other facts are missing vectors.
                # Its own failure is swallowed INSIDE the backfill -- this save
                # has already committed, and a repair the caller never asked for
                # must not turn a successful write into a reported failure.
                backfill_knowledge_embeddings(
                    db, provider, limit=KNOWLEDGE_BACKFILL_PER_SAVE
                )
            # A NEW node gets one line naming its closest earlier node as one that may conflict, with its
            # words and the call that flags it, so the writer (who holds the context) can judge now; only a
            # node with the same words is called a repeat. Nothing is queued or held. An update of an
            # existing node is not checked. Best-effort: the helper never raises, and a save with no
            # vector says what a words-only check cannot see.
            conflict_note = ""
            if not existing:
                from synapt.recall.core import closest_save_neighbor_note

                conflict_note = closest_save_neighbor_note(db, node, embedding)
        finally:
            db.close()

        _invalidate_cache()
        was_retracted = bool(
            existing and existing.get("status") in buried and restore_retracted
        ) or bool(replaced and restore)
        action = "re-activated" if was_retracted else ("updated" if existing else "saved")
        outcome = SAVE_RESTORED if was_retracted else (SAVE_UPDATED if existing else SAVE_CREATED)
        emb_status = "embedded for vector search" if embedded else "saved without embeddings"
        version_tag = f", v{node.version}" if node.version > 1 else ""
        return outcome, (
            f"Knowledge node {action}: {node.id} ({node.category}, "
            f"confidence={node.confidence:.2f}{version_tag}). {emb_status}."
            + (f" {taken_out}" if taken_out else "")
            + (f" {conflict_note}" if conflict_note else "")
        )
    except Exception as exc:
        return SAVE_FAILED, f"{SAVE_FAILED_PREFIX}{kind_and_line(exc, SAVE_HINT)}"


def recall_sync_memory(memory_dirs: list[str] | None = None) -> str:
    """Sync this project's own Claude Code memory files into recall as knowledge nodes.

    Reads ``<root>/<slug>/memory/*.md`` under every Claude Code root, where
    ``<slug>`` is the directory name Claude Code gives the directory this
    session runs in, parses the YAML frontmatter (name, description, type),
    and upserts each file as one knowledge node via recall_save, keyed by the
    file's path so a re-sync updates in place. Only this project's memory: a
    sync never reads another project's directory unless it is named.

    Args:
        memory_dirs: sync exactly these directories instead of this project's own.

    Every file that could not be synced is named with its reason. The other
    files are synced first; then, if any file failed, the call raises with the
    counts and that list, so a caller sees an error rather than "complete".
    """
    import hashlib
    import yaml
    from pathlib import Path

    from synapt.recall.core import claude_project_folders, project_slug

    named = memory_dirs is not None
    failures: list[str] = []
    dirs: list[Path] = []
    seen: set[Path] = set()
    if named:
        for given in memory_dirs:
            memory_dir = Path(given).expanduser()
            if not memory_dir.is_dir():
                failures.append(f"{memory_dir}: not a directory")
            elif memory_dir.resolve() not in seen:
                seen.add(memory_dir.resolve())
                dirs.append(memory_dir)
    else:
        # This project's slug under every Claude Code root, configured first; a
        # memory directory reached through two roots (a symlink) is read once.
        # Measured before this scope: a glob of */memory under each root wrote
        # every other project's memory files into this project's store.
        #
        # The project is this process's cwd, NOT the recall root override:
        # Claude Code names a session's memory directory after the directory it
        # was launched in, and the MCP server it spawns runs there. Sibling
        # desks share one GRIPSPACE_ROOT by design, so resolving through it
        # synced the shared root's memory for every desk (measured: a desk whose
        # GRIPSPACE_ROOT names the coordinator's root read the coordinator's).
        project = Path.cwd()
        slug = project_slug(project)
        candidates = [folder / "memory" for folder in claude_project_folders(project)]
        for memory_dir in candidates:
            if memory_dir.is_dir() and memory_dir.resolve() not in seen:
                seen.add(memory_dir.resolve())
                dirs.append(memory_dir)
        if not dirs:
            return (
                f"No Claude Code memory directory found for this project ({slug}). "
                f"Looked in {', '.join(str(c) for c in candidates)}."
            )

    synced = 0
    skipped = 0

    for memory_dir in dirs:
        for md_file in sorted(memory_dir.glob("*.md")):
            if md_file.name == "MEMORY.md":
                continue  # Skip the index file

            try:
                text = md_file.read_text(encoding="utf-8")

                # Parse YAML frontmatter
                if not text.startswith("---"):
                    skipped += 1
                    continue
                parts = text.split("---", 2)
                if len(parts) < 3:
                    skipped += 1
                    continue

                frontmatter = yaml.safe_load(parts[1])
                if not isinstance(frontmatter, dict):
                    skipped += 1
                    continue

                name = frontmatter.get("name", md_file.stem)
                description = frontmatter.get("description", "")
                mem_type = frontmatter.get("type", "project")
                body = parts[2].strip()

                # Build content: description + body
                content = f"{name}: {description}" if description else name
                if body:
                    content += f"\n\n{body}"

                # mem_type ("user"/"feedback"/"project"/"reference") is none of
                # VALID_CATEGORIES -- recall_save's category check (this PR)
                # would now refuse every one of these, where it previously
                # always silently landed as "workflow" regardless of mem_type.
                # The real distinction is already preserved via the
                # f"type:{mem_type}" tag below; category is just "workflow",
                # matching prior real-world behavior exactly rather than
                # inventing a new mapping as part of this fix.
                category = "workflow"
                stable_id = hashlib.sha1(
                    str(md_file.resolve()).encode("utf-8")
                ).hexdigest()[:12]

                result = recall_save(
                    content=content,
                    category=category,
                    confidence=0.9,
                    tags=["memory.md", f"type:{mem_type}", f"name:{name}"],
                    node_id=stable_id,
                )

                # The save's outcome decides, never a word: a failure's text can hold "saved" (a path),
                # and an update that got its vector says "updated" and no "saved".
                if getattr(result, "outcome", None) in SAVE_WROTE_THE_FACT:
                    synced += 1
                elif result.startswith(SAVE_FAILED_PREFIX):
                    # The save's own handler puts its error's text after these words, and that can hold a library's
                    # text (a proxy address, a stored text SQLite quotes); the error below is shown whole.
                    failures.append(f"{md_file}: {SYNC_SAVE_FAILED_LINE}")
                else:
                    failures.append(f"{md_file}: {result.strip().splitlines()[0] if result.strip() else 'recall_save returned nothing'}")

            except Exception as exc:
                failures.append(f"{md_file}: {error_kind_line(exc, SYNC_FILE_HINT)}")

    summary = (
        f"Memory sync {'FAILED' if failures else 'complete'}: {synced} synced, {skipped} skipped, "
        f"{len(failures)} error{'' if len(failures) == 1 else 's'}. "
        f"Read {', '.join(str(d) for d in dirs) or 'no directory'}."
    )
    if failures:
        raise ShownRuntimeError(summary + "\n" + "\n".join(f"  {line}" for line in failures))
    return summary


def recall_remind(
    action: str = "add",
    text: str | None = None,
    reminder_id: str | None = None,
    sticky: bool = False,
) -> str:
    """Manage session reminders — lightweight nudges surfaced at session start.

    Reminders auto-clear after being shown once unless marked sticky.
    Use this to flag things to bring up next session.

    Args:
        action: "add" (create reminder), "list" (show all), "clear" (remove by id or all), "pending" (show pending).
        text: Reminder text (required for "add"). Clear, list and pending take no text: clear with
            text is refused and clears nothing, it never finds a reminder by its words.
        reminder_id: Reminder ID (optional for "clear" — clears all if omitted; an empty ID
            clears nothing).
        sticky: If true, reminder persists across sessions instead of auto-clearing. Clear
            refuses it: sticky reminders are cleared by id.
    """
    refused = ""
    if action == "clear":
        refused = _word_not_used(
            action, {"text": text}, "reminder_id",
            "No reminder was cleared. Find the id with action='list', then clear with reminder_id=<id>. "
            "To clear all, give action='clear' alone.",
        ) or _word_not_used(
            action, {"sticky": sticky}, "reminder_id", "It cannot clear only the sticky ones. Clear them by id.",
        )
    elif action in ("list", "pending"):
        refused = _word_not_used(action, {"text": text}, "no other words", "To save a reminder: action='add'.")
    if refused:
        return refused
    try:
        from synapt.recall.reminders import (
            add_reminder,
            clear_and_say,
            read_reminders,
            pop_pending,
            format_for_session_start,
            unread_sentence,
        )

        if action == "add":
            if not text:
                return "Error: text is required for 'add' action."
            said: list[str] = []
            reminder = add_reminder(text, sticky=sticky, said=said)
            sticky_label = " (sticky)" if sticky else ""
            from synapt.recall.scrub import TAKEN_OUT

            taken_out = f" {TAKEN_OUT}" if reminder.text != text else ""
            kept = "".join(f" {line}" for line in said)
            return f"Added reminder{sticky_label}: {reminder.text} (id: {reminder.id}){taken_out}{kept}"

        if action == "list":
            got = read_reminders()  # a file that cannot be read raises, and is said below
            lines = [] if got.reminders else ["No reminders."]
            for r in got.reminders:
                s = " [sticky]" if r.sticky else ""
                shown = f" (shown {r.shown_count}x)" if r.shown_count > 0 else ""
                lines.append(f"  {r.id}  {r.text}{s}{shown}")
            if got.unread:
                lines.append(unread_sentence(len(got.unread)))
            return "\n".join(lines)

        if action == "clear":
            return clear_and_say(reminder_id)

        if action == "pending":
            pending = pop_pending()  # Single load-save cycle
            if not pending:
                return "No pending reminders."
            return format_for_session_start(pending)

        return f"Unknown action: {action}. Use 'add', 'list', 'clear', or 'pending'."
    except Exception as exc:
        return f"Reminder failed: {exc}"


def recall_enrich(
    model: str = "",
    max_entries: int = 10,
    dry_run: bool = False,
    adapter_path: str = "",
) -> str:
    """Enrich auto-generated journal stubs using a local MLX model.

    Reads journal entries tagged as auto-generated that lack rich content
    (done/decisions/next_steps), loads the original transcript, and uses
    MLX to extract structured information. Appends enriched entries to
    journal.jsonl.

    Requires mlx-lm to be installed (pip install mlx-lm). Safe to run
    multiple times — already-enriched entries are skipped.

    Args:
        model: MLX model to use for summarization (default: Ministral-3-3B-Instruct-2512-4bit).
        max_entries: Maximum entries to enrich per invocation.
        dry_run: If True, report what would be enriched without modifying anything.
        adapter_path: Optional LoRA adapter path for enrichment.
    """
    from synapt.recall.enrich import enrich_all, _MLX_AVAILABLE, _INSTALL_MSG

    if not _MLX_AVAILABLE:
        return _INSTALL_MSG

    project = working_folder()
    kwargs: dict = {"project_dir": project, "dry_run": dry_run, "max_entries": max_entries}
    if model:
        kwargs["model"] = model
    if adapter_path:
        kwargs["adapter_path"] = adapter_path
    try:
        count = enrich_all(**kwargs)
    except Exception as exc:
        return f"Enrichment failed: {exc}"
    finally:
        _invalidate_cache()

    if dry_run:
        return f"Dry run: {count} entries would be enriched."
    if count:
        return f"Enriched {count} journal entries. Run `recall_build` to re-index."
    return "No entries to enrich (all sessions already have journal entries)."


def recall_timeline(
    query: str = "",
    after: str | None = None,
    before: str | None = None,
    branch: str | None = None,
    max_results: int = 10,
) -> str:
    """View chronological timeline of work arcs.

    Returns session arcs — groups of consecutive sessions on the same
    branch/topic — ordered chronologically. Each arc shows date range,
    branch, sessions, and key accomplishments from journal entries.

    Args:
        query: Optional text query to filter arcs via FTS.
        after: A day (2026-12-26) or a time (2026-12-26T14:00:00Z).
            after: from this day on, the day itself included. before: up to this day, the day itself not
            included. Days are UTC.
            An arc is kept when it ends on or after the after bound and starts before the before bound.
        before: Same reading as after; anything else is refused and nothing is searched.
        branch: Filter to arcs on a specific branch.
        max_results: Maximum number of arcs to return (default 10).
    """
    try:
        after, before = read_bounds(after, before)
    except DateBoundError as exc:
        return str(exc)
    index = _get_index()
    if index is None:
        return "No index found. Run `recall_build` first."
    if not index._db:
        return "No database found. Run `recall_build` to create one."

    try:
        db = index._db

        if query:
            # FTS search filtered to timeline type + date/branch filters
            from synapt.recall.storage import _escape_fts_query

            escaped = _escape_fts_query(query, use_or=True)
            if not escaped:
                return "No valid search terms in query."
            sql = (
                "SELECT c.* FROM clusters c "
                "JOIN clusters_fts f ON c.id = f.rowid "
                "WHERE clusters_fts MATCH ? "
                "AND c.cluster_type = 'timeline' AND c.status = 'active'"
            )
            params: list[str] = [escaped]
            if after:
                sql += " AND c.date_end >= ?"
                params.append(after)
            if before:
                sql += " AND c.date_start <= ?"
                params.append(before)
            if branch:
                sql += " AND c.branch = ?"
                params.append(branch)
            sql += " ORDER BY c.date_start"
            rows = db.index_conn.execute(sql, params).fetchall()
            arcs = [
                {
                    "cluster_id": r["cluster_id"],
                    "topic": r["topic"],
                    "session_ids": json.loads(r["session_ids"]),
                    "branch": r["branch"],
                    "date_start": r["date_start"],
                    "date_end": r["date_end"],
                    "chunk_count": r["chunk_count"],
                    "tags": json.loads(r["tags"]) if r["tags"] else [],
                }
                for r in rows
            ]
        else:
            arcs = db.load_timeline_clusters(
                after=after, before=before, branch=branch
            )

        if not arcs:
            return "No timeline arcs found."

        arcs = arcs[:max_results]

        # Load journal entries from ALL worktrees, prefer enriched
        from synapt.recall.journal import (
            _journal_path, _read_all_entries, _dedup_entries,
        )
        from synapt.recall.core import all_worktree_archive_dirs
        from synapt.recall.scrub import strip_system_artifacts

        all_jentries: list = []
        local_jp = _journal_path()
        if local_jp.exists():
            all_jentries.extend(_read_all_entries(local_jp))
        for wt_archive in all_worktree_archive_dirs():
            wt_jp = wt_archive.parent / "journal.jsonl"
            if wt_jp.exists() and wt_jp.resolve() != local_jp.resolve():
                all_jentries.extend(_read_all_entries(wt_jp))
        j_entries = _dedup_entries(all_jentries)

        # _dedup_entries guarantees one entry per session_id (richest wins)
        journal_by_session = {}
        for e in j_entries:
            if e.session_id:
                journal_by_session[e.session_id] = e

        lines: list[str] = []
        for arc in arcs:
            # Header
            topic = arc.get("topic", "unknown")
            ds = arc["date_start"][:10] if arc["date_start"] else "?"
            de = arc["date_end"][:10] if arc["date_end"] else "?"
            n_sessions = len(arc.get("session_ids", []))
            header = f"=== {topic} ({ds} -- {de}, {n_sessions} session(s)) ==="
            lines.append(header)

            # Tags
            tags = arc.get("tags", [])
            if tags:
                lines.append(f"Tags: {', '.join(tags)}")

            # Session details
            for sid in arc.get("session_ids", []):
                entry = journal_by_session.get(sid)
                if entry:
                    date = entry.timestamp[:10] if entry.timestamp else "?"
                    raw_focus = strip_system_artifacts(entry.focus) if entry.focus else ""
                    focus = raw_focus[:80] if raw_focus else "(no focus)"
                    lines.append(f"  {date} {sid[:8]}  {focus}")
                else:
                    lines.append(f"  {sid[:8]}  (no journal entry)")
            lines.append("")

        return "\n".join(lines).rstrip()
    except Exception as exc:
        return f"Timeline query failed: {exc}"


# The channel store preamble last printed by recall_channel in this process.
_last_store_preamble: str | None = None

# Mention ids recall_channel results have already printed in full.
_shown_mentions: set[str] = set()

# Mention ids this session has read (read_message) or answered (a post naming
# the id): recall_channel results no longer list them at all.
_cleared_mentions: set[str] = set()

_MESSAGE_ID_RE = re.compile(r"\bm_[0-9a-f]{8}\b")


def _clear_mentions_from(action: str, message: str | None, result: str) -> None:
    """Record mention ids a successful read_message or post has dealt with."""
    if action == "read_message" and result.startswith("## #"):
        _cleared_mentions.add(message.strip())
    elif action == "post" and message:
        _cleared_mentions.update(_MESSAGE_ID_RE.findall(message))


def recall_channel(
    action: str = "read",
    channel: str = "dev",
    message: str | None = None,
    to: str | None = None,
    target: str | None = None,
    limit: int = 20,
    pin: bool = False,
    name: str | None = None,
    attachments: str | None = None,
    show_pins: bool = True,
    detail: str = "medium",
    msg_type: str | None = None,
    offset: int = 0,
    length: int = 0,
) -> str:
    """Cross-worktree communication channels for multi-agent coordination.

    Channels are append-only JSONL files in the shared .synapt/recall/ directory.
    Any agent (worktree) can post and read messages. No daemon needed.
    State (presence, cursors, pins) is stored in SQLite.

    Args:
        action: "join", "leave", "post", "read", "read_message", "who", "heartbeat", "unread",
                "pin", "directive", "mute", "unmute", "kick", "broadcast",
                "list", "search", "rename", "claim", "unclaim", "intent", "board".
        channel: Channel name (default "dev"). Any name works -- created on first post.
        message: Message body (required for "post", "directive", "broadcast") or message_id for "read_message"/pin actions.
        offset: For "read_message": character offset to start the chunk at (default 0).
        length: For "read_message": chunk size in characters (default 0 = 8,000).
        to: Target agent for "directive" action.
        target: Agent to mute/unmute/kick (agent_id, display name, or griptree name).
        limit: Max messages to return for "read" and max hits for "search" (default 20).
        pin: If True with "post" action, also pin the message. Use pin=False
             for routine posts. Reserve pins for durable reference material.
        name: Display name for this agent (set on join, shown in messages instead of agent ID).
        attachments: Semicolon-separated file paths to attach (copied into channel store on post).
        msg_type: Message type for "post" (status, claim, pr, code, message) or filter for "read".
            Default "message". On read, only messages matching the type are returned.
        show_pins: If False with "read" action, omit pinned messages from output (default True).
            Deprecated — use detail instead.
        detail: Output verbosity level. Controls pins, metadata, and truncation.
            "max"    — all pins, full messages, all metadata (IDs, claims, attachments)
            "high"   — all pins, full messages, message IDs only
            "medium" — full messages, IDs, claims, attachments; pins follow show_pins (default for "read")
            "low"    — no pins, truncated messages (200 chars), with refs for truncated messages
            "min"    — no pins, one-line per message, skip join/leave noise
            Use "low" or "min" for monitoring loops to save context budget.

    Coordination actions:
        claim: Claim a message/task by message_id (prevents duplicate work).
        unclaim: Release a previously claimed message_id.
        intent: Declare intent to create something (message = description of planned work).
    """
    state_store = None
    log_store = None
    root_source = None
    log_source = None
    try:
        from synapt.recall.actions import get_action_registry
        from synapt.recall.channel import (
            _channels_dir,
            _db_path,
            _normalize_channel_name,
            _orphaned_local_channel_store,
            _room_channels_dir,
            _room_map_path,
        )

        registry = get_action_registry()
        root_source = describe_root_source()
        state_store = _db_path().resolve()
        # _db_path is ALWAYS Tier-3 local by design (presence/cursors/pins/
        # mutes stay per-gripspace even when channels are shared); _channels_dir
        # can resolve to the Tier-2 GLOBAL store. So the JSONL log this call
        # actually reads/writes can live in a different directory than the
        # state store just named above -- naming only the state store let a
        # gripspace-local dev.jsonl "look live" after the real log moved to
        # the global path, since nothing in the output ever said
        # the log was elsewhere. Named unconditionally, not only when they
        # diverge: a caller should never have to infer agreement from silence.
        # A room in the shared-room map lives in its mapped store, so the log
        # line names that store and says the map put it there. Resolved before
        # either is set, so a refused mapping never prints the caller's store.
        own_store = _channels_dir().resolve()
        room_store = _room_channels_dir(_normalize_channel_name(channel)).resolve()
        log_store = room_store
        log_source = root_source
        if room_store != own_store:
            log_source = f"room map {_room_map_path()}"
        orphan_dir = _orphaned_local_channel_store()
        orphan_line = ""
        if orphan_dir is not None:
            # A leftover local channels dir can
            # sit beside the live global one, still readable, with no
            # signal it is not the store this call actually used. Named,
            # never deleted -- a human decides what to do with it.
            stale_files = ", ".join(str(p) for p in sorted(orphan_dir.glob("*.jsonl")))
            orphan_line = (
                f"Channel log store (orphaned legacy, not read/written by "
                f"this call): {stale_files}\n"
            )
        result = registry.dispatch(
            action,
            channel=_normalize_channel_name(channel),
            message=message,
            to=to,
            target=target,
            limit=limit,
            pin=pin,
            name=name,
            attachments=attachments,
            show_pins=show_pins,
            detail=detail,
            msg_type=msg_type,
            offset=offset,
            length=length,
        )
        _clear_mentions_from(action, message, result)
        # The store lines cost every call the same bytes while saying
        # nothing new: print them on the first call of the session and again
        # only when what they name changes.
        global _last_store_preamble
        preamble = (
            f"Channel state store: {state_store} (source: {root_source})\n"
            f"Channel log store: {log_store} (source: {log_source})\n"
            f"{orphan_line}"
        )
        if preamble == _last_store_preamble:
            return result
        _last_store_preamble = preamble
        return f"{preamble}{result}"
    except Exception as exc:
        prefix = ""
        if state_store:
            prefix += f"Channel state store: {state_store} (source: {root_source})\n"
        if log_store:
            prefix += f"Channel log store: {log_store} (source: {log_source or root_source})\n"
        return f"{prefix}Channel failed: {exc}"


# ---------------------------------------------------------------------------
# MCP registration
# ---------------------------------------------------------------------------


def _check_version_stale() -> str:
    """Check if installed synapt version differs from what this process loaded.

    Returns a warning string if stale, empty string if current.
    """
    try:
        from importlib.metadata import version as pkg_version
        installed = pkg_version("synapt")
        if installed != _STARTUP_VERSION:
            return (
                f"[synapt] Server running v{_STARTUP_VERSION} but v{installed} is installed. "
                f"Restart the MCP server to pick up changes (/mcp or kill the synapt server process)."
            )
    except Exception:
        pass
    return ""


def _resolved_install_kind() -> str:
    """"editable", "non-editable", or "unknown" for the running synapt install.

    A declared version string does not pin which code ran: an editable
    install's dist-info version can stay unchanged while the linked
    worktree underneath it is repointed -- the incident this whole
    disclosure line exists to make visible without hand diagnosis.
    PEP 660's ``direct_url.json`` is the one place this is
    recorded, under ``dir_info.editable``; a normal (non-editable) install
    either has no ``direct_url.json`` or has one without that key.
    """
    try:
        from importlib.metadata import distribution
        raw = distribution("synapt").read_text("direct_url.json")
        if raw is None:
            return "non-editable"
        data = json.loads(raw)
        return "editable" if data.get("dir_info", {}).get("editable") else "non-editable"
    except Exception:
        return "unknown"


def _resolved_provenance_line() -> str:
    """One line naming the version AND the resolved import location this
    process is actually running -- version alone does not pin which code
    ran (recall#952): under an editable install, the same reported version
    can execute different bytes minutes apart if the linked worktree is
    repointed, silently, with nothing else changed.

    Also names the SOURCE of the resolved gripspace root (env var, a
    persisted marker, or plain walk-up) -- recall#936, item 2's
    marker-persistence follow-on: a reader should be able to see that a
    marker, not a live env var, chose the coordinate this process is using.
    """
    try:
        location = str(Path(_synapt_pkg.__file__).resolve().parent)
    except Exception:
        location = "unknown"
    try:
        root_source = describe_root_source()
    except Exception:
        root_source = "unknown"
    return (
        f"synapt v{_STARTUP_VERSION} — running from {location} "
        f"({_resolved_install_kind()} install) — root: {root_source}"
    )


def _with_provenance(text: str) -> str:
    """Append the resolved-provenance line to a CLI result, same composition
    shape as ``_with_query_freshness`` -- the caller's text is never mutated
    beyond adding this one trailing line."""
    return f"{text}\n\nProvenance: {_resolved_provenance_line()}"


def _check_channel_activity() -> str:
    """Lightweight check for new channel messages since last tool call.

    Uses file mtime comparison instead of reading full JSONL — ~1ms.
    Returns a notification string if new messages exist, empty string otherwise.
    Checks all channel files, not just #dev.
    """
    try:
        from synapt.recall.core import project_data_dir
        channels_dir = project_data_dir() / "channels"
        if not channels_dir.exists():
            return ""

        # Check mtime of all channel JSONL files
        channel_files = sorted(channels_dir.glob("*.jsonl"))
        if not channel_files:
            return ""

        marker = channels_dir / ".last_seen_mtime"
        max_mtime = max(f.stat().st_mtime for f in channel_files)

        if marker.exists():
            last_mtime = float(marker.read_text().strip())
            if max_mtime <= last_mtime:
                return ""  # No new messages

        # New messages detected — count BEFORE updating marker
        from synapt.recall.channel import channel_unread
        counts = channel_unread()
        if counts:
            total = sum(counts.values())
            if total > 0:
                # Update marker only AFTER successful read
                marker.write_text(str(max_mtime))
                channels = ", ".join(f"#{ch}: {n}" for ch, n in sorted(counts.items()) if n > 0)
                return f"[channel] {total} new message(s): {channels}. Use recall_channel(action='unread') to see them."

        # No unread messages — still update marker to avoid re-checking
        marker.write_text(str(max_mtime))
    except Exception:
        pass
    return ""


_solo_mode_until: float = 0.0  # monotonic timestamp when solo check expires


def _is_solo_mode() -> bool:
    """Check if we're the only agent (no channel files exist).

    Cached for 60 seconds — avoids re-checking the filesystem on every
    tool call. In solo sessions, this saves ~19ms per call by skipping
    the directive and channel checks entirely.
    """
    import time as _time
    global _solo_mode_until
    now = _time.monotonic()
    if now < _solo_mode_until:
        return True
    try:
        from synapt.recall.core import project_data_dir
        channels_dir = project_data_dir() / "channels"
        if not channels_dir.exists() or not any(channels_dir.glob("*.jsonl")):
            _solo_mode_until = now + 60.0
            return True
    except Exception:
        pass
    _solo_mode_until = 0.0
    return False


def _directive_suffix() -> str:
    """Check for pending directives, @mentions, channel activity, and version.

    Returns empty string if nothing pending. In solo mode (no channel files),
    skips directive and channel checks entirely (~0ms instead of ~20ms).
    """
    parts = []

    # Skip channel checks in solo mode (#436)
    if not _is_solo_mode():
        try:
            from synapt.recall.channel import check_directives
            result = check_directives(
                shown_mentions=_shown_mentions,
                cleared_mentions=_cleared_mentions,
            )
            if result:
                parts.append(result)
        except Exception:
            pass

        # Lightweight channel activity check (~1ms)
        activity = _check_channel_activity()
        if activity:
            parts.append(activity)

    stale = _check_version_stale()
    if stale:
        parts.append(stale)
    return "\n\n".join(parts)


def _with_directive_check(fn):
    """Wrap a tool function to append pending directives to its result."""
    import functools

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        result = fn(*args, **kwargs)
        suffix = _directive_suffix()
        if suffix and isinstance(result, str):
            return result + "\n\n" + suffix
        return result

    return wrapper


# The pending deferred-exec timer from the most recent recall_reload() call,
# exposed at module level so a test (or a second reload call) can cancel it
# rather than let it fire against an unpatched/unexpected os.execv later.
_pending_reload_timer: "threading.Timer | None" = None


def recall_reload() -> str:
    """Restart the MCP server to pick up code changes after pip install.

    Replaces the current process with a fresh one via os.execv(), a short
    moment after this call returns so its own response reaches the caller
    first. Claude Code does NOT auto-reconnect a stdio MCP child whose
    process is replaced: from an interactive session, run /mcp to
    reconnect after this completes.
    """
    import os
    import sys
    import threading

    global _pending_reload_timer

    stale = _check_version_stale()
    log = logging.getLogger("synapt.recall")
    if stale:
        log.info("Reloading MCP server (v%s -> installed)", _STARTUP_VERSION)
    else:
        log.info("Reloading MCP server (v%s)", _STARTUP_VERSION)

    # Flush any pending DB writes
    _invalidate_cache()

    def _delayed_execv() -> None:
        os.execv(sys.executable, [sys.executable] + sys.argv)

    # Defer the process replacement (measured with a minimal stdio client
    # against the real server): calling os.execv() inline here, before
    # returning, preempted this call's own response — a minimal stdio client
    # timed out waiting for a reply to THIS call, then got an "Invalid
    # request parameters" rejection on its next call, because the fresh
    # process's MCP session was never initialized by that connection and
    # nothing re-initializes it. The stdio pipe itself survives the execv;
    # the MCP session handshake does not, and no client-side auto-reconnect
    # exists to redo it.
    #
    # The timer is a daemon thread and exposed at module level (rather than
    # fired inline in a way a caller cannot observe or cancel) because a
    # caller — the real server or a test — must be able to prevent this
    # scheduled execv from firing after it is no longer wanted; a stray
    # timer firing unpatched os.execv() after a test's mock context has
    # closed replaces the TEST RUNNER's own process, not a fixture.
    timer = threading.Timer(0.2, _delayed_execv)
    timer.daemon = True
    _pending_reload_timer = timer
    timer.start()

    return (
        "Reloading in ~0.2s. This connection will end when the process is "
        "replaced. Claude Code does not auto-reconnect a stdio MCP child: "
        "from an interactive session, run /mcp to reconnect."
    )


# What the tool door says of an error whose text it leaves out, after the error's kind. Our own words.
DOOR_HINT = "its text is left out, as it can hold a network address or a stored text; call the tool again in a moment"
# What the tool door says after a missing module's own text. Our own words.
INSTALL_HINT = "install the package that provides it in the Python this server runs on, then start the server again"


def _door_text(name: str, exc: Exception, arguments_title: str | None) -> str:
    """What a failed tool call replies, from the ToolError FastMCP made of the tool's error (its ``__cause__``).

    FastMCP replies "Error executing tool NAME: " and the error's whole text, and a text can hold anything: a stored
    text SQLite quotes, a proxy address a library could not parse. Shown whole: recall's own refusals (ShownError),
    pydantic's account of the caller's own arguments (an error of the model titled arguments_title, the title of
    the tool's published input schema; another model's error can quote a stored value), and a ToolError with no cause
    (FastMCP's own, such as an unknown tool). SQLite's words are kept as sqlite_error_text gives them, so a lock or a
    full disk is still named. A missing module keeps its name, which the import system writes, and says what to
    install: calling again changes nothing. Any other error, a plugin tool's too, shows its kind and DOOR_HINT.
    """
    from pydantic import ValidationError

    cause = exc.__cause__
    arguments = isinstance(cause, ValidationError) and arguments_title is not None and cause.title == arguments_title
    if cause is None or arguments or isinstance(cause, ShownError):
        return str(exc)
    head = f"Error executing tool {name}: {type(cause).__name__}"
    if isinstance(cause, sqlite3.Error):
        return f"{head}: {sqlite_error_text(cause)}"
    if isinstance(cause, ModuleNotFoundError):
        return f"{head}: {cause}; {INSTALL_HINT}"
    return f"{head} ({DOOR_HINT})"


def _build_validating_fastmcp_class():
    """Build the ``ValidatingFastMCP`` class on first use.

    ``mcp.server.fastmcp`` pulls in a heavy transitive chain (starlette,
    pydantic-settings, sse-starlette, ...) that most importers of this
    module never need -- e.g. the ``recall grep-intercept`` hook imports
    this module for unrelated tool functions on every Bash/Grep tool call,
    and measured 200-300ms slower per invocation (enough to blow its
    published 500ms budget every time) when that import moved to module
    load time. Building the class lazily, on first access of the
    ``ValidatingFastMCP`` module attribute (see ``__getattr__`` below),
    keeps that cost paid only by callers who actually construct a server.
    """
    from mcp.server.fastmcp import FastMCP
    from mcp.server.fastmcp.exceptions import ToolError

    class ValidatingFastMCP(FastMCP):
        """A FastMCP server that rejects an unrecognized tool-call argument
        instead of silently dropping it.

        A tool function never sees a mismatched argument name: FastMCP
        builds a per-tool Pydantic model from the function's signature and
        validates the raw call arguments against that model before the
        function is ever invoked. That model's default is to silently drop
        an unrecognized field, so a caller who misnames a field --
        ``accomplishments`` instead of ``recall_journal``'s real ``done``
        -- gets it discarded before dispatch; the tool then reports success
        with the content simply missing.

        This checks the raw arguments against each tool's own published
        schema (``list_tools()`` / ``Tool.inputSchema``, both part of the
        MCP wire protocol) before delegating to the real dispatch, so it
        needs no access to any FastMCP-internal class -- only the public
        ``call_tool`` method it is overriding and the public ``list_tools``
        it calls. Applies to every tool constructed as part of this server,
        not one hand-picked function: closed by construction, not by a
        per-tool wrapper.

        NOTE: this only takes effect if a ``ValidatingFastMCP`` instance is
        what gets *constructed* -- ``FastMCP.__init__`` binds
        ``self.call_tool`` as the wire handler during ``_setup_handlers()``,
        so patching a plain ``FastMCP`` instance's ``.call_tool`` attribute
        afterward (e.g. inside ``register_tools()``, which receives an
        already-built instance) has no effect; the handler reference was
        already captured at construction time.

        It is also the door every failed call's reply passes, a plugin
        tool's too: ``_door_text`` says what of the error is shown.
        """

        async def call_tool(self, name: str, arguments: dict) -> object:
            tools = await self.list_tools()
            tool = next((t for t in tools if t.name == name), None)
            if tool is not None and tool.inputSchema:
                allowed = set(tool.inputSchema.get("properties", {}).keys())
                unknown = set(arguments) - allowed
                if unknown:
                    raise ToolError(
                        f"Unknown argument(s) for {name}: {sorted(unknown)}. "
                        f"Accepted: {sorted(allowed)}"
                    )
            _call_started()  # counted, so an idle release never drops the index under a call
            try:
                return await super().call_tool(name, arguments)
            except ToolError as exc:
                shown = _door_text(name, exc, (tool.inputSchema or {}).get("title") if tool is not None else None)
            finally:
                _call_finished()
            # Past the except block, so the error the text was cut from is neither chained nor its context.
            raise ToolError(shown)

    return ValidatingFastMCP


def __getattr__(name: str):
    """PEP 562 lazy module attribute -- see ``_build_validating_fastmcp_class``
    for why ``ValidatingFastMCP`` isn't just defined at module level."""
    if name == "ValidatingFastMCP":
        cls = _build_validating_fastmcp_class()
        globals()["ValidatingFastMCP"] = cls
        return cls
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def register_tools(mcp) -> None:
    """Register recall tools on the given FastMCP server instance.

    This allows the unified synapt server to compose recall tools alongside
    repair and watch tools on a single MCP server. Rejecting an unrecognized
    argument is a property of the SERVER instance (see ``ValidatingFastMCP``
    above), not of this registration step -- the caller must construct a
    ``ValidatingFastMCP`` for that protection to take effect.
    """
    mcp.tool()(_on_index_thread(_with_directive_check(recall_search)))
    mcp.tool()(_budgeted_quick(_with_directive_check(recall_quick)))
    mcp.tool()(_on_index_thread(_with_directive_check(recall_files)))
    mcp.tool()(_on_index_thread(_with_directive_check(recall_code)))
    mcp.tool()(_on_index_thread(_with_directive_check(recall_sessions)))
    mcp.tool()(_on_index_thread(_with_directive_check(recall_resume)))
    mcp.tool()(_on_index_thread(_marks_write(recall_build)))
    mcp.tool()(_on_index_thread(recall_build_status))
    mcp.tool()(_on_index_thread(_marks_write(recall_setup)))
    mcp.tool()(_on_index_thread(recall_export))
    mcp.tool()(_on_index_thread(_marks_write(recall_import)))
    mcp.tool()(_on_index_thread(_with_directive_check(recall_stats)))
    mcp.tool()(_on_index_thread(_marks_write(_with_directive_check(recall_journal), read_actions=frozenset({None, "read", "list", "pending"}))))
    mcp.tool()(_on_index_thread(_marks_write(_with_directive_check(recall_save))))
    mcp.tool()(_on_index_thread(_marks_write(recall_sync_memory)))
    mcp.tool()(_on_index_thread(_with_directive_check(recall_remind)))
    mcp.tool()(_on_index_thread(_marks_write(recall_enrich, read_flag="dry_run")))
    mcp.tool()(_on_index_thread(_marks_write(recall_consolidate, read_flag="dry_run")))
    mcp.tool()(_on_index_thread(_marks_write(_with_directive_check(recall_contradict), read_actions=frozenset({"list"}))))
    mcp.tool()(_on_index_thread(_marks_write(_with_directive_check(recall_correct))))
    mcp.tool()(_on_index_thread(_with_directive_check(recall_context)))
    mcp.tool()(_on_index_thread(_with_directive_check(recall_timeline)))
    mcp.tool()(_on_index_thread(_with_directive_check(recall_channel)))
    from synapt.recall.direct import speak_to_agent
    mcp.tool()(_on_index_thread(speak_to_agent))
    mcp.tool()(_on_index_thread(recall_reload))


def _sync_claude_memory_source_on_startup() -> None:
    """Eager sync of this agent's own Claude Code memory directory into a
    recall source, once, at process startup (R3 "Memory Everywhere" first
    fruit). Silent no-op when no gripspace or no ``memory/`` directory
    resolves -- most processes running this server have neither, and that
    is not an error. When a sync DOES run, its receipt is logged once so a
    slow scan is visible rather than felt; nothing here ever blocks or
    fails server startup.

    Deliberately NOT called from ``register_tools()``: several tests call
    ``register_tools(mcp)`` directly against a real FastMCP instance, and
    those must not trigger a real disk scan of whatever memory directory
    happens to exist on the machine running the suite.
    """
    import sys

    try:
        # Under a no-auto-capture the person's memory files are not copied into the index: one line, once a start.
        if (stop := capture_stop()) is not None:
            print(stop.line(), file=sys.stderr)
            return
        from synapt.recall.claude_memory_source import admit_and_index_claude_memory

        started = time.monotonic()
        receipt = admit_and_index_claude_memory()
        if receipt is not None:
            elapsed_ms = int((time.monotonic() - started) * 1000)
            limit_detail = ""
            if receipt.state == "parser_limit_exceeded":
                limit_detail = (
                    f", {receipt.units_attempted or 0} units attempted "
                    f"vs parser_units={receipt.parser_units or 0}"
                )
            print(
                f"[claude_memory] {receipt.state}: "
                f"{receipt.documents_seen or 0} file(s), "
                f"generation {receipt.generation}{limit_detail}, {elapsed_ms}ms",
                file=sys.stderr,
            )
    except Exception:
        pass  # best-effort startup indexing; never block server start


_PRODUCT_VERSION = ""


def _product_version() -> str:
    """The synapt product version for serverInfo — not the MCP SDK's
    (cold-pass finding 5: the SDK reports pkg_version("mcp"), so a cold
    agent's serverInfo said "1.28.1" while stderr said the product's)."""
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version("synapt")
    except PackageNotFoundError:
        from synapt.recall import __version__

        return __version__


try:
    _PRODUCT_VERSION = _product_version()
except Exception:  # pragma: no cover - never block server start on a version probe
    _PRODUCT_VERSION = ""


def _prepare_server_process() -> float:
    """The process setup every server entry runs before it builds anything: CPU by default, torch in
    a child, and the idle interval read (a bad value refuses here, before anything is built). Returns
    the interval; the caller starts the release thread with it just before it runs. Both entries call
    this: `synapt server` (synapt/server.py) is what clients start, and this module's main() is the
    standalone one, so a setup kept in only one of them leaves the other holding its index for life."""
    from synapt.recall.embeddings import set_process_default_device, use_child_embedder

    set_process_default_device("cpu")  # see its docstring; SYNAPT_EMBED_DEVICE still wins
    use_child_embedder(True)  # torch lives in a child that exits when idle, never in this process
    return _idle_release_seconds()


def main():
    """Entry point for standalone synapt-recall-server."""
    interval = _prepare_server_process()
    server = _build_validating_fastmcp_class()(
        "synapt-recall",
        instructions=MCP_INSTRUCTIONS,
    )
    # serverInfo.version: the lowlevel Server falls back to pkg_version("mcp")
    # when its version is unset, which reported the SDK's version, not ours.
    server._mcp_server.version = _PRODUCT_VERSION or _product_version()
    register_tools(server)
    _sync_claude_memory_source_on_startup()
    _start_idle_release(interval)  # last: a main() that stops early leaves no thread behind
    server.run()


if __name__ == "__main__":
    main()

"""SQLite storage backend for the synapt recall index.

Replaces the previous JSON/JSONL file-based storage with a single SQLite
database using WAL mode for concurrent read/write safety and FTS5 for
full-text search.

Schema:
    metadata  — key/value pairs (replaces manifest.json)
    chunks    — one row per transcript chunk (replaces chunks.jsonl)
    chunks_fts — FTS5 virtual table for full-text search over chunks
    knowledge — one row per knowledge node (durable cross-session facts)
    knowledge_fts — FTS5 virtual table for knowledge node search
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import platform
import re
import secrets
import sqlite3
import struct
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import TYPE_CHECKING

from synapt._models._utils import ShownRuntimeError, ShownValueError
from synapt.recall.bm25 import _word_forms, lowered_words, pieces_in
from synapt.recall.progress import ProgressLog, note, phase

if TYPE_CHECKING:
    from synapt.recall.core import TranscriptChunk

logger = logging.getLogger("synapt.recall.storage")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

EMBEDDING_DIM = 384
_EMBEDDING_FMT = f"{EMBEDDING_DIM}f"
_EMBEDDING_BYTES = struct.calcsize(_EMBEDDING_FMT)
# A by-id read puts at most this many ids in one ``IN (...)`` statement. SQLite builds compiled with the historical
# limit of 999 bound variables refuse a longer list, and the callers of such reads are best-effort, so a refusal
# would read as "nothing found" rather than as an error.
_ID_LOOKUP_CHUNK = 500


def _chunk_text_digest(*columns: "str | None") -> bytes:
    """Digest of the stored columns a chunk's embedded text is made from."""
    h = hashlib.sha256()
    for value in columns:
        data = (value or "").encode("utf-8", "surrogatepass")
        h.update(b"%d:" % len(data))
        h.update(data)
    return h.digest()


def vectors_by_chunk_id(conn: sqlite3.Connection) -> "dict[str, tuple[bytes, bytes]]":
    """``{chunk id: (text digest, embedding blob)}`` for every embedded chunk in *conn*."""
    rows = conn.execute(
        "SELECT id, user_text, assistant_text, tool_content, tools_used, files_touched, date_text, embedding "
        "FROM chunks WHERE embedding IS NOT NULL"
    )
    return {r[0]: (_chunk_text_digest(r[1], r[2], r[3], r[4], r[5], r[6]), r[7]) for r in rows}


# The content hash reads the chunks newest first: ORDER BY timestamp DESC, rowid DESC. A flat store keeps its chunks
# newest first by rowid, so that order is its order on disk. A publish writes each shard oldest first with new rowids,
# and there the timestamp index walks the table backwards, which on a cold disk read at a fifth of the speed of a
# forward walk. (A split keeps the flat store's rowids, newest first, and is read by the query, as before.)
# The hash of such a store reads ranges of this many rowids from the last, each forward, and turns each range round.
_HASH_RANGE = 256
_HASH_COLUMNS = "timestamp, rowid, id, user_text, assistant_text, tool_content"
_ROWID_MIN = -(2**63)


class _ReadByQuery(Exception):
    """The rowid ranges would not give the hash's order, or nothing to gain; the hash reads through the query."""


def _walk_bounds(conn: sqlite3.Connection) -> "tuple[int, int] | None":
    """The first and last rowid of a store kept oldest first, None for an empty one; raises ``_ReadByQuery`` for a
    store kept newest first, a timestamp that is not text at either end, or a timestamp column with its own collation."""
    table = conn.execute("SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'chunks'").fetchone()
    if table is None or "collate" in (table[0] or "").lower():
        raise _ReadByQuery
    low, high = conn.execute("SELECT min(rowid), max(rowid) FROM chunks").fetchone()
    if low is None:
        return None
    first = conn.execute("SELECT timestamp FROM chunks WHERE rowid = ?", (low,)).fetchone()[0]
    last = conn.execute("SELECT timestamp FROM chunks WHERE rowid = ?", (high,)).fetchone()[0]
    if type(first) is not str or type(last) is not str or first > last:
        raise _ReadByQuery
    return low, high


def _chunks_newest_first(conn: sqlite3.Connection, span: int | None = None):
    """Yield ``(timestamp, rowid, id, user_text, assistant_text, tool_content)`` of a store kept oldest first.

    The same rows in the same order as ``ORDER BY timestamp DESC, rowid DESC``, read in rowid ranges from the
    last. Raises ``_ReadByQuery`` before the first range for a store kept newest first, a timestamp that is not
    text at either end, or a timestamp column with its own collation; and as soon as a row would come out of
    the query's order (a timestamp newer than the row after it, or not text). Rows already yielded are then
    worthless to the caller.

    All ranges are read in one read transaction, so they see one snapshot of the store, as one query does.
    """
    span = span or _HASH_RANGE
    own = not conn.in_transaction
    if own:
        conn.execute("BEGIN")
    try:
        bounds = _walk_bounds(conn)
        if bounds is None:
            return
        low, high = bounds
        select = f"SELECT {_HASH_COLUMNS} FROM chunks WHERE rowid >= ? AND rowid <= ? ORDER BY rowid"
        prev = None
        end = high
        while end is not None:
            start = max(end - span + 1, _ROWID_MIN)
            for row in reversed(conn.execute(select, (start, end)).fetchall()):
                ts = row[0]
                if type(ts) is not str or (prev is not None and ts > prev):
                    raise _ReadByQuery
                yield row
                prev = ts
            # The next range ends at the next rowid that is there, so a gap wider than a range is stepped over.
            end = None if start == _ROWID_MIN else conn.execute(
                "SELECT max(rowid) FROM chunks WHERE rowid < ?", (start,)).fetchone()[0]
    finally:
        if own:
            conn.rollback()


def _chunk_content_digest(rows) -> str:
    """The content hash of chunk rows already in the hash's order; the last four columns are id and the texts."""
    h = hashlib.sha256()
    for row in rows:
        chunk_id, user_text, assistant_text, tool_content = row[-4:]
        h.update(f"{chunk_id}|{user_text or ''}|{assistant_text or ''}|{tool_content or ''}\n".encode())
    return h.hexdigest()[:16]


def pack_embedding(embedding: "list[float]") -> bytes:
    """Pack ONE embedding into the store's fixed-width blob.

    THE SINGLE PLACE THE WIDTH IS APPLIED. Every write path goes through here,
    so the width a store can hold is expressed once instead of restated at each
    call site -- which is what let a second write path keep its own copy.

    Raises ``struct.error`` when the vector is not EMBEDDING_DIM wide. That is
    the failure a caller validating BEFORE an irreversible write depends on: an
    embedding provider whose width is not the store's SUCCEEDS at producing a
    vector, so this is the step that has to reject it.
    """
    return struct.pack(_EMBEDDING_FMT, *embedding)
_SCHEMA_OPEN_RETRY_SECONDS = 5.0
_SCHEMA_OPEN_RETRY_INTERVAL_SECONDS = 0.025

# FTS5 column weights for bm25():
#   user_text, assistant_text, tools_used, files_touched, tool_content, date_text
_FTS_WEIGHTS = "1.0, 1.5, 2.0, 2.0, 1.5, 3.0"


def _names_beside(session_ids: set[str], tail_db, base_dbs) -> dict[str, str]:  # noqa: ANN001
    from synapt.recall.core import _short_sid

    prefixes = {_short_sid(session_id) for session_id in session_ids}
    names: dict[str, str] = {}
    for db, table in [(tail_db, "query_tail_chunks"), *((db, "chunks") for db in base_dbs)]:
        beside = {sid for sid in db.session_ids(table) if _short_sid(sid) in prefixes}
        names.update(db.turn_names(beside, table))
    return names


def query_tail_source_key(session_id: str, path: Path) -> str:
    """Bind a query-tail cursor to one concrete transcript generation."""
    stat = path.stat()
    identity = (
        f"{session_id}\0{path.resolve()}\0"
        f"{getattr(stat, 'st_dev', 0)}\0{getattr(stat, 'st_ino', 0)}"
    )
    return hashlib.sha256(identity.encode()).hexdigest()


def query_tail_turn_digest(
    user_text: str, assistant_text: str, timestamp: str
) -> str:
    """Content identity for one turn, for coverage BY CONTENT.

    The timestamp is in the digest deliberately. Measured on the live store
    2026-09-30 (35,373 overlay rows against a 234,115-chunk base): dropping it
    merges 96 rows that are distinct turns, and of the 222 rows it would newly
    count as covered, ALL 222 are a DIFFERENT turn whose ``user_text``
    coincides -- zero are a genuine turn recorded at a different time. A false
    "covered" authorises ``clear_query_tail``, which DELETEs, so the digest
    takes the conservative side of that trade.
    """
    digest = hashlib.sha256()
    for part in (user_text or "", assistant_text or "", timestamp or ""):
        digest.update(part.encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()[:16]


def query_tail_coverage_complete(
    overlay_turns: list, base_digests: set, suppresses_base: bool = False
) -> bool:
    """True when the base can prove it absorbed the overlay -- BY CONTENT.

    The decision, shared by both stores. The source key and the indexed extent
    are both proxies for this question -- the key because it hashes ``st_ino``,
    so a compaction rewrite breaks it permanently while leaving the content
    covered.

    THREE CONDITIONS, and the last two were each found by a reader rather than
    by reasoning about them:

    1. Every overlay turn is present in the base by digest.
    2. **The overlay is NOT EMPTY.** ``all([])`` is True, so a zero-row overlay
       would read as covered. An empty overlay is not evidence that anything was
       absorbed.
    3. **For a suppressing overlay, the base holds NOTHING the overlay does
       not.** Coverage proves the base has what the overlay carries; it says
       nothing about what the overlay was HIDING, and hiding stale base rows is
       exactly a suppressing overlay's job. Retiring on coverage alone un-hides
       them -- the ``latest_projected_timestamp`` comparison in the old gate was
       carrying this, so it was NOT subsumed by the digest.

    DELIBERATE, SO IT IS NOT READ AS AN OVERSIGHT: when ONE session has TWO
    suppressing generations, each fails condition 3 against a base the other has
    already replaced, so both survive. The alternative is retiring one and
    un-hiding what the other was hiding, which is the defect 3 exists to stop.
    The cost is a session whose overlays both persist until the base catches up
    on its own -- the safe direction, and it is stated here rather than left for
    a reader to infer from the code.
    """
    if not overlay_turns:
        return False
    overlay = {
        query_tail_turn_digest(chunk.user_text, chunk.assistant_text, chunk.timestamp)
        for chunk in overlay_turns
    }
    if not overlay <= base_digests:
        return False
    if suppresses_base and not base_digests <= overlay:
        return False
    return True


_SCHEMA_SQL = """\
CREATE TABLE IF NOT EXISTS metadata (
    key TEXT PRIMARY KEY,
    value TEXT
);

CREATE TABLE IF NOT EXISTS chunks (
    rowid INTEGER PRIMARY KEY AUTOINCREMENT,
    id TEXT UNIQUE NOT NULL,
    session_id TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    turn_index INTEGER NOT NULL,
    user_text TEXT NOT NULL DEFAULT '',
    assistant_text TEXT NOT NULL DEFAULT '',
    tools_used TEXT NOT NULL DEFAULT '',
    files_touched TEXT NOT NULL DEFAULT '',
    tool_content TEXT NOT NULL DEFAULT '',
    date_text TEXT NOT NULL DEFAULT '',
    transcript_path TEXT NOT NULL DEFAULT '',
    byte_offset INTEGER NOT NULL DEFAULT -1,
    byte_length INTEGER NOT NULL DEFAULT 0,
    agent_id TEXT,
    embedding BLOB
);

CREATE INDEX IF NOT EXISTS idx_chunks_session ON chunks(session_id);
CREATE INDEX IF NOT EXISTS idx_chunks_timestamp ON chunks(timestamp);

CREATE TABLE IF NOT EXISTS knowledge (
    rowid INTEGER PRIMARY KEY AUTOINCREMENT,
    id TEXT UNIQUE NOT NULL,
    content TEXT NOT NULL,
    category TEXT NOT NULL DEFAULT '',
    confidence REAL NOT NULL DEFAULT 0.5,
    source_sessions TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'active',
    superseded_by TEXT NOT NULL DEFAULT '',
    contradiction_note TEXT NOT NULL DEFAULT '',
    tags TEXT NOT NULL DEFAULT '[]',
    valid_from TEXT,            -- ISO 8601: when this became true (NULL = since first observation)
    valid_until TEXT,           -- ISO 8601: when this stopped being true (NULL = still current)
    version INTEGER NOT NULL DEFAULT 1,
    lineage_id TEXT NOT NULL DEFAULT '',  -- shared ID across versions of the same fact
    embedding BLOB
);

CREATE TABLE IF NOT EXISTS pending_contradictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    old_node_id TEXT,                                    -- NULL for free-text claims
    new_content TEXT NOT NULL,
    category TEXT NOT NULL DEFAULT '',
    reason TEXT NOT NULL DEFAULT '',
    source_sessions TEXT NOT NULL DEFAULT '[]',
    detected_at TEXT NOT NULL,
    detected_by TEXT NOT NULL DEFAULT 'co-retrieval',  -- 'co-retrieval', 'consolidation', 'manual'
    status TEXT NOT NULL DEFAULT 'pending',             -- 'pending', 'confirmed', 'dismissed'
    resolved_at TEXT,
    claim_text TEXT,                                     -- free-text claim for manual contradictions
    valid_from TEXT,            -- ISO 8601: candidate's temporal bound, carried through to confirm
    valid_until TEXT,           -- ISO 8601: candidate's temporal bound, carried through to confirm
    new_node_id TEXT            -- Fix B (internal design spec, section 10.3): id of an
                                 -- ALREADY-MATERIALIZED
                                 -- contested candidate node, when the row came from the contest
                                 -- path rather than a text-only queued claim. NULL for every other
                                 -- caller (co-retrieval, consolidation contradict, manual flag) --
                                 -- resolution promotes this node instead of creating a new one from
                                 -- new_content, avoiding the orphan/duplicate _apply_supersession
                                 -- would otherwise create.
);

CREATE INDEX IF NOT EXISTS idx_knowledge_status ON knowledge(status);

CREATE TABLE IF NOT EXISTS clusters (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    cluster_id  TEXT UNIQUE NOT NULL,
    topic       TEXT NOT NULL,
    search_text TEXT NOT NULL DEFAULT '',  -- topic + member chunk keywords for FTS
    cluster_type TEXT NOT NULL DEFAULT 'topic',
    session_ids TEXT NOT NULL DEFAULT '[]',
    branch      TEXT,
    date_start  TEXT,
    date_end    TEXT,
    chunk_count INTEGER NOT NULL DEFAULT 0,
    status      TEXT NOT NULL DEFAULT 'active',
    durability  TEXT NOT NULL DEFAULT '',  -- durable|ephemeral|mixed (empty = unclassified)
    tags        TEXT NOT NULL DEFAULT '[]',
    created_at  TEXT NOT NULL,
    updated_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS cluster_summaries (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    cluster_id   TEXT UNIQUE NOT NULL,
    summary      TEXT NOT NULL,
    method       TEXT NOT NULL DEFAULT 'concat',
    token_count  INTEGER,
    content_hash TEXT,
    created_at   TEXT NOT NULL,
    stale        INTEGER NOT NULL DEFAULT 0
);

-- Join table for cluster membership. No REFERENCES constraints because
-- PRAGMA foreign_keys is OFF (SQLite default) and clustering is fully
-- rebuilt on every recall build — orphans are impossible in practice.
--
-- run_id is NULL for ordinary self-batch clustering (the
-- table's original rows -- a full rebuild replaces them wholesale, so
-- there is nothing to undo by run) and set ONLY for rows written by
-- merge_chunks_into_cluster(). A live-store incident recovered a bad
-- merge's rows by their shared added_at TIMESTAMP because no run_id
-- existed to key on -- correct that time only because one write call
-- produces one timestamp for every row, which is not guaranteed in
-- general (clock resolution, or a future caller batching differently).
-- run_id is deliberate identity for exactly this recovery, not a
-- coincidence of implementation.
CREATE TABLE IF NOT EXISTS cluster_chunks (
    cluster_id  TEXT NOT NULL,
    chunk_id    TEXT NOT NULL,
    added_at    TEXT NOT NULL,
    run_id      TEXT,
    PRIMARY KEY (cluster_id, chunk_id)
);

CREATE INDEX IF NOT EXISTS idx_cluster_chunks_chunk ON cluster_chunks(chunk_id);
CREATE INDEX IF NOT EXISTS idx_clusters_status ON clusters(status);

-- recall#435's recluster maintenance op reselects the same
-- stale chunks every run when they fail to reach MIN_CLUSTER_SIZE (measured
-- on the real store: 98.9% batch overlap between consecutive runs). This
-- table records which chunks a recluster run has already tried, so batch
-- selection can prefer never-tried chunks first. One row per chunk_id --
-- INSERT OR REPLACE on a repeat attempt, never deleted: a chunk that later
-- clusters is excluded from the stale query entirely and will never be
-- selected again, so its (now-inert) attempt row needs no cleanup.
CREATE TABLE IF NOT EXISTS recluster_attempts (
    chunk_id     TEXT PRIMARY KEY,
    attempted_at TEXT NOT NULL,
    run_id       TEXT NOT NULL
);

-- recall#435 follow-on: a bounded, persisted per-cluster token signature
-- (top N tokens by WITHIN-cluster document frequency), so a stale chunk can
-- be compared against what a cluster is ACTUALLY about instead of a
-- truncated raw-text search_text sample (measured: search_text averages
-- 121 chars, ~10-35 content tokens, versus a chunk's own 100-200 -- Jaccard
-- against that size mismatch dilutes real overlap below any sane
-- threshold). One row per cluster_id, INSERT OR REPLACE -- a cluster whose
-- membership changes gets a fresh signature computed from its current
-- members, never an incremental patch.
CREATE TABLE IF NOT EXISTS cluster_token_signatures (
    cluster_id  TEXT PRIMARY KEY,
    tokens      TEXT NOT NULL,  -- JSON list, top N by document frequency
    updated_at  TEXT NOT NULL
);

-- Access tracking tables for adaptive memory (Phase 2).
-- access_log is append-only: every returned search result or drill-down is
-- recorded.  access_stats is a materialized aggregate updated on each access
-- (nothing rebuilds it from the log).  Both live in access.db (_access_conn).

CREATE TABLE IF NOT EXISTS access_log (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    item_type   TEXT NOT NULL,          -- 'chunk', 'cluster', 'knowledge'
    item_id     TEXT NOT NULL,          -- chunk id, cluster_id, or knowledge node id
    query       TEXT NOT NULL DEFAULT '',
    score       REAL NOT NULL DEFAULT 0.0,
    session_id  TEXT NOT NULL DEFAULT '',
    context     TEXT NOT NULL DEFAULT 'search',  -- 'search', 'context', 'hook'
    created_at  TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_access_log_item
    ON access_log(item_type, item_id);
CREATE INDEX IF NOT EXISTS idx_access_log_created
    ON access_log(created_at);

CREATE TABLE IF NOT EXISTS access_stats (
    item_type         TEXT NOT NULL,
    item_id           TEXT NOT NULL,
    access_count      INTEGER NOT NULL DEFAULT 0,  -- total accesses (search + context + hook)
    explicit_count    INTEGER NOT NULL DEFAULT 0,  -- user-initiated (search + context), not hook
    weighted_count    REAL NOT NULL DEFAULT 0.0,    -- relevance-weighted explicit access sum
    last_accessed     TEXT NOT NULL,
    first_accessed    TEXT NOT NULL,
    promotion_tier    TEXT NOT NULL DEFAULT 'raw',  -- raw|clustered|summarized|promoted|knowledge
    distinct_sessions INTEGER NOT NULL DEFAULT 0,
    distinct_queries  INTEGER NOT NULL DEFAULT 0,
    decay_score       REAL NOT NULL DEFAULT 1.0,   -- 0.0-1.0, recomputed during build
    PRIMARY KEY (item_type, item_id)
);

-- Cross-session threading: pre-computed nearest-neighbor links between
-- chunks in different sessions.  Built during recall build; used at query
-- time to expand results with related chunks from underrepresented sessions.
CREATE TABLE IF NOT EXISTS chunk_links (
    source_id TEXT NOT NULL,
    target_id TEXT NOT NULL,
    similarity REAL NOT NULL,
    PRIMARY KEY (source_id, target_id)
);

CREATE INDEX IF NOT EXISTS idx_chunk_links_source ON chunk_links(source_id);

CREATE TABLE IF NOT EXISTS access_log_archive (
    item_type    TEXT NOT NULL,
    item_id      TEXT NOT NULL,
    date         TEXT NOT NULL,          -- ISO date (YYYY-MM-DD)
    access_count INTEGER NOT NULL,
    avg_score    REAL NOT NULL DEFAULT 0.0,
    queries      TEXT NOT NULL DEFAULT '[]',  -- JSON array of distinct queries
    PRIMARY KEY (item_type, item_id, date)
);
"""

_ACCESS_SCHEMA_SQL = ";".join(
    stmt for stmt in _SCHEMA_SQL.split(";")
    if re.search(r"(EXISTS|ON) (access_log|access_stats|access_log_archive)\b", stmt)
) + ";" + """
CREATE TABLE IF NOT EXISTS access_moves (
    move_id     TEXT PRIMARY KEY,
    log_max     INTEGER NOT NULL,   -- max index.db rowid read, per source table
    stats_max   INTEGER NOT NULL,
    archive_max INTEGER NOT NULL,
    done        INTEGER NOT NULL DEFAULT 0
);
-- What a move copied from each index.db stats row, so a resume merges only
-- what changed after the copy. Dropped when the move finishes.
CREATE TABLE IF NOT EXISTS access_move_stats (
    move_id        TEXT NOT NULL,
    src_rowid      INTEGER NOT NULL,
    item_type      TEXT NOT NULL,
    item_id        TEXT NOT NULL,
    access_count   INTEGER,
    explicit_count INTEGER,
    weighted_count REAL,
    first_accessed TEXT,
    last_accessed  TEXT,
    PRIMARY KEY (move_id, src_rowid)
);"""

_ACCESS_TABLES = ("access_log", "access_stats", "access_log_archive")

# Two parts of one archive day meet on a second roll-up or a move: the counts
# add, the average is weighted by count, and the query lists join. A list
# that is not JSON counts as no list, so it never stops a store from opening.
_ARCHIVE_DAY_JOIN = (
    "ON CONFLICT(item_type, item_id, date) DO UPDATE SET "
    "avg_score = (avg_score * access_count + excluded.avg_score * "
    "excluded.access_count) / MAX(1, access_count + excluded.access_count), "
    "access_count = access_count + excluded.access_count, "
    "queries = (SELECT JSON_GROUP_ARRAY(DISTINCT value) FROM ("
    "SELECT value FROM JSON_EACH(CASE WHEN JSON_VALID(access_log_archive.queries) "
    "THEN access_log_archive.queries ELSE '[]' END) UNION ALL "
    "SELECT value FROM JSON_EACH(CASE WHEN JSON_VALID(excluded.queries) "
    "THEN excluded.queries ELSE '[]' END)))"
)
_STATS_COUNTS = ("access_count", "explicit_count", "weighted_count")
_TIER_RANK = {"raw": 0, "clustered": 1, "summarized": 2, "promoted": 3, "knowledge": 4}


def _decay_from(last_accessed: str, half_life_days: float = 30.0) -> float:
    """decay = 2^(-days_since_last_access / half_life), capped at 1.0."""
    try:
        last = datetime.fromisoformat(last_accessed.replace("Z", "+00:00"))
        if last.tzinfo is None:
            last = last.replace(tzinfo=timezone.utc)
        days_since = (datetime.now(timezone.utc) - last).total_seconds() / 86400
        if half_life_days <= 0:
            return 1.0
        return min(1.0, 2.0 ** (-days_since / half_life_days))
    except (ValueError, TypeError, ZeroDivisionError, AttributeError):
        return 1.0


def _inode(path: Path) -> int | None:
    try:
        return os.stat(path).st_ino
    except OSError:
        return None


@contextlib.contextmanager
def _access_migrate_lock(index_path: Path | str):
    """Exclusive access.migrate.lock beside the store, held for one move (fcntl on Unix, msvcrt on Windows)."""
    from ._filelock import lock_exclusive

    with open(Path(index_path).parent / "access.migrate.lock", "a+b") as f:
        lock_exclusive(f)
        yield


# NTFS journals the rename, and Windows cannot open a directory with os.open.
_FSYNC_DIRS = os.name != "nt"


def _create_access_db(path: Path) -> None:
    """Write the schema to a unique tmp name, fsync, then rename into place."""
    tmp = path.with_name(f"access.db.tmp.{os.getpid()}.{secrets.token_hex(6)}")
    conn = sqlite3.connect(str(tmp))
    try:
        conn.executescript(_ACCESS_SCHEMA_SQL)
        conn.commit()
    finally:
        conn.close()
    fd = os.open(str(tmp), os.O_RDWR | getattr(os, "O_BINARY", 0))
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    os.replace(tmp, path)
    if _FSYNC_DIRS:
        dfd = os.open(str(path.parent), os.O_RDONLY)
        try:
            os.fsync(dfd)
        finally:
            os.close(dfd)


def _access_conn(index_path: Path | str, *, locked: bool = False) -> sqlite3.Connection:
    """Open access.db beside index.db, creating it if missing.

    Access writes land here so they never touch index.db or its -wal, which
    the server's cache stamp watches.  Creation runs under the migration lock
    (``locked`` says the caller already holds it).
    """
    path = Path(index_path).parent / "access.db"
    if not path.exists():
        if locked:
            _create_access_db(path)
        else:
            with _access_migrate_lock(index_path):
                if not path.exists():
                    _create_access_db(path)
    conn = sqlite3.connect(str(path), timeout=5.0)
    try:
        conn.execute("PRAGMA busy_timeout=30000")
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.row_factory = sqlite3.Row
        conn.executescript(_ACCESS_SCHEMA_SQL)
    except BaseException:
        # A damaged file raises here. Windows does not rename a folder while a file in it is open.
        conn.close()
        raise
    return conn


# FTS5 table + sync triggers (created separately since IF NOT EXISTS
# doesn't work for virtual tables — we check first).
_FTS_TABLE_SQL = """\
CREATE VIRTUAL TABLE chunks_fts USING fts5(
    user_text, assistant_text, tools_used, files_touched, tool_content, date_text,
    content=chunks,
    content_rowid=rowid,
    tokenize="porter unicode61 tokenchars '._+'"
);
"""

# Triggers are separated so they can be re-created independently
# (e.g., after a crash during save_chunks drops chunks_ad).
_FTS_TRIGGERS_SQL = """\
CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
    INSERT INTO chunks_fts(rowid, user_text, assistant_text, tools_used, files_touched, tool_content, date_text)
    VALUES (new.rowid, new.user_text, new.assistant_text, new.tools_used, new.files_touched, new.tool_content, new.date_text);
END;

CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, user_text, assistant_text, tools_used, files_touched, tool_content, date_text)
    VALUES ('delete', old.rowid, old.user_text, old.assistant_text, old.tools_used, old.files_touched, old.tool_content, old.date_text);
END;

CREATE TRIGGER IF NOT EXISTS chunks_au AFTER UPDATE OF user_text, assistant_text, tools_used, files_touched, tool_content, date_text ON chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, user_text, assistant_text, tools_used, files_touched, tool_content, date_text)
    VALUES ('delete', old.rowid, old.user_text, old.assistant_text, old.tools_used, old.files_touched, old.tool_content, old.date_text);
    INSERT INTO chunks_fts(rowid, user_text, assistant_text, tools_used, files_touched, tool_content, date_text)
    VALUES (new.rowid, new.user_text, new.assistant_text, new.tools_used, new.files_touched, new.tool_content, new.date_text);
END;
"""

_QUERY_TAIL_SCHEMA_SQL = """\
CREATE TABLE IF NOT EXISTS query_tail_chunks (
    rowid INTEGER PRIMARY KEY AUTOINCREMENT,
    id TEXT UNIQUE NOT NULL,
    source_key TEXT NOT NULL,
    session_id TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    turn_index INTEGER NOT NULL,
    user_text TEXT NOT NULL DEFAULT '',
    assistant_text TEXT NOT NULL DEFAULT '',
    tools_used TEXT NOT NULL DEFAULT '',
    files_touched TEXT NOT NULL DEFAULT '',
    tool_content TEXT NOT NULL DEFAULT '',
    date_text TEXT NOT NULL DEFAULT '',
    transcript_path TEXT NOT NULL DEFAULT '',
    byte_offset INTEGER NOT NULL,
    byte_length INTEGER NOT NULL DEFAULT 0,
    agent_id TEXT
);
CREATE INDEX IF NOT EXISTS idx_query_tail_source_offset
    ON query_tail_chunks(source_key, byte_offset);
CREATE INDEX IF NOT EXISTS idx_query_tail_session
    ON query_tail_chunks(session_id);

CREATE TABLE IF NOT EXISTS query_tail_cursors (
    source_key TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    transcript_path TEXT NOT NULL,
    observed_complete_offset INTEGER NOT NULL,
    rewind_offset INTEGER NOT NULL,
    rewind_turn_index INTEGER NOT NULL,
    source_size INTEGER NOT NULL,
    source_mtime_ns INTEGER NOT NULL,
    observed_prefix_sha256 TEXT NOT NULL DEFAULT '',
    suppresses_base INTEGER NOT NULL DEFAULT 0,
    latest_projected_timestamp TEXT NOT NULL DEFAULT '',
    last_attempt_at TEXT NOT NULL,
    last_success_at TEXT NOT NULL,
    turn_numbers_proven INTEGER NOT NULL DEFAULT 0
);
"""

# R3.1: caches ShardedRecallDB.session_overview()'s per-shard result, keyed on
# the immutable generation identity (generations.py: shards are never mutated
# in place once a generation is published) plus a schema_version constant so
# a session_overview() shape change can never read an older blob as current.
# No (size, mtime) fallback -- Stromus's ruling 2026-09-09: a store with no
# generation identity (the legacy flat layout) is not cached at all and pays
# the uncached cost, same as before this existed.
_SHARD_OVERVIEW_CACHE_SCHEMA_SQL = """\
CREATE TABLE IF NOT EXISTS shard_overview_cache (
    generation_name TEXT NOT NULL,
    shard_name TEXT NOT NULL,
    schema_version INTEGER NOT NULL,
    overview_json TEXT NOT NULL,
    PRIMARY KEY (generation_name, shard_name, schema_version)
);
"""

# Bump whenever session_overview()'s returned per-session dict gains, drops,
# or renames a field -- an old cached blob under a stale version is never
# read as current (the schema_version column is part of the cache key).
# 2: entries written before the generation's name was taken with the shards it names may stand under the wrong
# generation's name (a build that published between the open and the overview); none of them is read again.
SHARD_OVERVIEW_CACHE_SCHEMA_VERSION = 2


def prune_cached_shard_overviews(index_db_path: Path, generation_names: list[str]) -> int:
    """Delete cached ``session_overview()`` rows for generations that are gone.

    The cache key includes ``generation_name``, so collecting a generation's
    DIRECTORY does not touch its rows. Without this, one dead generation's rows
    survive every rebuild, and the code's own comment says a rebuild happens
    every session start. Measured 2026-09-27 (R3.1): five rebuilds bounded the
    directories to two while the cache still named five generations, three of
    them gone, with the live rows present as the control.

    Called by ``rebuild_and_publish`` with exactly the names
    ``gc_old_generations`` returned, so the prune is scoped to generations that
    no longer exist on disk rather than to anything age-based.

    Courtesy, never a dependency -- the same rule the cache accessors carry: the
    table may not exist at all, and index.db may be read-only or busy behind an
    active build. Every failure degrades to "the rows stay until the next
    rebuild", never to an error in the caller. The scope is ``DatabaseError`` and
    not ``OperationalError``: a file that is not a database at all raises the
    PARENT (measured: "file is not a database"), which an ``OperationalError``
    handler misses. Returns the number of names the
    DELETE named, so a test can assert it without depending on row counts; a
    missing table returns 0, which is also the honest "it did not actually run"
    signal.
    """
    names = [name for name in generation_names if name]
    if not names:
        return 0
    try:
        conn = sqlite3.connect(str(index_db_path), timeout=0.5)
        try:
            conn.execute("PRAGMA busy_timeout=500")
            placeholders = ",".join("?" * len(names))
            conn.execute(
                f"DELETE FROM shard_overview_cache WHERE generation_name IN ({placeholders})",
                names,
            )
            conn.commit()
        finally:
            conn.close()
    except sqlite3.DatabaseError:
        return 0
    return len(names)


def _serialize_shard_overview(overview: dict[str, dict]) -> str:
    """JSON-encode session_overview()'s return shape for the cache.

    ``activity`` is a real ``(int, str)`` tuple (compared with plain
    ``max()`` by callers) and ``agent_ids`` a ``frozenset`` — neither is
    JSON-native, so both are converted here and restored by
    ``_deserialize_shard_overview`` on the way back, keeping the
    round-tripped value type-identical to the uncached result, not merely
    JSON-identical.
    """
    return json.dumps(
        {
            session_id: {
                **{k: v for k, v in entry.items() if k not in ("activity", "agent_ids")},
                "activity": list(entry["activity"]),
                "agent_ids": sorted(entry["agent_ids"]),
            }
            for session_id, entry in overview.items()
        },
        sort_keys=True,
    )


def _deserialize_shard_overview(blob: str) -> dict[str, dict]:
    raw = json.loads(blob)
    return {
        session_id: {
            **{k: v for k, v in entry.items() if k not in ("activity", "agent_ids")},
            "activity": tuple(entry["activity"]),
            "agent_ids": frozenset(entry["agent_ids"]),
        }
        for session_id, entry in raw.items()
    }


_QUERY_TAIL_FTS_TABLE_SQL = """\
CREATE VIRTUAL TABLE query_tail_fts USING fts5(
    user_text, assistant_text, tools_used, files_touched, tool_content, date_text,
    content=query_tail_chunks,
    content_rowid=rowid,
    tokenize="porter unicode61 tokenchars '._+'"
);
"""

_QUERY_TAIL_FTS_TRIGGERS_SQL = """\
CREATE TRIGGER IF NOT EXISTS query_tail_ai AFTER INSERT ON query_tail_chunks BEGIN
    INSERT INTO query_tail_fts(rowid, user_text, assistant_text, tools_used, files_touched, tool_content, date_text)
    VALUES (new.rowid, new.user_text, new.assistant_text, new.tools_used, new.files_touched, new.tool_content, new.date_text);
END;

CREATE TRIGGER IF NOT EXISTS query_tail_ad AFTER DELETE ON query_tail_chunks BEGIN
    INSERT INTO query_tail_fts(query_tail_fts, rowid, user_text, assistant_text, tools_used, files_touched, tool_content, date_text)
    VALUES ('delete', old.rowid, old.user_text, old.assistant_text, old.tools_used, old.files_touched, old.tool_content, old.date_text);
END;

CREATE TRIGGER IF NOT EXISTS query_tail_au AFTER UPDATE OF user_text, assistant_text, tools_used, files_touched, tool_content, date_text ON query_tail_chunks BEGIN
    INSERT INTO query_tail_fts(query_tail_fts, rowid, user_text, assistant_text, tools_used, files_touched, tool_content, date_text)
    VALUES ('delete', old.rowid, old.user_text, old.assistant_text, old.tools_used, old.files_touched, old.tool_content, old.date_text);
    INSERT INTO query_tail_fts(rowid, user_text, assistant_text, tools_used, files_touched, tool_content, date_text)
    VALUES (new.rowid, new.user_text, new.assistant_text, new.tools_used, new.files_touched, new.tool_content, new.date_text);
END;
"""


# Knowledge FTS5 table + sync triggers (same pattern as chunks_fts)
_KNOWLEDGE_FTS_TABLE_SQL = """\
CREATE VIRTUAL TABLE knowledge_fts USING fts5(
    content, category, tags,
    content=knowledge,
    content_rowid=rowid,
    tokenize="porter unicode61 tokenchars '._+'"
);
"""

_KNOWLEDGE_FTS_TRIGGERS_SQL = """\
CREATE TRIGGER IF NOT EXISTS knowledge_ai AFTER INSERT ON knowledge BEGIN
    INSERT INTO knowledge_fts(rowid, content, category, tags)
    VALUES (new.rowid, new.content, new.category, new.tags);
END;

CREATE TRIGGER IF NOT EXISTS knowledge_ad AFTER DELETE ON knowledge BEGIN
    INSERT INTO knowledge_fts(knowledge_fts, rowid, content, category, tags)
    VALUES ('delete', old.rowid, old.content, old.category, old.tags);
END;

CREATE TRIGGER IF NOT EXISTS knowledge_au AFTER UPDATE OF content, category, tags ON knowledge BEGIN
    INSERT INTO knowledge_fts(knowledge_fts, rowid, content, category, tags)
    VALUES ('delete', old.rowid, old.content, old.category, old.tags);
    INSERT INTO knowledge_fts(rowid, content, category, tags)
    VALUES (new.rowid, new.content, new.category, new.tags);
END;
"""

# FTS5 column weights for knowledge bm25(): content, category, tags
_KNOWLEDGE_FTS_WEIGHTS = "2.0, 1.0, 1.5"

# Cluster topic FTS5 table + sync triggers
# Note: content_rowid='id' (not 'rowid') because clusters.id is the
# explicit INTEGER PRIMARY KEY, not the implicit rowid alias used by
# chunks_fts and knowledge_fts (which use content_rowid=rowid).
_CLUSTERS_FTS_TABLE_SQL = """\
CREATE VIRTUAL TABLE clusters_fts USING fts5(
    topic, search_text,
    content='clusters',
    content_rowid='id',
    tokenize="porter unicode61 tokenchars '._+'"
);
"""

_CLUSTERS_FTS_TRIGGERS_SQL = """\
CREATE TRIGGER IF NOT EXISTS clusters_ai AFTER INSERT ON clusters BEGIN
    INSERT INTO clusters_fts(rowid, topic, search_text)
    VALUES (new.id, new.topic, new.search_text);
END;

CREATE TRIGGER IF NOT EXISTS clusters_ad AFTER DELETE ON clusters BEGIN
    INSERT INTO clusters_fts(clusters_fts, rowid, topic, search_text)
    VALUES ('delete', old.id, old.topic, old.search_text);
END;

CREATE TRIGGER IF NOT EXISTS clusters_au AFTER UPDATE OF topic, search_text ON clusters BEGIN
    INSERT INTO clusters_fts(clusters_fts, rowid, topic, search_text)
    VALUES ('delete', old.id, old.topic, old.search_text);
    INSERT INTO clusters_fts(rowid, topic, search_text)
    VALUES (new.id, new.topic, new.search_text);
END;
"""


def _normalize_ddl(sql: str) -> str:
    """Put a CREATE statement into the form ``sqlite_master`` stores it in.

    ``sqlite_master.sql`` holds the statement as executed and **without** the
    trailing statement terminator, so a module constant written as a runnable
    script — ending in ``);`` — can never compare equal to it no matter how the
    whitespace is handled.  Collapsing whitespace is not enough: ``strip()``
    removes the newline after the semicolon and leaves the semicolon itself.

    Both sides of a schema comparison go through this function so the two are
    in the same form.  Comparing a stored statement against a raw constant is
    the defect this exists to prevent.  All three detectors route through it;
    nothing in the code compels a fourth one to, so adding an FTS table means
    routing its detector here deliberately.
    """
    return " ".join(sql.strip().lower().split()).rstrip(";").rstrip()


_FTS5_KEYWORDS = frozenset({"and", "or", "not", "near"})


def _escape_fts_token(tok: str) -> str:
    """Quote a single FTS5 token if it contains special chars or is a keyword.

    A token that is quoted already comes back as it is: quoting it twice is an FTS5 syntax error.
    """
    if tok.startswith('"'):
        return tok
    if any(ch in tok for ch in "._+") or tok in _FTS5_KEYWORDS:
        return f'"{tok}"'
    return tok

# Common stop words to strip from FTS queries. These are too frequent
# to be useful in full-text search and cause AND queries to fail when
# they don't co-occur with content words in the same chunk.
_FTS_STOP_WORDS = frozenset({
    "the", "is", "are", "was", "were", "be", "been", "am",
    "do", "does", "did", "has", "have", "had", "having",
    "an", "in", "on", "at", "to", "of", "for", "by", "it",
    "he", "she", "we", "my", "me", "no", "so", "if", "up",
    "go", "its", "but",
    "her", "him", "his", "our", "your", "you", "they", "them", "their",
    "can", "could", "would", "should", "will", "may", "might",
    "also", "just", "very", "much", "some", "any", "all", "than",
    # Question words — useful as intent signals but noisy in FTS
    "what", "when", "where", "which", "who", "whom", "whose",
    "why", "how", "that", "this", "with", "from", "about",
})


def _escape_fts_tokens(query: str) -> list[str]:
    """Tokenize and escape a user query for FTS5.

    Returns a list of escaped tokens.  Tokens containing dots are quoted
    (e.g. ``api_index.py`` → ``"api_index.py"``), as are FTS5 keywords.
    Single-character tokens and stop words are dropped to reduce noise.
    """
    # The table splits a word it is asked for as it split the stored text, so a word of any alphabet is handed over whole.
    tokens = [t for t in lowered_words(query, also="+") if t not in _FTS_STOP_WORDS]
    return [_escape_fts_token(tok) for tok in tokens]


def _any_word_tokens(query: str) -> list[str]:
    """The tokens for a question that any word may answer: also the English pieces written into words of other alphabets."""
    tokens = _escape_fts_tokens(query)
    if query.isascii():
        return tokens
    pieces = (_escape_fts_token(p) for word in lowered_words(query, also="+") for p in pieces_in(word)
              if p not in _FTS_STOP_WORDS)
    return tokens + [p for p in dict.fromkeys(pieces) if p not in tokens]


def _escape_fts_query(query: str, use_or: bool = False) -> str:
    """Escape a user query string for safe FTS5 matching.

    Tokenizes using the same regex as bm25._tokenize, then quotes any
    token containing a dot (e.g. ``api_index.py`` → ``"api_index.py"``)
    or matching an FTS5 keyword (AND, OR, NOT, NEAR).

    By default, tokens are joined with spaces (implicit AND in FTS5).
    Set *use_or* to join with OR — matches chunks containing ANY term.
    """
    tokens = _any_word_tokens(query) if use_or else _escape_fts_tokens(query)
    if not tokens:
        return ""
    joiner = " OR " if use_or else " "
    return joiner.join(tokens)


def _sentence_end_rows(run, query: str, limit: int, use_or: bool = False) -> list[tuple]:
    """What *query* finds only with a word at the end of a sentence, best first; no row its own search finds.

    *run(expression, limit)* searches one table. As in the search itself, any word will do when no row holds them all.
    """
    words = [t.strip('"').rstrip(".") for t in _escape_fts_tokens(query)]
    groups = [_word_forms(w) for w in words if len(w) > 1 and w not in _FTS_STOP_WORDS]
    if not groups or limit < 1:
        return []
    for any_word in ((True,) if use_or or len(groups) == 1 else (False, True)):
        plain = _escape_fts_query(query, use_or=any_word)
        rows = run(f"({(' OR ' if any_word else ' AND ').join(groups)}) NOT ({plain})", limit)
        if rows or (not any_word and run(plain, 1)):
            return rows
    return []


def _placed_after(rows: list[tuple], more: list[tuple]) -> list[tuple]:
    """*rows*, then *more* in its own order, scored below the lowest of *rows* so that a later sort keeps them there."""
    shown = {key for key, _ in rows}
    more = [row for row in more if row[0] not in shown]
    if not rows or not more:
        return [*rows, *more]
    floor, top = min(s for _, s in rows), max(s for _, s in more)
    # age can take a very old line's score down to exactly zero
    return [*rows, *((key, floor * s / (s + top) if s else 0.0) for key, s in more)]


def _build_entity_anchored_query(
    entity_tokens: list[str],
    content_tokens: list[str],
) -> str:
    """Build an FTS5 query that requires entity terms AND any content term.

    Returns e.g. ``caroline AND (lgbtq OR support OR group)`` which finds
    chunks mentioning the entity with at least one content keyword.
    Returns empty string if either list is empty.
    """
    if not entity_tokens or not content_tokens:
        return ""
    entity_part = " ".join(_escape_fts_token(t) for t in entity_tokens)
    if len(content_tokens) == 1:
        content_part = _escape_fts_token(content_tokens[0])
    else:
        content_part = "(" + " OR ".join(_escape_fts_token(t) for t in content_tokens) + ")"
    return f"{entity_part} AND {content_part}"


# ---------------------------------------------------------------------------
# RecallDB
# ---------------------------------------------------------------------------


# Wait this long for another connection's lock before a load gives up and names it. Measured on the cloud box
# (2026-10-23): a one-row 4 KiB write transaction on a WAL recall.db takes 0.08 ms median, 0.12 ms max over 200;
# 2 s is over ten thousand of those. A lock that blocks this schema read waits out LOAD_BUSY_TIMEOUT_S and raises;
# one that blocks the store's own schema writes at open waits out RecallDB's 30 s busy timeout and then its open
# retry (measured: 60 s before it raises).
LOAD_BUSY_TIMEOUT_S = 2.0
# A quarantine lock older than this belongs to a load that died; it is named and refused, never broken.
QUARANTINE_LOCK_STALE_S = 60.0


def _main_file_reads(db_path: Path) -> bool:
    """Whether the main file reads by itself: read-only and immutable, so nothing beside it is opened or written."""
    try:
        conn = sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro&immutable=1", uri=True)
    except sqlite3.Error:
        return False
    try:
        conn.execute("SELECT count(*) FROM sqlite_master").fetchone()
        return True
    except sqlite3.Error:
        return False
    finally:
        conn.close()


def _schema_reads_alone(db_path: Path) -> bool:
    """Whether SQLite reads the store at db_path: the main file by itself, or else together with its -wal.

    False is the only answer that lets a load move the store aside, so it is given for damage and for nothing else.
    While the -wal is copied into the main file, by another process or by one that was stopped, the main file alone is
    malformed and the store is whole. The second look is read-only (mode=ro): it does not copy the -wal back and does
    not remove it. It may create the -shm file. It checks the whole store, so it takes longer on a large one.
    True therefore also means that the store could not be checked; it never means the store was checked healthy.
    """
    if _main_file_reads(db_path):
        return True
    try:
        log_size = db_path.with_name(f"{db_path.name}-wal").stat().st_size
    except FileNotFoundError:
        log_size = 0
    if not log_size:
        # No log to read with. A copy by another process may have ended since the look above, so look once more.
        return _main_file_reads(db_path)
    conn = None
    try:
        conn = sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True, timeout=0)
        # The schema alone is not enough here: with a log that was cut short it can read while other pages do not, or a
        # table while its index lacks a row, and the plain open that follows a True would then remove the log.
        # In SQLite 3.44 the check of a full-text table wants to write, and on this read-only connection it says so in a
        # row of its own. That is no damage, and it may stand before a row that is, so every row is read.
        rows = [row[0] for row in conn.execute("PRAGMA integrity_check")]
        return all(_no_sign_of_damage(row) for row in rows)
    except sqlite3.OperationalError:
        # A lock, no room, or a folder where the -shm cannot be made: no sign of damage. The caller's own open names it.
        return True
    except sqlite3.DatabaseError as exc:
        # The same words may come as an error instead of a row ("unable to validate ...: database is locked").
        return _no_sign_of_damage(str(exc))
    finally:
        if conn is not None:
            conn.close()


def _no_sign_of_damage(text: str) -> bool:
    """Whether one answer of the check shows no damage: "ok", or a check that could not be made (never "healthy").

    SQLite says "unable to validate ...: <reason>" when it could not check a full-text table. The reason may be a lock,
    no memory, or a read-only connection; only a reason that names damage (malformed, corrupt) counts as damage.
    """
    if text == "ok" or text.endswith("attempt to write a readonly database"):
        return True
    lowered = text.lower()
    return lowered.startswith("unable to validate") and "malformed" not in lowered and "corrupt" not in lowered


def _busy_seconds(deadline: float | None, default: float) -> float:
    """The busy wait for one attempt: ``default`` with no deadline, else what is left of it (at least 1 ms)."""
    if deadline is None:
        return default
    return max(0.001, min(default, deadline - time.monotonic()))


def wait_for_store(db_path: Path, deadline: float | None = None) -> None:
    """Read recall.db's schema, waiting out another connection's lock for LOAD_BUSY_TIMEOUT_S.

    ``deadline`` (a time.monotonic() value) bounds the wait instead, so one load shares a single bound
    with the opens that follow it. Past the bound sqlite raises OperationalError ("database is locked"),
    and it goes to the caller unchanged: a lock is told from damage by that error, never by guessing.
    """
    wait = _busy_seconds(deadline, LOAD_BUSY_TIMEOUT_S)
    conn = sqlite3.connect(str(db_path), timeout=wait)
    try:
        conn.execute(f"PRAGMA busy_timeout={int(wait * 1000)}")
        conn.execute("SELECT count(*) FROM sqlite_master").fetchone()
    finally:
        conn.close()


class QuarantineLockStale(ShownRuntimeError):
    """A quarantine lock outlived QUARANTINE_LOCK_STALE_S; it is left in place for a person to look at."""


def _quarantine_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")


def _before_quarantine_lock() -> None:
    """Test seam: runs between the corrupt check and the quarantine lock."""


def _move(src: str, dst: str) -> None:
    """Move src to dst, refusing an existing dst: link refuses the name, then the old name goes."""
    os.link(src, dst)
    os.unlink(src)


def _take_quarantine_lock(lock_path: str) -> int:
    while True:
        try:
            return os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError:
            try:
                age = time.time() - os.stat(lock_path).st_mtime
            except FileNotFoundError:
                continue
            if age > QUARANTINE_LOCK_STALE_S:
                raise QuarantineLockStale(
                    f"quarantine lock {lock_path} is {age:.0f}s old; a load died holding it. "
                    f"Nothing was moved. Check no load is running, then remove it by hand."
                ) from None
            time.sleep(0.05)


def quarantine_recall_db(db_path: Path, first_id: tuple[int, int], exc: Exception) -> bool:
    """Move a recall.db that is not a database aside, with its -wal and -shm, so a fresh store can open.

    first_id is (st_dev, st_ino) taken when the DatabaseError was first seen. Under an exclusive lock file the
    file is stat'ed again: a changed or missing file was already quarantined by another load, so nothing moves
    and False is returned. The move is all-or-nothing: a sidecar that fails to move rolls everything back and
    the error is raised. Never unlinks a name without a link to its bytes. The -wal and -shm move first: while the
    corrupt main file still holds the name no store can be created there, so no fresh sidecar is moved by name.
    """
    _before_quarantine_lock()
    lock_path = f"{db_path}.quarantine.lock"
    fd = _take_quarantine_lock(lock_path)
    try:
        try:
            st = os.stat(db_path)
        except FileNotFoundError:
            return False
        if (st.st_dev, st.st_ino) != first_id:
            return False
        stamp = _quarantine_stamp()
        n = 0
        while True:
            target = f"{db_path}.corrupt-{stamp}" + (f"-{n}" if n else "")
            moved = []
            try:
                for suffix in ("-wal", "-shm", ""):
                    try:
                        _move(f"{db_path}{suffix}", f"{target}{suffix}")
                    except FileNotFoundError:
                        if not suffix:
                            raise
                        continue
                    moved.append(suffix)
                break
            except BaseException as e:
                for suffix in reversed(moved):
                    _move(f"{target}{suffix}", f"{db_path}{suffix}")
                if not isinstance(e, FileExistsError):
                    raise
                n += 1
        logger.warning("Corrupt recall DB moved aside to %s, starting empty: %s", target, exc)
        return True
    finally:
        os.close(fd)
        with contextlib.suppress(FileNotFoundError):
            os.unlink(lock_path)


def load_embedding_matrix(sources, suppressed=frozenset()) -> "tuple[np.ndarray, list[int]]":
    """The chunk embeddings of every store in *sources* in one array, and their rowids.

    *sources* holds ``(db, encode)`` pairs; *encode* turns a rowid of that store into the caller's rowid, or is
    None. Rows of a session in *suppressed* are left out. Each row is read straight into its place, so the load
    never holds the vectors twice: the rows, a matrix for each shard and the joined matrix used to stand side by side.
    """
    import numpy as np

    # The rows may change between the count and the read: more rows grow the array, fewer leave its end out.
    matrix = np.empty((sum(db.embedding_row_count() for db, _ in sources), EMBEDDING_DIM), dtype=np.float32)
    rowids: list[int] = []
    skipped, width = 0, EMBEDDING_DIM * 4
    for db, encode in sources:
        for rowid, session_id, blob in db.iter_embedding_rows():
            if session_id in suppressed:
                continue
            # A row whose blob is not exactly one EMBEDDING_DIM float32 vector is skipped, as the dict loader
            # skips a row struct cannot unpack.
            if len(blob) != width:
                skipped += 1
                continue
            if len(rowids) == len(matrix):
                matrix = np.concatenate([matrix, np.empty((max(1024, len(matrix) // 8), EMBEDDING_DIM), np.float32)])
            matrix[len(rowids)] = np.frombuffer(blob, dtype=np.float32)
            rowids.append(encode(rowid) if encode else rowid)
    if skipped:
        logger.warning("skipped %d chunk embedding(s) whose stored size is not %d bytes", skipped, width)
    return matrix[:len(rowids)], rowids


class RecallDB:
    """SQLite storage backend for the recall index.

    Opens (or creates) a database at *db_path* with WAL mode enabled for
    concurrent read/write safety.  Provides CRUD for chunks, FTS5 search,
    per-row embedding BLOBs, and key/value metadata.
    """

    # This connection's data_version when it opened (None until it has); see data_version().
    data_version_at_open: int | None = None
    # The inode of the file this connection opened (None if unknown); see _open_with_race_retry.
    inode_at_open: int | None = None
    first_chunk_row_at_open: int | None = None

    def __init__(self, db_path: Path | str, deadline: float | None = None):
        self._path = Path(db_path)
        # A time.monotonic() bound on the open's lock waits; None waits as every writer does (30 s per statement).
        self._deadline = deadline
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._open_with_race_retry()
        self._move_access_rows()
        if self._deadline is not None:
            # The deadline bounds the open only: the connection a caller keeps waits as every writer does.
            self._conn.execute("PRAGMA busy_timeout=30000")
            self._deadline = None

    def _index_has_access_rows(self) -> bool:
        return any(
            self._conn.execute(f"SELECT 1 FROM {t} LIMIT 1").fetchone()
            for t in _ACCESS_TABLES
        )

    def _move_access_rows(self) -> None:
        """Move access rows an older build left in index.db into access.db.

        Rows in index.db's access tables are the signal, whatever wrote them.
        Each move records a watermark in access.db and copies the rows in the
        same access.db transaction, then deletes from index.db only rows at or
        below the watermark, so a crash between the two never loses or
        duplicates a row; the next open finishes the delete first.
        """
        if not self._index_has_access_rows():
            return
        with _access_migrate_lock(self._path):
            if self.__dict__.get("_access_db") is None:
                self._access_db = _access_conn(self._path, locked=True)
            acc = self._access_db
            for mv in acc.execute(
                "SELECT move_id, log_max, stats_max, archive_max "
                "FROM access_moves WHERE done = 0"
            ).fetchall():
                self._finish_access_move(mv, resumed=True)
            if not self._index_has_access_rows():
                return
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                marks = [
                    self._conn.execute(f"SELECT COALESCE(MAX(rowid), 0) FROM {t}").fetchone()[0]
                    for t in _ACCESS_TABLES
                ]
                log, stats, archive = (
                    self._conn.execute(
                        f"SELECT rowid AS src_rowid, * FROM {t} WHERE rowid <= ? "
                        "ORDER BY rowid", (m,)
                    ).fetchall()
                    for t, m in zip(_ACCESS_TABLES, marks)
                )
                move_id = f"{os.getpid()}.{secrets.token_hex(8)}"
                with acc:
                    acc.execute(
                        "INSERT INTO access_moves (move_id, log_max, stats_max, archive_max) "
                        "VALUES (?, ?, ?, ?)", (move_id, *marks),
                    )
                    self._copy_access_rows(acc, log, stats, archive)
                    acc.executemany(
                        "INSERT INTO access_move_stats (move_id, src_rowid, item_type, "
                        "item_id, access_count, explicit_count, weighted_count, "
                        "first_accessed, last_accessed) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        [(move_id, r["src_rowid"], r["item_type"], r["item_id"],
                          r["access_count"], r["explicit_count"], r["weighted_count"],
                          r["first_accessed"], r["last_accessed"]) for r in stats],
                    )
                self._finish_access_move((move_id, *marks), resumed=False)
            except BaseException:
                if self._conn.in_transaction:
                    self._conn.rollback()
                raise

    @staticmethod
    def _copy_access_rows(acc, log, stats, archive) -> None:
        """Log rows RAW without their old rowid; stats MERGE; then recomputes."""
        for r in log:
            acc.execute(
                "INSERT INTO access_log (item_type, item_id, query, score, session_id, "
                "context, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (r["item_type"], r["item_id"], r["query"], r["score"],
                 r["session_id"], r["context"], r["created_at"]),
            )
        for r in archive:
            acc.execute(
                "INSERT INTO access_log_archive (item_type, item_id, date, access_count, "
                "avg_score, queries) VALUES (?, ?, ?, ?, ?, ?) " + _ARCHIVE_DAY_JOIN,
                (r["item_type"], r["item_id"], r["date"], r["access_count"],
                 r["avg_score"], r["queries"]),
            )
        for r in stats:
            key = (r["item_type"], r["item_id"])
            old = acc.execute(
                "SELECT * FROM access_stats WHERE item_type = ? AND item_id = ?", key
            ).fetchone()
            if old is None:
                acc.execute(
                    "INSERT INTO access_stats (item_type, item_id, access_count, "
                    "explicit_count, weighted_count, last_accessed, first_accessed, "
                    "promotion_tier) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (*key, r["access_count"], r["explicit_count"], r["weighted_count"],
                     r["last_accessed"], r["first_accessed"], r["promotion_tier"]),
                )
            else:
                tier = max((old["promotion_tier"], r["promotion_tier"]),
                           key=lambda t: _TIER_RANK.get(t, -1))
                acc.execute(
                    "UPDATE access_stats SET access_count = access_count + ?, "
                    "explicit_count = explicit_count + ?, weighted_count = weighted_count + ?, "
                    "first_accessed = MIN(first_accessed, ?), "
                    "last_accessed = MAX(last_accessed, ?), promotion_tier = ? "
                    "WHERE item_type = ? AND item_id = ?",
                    (r["access_count"], r["explicit_count"], r["weighted_count"],
                     r["first_accessed"], r["last_accessed"], tier, *key),
                )
        for r in stats:
            key = (r["item_type"], r["item_id"])
            # Same SQL as record_access's distinct recompute.
            d = acc.execute(
                "SELECT COUNT(DISTINCT session_id) AS ds, "
                "       COUNT(DISTINCT query) AS dq "
                "FROM access_log "
                "WHERE item_type = ? AND item_id = ? "
                "  AND context IN ('search', 'context') "
                "  AND session_id != '' AND query != ''",
                key,
            ).fetchone()
            last = acc.execute(
                "SELECT last_accessed FROM access_stats WHERE item_type = ? AND item_id = ?",
                key,
            ).fetchone()[0]
            acc.execute(
                "UPDATE access_stats SET distinct_sessions = ?, distinct_queries = ?, "
                "decay_score = ? WHERE item_type = ? AND item_id = ?",
                (d["ds"], d["dq"], _decay_from(last), *key),
            )

    def _finish_access_move(self, mv, *, resumed: bool) -> None:
        """Delete a committed move's rows from index.db by its watermark.

        A resumed delete removes a row only when its (item, timestamp) is
        already in access.db.
        """
        move_id, log_max, stats_max, archive_max = mv
        if resumed:
            # index.db's write lock is held across both steps, so no older
            # build can bump a moved row between the merge and the delete.
            # Step 1 commits on access.db's own connection, step 2 on index.db.
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                if not self._move_merged(move_id):
                    with self._access_db:
                        self._resume_stats(move_id, stats_max)
                        self._mark_merged(move_id)
                self._resume_delete(log_max, stats_max, archive_max)
                self._conn.commit()
            finally:
                if self._conn.in_transaction:
                    self._conn.rollback()
        else:
            self._delete_moved_rows((log_max, stats_max, archive_max))
            self._conn.commit()
        with self._access_db:
            self._access_db.execute(
                "UPDATE access_moves SET done = 1 WHERE move_id = ?", (move_id,)
            )
            self._access_db.execute(
                "DELETE FROM access_move_stats WHERE move_id = ?", (move_id,)
            )

    def _resume_stats(self, move_id: str, stats_max: int) -> None:
        """Merge what changed in each moved stats row since the copy, then delete it.

        The same row (rowid, key, first_accessed, counts not below the record)
        merges only its difference from the record; any other row merges whole.
        """
        conn, a = self._conn, self._access_db
        for r in conn.execute(
            "SELECT rowid AS src_rowid, * FROM access_stats WHERE rowid <= ?", (stats_max,)
        ).fetchall():
            key = (r["item_type"], r["item_id"])
            rec = a.execute(
                "SELECT * FROM access_move_stats WHERE move_id = ? AND src_rowid = ?",
                (move_id, r["src_rowid"]),
            ).fetchone()
            same = (
                rec is not None
                and (rec["item_type"], rec["item_id"]) == key
                and rec["first_accessed"] == r["first_accessed"]
                and all((r[c] or 0) >= (rec[c] or 0) for c in _STATS_COUNTS)
            )
            delta = {c: (r[c] or 0) - (rec[c] or 0) if same else r[c] for c in _STATS_COUNTS}
            old = a.execute(
                "SELECT promotion_tier FROM access_stats "
                "WHERE item_type = ? AND item_id = ?", key
            ).fetchone()
            changed = (not same or any(delta.values())
                       or r["last_accessed"] != rec["last_accessed"]
                       or old is None or r["promotion_tier"] != old[0])
            if changed:
                if old is None:
                    a.execute(
                        "INSERT INTO access_stats (item_type, item_id, access_count, "
                        "explicit_count, weighted_count, last_accessed, first_accessed, "
                        "promotion_tier) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                        (*key, *(delta[c] for c in _STATS_COUNTS), r["last_accessed"],
                         r["first_accessed"], r["promotion_tier"]),
                    )
                else:
                    tier = max((old[0], r["promotion_tier"]),
                               key=lambda t: _TIER_RANK.get(t, -1))
                    a.execute(
                        "UPDATE access_stats SET access_count = access_count + ?, "
                        "explicit_count = explicit_count + ?, "
                        "weighted_count = weighted_count + ?, "
                        "first_accessed = MIN(first_accessed, ?), "
                        "last_accessed = MAX(last_accessed, ?), "
                        "promotion_tier = ? "
                        "WHERE item_type = ? AND item_id = ?",
                        (*(delta[c] for c in _STATS_COUNTS), r["first_accessed"],
                         r["last_accessed"], tier, *key),
                    )
                last = a.execute(
                    "SELECT last_accessed FROM access_stats "
                    "WHERE item_type = ? AND item_id = ?", key,
                ).fetchone()[0]
                a.execute(
                    "UPDATE access_stats SET decay_score = ? "
                    "WHERE item_type = ? AND item_id = ?", (_decay_from(last), *key),
                )

    # The merged mark is a record row with src_rowid -1 (rowids start at 1).
    def _move_merged(self, move_id: str) -> bool:
        return self._access_db.execute(
            "SELECT 1 FROM access_move_stats WHERE move_id = ? AND src_rowid = -1",
            (move_id,),
        ).fetchone() is not None

    def _mark_merged(self, move_id: str) -> None:
        self._access_db.execute(
            "INSERT INTO access_move_stats (move_id, src_rowid, item_type, item_id) "
            "VALUES (?, -1, '', '')", (move_id,),
        )

    def _resume_delete(self, log_max: int, stats_max: int, archive_max: int) -> None:
        # access.db is read on its own connection: index.db holds the write lock.
        for t, m, col in (("access_log", log_max, "created_at"),
                          ("access_log_archive", archive_max, "date")):
            have = {tuple(r) for r in self._access_db.execute(
                f"SELECT item_type, item_id, {col} FROM {t}")}
            self._conn.executemany(f"DELETE FROM {t} WHERE rowid = ?", [
                (r[0],) for r in self._conn.execute(
                    f"SELECT rowid, item_type, item_id, {col} FROM {t} WHERE rowid <= ?",
                    (m,)).fetchall() if tuple(r)[1:] in have])
        self._conn.execute("DELETE FROM access_stats WHERE rowid <= ?", (stats_max,))

    def _delete_moved_rows(self, marks) -> None:
        for t, m in zip(_ACCESS_TABLES, marks):
            self._conn.execute(f"DELETE FROM {t} WHERE rowid <= ?", (m,))

    def _open_with_race_retry(self) -> None:
        """Open + schema, tolerating concurrent openers.

        The common path (schema already current, no contention) runs exactly
        once under the schema lock, with no retry-clock bookkeeping. When
        another process is setting the same
        store up at the same instant — fleet boot, a fresh gripspace, N desks
        respawning — the open path used to die most races out with three
        benign-race errors: ``duplicate column name`` (check-then-ALTER
        migrations), ``table ... already exists`` (check-then-CREATE FTS5
        virtual tables, which cannot use IF NOT EXISTS), and a bare
        ``database is locked`` the busy handler does not mask. Measured
        2026-09-16; the retry alone flips the witness red (Stromus M2/M3),
        the filelock additionally prevents DDL interleaving.

        The retry spans the WHOLE open — connection included — because the
        ``journal_mode=WAL`` PRAGMA in ``_connect`` can itself return an
        immediate (unretried) SQLITE_BUSY racing the opener that is switching
        the fresh store into WAL. That shape never manifested on local macOS
        runs but failed 1/8 writers on CI ubuntu 3.10; the witness test
        covers it because a racing first-writer exercises the connect too.

        Every connect + schema operation runs under recall's inter-process
        filelock, so the WAL transition and DDL cannot interleave between
        openers. A benign SQLite race is retried until an elapsed five-second
        budget expires, rather than a fixed number of attempts. Every
        statement in the section is idempotent, so a full re-run converges
        once the winner has finished. Anything else (corrupt file, disk full)
        re-raises untouched.
        """
        from synapt.recall._filelock import lock_exclusive

        lock_path = self._path.parent / (self._path.name + ".schema.lock")
        deadline: float | None = None
        last_exc: sqlite3.OperationalError | None = None
        while True:
            conn = getattr(self, "_conn", None)
            if conn is not None:
                with contextlib.suppress(Exception):
                    conn.close()
                self._conn = None
            with open(lock_path, "a+") as lock_file:
                lock_exclusive(lock_file)
                try:
                    before = _inode(self._path)
                    self._conn = self._connect()
                    # Read before anything else on this connection: a commit by another connection after
                    # this point moves data_version(), so a reader that keeps this value sees it.
                    self.data_version_at_open = self.data_version()
                    # The file this connection opened, looked at before and after the connect: if a file was
                    # put under the name between the two, which one it holds is unknown, and None never
                    # matches a later stat, so a reader keeping it treats the file as replaced.
                    after = _inode(self._path)
                    self.inode_at_open = after if before == after else None
                    self._ensure_schema()
                    self.first_chunk_row_at_open = self.first_chunk_row()
                    return
                except sqlite3.OperationalError as exc:
                    if not self._is_benign_schema_race(exc):
                        raise
                    last_exc = exc
                    if deadline is None:
                        deadline = time.monotonic() + _SCHEMA_OPEN_RETRY_SECONDS
                        if self._deadline is not None:
                            deadline = min(deadline, self._deadline)
            assert deadline is not None
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            # Release the filelock before yielding so another opener can
            # finish its transaction before this process retries.
            time.sleep(min(_SCHEMA_OPEN_RETRY_INTERVAL_SECONDS, remaining))
        assert last_exc is not None
        raise last_exc

    @staticmethod
    def _is_benign_schema_race(exc: Exception) -> bool:
        """Errors that mean 'another opener won this statement; try again
        serialized' — as opposed to anything that means the store is broken."""
        msg = str(exc).lower()
        return (
            "already exists" in msg
            or "duplicate column name" in msg
            or "database is locked" in msg
            or "database table is locked" in msg
        )

    # -- connection --------------------------------------------------------

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self._path), timeout=_busy_seconds(self._deadline, 5.0))
        # busy_timeout FIRST: the journal_mode PRAGMA below can return an
        # immediate (unretried) SQLITE_BUSY on a store another process is
        # setting up, and it must wait like every other statement does.
        # 30s — builds can be slow; a deadline caps it at what is left.
        conn.execute(f"PRAGMA busy_timeout={int(_busy_seconds(self._deadline, 30.0) * 1000)}")
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.row_factory = sqlite3.Row
        return conn

    @classmethod
    def open_readonly(
        cls, db_path: Path | str, busy_timeout_ms: int = 2000, immutable: bool = False,
    ) -> "RecallDB":
        """Open an EXISTING index for reads only.

        No schema DDL, no migrations, a short busy timeout, and SQLite's
        ``mode=ro`` so any write is an error rather than a contention.

        Why this exists: the session-start hook read pending contradictions
        through ``__init__``, whose ``_ensure_schema`` runs DDL and migrations
        under a 30s busy timeout. Behind a concurrent build that connect
        blocked for 13.9s while the query itself took 0.00s. A process that
        prints from existing state must never queue behind the writer.

        Raises ``sqlite3.OperationalError`` if the file does not exist: a
        read-only open never mints a store, and a missing index must read as
        "missing", not as "empty".

        immutable=True adds SQLite's immutable=1: no locks and no
        -shm, so a WAL-mode file opens even in a directory this process
        cannot write. It reads the main file only; use it as a fallback.
        """
        path = Path(db_path)
        if not path.exists():
            raise sqlite3.OperationalError(f"no index at {path}")
        uri = path.resolve().as_uri() + ("?mode=ro&immutable=1" if immutable else "?mode=ro")
        conn = sqlite3.connect(uri, uri=True, timeout=busy_timeout_ms / 1000)
        conn.execute(f"PRAGMA busy_timeout={int(busy_timeout_ms)}")
        conn.execute("PRAGMA query_only=1")
        conn.row_factory = sqlite3.Row
        obj = cls.__new__(cls)
        obj._path = path
        obj._conn = conn
        return obj

    def _ensure_schema(self) -> None:
        self._conn.executescript(_SCHEMA_SQL)
        self._conn.executescript(_QUERY_TAIL_SCHEMA_SQL)
        self._conn.executescript(_SHARD_OVERVIEW_CACHE_SCHEMA_SQL)
        # Migrate existing tables: add columns that may be missing
        query_tail_cursor_columns = {
            row[1]
            for row in self._conn.execute(
                "PRAGMA table_info(query_tail_cursors)"
            ).fetchall()
        }
        if "suppresses_base" not in query_tail_cursor_columns:
            self._conn.execute(
                "ALTER TABLE query_tail_cursors "
                "ADD COLUMN suppresses_base INTEGER NOT NULL DEFAULT 0"
            )
        if "observed_prefix_sha256" not in query_tail_cursor_columns:
            self._conn.execute(
                "ALTER TABLE query_tail_cursors "
                "ADD COLUMN observed_prefix_sha256 TEXT NOT NULL DEFAULT ''"
            )
        # 0 on every cursor written before turn numbers counted from a split turn's first part, and on any row
        # an older release writes, since its INSERT OR REPLACE leaves the column out.
        if "turn_numbers_proven" not in query_tail_cursor_columns:
            self._conn.execute(
                "ALTER TABLE query_tail_cursors "
                "ADD COLUMN turn_numbers_proven INTEGER NOT NULL DEFAULT 0"
            )
        self._migrate_chunks_table()
        # session_overview's GROUP BY session_id aggregates timestamp,
        # turn_index, transcript_path, and agent_id per row. idx_chunks_session
        # alone covers the GROUP BY key, but referencing any of those four
        # columns forces SQLite off the index and into a per-row table lookup
        # (measured: on an isolated shard copy, adding ANY one of them to the
        # SELECT list -- independent of which aggregate function touches it --
        # was the entire cost; julianday() and GROUP_CONCAT specifically were
        # not).
        #
        # This index covers session_id/timestamp/turn_index/agent_id -- NOT
        # transcript_path. That is deliberate, not an oversight: a 5-column
        # index covering all five was measured to cost ~22% more per INSERT
        # than no covering index at all, entirely from having one more
        # composite index on the table, not from the aggregate itself
        # (recall#1147 follow-on, tracked privately -- an interleaved,
        # two-batch-size write-cost measurement). transcript_path IS a
        # per-session constant (one source transcript file per session_id),
        # unlike agent_id (see session_overview()'s docstring) -- so instead
        # of covering it too, session_overview() fetches it via one lookup
        # PER SESSION rather than folding it into the per-CHUNK aggregate.
        # That drops the insert cost to ~18% while keeping the same read
        # benefit as the 5-column shape (measured, same follow-on).
        #
        # Created here, AFTER _migrate_chunks_table(), not in _SCHEMA_SQL's
        # executescript above: an older chunks table may not have
        # transcript_path/agent_id yet, and creating an index that
        # references them before the migration adds them fails outright.
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_chunks_overview_covering "
            "ON chunks(session_id, timestamp, turn_index, agent_id)"
        )
        self._migrate_knowledge_table()
        self._migrate_clusters_table()
        self._migrate_access_stats_table()
        self._migrate_contradictions_table()
        self._migrate_chunk_links_table()
        self._migrate_cluster_chunks_table()
        # Check if FTS table exists (FTS5 virtual tables don't support
        # IF NOT EXISTS, so we check manually before creating)
        row = self._conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='chunks_fts'"
        ).fetchone()
        if row is None:
            self._conn.executescript(_FTS_TABLE_SQL)
            self._conn.executescript(_FTS_TRIGGERS_SQL)
            chunk_count = self._conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
            if chunk_count > 0:
                # A DB may already contain chunk rows (e.g. split-created shards)
                # before chunks_fts exists. Rebuild immediately so first search
                # sees the existing content instead of an empty FTS index.
                self._conn.execute(
                    "INSERT INTO chunks_fts(chunks_fts) VALUES('rebuild')"
                )
                self._conn.commit()
        elif self._needs_fts_migration():
            # Tokenizer changed (e.g., porter added) — recreate FTS table
            # and rebuild from the content table so search keeps working.
            self._conn.execute("DROP TABLE IF EXISTS chunks_fts")
            for name in ("chunks_ai", "chunks_ad", "chunks_au"):
                self._conn.execute(f"DROP TRIGGER IF EXISTS {name}")
            self._conn.executescript(_FTS_TABLE_SQL)
            self._conn.executescript(_FTS_TRIGGERS_SQL)
            # Repopulate FTS from existing chunks (external content rebuild)
            self._conn.execute(
                "INSERT INTO chunks_fts(chunks_fts) VALUES('rebuild')"
            )
            self._conn.commit()
        else:
            # Verify all three FTS sync triggers exist — they may be missing
            # after a crash during save_chunks (which drops/recreates chunks_ad)
            existing = {r[0] for r in self._conn.execute(
                "SELECT name FROM sqlite_master WHERE type='trigger' "
                "AND name IN ('chunks_ai', 'chunks_ad', 'chunks_au')"
            ).fetchall()}
            if len(existing) < 3:
                self._conn.executescript(_FTS_TRIGGERS_SQL)

        query_tail_fts = self._conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' "
            "AND name='query_tail_fts'"
        ).fetchone()
        if query_tail_fts is None:
            self._conn.executescript(_QUERY_TAIL_FTS_TABLE_SQL)
            self._conn.executescript(_QUERY_TAIL_FTS_TRIGGERS_SQL)
            tail_count = self._conn.execute(
                "SELECT COUNT(*) FROM query_tail_chunks"
            ).fetchone()[0]
            if tail_count:
                self._conn.execute(
                    "INSERT INTO query_tail_fts(query_tail_fts) VALUES('rebuild')"
                )
                self._conn.commit()
        else:
            existing_tail_triggers = {
                row[0]
                for row in self._conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='trigger' "
                    "AND name IN ('query_tail_ai', 'query_tail_ad', 'query_tail_au')"
                ).fetchall()
            }
            if len(existing_tail_triggers) < 3:
                self._conn.executescript(_QUERY_TAIL_FTS_TRIGGERS_SQL)

        # Knowledge FTS table (same pattern: check existence, create if missing)
        krow = self._conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='knowledge_fts'"
        ).fetchone()
        if krow is None:
            self._conn.executescript(_KNOWLEDGE_FTS_TABLE_SQL)
            self._conn.executescript(_KNOWLEDGE_FTS_TRIGGERS_SQL)
        elif self._needs_knowledge_fts_migration():
            self._conn.execute("DROP TABLE IF EXISTS knowledge_fts")
            for name in ("knowledge_ai", "knowledge_ad", "knowledge_au"):
                self._conn.execute(f"DROP TRIGGER IF EXISTS {name}")
            self._conn.executescript(_KNOWLEDGE_FTS_TABLE_SQL)
            self._conn.executescript(_KNOWLEDGE_FTS_TRIGGERS_SQL)
            self._conn.execute(
                "INSERT INTO knowledge_fts(knowledge_fts) VALUES('rebuild')"
            )
            self._conn.commit()
        else:
            # Verify triggers exist
            existing_kt = {r[0] for r in self._conn.execute(
                "SELECT name FROM sqlite_master WHERE type='trigger' "
                "AND name IN ('knowledge_ai', 'knowledge_ad', 'knowledge_au')"
            ).fetchall()}
            if len(existing_kt) < 3:
                self._conn.executescript(_KNOWLEDGE_FTS_TRIGGERS_SQL)

        # Clusters FTS table (same pattern)
        crow = self._conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='clusters_fts'"
        ).fetchone()
        if crow is None:
            # Only create if the clusters table exists (it should — _SCHEMA_SQL creates it)
            ctbl = self._conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='clusters'"
            ).fetchone()
            if ctbl is not None:
                self._conn.executescript(_CLUSTERS_FTS_TABLE_SQL)
                self._conn.executescript(_CLUSTERS_FTS_TRIGGERS_SQL)
        elif self._needs_clusters_fts_migration():
            # Schema changed (e.g., search_text column added) — recreate
            self._conn.execute("DROP TABLE IF EXISTS clusters_fts")
            for name in ("clusters_ai", "clusters_ad", "clusters_au"):
                self._conn.execute(f"DROP TRIGGER IF EXISTS {name}")
            self._conn.executescript(_CLUSTERS_FTS_TABLE_SQL)
            self._conn.executescript(_CLUSTERS_FTS_TRIGGERS_SQL)
            self._conn.execute(
                "INSERT INTO clusters_fts(clusters_fts) VALUES('rebuild')"
            )
            self._conn.commit()
        else:
            existing_ct = {r[0] for r in self._conn.execute(
                "SELECT name FROM sqlite_master WHERE type='trigger' "
                "AND name IN ('clusters_ai', 'clusters_ad', 'clusters_au')"
            ).fetchall()}
            if len(existing_ct) < 3:
                self._conn.executescript(_CLUSTERS_FTS_TRIGGERS_SQL)

    def _migrate_chunks_table(self) -> None:
        """Add columns that may be missing from an older chunks table."""
        row = self._conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='chunks'"
        ).fetchone()
        if row is None:
            return
        cols = {
            r[1]
            for r in self._conn.execute("PRAGMA table_info(chunks)").fetchall()
        }
        new_cols = {
            "tool_content": "TEXT NOT NULL DEFAULT ''",
            "date_text": "TEXT NOT NULL DEFAULT ''",
            "transcript_path": "TEXT NOT NULL DEFAULT ''",
            "byte_offset": "INTEGER NOT NULL DEFAULT -1",
            "byte_length": "INTEGER NOT NULL DEFAULT 0",
            "agent_id": "TEXT",
        }
        for col_name, col_def in new_cols.items():
            if col_name not in cols:
                self._conn.execute(
                    f"ALTER TABLE chunks ADD COLUMN {col_name} {col_def}"
                )
        self._conn.commit()

    def _migrate_knowledge_table(self) -> None:
        """Add columns that may be missing from an older knowledge table."""
        row = self._conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='knowledge'"
        ).fetchone()
        if row is None:
            return  # Table doesn't exist yet; CREATE TABLE will handle it
        cols = {
            r[1]
            for r in self._conn.execute("PRAGMA table_info(knowledge)").fetchall()
        }
        migrations = [
            ("contradiction_note", "TEXT NOT NULL DEFAULT ''"),
            ("valid_from", "TEXT"),
            ("valid_until", "TEXT"),
            ("version", "INTEGER NOT NULL DEFAULT 1"),
            ("lineage_id", "TEXT NOT NULL DEFAULT ''"),
            ("embedding", "BLOB"),
            ("source_turns", "TEXT NOT NULL DEFAULT '[]'"),
            ("source_offsets", "TEXT NOT NULL DEFAULT '[]'"),
        ]
        for col_name, col_def in migrations:
            if col_name not in cols:
                self._conn.execute(
                    f"ALTER TABLE knowledge ADD COLUMN {col_name} {col_def}"
                )
        self._conn.commit()

    def _migrate_clusters_table(self) -> None:
        """Add columns that may be missing from older tables."""
        row = self._conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='clusters'"
        ).fetchone()
        if row is None:
            return
        cols = {
            r[1]
            for r in self._conn.execute("PRAGMA table_info(clusters)").fetchall()
        }
        if "search_text" not in cols:
            self._conn.execute(
                "ALTER TABLE clusters ADD COLUMN "
                "search_text TEXT NOT NULL DEFAULT ''"
            )
            self._conn.commit()

        if "tags" not in cols:
            self._conn.execute(
                "ALTER TABLE clusters ADD COLUMN "
                "tags TEXT NOT NULL DEFAULT '[]'"
            )
            self._conn.commit()

        if "durability" not in cols:
            self._conn.execute(
                "ALTER TABLE clusters ADD COLUMN "
                "durability TEXT NOT NULL DEFAULT ''"
            )
            self._conn.commit()

        # Add content_hash to cluster_summaries for LLM summary reuse
        row = self._conn.execute(
            "SELECT name FROM sqlite_master "
            "WHERE type='table' AND name='cluster_summaries'"
        ).fetchone()
        if row is not None:
            sum_cols = {
                r[1]
                for r in self._conn.execute(
                    "PRAGMA table_info(cluster_summaries)"
                ).fetchall()
            }
            if "content_hash" not in sum_cols:
                self._conn.execute(
                    "ALTER TABLE cluster_summaries ADD COLUMN content_hash TEXT"
                )
                self._conn.commit()

    def _migrate_cluster_chunks_table(self) -> None:
        """Add ``run_id`` to a ``cluster_chunks`` table created before it
        existed. NULL default: pre-existing rows were not written by any
        merge run and have nothing to be keyed by."""
        row = self._conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='cluster_chunks'"
        ).fetchone()
        if row is None:
            return
        cols = {
            r[1]
            for r in self._conn.execute("PRAGMA table_info(cluster_chunks)").fetchall()
        }
        if "run_id" not in cols:
            self._conn.execute("ALTER TABLE cluster_chunks ADD COLUMN run_id TEXT")
            self._conn.commit()

    def _migrate_access_stats_table(self) -> None:
        """Add promotion columns that may be missing from an older access_stats table."""
        row = self._conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='access_stats'"
        ).fetchone()
        if row is None:
            return
        cols = {
            r[1]
            for r in self._conn.execute("PRAGMA table_info(access_stats)").fetchall()
        }
        migrations = [
            ("promotion_tier", "TEXT NOT NULL DEFAULT 'raw'"),
            ("distinct_sessions", "INTEGER NOT NULL DEFAULT 0"),
            ("distinct_queries", "INTEGER NOT NULL DEFAULT 0"),
            ("decay_score", "REAL NOT NULL DEFAULT 1.0"),
            ("weighted_count", "REAL NOT NULL DEFAULT 0.0"),
        ]
        for col_name, col_def in migrations:
            if col_name not in cols:
                self._conn.execute(
                    f"ALTER TABLE access_stats ADD COLUMN {col_name} {col_def}"
                )
        # Always ensure the tier index exists (safe for fresh or migrated DBs)
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_access_stats_tier "
            "ON access_stats(promotion_tier)"
        )
        self._conn.commit()

    def _migrate_contradictions_table(self) -> None:
        """Migrate pending_contradictions: add claim_text, make old_node_id nullable, add
        new_node_id (Fix B, internal design spec, section 10.10 -- Opus's five-check
        #2, installed/DB path requirement).

        SQLite doesn't support ALTER COLUMN, so we recreate the table when
        old_node_id has a NOT NULL constraint from the old schema.
        """
        row = self._conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='pending_contradictions'"
        ).fetchone()
        if row is None:
            return

        # Check if old_node_id is NOT NULL (old schema)
        col_info = self._conn.execute("PRAGMA table_info(pending_contradictions)").fetchall()
        col_map = {r[1]: r for r in col_info}
        needs_recreate = col_map.get("old_node_id", (None,) * 6)[3] == 1  # notnull flag
        has_claim_text = "claim_text" in col_map
        has_temporal = "valid_from" in col_map and "valid_until" in col_map
        has_new_node_id = "new_node_id" in col_map

        if not needs_recreate and has_claim_text and has_temporal and has_new_node_id:
            return  # Already migrated

        if needs_recreate:
            # Recreate table: old_node_id NOT NULL → nullable, add claim_text + temporal +
            # new_node_id columns. new_node_id is baked into _pc_new directly rather than left
            # to the ALTER TABLE branch below -- this branch and that one are mutually
            # exclusive within a single call, so a DB old enough to need recreate would
            # otherwise not pick up new_node_id until some later re-open (spec section 10.10).
            self._conn.executescript("""
                CREATE TABLE IF NOT EXISTS _pc_new (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    old_node_id TEXT,
                    new_content TEXT NOT NULL,
                    category TEXT NOT NULL DEFAULT '',
                    reason TEXT NOT NULL DEFAULT '',
                    source_sessions TEXT NOT NULL DEFAULT '[]',
                    detected_at TEXT NOT NULL,
                    detected_by TEXT NOT NULL DEFAULT 'co-retrieval',
                    status TEXT NOT NULL DEFAULT 'pending',
                    resolved_at TEXT,
                    claim_text TEXT,
                    valid_from TEXT,
                    valid_until TEXT,
                    new_node_id TEXT
                );
                INSERT INTO _pc_new (id, old_node_id, new_content, category, reason,
                    source_sessions, detected_at, detected_by, status, resolved_at)
                SELECT id, old_node_id, new_content, category, reason,
                    source_sessions, detected_at, detected_by, status, resolved_at
                FROM pending_contradictions;
                DROP TABLE pending_contradictions;
                ALTER TABLE _pc_new RENAME TO pending_contradictions;
            """)
            self._conn.commit()
        else:
            if not has_claim_text:
                self._conn.execute(
                    "ALTER TABLE pending_contradictions ADD COLUMN claim_text TEXT"
                )
            # Per-column, NOT gated behind the combined has_temporal check (adversarial
            # verification finding, 2026-07-15): a process interrupted between two sequential
            # ALTER TABLE calls (OOM kill, kill -9, forced restart) can leave exactly one of the
            # two columns present. A combined check would then unconditionally re-add the column
            # that already exists -> sqlite3.OperationalError: duplicate column name -> a
            # PERMANENT poison-pill (every future open of that DB file crashes identically).
            # Matches the per-column idiom already used by _migrate_knowledge_table /
            # _migrate_access_stats_table in this same file. new_node_id follows the same
            # idiom for the same reason (spec section 10.10).
            if "valid_from" not in col_map:
                self._conn.execute(
                    "ALTER TABLE pending_contradictions ADD COLUMN valid_from TEXT"
                )
            if "valid_until" not in col_map:
                self._conn.execute(
                    "ALTER TABLE pending_contradictions ADD COLUMN valid_until TEXT"
                )
            if not has_new_node_id:
                self._conn.execute(
                    "ALTER TABLE pending_contradictions ADD COLUMN new_node_id TEXT"
                )
            self._conn.commit()

    def _migrate_chunk_links_table(self) -> None:
        """Migrate chunk_links from rowid-based to chunk-ID-based schema.

        Old schema: (source_rowid INTEGER, target_rowid INTEGER, similarity)
        New schema: (source_id TEXT, target_id TEXT, similarity)

        Chunk IDs are globally unique across shards, unlike rowids.
        """
        row = self._conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='chunk_links'"
        ).fetchone()
        if row is None:
            return
        cols = {
            r[1]
            for r in self._conn.execute("PRAGMA table_info(chunk_links)").fetchall()
        }
        if "source_id" in cols:
            return  # Already migrated

        if "source_rowid" in cols:
            # Recreate with new schema — existing links become stale
            # (rowids are meaningless after sharding) so we drop them.
            # They'll be rebuilt on next `recall build`.
            self._conn.executescript("""
                DROP TABLE IF EXISTS chunk_links;
                CREATE TABLE chunk_links (
                    source_id TEXT NOT NULL,
                    target_id TEXT NOT NULL,
                    similarity REAL NOT NULL,
                    PRIMARY KEY (source_id, target_id)
                );
                CREATE INDEX IF NOT EXISTS idx_chunk_links_source ON chunk_links(source_id);
            """)
            self._conn.commit()

    def _needs_clusters_fts_migration(self) -> bool:
        """Check if clusters_fts schema differs from current definition."""
        row = self._conn.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' AND name='clusters_fts'"
        ).fetchone()
        if row is None:
            return False
        return _normalize_ddl(row[0] or "") != _normalize_ddl(_CLUSTERS_FTS_TABLE_SQL)

    def _needs_fts_migration(self) -> bool:
        """Check if the FTS table's definition differs from the current schema.

        Compares the full normalized DDL (whitespace-collapsed, lowercased)
        rather than checking for a single keyword.  This detects any change
        to the tokenizer config, column weights, or tokenchars.
        """
        row = self._conn.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' AND name='chunks_fts'"
        ).fetchone()
        if row is None:
            return False
        return _normalize_ddl(row[0] or "") != _normalize_ddl(_FTS_TABLE_SQL)

    def _needs_knowledge_fts_migration(self) -> bool:
        """Check if the knowledge FTS definition differs from the current schema."""
        row = self._conn.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' AND name='knowledge_fts'"
        ).fetchone()
        if row is None:
            return False
        return _normalize_ddl(row[0] or "") != _normalize_ddl(_KNOWLEDGE_FTS_TABLE_SQL)

    @property
    def _access(self) -> sqlite3.Connection:
        """access.db's connection, opened on first use (see ``_access_conn``)."""
        conn = self.__dict__.get("_access_db")
        if conn is None:
            conn = self._access_db = _access_conn(self._path)
        return conn

    def close(self) -> None:
        """Close the database connections."""
        self._conn.close()
        if self.__dict__.get("_access_db") is not None:
            self._access_db.close()

    def __enter__(self) -> RecallDB:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self._conn.close()
        except Exception:
            pass
        try:
            if self.__dict__.get("_access_db") is not None:
                self._access_db.close()
        except Exception:
            pass

    @property
    def path(self) -> Path:
        return self._path

    def data_version(self) -> int | None:
        """This connection's PRAGMA data_version, or None if it cannot be read here.

        The value moves when ANOTHER connection commits to this file or runs a TRUNCATE (or RESTART)
        checkpoint on it, and never on this connection's own commits or checkpoints, or a close.
        """
        try:
            return self._conn.execute("PRAGMA data_version").fetchone()[0]
        except Exception:
            return None

    def first_chunk_row(self) -> int | None:
        """The lowest row number in the chunk table, 0 when it is empty, or None if it cannot be read here.

        A full save deletes every chunk and writes all again, and AUTOINCREMENT never uses a number twice, so
        this moves with every full save and with nothing else.
        """
        try:
            return self._conn.execute("SELECT MIN(rowid) FROM chunks").fetchone()[0] or 0
        except Exception:
            return None

    @property
    def mtime(self) -> float:
        """File modification time of the database (for cache invalidation)."""
        try:
            return self._path.stat().st_mtime
        except OSError:
            return 0.0

    # -- chunks CRUD -------------------------------------------------------

    @staticmethod
    def _query_tail_chunk_from_row(row) -> TranscriptChunk:
        from synapt.recall.core import TranscriptChunk

        return TranscriptChunk(
            id=row["id"],
            session_id=row["session_id"],
            timestamp=row["timestamp"],
            turn_index=row["turn_index"],
            user_text=row["user_text"],
            assistant_text=row["assistant_text"],
            tools_used=json.loads(row["tools_used"]) if row["tools_used"] else [],
            files_touched=(
                json.loads(row["files_touched"]) if row["files_touched"] else []
            ),
            tool_content=row["tool_content"] or "",
            date_text=row["date_text"] or "",
            transcript_path=row["transcript_path"] or "",
            byte_offset=row["byte_offset"],
            byte_length=row["byte_length"],
            agent_id=row["agent_id"],
        )

    def session_ids(self, table: str = "chunks") -> set[str]:
        """Every session with a turn in *table* (``chunks`` or ``query_tail_chunks``), from its session index."""
        if table not in ("chunks", "query_tail_chunks"):
            raise ValueError(f"session_ids: unknown table {table!r}")
        return {row[0] for row in self._conn.execute(f"SELECT DISTINCT session_id FROM {table}")}

    def turn_names(self, session_ids: set[str], table: str = "chunks") -> dict[str, str]:
        """Chunk id to session id for the stored turns of *session_ids*. No turn text is read."""
        if table not in ("chunks", "query_tail_chunks"):
            raise ValueError(f"turn_names: unknown table {table!r}")
        names: dict[str, str] = {}
        for session_id in session_ids:
            for row in self._conn.execute(
                f"SELECT id FROM {table} WHERE session_id = ? AND turn_index >= 0", (session_id,)
            ):
                names[row[0]] = session_id
        return names

    def names_beside(self, session_ids: set[str]) -> dict[str, str]:
        """``turn_names`` for every stored session that shares its first 8 characters with one of these.

        Where a tail row and a base row hold one id, the base row has it.
        """
        return _names_beside(session_ids, self, [self])

    def load_query_tail_cursor(self, source_key: str) -> dict | None:
        row = self._conn.execute(
            "SELECT * FROM query_tail_cursors WHERE source_key = ?",
            (source_key,),
        ).fetchone()
        return dict(row) if row is not None else None

    def load_query_tail_cursor_for_session(self, session_id: str) -> dict | None:
        """Load the newest overlay cursor bound to one transcript session."""
        row = self._conn.execute(
            "SELECT * FROM query_tail_cursors WHERE session_id = ? "
            "ORDER BY last_success_at DESC LIMIT 1",
            (session_id,),
        ).fetchone()
        return dict(row) if row is not None else None

    def load_query_tail_cursors(self) -> list[dict]:
        """Load every committed query-tail cursor."""
        rows = self._conn.execute(
            "SELECT * FROM query_tail_cursors ORDER BY source_key"
        ).fetchall()
        return [dict(row) for row in rows]

    def load_query_tail_chunks_for_source(self, source_key: str) -> list:
        """The overlay rows belonging to ONE source generation.

        Deliberately not ``load_query_tail_chunks(session_ids)``: one session can
        hold several generations, and retiring one is decided on that
        generation's own turns.
        """
        rows = self._conn.execute(
            "SELECT * FROM query_tail_chunks WHERE source_key = ? "
            "ORDER BY byte_offset",
            (source_key,),
        ).fetchall()
        return [self._query_tail_chunk_from_row(row) for row in rows]

    def base_turn_digests(self, session_id: str) -> set:
        """Content digests of this session's BASE chunks -- never the overlay.

        Reads ``chunks`` directly. ``load_session_chunks`` MERGES the overlay
        into its result, so a coverage predicate built on it would match the
        overlay against itself, read as covered, and authorise a DELETE of every
        cursor.

        NOT filtered by ``query_tail_suppressed_sessions``: suppression is about
        what a READER is shown, not about whether the base holds the rows, and
        the overlay's whole job is to suppress the base until it retires. A veto
        there would mean no suppressed session could ever be retired -- which is
        every session with an overlay.

        ``turn_index >= 0`` is PARITY WITH THE SHARD READ, not an optimisation.
        Journal rows carry the same session_id at turn_index -1, so without it
        this reader sees rows the overlay has no counterpart for -- and a
        suppressing cursor then fails the subset test and can NEVER retire,
        which is the exact class this change exists to remove. The shard path
        gets it for free because ``load_session_chunks`` passes
        ``include_journal=False``.
        """
        rows = self._conn.execute(
            "SELECT user_text, assistant_text, timestamp FROM chunks "
            "WHERE session_id = ? AND turn_index >= 0",
            (session_id,),
        ).fetchall()
        return {
            query_tail_turn_digest(r["user_text"], r["assistant_text"], r["timestamp"])
            for r in rows
        }

    def query_tail_suppressed_sessions(self) -> set[str]:
        """Return sessions whose replacement overlay hides every base row."""
        rows = self._conn.execute(
            "SELECT DISTINCT session_id FROM query_tail_cursors "
            "WHERE suppresses_base = 1"
        ).fetchall()
        return {row["session_id"] for row in rows}

    def session_indexed_extent(self, session_id: str) -> dict | None:
        """Return the last searchable transcript turn stored in base chunks."""
        row = self._conn.execute(
            "SELECT byte_offset, byte_length, turn_index, timestamp, transcript_path "
            "FROM chunks WHERE session_id = ? AND turn_index >= 0 "
            # Every part of a split turn shares its byte_offset; the start is the first part.
            "AND byte_offset >= 0 ORDER BY byte_offset DESC, turn_index ASC LIMIT 1",
            (session_id,),
        ).fetchone()
        if row is None:
            return None
        return {
            "observed_complete_offset": row["byte_offset"] + row["byte_length"],
            "rewind_offset": row["byte_offset"],
            "rewind_turn_index": row["turn_index"],
            "latest_projected_timestamp": row["timestamp"] or "",
            "transcript_path": row["transcript_path"] or "",
        }

    def clear_query_tail(self, source_key: str) -> None:
        """Retire an overlay only after its coverage exists in the base index."""
        with self._conn:
            self._conn.execute(
                "DELETE FROM query_tail_chunks WHERE source_key = ?",
                (source_key,),
            )
            self._conn.execute(
                "DELETE FROM query_tail_cursors WHERE source_key = ?",
                (source_key,),
            )

    def clear_query_tail_session(self, session_id: str) -> None:
        """Discard every prior source generation for one session."""
        with self._conn:
            self._conn.execute(
                "DELETE FROM query_tail_chunks WHERE session_id = ?",
                (session_id,),
            )
            self._conn.execute(
                "DELETE FROM query_tail_cursors WHERE session_id = ?",
                (session_id,),
            )

    def retire_absorbed_query_tails(self) -> None:
        """Retire overlays the base can prove it absorbed -- BY CONTENT.

        Coverage decides, not the source key. The key hashes ``st_ino``, so a
        compaction rewrite (the source legitimately moving on) breaks it
        permanently, and the cursor was skipped FOREVER while the base held
        every turn. Measured on the live store 2026-09-30: 52 of 58 cursors.
        """
        for cursor in self.load_query_tail_cursors():
            if query_tail_coverage_complete(
                self.load_query_tail_chunks_for_source(cursor["source_key"]),
                self.base_turn_digests(cursor["session_id"]),
                bool(cursor.get("suppresses_base")),
            ):
                self.clear_query_tail(cursor["source_key"])

    def replace_query_tail(
        self,
        *,
        source_key: str,
        session_id: str,
        rewind_offset: int,
        chunks: list[TranscriptChunk],
        cursor: dict,
        retire_other_generations: bool = False,
        retire_source_keys: tuple[str, ...] = (),
    ) -> None:
        """Atomically replace one reparsed tail and advance its cursor.

        ``retire_other_generations`` also takes away the session's rows and cursors under every other source key,
        in the same transaction, so a replaced source never leaves a moment with neither generation searchable.
        ``retire_source_keys`` does the same for the named keys only.
        """
        with self._conn:
            for old_key in retire_source_keys:
                if old_key == source_key:
                    continue
                self._conn.execute("DELETE FROM query_tail_chunks WHERE source_key = ?", (old_key,))
                self._conn.execute("DELETE FROM query_tail_cursors WHERE source_key = ?", (old_key,))
            if retire_other_generations:
                self._conn.execute(
                    "DELETE FROM query_tail_chunks WHERE session_id = ? AND source_key != ?",
                    (session_id, source_key),
                )
                self._conn.execute(
                    "DELETE FROM query_tail_cursors WHERE session_id = ? AND source_key != ?",
                    (session_id, source_key),
                )
            self._conn.execute(
                "DELETE FROM query_tail_chunks "
                "WHERE source_key = ? AND byte_offset >= ?",
                (source_key, rewind_offset),
            )
            for chunk in chunks:
                self._conn.execute(
                    "INSERT OR REPLACE INTO query_tail_chunks "
                    "(id, source_key, session_id, timestamp, turn_index, user_text, "
                    " assistant_text, tools_used, files_touched, tool_content, date_text, "
                    " transcript_path, byte_offset, byte_length, agent_id) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        chunk.id,
                        source_key,
                        session_id,
                        chunk.timestamp,
                        chunk.turn_index,
                        chunk.user_text,
                        chunk.assistant_text,
                        json.dumps(chunk.tools_used),
                        json.dumps(chunk.files_touched),
                        chunk.tool_content,
                        chunk.date_text,
                        chunk.transcript_path,
                        chunk.byte_offset,
                        chunk.byte_length,
                        chunk.agent_id,
                    ),
                )
            self._conn.execute(
                "INSERT OR REPLACE INTO query_tail_cursors "
                "(source_key, session_id, transcript_path, observed_complete_offset, "
                " rewind_offset, rewind_turn_index, source_size, source_mtime_ns, "
                " observed_prefix_sha256, "
                " suppresses_base, latest_projected_timestamp, last_attempt_at, "
                " last_success_at, turn_numbers_proven) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    source_key,
                    session_id,
                    cursor["transcript_path"],
                    cursor["observed_complete_offset"],
                    cursor["rewind_offset"],
                    cursor["rewind_turn_index"],
                    cursor["source_size"],
                    cursor["source_mtime_ns"],
                    cursor["observed_prefix_sha256"],
                    int(cursor.get("suppresses_base", False)),
                    cursor.get("latest_projected_timestamp", ""),
                    cursor["last_attempt_at"],
                    cursor["last_success_at"],
                    int(cursor.get("turn_numbers_proven", False)),
                ),
            )

    def load_query_tail_chunks(
        self, session_ids: list[str] | None = None,
    ) -> list[TranscriptChunk]:
        """Load overlay chunks, optionally bounded to a set of sessions.

        ``session_ids=None`` keeps the whole-table read, for callers whose
        subject really is the whole overlay population. Given ids, the read
        is served by ``idx_query_tail_session`` instead of a full scan --
        measured on the synapt store's 23,753-row overlay: 4.01 s for the
        full ``SELECT *`` against 0.03 s for one session's rows.

        Rows come back in ``rowid`` order in both forms, so a caller that
        relies on the first chunk for a session seeing the lowest rowid
        (``session_overview``'s ``transcript_path``) keeps that guarantee.
        """
        if session_ids is None:
            rows = self._conn.execute(
                "SELECT * FROM query_tail_chunks ORDER BY rowid"
            ).fetchall()
            return [self._query_tail_chunk_from_row(row) for row in rows]
        unique_ids = list(dict.fromkeys(session_ids))
        if not unique_ids:
            return []
        rows = []
        for offset in range(0, len(unique_ids), 900):
            batch = unique_ids[offset:offset + 900]
            placeholders = ",".join("?" for _ in batch)
            rows.extend(
                self._conn.execute(
                    "SELECT * FROM query_tail_chunks WHERE session_id IN ("
                    + placeholders + ") ORDER BY rowid",
                    batch,
                ).fetchall()
            )
        rows.sort(key=lambda row: row["rowid"])
        return [self._query_tail_chunk_from_row(row) for row in rows]

    def load_query_tail_overview_rows(self) -> list:
        """Overlay rows carrying only what ``session_overview`` aggregates.

        The overview needs a session's identity, turn index, timestamp,
        agent and transcript path -- never the chunk text. Reading five
        narrow columns instead of ``SELECT *`` skips the overlay's ~57 MB
        of payload: measured 4.01 s against 0.16 s on the synapt store's
        23,753-row overlay. Rowid order is preserved so the
        first-path-for-a-session behaviour is unchanged.
        """
        return self._conn.execute(
            "SELECT session_id, turn_index, timestamp, agent_id, transcript_path "
            "FROM query_tail_chunks ORDER BY rowid"
        ).fetchall()

    def query_tail_chunk_refs(self) -> list[tuple[str, str]]:
        """Return lightweight ``(id, session_id)`` overlay identities."""
        return [
            (row["id"], row["session_id"])
            for row in self._conn.execute(
                "SELECT id, session_id FROM query_tail_chunks"
            ).fetchall()
        ]

    def query_tail_chunk_count(self) -> int:
        """Count query-tail chunks without hydrating their content."""
        row = self._conn.execute("SELECT COUNT(*) FROM query_tail_chunks").fetchone()
        return row[0] if row else 0

    def load_query_tail_chunk_by_rowid(self, rowid: int) -> TranscriptChunk | None:
        row = self._conn.execute(
            "SELECT * FROM query_tail_chunks WHERE rowid = ?",
            (rowid,),
        ).fetchone()
        return self._query_tail_chunk_from_row(row) if row is not None else None

    def load_query_tail_chunks_by_rowids(
        self, rowids: list[int],
    ) -> dict[int, TranscriptChunk]:
        if not rowids:
            return {}
        loaded: dict[int, TranscriptChunk] = {}
        for offset in range(0, len(rowids), 900):
            batch = rowids[offset:offset + 900]
            placeholders = ",".join("?" for _ in batch)
            rows = self._conn.execute(
                "SELECT * FROM query_tail_chunks WHERE rowid IN (" + placeholders + ")",
                batch,
            ).fetchall()
            for row in rows:
                loaded[row["rowid"]] = self._query_tail_chunk_from_row(row)
        return loaded

    def load_query_tail_chunks_by_ids(self, ids: list[str]) -> list[TranscriptChunk]:
        """The query-tail chunks with these ids, read through the unique index on ``id``."""
        found: list[TranscriptChunk] = []
        for offset in range(0, len(ids), 900):
            batch = ids[offset:offset + 900]
            placeholders = ",".join("?" for _ in batch)
            found.extend(
                self._query_tail_chunk_from_row(row)
                for row in self._conn.execute(
                    "SELECT * FROM query_tail_chunks WHERE id IN (" + placeholders + ")", batch,
                ).fetchall()
            )
        return found

    def query_tail_ids_among(self, ids: list[str]) -> set[str]:
        """The subset of ``ids`` that the query tail holds, read through the unique index on ``id``.

        A lookup that filters a few hits needs only those ids, not every tail row's id.
        """
        found: set[str] = set()
        wanted = [i for i in dict.fromkeys(ids) if i is not None]
        for offset in range(0, len(wanted), 900):
            batch = wanted[offset:offset + 900]
            placeholders = ",".join("?" for _ in batch)
            found.update(
                row[0]
                for row in self._conn.execute(
                    "SELECT id FROM query_tail_chunks WHERE id IN (" + placeholders + ")", batch,
                ).fetchall()
            )
        return found

    def query_tail_id_rowid_map(self) -> dict[str, int]:
        return {
            row["id"]: row["rowid"]
            for row in self._conn.execute(
                "SELECT rowid, id FROM query_tail_chunks"
            ).fetchall()
        }

    def query_tail_fts_search(
        self, query: str, limit: int = 100,
    ) -> list[tuple[int, float]]:
        fts_query = _escape_fts_query(query)
        if not fts_query:
            return []
        rows = self._conn.execute(
            f"SELECT query_tail_fts.rowid, "
            f"-bm25(query_tail_fts, {_FTS_WEIGHTS}) AS score "
            "FROM query_tail_fts WHERE query_tail_fts MATCH ? "
            "ORDER BY score DESC LIMIT ?",
            (fts_query, limit),
        ).fetchall()
        if not rows and len(_any_word_tokens(query)) > 1:
            rows = self._conn.execute(
                f"SELECT query_tail_fts.rowid, "
                f"-bm25(query_tail_fts, {_FTS_WEIGHTS}) AS score "
                "FROM query_tail_fts WHERE query_tail_fts MATCH ? "
                "ORDER BY score DESC LIMIT ?",
                (_escape_fts_query(query, use_or=True), limit),
            ).fetchall()
        return [(row[0], row[1]) for row in rows]

    def query_tail_fts_search_raw(
        self, fts_query: str, limit: int = 100,
    ) -> list[tuple[int, float]]:
        if not fts_query:
            return []
        rows = self._conn.execute(
            f"SELECT query_tail_fts.rowid, "
            f"-bm25(query_tail_fts, {_FTS_WEIGHTS}) AS score "
            "FROM query_tail_fts WHERE query_tail_fts MATCH ? "
            "ORDER BY score DESC LIMIT ?",
            (fts_query, limit),
        ).fetchall()
        return [(row[0], row[1]) for row in rows]

    def query_tail_fts_search_by_session(
        self, query: str, session_ids: list[str], limit: int = 100,
    ) -> list[tuple[int, float]]:
        fts_query = _escape_fts_query(query)
        if not fts_query or not session_ids:
            return []
        placeholders = ",".join("?" for _ in session_ids)
        rows = self._conn.execute(
            f"SELECT query_tail_fts.rowid, "
            f"-bm25(query_tail_fts, {_FTS_WEIGHTS}) AS score "
            "FROM query_tail_fts JOIN query_tail_chunks c "
            "ON c.rowid = query_tail_fts.rowid "
            "WHERE query_tail_fts MATCH ? "
            f"AND c.session_id IN ({placeholders}) "
            "ORDER BY score DESC LIMIT ?",
            (fts_query, *session_ids, limit),
        ).fetchall()
        return [(row[0], row[1]) for row in rows]

    def save_chunks(
        self, chunks: list[TranscriptChunk], carried: "dict[str, tuple[bytes, bytes]] | None" = None,
    ) -> int:
        """Replace all chunks in the database and rebuild the FTS5 index.

        Preserves an embedding when a chunk with the same ID has the same text,
        so a stored vector always belongs to the text beside it. ``carried``
        (from :func:`vectors_by_chunk_id`) supplies vectors held elsewhere.
        Returns how many vectors were dropped because the text changed.
        """
        cur = self._conn.cursor()

        # Snapshot existing embeddings keyed by chunk ID before wiping
        existing_embs = dict(carried or {})
        existing_embs.update(vectors_by_chunk_id(self._conn))

        # Disable triggers during bulk delete to avoid per-row FTS deletes
        # (we do a single 'delete-all' instead, which is O(1) vs O(n))
        cur.execute("DROP TRIGGER IF EXISTS chunks_ad")
        cur.execute("DELETE FROM chunks")
        cur.execute("INSERT INTO chunks_fts(chunks_fts) VALUES ('delete-all')")
        # Re-create the delete trigger (use execute(), NOT executescript() —
        # executescript implicitly commits, breaking our transaction atomicity)
        cur.execute(
            "CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN "
            "  INSERT INTO chunks_fts(chunks_fts, rowid, user_text, assistant_text, "
            "    tools_used, files_touched, tool_content, date_text) "
            "  VALUES ('delete', old.rowid, old.user_text, old.assistant_text, "
            "    old.tools_used, old.files_touched, old.tool_content, old.date_text); "
            "END;"
        )

        # Insert in order (rowid = insertion order, 1-based).
        # Carry over embeddings by matching chunk IDs.
        total = len(chunks)
        log_interval = max(500, total // 10)  # Every 500 or 10%, whichever is larger
        t0 = time.monotonic()
        dropped = 0
        for i, chunk in enumerate(chunks, 1):
            tools_used = json.dumps(chunk.tools_used)
            files_touched = json.dumps(chunk.files_touched)
            emb_blob = None
            held = existing_embs.get(chunk.id)
            if held is not None and held[0] == _chunk_text_digest(
                chunk.user_text, chunk.assistant_text, chunk.tool_content, tools_used, files_touched, chunk.date_text,
            ):
                emb_blob = held[1]
            elif held is not None:
                dropped += 1
            cur.execute(
                "INSERT INTO chunks "
                "(id, session_id, timestamp, turn_index, user_text, assistant_text, "
                " tools_used, files_touched, tool_content, date_text, "
                " transcript_path, byte_offset, byte_length, agent_id, embedding) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    chunk.id,
                    chunk.session_id,
                    chunk.timestamp,
                    chunk.turn_index,
                    chunk.user_text,
                    chunk.assistant_text,
                    tools_used,
                    files_touched,
                    chunk.tool_content,
                    chunk.date_text,
                    chunk.transcript_path,
                    chunk.byte_offset,
                    chunk.byte_length,
                    chunk.agent_id,
                    emb_blob,
                ),
            )
            if i % log_interval == 0 or i == total:
                now = time.monotonic()
                elapsed = now - t0
                rate = i / elapsed if elapsed > 0 else 0
                eta = (total - i) / rate if rate > 0 else 0
                logger.info(
                    "FTS5 index: %d/%d chunks (%.0f/s, %.0fs remaining)",
                    i, total, rate, eta,
                )
        # The content hash does not cover every embedded column, so a drop also forgets the hash: the next open
        # then embeds what is missing.
        if dropped:
            cur.execute("DELETE FROM metadata WHERE key = 'embedding_hash'")
        self._conn.commit()
        elapsed = time.monotonic() - t0
        logger.info("FTS5 index: committed %d chunks in %.1fs", total, elapsed)
        return dropped

    def load_turns_not_read(self, read_now: set[str]) -> list[TranscriptChunk]:
        """The stored turns of every session that is not in *read_now*, ordered by rowid.

        Journal entries and channel messages stand in the same table and are left out: every build makes
        them anew from their own files. The query tail is not asked, since no build empties it.
        """
        left = [s for s in self.session_ids() if s not in read_now and not s.startswith("channel_")]
        if not left:
            return []
        return self.load_chunks(
            "WHERE turn_index >= 0 AND session_id IN (SELECT value FROM json_each(?)) ", (json.dumps(left),)
        )

    def load_chunks(self, where: str = "", args: tuple = ()) -> list[TranscriptChunk]:
        """Load the chunks of the database that *where* (SQL, all by default) selects, ordered by rowid."""
        from synapt.recall.core import TranscriptChunk

        rows = self._conn.execute(
            "SELECT id, session_id, timestamp, turn_index, "
            "user_text, assistant_text, tools_used, files_touched, "
            "tool_content, date_text, transcript_path, byte_offset, byte_length, "
            "agent_id "
            f"FROM chunks {where}ORDER BY rowid",
            args,
        ).fetchall()

        chunks = []
        for r in rows:
            chunks.append(TranscriptChunk(
                id=r["id"],
                session_id=r["session_id"],
                timestamp=r["timestamp"],
                turn_index=r["turn_index"],
                user_text=r["user_text"],
                assistant_text=r["assistant_text"],
                tools_used=json.loads(r["tools_used"]) if r["tools_used"] else [],
                files_touched=json.loads(r["files_touched"]) if r["files_touched"] else [],
                tool_content=r["tool_content"] or "",
                date_text=r["date_text"] or "",
                transcript_path=r["transcript_path"] or "",
                byte_offset=r["byte_offset"] if r["byte_offset"] is not None else -1,
                byte_length=r["byte_length"] if r["byte_length"] is not None else 0,
                agent_id=r["agent_id"],
            ))
        return chunks

    def iter_chunk_keys(self, table: str = "chunks"):  # noqa: ANN201
        """Each row's ``(id, session_id, timestamp)``, one at a time, for a caller that only counts."""
        if table not in ("chunks", "query_tail_chunks"):
            raise ValueError(f"no such chunk table: {table!r}")
        for row in self._conn.execute(f"SELECT id, session_id, timestamp FROM {table}"):
            yield row[0], row[1], row[2]

    def load_chunk_headers(self) -> list[TranscriptChunk]:
        """Load lightweight chunk metadata, ordered by rowid."""
        return self._chunk_headers("chunks")

    def load_query_tail_chunk_headers(self) -> list[TranscriptChunk]:
        """The same metadata for the side table's chunks: on a store long without a build that table is large."""
        return self._chunk_headers("query_tail_chunks")

    def _header_rows_from_indexes(self) -> list[dict] | None:
        """The header columns of ``chunks``, read from two indexes and not from the rows.

        date_text and agent_id lie behind the texts in a row, so reading them there makes SQLite
        walk every page of every text: the whole store, for a list of names. Both indexes exist
        already, and date_text is made from the timestamp again, once a day. None when an index is
        missing (an old store opened read-only); the caller then reads the rows.
        """
        from synapt.recall.core import _build_date_text

        # One view for both reads: a build that lands between them writes every row anew under other rowids.
        own_view = not self._conn.in_transaction
        if own_view:
            self._conn.execute("BEGIN")
        try:
            ids = dict(self._conn.execute(
                "SELECT rowid, id FROM chunks INDEXED BY sqlite_autoindex_chunks_1"
            ).fetchall())
            heads = self._conn.execute(
                "SELECT rowid, session_id, timestamp, turn_index, agent_id "
                "FROM chunks INDEXED BY idx_chunks_overview_covering"
            ).fetchall()
        except sqlite3.OperationalError as exc:
            if "no such index" not in str(exc):
                raise
            return None
        finally:
            if own_view:
                self._conn.execute("COMMIT")
        heads.sort(key=lambda r: r[0])

        texts: dict[str, str] = {}

        def date_text(timestamp: str) -> str:
            utc = timestamp[10:11] == "T" and timestamp.endswith(("Z", "+00:00"))
            day = timestamp[:10] if utc else timestamp
            if day not in texts:
                texts[day] = _build_date_text(timestamp)
            return texts[day]

        return [
            {
                "id": ids[r[0]], "session_id": r[1], "timestamp": r[2], "turn_index": r[3],
                "date_text": date_text(r[2]), "agent_id": r[4],
            }
            for r in heads
        ]

    def _chunk_headers(self, table: str) -> list[TranscriptChunk]:
        from synapt.recall.core import TranscriptChunk

        rows = self._header_rows_from_indexes() if table == "chunks" else None
        if rows is None:
            rows = self._conn.execute(
                "SELECT id, session_id, timestamp, turn_index, date_text, agent_id "
                f"FROM {table} ORDER BY rowid"
            ).fetchall()

        return [
            TranscriptChunk(
                id=r["id"],
                session_id=r["session_id"],
                timestamp=r["timestamp"],
                turn_index=r["turn_index"],
                user_text="",
                assistant_text="",
                tools_used=[],
                files_touched=[],
                tool_content="",
                date_text=r["date_text"] or "",
                transcript_path="",
                byte_offset=-1,
                byte_length=0,
                agent_id=r["agent_id"],  # a header without its owner would pass the per-agent filter
            )
            for r in rows
        ]

    def load_chunk_by_rowid(self, rowid: int) -> TranscriptChunk | None:
        """Load one chunk by rowid."""
        from synapt.recall.core import TranscriptChunk

        r = self._conn.execute(
            "SELECT id, session_id, timestamp, turn_index, "
            "user_text, assistant_text, tools_used, files_touched, "
            "tool_content, date_text, transcript_path, byte_offset, byte_length "
            "FROM chunks WHERE rowid = ?",
            (rowid,),
        ).fetchone()
        if r is None:
            return None

        return TranscriptChunk(
            id=r["id"],
            session_id=r["session_id"],
            timestamp=r["timestamp"],
            turn_index=r["turn_index"],
            user_text=r["user_text"],
            assistant_text=r["assistant_text"],
            tools_used=json.loads(r["tools_used"]) if r["tools_used"] else [],
            files_touched=json.loads(r["files_touched"]) if r["files_touched"] else [],
            tool_content=r["tool_content"] or "",
            date_text=r["date_text"] or "",
            transcript_path=r["transcript_path"] or "",
            byte_offset=r["byte_offset"] if r["byte_offset"] is not None else -1,
            byte_length=r["byte_length"] if r["byte_length"] is not None else 0,
        )

    def distinct_tools_files(
        self,
        exclude_sessions: set[str] | None = None,
        exclude_chunk_ids: set[str] | None = None,
        table: str = "chunks",
    ) -> tuple[set[str], set[str]]:
        """Distinct tools/files across all chunks without hydrating bodies. ``table`` is ``chunks`` or
        ``query_tail_chunks``, whose rows carry the same two columns.

        tools_used / files_touched are stored as JSON arrays
        (json.dumps at write), so the distinct sets aggregate in SQLite via
        json_each -- no row bodies fetched, no Python objects built. The
        CASE guard keeps non-array column values (empty-string defaults,
        legacy rows) out of json_each, which would raise on malformed
        JSON. Exclusions are applied IN SQL, not by set subtraction: a tool
        present in both an excluded and a kept chunk must survive, and only
        per-row filtering gives that.
        """
        if table not in ("chunks", "query_tail_chunks"):
            raise ValueError(f"no such chunk table: {table!r}")
        tools: set[str] = set()
        files: set[str] = set()
        where = []
        params: list = []
        if exclude_sessions:
            sessions = sorted(exclude_sessions)
            where.append(
                f"session_id NOT IN ({','.join('?' * len(sessions))})"
            )
            params.extend(sessions)
        if exclude_chunk_ids:
            ids = sorted(exclude_chunk_ids)
            where.append(f"id NOT IN ({','.join('?' * len(ids))})")
            params.extend(ids)
        where_sql = f" WHERE {' AND '.join(where)}" if where else ""
        for col, out in (("tools_used", tools), ("files_touched", files)):
            try:
                rows = self._conn.execute(
                    f"SELECT DISTINCT je.value FROM {table}, json_each("
                    f"CASE WHEN substr({table}.{col}, 1, 1) = '[' "
                    f"THEN {table}.{col} END) je{where_sql}",
                    params,
                ).fetchall()
            except sqlite3.OperationalError:
                # json1 unavailable on this build: fall back to decoding
                # just the two small columns in Python (still far under a
                # full-body hydration pass).
                rows = self._conn.execute(
                    f"SELECT DISTINCT {col} FROM {table}{where_sql}",
                    params,
                ).fetchall()
                import json as _json  # fallback decode path only
                for (raw,) in rows:
                    if isinstance(raw, str) and raw.startswith("["):
                        try:
                            out.update(v for v in _json.loads(raw) if v)
                        except ValueError:
                            continue
                continue
            out.update(
                r[0] for r in rows
                if isinstance(r[0], str) and r[0]
            )
        return tools, files

    def load_chunks_by_rowids(self, rowids: list[int]) -> dict[int, TranscriptChunk]:
        """Load multiple chunks by rowid with bounded SQL query count."""
        if not rowids:
            return {}

        from synapt.recall.core import TranscriptChunk

        loaded: dict[int, TranscriptChunk] = {}
        # Stay below SQLite's commonly configured 999-variable limit.
        for offset in range(0, len(rowids), 900):
            batch = rowids[offset:offset + 900]
            placeholders = ",".join("?" for _ in batch)
            rows = self._conn.execute(
                "SELECT rowid, id, session_id, timestamp, turn_index, "
                "user_text, assistant_text, tools_used, files_touched, "
                "tool_content, date_text, transcript_path, byte_offset, byte_length, "
                "agent_id FROM chunks WHERE rowid IN (" + placeholders + ")",
                batch,
            ).fetchall()
            for r in rows:
                loaded[r["rowid"]] = TranscriptChunk(
                    id=r["id"],
                    session_id=r["session_id"],
                    timestamp=r["timestamp"],
                    turn_index=r["turn_index"],
                    user_text=r["user_text"],
                    assistant_text=r["assistant_text"],
                    tools_used=json.loads(r["tools_used"]) if r["tools_used"] else [],
                    files_touched=(
                        json.loads(r["files_touched"]) if r["files_touched"] else []
                    ),
                    tool_content=r["tool_content"] or "",
                    date_text=r["date_text"] or "",
                    transcript_path=r["transcript_path"] or "",
                    byte_offset=r["byte_offset"] if r["byte_offset"] is not None else -1,
                    byte_length=r["byte_length"] if r["byte_length"] is not None else 0,
                    agent_id=r["agent_id"],
                )
        return loaded

    def load_chunks_by_ids(self, ids: list[str]) -> list[TranscriptChunk]:
        """The base chunks with these ids, in no order."""
        rowids: list[int] = []
        for offset in range(0, len(ids), 900):
            batch = ids[offset:offset + 900]
            placeholders = ",".join("?" for _ in batch)
            rowids.extend(r[0] for r in self._conn.execute(
                "SELECT rowid FROM chunks WHERE id IN (" + placeholders + ")", batch,
            ).fetchall())
        return list(self.load_chunks_by_rowids(rowids).values())

    @property
    def index_conn(self) -> sqlite3.Connection:
        """The connection for this file's INDEX tables (knowledge, clusters, summaries, access log, contradictions,
        overlay). ``ShardedRecallDB.index_conn`` is ``index.db``'s; neither is for reading chunks."""
        return self._conn

    def chunk_rows_by_ids(self, chunk_ids: list[str], table: str = "chunks") -> list:
        """Rows of the given chunks (id, session_id, timestamp, user_text, assistant_text, tools_used,
        files_touched), in no order. ``table`` is ``chunks`` or the overlay's ``query_tail_chunks``."""
        if table not in ("chunks", "query_tail_chunks"):
            raise ValueError(f"chunk_rows_by_ids: unknown table {table!r}")
        rows: list = []
        ids = list(dict.fromkeys(chunk_ids))
        for offset in range(0, len(ids), 900):
            batch = ids[offset:offset + 900]
            rows.extend(self._conn.execute(
                "SELECT id, session_id, timestamp, user_text, assistant_text, tools_used, files_touched "
                f"FROM {table} WHERE id IN (" + ",".join("?" for _ in batch) + ")",
                batch,
            ).fetchall())
        return rows

    def clusters_for_chunk_ids(self, chunk_ids: list[str], include_archived: bool = False) -> list[tuple[str, str]]:
        """``(chunk_id, cluster_id)`` for non-timeline clusters holding the given chunks; index tables only."""
        status_clause = "" if include_archived else "AND cl.status = 'active' "
        pairs: list[tuple[str, str]] = []
        ids = list(dict.fromkeys(chunk_ids))
        for offset in range(0, len(ids), 900):
            batch = ids[offset:offset + 900]
            pairs.extend((r[0], r[1]) for r in self._conn.execute(
                "SELECT cc.chunk_id, cl.cluster_id FROM cluster_chunks cc "
                "JOIN clusters cl ON cl.cluster_id = cc.cluster_id "
                "WHERE cc.chunk_id IN (" + ",".join("?" for _ in batch) + ") "
                f"AND cl.cluster_type != 'timeline' {status_clause}",
                batch,
            ).fetchall())
        return pairs

    def chunk_location(self, chunk_id: str, table: str = "chunks"):  # noqa: ANN201
        """The row that locates one chunk in its transcript, or None: transcript_path, byte_offset, byte_length,
        session_id, turn_index, timestamp. ``table`` is ``chunks`` or the overlay's ``query_tail_chunks``."""
        if table not in ("chunks", "query_tail_chunks"):
            raise ValueError(f"chunk_location: unknown table {table!r}")
        return self._conn.execute(
            "SELECT transcript_path, byte_offset, byte_length, session_id, turn_index, timestamp "
            f"FROM {table} WHERE id = ?",
            (chunk_id,),
        ).fetchone()

    def session_turn_spans(self) -> list[dict]:
        """Per-session first and last timestamp and turn count, over turns only (``turn_index >= 0``).

        The timeline's input. A sharded store answers this from its shards (``ShardedRecallDB``), never from
        ``index.db``'s chunks table, which in a store split by older code is a frozen pre-split copy.
        """
        rows = self._conn.execute(
            "SELECT session_id, MIN(timestamp) AS first_ts, "
            "MAX(timestamp) AS last_ts, COUNT(*) AS cnt "
            "FROM chunks WHERE turn_index >= 0 "
            "GROUP BY session_id ORDER BY first_ts"
        ).fetchall()
        return [
            {
                "session_id": r["session_id"],
                "first_ts": r["first_ts"],
                "last_ts": r["last_ts"],
                "chunk_count": r["cnt"],
            }
            for r in rows
        ]

    def session_overview(self) -> dict[str, dict]:
        """Return routing and listing metadata without materializing chunks.

        Split into two queries rather than one, deliberately: agent_id is
        NOT a per-session constant (a session can genuinely have multiple
        contributing agents -- resume.py and sharded_db.py both treat
        session_overview's ``agent_ids`` as a real multi-value set, unioned
        across chunks/shards, and resolve scope with ``agent_id in
        agent_ids``), so it stays a real ``GROUP_CONCAT(DISTINCT ...)``
        aggregate over every chunk. transcript_path IS a per-session
        constant (one source transcript file per session_id), so instead
        of folding it into the same per-chunk aggregate -- which would
        require covering it in the same index as the other four columns,
        at a measured ~22% insert-cost premium (recall#1147 follow-on,
        tracked privately) -- it is fetched via one lookup PER SESSION
        (a MIN(rowid) per session_id, restricted to rows that actually
        HAVE a transcript_path, matching the tolerance the old single-query
        MIN(NULLIF(transcript_path, '')) had for some rows being empty).
        Measured: this keeps the same read benefit as covering all five
        columns, at a lower per-insert cost (~18% vs ~22%), because the
        second query does N_SESSIONS lookups, not N_CHUNKS.
        """
        rows = self._conn.execute(
            "SELECT session_id, "
            "MIN(NULLIF(timestamp, '')) AS earliest_ts, "
            "MAX(NULLIF(timestamp, '')) AS latest_ts, "
            "SUM(CASE WHEN turn_index >= 0 THEN 1 ELSE 0 END) AS turn_count, "
            "SUM(CASE WHEN turn_index != -1 AND timestamp IS NOT NULL "
            "          AND timestamp != '' THEN 1 ELSE 0 END) AS activity_count, "
            "MAX(CASE WHEN turn_index != -1 THEN julianday(timestamp) END) AS activity_jd, "
            "MAX(CASE WHEN turn_index != -1 AND julianday(timestamp) IS NULL "
            "         THEN timestamp END) AS activity_raw, "
            "MAX(julianday(timestamp)) AS fallback_jd, "
            "MAX(CASE WHEN julianday(timestamp) IS NULL THEN timestamp END) AS fallback_raw "
            ", GROUP_CONCAT(DISTINCT CASE WHEN turn_index != -1 "
            "THEN NULLIF(agent_id, '') END) AS agent_ids "
            "FROM chunks GROUP BY session_id"
        ).fetchall()

        transcript_paths: dict[str, str] = {
            row["session_id"]: row["transcript_path"]
            for row in self._conn.execute(
                "SELECT session_id, transcript_path FROM chunks "
                "WHERE rowid IN ("
                "  SELECT MIN(rowid) FROM chunks "
                "  WHERE transcript_path != '' GROUP BY session_id"
                ")"
            ).fetchall()
        }

        result: dict[str, dict] = {}
        for row in rows:
            parsed = row["activity_jd"]
            raw = row["activity_raw"]
            if parsed is None and raw is None:
                parsed = row["fallback_jd"]
                raw = row["fallback_raw"]
            if parsed is not None:
                unix_seconds = (float(parsed) - 2440587.5) * 86400
                activity = (1, f"{unix_seconds:020.6f}")
            else:
                activity = (0, raw or "")
            result[row["session_id"]] = {
                "activity": activity,
                "earliest_ts": row["earliest_ts"] or "",
                "latest_ts": row["latest_ts"] or "",
                "turn_count": int(row["turn_count"] or 0),
                "has_real_activity": bool(row["activity_count"]),
                "transcript_path": transcript_paths.get(row["session_id"], ""),
                "agent_ids": frozenset(
                    part for part in (row["agent_ids"] or "").split(",") if part
                ),
            }
        return result

    def get_cached_shard_overview(
        self, generation_name: str, shard_name: str, schema_version: int
    ) -> dict[str, dict] | None:
        """Return a cached ``session_overview()`` result for one shard, or
        None on a cache miss.

        Never raises: a database that has never been through
        ``_ensure_schema()`` (a read-only-opened index.db older than this
        cache) has no ``shard_overview_cache`` table at all, and a
        corrupt/unreadable entry is possible if a write was interrupted
        mid-commit — both degrade to a miss rather than an error, the same
        courtesy-not-dependency shape as the Codex-session-cwd cache
        (``codex.py``'s ``_cwd_cache``). The handler catches ``DatabaseError``
        and not ``OperationalError``: a file that is not a database at all
        raises the PARENT, so a child-scoped handler would break this promise.
        """
        try:
            row = self._conn.execute(
                "SELECT overview_json FROM shard_overview_cache "
                "WHERE generation_name = ? AND shard_name = ? AND schema_version = ?",
                (generation_name, shard_name, schema_version),
            ).fetchone()
        except sqlite3.DatabaseError:
            return None
        if row is None:
            return None
        try:
            return _deserialize_shard_overview(row["overview_json"])
        except (json.JSONDecodeError, KeyError, TypeError, ValueError):
            return None

    def set_cached_shard_overview(
        self,
        generation_name: str,
        shard_name: str,
        schema_version: int,
        overview: dict[str, dict],
    ) -> None:
        """Best-effort cache write, on its OWN short-lived connection —
        never the connection ``session_overview()`` was called through.

        That connection may be read-only (``RecallDB.open_readonly``,
        resume's cold path opens index.db this way) or contending with an
        active build's write lock on index.db; this cache is a courtesy,
        never a dependency (same rule as ``flush_cwd_cache``'s docstring),
        so a bounded, short ``busy_timeout`` and a swallowed
        ``DatabaseError`` mean a busy or read-only index.db just skips
        the write and the next call recomputes uncached — never blocks or
        fails the caller.
        """
        try:
            conn = sqlite3.connect(str(self._path), timeout=0.5)
            try:
                conn.execute("PRAGMA busy_timeout=500")
                conn.executescript(_SHARD_OVERVIEW_CACHE_SCHEMA_SQL)
                conn.execute(
                    "INSERT OR REPLACE INTO shard_overview_cache "
                    "(generation_name, shard_name, schema_version, overview_json) "
                    "VALUES (?, ?, ?, ?)",
                    (
                        generation_name,
                        shard_name,
                        schema_version,
                        _serialize_shard_overview(overview),
                    ),
                )
                conn.commit()
            finally:
                conn.close()
        except sqlite3.DatabaseError:
            pass

    def session_activity(self) -> dict[str, tuple[int, str]]:
        """Return each session's newest activity without materializing chunks."""
        return {
            session_id: overview["activity"]
            for session_id, overview in self.session_overview().items()
        }

    def load_session_chunks(self, session_id: str) -> list[TranscriptChunk]:
        """Load conversation chunks for one session, oldest turn first."""
        return self.load_session_chunks_many([session_id], include_journal=False).get(
            session_id, []
        )

    def load_session_chunks_many(
        self,
        session_ids: list[str],
        include_journal: bool = True,
    ) -> dict[str, list[TranscriptChunk]]:
        """Load full chunks for a bounded set of sessions."""
        from synapt.recall.core import TranscriptChunk

        grouped: dict[str, list[TranscriptChunk]] = {sid: [] for sid in session_ids}
        if not session_ids:
            return grouped
        for offset in range(0, len(session_ids), 900):
            batch = session_ids[offset:offset + 900]
            placeholders = ",".join("?" for _ in batch)
            journal_clause = "" if include_journal else " AND turn_index >= 0"
            rows = self._conn.execute(
                "SELECT id, session_id, timestamp, turn_index, "
                "user_text, assistant_text, tools_used, files_touched, "
                "tool_content, date_text, transcript_path, byte_offset, byte_length, "
                "agent_id FROM chunks WHERE session_id IN (" + placeholders + ")"
                + journal_clause + " ORDER BY session_id, turn_index",
                batch,
            ).fetchall()
            for r in rows:
                grouped.setdefault(r["session_id"], []).append(
                    TranscriptChunk(
                        id=r["id"],
                        session_id=r["session_id"],
                        timestamp=r["timestamp"],
                        turn_index=r["turn_index"],
                        user_text=r["user_text"],
                        assistant_text=r["assistant_text"],
                        tools_used=(
                            json.loads(r["tools_used"]) if r["tools_used"] else []
                        ),
                        files_touched=(
                            json.loads(r["files_touched"])
                            if r["files_touched"] else []
                        ),
                        tool_content=r["tool_content"] or "",
                        date_text=r["date_text"] or "",
                        transcript_path=r["transcript_path"] or "",
                        byte_offset=(
                            r["byte_offset"] if r["byte_offset"] is not None else -1
                        ),
                        byte_length=(
                            r["byte_length"] if r["byte_length"] is not None else 0
                        ),
                        agent_id=r["agent_id"],
                    )
                )
        return grouped

    def load_session_listing(self, session_ids: list[str]) -> dict[str, list[dict]]:
        """Load only the fields needed to render session summaries."""
        grouped: dict[str, list[dict]] = {sid: [] for sid in session_ids}
        for offset in range(0, len(session_ids), 900):
            batch = session_ids[offset:offset + 900]
            if not batch:
                continue
            placeholders = ",".join("?" for _ in batch)
            rows = self._conn.execute(
                "SELECT id, session_id, turn_index, user_text, files_touched, "
                "transcript_path "
                "FROM chunks WHERE session_id IN (" + placeholders + ") "
                "ORDER BY session_id, turn_index",
                batch,
            ).fetchall()
            for row in rows:
                grouped.setdefault(row["session_id"], []).append({
                    "id": row["id"],
                    "turn_index": row["turn_index"],
                    "user_text": row["user_text"] or "",
                    "files_touched": (
                        json.loads(row["files_touched"])
                        if row["files_touched"] else []
                    ),
                    "transcript_path": row["transcript_path"] or "",
                })
        return grouped

    def chunk_count(self) -> int:
        """Number of chunks in the database."""
        row = self._conn.execute("SELECT COUNT(*) FROM chunks").fetchone()
        return row[0] if row else 0

    def has_chunks(self) -> bool:
        """True when the database holds at least one chunk (``chunk_count() > 0``).

        Kept beside ``chunk_count`` so a caller that holds either a monolithic or a sharded store can ask the
        same yes-or-no question; ``ShardedRecallDB.has_chunks`` answers it without listing the query tail.
        """
        return self.chunk_count() > 0

    def chunk_count_for_values(self, column: str, values: set[str]) -> int:
        """Count chunks matching a bounded set without materializing their text."""
        if column not in {"id", "session_id"}:
            raise ValueError(f"unsupported chunk count column: {column}")
        ordered = sorted(values)
        total = 0
        for offset in range(0, len(ordered), 900):
            batch = ordered[offset:offset + 900]
            placeholders = ",".join("?" for _ in batch)
            row = self._conn.execute(
                f"SELECT COUNT(*) FROM chunks WHERE {column} IN ({placeholders})",
                batch,
            ).fetchone()
            total += row[0] if row else 0
        return total

    def chunk_count_hidden_by(self, session_ids: set[str], chunk_ids: set[str]) -> int:
        """Count chunks whose session is in ``session_ids`` OR whose id is in ``chunk_ids``, each such chunk once.

        Counting the two sets separately and subtracting both from a total takes a chunk that is in both sets off
        twice; the intersection is counted here so the union is exact. Both sides are batched like
        ``chunk_count_for_values``.
        """
        by_session = self.chunk_count_for_values("session_id", session_ids)
        by_id = self.chunk_count_for_values("id", chunk_ids)
        if not by_session or not by_id:
            return by_session + by_id
        sessions = sorted(session_ids)
        ids = sorted(chunk_ids)
        both = 0
        for id_offset in range(0, len(ids), 450):
            id_batch = ids[id_offset:id_offset + 450]
            id_marks = ",".join("?" for _ in id_batch)
            for session_offset in range(0, len(sessions), 450):
                session_batch = sessions[session_offset:session_offset + 450]
                session_marks = ",".join("?" for _ in session_batch)
                row = self._conn.execute(
                    f"SELECT COUNT(*) FROM chunks WHERE id IN ({id_marks}) AND session_id IN ({session_marks})",
                    [*id_batch, *session_batch],
                ).fetchone()
                both += row[0] if row else 0
        return by_session + by_id - both

    # ------------------------------------------------------------------
    # Cross-session chunk links
    # ------------------------------------------------------------------

    def save_chunk_links(self, links: list[tuple[str, str, float]]) -> None:
        """Replace all cross-session links.

        Each tuple is (source_id, target_id, similarity) where IDs are
        globally unique chunk IDs (e.g. "s001c00:t5"), not rowids.
        """
        self._conn.execute("DELETE FROM chunk_links")
        self._conn.executemany(
            "INSERT INTO chunk_links (source_id, target_id, similarity) "
            "VALUES (?, ?, ?)",
            links,
        )
        self._conn.commit()

    def get_cross_links_batch(
        self, source_ids: list[str], limit_per: int = 3,
    ) -> dict[str, list[tuple[str, float]]]:
        """Get cross-session neighbors for multiple chunks at once.

        Returns {source_id: [(target_id, similarity), ...]}.
        """
        if not source_ids:
            return {}
        placeholders = ",".join("?" * len(source_ids))
        rows = self._conn.execute(
            f"SELECT source_id, target_id, similarity "
            f"FROM chunk_links WHERE source_id IN ({placeholders}) "
            f"ORDER BY source_id, similarity DESC",
            source_ids,
        ).fetchall()
        result: dict[str, list[tuple[str, float]]] = {}
        for src, tgt, sim in rows:
            bucket = result.setdefault(src, [])
            if len(bucket) < limit_per:
                bucket.append((tgt, sim))
        return result

    def has_chunk_links(self) -> bool:
        """True if cross-session links have been built."""
        row = self._conn.execute(
            "SELECT 1 FROM chunk_links LIMIT 1"
        ).fetchone()
        return row is not None

    def chunk_link_count(self) -> int:
        """Number of cross-session links."""
        row = self._conn.execute("SELECT COUNT(*) FROM chunk_links").fetchone()
        return row[0] if row else 0

    def chunk_session_map(self) -> dict[int, str]:
        """Return {rowid: session_id} for all chunks."""
        rows = self._conn.execute(
            "SELECT rowid, session_id FROM chunks"
        ).fetchall()
        return {r[0]: r[1] for r in rows}

    def chunk_refs_for_rowids(self, rowids: list[int]) -> dict[int, tuple[str, str]]:
        """``{rowid: (chunk_id, session_id)}`` for the given rowids only.

        A lookup that filters its FTS hits needs the id and session of those hits, not of every chunk.
        """
        refs: dict[int, tuple[str, str]] = {}
        wanted = list(dict.fromkeys(rowids))
        for offset in range(0, len(wanted), 900):
            batch = wanted[offset:offset + 900]
            placeholders = ",".join("?" for _ in batch)
            for row in self._conn.execute(
                "SELECT rowid, id, session_id FROM chunks WHERE rowid IN (" + placeholders + ")", batch,
            ).fetchall():
                refs[row[0]] = (row[1], row[2])
        return refs

    def chunk_id_map(self) -> dict[int, str]:
        """Return {rowid: chunk_id} for all chunks."""
        rows = self._conn.execute(
            "SELECT rowid, id FROM chunks"
        ).fetchall()
        return {r[0]: r[1] for r in rows}

    def sample_chunk_texts(self, limit: int = 100) -> list[str]:
        """Return a sample of chunk texts for content profile detection.

        Samples evenly across the dataset (not just the first N) to get
        a representative view of the content type. Concatenates user_text,
        assistant_text, and files_touched for a holistic signal.
        """
        total = self.chunk_count()
        step = max(1, total // limit)
        rows = self._conn.execute(
            "SELECT user_text, assistant_text, files_touched "
            "FROM chunks WHERE rowid % ? = 0 LIMIT ?",
            (step, limit),
        ).fetchall()
        return [
            f"{r[0] or ''} {r[1] or ''} {r[2] or ''}" for r in rows
        ]

    # -- FTS5 search -------------------------------------------------------

    def fts_search(
        self,
        query: str,
        limit: int = 100,
        any_word: bool = False,
    ) -> list[tuple[int, float]]:
        """Full-text search via FTS5 with BM25 scoring.

        Returns list of (rowid, score) tuples sorted by relevance
        (higher score = more relevant).  FTS5's ``bm25()`` returns
        negative values, so we negate them.

        Multi-term queries use AND first; if AND returns no results and
        the query has 2+ tokens, retries with OR so that chunks matching
        *any* term are surfaced rather than returning nothing.
        *any_word* asks with OR at once: for a caller that can show no row holding them all.
        """
        fts_query = _escape_fts_query(query, use_or=any_word)
        if not fts_query:
            return []

        rows = self._conn.execute(
            f"SELECT chunks_fts.rowid, "
            f"  -bm25(chunks_fts, {_FTS_WEIGHTS}) AS score "
            f"FROM chunks_fts "
            f"WHERE chunks_fts MATCH ? "
            f"ORDER BY score DESC "
            f"LIMIT ?",
            (fts_query, limit),
        ).fetchall()

        # OR-fallback: if AND returned nothing and query has multiple tokens
        if not rows and len(_any_word_tokens(query)) > 1:
            fts_or = _escape_fts_query(query, use_or=True)
            rows = self._conn.execute(
                f"SELECT chunks_fts.rowid, "
                f"  -bm25(chunks_fts, {_FTS_WEIGHTS}) AS score "
                f"FROM chunks_fts "
                f"WHERE chunks_fts MATCH ? "
                f"ORDER BY score DESC "
                f"LIMIT ?",
                (fts_or, limit),
            ).fetchall()

        return [(r[0], r[1]) for r in rows]

    def fts_search_raw(
        self,
        fts_query: str,
        limit: int = 100,
    ) -> list[tuple[int, float]]:
        """Execute a pre-built FTS5 query (no escaping/tokenization).

        Used for custom query syntax like entity-anchored OR queries.
        Returns list of (rowid, score) tuples sorted by relevance.
        """
        if not fts_query:
            return []
        rows = self._conn.execute(
            f"SELECT chunks_fts.rowid, "
            f"  -bm25(chunks_fts, {_FTS_WEIGHTS}) AS score "
            f"FROM chunks_fts "
            f"WHERE chunks_fts MATCH ? "
            f"ORDER BY score DESC "
            f"LIMIT ?",
            (fts_query, limit),
        ).fetchall()
        return [(r[0], r[1]) for r in rows]

    def fts_search_by_session(
        self,
        query: str,
        session_ids: list[str],
        limit: int = 100,
        any_word: bool = False,
    ) -> list[tuple[int, float]]:
        """FTS5 search restricted to specific sessions.

        Returns list of (rowid, score) tuples.
        *any_word* as in :meth:`fts_search`.
        """
        fts_query = _escape_fts_query(query, use_or=any_word)
        if not fts_query or not session_ids:
            return []

        placeholders = ",".join("?" for _ in session_ids)
        rows = self._conn.execute(
            f"SELECT chunks_fts.rowid, "
            f"  -bm25(chunks_fts, {_FTS_WEIGHTS}) AS score "
            f"FROM chunks_fts "
            f"JOIN chunks c ON c.rowid = chunks_fts.rowid "
            f"WHERE chunks_fts MATCH ? "
            f"  AND c.session_id IN ({placeholders}) "
            f"ORDER BY score DESC "
            f"LIMIT ?",
            (fts_query, *session_ids, limit),
        ).fetchall()

        # OR-fallback for session-scoped search
        if not rows and len(_any_word_tokens(query)) > 1:
            fts_or = _escape_fts_query(query, use_or=True)
            rows = self._conn.execute(
                f"SELECT chunks_fts.rowid, "
                f"  -bm25(chunks_fts, {_FTS_WEIGHTS}) AS score "
                f"FROM chunks_fts "
                f"JOIN chunks c ON c.rowid = chunks_fts.rowid "
                f"WHERE chunks_fts MATCH ? "
                f"  AND c.session_id IN ({placeholders}) "
                f"ORDER BY score DESC "
                f"LIMIT ?",
                (fts_or, *session_ids, limit),
            ).fetchall()
        return [(r[0], r[1]) for r in rows]

    # -- embeddings --------------------------------------------------------

    def get_embeddings(self, rowids: list[int]) -> dict[int, list[float]]:
        """Fetch embeddings for specific rowids.

        Returns {rowid: [float, ...]} for rows that have non-NULL embeddings.
        """
        if not rowids:
            return {}
        result: dict[int, list[float]] = {}
        # Batch in groups of 500 to avoid SQLite variable limit
        for i in range(0, len(rowids), 500):
            batch = rowids[i : i + 500]
            placeholders = ",".join("?" for _ in batch)
            rows = self._conn.execute(
                f"SELECT rowid, embedding FROM chunks "
                f"WHERE rowid IN ({placeholders}) AND embedding IS NOT NULL",
                batch,
            ).fetchall()
            for r in rows:
                try:
                    result[r[0]] = list(struct.unpack(_EMBEDDING_FMT, r[1]))
                except struct.error:
                    continue  # Skip corrupt/wrong-size BLOBs
        return result

    def save_embeddings(self, embeddings: dict[int, list[float]]) -> None:
        """Store embedding BLOBs for specific rowids."""
        cur = self._conn.cursor()
        for rowid, emb in embeddings.items():
            blob = pack_embedding(emb)
            cur.execute("UPDATE chunks SET embedding = ? WHERE rowid = ?", (blob, rowid))
        self._conn.commit()

    def embedded_rowids(self) -> set[int]:
        """Rowids that hold a full-width chunk embedding."""
        rows = self._conn.execute(
            "SELECT rowid FROM chunks WHERE length(embedding) = ?", (struct.calcsize(_EMBEDDING_FMT),)
        )
        return {r[0] for r in rows}

    def has_embeddings(self) -> bool:
        """Check if any chunk has an embedding stored."""
        row = self._conn.execute(
            "SELECT 1 FROM chunks WHERE embedding IS NOT NULL LIMIT 1"
        ).fetchone()
        return row is not None

    # -- the one-builder claim: several servers share one store, so only one may embed it --------------

    EMBED_CLAIM_KEY = "embedding_build_claim"

    def _read_embedding_claim(self, now: float, stale_after: float):
        raw = self.get_metadata(self.EMBED_CLAIM_KEY)
        if not raw:
            return None
        try:
            held = json.loads(raw)
            owner, stamp = str(held["owner"]), float(held["ts"])
        except (ValueError, KeyError, TypeError):
            return None  # an unreadable claim holds nobody
        if now - stamp >= stale_after:
            return None  # its owner stopped heartbeating: treated as gone
        place = self._process_place()
        if place is not None and held.get("host") == place and self._owner_process_is_gone(owner):
            return None  # a one-shot search that ended in the middle of its build, a server that was closed
        return owner, stamp

    @staticmethod
    def _process_place() -> str | None:
        """Where a process number means the same process: this computer and, on Linux, this process namespace.

        A sandboxed shell or a container can have the host's name and numbers of its own, so a build that runs
        outside looks gone from inside. None when Linux does not say: then nobody asks, and a claim waits its time.
        """
        if not sys.platform.startswith("linux"):
            return platform.node()
        try:
            return f"{platform.node()} {os.readlink('/proc/self/ns/pid')}"
        except OSError:
            return None

    @staticmethod
    def _owner_process_is_gone(owner: str) -> bool:
        """True when *owner* names a process ("<pid>:<index>") and this place has none of that number."""
        from synapt.recall.session_start import _pid_alive

        pid = owner.partition(":")[0]
        return pid.isdecimal() and not _pid_alive(int(pid))

    def _write_embedding_claim(self, owner: str, now: float) -> None:
        # The place, so that only where the process can be seen is it asked whether it is still there.
        self._conn.execute(
            "INSERT OR REPLACE INTO metadata (key, value) VALUES (?, ?)",
            (self.EMBED_CLAIM_KEY, json.dumps({"owner": owner, "ts": now, "host": self._process_place()})),
        )

    def claim_embedding_build(self, owner: str, stale_after: float, now: float | None = None) -> bool:
        """Take the store's single chunk-embedding build, atomically. False when a live owner holds it.

        BEGIN IMMEDIATE takes the write lock before the read, so two openers cannot both see "free".
        A claim whose owner has not heartbeated for ``stale_after`` seconds is free, and so is one whose process
        is no longer there, when it ran where this one can see it (the owner died).
        """
        import time as _time
        now = _time.time() if now is None else now
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            held = self._read_embedding_claim(now, stale_after)
            if held is not None and held[0] != owner:
                self._conn.rollback()
                return False
            self._write_embedding_claim(owner, now)
            self._conn.commit()
            return True
        except BaseException:
            self._conn.rollback()
            raise

    def heartbeat_embedding_build(self, owner: str, stale_after: float, now: float | None = None) -> bool:
        """Refresh the claim's stamp. False when the claim is no longer this owner's."""
        import time as _time
        now = _time.time() if now is None else now
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            held = self._read_embedding_claim(now, stale_after)
            if held is None or held[0] != owner:
                self._conn.rollback()
                return False
            self._write_embedding_claim(owner, now)
            self._conn.commit()
            return True
        except BaseException:
            self._conn.rollback()
            raise

    def release_embedding_build(self, owner: str) -> None:
        """Drop the claim if it is this owner's (never another owner's)."""
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            raw = self.get_metadata(self.EMBED_CLAIM_KEY)
            try:
                mine = bool(raw) and json.loads(raw).get("owner") == owner
            except (ValueError, AttributeError):
                mine = False
            if mine:
                self._conn.execute("DELETE FROM metadata WHERE key = ?", (self.EMBED_CLAIM_KEY,))
            self._conn.commit()
        except BaseException:
            self._conn.rollback()
            raise

    def embedding_build_claim(self, stale_after: float, now: float | None = None):
        """(owner, stamp) of the live claim, or None when no build holds the store."""
        import time as _time
        return self._read_embedding_claim(_time.time() if now is None else now, stale_after)

    def embedded_chunk_count(self) -> int:
        """How many chunks carry a stored embedding (read-only; stats and the build progress line)."""
        return self._conn.execute(
            "SELECT COUNT(*) FROM chunks WHERE embedding IS NOT NULL"
        ).fetchone()[0]

    def content_hash(self) -> str:
        """Compute a content hash directly from the DB.

        Streams rows in timestamp-descending order to match the ordering
        used by TranscriptIndex (sorted newest-first).  This ensures the
        hash is identical to the old _materialize_all_chunks() path.
        A store kept oldest first is read in rowid ranges instead, for the
        same digest (see ``_chunks_newest_first``).
        """
        try:
            return _chunk_content_digest(_chunks_newest_first(self._conn))
        except _ReadByQuery:
            pass
        # From nothing: whatever the ranges fed before a break is dropped with their hash object.
        return _chunk_content_digest(self._conn.execute(
            "SELECT id, user_text, assistant_text, tool_content "
            "FROM chunks ORDER BY timestamp DESC, rowid DESC"
        ))

    def get_all_embeddings(self) -> dict[int, list[float]]:
        """Load ALL chunk embeddings into memory for embedding-only search.

        Returns {rowid: [float, ...]} for every chunk with a stored embedding.
        For ~3500 chunks × 384 dims this is ~5MB — perfectly fine in memory.
        """
        result: dict[int, list[float]] = {}
        rows = self._conn.execute(
            "SELECT rowid, embedding FROM chunks WHERE embedding IS NOT NULL"
        ).fetchall()
        for r in rows:
            try:
                result[r[0]] = list(struct.unpack(_EMBEDDING_FMT, r[1]))
            except struct.error:
                continue
        return result

    def get_all_embeddings_numpy(self) -> "tuple[np.ndarray, list[int]]":
        """``(matrix, rowids)``: an ``(N, 384)`` float32 array of the chunk embeddings, and their chunk rowids.

        Much faster than :meth:`get_all_embeddings` on a large index: it makes no Python float objects.
        """
        return load_embedding_matrix([(self, None)])

    def embedding_row_count(self) -> int:
        return self._conn.execute("SELECT COUNT(*) FROM chunks WHERE embedding IS NOT NULL").fetchone()[0]

    def iter_embedding_rows(self):
        """Yield ``(rowid, session_id, blob)`` for each stored chunk embedding, one row at a time."""
        yield from self._conn.execute("SELECT rowid, session_id, embedding FROM chunks WHERE embedding IS NOT NULL")

    def get_chunk_id_rowid_map(self) -> dict[str, int]:
        """Return ``{chunk_id: rowid}`` for all chunks.

        Used by :class:`TranscriptIndex` to build the bidirectional mapping
        between in-memory chunk indices and SQLite rowids.
        """
        rows = self._conn.execute("SELECT id, rowid FROM chunks").fetchall()
        return {r[0]: r[1] for r in rows}

    # -- knowledge ---------------------------------------------------------

    def save_knowledge_nodes(self, nodes: list[dict]) -> None:
        """Bulk upsert knowledge nodes, each written in place.

        A node that is already stored keeps its row, and its vector while its text is the same. A new text
        empties the vector, so the old one never stands for it; the backfill makes the new one. (INSERT OR
        REPLACE made a new row each time: every vector was lost, and the delete it does fires no trigger,
        so the words of the old text stayed in the word index.)
        """
        # Python 3.11 keeps the file open after a refused write until its cursor is closed; Windows cannot delete it then.
        with contextlib.closing(self._conn.cursor()) as cur:
            for node in nodes:
                cur.execute(
                    "INSERT INTO knowledge "
                    "(id, content, category, confidence, source_sessions, "
                    " created_at, updated_at, status, superseded_by, "
                    " contradiction_note, tags, "
                    " valid_from, valid_until, version, lineage_id, "
                    " source_turns, source_offsets) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
                    "ON CONFLICT(id) DO UPDATE SET "
                    "embedding = CASE WHEN knowledge.content IS excluded.content THEN knowledge.embedding END, "
                    "content = excluded.content, category = excluded.category, "
                    "confidence = excluded.confidence, source_sessions = excluded.source_sessions, "
                    "created_at = excluded.created_at, updated_at = excluded.updated_at, "
                    "status = excluded.status, superseded_by = excluded.superseded_by, "
                    "contradiction_note = excluded.contradiction_note, tags = excluded.tags, "
                    "valid_from = excluded.valid_from, valid_until = excluded.valid_until, "
                    "version = excluded.version, lineage_id = excluded.lineage_id, "
                    "source_turns = excluded.source_turns, source_offsets = excluded.source_offsets",
                    (
                        node["id"],
                        node["content"],
                        node.get("category", ""),
                        node.get("confidence", 0.5),
                        json.dumps(node.get("source_sessions", [])),
                        node.get("created_at", ""),
                        node.get("updated_at", ""),
                        node.get("status", "active"),
                        node.get("superseded_by", ""),
                        node.get("contradiction_note", ""),
                        json.dumps(node.get("tags", [])),
                        node.get("valid_from"),
                        node.get("valid_until"),
                        node.get("version", 1),
                        node.get("lineage_id", ""),
                        json.dumps(node.get("source_turns", [])),
                        json.dumps(node.get("source_offsets", [])),
                    ),
                )
        self._conn.commit()

    @contextlib.contextmanager
    def write_lock(self):
        """Hold the store's write lock from the first read to the write, so what was read is still true when written."""
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            yield
            self._conn.commit()
        except BaseException:
            self._conn.rollback()
            raise

    def upsert_knowledge_node(self, node: dict) -> None:
        """Insert a single knowledge node, or update it in place."""
        self.save_knowledge_nodes([node])

    @staticmethod
    def _knowledge_dict_from_row(r) -> dict:
        """Convert a knowledge table row to a dict."""
        d = {
            "id": r["id"],
            "content": r["content"],
            "category": r["category"],
            "confidence": r["confidence"],
            "source_sessions": json.loads(r["source_sessions"]),
            "created_at": r["created_at"],
            "updated_at": r["updated_at"],
            "status": r["status"],
            "superseded_by": r["superseded_by"],
            "contradiction_note": r["contradiction_note"],
            "tags": json.loads(r["tags"]),
        }
        # Phase 8+ columns — graceful fallback for old DBs mid-migration
        for col, default in [
            ("valid_from", None), ("valid_until", None),
            ("version", 1), ("lineage_id", ""),
            # `revision` has no column: it is the dedup ordering key and dedup
            # runs over the JSONL. The fallback keeps a DB-derived dict the same
            # SHAPE as one read from the file, so a round-trip through the DB
            # cannot silently drop the key and re-tie the record at 0.
            ("revision", 0),
        ]:
            try:
                d[col] = r[col]
            except (IndexError, KeyError):
                d[col] = default
        # source_turns / source_offsets — added after Phase 8
        try:
            d["source_turns"] = json.loads(r["source_turns"])
        except (IndexError, KeyError):
            d["source_turns"] = []
        try:
            d["source_offsets"] = json.loads(r["source_offsets"])
        except (IndexError, KeyError):
            d["source_offsets"] = []
        return d

    def load_knowledge_nodes(self, status: str | None = None) -> list[dict]:
        """Load knowledge nodes, optionally filtered by status."""
        if status:
            rows = self._conn.execute(
                "SELECT * FROM knowledge WHERE status = ? ORDER BY confidence DESC",
                (status,),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM knowledge ORDER BY confidence DESC"
            ).fetchall()
        return [self._knowledge_dict_from_row(r) for r in rows]

    def load_knowledge_end_dates(self, statuses: tuple[str, ...]) -> list:
        """The valid_until of every knowledge node whose status is in ``statuses``;
        no other column is read, so a count can come before any node is loaded."""
        marks = ",".join("?" * len(statuses))
        rows = self._conn.execute(
            f"SELECT valid_until FROM knowledge WHERE status IN ({marks})", tuple(statuses),
        ).fetchall()
        return [r[0] for r in rows]

    def knowledge_fts_search(
        self,
        query: str,
        limit: int = 20,
        include_historical: bool = False,
        sentence_ends: bool = True,
    ) -> list[tuple[int, float]]:
        """Full-text search over knowledge nodes via FTS5.

        Returns list of (rowid, score) sorted by relevance.
        If include_historical is True, also returns contradicted/superseded nodes.
        While there is room, nodes that hold a word only at the end of a sentence come after the others;
        sentence_ends=False leaves them out.
        """
        fts_query = _escape_fts_query(query)
        if not fts_query:
            return []

        status_clause = "" if include_historical else "AND k.status = 'active' "
        sql = (
            f"SELECT knowledge_fts.rowid, "
            f"  -bm25(knowledge_fts, {_KNOWLEDGE_FTS_WEIGHTS}) AS score "
            f"FROM knowledge_fts "
            f"JOIN knowledge k ON k.rowid = knowledge_fts.rowid "
            f"WHERE knowledge_fts MATCH ? {status_clause}"
            f"ORDER BY score DESC "
            f"LIMIT ?"
        )
        rows = self._conn.execute(sql, (fts_query, limit)).fetchall()

        # OR-fallback: reuse same SQL with OR-joined query tokens
        if not rows and len(_any_word_tokens(query)) > 1:
            fts_or = _escape_fts_query(query, use_or=True)
            rows = self._conn.execute(sql, (fts_or, limit)).fetchall()

        hits = [(r[0], r[1]) for r in rows]
        if not sentence_ends:
            return hits
        more = _sentence_end_rows(lambda q, n: self._conn.execute(sql, (q, n)).fetchall(), query, limit - len(rows))
        return _placed_after(hits, [(r[0], r[1]) for r in more])

    def knowledge_lineage(self, lineage_id: str) -> list[dict]:
        """Load all knowledge nodes sharing a lineage, ordered by version."""
        if not lineage_id:
            return []
        rows = self._conn.execute(
            "SELECT * FROM knowledge WHERE lineage_id = ? ORDER BY version ASC",
            (lineage_id,),
        ).fetchall()
        return [self._knowledge_dict_from_row(r) for r in rows]

    # -- knowledge embeddings ----------------------------------------------

    def get_knowledge_embeddings(self) -> dict[int, list[float]]:
        """Load all knowledge node embeddings into memory.

        Returns {rowid: [float, ...]} for nodes with stored embeddings.
        """
        result: dict[int, list[float]] = {}
        rows = self._conn.execute(
            "SELECT rowid, embedding FROM knowledge "
            "WHERE embedding IS NOT NULL AND status = 'active'"
        ).fetchall()
        for r in rows:
            try:
                result[r[0]] = list(struct.unpack(_EMBEDDING_FMT, r[1]))
            except struct.error:
                continue
        return result

    def get_knowledge_embeddings_by_id(self) -> dict[str, list[float]]:
        """Load active knowledge node embeddings keyed by node ID.

        Returns {node_id: [float, ...]} for nodes with stored embeddings.
        """
        result: dict[str, list[float]] = {}
        rows = self._conn.execute(
            "SELECT id, embedding FROM knowledge "
            "WHERE embedding IS NOT NULL AND status = 'active'"
        ).fetchall()
        for r in rows:
            try:
                result[r[0]] = list(struct.unpack(_EMBEDDING_FMT, r[1]))
            except struct.error:
                continue
        return result

    def get_knowledge_embeddings_by_ids(
        self, node_ids: list[str]
    ) -> dict[str, list[float]]:
        """Load embeddings for the NAMED active knowledge nodes only.

        Same shape as get_knowledge_embeddings_by_id, but bounded by the
        requested ids: the co-retrieval detector asks for just its candidate
        pairs' nodes, not every active node's embedding, so the read scales
        with the candidate set rather than the store. Nodes without a stored
        embedding are absent from the result; the caller treats a missing id
        as an unmeasurable pair.
        """
        if not node_ids:
            return {}
        result: dict[str, list[float]] = {}
        ids = list(node_ids)
        for start in range(0, len(ids), _ID_LOOKUP_CHUNK):
            chunk = ids[start:start + _ID_LOOKUP_CHUNK]
            placeholders = ",".join("?" * len(chunk))
            rows = self._conn.execute(
                f"SELECT id, embedding FROM knowledge "
                f"WHERE embedding IS NOT NULL AND status = 'active' "
                f"AND id IN ({placeholders})",
                chunk,
            ).fetchall()
            for r in rows:
                try:
                    result[r[0]] = list(struct.unpack(_EMBEDDING_FMT, r[1]))
                except struct.error:
                    continue
        return result

    def save_knowledge_embeddings(
        self, embeddings: dict[int, list[float]], texts: dict[int, str] | None = None
    ) -> int:
        """Store embedding BLOBs for knowledge nodes by rowid. Returns how many were stored.

        ``texts`` names, by rowid, the whole stored text each vector was made from. A row that holds another
        text by now is left alone: a vector takes time to make, and the text can change meanwhile.
        """
        cur = self._conn.cursor()
        stored = 0
        for rowid, emb in embeddings.items():
            blob = pack_embedding(emb)
            if texts is None:
                cur.execute("UPDATE knowledge SET embedding = ? WHERE rowid = ?", (blob, rowid))
            else:
                cur.execute(
                    "UPDATE knowledge SET embedding = ? WHERE rowid = ? AND content IS ?",
                    (blob, rowid, texts[rowid]),
                )
            stored += cur.rowcount
        self._conn.commit()
        return stored

    def get_knowledge_rowids_without_embeddings(
        self, limit: int | None = None
    ) -> list[tuple[int, str]]:
        """Return (rowid, content) for active knowledge nodes missing embeddings.

        ``limit`` bounds this in SQL rather than in the caller, so a store with a
        long backlog is never fully materialised just to be sliced. ``ORDER BY
        rowid`` makes the bounded slice deterministic, which is what lets a
        caller that takes a fixed-size slice per invocation WALK the queue:
        filled rows leave it, so the next call starts where the last one
        stopped, instead of re-reading whichever rows the engine returns first.
        """
        sql = (
            "SELECT rowid, content FROM knowledge "
            "WHERE embedding IS NULL AND status = 'active' ORDER BY rowid"
        )
        params: tuple = ()
        if limit is not None:
            sql += " LIMIT ?"
            params = (limit,)
        rows = self._conn.execute(sql, params).fetchall()
        return [(r[0], r[1]) for r in rows]

    # -- pending contradictions --------------------------------------------

    def add_pending_contradiction(
        self,
        old_node_id: str | None,
        new_content: str,
        category: str = "",
        reason: str = "",
        source_sessions: list[str] | None = None,
        detected_by: str = "co-retrieval",
        claim_text: str | None = None,
        valid_from: str | None = None,
        valid_until: str | None = None,
        new_node_id: str | None = None,
    ) -> int:
        """Queue a potential contradiction for user review.

        For system-detected contradictions, *old_node_id* references the
        existing knowledge node.  For user-initiated (free-text) claims,
        *old_node_id* may be ``None`` and *claim_text* contains the
        user's description of the conflicting information.

        *valid_from*/*valid_until* carry the candidate's temporal bounds (if
        any) so they survive to the eventual replacement node when this
        contradiction is confirmed — otherwise they would be lost the moment
        the contradiction is queued.

        *new_node_id* (Fix B, internal design spec, section 10.3): set ONLY by the
        contest path, where the candidate is
        already a real, persisted (contested-status) node at queue time — resolution promotes
        this node rather than creating a new one from *new_content*. ``None`` for every other
        caller (co-retrieval, consolidation contradict, manual flag), where *new_content* is
        still text-only until confirm-time materializes it.

        Returns the ID of the new pending contradiction.
        """
        now = datetime.now(timezone.utc).isoformat()
        cur = self._conn.execute(
            "INSERT INTO pending_contradictions "
            "(old_node_id, new_content, category, reason, "
            " source_sessions, detected_at, detected_by, claim_text, "
            " valid_from, valid_until, new_node_id) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                old_node_id, new_content, category, reason,
                json.dumps(source_sessions or []), now, detected_by,
                claim_text, valid_from, valid_until, new_node_id,
            ),
        )
        self._conn.commit()
        return cur.lastrowid

    def list_pending_contradictions(self) -> list[dict]:
        """Return all pending contradictions awaiting user review."""
        rows = self._conn.execute(
            "SELECT * FROM pending_contradictions "
            "WHERE status = 'pending' ORDER BY detected_at DESC"
        ).fetchall()
        result = []
        for r in rows:
            keys = r.keys()
            result.append({
                "id": r["id"],
                "old_node_id": r["old_node_id"],
                "new_content": r["new_content"],
                "category": r["category"],
                "reason": r["reason"],
                "source_sessions": json.loads(r["source_sessions"]),
                "detected_at": r["detected_at"],
                "detected_by": r["detected_by"],
                "claim_text": r["claim_text"] if "claim_text" in keys else None,
                "valid_from": r["valid_from"] if "valid_from" in keys else None,
                "valid_until": r["valid_until"] if "valid_until" in keys else None,
                "new_node_id": r["new_node_id"] if "new_node_id" in keys else None,
            })
        return result

    def has_pending_contradiction_for(self, old_node_id: str) -> bool:
        """Check if a pending contradiction already exists for a node."""
        row = self._conn.execute(
            "SELECT 1 FROM pending_contradictions "
            "WHERE old_node_id = ? AND status = 'pending' LIMIT 1",
            (old_node_id,),
        ).fetchone()
        return row is not None

    def pending_contradiction_count(self) -> int:
        """Return count of pending contradictions (no deserialization)."""
        return self._conn.execute(
            "SELECT COUNT(*) FROM pending_contradictions WHERE status = 'pending'"
        ).fetchone()[0]

    def get_knowledge_node(self, node_id: str) -> dict | None:
        """Fetch a single knowledge node by ID. Returns None if not found."""
        row = self._conn.execute(
            "SELECT * FROM knowledge WHERE id = ?", (node_id,)
        ).fetchone()
        if row is None:
            return None
        return self._knowledge_dict_from_row(row)

    def get_knowledge_rowid(self, node_id: str) -> int | None:
        """Fetch the SQLite rowid for a knowledge node by ID."""
        row = self._conn.execute(
            "SELECT rowid FROM knowledge WHERE id = ?", (node_id,)
        ).fetchone()
        if row is None:
            return None
        return int(row[0])

    def resolve_contradiction(
        self, contradiction_id: int, status: str = "confirmed",
    ) -> bool:
        """Mark a pending contradiction as confirmed or dismissed.

        Returns True if a row was updated.
        """
        if status not in ("confirmed", "dismissed"):
            return False
        now = datetime.now(timezone.utc).isoformat()
        cur = self._conn.execute(
            "UPDATE pending_contradictions SET status = ?, resolved_at = ? "
            "WHERE id = ? AND status = 'pending'",
            (status, now, contradiction_id),
        )
        self._conn.commit()
        return cur.rowcount > 0

    def knowledge_by_rowid(self, rowids: list[int]) -> dict[int, dict]:
        """Fetch knowledge nodes by rowid. Returns {rowid: node_dict}."""
        if not rowids:
            return {}
        result: dict[int, dict] = {}
        for i in range(0, len(rowids), 500):
            batch = rowids[i : i + 500]
            placeholders = ",".join("?" for _ in batch)
            rows = self._conn.execute(
                f"SELECT rowid, * FROM knowledge WHERE rowid IN ({placeholders})",
                batch,
            ).fetchall()
            for r in rows:
                d = self._knowledge_dict_from_row(r)
                result[r["rowid"]] = d
        return result

    def knowledge_count(self) -> int:
        """Number of active knowledge nodes."""
        row = self._conn.execute(
            "SELECT COUNT(*) FROM knowledge WHERE status = 'active'"
        ).fetchone()
        return row[0] if row else 0

    # -- clusters ----------------------------------------------------------

    def save_clusters(
        self,
        clusters: list[dict],
        chunk_memberships: list[tuple[str, str, str]],
    ) -> dict:
        """Replace all clusters and memberships (full rebuild).

        Args:
            clusters: List of cluster dicts with keys: cluster_id, topic,
                cluster_type, session_ids, branch, date_start, date_end,
                chunk_count, status, created_at, updated_at.
            chunk_memberships: List of (cluster_id, chunk_id, added_at) tuples.

        Returns:
            A receipt dict with ``dangling_removed``: the count of
            ``cluster_chunks`` rows deleted because their ``cluster_id``
            matched no row in ``clusters`` at all, regardless of cluster_type
            -- a state that used to be permanently invisible to this
            method's own cleanup and would otherwise survive every future
            call unreported.
        """
        cur = self._conn.cursor()
        note(
            f"clusters: replacing the stored clusters with {len(clusters)} clusters "
            f"and {len(chunk_memberships)} memberships"
        )

        # A full rebuild re-derives clusters from the WHOLE known corpus
        # every time (recall#435's own "full-corpus, O(store size)" design)
        # with no notion of recluster_stale_chunks(merge_into_existing=True)'s
        # additive, run_id-tagged rows -- so the DELETE below, unqualified,
        # silently discarded every incremental maintenance batch's
        # provenance, and for a chunk the fresh self-batch grouping does not
        # place anywhere, its membership outright (measured against the live
        # production store and reproduced in
        # test_ordinary_second_build_does_not_silently_erase_a_same_session_incremental_merge).
        #
        # An earlier version of this fix re-anchored by matching the
        # preserved chunk_id against the fresh INSERT alone. That misses the
        # case that matters most on the live store: a chunk merge_into_
        # existing placed BECAUSE the self-batch grouping never would (that
        # IS what "stale" means for most of these chunks -- MIN_CLUSTER_SIZE
        # excludes a chunk with no peer). Such a chunk is placed by NEITHER
        # pass, so chunk_id-only re-anchoring silently does nothing and the
        # row is lost exactly as before (R2 probe A). The same version also
        # stamped a preserved run_id onto ANY fresh row sharing that chunk_id
        # -- including one the FRESH BUILD itself just wrote in an unrelated
        # cluster -- corrupting run_id's contract that a bad run can be
        # undone by exactly its own rows (R2 probe B: revert-by-run_id would
        # then delete the build's own membership).
        #
        # Fixed shape: snapshot each preserved row's OLD cluster_id and
        # added_at too, plus every OTHER member (preserved or not) that OLD
        # cluster had. After the fresh insert: a chunk the fresh pass placed
        # is left alone, full stop -- its row is the BUILD's, not the
        # merge's, and nothing is stamped onto it (probe B). A chunk the
        # fresh pass did NOT place is re-inserted under its OWN preserved
        # (chunk_id, added_at, run_id), into whichever fresh cluster now
        # holds the LARGEST share of its old cluster's other members --
        # never the old cluster_id itself, which a merge's changed true
        # membership means essentially never survives a rebuild unchanged
        # (see clustering._cluster_id: a deterministic sha1 of sorted
        # founding chunk_ids, computed once and never recomputed by
        # merge_chunks_into_cluster). If none of the old cluster's other
        # members were placed anywhere either (the whole grouping
        # dissolved), the chunk is left stale -- it re-enters
        # stale_transcript_chunk_ids and is caught by the ordinary
        # maintenance pass next time, same as any other stale chunk.
        #
        # A second, distinct case: a preserved row whose old cluster_id
        # matches NO cluster at all, even before this call started (not "the
        # grouping dissolved during this rebuild" -- "this reference was
        # already broken"). That is never a real grouping to vote among, so
        # it is dissolved unconditionally rather than searched for siblings.
        # The row itself is removed by the widened DELETE below in the same
        # statement as an ordinary topic-cluster wipe, and the count is
        # returned so a corrupted store cleaning up is visible, not silent.
        preserved_rows = cur.execute(
            "SELECT cluster_id, chunk_id, added_at, run_id FROM cluster_chunks "
            "WHERE run_id IS NOT NULL"
        ).fetchall()
        old_cluster_ids = sorted({r[0] for r in preserved_rows})
        old_cluster_members: dict[str, set[str]] = {}
        # A preserved row's old_cluster_id may already be absent from
        # clusters BEFORE this call does anything -- a row this permissive
        # about its own cluster_id (merge_chunks_into_cluster used to write
        # one with no existence check at all) can outlive the cluster it
        # names if something else removes that cluster without also
        # touching cluster_chunks. Snapshotting which old_cluster_ids are
        # actually live right now, before any delete, is what lets the
        # reinsertion loop below tell "this cluster is dissolving as PART OF
        # this rebuild" (real siblings, worth voting among) apart from "this
        # cluster was already gone before this call started" (nothing to
        # vote among -- the row is corrupted state, not a live grouping,
        # and must dissolve rather than be treated as having siblings).
        existing_old_cluster_ids: set[str] = set()
        if old_cluster_ids:
            qmarks = ",".join("?" * len(old_cluster_ids))
            for cid, chunk_id in cur.execute(
                f"SELECT cluster_id, chunk_id FROM cluster_chunks "
                f"WHERE cluster_id IN ({qmarks})", old_cluster_ids,
            ).fetchall():
                old_cluster_members.setdefault(cid, set()).add(chunk_id)
            existing_old_cluster_ids = {
                r[0] for r in cur.execute(
                    f"SELECT cluster_id FROM clusters WHERE cluster_id IN ({qmarks})",
                    old_cluster_ids,
                ).fetchall()
            }

        # Count dangling rows (referencing no cluster at all, regardless of
        # cluster_type) before removing them -- the receipt line below is
        # the only record that this ever happens, so a corrupted store
        # cleaning up silently would look identical to one that was never
        # corrupted.
        dangling_removed = cur.execute(
            "SELECT COUNT(*) FROM cluster_chunks WHERE cluster_id NOT IN "
            "(SELECT cluster_id FROM clusters)"
        ).fetchone()[0]

        # Clear topic-derived cluster data (preserve access-promoted
        # singletons), AND any row whose cluster_id matches no cluster at
        # all -- a dangling reference is not a topic-cluster membership, so
        # the topic-only scope above never saw it and never will on any
        # LATER call either (this same query, re-run next time, still
        # excludes a cluster_id that stays absent forever). Stale means
        # stale: the chunk re-enters stale_transcript_chunk_ids exactly as
        # if its membership had simply never been written.
        cur.execute(
            "DELETE FROM cluster_chunks WHERE cluster_id IN "
            "(SELECT cluster_id FROM clusters WHERE cluster_type = 'topic') "
            "OR cluster_id NOT IN (SELECT cluster_id FROM clusters)"
        )
        # Preserve LLM-generated summaries — they're expensive to regenerate
        # and remain valid when cluster_id is unchanged (deterministic ID).
        # Orphaned LLM summaries (cluster ID changed due to membership shift)
        # are cleaned up after new clusters are inserted (see below).
        cur.execute(
            "DELETE FROM cluster_summaries WHERE cluster_id IN "
            "(SELECT cluster_id FROM clusters WHERE cluster_type = 'topic') "
            "AND method != 'llm'"
        )
        cur.execute(
            "DELETE FROM cluster_token_signatures WHERE cluster_id IN "
            "(SELECT cluster_id FROM clusters WHERE cluster_type = 'topic')"
        )
        # Disable FTS trigger during bulk delete, then rebuild
        cur.execute("DROP TRIGGER IF EXISTS clusters_ad")
        cur.execute(
            "DELETE FROM clusters WHERE cluster_type = 'topic'"
        )
        # Wipe FTS for deleted clusters; will rebuild from all clusters at end
        cur.execute("INSERT INTO clusters_fts(clusters_fts) VALUES ('delete-all')")
        # Restore the delete trigger
        cur.execute(
            "CREATE TRIGGER IF NOT EXISTS clusters_ad AFTER DELETE ON clusters BEGIN "
            "  INSERT INTO clusters_fts(clusters_fts, rowid, topic, search_text) "
            "  VALUES ('delete', old.id, old.topic, old.search_text); "
            "END;"
        )

        rows_log = ProgressLog("clusters: save rows", len(clusters), "clusters")
        for position, c in enumerate(clusters, 1):
            rows_log.tick(position)
            cur.execute(
                "INSERT INTO clusters "
                "(cluster_id, topic, search_text, cluster_type, session_ids, branch, "
                " date_start, date_end, chunk_count, status, tags, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    c["cluster_id"],
                    c["topic"],
                    c.get("search_text", ""),
                    c.get("cluster_type", "topic"),
                    json.dumps(c.get("session_ids", [])),
                    c.get("branch"),
                    c.get("date_start"),
                    c.get("date_end"),
                    c.get("chunk_count", 0),
                    c.get("status", "active"),
                    json.dumps(c.get("tags", [])),
                    c["created_at"],
                    c["updated_at"],
                ),
            )

        rows_log.done()

        members_log = ProgressLog("clusters: save memberships", len(chunk_memberships), "memberships")
        for position, (cluster_id, chunk_id, added_at) in enumerate(chunk_memberships, 1):
            members_log.tick(position)
            cur.execute(
                "INSERT OR IGNORE INTO cluster_chunks "
                "(cluster_id, chunk_id, added_at) VALUES (?, ?, ?)",
                (cluster_id, chunk_id, added_at),
            )
        members_log.done()

        # Re-home preserved rows the fresh pass did NOT place (see the
        # snapshot comment above). fresh_location is built from
        # chunk_memberships directly -- the exact set just inserted above,
        # never re-queried, so it cannot see a chunk that landed in the
        # fresh set for some OTHER unrelated reason after this point.
        fresh_location: dict[str, str] = {
            chunk_id: cluster_id for cluster_id, chunk_id, _added_at in chunk_memberships
        }
        reinserted_clusters: set[str] = set()
        rehome_log = ProgressLog("clusters: re-home preserved rows", len(preserved_rows), "rows")
        for position, (old_cluster_id, chunk_id, added_at, run_id) in enumerate(preserved_rows, 1):
            rehome_log.tick(position)
            if chunk_id in fresh_location:
                # Placed by the fresh pass: that row is the BUILD's, not the
                # merge's. Leave it exactly as inserted -- run_id stays NULL.
                continue
            if old_cluster_id not in existing_old_cluster_ids:
                # This row's cluster was already gone before this call
                # started -- not a real grouping that dissolved just now,
                # so there is nothing to vote among. The DELETE above already
                # removed the row itself; dissolve it outright rather than
                # searching old_cluster_members for "siblings" that share
                # nothing but a dead cluster_id.
                continue
            # Not placed: home it with whichever fresh cluster now holds the
            # LARGEST share of its old cluster's OTHER members (siblings
            # that a merge or the original self-batch pass put beside it).
            votes: dict[str, int] = {}
            for sibling in old_cluster_members.get(old_cluster_id, ()):
                target = fresh_location.get(sibling)
                if target is not None:
                    votes[target] = votes.get(target, 0) + 1
            if not votes:
                # The old cluster fully dissolved: nothing to home this
                # chunk against. Leave it stale for the ordinary maintenance
                # pass to re-home from scratch next time.
                continue
            target_cluster_id = max(votes, key=lambda cid: (votes[cid], cid))
            cur.execute(
                "INSERT OR IGNORE INTO cluster_chunks "
                "(cluster_id, chunk_id, added_at, run_id) VALUES (?, ?, ?, ?)",
                (target_cluster_id, chunk_id, added_at, run_id),
            )
            reinserted_clusters.add(target_cluster_id)

        rehome_log.done()

        recount_log = ProgressLog("clusters: recount re-homed clusters", len(reinserted_clusters), "clusters")
        for position, cluster_id in enumerate(reinserted_clusters, 1):
            recount_log.tick(position)
            cur.execute(
                "UPDATE clusters SET chunk_count = "
                "(SELECT COUNT(*) FROM cluster_chunks WHERE cluster_chunks.cluster_id = clusters.cluster_id) "
                "WHERE cluster_id = ?",
                (cluster_id,),
            )

        recount_log.done()

        signatures_log = ProgressLog("clusters: save signatures", len(clusters), "clusters")
        for position, c in enumerate(clusters, 1):
            signatures_log.tick(position)
            sig = c.get("signature_tokens")
            if sig is not None:
                cur.execute(
                    "INSERT OR REPLACE INTO cluster_token_signatures "
                    "(cluster_id, tokens, updated_at) VALUES (?, ?, ?)",
                    (c["cluster_id"], json.dumps(sig), c["updated_at"]),
                )
        signatures_log.done()

        # Keep orphaned LLM summaries temporarily — they carry content_hash
        # values that upgrade_large_cluster_summaries() can match against
        # to avoid regenerating identical summaries. Orphans without
        # a content_hash (legacy summaries) are cleaned up immediately.
        with phase("clusters: drop orphan summaries"):
            cur.execute(
                "DELETE FROM cluster_summaries "
                "WHERE method = 'llm' "
                "AND content_hash IS NULL "
                "AND cluster_id NOT IN (SELECT cluster_id FROM clusters)"
            )

        # Rebuild FTS from all clusters (topic + preserved access singletons). One statement over every cluster:
        # it cannot tick, so it is bracketed instead.
        with phase("clusters: FTS rebuild"):
            cur.execute("INSERT INTO clusters_fts(clusters_fts) VALUES ('rebuild')")
            self._conn.commit()
        return {"dangling_removed": dangling_removed}

    def append_clusters(
        self,
        clusters: list[dict],
        chunk_memberships: list[tuple[str, str, str]],
    ) -> None:
        """Insert NEW clusters/memberships without touching existing ones.

        recall#435 follow-on (the recluster maintenance op): ``save_clusters``
        above is a full-corpus REPLACE -- it deletes every ``cluster_type =
        'topic'`` row before inserting, which is correct for a full build but
        would erase every already-clustered chunk if used to add a small
        incremental batch of newly-stale chunks. This is the additive
        counterpart: plain inserts, ``OR IGNORE`` so a rerun over the same
        (already-applied) batch is a no-op rather than a duplicate-key error.
        """
        cur = self._conn.cursor()
        for c in clusters:
            cur.execute(
                "INSERT OR IGNORE INTO clusters "
                "(cluster_id, topic, search_text, cluster_type, session_ids, branch, "
                " date_start, date_end, chunk_count, status, tags, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    c["cluster_id"],
                    c["topic"],
                    c.get("search_text", ""),
                    c.get("cluster_type", "topic"),
                    json.dumps(c.get("session_ids", [])),
                    c.get("branch"),
                    c.get("date_start"),
                    c.get("date_end"),
                    c.get("chunk_count", 0),
                    c.get("status", "active"),
                    json.dumps(c.get("tags", [])),
                    c["created_at"],
                    c["updated_at"],
                ),
            )
        for cluster_id, chunk_id, added_at in chunk_memberships:
            cur.execute(
                "INSERT OR IGNORE INTO cluster_chunks "
                "(cluster_id, chunk_id, added_at) VALUES (?, ?, ?)",
                (cluster_id, chunk_id, added_at),
            )
        for c in clusters:
            sig = c.get("signature_tokens")
            if sig is not None:
                cur.execute(
                    "INSERT OR REPLACE INTO cluster_token_signatures "
                    "(cluster_id, tokens, updated_at) VALUES (?, ?, ?)",
                    (c["cluster_id"], json.dumps(sig), c["updated_at"]),
                )
        cur.execute("INSERT INTO clusters_fts(clusters_fts) VALUES ('rebuild')")
        self._conn.commit()

    def mark_recluster_attempted(self, chunk_ids: list[str], run_id: str) -> None:
        """Record that a recluster run tried these chunk ids.

        ``INSERT OR REPLACE`` -- a chunk attempted again on a later run just
        updates its timestamp/run_id, it does not accumulate history rows.
        """
        if not chunk_ids:
            return
        now = datetime.now(timezone.utc).isoformat()
        cur = self._conn.cursor()
        cur.executemany(
            "INSERT OR REPLACE INTO recluster_attempts (chunk_id, attempted_at, run_id) "
            "VALUES (?, ?, ?)",
            [(cid, now, run_id) for cid in chunk_ids],
        )
        self._conn.commit()

    def get_recluster_attempted_ids(self) -> set[str]:
        """Chunk ids a recluster run has already tried and failed on."""
        return {
            row[0]
            for row in self._conn.execute("SELECT chunk_id FROM recluster_attempts").fetchall()
        }

    def save_cluster_token_signature(
        self, cluster_id: str, tokens: list[str], updated_at: str,
    ) -> None:
        """Persist a cluster's bounded token signature, replacing any prior
        one -- a cluster's membership changing invalidates its old signature
        outright, there is no incremental patch that stays correct."""
        self._conn.execute(
            "INSERT OR REPLACE INTO cluster_token_signatures "
            "(cluster_id, tokens, updated_at) VALUES (?, ?, ?)",
            (cluster_id, json.dumps(tokens), updated_at),
        )
        self._conn.commit()

    def load_cluster_token_signatures(self) -> dict[str, set[str]]:
        """Every persisted cluster signature, keyed by ``cluster_id``.

        Cheap by construction: each signature is capped at a small fixed
        token count (see ``clustering.TOP_SIGNATURE_TOKENS``), so this is
        cluster-count * a constant, never chunk-count or corpus size.
        """
        return {
            row[0]: set(json.loads(row[1]))
            for row in self._conn.execute(
                "SELECT cluster_id, tokens FROM cluster_token_signatures"
            ).fetchall()
        }

    def cluster_ids_with_signature_oldest_first(self) -> list[str]:
        """Every cluster_id with a row in ``cluster_token_signatures``,
        oldest ``updated_at`` first -- selection order for
        ``clustering.redrive_cluster_signatures``'s bounded batches, so a
        drain across repeated calls makes forward progress rather than
        re-checking the same freshly-redriven clusters first."""
        return [
            row[0]
            for row in self._conn.execute(
                "SELECT cluster_id FROM cluster_token_signatures "
                "ORDER BY updated_at ASC"
            ).fetchall()
        ]

    def active_topic_clusters_missing_signature(self) -> list[str]:
        """Active topic cluster ids with no row in ``cluster_token_signatures``
        yet -- the backfill queue for clusters that predate this table."""
        return [
            row[0]
            for row in self._conn.execute(
                "SELECT cl.cluster_id FROM clusters cl "
                "LEFT JOIN cluster_token_signatures sig "
                "  ON sig.cluster_id = cl.cluster_id "
                "WHERE cl.cluster_type = 'topic' AND cl.status = 'active' "
                "  AND sig.cluster_id IS NULL"
            ).fetchall()
        ]

    def load_cluster_member_chunk_ids(self, cluster_ids: list[str]) -> dict[str, list[str]]:
        """Member chunk ids for each of the given clusters, keyed by
        ``cluster_id``, EARLIEST membership first. Bounded by the caller's
        own cluster batch, not the corpus -- used to compute a signature
        from ACTUAL current members, and (ordering now load-bearing there)
        by ``recluster_stale_chunks``'s reference-core check to identify
        the founding member when no number is cited by a majority.

        Ordered by ``added_at, chunk_id``, not ``added_at`` alone: on the
        real store, 104,992 of 121,688 cluster_chunks rows -- most of the
        corpus -- share a single ``added_at`` value from the first build,
        so ``added_at`` alone leaves "earliest member" a tie SQLite breaks
        however its query plan happens to return rows for that tie, not a
        stable rule. ``chunk_id`` as a secondary key makes the order a
        deterministic total order regardless of how many rows tie on
        ``added_at``."""
        if not cluster_ids:
            return {}
        placeholders = ",".join("?" * len(cluster_ids))
        result: dict[str, list[str]] = {cid: [] for cid in cluster_ids}
        for cluster_id, chunk_id in self._conn.execute(
            f"SELECT cluster_id, chunk_id FROM cluster_chunks "
            f"WHERE cluster_id IN ({placeholders}) ORDER BY added_at, chunk_id",
            cluster_ids,
        ).fetchall():
            result[cluster_id].append(chunk_id)
        return result

    def load_cluster_topics(self, cluster_ids: list[str]) -> dict[str, str]:
        """Topic label for each of the given clusters, keyed by
        ``cluster_id``. Bounded by the caller's own set -- used to label a
        merge sample for hand-reading without a caller having to query
        ``clusters`` directly."""
        if not cluster_ids:
            return {}
        placeholders = ",".join("?" * len(cluster_ids))
        return dict(
            self._conn.execute(
                f"SELECT cluster_id, topic FROM clusters WHERE cluster_id IN ({placeholders})",
                cluster_ids,
            ).fetchall()
        )

    def merge_chunks_into_cluster(
        self,
        cluster_id: str,
        chunk_ids: list[str],
        appended_text: str,
        added_at: str,
        run_id: str | None = None,
    ) -> None:
        """Add chunk(s) to an EXISTING cluster without changing its identity.

        Unlike ``append_clusters`` (new clusters formed from a self-batch),
        this grows a cluster that already exists and may already be
        referenced by its ``cluster_id`` elsewhere -- so the id, unlike a
        full rebuild's, does not get recomputed from the new membership set.
        ``chunk_count`` is recomputed from ``cluster_chunks`` itself rather
        than incremented, so a rerun over an already-merged chunk (``INSERT
        OR IGNORE``) cannot inflate the count.

        ``run_id``, if given, is stamped on every membership row this call
        writes (see ``cluster_chunks``'s schema comment) so a bad run can be
        undone by exactly its own rows, not by a shared ``added_at``
        timestamp -- which a live-store incident had to fall back to
        because this column did not exist yet, and a shared timestamp is
        only unambiguous by accident of one write call producing one clock
        reading for every row.

        Also deletes any persisted token signature for this cluster: a
        signature is a snapshot of a specific membership set, and this call
        just changed that set, so the old signature is now describing
        members the cluster no longer has in the shape it was signed. The
        delete re-enters the cluster into the backfill queue (a cluster with
        no signature row) rather than leaving a stale one silently drifting.

        Refuses (raises ``ValueError``) if ``cluster_id`` is not currently in
        ``clusters``. This call used to write the membership row regardless
        -- correct as long as the caller's lookup of ``cluster_id`` was still
        true at write time, but nothing enforced that, and a full rebuild
        (``save_clusters``) removing the cluster between the caller's lookup
        and this write left a run_id-tagged row permanently pointing at
        nothing: invisible to every future rebuild's own cleanup, since that
        cleanup can only ever see cluster_ids clusters still has. The caller
        must re-resolve a live cluster_id (or accept the chunk as unclustered
        for now) rather than have this method write a reference it cannot
        stand behind.
        """
        if not chunk_ids:
            return
        cur = self._conn.cursor()
        exists = cur.execute(
            "SELECT 1 FROM clusters WHERE cluster_id = ?", (cluster_id,)
        ).fetchone()
        if exists is None:
            raise ShownValueError(
                f"merge_chunks_into_cluster refused: cluster_id {cluster_id!r} "
                "is not in clusters. It may have been removed by a concurrent "
                "full rebuild between the caller's lookup and this call; "
                "re-resolve a live cluster_id rather than writing a reference "
                "this call cannot stand behind."
            )
        cur.executemany(
            "INSERT OR IGNORE INTO cluster_chunks (cluster_id, chunk_id, added_at, run_id) "
            "VALUES (?, ?, ?, ?)",
            [(cluster_id, cid, added_at, run_id) for cid in chunk_ids],
        )
        cur.execute(
            "UPDATE clusters SET "
            "  chunk_count = (SELECT COUNT(*) FROM cluster_chunks "
            "                 WHERE cluster_chunks.cluster_id = clusters.cluster_id), "
            "  search_text = substr(search_text || ' ' || ?, 1, 4000), "
            "  updated_at = ? "
            "WHERE cluster_id = ?",
            (appended_text, added_at, cluster_id),
        )
        cur.execute(
            "DELETE FROM cluster_token_signatures WHERE cluster_id = ?", (cluster_id,),
        )
        self._conn.commit()

    def load_clusters(self, status: str = "active") -> list[dict]:
        """Load clusters filtered by status."""
        rows = self._conn.execute(
            "SELECT * FROM clusters WHERE status = ? ORDER BY date_end DESC",
            (status,),
        ).fetchall()
        return [
            {
                "id": r["id"],
                "cluster_id": r["cluster_id"],
                "topic": r["topic"],
                "cluster_type": r["cluster_type"],
                "session_ids": json.loads(r["session_ids"]),
                "branch": r["branch"],
                "date_start": r["date_start"],
                "date_end": r["date_end"],
                "chunk_count": r["chunk_count"],
                "status": r["status"],
                "tags": json.loads(r["tags"]) if r["tags"] else [],
                "created_at": r["created_at"],
                "updated_at": r["updated_at"],
            }
            for r in rows
        ]

    def get_cluster_chunks(self, cluster_id: str) -> list[str]:
        """Return chunk IDs belonging to a cluster."""
        rows = self._conn.execute(
            "SELECT chunk_id FROM cluster_chunks WHERE cluster_id = ? "
            "ORDER BY added_at",
            (cluster_id,),
        ).fetchall()
        return [r["chunk_id"] for r in rows]

    def get_cluster_chunk_texts(self, cluster_id: str) -> list[dict]:
        """Return text content for all chunks in a cluster.

        Joins cluster_chunks with chunks to get the actual text.
        Ordered chronologically for coherent summary generation.
        """
        rows = self._conn.execute(
            "SELECT c.user_text, c.assistant_text, c.tools_used, c.files_touched "
            "FROM cluster_chunks cc "
            "JOIN chunks c ON cc.chunk_id = c.id "
            "WHERE cc.cluster_id = ? "
            "ORDER BY c.timestamp",
            (cluster_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    def get_chunk_cluster_map(self) -> dict[str, str]:
        """Return {chunk_id: cluster_id} for all clustered chunks."""
        rows = self._conn.execute(
            "SELECT chunk_id, cluster_id FROM cluster_chunks"
        ).fetchall()
        return {r[0]: r[1] for r in rows}

    def get_chunk_cluster_id(self, chunk_id: str) -> str | None:
        """Find the cluster a chunk belongs to, if any."""
        row = self._conn.execute(
            "SELECT cluster_id FROM cluster_chunks WHERE chunk_id = ? LIMIT 1",
            (chunk_id,),
        ).fetchone()
        return row["cluster_id"] if row else None

    def get_cluster_summary(self, cluster_id: str) -> dict | None:
        """Get the summary for a cluster, if it exists."""
        row = self._conn.execute(
            "SELECT * FROM cluster_summaries WHERE cluster_id = ?",
            (cluster_id,),
        ).fetchone()
        if row is None:
            return None
        return {
            "cluster_id": row["cluster_id"],
            "summary": row["summary"],
            "method": row["method"],
            "token_count": row["token_count"],
            "created_at": row["created_at"],
            "stale": bool(row["stale"]),
        }

    def save_cluster_summary(
        self,
        cluster_id: str,
        summary: str,
        method: str = "concat",
        content_hash: str | None = None,
    ) -> None:
        """Upsert a cluster summary."""
        from datetime import datetime, timezone

        token_count = len(summary) // 4
        now = datetime.now(timezone.utc).isoformat()
        self._conn.execute(
            "INSERT OR REPLACE INTO cluster_summaries "
            "(cluster_id, summary, method, token_count, content_hash, "
            " created_at, stale) "
            "VALUES (?, ?, ?, ?, ?, ?, 0)",
            (cluster_id, summary, method, token_count, content_hash, now),
        )
        self._conn.commit()

    def find_summary_by_content_hash(
        self, content_hash: str,
    ) -> str | None:
        """Find an existing LLM summary whose content hash matches.

        Used to reuse expensive LLM summaries when a cluster's ID changes
        (membership shift) but the actual chunk content is unchanged.
        """
        row = self._conn.execute(
            "SELECT summary FROM cluster_summaries "
            "WHERE content_hash = ? AND method = 'llm' "
            "LIMIT 1",
            (content_hash,),
        ).fetchone()
        return row["summary"] if row else None

    def get_cluster(self, cluster_id: str) -> dict | None:
        """Load a single cluster by ID."""
        row = self._conn.execute(
            "SELECT * FROM clusters WHERE cluster_id = ?",
            (cluster_id,),
        ).fetchone()
        if row is None:
            return None
        return {
            "id": row["id"],
            "cluster_id": row["cluster_id"],
            "topic": row["topic"],
            "cluster_type": row["cluster_type"],
            "session_ids": json.loads(row["session_ids"]),
            "branch": row["branch"],
            "date_start": row["date_start"],
            "date_end": row["date_end"],
            "chunk_count": row["chunk_count"],
            "status": row["status"],
            "durability": row["durability"] if "durability" in row.keys() else "",
            "tags": json.loads(row["tags"]) if row["tags"] else [],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def classify_all_clusters(self) -> int:
        """Classify durability for all clusters that haven't been classified yet.

        Returns the number of clusters updated.
        """
        from synapt.recall.hybrid import classify_cluster_durability

        rows = self._conn.execute(
            "SELECT cluster_id, topic FROM clusters WHERE durability = ''"
        ).fetchall()
        if not rows:
            return 0

        updated = 0
        for row in rows:
            cluster_id = row["cluster_id"]
            topic = row["topic"]
            # Get summary if available
            summary_row = self._conn.execute(
                "SELECT summary FROM cluster_summaries WHERE cluster_id = ?",
                (cluster_id,),
            ).fetchone()
            summary = summary_row["summary"] if summary_row else ""

            durability = classify_cluster_durability(topic, summary)
            self._conn.execute(
                "UPDATE clusters SET durability = ? WHERE cluster_id = ?",
                (durability, cluster_id),
            )
            updated += 1

        self._conn.commit()
        return updated

    def cluster_count(self, cluster_type: str | None = None) -> int:
        """Number of active clusters, optionally filtered by type."""
        if cluster_type:
            row = self._conn.execute(
                "SELECT COUNT(*) FROM clusters "
                "WHERE status = 'active' AND cluster_type = ?",
                (cluster_type,),
            ).fetchone()
        else:
            row = self._conn.execute(
                "SELECT COUNT(*) FROM clusters WHERE status = 'active'"
            ).fetchone()
        return row[0] if row else 0

    def load_timeline_clusters(
        self,
        after: str | None = None,
        before: str | None = None,
        branch: str | None = None,
    ) -> list[dict]:
        """Load timeline clusters with optional date/branch filters.

        Args:
            after: Only arcs ending after this date (ISO 8601).
            before: Only arcs starting before this date (ISO 8601).
            branch: Filter to arcs on this branch.
        """
        query = (
            "SELECT * FROM clusters "
            "WHERE cluster_type = 'timeline' AND status = 'active'"
        )
        params: list[str] = []
        if after:
            query += " AND date_end >= ?"
            params.append(after)
        if before:
            query += " AND date_start <= ?"
            params.append(before)
        if branch:
            query += " AND branch = ?"
            params.append(branch)
        query += " ORDER BY date_start"

        rows = self._conn.execute(query, params).fetchall()
        return [
            {
                "cluster_id": r["cluster_id"],
                "topic": r["topic"],
                "cluster_type": r["cluster_type"],
                "session_ids": json.loads(r["session_ids"]),
                "branch": r["branch"],
                "date_start": r["date_start"],
                "date_end": r["date_end"],
                "chunk_count": r["chunk_count"],
                "tags": json.loads(r["tags"]) if r["tags"] else [],
                "search_text": r["search_text"],
            }
            for r in rows
        ]

    def clusters_for_chunk(self, chunk_id: str) -> list[str]:
        """Return cluster IDs that contain a given chunk.

        Ordered deterministically by cluster_id. Phase 1 clustering
        produces non-overlapping clusters, but the schema allows
        multi-membership for future phases.
        """
        rows = self._conn.execute(
            "SELECT cluster_id FROM cluster_chunks WHERE chunk_id = ? "
            "ORDER BY cluster_id",
            (chunk_id,),
        ).fetchall()
        return [r["cluster_id"] for r in rows]

    def cluster_fts_search(
        self,
        query: str,
        limit: int = 20,
        include_archived: bool = False,
        sentence_ends: bool = True,
    ) -> list[tuple[str, float]]:
        """Search clusters via FTS5 on topic + search_text.

        Returns list of (cluster_id, score) sorted by relevance.
        If include_archived is True, also returns archived clusters.
        With *sentence_ends* off, only what the plain search finds.
        """
        escaped = _escape_fts_query(query, use_or=True)
        if not escaped:
            return []
        try:
            status_clause = "" if include_archived else "AND c.status = 'active' "
            sql = (
                "SELECT c.cluster_id, bm25(clusters_fts, 2.0, 1.0) as score "
                "FROM clusters_fts "
                "JOIN clusters c ON c.id = clusters_fts.rowid "
                f"WHERE clusters_fts MATCH ? {status_clause}"
                "AND c.cluster_type != 'timeline' "
                "ORDER BY score ASC LIMIT ?"
            )

            def run(expression: str, n: int) -> list[tuple]:
                return [(r["cluster_id"], -r["score"]) for r in self._conn.execute(sql, (expression, n))]

            rows = run(escaped, limit)
            if not sentence_ends:
                return rows
            return _placed_after(rows, _sentence_end_rows(run, query, limit - len(rows), use_or=True))
        except Exception:
            return []

    def chunk_fts_to_clusters(
        self,
        query: str,
        limit: int = 50,
        include_archived: bool = False,
    ) -> list[tuple[str, float]]:
        """Search chunks via FTS5 and return parent cluster IDs with scores.

        Fallback for concise mode: when cluster FTS finds nothing, search
        raw chunks and map them to their parent clusters.  Deduplicates by
        cluster_id, keeping the highest score per cluster.

        Returns list of (cluster_id, score) sorted by score descending.
        """
        fts_query = _escape_fts_query(query, use_or=True)
        if not fts_query:
            return []
        status_clause = "" if include_archived else "AND cl.status = 'active' "
        try:
            # Step 1: FTS search for matching chunk rowids + scores.
            # bm25() must be called with the FTS table as the sole FROM
            # source — SQLite flattens subqueries so nesting doesn't help.
            fts_rows = self._conn.execute(
                f"SELECT chunks_fts.rowid, "
                f"  -bm25(chunks_fts, {_FTS_WEIGHTS}) AS score "
                f"FROM chunks_fts "
                f"WHERE chunks_fts MATCH ? "
                f"ORDER BY score DESC LIMIT ?",
                (fts_query, limit * 3),
            ).fetchall()
            if not fts_rows:
                return []

            # Step 2: Map chunk rowids → cluster_ids via JOINs.
            placeholders = ",".join("?" for _ in fts_rows)
            score_by_rowid = {r["rowid"]: r["score"] for r in fts_rows}
            rowids = list(score_by_rowid.keys())
            cluster_rows = self._conn.execute(
                f"SELECT c.rowid AS chunk_rowid, cl.cluster_id "
                f"FROM chunks c "
                f"JOIN cluster_chunks cc ON cc.chunk_id = c.id "
                f"JOIN clusters cl ON cl.cluster_id = cc.cluster_id "
                f"WHERE c.rowid IN ({placeholders}) "
                f"AND cl.cluster_type != 'timeline' {status_clause}",
                rowids,
            ).fetchall()

            # Step 3: Aggregate — keep max score per cluster.
            best: dict[str, float] = {}
            for r in cluster_rows:
                cid = r["cluster_id"]
                score = score_by_rowid[r["chunk_rowid"]]
                if cid not in best or score > best[cid]:
                    best[cid] = score
            result = sorted(best.items(), key=lambda x: x[1], reverse=True)
            return result[:limit]
        except Exception:
            return []

    # -- access tracking ---------------------------------------------------

    def record_access(
        self,
        items: list[dict],
        context: str = "search",
    ) -> None:
        """Record access events and update aggregate stats.

        Each item dict has: item_type, item_id, query (optional),
        score (optional), session_id (optional).

        Args:
            items: List of accessed items to record.
            context: Access context — 'search' (auto-returned results),
                     'context' (explicit drill-down), or 'hook' (session hook).
        """
        if not items:
            return
        now = datetime.now(timezone.utc).isoformat()
        with self._access:
            for item in items:
                item_type = item["item_type"]
                item_id = item["item_id"]
                self._access.execute(
                    "INSERT INTO access_log "
                    "(item_type, item_id, query, score, session_id, context, created_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (
                        item_type,
                        item_id,
                        item.get("query", ""),
                        item.get("score", 0.0),
                        item.get("session_id", ""),
                        context,
                        now,
                    ),
                )
                # Upsert access_stats: increment counts, update timestamps.
                # "search" and "context" are user-initiated (explicit);
                # "hook" is automated and does not count toward promotions.
                # weighted_count accumulates the relevance score for explicit
                # accesses — high-relevance results contribute more to the
                # frequency boost than low-relevance ones.
                is_explicit = 1 if context in ("search", "context") else 0
                score = item.get("score", 0.0) if is_explicit else 0.0
                self._access.execute(
                    "INSERT INTO access_stats "
                    "(item_type, item_id, access_count, explicit_count, "
                    " weighted_count, first_accessed, last_accessed) "
                    "VALUES (?, ?, 1, ?, ?, ?, ?) "
                    "ON CONFLICT(item_type, item_id) DO UPDATE SET "
                    "access_count = access_count + 1, "
                    "explicit_count = explicit_count + excluded.explicit_count, "
                    "weighted_count = weighted_count + excluded.weighted_count, "
                    "last_accessed = excluded.last_accessed",
                    (item_type, item_id, is_explicit, score, now, now),
                )
                # Update distinct session/query counts from the log
                if is_explicit:
                    row = self._access.execute(
                        "SELECT COUNT(DISTINCT session_id) AS ds, "
                        "       COUNT(DISTINCT query) AS dq "
                        "FROM access_log "
                        "WHERE item_type = ? AND item_id = ? "
                        "  AND context IN ('search', 'context') "
                        "  AND session_id != '' AND query != ''",
                        (item_type, item_id),
                    ).fetchone()
                    if row:
                        self._access.execute(
                            "UPDATE access_stats "
                            "SET distinct_sessions = ?, distinct_queries = ? "
                            "WHERE item_type = ? AND item_id = ?",
                            (row["ds"], row["dq"], item_type, item_id),
                        )

    def get_access_stats(
        self,
        item_type: str,
        item_id: str,
    ) -> dict | None:
        """Get access stats for a specific item."""
        row = self._access.execute(
            "SELECT * FROM access_stats WHERE item_type = ? AND item_id = ?",
            (item_type, item_id),
        ).fetchone()
        if row is None:
            return None
        result = {
            "item_type": row["item_type"],
            "item_id": row["item_id"],
            "access_count": row["access_count"],
            "explicit_count": row["explicit_count"],
            "last_accessed": row["last_accessed"],
            "first_accessed": row["first_accessed"],
        }
        # New columns (may not exist in un-migrated DBs)
        for col, default in [
            ("promotion_tier", "raw"),
            ("distinct_sessions", 0),
            ("distinct_queries", 0),
            ("decay_score", 1.0),
            ("weighted_count", 0.0),
        ]:
            try:
                result[col] = row[col]
            except (IndexError, KeyError):
                result[col] = default
        return result

    def access_summary(self) -> dict:
        """Aggregate access statistics for recall_stats display."""
        row = self._access.execute(
            "SELECT COUNT(*) as total_events FROM access_log"
        ).fetchone()
        total_events = row["total_events"] if row else 0

        row = self._access.execute(
            "SELECT COUNT(*) as tracked_items FROM access_stats"
        ).fetchone()
        tracked_items = row["tracked_items"] if row else 0

        row = self._access.execute(
            "SELECT COUNT(*) as explicit FROM access_stats "
            "WHERE explicit_count > 0"
        ).fetchone()
        items_drilled = row["explicit"] if row else 0

        # Top 5 most-accessed items
        top_items = self._access.execute(
            "SELECT item_type, item_id, access_count, explicit_count, "
            "last_accessed FROM access_stats "
            "ORDER BY access_count DESC LIMIT 5"
        ).fetchall()

        # Promotion tier distribution
        try:
            tier_rows = self._access.execute(
                "SELECT promotion_tier, COUNT(*) as cnt FROM access_stats "
                "GROUP BY promotion_tier"
            ).fetchall()
            tier_dist = {r["promotion_tier"]: r["cnt"] for r in tier_rows}
        except Exception:
            tier_dist = {}

        return {
            "total_events": total_events,
            "tracked_items": tracked_items,
            "items_drilled_into": items_drilled,
            "promotion_tiers": tier_dist,
            "top_items": [
                {
                    "item_type": r["item_type"],
                    "item_id": r["item_id"],
                    "access_count": r["access_count"],
                    "explicit_count": r["explicit_count"],
                    "last_accessed": r["last_accessed"],
                }
                for r in top_items
            ],
        }

    def access_log_count(self) -> int:
        """Total number of access log entries."""
        row = self._access.execute(
            "SELECT COUNT(*) AS cnt FROM access_log"
        ).fetchone()
        return row["cnt"] if row else 0

    # -- promotion pipeline ------------------------------------------------

    def update_promotion_tier(
        self, item_type: str, item_id: str, tier: str,
    ) -> None:
        """Set the promotion tier for an item in access_stats."""
        self._access.execute(
            "UPDATE access_stats SET promotion_tier = ? "
            "WHERE item_type = ? AND item_id = ?",
            (tier, item_type, item_id),
        )
        self._access.commit()

    def items_at_tier(self, tier: str) -> list[dict]:
        """Return all access_stats rows at a given promotion tier.

        Ordered by explicit_count DESC so budget-capped operations
        promote the most-accessed items first.
        """
        rows = self._access.execute(
            "SELECT * FROM access_stats WHERE promotion_tier = ? "
            "ORDER BY explicit_count DESC",
            (tier,),
        ).fetchall()
        results = []
        for row in rows:
            d = {
                "item_type": row["item_type"],
                "item_id": row["item_id"],
                "access_count": row["access_count"],
                "explicit_count": row["explicit_count"],
                "promotion_tier": row["promotion_tier"],
                "distinct_sessions": row["distinct_sessions"],
                "distinct_queries": row["distinct_queries"],
            }
            results.append(d)
        return results

    def create_singleton_cluster(
        self, chunk_id: str, topic: str = "", *, chunk_user_text: str | None = None,
    ) -> str | None:
        """Create a singleton cluster for a hot orphan chunk.

        Returns the new cluster_id, or None if chunk doesn't exist.
        The cluster is tagged with cluster_type='access' to distinguish
        it from Jaccard-derived topic clusters during rebuild.
        """
        import hashlib
        # ``chunk_user_text`` is given by a caller that found the chunk elsewhere (``ShardedRecallDB``, whose chunks
        # live in the shards); this file's chunks table is then not consulted.
        if chunk_user_text is None:
            row = self._conn.execute(
                "SELECT id FROM chunks WHERE id = ?", (chunk_id,)
            ).fetchone()
            if row is None:
                return None

        cluster_id = "clust-" + hashlib.sha1(
            chunk_id.encode()
        ).hexdigest()[:12]

        # Check if already in a cluster
        existing = self._conn.execute(
            "SELECT cluster_id FROM cluster_chunks WHERE chunk_id = ?",
            (chunk_id,),
        ).fetchone()
        if existing:
            return existing["cluster_id"]

        now = datetime.now(timezone.utc).isoformat()
        if not topic and chunk_user_text is not None:
            topic = chunk_user_text[:100]
        elif not topic:
            # Extract a topic from the chunk's user_text
            cdata = self._conn.execute(
                "SELECT user_text FROM chunks WHERE id = ?", (chunk_id,)
            ).fetchone()
            topic = (cdata["user_text"] or "")[:100] if cdata else ""

        self._conn.execute(
            "INSERT OR IGNORE INTO clusters "
            "(cluster_id, topic, cluster_type, session_ids, date_start, "
            " date_end, chunk_count, status, created_at, updated_at, search_text) "
            "VALUES (?, ?, 'access', '[]', ?, ?, 1, 'active', ?, ?, '')",
            (cluster_id, topic, now, now, now, now),
        )
        self._conn.execute(
            "INSERT OR IGNORE INTO cluster_chunks "
            "(cluster_id, chunk_id, added_at) VALUES (?, ?, ?)",
            (cluster_id, chunk_id, now),
        )
        self._conn.commit()
        return cluster_id

    # -- archival + compaction ---------------------------------------------

    def recompute_decay_scores(self, half_life_days: float = 30.0) -> int:
        """Recompute decay_score for all items in access_stats.

        Uses exponential decay based on time since last access:
          decay = 2^(-days_since_last_access / half_life)

        Returns the number of items updated.
        """
        now = datetime.now(timezone.utc)
        rows = self._access.execute(
            "SELECT item_type, item_id, last_accessed FROM access_stats"
        ).fetchall()
        count = 0
        for row in rows:
            try:
                last = datetime.fromisoformat(row["last_accessed"].replace("Z", "+00:00"))
                if last.tzinfo is None:
                    last = last.replace(tzinfo=timezone.utc)
                days_since = (now - last).total_seconds() / 86400
                if half_life_days <= 0:
                    decay = 1.0
                else:
                    decay = min(1.0, 2.0 ** (-days_since / half_life_days))
            except (ValueError, TypeError, ZeroDivisionError):
                decay = 1.0
            self._access.execute(
                "UPDATE access_stats SET decay_score = ? "
                "WHERE item_type = ? AND item_id = ?",
                (decay, row["item_type"], row["item_id"]),
            )
            count += 1
        self._access.commit()
        return count

    def archive_cold_clusters(
        self, decay_threshold: float = 0.1, min_age_days: int = 90,
    ) -> list[str]:
        """Archive clusters with low decay and no recent access.

        Sets status='archived' on clusters whose access_stats show:
        - decay_score < threshold
        - last_accessed > min_age_days ago

        Knowledge nodes are never archived.
        Returns list of archived cluster_ids.
        """
        cutoff = datetime.now(timezone.utc)
        cutoff_iso = (cutoff - timedelta(days=min_age_days)).isoformat()

        rows = self._access.execute(
            "SELECT item_id FROM access_stats "
            "WHERE item_type = 'cluster' "
            "  AND decay_score < ? "
            "  AND last_accessed < ?",
            (decay_threshold, cutoff_iso),
        ).fetchall()
        archived = []
        for row in rows:
            cluster_id = row["item_id"]
            self._conn.execute(
                "UPDATE clusters SET status = 'archived' "
                "WHERE cluster_id = ? AND status = 'active'",
                (cluster_id,),
            )
            changed = self._conn.execute("SELECT changes()").fetchone()[0]
            if changed > 0:
                archived.append(cluster_id)
        if archived:
            self._conn.commit()
        return archived

    def compact_access_log(self, retention_days: int = 90) -> int:
        """Roll up old access_log entries into daily aggregates.

        Entries older than retention_days are aggregated into
        access_log_archive (one row per item per day) and then deleted
        from access_log.

        Returns the number of log entries compacted.
        """
        cutoff = (
            datetime.now(timezone.utc) - timedelta(days=retention_days)
        ).strftime("%Y-%m-%d")

        # Count entries to compact
        row = self._access.execute(
            "SELECT COUNT(*) AS cnt FROM access_log "
            "WHERE DATE(created_at) < ?",
            (cutoff,),
        ).fetchone()
        count = row["cnt"] if row else 0
        if count == 0:
            return 0

        # Roll up into daily aggregates, added to any earlier roll-up of the
        # same day, and delete the rolled-up entries in the same transaction
        with self._access:
            self._access.execute(
                "INSERT INTO access_log_archive "
                "(item_type, item_id, date, access_count, avg_score, queries) "
                "SELECT item_type, item_id, DATE(created_at), COUNT(*), "
                "       AVG(score), JSON_GROUP_ARRAY(DISTINCT query) "
                "FROM access_log "
                "WHERE DATE(created_at) < ? "
                "GROUP BY item_type, item_id, DATE(created_at) " + _ARCHIVE_DAY_JOIN,
                (cutoff,),
            )
            self._access.execute(
                "DELETE FROM access_log WHERE DATE(created_at) < ?",
                (cutoff,),
            )
        return count

    def decay_distribution(self) -> dict[str, int]:
        """Return distribution of items across decay score buckets."""
        buckets = {"fresh": 0, "warm": 0, "cool": 0, "cold": 0}
        rows = self._access.execute(
            "SELECT decay_score FROM access_stats"
        ).fetchall()
        for row in rows:
            score = row["decay_score"]
            if score > 0.8:
                buckets["fresh"] += 1
            elif score > 0.4:
                buckets["warm"] += 1
            elif score > 0.1:
                buckets["cool"] += 1
            else:
                buckets["cold"] += 1
        return buckets

    # -- metadata ----------------------------------------------------------

    def get_metadata(self, key: str) -> str | None:
        """Read a metadata value by key."""
        row = self._conn.execute(
            "SELECT value FROM metadata WHERE key = ?", (key,)
        ).fetchone()
        return row[0] if row else None

    def set_metadata(self, key: str, value: str) -> None:
        """Write a metadata value (upsert)."""
        self._conn.execute(
            "INSERT OR REPLACE INTO metadata (key, value) VALUES (?, ?)",
            (key, value),
        )
        self._conn.commit()

    def delete_metadata(self, key: str) -> None:
        """Remove a metadata key. ``save_manifest`` only adds or replaces, so leaving a key out keeps it."""
        self._conn.execute("DELETE FROM metadata WHERE key = ?", (key,))
        self._conn.commit()

    def save_manifest(self, manifest: dict) -> None:
        """Store manifest data as individual metadata keys."""
        cur = self._conn.cursor()
        for k, v in manifest.items():
            cur.execute(
                "INSERT OR REPLACE INTO metadata (key, value) VALUES (?, ?)",
                (k, json.dumps(v) if not isinstance(v, str) else v),
            )
        self._conn.commit()

    def load_manifest(self) -> dict:
        """Reconstruct manifest dict from metadata keys."""
        rows = self._conn.execute("SELECT key, value FROM metadata").fetchall()
        manifest: dict = {}
        for r in rows:
            try:
                manifest[r["key"]] = json.loads(r["value"])
            except (json.JSONDecodeError, TypeError):
                manifest[r["key"]] = r["value"]
        return manifest

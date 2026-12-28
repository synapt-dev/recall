"""Bounded current-session indexing before a recall query."""

from __future__ import annotations

import contextvars
import hashlib
import json
import logging
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path

from synapt._models._utils import error_reason
from synapt.recall.cli import (
    _acquire_build_lock,
    _release_build_lock,
    build_lock_has_waiter,
)
from synapt.recall.core import settle_turn_names
from synapt.recall.resume import CallerTranscript, caller_transcripts, session_label
from synapt.recall.sharded_db import ShardedRecallDB
from synapt.recall.storage import query_tail_source_key

logger = logging.getLogger(__name__)

# Sessions the turn-number heal could not read, said once per process.
_UNREADABLE_SAID: set[str] = set()

class QueryFreshnessState(str, Enum):
    CURRENT = "CURRENT"
    RECENT_GAP = "RECENT_GAP"
    REFRESHED = "REFRESHED"
    PARTIAL = "PARTIAL"
    BUSY = "BUSY"
    NOT_BOUND = "NOT_BOUND"
    ERROR = "ERROR"


@dataclass(frozen=True)
class QueryFreshnessPolicy:
    age_threshold_seconds: float = 10 * 60
    byte_trigger: int = 4 * 1024 * 1024
    step_bytes: int = 4 * 1024 * 1024
    byte_cap: int = 32 * 1024 * 1024
    wall_seconds: float = 5.0
    # How long an indexed prefix is proven again while a caller waits; see _prove_prefix.
    prefix_wait_seconds: float = 0.25
    # The wall the heal of turn numbers is started under; None is wall_seconds. See HEAL_WALL_SECONDS.
    heal_wall_seconds: float | None = None

    def __post_init__(self) -> None:
        if self.age_threshold_seconds < 0 or self.byte_trigger < 0:
            raise ValueError("query freshness triggers must be non-negative")
        if self.step_bytes <= 0 or self.byte_cap <= 0 or self.wall_seconds <= 0:
            raise ValueError("query freshness bounds must be positive")


@dataclass(frozen=True)
class QueryFreshnessResult:
    state: QueryFreshnessState
    session_id: str = ""
    source_path: Path | None = None
    source_key: str = ""
    observed_complete_offset: int | None = None
    live_bytes: int | None = None
    indexed_now_bytes: int = 0
    indexed_now_chunks: int = 0
    index_changed: bool = False
    remaining_bytes: int | None = None
    wall_seconds: float = 0.0
    cut_short: bool = False
    reason: str = ""
    packed_segments: int = 0
    # A rewrite was met and none of the new text is written yet: the old rows still answer search.
    earlier_text_answers: bool = False


def _source_key(source: CallerTranscript) -> str:
    return query_tail_source_key(source.session_id, source.path)


def _packed_segment_count(index_dir: Path, session_id: str) -> int:
    """How many pack segments this session has (0 or 1 for a closed session
    sealed in one piece; a future live-session slicer could raise this).
    Never raises -- a missing or unreadable pack idx just means 0."""
    try:
        from synapt.recall.transcript_pack import session_pack_row

        return 1 if session_pack_row(index_dir, session_id) is not None else 0
    except Exception:
        return 0


def _parse_timestamp(value: str) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _gap_age_seconds(source: CallerTranscript, indexed_timestamp: str) -> float:
    """Measure temporal distance from indexed coverage to the live source."""
    latest = _parse_timestamp(source.latest_timestamp)
    indexed = _parse_timestamp(indexed_timestamp)
    if latest is None or indexed is None:
        return float("inf")
    return max(0.0, (latest - indexed).total_seconds())


def _latest_projected_timestamp(chunks, default: str = "") -> str:  # noqa: ANN001
    """Choose the chronologically latest projection across mixed ISO offsets."""
    candidates = [default] if default else []
    candidates.extend(chunk.timestamp for chunk in chunks if chunk.timestamp)
    parsed = [
        (timestamp, instant)
        for timestamp in candidates
        if (instant := _parse_timestamp(timestamp)) is not None
    ]
    if not parsed:
        return default
    return max(parsed, key=lambda item: item[1])[0]


def _complete_end(path: Path, start: int, proposed_end: int, hard_end: int) -> int:
    """Find a complete-record boundary near the step target, within the cap."""
    if proposed_end <= start:
        return start
    with path.open("rb") as stream:
        stream.seek(start)
        data = stream.read(proposed_end - start)
        newline = data.rfind(b"\n")
        if newline >= 0:
            return start + newline + 1
        if proposed_end >= hard_end:
            return start
        extension = stream.read(hard_end - proposed_end)
    newline = extension.find(b"\n")
    return start if newline < 0 else proposed_end + newline + 1


def _prefix_digest(path: Path, end: int):  # noqa: ANN201
    """Hash exactly the bytes whose projection the cursor claims to cover."""
    digest = hashlib.sha256()
    remaining = end
    with path.open("rb") as stream:
        while remaining:
            block = stream.read(min(1024 * 1024, remaining))
            if not block:
                raise OSError("source_shorter_than_cursor")
            digest.update(block)
            remaining -= len(block)
    return digest


# While somebody waits for a search, the refresh proves an indexed prefix again for a short time only
# (QueryFreshnessPolicy.prefix_wait_seconds). The hash goes on in the background, and a later search finds
# it proven while the file is the same one.
_PREFIX_MARK_BYTES = 64 * 1024
_PROOFS: dict = {}


def _prefix_mark(path: Path, end: int) -> bytes:
    """The bytes just before *end*: a proof taken earlier stands only while these are the same."""
    with path.open("rb") as stream:
        stream.seek(max(0, end - _PREFIX_MARK_BYTES))
        return stream.read(end - max(0, end - _PREFIX_MARK_BYTES))


class _PrefixProof:
    def __init__(self, path: Path, end: int, claimed_hash: str, digest=None) -> None:  # noqa: ANN001
        import threading

        self.done = threading.Event()
        self.digest = None
        self.mark = b""
        if digest is not None:
            # A digest this process just wrote the cursor with: proven already.
            self.digest, self.mark = digest.copy(), _prefix_mark(path, end)
            self.done.set()
            return
        threading.Thread(target=self._run, args=(path, end, claimed_hash), daemon=True).start()

    def _run(self, path: Path, end: int, claimed_hash: str) -> None:
        try:
            mark = _prefix_mark(path, end)
            digest = _prefix_digest(path, end)
            if digest.hexdigest() == claimed_hash and _prefix_mark(path, end) == mark:
                self.digest, self.mark = digest, mark
        except OSError:
            pass
        finally:
            self.done.set()


def _prove_prefix(path: Path, stat, end: int, claimed_hash: str, wait: float):  # noqa: ANN001, ANN201
    """The digest of the first *end* bytes when they hash to *claimed_hash*, False when they do not, None when
    the proof did not finish within *wait* seconds (it goes on, for the next call).

    A proof is kept per file, device, inode, offset and hash, and stands only while the file is not shorter
    than when it was asked and the bytes just before *end* are unchanged; else it is made again.
    """
    ident = (str(path), getattr(stat, "st_dev", 0), getattr(stat, "st_ino", 0), end, claimed_hash)
    held = _PROOFS.get(ident[0])
    if held is not None and (held[0] != ident or stat.st_size < held[1]
                             or (held[2].done.is_set() and held[2].digest is not None
                                 and _prefix_mark(path, end) != held[2].mark)):
        held = None
    if held is None:
        held = (ident, stat.st_size, _PrefixProof(path, end, claimed_hash))
        _PROOFS[ident[0]] = held
    proof = held[2]
    if not proof.done.wait(wait):
        return None
    return proof.digest.copy() if proof.digest is not None else False


def _keep_proof(path: Path, stat, end: int, digest) -> None:  # noqa: ANN001
    """Keep the digest a refresh wrote its cursor with, so the next search goes on from it without hashing again."""
    try:
        proof = _PrefixProof(path, end, digest.hexdigest(), digest)
    except OSError:
        return
    ident = (str(path), getattr(stat, "st_dev", 0), getattr(stat, "st_ino", 0), end, digest.hexdigest())
    _PROOFS[ident[0]] = (ident, stat.st_size, proof)


def _replace_with_nothing(
    db, source: CallerTranscript, key: str, *,  # noqa: ANN001
    size: int,
    mtime_ns: int,
    now: datetime,
    suppresses_base: bool,
    retire_other_generations: bool,
    retire_source_keys: tuple[str, ...] = (),
) -> None:
    """A rewritten source with no first slice to give: its old rows go, and a cursor at byte 0 comes, in one write.

    Run under the build lock. An empty file, a lone record with no line end, a record too big for the cap or a
    malformed one would otherwise keep the text the file no longer holds searchable for good.
    """
    stamp = now.astimezone(timezone.utc).isoformat()
    db.replace_query_tail(
        source_key=key,
        session_id=source.session_id,
        rewind_offset=0,
        chunks=[],
        cursor={
            "transcript_path": str(source.path),
            "observed_complete_offset": 0,
            "rewind_offset": 0,
            "rewind_turn_index": 0,
            "source_size": size,
            "source_mtime_ns": mtime_ns,
            "observed_prefix_sha256": hashlib.sha256().hexdigest(),
            "suppresses_base": suppresses_base,
            "turn_numbers_proven": True,
            "latest_projected_timestamp": "",
            "last_attempt_at": stamp,
            "last_success_at": stamp,
        },
        retire_other_generations=retire_other_generations,
        retire_source_keys=retire_source_keys,
    )


def _replaced_source_keys(db, source: CallerTranscript, key: str) -> tuple[str, ...]:  # noqa: ANN001
    """The keys of older files once kept under this file's path: a file put in its place has a new key.

    Found by path, never by session alone: two live files of one session (the same session under two Claude roots, a
    copy beside the original) would otherwise take each other's rows at every catch-up. A path spelled another way
    (a link, another case of letters) is taken as another file: no older cursor is found, and that file's rows stay.
    """
    path = str(source.path)
    return tuple(
        old["source_key"]
        for old in db.load_query_tail_cursors()
        if old["source_key"] != key and old["session_id"] == source.session_id and old["transcript_path"] == path
    )


def _parse_slice(
    source: CallerTranscript,
    *,
    start: int,
    end: int,
    turn_index: int,
):
    with source.path.open("rb") as stream:
        stream.seek(start)
        for raw_line in stream.read(end - start).splitlines():
            if not raw_line.strip():
                continue
            try:
                json.loads(raw_line)
            except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                raise ValueError("malformed_complete_record") from exc

    if source.path.name.startswith("rollout-"):
        from synapt.recall.codex import parse_codex_transcript

        return parse_codex_transcript(
            source.path,
            start_offset=start,
            stop_offset=end,
            turn_index_start=turn_index,
            session_id_override=source.session_id,
        )

    from synapt.recall.core import parse_transcript

    return parse_transcript(
        source.path,
        start_offset=start,
        stop_offset=end,
        turn_index_start=turn_index,
        session_id_override=source.session_id,
    )


def _first_part_turn(chunks, offset: int, default: int) -> int:  # noqa: ANN001
    """The turn number the next step starts from: the FIRST part of the turn at ``offset``.

    Every part of a split turn carries the whole turn's byte span, so the next step parses that turn again from
    its start. Counting from its last part numbered every turn read again too high, by the parts less one.
    """
    return min((c.turn_index for c in chunks if c.byte_offset == offset), default=default)


def _shown_ids_gone(db, ids) -> str:  # noqa: ANN001
    """How many of these ids were shown to a person and now name no turn. Left where they are: never moved by guess."""
    try:
        return str(sum(
            1 for chunk_id in ids
            if db.chunk_location(chunk_id) is None and db.get_access_stats("chunk", chunk_id) is not None
        ))
    except Exception:
        return "an unknown number of"


# The most the heal reads from byte 0, whatever policy.byte_cap allows (the catch-up lifts that cap): it holds
# the whole read in memory, and a caller stopped inside it starts it again on every call. A transcript over the
# bound goes on from its old cursor and keeps its numbers until a full build. Measured: about half a second
# for 2 MiB, and 25 to 32 seconds for 32 MiB, against the live refresh's 5 second wall a search waits on.
HEAL_BYTE_BOUND = 2 * 1024 * 1024
# A search's refresh starts the heal under the refresh's old 5 second wall, not its own shorter one: the heal
# writes nothing when it is not started, so under a wall the store's opening can spend, a chat would never heal.
HEAL_WALL_SECONDS = 5.0


def _heal_fits(size: int, policy: QueryFreshnessPolicy) -> bool:
    """Asked before the build lock and before any byte of the transcript is read."""
    return size <= min(HEAL_BYTE_BOUND, policy.byte_cap)


def _read_head(path: Path, size: int) -> bytes:
    with path.open("rb") as stream:
        return stream.read(size)


def _heal_turn_numbers(
    db,  # noqa: ANN001
    source: CallerTranscript,
    key: str,
    *,
    size: int,
    mtime_ns: int,
    policy: QueryFreshnessPolicy,
    started: float,
    now: datetime,
    suppresses_base: bool,
    base_requires_suppression: bool,
) -> tuple[dict, object] | None:
    """Read a transcript again from byte 0 when its cursor's turn numbers are unproven.

    Only when ``size``, asked before the build lock, fits the heal's bound, and only while the call's wall is not
    yet spent. Reads exactly ``size`` bytes, however long that takes, even when the file grows meanwhile. Nothing
    is cleared first: the new rows replace this source key's rows in one transaction with the cursor, or, when the
    read was cut short, nothing is written and the caller goes on from the old cursor. Returns the cursor written
    and the prefix digest, or None.
    """
    if not _heal_fits(size, policy):
        return None
    wall = policy.wall_seconds if policy.heal_wall_seconds is None else policy.heal_wall_seconds
    if time.monotonic() - started >= wall:
        return None
    try:
        data = _read_head(source.path, size)
        end = data.rfind(b"\n") + 1
        if len(data) < size or end <= 0:
            return None
        chunks = _parse_slice(source, start=0, end=end, turn_index=0)
        if source.path.stat().st_size < end:
            # Cut under the reader: the parse may have stopped short of what the cursor would claim.
            return None
        digest = hashlib.sha256(memoryview(data)[:end])
    except (OSError, ValueError) as exc:
        if source.session_id not in _UNREADABLE_SAID:
            _UNREADABLE_SAID.add(source.session_id)
            logger.info(
                "recall: turn numbers of session %s stay as stored; its transcript could not be read (%s)",
                source.session_id, type(exc).__name__,
            )
        return None
    del data
    _TurnNames(db, source.session_id).settle(chunks)
    before = {chunk.id for chunk in db.load_query_tail_chunks_for_source(key)}
    next_rewind = chunks[-1].byte_offset if chunks else end
    stamp = now.astimezone(timezone.utc).isoformat()
    cursor = {
        "transcript_path": str(source.path),
        "observed_complete_offset": end,
        "rewind_offset": next_rewind,
        "rewind_turn_index": _first_part_turn(chunks, next_rewind, 0),
        "source_size": size,
        "source_mtime_ns": mtime_ns,
        "observed_prefix_sha256": digest.hexdigest(),
        "suppresses_base": suppresses_base or (base_requires_suppression and end >= size),
        "latest_projected_timestamp": _latest_projected_timestamp(chunks),
        "last_attempt_at": stamp,
        "last_success_at": stamp,
        "turn_numbers_proven": True,
    }
    db.replace_query_tail(
        source_key=key,
        session_id=source.session_id,
        rewind_offset=0,
        chunks=chunks,
        cursor=cursor,
    )
    logger.info(
        "recall: turn numbers of session %s read again from its start; %s id(s) shown before name no turn now",
        source.session_id, _shown_ids_gone(db, before - {chunk.id for chunk in chunks}),
    )
    return cursor, digest


# Set by a caller that must know whether another connection committed while this refresh ran:
# a dict holding "token", a no-argument callable reading the caller's own view of the store.
# Right after it opens, the refresh reads its connection's PRAGMA data_version, THEN the token ("open");
# just before it releases the build lock, the token, THEN its data_version again ("after"). data_version
# moves on other connections' commits and their TRUNCATE checkpoints, so an unchanged value means no other
# commit up to the last token read.
REFRESH_PROBE: contextvars.ContextVar[dict | None] = contextvars.ContextVar("refresh_probe", default=None)


def _refresh_data_version(db) -> int | None:  # noqa: ANN001
    try:
        return db._index.data_version()
    except Exception:
        return None


class _TurnNames:
    """The stored turn names beside one session, for a loop that writes in small steps.

    Read once and carried along: the list grows with the session, so asking the store at
    every step would make a long catch-up quadratic. Read again when another process wrote.
    """

    def __init__(self, db, session_id: str) -> None:  # noqa: ANN001
        self._db, self._session_id = db, session_id
        self._version: int | None = None
        self._named: dict[str, str] = {}

    def settle(self, chunks) -> None:  # noqa: ANN001
        version = _refresh_data_version(self._db)
        if version is None or version != self._version:
            self._named = self._db.names_beside({self._session_id})
            self._version = version
        settle_turn_names(chunks, self._named)
        self._named.update((chunk.id, chunk.session_id) for chunk in chunks)


def _probe_open(db, probe: dict) -> None:  # noqa: ANN001
    version = _refresh_data_version(db)
    probe["open"] = (version, probe["token"]())


def _probe_after(db, probe: dict) -> None:  # noqa: ANN001
    token = probe["token"]()
    probe["after"] = (token, _refresh_data_version(db))


def refresh_current_session(
    index_dir: Path,
    caller_root: Path | None = None,
    *,
    policy: QueryFreshnessPolicy | None = None,
    now: datetime | None = None,
) -> QueryFreshnessResult:
    """Refresh only the caller's newest transcript under explicit bounds."""
    if policy is None:
        from synapt.recall.config import load_config

        configured = load_config().get_query_freshness()
        policy = QueryFreshnessPolicy(
            age_threshold_seconds=configured["age_threshold_seconds"],
            byte_trigger=int(configured["byte_trigger"]),
            step_bytes=int(configured["step_bytes"]),
            byte_cap=int(configured["byte_cap"]),
            wall_seconds=configured["wall_seconds"],
            heal_wall_seconds=max(HEAL_WALL_SECONDS, configured["wall_seconds"]),
        )
    now = now or datetime.now(timezone.utc)
    started = time.monotonic()
    sources = caller_transcripts(caller_root or Path.cwd())
    if not sources:
        return QueryFreshnessResult(
            state=QueryFreshnessState.NOT_BOUND,
            reason="no_caller_transcript",
        )

    source = sources[0]
    try:
        key = _source_key(source)
        source_stat = source.path.stat()
        live_size = source_stat.st_size
    except OSError as exc:
        return QueryFreshnessResult(
            state=QueryFreshnessState.ERROR,
            session_id=source.session_id,
            source_path=source.path,
            reason=f"source_stat:{type(exc).__name__}",
        )
    heal_fits = _heal_fits(live_size, policy)

    lock_fd = _acquire_build_lock(index_dir.parent, timeout=0)
    if lock_fd is None:
        return QueryFreshnessResult(
            state=QueryFreshnessState.BUSY,
            session_id=source.session_id,
            source_path=source.path,
            source_key=key,
            live_bytes=live_size,
            cut_short=True,
            reason="build_lock",
        )

    db = None
    try:
        db = ShardedRecallDB.open(index_dir)
        probe = REFRESH_PROBE.get()
        if probe is not None:
            _probe_open(db, probe)
        cursor = db.load_query_tail_cursor(key)
        prior_session_cursor = db.load_query_tail_cursor_for_session(source.session_id)
        base_extent = db.session_indexed_extent(source.session_id)
        cursor_proven = False
        prefix_digest = None
        if cursor is not None:
            claimed_hash = cursor.get("observed_prefix_sha256", "")
            claimed_offset = int(cursor["observed_complete_offset"])
            cursor_proven = bool(claimed_hash) and claimed_offset <= live_size
            stat_matches_cursor = (
                int(cursor.get("source_size", -1)) == live_size
                and int(cursor.get("source_mtime_ns", -1))
                == source_stat.st_mtime_ns
            )
            if cursor_proven and not stat_matches_cursor:
                # Somebody waits: the indexed prefix is proven again for a short time only, the rest after.
                proof = _prove_prefix(source.path, source_stat, claimed_offset, claimed_hash, policy.prefix_wait_seconds)
                if proof is None:
                    return QueryFreshnessResult(
                        state=QueryFreshnessState.PARTIAL,
                        session_id=source.session_id,
                        source_path=source.path,
                        source_key=key,
                        observed_complete_offset=claimed_offset,
                        live_bytes=live_size,
                        remaining_bytes=live_size - claimed_offset,
                        cut_short=True,
                        wall_seconds=time.monotonic() - started,
                        reason="prefix_proof_pending",
                    )
                prefix_digest = proof or None
                cursor_proven = proof is not False
        starting_extent = cursor if cursor_proven else {}
        observed = int(starting_extent.get("observed_complete_offset", 0))
        rewind = int(starting_extent.get("rewind_offset", 0))
        rewind_turn = int(starting_extent.get("rewind_turn_index", 0))
        base_requires_suppression = base_extent is not None
        suppresses_base = bool(cursor and cursor.get("suppresses_base", False))
        source_replaced = cursor is not None and not cursor_proven
        source_replaced = source_replaced or (
            prior_session_cursor is not None
            and prior_session_cursor["source_key"] != key
        )
        if source_replaced:
            # Nothing is cleared here: the first write below replaces every old row of the session in the same
            # transaction as its cursor, so a stop before it keeps the older text searchable.
            cursor = None
            prefix_digest = None
            observed = 0
            rewind = 0
            rewind_turn = 0
            starting_extent = {}
            suppresses_base = False

        if prefix_digest is None and not observed:
            prefix_digest = hashlib.sha256()

        index_changed = False
        healed = None
        if heal_fits and cursor is not None and not cursor.get("turn_numbers_proven"):
            healed = _heal_turn_numbers(
                db, source, key,
                size=live_size,
                mtime_ns=source_stat.st_mtime_ns,
                policy=policy,
                started=started,
                now=now,
                suppresses_base=suppresses_base,
                base_requires_suppression=base_requires_suppression,
            )
            if healed is not None:
                cursor, prefix_digest = healed
                starting_extent = cursor
                observed = cursor["observed_complete_offset"]
                rewind = cursor["rewind_offset"]
                rewind_turn = cursor["rewind_turn_index"]
                suppresses_base = cursor["suppresses_base"]
                index_changed = True
        # A step that goes on from an unproven cursor keeps it unproven; only a read from byte 0 proves the numbers.
        numbers_proven = not observed or bool(starting_extent.get("turn_numbers_proven"))
        if live_size == 0 and (
            (base_requires_suppression and not suppresses_base) or source_replaced
        ):
            _replace_with_nothing(
                db, source, key,
                size=0,
                mtime_ns=source_stat.st_mtime_ns,
                now=now,
                suppresses_base=base_requires_suppression,
                retire_other_generations=source_replaced,
            )
            suppresses_base = base_requires_suppression
            index_changed = True

        if observed >= live_size:
            return QueryFreshnessResult(
                state=QueryFreshnessState.REFRESHED if healed else QueryFreshnessState.CURRENT,
                session_id=source.session_id,
                source_path=source.path,
                source_key=key,
                observed_complete_offset=observed,
                live_bytes=live_size,
                index_changed=index_changed,
                remaining_bytes=0,
                wall_seconds=time.monotonic() - started,
                packed_segments=_packed_segment_count(index_dir, source.session_id),
            )

        gap = live_size - observed
        if (
            gap < policy.byte_trigger
            and _gap_age_seconds(
                source,
                str(starting_extent.get("latest_projected_timestamp", "")),
            )
            < policy.age_threshold_seconds
        ):
            return QueryFreshnessResult(
                state=QueryFreshnessState.RECENT_GAP,
                session_id=source.session_id,
                source_path=source.path,
                source_key=key,
                observed_complete_offset=observed,
                live_bytes=live_size,
                remaining_bytes=gap,
                wall_seconds=time.monotonic() - started,
                reason="below_threshold",
            )

        if prefix_digest is None:
            # The cursor stands as the file did: a digest this process kept, or a proof made within the short wait.
            proof = _prove_prefix(
                source.path, source_stat, observed,
                str(starting_extent.get("observed_prefix_sha256", "")), policy.prefix_wait_seconds,
            )
            if proof is None:
                return QueryFreshnessResult(
                    state=QueryFreshnessState.PARTIAL,
                    session_id=source.session_id,
                    source_path=source.path,
                    source_key=key,
                    observed_complete_offset=observed,
                    live_bytes=live_size,
                    remaining_bytes=live_size - observed,
                    cut_short=True,
                    wall_seconds=time.monotonic() - started,
                    reason="prefix_proof_pending",
                )
            prefix_digest = proof or _prefix_digest(source.path, observed)

        indexed_bytes = 0
        indexed_chunks = 0
        reason = ""
        names = _TurnNames(db, source.session_id)
        while observed < live_size:
            if indexed_bytes >= policy.byte_cap:
                reason = "byte_cap"
                break
            # The clock is asked after the first step only: a wall spent on the prefix or the store's opening
            # still lets one step through, or a large chat whose every search spends it would never move on.
            if time.monotonic() - started >= policy.wall_seconds and indexed_bytes:
                reason = "wall_cap"
                break
            remaining_cap = min(
                policy.byte_cap - indexed_bytes,
                live_size - observed,
            )
            allowance = min(policy.step_bytes, remaining_cap)
            hard_end = observed + remaining_cap
            end = _complete_end(
                source.path,
                observed,
                observed + allowance,
                hard_end,
            )
            # The first write after a replacement also takes away every older generation of this session.
            replaces_old = source_replaced and not indexed_bytes
            if end <= observed:
                reason = (
                    "record_exceeds_byte_cap"
                    if hard_end < live_size
                    else "incomplete_record"
                )
                if replaces_old:
                    _replace_with_nothing(
                        db, source, key,
                        size=live_size,
                        mtime_ns=source_stat.st_mtime_ns,
                        now=now,
                        suppresses_base=False,
                        retire_other_generations=True,
                    )
                    index_changed = True
                break

            try:
                chunks = _parse_slice(
                    source,
                    start=rewind,
                    end=end,
                    turn_index=rewind_turn,
                )
            except ValueError:
                if replaces_old:
                    _replace_with_nothing(
                        db, source, key,
                        size=live_size,
                        mtime_ns=source_stat.st_mtime_ns,
                        now=now,
                        suppresses_base=False,
                        retire_other_generations=True,
                    )
                    index_changed = True
                raise
            names.settle(chunks)
            next_rewind = chunks[-1].byte_offset if chunks else end
            next_turn = _first_part_turn(chunks, next_rewind, rewind_turn)
            projected = _latest_projected_timestamp(
                chunks,
                str(starting_extent.get("latest_projected_timestamp", "")),
            )
            stamp = now.astimezone(timezone.utc).isoformat()
            step_suppresses_base = suppresses_base or (
                base_requires_suppression and end >= live_size
            )
            with source.path.open("rb") as stream:
                stream.seek(observed)
                prefix_digest.update(stream.read(end - observed))
            db.replace_query_tail(
                source_key=key,
                session_id=source.session_id,
                rewind_offset=rewind,
                chunks=chunks,
                cursor={
                    "transcript_path": str(source.path),
                    "observed_complete_offset": end,
                    "rewind_offset": next_rewind,
                    "rewind_turn_index": next_turn,
                    "source_size": live_size,
                    "source_mtime_ns": source_stat.st_mtime_ns,
                    "observed_prefix_sha256": prefix_digest.hexdigest(),
                    "suppresses_base": step_suppresses_base,
                    "turn_numbers_proven": numbers_proven,
                    "latest_projected_timestamp": projected,
                    "last_attempt_at": stamp,
                    "last_success_at": stamp,
                },
                retire_other_generations=replaces_old,
            )
            indexed_bytes += end - observed
            indexed_chunks += len(chunks)
            index_changed = True
            observed = end
            rewind = next_rewind
            rewind_turn = next_turn
            cursor = db.load_query_tail_cursor(key)
            suppresses_base = step_suppresses_base
            starting_extent = cursor or starting_extent

        if indexed_bytes:
            _keep_proof(source.path, source_stat, observed, prefix_digest)
        remaining = live_size - observed
        complete = remaining == 0
        return QueryFreshnessResult(
            state=(
                QueryFreshnessState.REFRESHED
                if complete
                else QueryFreshnessState.PARTIAL
            ),
            session_id=source.session_id,
            source_path=source.path,
            source_key=key,
            observed_complete_offset=observed,
            live_bytes=live_size,
            indexed_now_bytes=indexed_bytes,
            indexed_now_chunks=indexed_chunks,
            index_changed=index_changed,
            remaining_bytes=remaining,
            wall_seconds=time.monotonic() - started,
            cut_short=not complete,
            reason=reason,
        )
    except Exception as exc:
        known_observed = locals().get("observed")
        known_indexed_bytes = locals().get("indexed_bytes", 0)
        known_indexed_chunks = locals().get("indexed_chunks", 0)
        return QueryFreshnessResult(
            state=QueryFreshnessState.ERROR,
            session_id=source.session_id,
            source_path=source.path,
            source_key=key,
            observed_complete_offset=known_observed,
            live_bytes=live_size,
            indexed_now_bytes=known_indexed_bytes,
            indexed_now_chunks=known_indexed_chunks,
            index_changed=bool(locals().get("index_changed", False)),
            remaining_bytes=(
                live_size - known_observed
                if isinstance(known_observed, int)
                else None
            ),
            wall_seconds=time.monotonic() - started,
            cut_short=True,
            reason=error_reason(exc),
        )
    finally:
        # The store is closed and the build lock let go whatever the probe does: a lock kept by a
        # failed read would stop every later refresh and build until this process ends.
        try:
            if db is not None:
                try:
                    probe = REFRESH_PROBE.get()
                    if probe is not None and "open" in probe:
                        _probe_after(db, probe)
                except Exception:
                    # No "after" reading: the caller cannot say the write was only ours, and loads again.
                    pass
                finally:
                    db.close()
        finally:
            _release_build_lock(lock_fd)


def index_oversize_source(
    index_dir: Path,
    source: CallerTranscript,
    *,
    policy: QueryFreshnessPolicy | None = None,
    now: datetime | None = None,
) -> QueryFreshnessResult:
    """Chunk-index one oversize transcript under a byte/wall budget.

    R3.1 (data growth): the same budgeted-chunk mechanism
    ``refresh_current_session`` already uses for a caller's live session
    tail, generalized to an arbitrary file too large for ``build_index``
    to parse whole. Progress is written into the query_tail overlay
    (``replace_query_tail``), the same tables ``ShardedRecallDB.fts_search``
    already merges into every search -- so a search from another process
    sees content from the first chunk onward, without touching the base
    shards ``save_chunks`` rewrites (that path is not this function's
    concern; it never runs here).

    Deliberately NOT a caller-transcript / recency check: a file this
    function is asked to index is oversize by definition (the caller has
    already applied that ceiling), so there is no "not stale enough to
    bother" case the way a live session has. Every call either makes
    progress or returns why it made none.

    Resumable by construction: the persisted cursor's mtime/size stamp and
    prefix hash (the same drift check ``refresh_current_session`` uses) mean
    a rewrite of the source file is detected and restarts the cursor at
    zero rather than silently corrupting the offset it hands back.
    """
    if policy is None:
        policy = QueryFreshnessPolicy(byte_trigger=0)
    now = now or datetime.now(timezone.utc)
    started = time.monotonic()
    key = _source_key(source)

    try:
        source_stat = source.path.stat()
        live_size = source_stat.st_size
    except OSError as exc:
        return QueryFreshnessResult(
            state=QueryFreshnessState.ERROR,
            session_id=source.session_id,
            source_path=source.path,
            reason=f"source_stat:{type(exc).__name__}",
        )

    # The build lock is acquired PER CHUNK below, not once for the whole
    # call: reading the cursor needs no lock at all (readers never lock,
    # per the design this reuses from refresh_current_session), and each
    # WRITE reloads the cursor fresh immediately after, so releasing
    # between chunks costs nothing but lets a foreground build or
    # `recall_build` interleave instead of waiting out this call's entire
    # wall budget (measured: without this, a multi-minute catchup call
    # held the lock the whole span).
    db = None
    try:
        db = ShardedRecallDB.open(index_dir)
        cursor = db.load_query_tail_cursor(key)
        cursor_proven = False
        prefix_digest = None
        if cursor is not None:
            claimed_hash = cursor.get("observed_prefix_sha256", "")
            claimed_offset = int(cursor["observed_complete_offset"])
            cursor_proven = bool(claimed_hash) and claimed_offset <= live_size
            stat_matches_cursor = (
                int(cursor.get("source_size", -1)) == live_size
                and int(cursor.get("source_mtime_ns", -1))
                == source_stat.st_mtime_ns
            )
            if cursor_proven and not stat_matches_cursor:
                prefix_digest = _prefix_digest(source.path, claimed_offset)
                cursor_proven = prefix_digest.hexdigest() == claimed_hash
        starting_extent = cursor if cursor_proven else {}
        observed = int(starting_extent.get("observed_complete_offset", 0))
        rewind = int(starting_extent.get("rewind_offset", 0))
        rewind_turn = int(starting_extent.get("rewind_turn_index", 0))
        rewritten = cursor is not None and not cursor_proven
        if rewritten:
            # Source was rewritten under us: the offset this cursor claims
            # no longer describes this file's bytes. Restart at zero rather
            # than resume against content that has moved. Nothing is cleared
            # here: the first write under the lock, from rewind 0, replaces
            # every old row of this key in one transaction with its cursor,
            # so a call stopped before it keeps the older text searchable.
            prefix_digest = None
            observed = 0
            rewind = 0
            rewind_turn = 0
            starting_extent = {}
        # No cursor for this file's key, but one for an older file under its path: a file put in its place. It is
        # read from 0 like any new key, and its first write takes the older file's rows away in the same
        # transaction. Only on this fresh start, never on a step that goes on from a cursor.
        replaced_keys = _replaced_source_keys(db, source, key) if cursor is None else ()
        replaces = rewritten or bool(replaced_keys)

        if prefix_digest is None and not observed:
            prefix_digest = hashlib.sha256()

        if replaces and live_size == 0:
            # Cut to nothing: no slice will ever come, so the old rows go now, under the lock.
            lock_fd = _acquire_build_lock(index_dir.parent, timeout=0)
            if lock_fd is None:
                return QueryFreshnessResult(
                    state=QueryFreshnessState.BUSY,
                    session_id=source.session_id,
                    source_path=source.path,
                    source_key=key,
                    observed_complete_offset=0,
                    live_bytes=live_size,
                    remaining_bytes=0,
                    wall_seconds=time.monotonic() - started,
                    cut_short=True,
                    reason="build_lock",
                    earlier_text_answers=True,
                )
            try:
                _replace_with_nothing(
                    db, source, key,
                    size=0,
                    mtime_ns=source_stat.st_mtime_ns,
                    now=now,
                    suppresses_base=False,
                    retire_other_generations=False,
                    retire_source_keys=replaced_keys,
                )
            finally:
                _release_build_lock(lock_fd)
            return QueryFreshnessResult(
                state=QueryFreshnessState.REFRESHED,
                session_id=source.session_id,
                source_path=source.path,
                source_key=key,
                observed_complete_offset=0,
                live_bytes=live_size,
                index_changed=True,
                remaining_bytes=0,
                wall_seconds=time.monotonic() - started,
            )

        index_changed = False
        healed = None
        if (
            cursor_proven
            and not cursor.get("turn_numbers_proven")
            and _heal_fits(live_size, policy)
            and time.monotonic() - started < policy.wall_seconds
        ):
            # Under the build lock, like this loop's other writes. Held elsewhere: no heal this call, and the
            # loop below answers as it would without one.
            lock_fd = _acquire_build_lock(index_dir.parent, timeout=0)
            if lock_fd is not None:
                try:
                    # The size asked again under the lock: the heal reads no more than this.
                    heal_stat = source.path.stat()
                    healed = _heal_turn_numbers(
                        db, source, key,
                        size=heal_stat.st_size,
                        mtime_ns=heal_stat.st_mtime_ns,
                        policy=policy,
                        started=started,
                        now=now,
                        suppresses_base=False,
                        base_requires_suppression=False,
                    )
                finally:
                    _release_build_lock(lock_fd)
            if healed is not None:
                starting_extent, prefix_digest = healed
                observed = starting_extent["observed_complete_offset"]
                rewind = starting_extent["rewind_offset"]
                rewind_turn = starting_extent["rewind_turn_index"]
                index_changed = True
        # A step that goes on from an unproven cursor keeps it unproven; only a read from byte 0 proves the numbers.
        numbers_proven = not observed or bool(starting_extent.get("turn_numbers_proven"))

        if observed >= live_size:
            return QueryFreshnessResult(
                state=QueryFreshnessState.REFRESHED if healed else QueryFreshnessState.CURRENT,
                session_id=source.session_id,
                source_path=source.path,
                source_key=key,
                observed_complete_offset=observed,
                live_bytes=live_size,
                index_changed=index_changed,
                remaining_bytes=0,
                wall_seconds=time.monotonic() - started,
            )

        if prefix_digest is None:
            prefix_digest = _prefix_digest(source.path, observed)

        indexed_bytes = 0
        indexed_chunks = 0
        reason = ""
        names = _TurnNames(db, source.session_id)
        while observed < live_size:
            if indexed_bytes >= policy.byte_cap:
                reason = "byte_cap"
                break
            if time.monotonic() - started >= policy.wall_seconds:
                reason = "wall_cap"
                break

            lock_fd = _acquire_build_lock(index_dir.parent, timeout=0)
            if lock_fd is None:
                reason = "build_lock"
                break
            try:
                remaining_cap = min(
                    policy.byte_cap - indexed_bytes,
                    live_size - observed,
                )
                allowance = min(policy.step_bytes, remaining_cap)
                hard_end = observed + remaining_cap
                end = _complete_end(
                    source.path,
                    observed,
                    observed + allowance,
                    hard_end,
                )
                if end <= observed:
                    # A record not fitting in what's LEFT of this call's cap
                    # (indexed_bytes > 0: we already made progress, we just
                    # ran low) is the ordinary byte_cap stop, one iteration
                    # later than the top-of-loop check catches it. Only a
                    # record that does not fit with the FULL cap available
                    # (indexed_bytes == 0, the very first attempt this call)
                    # is a genuine single-record-exceeds-the-cap condition.
                    if indexed_bytes == 0:
                        reason = (
                            "record_exceeds_byte_cap"
                            if hard_end < live_size
                            else "incomplete_record"
                        )
                        if replaces:
                            # The new bytes give no first slice: the old rows still go, under this lock.
                            _replace_with_nothing(
                                db, source, key,
                                size=live_size,
                                mtime_ns=source_stat.st_mtime_ns,
                                now=now,
                                suppresses_base=False,
                                retire_other_generations=False,
                                retire_source_keys=replaced_keys,
                            )
                            index_changed = True
                    else:
                        reason = "byte_cap"
                    break

                try:
                    chunks = _parse_slice(
                        source,
                        start=rewind,
                        end=end,
                        turn_index=rewind_turn,
                    )
                except ValueError:
                    if replaces and indexed_bytes == 0:
                        _replace_with_nothing(
                            db, source, key,
                            size=live_size,
                            mtime_ns=source_stat.st_mtime_ns,
                            now=now,
                            suppresses_base=False,
                            retire_other_generations=False,
                            retire_source_keys=replaced_keys,
                        )
                        index_changed = True
                    raise
                names.settle(chunks)
                next_rewind = chunks[-1].byte_offset if chunks else end
                next_turn = _first_part_turn(chunks, next_rewind, rewind_turn)
                projected = _latest_projected_timestamp(
                    chunks,
                    str(starting_extent.get("latest_projected_timestamp", "")),
                )
                stamp = now.astimezone(timezone.utc).isoformat()
                with source.path.open("rb") as stream:
                    stream.seek(observed)
                    prefix_digest.update(stream.read(end - observed))
                db.replace_query_tail(
                    source_key=key,
                    session_id=source.session_id,
                    rewind_offset=rewind,
                    chunks=chunks,
                    cursor={
                        "transcript_path": str(source.path),
                        "observed_complete_offset": end,
                        "rewind_offset": next_rewind,
                        "rewind_turn_index": next_turn,
                        "source_size": live_size,
                        "source_mtime_ns": source_stat.st_mtime_ns,
                        "observed_prefix_sha256": prefix_digest.hexdigest(),
                        "suppresses_base": False,
                        "turn_numbers_proven": numbers_proven,
                        "latest_projected_timestamp": projected,
                        "last_attempt_at": stamp,
                        "last_success_at": stamp,
                    },
                    retire_source_keys=() if indexed_bytes else replaced_keys,
                )
                indexed_bytes += end - observed
                indexed_chunks += len(chunks)
                index_changed = True
                observed = end
                rewind = next_rewind
                rewind_turn = next_turn
                starting_extent = db.load_query_tail_cursor(key) or starting_extent
            finally:
                _release_build_lock(lock_fd)

            if build_lock_has_waiter(index_dir.parent):
                # Releasing and immediately re-acquiring in the same tight
                # loop wins the race against a poller almost every time (the
                # gap between release and re-acquire is microseconds; a
                # waiter polling every 0.5s rarely lands inside it) --
                # measured: a real _acquire_build_lock(timeout=15) waiter
                # never got in during a 200 MB chunked call. Checking the
                # waiting marker right after release and stopping here lets
                # a genuine waiter (a foreground build, recall_build) win
                # the very next attempt instead of losing to this call's own
                # remaining wall budget.
                reason = "build_lock_yield"
                break

        remaining = live_size - observed
        complete = remaining == 0
        if indexed_bytes == 0 and reason == "build_lock":
            # No chunk in this call ever got the lock -- the honest state
            # is the same BUSY this function returned before any resume
            # logic ran, just now carrying the resumed offset too (a prior
            # call's progress is real information, not a reason to hide it
            # behind a bare BUSY).
            return QueryFreshnessResult(
                state=QueryFreshnessState.BUSY,
                session_id=source.session_id,
                source_path=source.path,
                source_key=key,
                observed_complete_offset=observed,
                live_bytes=live_size,
                remaining_bytes=remaining,
                wall_seconds=time.monotonic() - started,
                cut_short=True,
                reason=reason,
                earlier_text_answers=replaces,
            )
        return QueryFreshnessResult(
            state=(
                QueryFreshnessState.REFRESHED
                if complete
                else QueryFreshnessState.PARTIAL
            ),
            session_id=source.session_id,
            source_path=source.path,
            source_key=key,
            observed_complete_offset=observed,
            live_bytes=live_size,
            indexed_now_bytes=indexed_bytes,
            indexed_now_chunks=indexed_chunks,
            index_changed=index_changed,
            remaining_bytes=remaining,
            wall_seconds=time.monotonic() - started,
            cut_short=not complete,
            reason=reason,
        )
    except Exception as exc:
        known_observed = locals().get("observed")
        known_indexed_bytes = locals().get("indexed_bytes", 0)
        known_indexed_chunks = locals().get("indexed_chunks", 0)
        return QueryFreshnessResult(
            state=QueryFreshnessState.ERROR,
            session_id=source.session_id,
            source_path=source.path,
            source_key=key,
            observed_complete_offset=known_observed,
            live_bytes=live_size,
            indexed_now_bytes=known_indexed_bytes,
            indexed_now_chunks=known_indexed_chunks,
            index_changed=bool(locals().get("index_changed", False)),
            remaining_bytes=(
                live_size - known_observed
                if isinstance(known_observed, int)
                else None
            ),
            wall_seconds=time.monotonic() - started,
            cut_short=True,
            reason=error_reason(exc),
        )
    finally:
        if db is not None:
            db.close()


def oversize_transcripts(
    transcript_dirs: list[Path], ceiling: int | None = None
) -> list[Path]:
    """List .jsonl files over the oversize ceiling across the given dirs.

    Mirrors ``build_index``'s own ``stat.st_size > ceiling`` check exactly
    (same env-overridable default) so this function and the build's own
    skip decision can never disagree about which files are oversize.
    """
    if ceiling is None:
        from synapt.recall.core import _max_transcript_file_bytes

        ceiling, _warning = _max_transcript_file_bytes()
    found: list[Path] = []
    for transcript_dir in transcript_dirs:
        for filepath in sorted(transcript_dir.glob("*.jsonl")):
            try:
                if filepath.stat().st_size > ceiling:
                    found.append(filepath)
            except OSError:
                continue
    return found


#: Wall-governed, not byte-governed: the catchup path's whole point is to
#: make as much progress as the wall budget allows, so a byte_cap anywhere
#: near QueryFreshnessPolicy's live-session-tail default (32 MiB) silently
#: throttles convergence to a fraction of what the wall budget below would
#: otherwise finish (measured: with the class default, 33.5 MB per call
#: regardless of a 20s wall budget -- 112 session starts to finish a
#: 3.5 GB file that a lifted cap finishes in one).
OVERSIZE_CATCHUP_BYTE_CAP = 10**12

#: Env-overridable: the fix-forward target is finishing the motivating
#: multi-GB file in one detached catchup run. Safe to be this generous
#: because the build lock is released and re-acquired per chunk inside
#: index_oversize_source, not held for the whole span -- a foreground
#: build or `recall_build` interleaves rather than waiting out 10 minutes.
DEFAULT_OVERSIZE_CATCHUP_WALL_SECONDS = 600.0


def _oversize_catchup_wall_seconds() -> tuple[float, str | None]:
    from synapt.recall.core import _int_env_override

    value, warning = _int_env_override(
        "SYNAPT_OVERSIZE_CATCHUP_WALL_SECONDS",
        int(DEFAULT_OVERSIZE_CATCHUP_WALL_SECONDS),
    )
    return float(value), warning


def catchup_oversize_transcripts(
    project_dir: Path,
    index_dir: Path,
    *,
    overall_wall_seconds: float | None = None,
    per_call_policy: QueryFreshnessPolicy | None = None,
    ceiling: int | None = None,
    byte_cap: int | None = None,
) -> list[QueryFreshnessResult]:
    """Make budgeted progress on every oversize transcript, one catchup step.

    R3.1 (data growth): the ``cmd_catchup`` step this drives from. Spends up
    to ``overall_wall_seconds`` total across however many oversize files
    exist, so one session-start catchup invocation makes SOME progress on
    each rather than exhausting its whole budget on the first file found
    and starving the rest. A file already fully caught up
    (``remaining_bytes == 0``) costs one cheap stat + cursor read and moves
    on. Never raises: a per-file error is captured in that file's own
    ``QueryFreshnessResult`` (state=ERROR) so one bad file cannot stop
    progress on the others.

    Wall-governed, not byte-governed (see ``OVERSIZE_CATCHUP_BYTE_CAP``):
    each file's per-call policy lifts byte_cap so only the wall budget
    below bounds progress, unless the caller passes its own
    ``per_call_policy`` explicitly.
    """
    from synapt.recall.core import project_transcript_dirs

    if overall_wall_seconds is None:
        overall_wall_seconds, warning = _oversize_catchup_wall_seconds()
        if warning:
            print(f"[synapt] {warning}")

    started = time.monotonic()
    results: list[QueryFreshnessResult] = []
    transcript_dirs = project_transcript_dirs(project_dir)
    for filepath in oversize_transcripts(transcript_dirs, ceiling=ceiling):
        remaining_budget = overall_wall_seconds - (time.monotonic() - started)
        if remaining_budget <= 0:
            break
        try:
            stat = filepath.stat()
        except OSError as exc:
            results.append(
                QueryFreshnessResult(
                    state=QueryFreshnessState.ERROR,
                    source_path=filepath,
                    reason=f"source_stat:{type(exc).__name__}",
                )
            )
            continue
        source = CallerTranscript(
            session_id=filepath.stem,
            path=filepath,
            mtime=stat.st_mtime,
            size=stat.st_size,
        )
        policy = per_call_policy or QueryFreshnessPolicy(
            age_threshold_seconds=0,
            byte_trigger=0,
            byte_cap=byte_cap if byte_cap is not None else OVERSIZE_CATCHUP_BYTE_CAP,
            wall_seconds=min(remaining_budget, overall_wall_seconds),
        )
        results.append(index_oversize_source(index_dir, source, policy=policy))
    return results


def format_query_freshness(
    result: QueryFreshnessResult, call_wall_seconds: float | None = None,
) -> str:
    """Render one stable, caller-scoped freshness line.

    refresh_wall times only the caller-tail refresh; call_wall, when given,
    times the whole tool call the line closes.
    """
    parts = [f"Freshness: {result.state.value}"]
    if result.session_id:
        parts.append(f"session={session_label(result.session_id)}")
    parts.extend(
        [
            "indexed_through=" + (
                str(result.observed_complete_offset)
                if result.observed_complete_offset is not None
                else "unknown"
            ),
            "live_bytes=" + (
                str(result.live_bytes)
                if result.live_bytes is not None
                else "unknown"
            ),
            (
                f"indexed_now={result.indexed_now_bytes}B/"
                f"{result.indexed_now_chunks}chunks"
            ),
            f"refresh_wall={result.wall_seconds:.3f}s",
            *(
                [f"call_wall={call_wall_seconds:.3f}s"]
                if call_wall_seconds is not None
                else []
            ),
            "remaining=" + (
                f"{result.remaining_bytes}B"
                if result.remaining_bytes is not None
                else "unknown"
            ),
            f"cut_short={'true' if result.cut_short else 'false'}",
        ]
    )
    if result.packed_segments:
        parts.append(f"packed={result.packed_segments} segments")
    if result.reason:
        parts.append(f"reason={result.reason}")
    if result.earlier_text_answers:
        parts.append(
            "(the file was rewritten: indexed_through=0 of the new text, "
            "and search still answers from the earlier text)"
        )
    return " ".join(parts)

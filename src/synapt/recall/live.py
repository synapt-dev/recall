"""Live transcript search — search the current session's transcript on-the-fly.

The recall index only covers archived sessions.  This module extends
``recall_search`` with results from the *live* transcript that Claude Code is
actively writing, making the current session instantly searchable without
waiting for ``SessionEnd`` to archive and index it.

Key design decisions:
- **Never the whole file on a search**: a running chat grows every turn, so a
  whole parse cached by size missed at every call, a minute and more on a large chat.
  ``_get_live_chunks`` keeps that whole parse for callers that want it.
- **Simple TF + coverage scoring**: BM25 IDF statistics require a corpus; the
  live session is too small for meaningful IDF.  A sublinear TF score with a
  multi-term coverage bonus works well for <100 chunks.
- **min_score gate**: live results are only prepended when they are genuinely
  relevant.  A weak single-keyword mention in a passing sentence should not
  push the current session to the top of every search.
- **The index is asked first**: before anything is parsed, the store says up
  to which byte it holds the running chat (the query-tail cursor or a build).
  Only the end after that byte is read, newest first, under a byte and a time
  limit; a matching line's turn goes through the same parser as a build. Of a
  turn whose start the index holds, only the lines after its byte are shown, so
  no line stands twice.
"""

from __future__ import annotations

import json
import math
import re
import threading
import time
from collections import Counter
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Callable

if TYPE_CHECKING:
    from synapt.recall.core import TranscriptChunk, TranscriptIndex

import logging

from synapt._models._utils import error_reason
from synapt.recall.bm25 import _search_tokens, _tokenize, a_to_z_part
from synapt.recall.journal import extract_session_id, latest_transcript_path
from synapt.recall.storage import _FTS_STOP_WORDS

logger = logging.getLogger("synapt.recall.live")


# ---------------------------------------------------------------------------
# Cache
# ---------------------------------------------------------------------------

@dataclass
class _LiveCache:
    """Single-entry cache keyed by (path, file_size)."""
    path: str = ""
    file_size: int = -1
    session_id: str = ""
    chunks: list[TranscriptChunk] = field(default_factory=list)


# Process-wide singleton: holds the single most-recently-accessed transcript.
# Correct for single-project MCP server use (the common case).  Multi-project
# callers will always miss the cache (different path each call), which is safe
# but inefficient.  The path comparison in _get_live_chunks is the key.
_cache = _LiveCache()
_cache_lock = threading.Lock()


def _get_live_chunks(transcript_path: str) -> tuple[str, list[TranscriptChunk]]:
    """Return (session_id, chunks) for the live transcript, using the cache.

    Re-parses only when the file has grown since the last call.
    Thread-safe: the lock makes the cache-miss check and update atomic so
    concurrent callers block rather than triggering redundant parses.
    """
    # Declared global so the cache update (a reference replacement, not an
    # attribute mutation) is visible to all callers via the module name.
    global _cache
    # parse_transcript is imported lazily to keep module load order
    # unambiguous.  live.py → journal.py → core.py is a one-way chain;
    # importing core at the top of live.py would work at runtime, but the
    # TYPE_CHECKING guard already covers type annotations, and the deferred
    # import documents that we only need parse_transcript at call time.
    from synapt.recall.core import parse_transcript
    from synapt.recall.codex import is_codex_transcript, parse_codex_transcript

    try:
        size = Path(transcript_path).stat().st_size
    except OSError:
        return "", []

    with _cache_lock:
        if _cache.path == transcript_path and _cache.file_size == size:
            return _cache.session_id, _cache.chunks

        # Cache miss — re-parse under the lock.
        # Guard against the file disappearing between stat() and open()
        # (e.g., transcript archived and deleted mid-search), and against
        # any parse error (UnicodeDecodeError, MemoryError, etc.) from a
        # malformed transcript.  search_live_transcript also wraps this call
        # in a broad except, but this inner guard keeps _get_live_chunks
        # self-contained and safe for any future caller that lacks one.
        try:
            session_id = extract_session_id(transcript_path)
            path_obj = Path(transcript_path)
            if is_codex_transcript(path_obj):
                chunks = parse_codex_transcript(path_obj)
            else:
                chunks = parse_transcript(path_obj)
        except Exception:
            return "", []

        # Replace the singleton in one reference assignment so the cache is
        # never partially-updated.  Four sequential attribute writes risk an
        # inconsistent state (e.g. path matches but chunks is stale) if an
        # async exception (MemoryError) fires between them.  A single name
        # binding is effectively atomic under CPython's GIL.
        _cache = _LiveCache(
            path=transcript_path,
            file_size=size,
            session_id=session_id,
            chunks=chunks,
        )
        return session_id, chunks


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def _score_chunks(
    chunks: list[TranscriptChunk],
    query_tokens: list[str],
    tokens: Callable[[str], list[str]] = _search_tokens,
) -> list[tuple[int, float]]:
    """Score live chunks against query tokens.

    Returns (chunk_index, score) pairs sorted by score descending, excluding
    zero-score chunks.  Uses sublinear TF with a multi-term coverage bonus:

        score = tf_sum * (0.5 + 0.5 * coverage)

    where tf_sum = sum(1 + log(count)) for each matched query token and
    coverage = matched_terms / total_query_terms.

    Duplicate query tokens are deduplicated — "swift swift" is treated
    identically to "swift" (consistent with BM25 term-set semantics).
    """
    if not query_tokens or not chunks:
        return []

    scored: list[tuple[int, float]] = []
    query_set = set(query_tokens)

    for i, chunk in enumerate(chunks):
        if not chunk.text:
            continue

        # Build a frequency map once per chunk (O(n)) rather than calling
        # list.count() per query term (O(n * Q)).
        doc_tokens = tokens(chunk.text)
        if not doc_tokens:
            continue

        tf_map = Counter(doc_tokens)
        tf_sum = 0.0
        matched_terms = 0
        for qt in query_set:
            count = tf_map.get(qt, 0)
            if count:
                tf_sum += 1.0 + math.log(count)
                matched_terms += 1

        if matched_terms == 0:
            continue

        coverage = matched_terms / len(query_set)
        score = tf_sum * (0.5 + 0.5 * coverage)
        scored.append((i, score))

    scored.sort(key=lambda t: t[1], reverse=True)
    return scored


# ---------------------------------------------------------------------------
# Formatting
# ---------------------------------------------------------------------------

def _format_live_results(
    chunks: list[TranscriptChunk],
    scored: list[tuple[int, float]],
    max_chunks: int,
    max_tokens: int,
    not_indexed: bool = False,
    added: frozenset[int] = frozenset(),
) -> str:
    """Format top-K live chunks as a 'Current session context:' block.

    Token budget is approximate (chars // 4).  The first result chunk is
    always included regardless of budget, even when max_tokens=0 — the
    break guard (``len(lines) > 1``) is False on the first iteration so the
    chunk is emitted unconditionally.  Callers that need to suppress all
    output must pass an empty ``scored`` list or avoid calling this function;
    passing max_tokens=0 still emits one chunk.  For predictable multi-chunk
    output pass max_tokens ≥ 100.  (The ``recall_search`` call site guards
    ``live_budget > 0`` before calling ``search_live_transcript``.)


    Per-field truncation limits match core.py _format_results:
    user_text at 500 chars, assistant_text at 1500 chars,
    tool_content at 400 chars, files_touched at 5 items.
    """
    if not scored:
        return ""

    lines = ["Current session context:"]
    token_budget = max_tokens

    for idx, _score in scored[:max_chunks]:
        chunk = chunks[idx]
        ts = chunk.timestamp[:16].replace("T", " ") if chunk.timestamp else "now"
        # A turn read from the end has no number yet: the turns before it were not counted.
        where = "not indexed yet" if not_indexed else f"turn {chunk.turn_index}"
        if idx in added:
            where = "not indexed yet, lines added to a turn the index holds"
        header = f"--- [current session, {where}] {ts} ---"

        parts = [header]
        if chunk.user_text:
            ut = chunk.user_text[:500]
            if len(chunk.user_text) > 500:
                ut += "..."
            parts.append(f"User: {ut}")
        if chunk.assistant_text:
            asst = chunk.assistant_text[:1500]
            if len(chunk.assistant_text) > 1500:
                asst += "..."
            parts.append(f"Assistant: {asst}")
        if chunk.files_touched:
            parts.append(f"[Files: {', '.join(chunk.files_touched[:5])}]")
        if chunk.tool_content:
            tc = chunk.tool_content[:400]
            if len(chunk.tool_content) > 400:
                tc += "..."
            parts.append(f"[Tools: {tc}]")

        block = "\n".join(parts)
        block_tokens = len(block) // 4
        # First iteration: len(lines) == 1 (only the header) so len(lines) > 1
        # is False — the first chunk is always emitted regardless of budget.
        # Subsequent iterations: len(lines) > 1, so the budget gate applies.
        if token_budget - block_tokens < 0 and len(lines) > 1:
            break
        lines.append(block)
        token_budget -= block_tokens

    return "\n".join(lines) if len(lines) > 1 else ""


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

# How much of the running chat's end that is not indexed yet one search reads, and for how long.
TAIL_SCAN_BYTES = 64 * 1024 * 1024
TAIL_SCAN_SECONDS = 1.0
# The turns a scan parses before it stops: newest first, so these are the newest that match.
TAIL_SCAN_TURNS = 24
_BLOCK = 1024 * 1024
# The line ending at the indexed byte is read back this far; a longer one leaves the byte untrusted.
_LINE_CHECK = 1024 * 1024
# Around a matching line the parse begins this far back, and goes back further while it cuts a turn.
_TURN_BACK = 256 * 1024
_TURN_BACK_MAX = 8 * 1024 * 1024
_TURN_FORWARD = 256 * 1024


@dataclass
class _TailScan:
    chunks: list = field(default_factory=list)
    # Set when a limit stopped the scan before the indexed byte: the time of the oldest line it read.
    looked_back_to: str | None = None
    # Lines added after the indexed byte to a turn the index holds: their parts begin at that byte.
    added_at: int | None = None
    # Set when a line matched and its turn was not opened: the turn limit or the time limit came first.
    left_unopened: bool = False


def _line_session(line: bytes) -> str | None:
    try:
        entry = json.loads(line)
    except (json.JSONDecodeError, UnicodeDecodeError):
        return None
    if not isinstance(entry, dict):
        return None
    payload = entry.get("payload")
    sid = entry.get("sessionId") or (payload.get("id") if isinstance(payload, dict) else None)
    return sid if isinstance(sid, str) else ""


def _line_time(line: bytes) -> str:
    try:
        entry = json.loads(line)
    except (json.JSONDecodeError, UnicodeDecodeError):
        return ""
    stamp = entry.get("timestamp") if isinstance(entry, dict) else None
    return stamp if isinstance(stamp, str) else ""


def _indexed_through(index, session_id: str, path: Path, size: int) -> int | None:  # noqa: ANN001
    """The byte of the running chat up to which the store holds it, or None when that cannot be told or trusted.

    Asked before anything is parsed. The query-tail cursor counts only when it is bound to this very file
    (session, path, device and inode) and the file is not shorter than the cursor saw; a build's extent only
    when its turns came from this path. The line ending at the byte must be whole and of this session, or
    the file was replaced under the same name and the byte is not trusted.
    """
    from synapt.recall.core import TranscriptIndex
    from synapt.recall.storage import query_tail_source_key

    if not isinstance(index, TranscriptIndex) or index._db is None:
        return None
    db = index._db
    ends = []
    cursor = db.load_query_tail_cursor_for_session(session_id)
    if cursor is not None:
        if cursor.get("source_key") != query_tail_source_key(session_id, path):
            return None
        if int(cursor.get("source_size", 0)) > size:
            return None
        ends.append(int(cursor["observed_complete_offset"]))
    extent = db.session_indexed_extent(session_id)
    if extent is not None:
        try:
            same = Path(extent["transcript_path"]).resolve() == path.resolve()
        except OSError:
            same = False
        if not same and cursor is None:
            return None
        if same:
            ends.append(int(extent["observed_complete_offset"]))
    if not ends:
        return None
    end = max(ends)
    if end > size:
        return None
    if end:
        with path.open("rb") as stream:
            stream.seek(max(0, end - _LINE_CHECK))
            before = stream.read(end - max(0, end - _LINE_CHECK))
        if not before.endswith(b"\n"):
            return None
        last = before[:-1].rsplit(b"\n", 1)[-1]
        if _line_session(last) not in (session_id, ""):
            return None
    return end


def _word_forms(query: str) -> list[list[bytes]]:
    """For each query word, the byte forms a line holding it holds: a prefix of each stem, plain and JSON-escaped.

    Stop words are left out, as the index's search leaves them out, unless nothing else is left. A line is
    lowered as bytes, which lowers a to z alone, so a word beyond them is looked for capitalised and in
    capitals too.
    """
    words = re.findall(r"\w+", query.lower())
    words = [w for w in words if w not in _FTS_STOP_WORDS] or words
    groups = []
    for word in dict.fromkeys(words):
        forms = set()
        for stem in _tokenize(word) or [word]:
            form = stem[:-1] if len(stem) > 3 else stem
            for spelled in {form} if form.isascii() else {form, form.capitalize(), form.upper()}:
                forms.add(spelled.encode("utf-8"))
                forms.add(json.dumps(spelled)[1:-1].lower().encode("ascii"))
        forms.discard(b"")
        if forms:
            groups.append(sorted(forms))
    return groups


def _parse_window(path: Path, start: int, end: int, session_id: str) -> list:
    """The same parser and the same leaving-out and masking as a build, on bytes start..end."""
    if path.name.startswith("rollout-"):
        from synapt.recall.codex import parse_codex_transcript

        return parse_codex_transcript(
            path, start_offset=start, stop_offset=end, session_id_override=session_id,
        )
    from synapt.recall.core import parse_transcript

    return parse_transcript(path, start_offset=start, stop_offset=end, session_id_override=session_id)


def _line_start(stream, offset: int, floor: int) -> int:  # noqa: ANN001
    """The start of the line holding byte *offset*, not below *floor*."""
    pos = offset
    while pos > floor:
        lo = max(floor, pos - 64 * 1024)
        stream.seek(lo)
        cut = stream.read(pos - lo).rfind(b"\n")
        if cut >= 0:
            return lo + cut + 1
        pos = lo
    return floor


def _turn_at(path: Path, stream, hit: int, floor: int, end: int, session_id: str):  # noqa: ANN001, ANN201
    """The parsed parts of the turn holding the line at *hit*, or [] when that turn cannot be found whole.

    The parse begins a little before the line and goes back further while the turn it finds begins at the
    window's edge (it may begin before). A turn that began before the indexed byte *floor* is parsed from
    *floor* only: its parts hold just the lines the index does not, and begin at *floor*.
    """
    back = _TURN_BACK
    stream.seek(min(end, hit + _TURN_FORWARD))
    stream.readline()
    stop = min(end, stream.tell())
    while True:
        start = _line_start(stream, max(floor, hit - back), floor)
        parts = [c for c in _parse_window(path, start, stop, session_id)
                 if c.byte_offset <= hit < c.byte_offset + max(c.byte_length, 1)]
        if not parts:
            return []
        first = min(c.byte_offset for c in parts)
        if first > start:
            return parts
        # The turn begins at the window's edge: a real turn there starts with what the person said. (Only its
        # first part: a later part of a split turn carries a context line even when the turn was cut.)
        whole = bool(next(c for c in parts if c.byte_offset == first).user_text)
        if whole or (start == floor and floor > 0):
            return parts
        if start == floor or back >= _TURN_BACK_MAX:
            return []
        back *= 4


def _turn_time(path: Path, stream, floor: int, session_id: str) -> str:  # noqa: ANN001
    """The time of the turn running across the indexed byte *floor*, read from that turn's start ("" if not found).

    The index shows that turn under this time; the lines added to it are shown under the same one.
    """
    back = _TURN_BACK
    while True:
        start = _line_start(stream, max(0, floor - back), 0)
        parts = _parse_window(path, start, floor, session_id)
        if parts:
            last = max(c.byte_offset for c in parts)
            first = next(c for c in parts if c.byte_offset == last)
            if last > start or first.user_text or start == 0:
                return first.timestamp
        if start == 0 or back >= _TURN_BACK_MAX:
            return ""
        back *= 4


def _scan_tail(path: Path, floor: int, size: int, query: str, session_id: str) -> _TailScan:
    """Read the chat from its end back to *floor* under TAIL_SCAN_BYTES, then open the turns that match best.

    First the lines holding a query word are collected, each with the number of different words it holds.
    Then their turns are parsed, most words first and newest first among equals, up to TAIL_SCAN_TURNS.
    Both steps end by TAIL_SCAN_SECONDS; what a limit left out is said. A last line not written whole yet is
    left out.
    """
    scan = _TailScan()
    groups = _word_forms(query)
    if not groups:
        return scan
    forms = [f for group in groups for f in group]
    started = time.monotonic()
    # Reading has the first part of the time, so that there is time left to open what it found.
    read_by, deadline = started + TAIL_SCAN_SECONDS * 0.6, started + TAIL_SCAN_SECONDS
    hits: list[tuple[int, int]] = []  # (different words on the line, its offset)
    seen: set[int] = set()
    with path.open("rb") as stream:
        # The end of the last whole line: a line still being written, however long, is left out.
        end = _line_start(stream, size, floor)
        # oldest: the start of the oldest whole line read so far.
        pos, carry, read, oldest = end, b"", 0, end
        while pos > floor:
            # The limits stop it once one whole line is read, so the line below can name a time.
            if (read >= TAIL_SCAN_BYTES or time.monotonic() >= read_by) and oldest < end:
                stream.seek(oldest)
                scan.looked_back_to = _line_time(stream.readline()) or "?"
                break
            lo = max(floor, pos - _BLOCK)
            stream.seek(lo)
            buf = stream.read(pos - lo) + carry
            read += pos - lo
            # The first line of a block may begin in the block before; it is read with that one. (The carry keeps
            # that line's own end, so every block read after the first holds a line end.)
            cut = buf.find(b"\n") + 1 if lo > floor else 0
            carry, body, base = buf[:cut], buf[cut:], lo + cut
            pos = lo
            if body:
                oldest = base
            low = body.lower()
            if not any(f in low for f in forms):
                continue
            at = 0
            for line in low.split(b"\n"):
                held = sum(any(f in line for f in group) for group in groups)
                if held:
                    hits.append((held, base + at))
                at += len(line) + 1

        hits.sort(key=lambda h: (-h[0], -h[1]))
        opened = 0

        def covered(hit: int) -> bool:
            return any(c.byte_offset <= hit < c.byte_offset + max(c.byte_length, 1) for c in scan.chunks)

        for i, (_, hit) in enumerate(hits):
            if covered(hit):
                continue
            # One turn is opened whatever the clock says.
            if len(seen) >= TAIL_SCAN_TURNS or (opened and time.monotonic() >= deadline):
                scan.left_unopened = any(not covered(later) for _, later in hits[i:])
                break
            opened += 1
            # Every part of a split turn carries the turn's start; a turn met twice is kept once.
            parts = [p for p in _turn_at(path, stream, hit, floor, end, session_id) if p.byte_offset not in seen]
            if parts and floor and parts[0].byte_offset == floor and not parts[0].user_text:
                # The added lines alone, under the turn's own time: every line before the byte is the index's,
                # the request too (a later part of a split turn would carry it as a context line).
                scan.added_at = floor
                when = _turn_time(path, stream, floor, session_id)
                parts = [replace(p, user_text="", timestamp=when) for p in parts]
            seen.update(p.byte_offset for p in parts)
            scan.chunks.extend(parts)
    return scan


def search_live_transcript(
    query: str,
    index: TranscriptIndex | None = None,
    max_chunks: int = 3,
    max_tokens: int = 500,
    min_score: float = 1.0,
    after: str | None = None,
    before: str | None = None,
) -> str:
    """Search the end of the current session's live transcript that the index does not hold yet.

    Returns a formatted 'Current session context:' block, or an empty string
    when:
    - no live transcript exists for this project
    - the index holds the session and cannot say up to which byte
    - no chunks score above min_score (avoids weak keyword coincidences
      dominating the result when the current session barely touches the topic)

    The index is asked first; only what lies after its byte is read, newest
    first, under TAIL_SCAN_BYTES and TAIL_SCAN_SECONDS. When a limit stops the
    read, the block says how far back it looked; when matching lines were left
    unopened, it says that.

    Args:
        query: Natural language query or keywords.
        index: The loaded TranscriptIndex. Asked up to which byte it holds the
               running chat; ``None`` reads the chat from its end to its start.
        max_chunks: Maximum number of live chunks to include.
        max_tokens: Approximate token budget for the returned block.  The
                    first result chunk is always included regardless of budget.
        min_score: Minimum TF-coverage score for a chunk to qualify.
                   Defaults to 1.0, which requires either all query terms to
                   match or a single term with count ≥ 2.  Set to 0 to
                   disable.
        after: Only turns at or after this date (ISO 8601), as for the index.
        before: Only turns before this date (ISO 8601), as for the index.
    """
    transcript_path = latest_transcript_path()
    if not transcript_path:
        return ""

    from synapt.recall.core import TranscriptIndex, _parse_chunk_timestamp

    path = Path(transcript_path)
    known: set[str] = set()
    try:
        size = path.stat().st_size
        session_id = extract_session_id(transcript_path)
        sessions = getattr(index, "sessions", None) if index is not None else None
        in_index = bool(sessions is not None and session_id and session_id in sessions)
        floor = 0
        if in_index:
            if not isinstance(index, TranscriptIndex):
                # Nothing to ask up to which byte, nor which turns: the index shows this chat, as before.
                return ""
            floor = _indexed_through(index, session_id, path, size)
            if floor is None:
                # The byte is not trusted (no store, a shorter or replaced file): read from the start, newest
                # first, and leave out every turn the index holds by its time.
                floor = 0
                known = {c.timestamp for c in index.chunks if c.session_id == session_id and c.timestamp}
        scan = _scan_tail(path, floor, size, query, session_id)
    except Exception as exc:
        # Live search must never surface as an MCP tool error — degrade gracefully.
        # WARNING (not DEBUG) so silent failures are visible in server logs without
        # being exposed to the Claude UI as a tool error.
        # No traceback: an error's text can quote a stored value, and a command prints this warning.
        logger.warning("Live transcript scan failed — live search disabled for this query: %s",
                       error_reason(exc))
        return ""

    # The caller's dates hold for these turns as for the index's: a turn with no time is outside any bound.
    low, high = _parse_chunk_timestamp(after or ""), _parse_chunk_timestamp(before or "")

    def allowed(chunk) -> bool:  # noqa: ANN001
        if chunk.timestamp in known:
            return False
        if low is None and high is None:
            return True
        when = _parse_chunk_timestamp(chunk.timestamp or "")
        return when is not None and (low is None or when >= low) and (high is None or when < high)

    chunks = [c for c in scan.chunks if allowed(c)]

    # "release ... release." are two words to _tokenize and one to _search_tokens: a chunk keeps the higher
    # score, so that none falls under min_score because the end of a sentence now counts as the same word.
    best: dict[int, float] = {}
    # The same for a question of which one English word stands in the chunk and the rest is in another alphabet.
    for tokens in (_tokenize, _search_tokens):
        for asked in dict.fromkeys((query, a_to_z_part(query))):
            for i, score in _score_chunks(chunks, tokens(asked), tokens):
                best[i] = max(score, best.get(i, 0.0))
    scored = sorted(best.items(), key=lambda t: (-t[1], -chunks[t[0]].byte_offset))

    # Apply min_score gate: suppress weakly-relevant live context so it does
    # not create spurious recency bias when the current session only mentions
    # a query keyword in passing.
    if min_score > 0:
        scored = [(i, s) for i, s in scored if s >= min_score]

    looked = None
    if scan.looked_back_to is not None:
        when = scan.looked_back_to[:16].replace("T", " ")
        looked = f"(Not indexed yet: looked back to {when}; older lines of this chat were not read.)"
    added = frozenset(i for i, c in enumerate(chunks) if c.byte_offset == scan.added_at)
    if scan.left_unopened:
        unopened = ("(Not indexed yet: more lines of this chat match than were opened; "
                    "those holding the most of your words were opened first.)")
        looked = f"{looked}\n{unopened}" if looked else unopened
    block = _format_live_results(chunks, scored, max_chunks, max_tokens, not_indexed=True, added=added)
    if looked:
        return f"{block}\n{looked}" if block else f"Current session context:\n{looked}"
    return block

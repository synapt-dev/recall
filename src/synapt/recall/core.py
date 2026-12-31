"""synapt.recall — persistent conversational memory for Claude Code sessions.

Parses Claude Code transcript archives (.jsonl), chunks them into semantic
turn-level units, indexes them with BM25 (+optional embeddings), and enables
time-ordered retrieval of past session context.

Usage:
    from synapt.recall import parse_transcript, TranscriptIndex

    chunks = parse_transcript(Path("~/.claude/projects/.../session.jsonl"))
    index = TranscriptIndex(chunks)
    context = index.lookup("quality curve weighting", max_chunks=3)
"""

from __future__ import annotations

import contextlib
import hashlib
import itertools
import json
import logging
import math
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import unicodedata
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from synapt._models._utils import (
    MODEL_FETCH_HINT, ShownValueError, error_kind_line, error_reason, error_trace, sqlite_error_text,
)
from synapt.allowed import NotAllowed, _shown, allow, allowed, allowed_file, require_store_stays_inside
from synapt.no_capture import NO_AUTO_CAPTURE, CaptureStop, _git_top_holding, _no_capture_in
from synapt.no_capture import capture_stop as _capture_stop
from synapt.recall._transcript_line import read_entry
from synapt.recall.scrub import scrub_text, scrub_value

logger = logging.getLogger("synapt.recall")

from synapt.recall.bm25 import BM25, _search_tokens, _tokenize
from synapt.recall.hybrid import augment_query_for_intent, extract_entities
from synapt.recall.progress import ProgressLog, note, phase
from synapt.recall.storage import RecallDB, _any_word_tokens, _escape_fts_query, _escape_fts_tokens, _placed_after, _sentence_end_rows
from synapt.recall.vector_math import cosine_similarity
from synapt.recall.sharded_db import ShardedRecallDB
from synapt.ask_git import ask_git, main_checkout

# Multiplier for knowledge nodes whose content matches query entities
ENTITY_BOOST = 1.5

# Co-retrieval contradiction floor (companion fix to the public recall#683
# issue): a co-retrieved pair is a contradiction candidate only when its
# embedding cosine clears this — the measured bands from the
# knowledge-semantic work put an unrelated pair at 0.293 and a related pair
# at 0.416; 0.40 shares the same value the keyword-hit coverage gate uses.
# One floor gates both the queue insert and the search banner; each gate is
# its own check at its own site.
CO_RETRIEVAL_SIMILARITY_FLOOR = 0.40


def _pair_clears_floor(vec_a: list[float], vec_b: list[float]) -> bool:
    """The co-retrieval floor: cos(a, b) >= CO_RETRIEVAL_SIMILARITY_FLOOR.

    Uses the package's ONE cosine, which REFUSES a pair of different widths
    rather than truncating the dot product. Both vectors here come from one
    `emb_by_id` map, so a healthy store never reaches that refusal; a store
    carrying rows written by an older provider at another width is exactly the
    case it is there for, and a wrong floor verdict on a contradiction pair is
    worse than a loud error.
    """
    return cosine_similarity(vec_a, vec_b) >= CO_RETRIEVAL_SIMILARITY_FLOOR


# A fresh save names its closest earlier node only above this cosine. The co-retrieval floor (0.40) is far too
# loose for "every earlier node of the category": replayed on 120 sampled saves of a real 7,763-node store it
# named a node for 91% of saves, 41 per save on average, and no cosine threshold separates a contradiction from a
# restatement (the two real contradictions measured 0.614 and 0.673; the top hits at 0.70 and above were
# duplicates, updates and overlapping rules). 0.60 names a node for about a third of saves.
SAVE_NEIGHBOR_FLOOR = 0.60
# With no vector, a save names the earlier node sharing the most words when it shares at least this fraction
# of them (keyword jaccard). On made-up pairs in stores of 10 and 300 it named a negation or a changed value in
# 40 of 40 and a rule changed in other words in 0 of 20, and named a node for 14 of 20 unlike pairs. Between
# 0.30 and 0.40 the two stores picked the same nodes; at 0.15 the larger store picked wrong ones.
SAVE_NEIGHBOR_WORDS_FLOOR = 0.35
# The old words in the line are cut at this many characters.
SAVE_NEIGHBOR_QUOTE_CHARS = 160


def _quoted_line(text: str, limit: int = SAVE_NEIGHBOR_QUOTE_CHARS) -> str:
    """Stored words as one quoted line: breaks and control characters become spaces, cut at ``limit``.

    The reply reaches a model through the tool, so the old words must read as a quotation and never as
    more of the reply: on one line, and as a JSON string, where an inner quote mark is written \\" and
    cannot end the quotation.
    """
    text = "".join(" " if unicodedata.category(ch) in ("Cc", "Zl", "Zp") else ch for ch in text)
    text = " ".join(text.split())
    if len(text) > limit:
        text = text[: limit - 3].rstrip() + "..."
    return json.dumps(text, ensure_ascii=False)


def closest_save_neighbor_note(db, node, embedding) -> str:
    """The note a NEW save appends to its reply: the single closest earlier node, and how to flag it.

    Nothing is queued and nothing is written: this is a notice for the writer, who holds the context to
    judge in a moment whether the new note contradicts the old one. The pool is the active nodes of the
    same category, confidence 0.4 or more, not in the new node's lineage.

    A pool node that says the same words (``_same_fact``, the one rule by which the build and consolidate
    merge two facts) is a repeat: the note says so and to save with its id instead of adding a copy. Nothing
    else is ever called a repeat; a negation or a changed number shares nearly every word and is a change.

    Otherwise the note names the closest node as one that may conflict, with the exact ``recall_contradict``
    call that flags it and the node's words: with a vector, the highest cosine at or above
    ``SAVE_NEIGHBOR_FLOOR``; with none, the most shared words at or above ``SAVE_NEIGHBOR_WORDS_FLOOR``.

    Returns ``""`` with a vector and no node near it, a sentence saying which notes were compared and what a
    words-only check cannot see when there is no vector and none of them shares enough words, and otherwise one
    sentence as above.
    BEST-EFFORT: any failure returns ``""`` and never fails the save, which has already committed.
    """
    try:
        from synapt.recall.consolidate import _same_fact  # here: consolidate imports this module

        content = getattr(node, "content", "")
        new_id = getattr(node, "id", "")
        category = getattr(node, "category", "")
        new_lineage = getattr(node, "lineage_id", "") or ""
        new_tokens = set(_tokenize(content))
        if not new_id or not new_tokens:
            return ""
        pool = []
        for other in db.load_knowledge_nodes("active"):
            oid = other.get("id", "")
            if not oid or oid == new_id or other.get("category", "") != category:
                continue
            if other.get("confidence", 0) < 0.4:
                continue
            lid = other.get("lineage_id", "") or ""
            if lid and lid == new_lineage:
                continue
            pool.append(other)
        # With a vector, score the cosine FIRST (one dot product per node) and tokenize only the nodes near
        # the new text. Both lines need such a node, so the answer is the same, and tokenizing every node of a
        # large category was most of the cost: 0.66 s of 0.94 s for 4,966 nodes, where 4 cleared the floor.
        # A node with no stored vector is kept, since only the repeat line can name it.
        cos_by_id: dict[str, float] = {}
        if embedding is not None and pool:
            vecs = db.get_knowledge_embeddings_by_ids([p["id"] for p in pool])
            near = []
            for other in pool:
                vec = vecs.get(other["id"])
                if vec is None:
                    near.append(other)
                    continue
                cos = cosine_similarity(embedding, vec)
                if cos >= SAVE_NEIGHBOR_FLOOR:
                    cos_by_id[other["id"]] = cos
                    near.append(other)
            pool = near
        for other in pool:
            if _same_fact(content, other.get("content", "")):
                # Needs no vector: a save that repeats an earlier node's words is told so, whatever the embedding.
                return (
                    f"Existing node {other['id']} already says this; "
                    f"to change it, save with node_id='{other['id']}' instead of adding a copy."
                )
        best, best_score = None, -1.0
        if embedding is not None:
            for other in pool:
                cos = cos_by_id.get(other["id"])
                if cos is not None and cos > best_score:
                    best, best_score = other, cos
            if best is None:
                return ""
            how = f"cos {best_score:.2f}"
        else:
            for other in pool:
                other_tokens = set(_tokenize(other.get("content", "")))
                if not other_tokens:
                    continue
                shared = len(new_tokens & other_tokens) / len(new_tokens | other_tokens)
                if shared >= SAVE_NEIGHBOR_WORDS_FLOOR and shared > best_score:
                    best, best_score = other, shared
            if best is None:
                return (
                    f"None of the earlier notes it was compared with (category '{category}') shares "
                    f"{SAVE_NEIGHBOR_WORDS_FLOOR:.0%} of this note's words; without an embedding a rule changed in "
                    f"other words is not found."
                )
            how = f"{best_score:.0%} shared words; no embedding"
        return (
            f"Closest existing node: {best['id']} ({how}) may conflict with this note; if it does: "
            f"recall_contradict(action='flag', old_node_id='{best['id']}', claim='<what conflicts>'). "
            f"It says: {_quoted_line(best.get('content', ''))}"
        )
    except Exception as exc:  # noqa: BLE001 - best-effort: the save has already committed
        logging.getLogger("synapt.recall").debug("closest-node check failed: %s", error_trace(exc))
        return ""

# Category-intent alignment map: which knowledge node categories are most
# relevant for each query intent. Used to boost aligned nodes by 1.5×.
_CAT_INTENT_MAP: dict[str, set[str]] = {
    "decision": {"decision", "lesson-learned"},
    "debug": {"debugging", "lesson-learned"},
    "factual": {"fact", "infrastructure", "convention"},
    "procedural": {"workflow", "convention"},
    "aggregation": {"fact", "preference"},
}


def format_size(size_bytes: int) -> str:
    """Format a byte count as a human-readable string (KB or MB)."""
    if size_bytes >= 1_000_000:
        return f"{size_bytes / 1_000_000:.1f} MB"
    return f"{size_bytes / 1_000:.1f} KB"


def atomic_json_write(data: dict | list, path: Path, indent: int = 2) -> None:
    """Write JSON to *path* atomically via temp-file + rename."""
    fd, tmp_path = tempfile.mkstemp(dir=path.parent, suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=indent)
        os.replace(tmp_path, str(path))
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp_path)
        raise


def _build_date_text(timestamp: str) -> str:
    """Expand an ISO-ish timestamp into date terms useful for FTS/BM25."""
    if not timestamp:
        return ""
    try:
        dt = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
    except ValueError:
        return ""
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    dt = dt.astimezone(timezone.utc)
    day_num = str(dt.day)
    day_padded = dt.strftime("%d")
    month_full = dt.strftime("%B")
    month_abbrev = dt.strftime("%b")
    weekday = dt.strftime("%A")
    year = dt.strftime("%Y")
    month_num = dt.strftime("%m")
    iso_date = dt.strftime("%Y-%m-%d")
    return " ".join(
        [
            year,
            f"{year}-{month_num}",
            iso_date,
            month_full,
            month_abbrev,
            day_num,
            day_padded,
            weekday,
            f"{month_full} {year}",
            f"{month_abbrev} {year}",
            f"{weekday} {month_full} {day_num} {year}",
        ]
    )


# Near-duplicate Jaccard threshold for result deduplication.
# 0.70 catches near-identical chunks whose formatted blocks diverge
# slightly due to metadata (context lines, turn headers).
# Lower values (0.6) aggressively remove "similar" chunks that contain
# different critical details — this caused a -4pp regression on both
# LOCOMO and CodeMemo benchmarks (see #459).
_DEDUP_JACCARD_THRESHOLD = 0.70


def _env_flag(name: str) -> bool:
    """Return True when an ablation env flag is enabled."""
    value = os.environ.get(name, "").strip().lower()
    return value not in {"", "0", "false", "no", "off"}


def _dedup_limit(max_chunks: int) -> int:
    """Extra candidates to pass through formatting to compensate for dedup."""
    return max_chunks + max(5, max_chunks // 3)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class TranscriptChunk:
    """One turn in a Claude Code conversation."""

    id: str  # "{session_short}:t{turn_index}"
    session_id: str  # Full UUID
    timestamp: str  # ISO 8601
    turn_index: int  # 0-based within session
    user_text: str  # Cleaned user message
    assistant_text: str  # Concatenated assistant text blocks
    commentary_text: str = ""  # Intermediate assistant commentary, not searchable
    tools_used: list[str] = field(default_factory=list)
    files_touched: list[str] = field(default_factory=list)
    tool_content: str = ""  # Summarized tool inputs + results
    date_text: str = ""  # Timestamp expanded into FTS-friendly calendar text
    transcript_path: str = ""  # Path to source transcript file
    byte_offset: int = -1  # Byte position where this turn starts in raw JSONL
    byte_length: int = 0  # Total bytes of raw JSONL entries for this turn
    text: str = ""  # Combined searchable text (built at init)
    agent_id: str | None = field(
        default_factory=lambda: os.environ.get("SYNAPT_AGENT_ID")
    )  # Agent that created this chunk

    def __post_init__(self):
        if not self.date_text:
            self.date_text = _build_date_text(self.timestamp)
        if not self.text:
            self.text = self._build_text()

    def _build_text(self) -> str:
        parts = []
        if self.user_text:
            parts.append(self.user_text)
        if self.assistant_text:
            parts.append(self.assistant_text)
        if self.tool_content:
            parts.append(self.tool_content)
        if self.tools_used:
            parts.append(" ".join(self.tools_used))
        if self.files_touched:
            parts.append(" ".join(self.files_touched))
        if self.date_text:
            parts.append(self.date_text)
        return "\n".join(parts)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "session_id": self.session_id,
            "timestamp": self.timestamp,
            "turn_index": self.turn_index,
            "user_text": self.user_text,
            "assistant_text": self.assistant_text,
            "commentary_text": self.commentary_text,
            "tools_used": self.tools_used,
            "files_touched": self.files_touched,
            "tool_content": self.tool_content,
            "date_text": self.date_text,
            "transcript_path": self.transcript_path,
            "byte_offset": self.byte_offset,
            "byte_length": self.byte_length,
            "agent_id": self.agent_id,
        }

    @classmethod
    def from_dict(cls, d: dict) -> TranscriptChunk:
        return cls(
            id=d["id"],
            session_id=d["session_id"],
            timestamp=d["timestamp"],
            turn_index=d["turn_index"],
            user_text=d["user_text"],
            assistant_text=d["assistant_text"],
            commentary_text=d.get("commentary_text", ""),
            tools_used=d.get("tools_used", []),
            files_touched=d.get("files_touched", []),
            tool_content=d.get("tool_content", ""),
            date_text=d.get("date_text", ""),
            transcript_path=d.get("transcript_path", ""),
            byte_offset=d.get("byte_offset", -1),
            byte_length=d.get("byte_length", 0),
            # Deserialization must preserve absent authorship. Construction-time
            # ambient identity is only valid for chunks created by this process,
            # not legacy records read under a later agent's environment.
            agent_id=d.get("agent_id"),
        )


def _describe_limits(
    after: str | None, before: str | None, agent_id: str | None, depth: str, max_sessions: int | None, sessions: int,
    facts_left_out: bool = False,
) -> str:
    """The line an empty answer gives for the limits it was asked under, or "" when there were none."""
    parts = []
    if after and before:
        parts.append(f"from {after} up to {before}")
    elif after:
        parts.append(f"from {after} on")
    elif before:
        parts.append(f"before {before}")
    if agent_id not in (None, "*"):
        parts.append(f"of agent {agent_id}")
    if depth == "summary":
        parts.append("journal entries only")
    if max_sessions is not None:
        parts.append(f"in the newest {max_sessions} of {sessions} sessions")
    if not parts:
        return ""
    if not (after or before):
        return f"Searched only what is {', '.join(parts)}; saved facts are always searched."
    if facts_left_out:
        return f"Searched only what is {', '.join(parts)}. Saved facts from outside those dates were left out."
    return f"Searched only what is {', '.join(parts)}."


def _describe_dropped_range(rng: tuple[str | None, str | None]) -> str:
    """One line for the top of an answer whose query-named date range matched nothing."""
    after, before = rng
    label = None
    try:
        if after and before:
            a = datetime.strptime(after, "%Y-%m-%d")
            b = datetime.strptime(before, "%Y-%m-%d")
            if a.day == 1 and b.day == 1 and (b.year * 12 + b.month) - (a.year * 12 + a.month) == 1:
                label = a.strftime("%B %Y")
    except ValueError:
        pass
    if label is None:
        label = f"{after or 'the start'} to {before or 'now'}"
    return f"No memories dated {label}; showing the best matches from all dates."


@dataclass
class SearchDiagnostics:
    """Diagnostic info collected when a search returns no results."""

    total_chunks: int = 0
    total_sessions: int = 0
    candidates_found: int = 0        # Chunks with score > 0 (before threshold)
    search_mode: str = ""            # fts_global, bm25_global, fts_progressive, bm25_progressive
    sessions_searched: int = 0       # Progressive mode only
    date_filter_active: bool = False
    embeddings_available: bool = True  # False when search ran without embeddings
    semantic_search_used: bool = False
    reason: str = ""                 # empty_index, empty_query, no_matches
    # (after, before) of a date range the QUERY produced that matched no chunk and was dropped
    date_filter_dropped: tuple[str | None, str | None] | None = None
    oldest_indexed_at: str | None = None
    limits: str = ""  # one line naming every limit the search was asked under, "" for none

    def format_message(self, facts_note: str = "") -> str:
        """Format diagnostic information as a user-facing message.

        ``facts_note`` is saved_facts_note()'s text; a store with facts and no
        chunks is not empty, so it takes the no-match text with the note. Facts
        that cannot be read leave today's message, with a line that says so.
        """
        if facts_note == SAVED_FACTS_UNREADABLE:
            return f"{self.format_message()}\n{facts_note}"
        if facts_note and self.reason in ("empty_index", "no_matches"):
            lines = ["No results found — no chunks matched your query terms."]
            lines.append(f"  Index: {self.total_chunks} chunks across {self.total_sessions} sessions")
            if self.limits:
                lines.append(f"  {self.limits}")
            lines.append(facts_note)
            return "\n".join(lines)

        if self.reason == "empty_index":
            return "No results found — index is empty. Run `recall_setup` or `recall_build` first."

        if self.reason == "empty_query":
            return "No results found — query produced no search tokens."

        if self.reason == "no_matches":
            lines = ["No results found — no chunks matched your query terms."]
            lines.append(f"  Index: {self.total_chunks} chunks across {self.total_sessions} sessions")
            if not self.embeddings_available:
                lines.append("  Warning: semantic search unavailable — using keyword matching only.")
                lines.append("  Broad or abstract queries may not match. Try exact terms from conversations.")
            if self.limits:
                lines.append(f"  {self.limits}")
            elif self.date_filter_active:
                lines.append("  Note: date filter was active — try widening the date range")
            lines.append("  Try: broader terms, different keywords, or check `recall_stats`")
            return "\n".join(lines)

        return "No results found."


# Facts that stand, or are in question, are the ones a miss may list; every
# other status (retracted, superseded, contradicted, stale, archived, any later
# one) was put down and stays out.
_LISTED_FACT_STATUSES = ("active", "contested")
SAVED_FACTS_LIMIT = 4000  # characters of fact lines, newlines included
SAVED_FACTS_UNREADABLE = "The saved facts could not be read, so none are listed."


def knowledge_expired(node: dict, today: str) -> bool:
    """True when ``node``'s end date (valid_until) is before ``today`` (YYYY-MM-DD),
    unless SYNAPT_DISABLE_KNOWLEDGE_EXPIRY is set. An end date that cannot be
    read does not expire the node."""
    valid_until = node.get("valid_until")
    if not valid_until or _env_flag("SYNAPT_DISABLE_KNOWLEDGE_EXPIRY"):
        return False
    try:
        return valid_until[:10] < today
    except (TypeError, IndexError):
        return False


def saved_facts_note(db, limit: int = SAVED_FACTS_LIMIT) -> str:
    """The note a keyword miss adds when saved facts exist: how many there are,
    and all of them, newest first, when their lines fit in ``limit`` characters.

    A keyword search misses a fact saved in other words, and "no match" alone
    reads as "nothing saved". Only facts the search itself would show are
    counted: a fact whose end date has passed stays out (knowledge_expired()).
    Returns "" when no listable fact exists, so a store with none says what it
    said before, and SAVED_FACTS_UNREADABLE when the facts cannot be read.
    """
    if db is None:
        return ""
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    try:
        # Count from the end dates alone before loading any fact: a list line is at least "- " and a newline
        # joins two, so n facts take at least 3n - 1 characters and more than (limit + 1) // 3 never fit.
        n = sum(
            1 for valid_until in db.load_knowledge_end_dates(_LISTED_FACT_STATUSES)
            if not knowledge_expired({"valid_until": valid_until}, today)
        )
        if n > (limit + 1) // 3:
            nodes = None
        else:
            nodes = [
                node for status in _LISTED_FACT_STATUSES
                for node in db.load_knowledge_nodes(status)
                if not knowledge_expired(node, today)
            ]
            n = len(nodes)
    except Exception:  # a damaged fact takes away the note, never the answer
        return SAVED_FACTS_UNREADABLE
    if not n:
        return ""
    head = (
        f"This search matched words, not meaning, and {n} saved "
        f"{'fact exists' if n == 1 else 'facts exist'}, so the answer may be saved in other words."
    )
    if nodes is None:
        return f"{head} They are too many to list here; ask again in other words."
    nodes.sort(key=lambda n: (n.get("created_at") or "", n.get("id") or ""), reverse=True)
    lines = []
    for node in nodes:
        mark = "[contested] " if node.get("status") == "contested" else ""
        # One line per fact: a fact with line breaks cannot pass for a result block.
        lines.append(f"- {mark}{' '.join(str(node.get('content') or '').split())}")
    listing = "\n".join(lines)
    if len(listing) > limit:
        return f"{head} They are too many to list here; ask again in other words."
    return f"{head} All {n}:\n{listing}"


@dataclass
class SearchResultSummary:
    """Summary of what a successful search emitted."""

    intent: str = ""
    max_knowledge: int | None = None
    selected_blocks: int = 0
    chunk_blocks: int = 0
    knowledge_blocks: int = 0
    cluster_blocks: int = 0


def _oldest_indexed_date(chunks: list[TranscriptChunk]) -> str | None:
    """Return the oldest valid chunk timestamp as a UTC calendar date."""
    dates: list[str] = []
    for chunk in chunks:
        if not chunk.timestamp:
            continue
        try:
            timestamp = datetime.fromisoformat(
                chunk.timestamp.replace("Z", "+00:00")
            )
        except (TypeError, ValueError):
            continue
        if timestamp.tzinfo is None:
            timestamp = timestamp.replace(tzinfo=timezone.utc)
        dates.append(timestamp.astimezone(timezone.utc).date().isoformat())
    return min(dates, default=None)


# ---------------------------------------------------------------------------
# Transcript parser
# ---------------------------------------------------------------------------

SKIP_TYPES = {"progress", "file-history-snapshot", "queue-operation", "system"}

# Patterns that indicate an error in Bash output (used to give errors 2x budget).
_ERROR_PATTERNS = re.compile(
    r"(?:^|\n)(?:Error|Traceback|FAILED|FATAL|panic:|error\[E)"
    r"|(?:exit code [1-9]|Exit code [1-9]|returned non-zero)"
    r"|(?:ModuleNotFoundError|ImportError|SyntaxError|NameError"
    r"|TypeError|ValueError|KeyError|AttributeError|FileNotFoundError)",
)


def _summarize_tool_result(
    tool_name: str,
    tool_input: dict,
    result_text: str,
) -> str:
    """Summarize a tool result into a compact searchable string.

    Different tools get different budgets — Bash errors are high-value,
    Read file contents are low-value (file exists in repo).
    """
    if not result_text:
        return ""

    name = tool_name.lower()
    # Strip common MCP prefixes (lowered for routing, original for display)
    short = name.rsplit("__", 1)[-1] if "__" in name else name
    display_name = tool_name.rsplit("__", 1)[-1] if "__" in tool_name else tool_name

    if short == "bash":
        cmd = tool_input.get("command", "")
        is_error = bool(_ERROR_PATTERNS.search(result_text))
        cap = 1200 if is_error else 600
        output = result_text[:cap]
        if len(result_text) > cap:
            output += "..."
        return f"$ {cmd}\n{output}" if cmd else output

    if short == "read":
        path = tool_input.get("file_path", "")
        n_lines = result_text.count("\n") + 1
        return f"Read {path} ({n_lines} lines)"

    if short == "write":
        path = tool_input.get("file_path", "")
        return f"Wrote {path}"

    if short == "edit":
        path = tool_input.get("file_path", "")
        old = tool_input.get("old_string", "")[:60]
        new = tool_input.get("new_string", "")[:60]
        if old or new:
            return f"Edited {path}: {old!r} -> {new!r}"
        return f"Edited {path}"

    if short == "grep":
        pattern = tool_input.get("pattern", "")
        return f'Grep "{pattern}": {result_text[:200]}'

    if short == "glob":
        pattern = tool_input.get("pattern", "")
        n_matches = result_text.count("\n") + 1 if result_text.strip() else 0
        return f'Glob "{pattern}": {n_matches} files'

    if short == "agent":
        return f"Agent: {result_text[:200]}"

    # Default: use display name (prefix-stripped, original casing) + truncated result
    return f"{display_name}: {result_text[:200]}"


def _summarize_tool_input(tool_name: str, tool_input: dict) -> str:
    """Extract searchable content from an assistant's tool_use input.

    Captures commands, patterns, and queries — content that helps
    answer "what did I do?" but isn't captured in files_touched.
    """
    name = tool_name.lower()
    short = name.rsplit("__", 1)[-1] if "__" in name else name

    if short == "bash":
        cmd = tool_input.get("command", "")
        desc = tool_input.get("description", "")
        if desc:
            return f"$ {cmd}  # {desc}"
        return f"$ {cmd}" if cmd else ""

    if short == "edit":
        path = tool_input.get("file_path", "")
        old = tool_input.get("old_string", "")[:60]
        new = tool_input.get("new_string", "")[:60]
        if old or new:
            return f"Edit {path}: {old!r} -> {new!r}"
        return ""

    if short == "grep":
        return f'Grep "{tool_input.get("pattern", "")}"'

    if short in ("websearch", "web_search"):
        return f'Search: {tool_input.get("query", "")}'

    return ""

# Phrases that signal a user decision (lowercase matching).
_DECISION_PHRASES = (
    "let's do", "let's go with", "let's use", "let's try",
    "go with option", "go with approach",
    "i'll go with", "i choose", "i picked",
    "approve the plan", "looks good, proceed",
    "yes, do that", "yes, go ahead", "yes, let's",
    "option a", "option b", "option c",
)

# Compiled word-boundary regex for each phrase (prevents substring
# false positives like "option actually" matching "option a").
_DECISION_RE = re.compile(
    "|".join(r"\b" + re.escape(p) + r"\b" for p in _DECISION_PHRASES)
)


def _extract_tool_result_text(entry: dict) -> str:
    """Extract text content from tool_result blocks in a user message.

    AskUserQuestion responses appear as tool_result entries.  The user's
    selected option is in the ``content`` field of the tool_result block.
    """
    content = entry.get("message", {}).get("content")
    if not isinstance(content, list):
        return ""
    parts = []
    for block in content:
        if not isinstance(block, dict) or block.get("type") != "tool_result":
            continue
        result = block.get("content", "")
        if isinstance(result, str) and result.strip():
            parts.append(result.strip())
        elif isinstance(result, list):
            for sub in result:
                if isinstance(sub, dict) and sub.get("type") == "text":
                    text = sub.get("text", "").strip()
                    if text:
                        parts.append(text)
    return "\n".join(parts)


def _detect_decision_markers(user_text: str, tools_used: list[str]) -> list[str]:
    """Detect decision signals and return virtual tool markers for search boosting.

    Injected into ``tools_used`` so they get indexed with 2x weight in FTS5
    and boosted in BM25 — no schema changes needed.

    Markers use spaces (not underscores) so FTS5's ``tokenchars '._'`` setting
    doesn't merge them into unsearchable single tokens.  E.g. "decision point"
    becomes two tokens ("decision", "point") searchable individually.

    Uses a set internally to avoid duplicates when multiple signals fire
    (e.g., both AskUserQuestion and ExitPlanMode in one turn).
    """
    markers: set[str] = set()
    text_lower = user_text.lower()

    # Signal 1: AskUserQuestion tool was used (structured choice)
    if "AskUserQuestion" in tools_used:
        markers.add("decision point")
        markers.add("user choice")

    # Signal 2: ExitPlanMode (plan approved)
    if "ExitPlanMode" in tools_used:
        markers.add("decision point")
        markers.add("plan approved")

    # Signal 3: Explicit choice keywords in user text (word-boundary match)
    if not markers and _DECISION_RE.search(text_lower):
        markers.add("decision point")

    return sorted(markers)


def _joined_text_blocks(blocks: list) -> str:
    """Join the text of a content-block list, ignoring every other block type.

    Same shape ``message.content`` uses, read the same way.  A non-text block
    can still carry a ``text`` key, so filtering on ``type`` is load-bearing
    and not merely tidy: without it a thinking block's contents would be
    indexed as something the operator said.
    """
    parts = [
        blk.get("text", "").strip()
        for blk in blocks
        if isinstance(blk, dict) and blk.get("type") == "text"
    ]
    return "\n".join(part for part in parts if part)


def _queued_human_prompt(entry: dict) -> str | None:
    """The operator's text if ``entry`` is a message they queued mid-turn.

    A human who types while a turn is running does not produce a ``type:
    "user"`` line.  Claude Code writes a ``queue-operation`` line (which is in
    :data:`SKIP_TYPES`) and an ``attachment`` line carrying the text, so the
    words never reach ``user_text`` and the operator's own question is absent
    from the index that exists to answer it.

    Measured 2026-08-30T13:44Z on one workspace, and every count here is a
    property of that moment -- these files are appended to continuously, and
    that workspace's ordinary-turn total read 1071, 1074, 1075 and 1076 across
    a single afternoon.  Of 510 ``queued_command`` attachments: 352
    ``origin.kind == "human"`` against 1075 ordinary user turns, so about a
    quarter of what the operator said was unindexed, and 349 of the 352 appear
    nowhere else in the file.

    ``origin.kind`` is the whole safety boundary and there are at least three
    cohorts, so it must also define the measurement cohort:

    * ``human``   -- the operator typing.  The only one that is a user turn.
    * ``peer``    -- another agent's queued message.  Excluded, deliberately.
    * no ``origin`` key at all -- ``commandMode == "task-notification"``,
      machine background-task events.  158 of the 510 here, and NONE of them
      empty; an earlier draft of this docstring called them empty text and was
      simply wrong about what they are.

    Widening past ``human`` would attribute an agent's words, or a runtime
    notification, to a person who did not write them.

    ``prompt`` arrives as a string or as a list of content blocks; both are
    read.  Only the list form was absent from the workspace this was first
    measured on, which is exactly why it was missed: a shape your own corpus
    cannot produce is invisible to any amount of care with your own corpus.

    Returns ``None`` for every other entry, so callers can use it as the
    queued-form branch without widening what counts as a user turn.
    """
    if entry.get("type") != "attachment":
        return None
    attachment = entry.get("attachment")
    if not isinstance(attachment, dict):
        return None
    if attachment.get("type") != "queued_command":
        return None
    origin = attachment.get("origin")
    if not isinstance(origin, dict) or origin.get("kind") != "human":
        return None
    prompt = attachment.get("prompt")
    if isinstance(prompt, list):
        prompt = _joined_text_blocks(prompt)
    if not isinstance(prompt, str):
        return None
    return prompt.strip() or None


def _is_real_user_message(entry: dict) -> bool:
    """True if entry is a user turn that starts a new conversation turn.

    Real user messages have string content or contain at least one text block
    *after* system artifacts are stripped. Messages containing only
    ``<system-reminder>`` blocks (no actual user text) are treated as
    non-messages so they don't create phantom empty turns in the index.
    """
    from synapt.recall.scrub import strip_system_artifacts

    queued = _queued_human_prompt(entry)
    if queued is not None:
        return bool(strip_system_artifacts(queued))
    if entry.get("type") != "user":
        return False
    msg = entry.get("message", {})
    if not isinstance(msg, dict):
        return False
    content = msg.get("content")
    if isinstance(content, str):
        return bool(strip_system_artifacts(content.strip()))
    if isinstance(content, list):
        return any(
            isinstance(b, dict) and b.get("type") == "text"
            and strip_system_artifacts(b.get("text", "").strip())
            for b in content
        )
    return False


def _extract_user_text(entry: dict) -> str:
    """Extract plain text from a user message entry.

    Strips Claude Code system artifacts (``<system-reminder>``,
    ``<local-command-caveat>``, etc.) so they never reach the index,
    journal stubs, or timeline arcs.
    """
    from synapt.recall.scrub import strip_system_artifacts

    queued = _queued_human_prompt(entry)
    if queued is not None:
        return strip_system_artifacts(queued)
    content = entry.get("message", {}).get("content")
    if isinstance(content, str):
        return strip_system_artifacts(content.strip())
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                text = block.get("text", "").strip()
                if text:
                    parts.append(text)
        return strip_system_artifacts("\n".join(parts))
    return ""


def _extract_assistant_content(
    entry: dict,
) -> tuple[str, list[str], list[str], list[tuple[str, str, dict]]]:
    """Extract text, tool names, file paths, and tool invocations.

    Returns (text, tools_used, files_touched, tool_uses) where tool_uses
    is a list of (tool_use_id, tool_name, tool_input) tuples for matching
    with subsequent tool_result entries.
    """
    content = entry.get("message", {}).get("content")
    if not isinstance(content, list):
        return "", [], [], []

    texts = []
    tools = []
    files = []
    tool_uses: list[tuple[str, str, dict]] = []

    for block in content:
        if not isinstance(block, dict):
            continue
        btype = block.get("type")
        if btype == "text":
            text = block.get("text", "").strip()
            if text:
                texts.append(text)
        elif btype == "tool_use":
            name = block.get("name", "")
            if name:
                tools.append(name)
            inp = block.get("input", {})
            tool_use_id = block.get("id", "")
            if tool_use_id and isinstance(inp, dict):
                tool_uses.append((tool_use_id, name, inp))
            if isinstance(inp, dict):
                for key in ("file_path", "path", "command", "pattern"):
                    val = inp.get(key)
                    if val and isinstance(val, str):
                        if key in ("file_path", "path") or (
                            key == "pattern" and "/" in val
                        ):
                            files.append(val)
                        break
        # Skip 'thinking' blocks — internal reasoning, not useful for RAG

    return "\n".join(texts), tools, files, tool_uses


def _short_sid(session_id: str) -> str:
    """Shorten a session ID for display.

    UUID-style IDs (32+ hex chars) have unique 8-char prefixes.
    Shorter IDs (e.g. "session_001") are kept in full to avoid
    collisions where all sessions truncate to the same prefix.
    """
    return session_id[:8] if len(session_id) >= 16 else session_id


def _name_owner(prefix: str, named: dict[str, str]) -> str:
    """The session that holds *prefix* as its name: the one with the lowest stored turn under it."""
    if f"{prefix}:t0" in named:
        return named[f"{prefix}:t0"]
    turns = []
    for chunk_id, session_id in named.items():
        head, _, turn = chunk_id.rpartition(":t")
        if head == prefix and turn.isdigit():
            turns.append((int(turn), session_id))
    return min(turns)[1] if turns else ""


def settle_turn_names(chunks: list[TranscriptChunk], named: dict[str, str]) -> None:
    """Give every turn an id no other session has, in place.

    A turn is named ``<first 8 characters of the session id>:t<n>``. Codex ids start with the clock, so
    sessions begun within about a minute share those 8. *named* is what the store already holds, id to
    session id: a stored turn keeps its name. Otherwise the session that holds the short name gets it,
    and any other gets its whole session id in front. With nothing stored the smallest id holds it.
    Reading order never decides.
    """
    sessions: dict[str, set[str]] = {}
    for chunk in chunks:
        sessions.setdefault(_short_sid(chunk.session_id), set()).add(chunk.session_id)
    owners: dict[str, str] = {}
    for chunk in chunks:
        sid = chunk.session_id
        prefix = _short_sid(sid)
        short, whole = f"{prefix}:t{chunk.turn_index}", f"{sid}:t{chunk.turn_index}"
        if chunk.id not in (short, whole):
            continue  # a journal or channel chunk: named another way
        if prefix not in owners:
            owners[prefix] = _name_owner(prefix, named) or min(sessions[prefix])
        if named.get(whole) == sid:
            chunk.id = whole
        elif short in named:
            chunk.id = short if named[short] == sid else whole
        else:
            chunk.id = short if owners[prefix] == sid else whole


def _shown_sid(chunk: TranscriptChunk) -> str:
    """The session name to print: with the turn number it is the id ``recall_context`` takes."""
    head = chunk.id.rpartition(":t")[0]
    return head if head == chunk.session_id else _short_sid(chunk.session_id)


def _extract_snippet(text: str, query: str, context_lines: int = 1) -> str:
    """Extract the most query-relevant sentence from *text* with surrounding context.

    Inspired by grep's ``-C`` flag: scores each sentence by token overlap with
    the query, returns the best match plus *context_lines* sentences on each side.

    Falls back to the first 200 characters if no sentence scores above zero.
    """
    if not text or not query:
        return text[:200] if text else ""

    # Split into sentences. Use period/exclamation/question + space, or newlines.
    sentences = re.split(r'(?<=[.!?])\s+|\n+', text.strip())
    sentences = [s.strip() for s in sentences if s.strip()]

    if not sentences:
        return text[:200]

    if len(sentences) == 1:
        return sentences[0]

    # Score each sentence by token overlap with the query
    query_tokens = set(_tokenize(query))
    best_idx = 0
    best_score = -1

    for i, sentence in enumerate(sentences):
        sent_tokens = set(_tokenize(sentence))
        overlap = len(query_tokens & sent_tokens)
        if overlap > best_score:
            best_score = overlap
            best_idx = i

    # No overlap at all — return first N chars as fallback
    if best_score <= 0:
        return text[:200] + ("..." if len(text) > 200 else "")

    # Extract the window: best sentence +/- context_lines
    start = max(0, best_idx - context_lines)
    end = min(len(sentences), best_idx + context_lines + 1)
    snippet = " ".join(sentences[start:end])

    # Add ellipsis markers when we're not at the boundaries
    if start > 0:
        snippet = "..." + snippet
    if end < len(sentences):
        snippet = snippet + "..."

    return snippet


def _parse_chunk_timestamp(timestamp: str) -> datetime | None:
    """Parse ISO-ish chunk timestamps into aware UTC datetimes."""
    if not timestamp:
        return None
    try:
        dt = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _knowledge_overlaps_temporal_window(
    node: dict,
    after: str | None = None,
    before: str | None = None,
) -> tuple[bool, bool]:
    """Return whether a knowledge node overlaps a query window.

    Returns ``(overlaps, has_temporal_bounds)``. Nodes without parseable
    ``valid_from``/``valid_until`` remain eligible as timeless fallback
    context, but do not receive a temporal overlap boost.
    """
    valid_from = _parse_chunk_timestamp(node.get("valid_from", ""))
    valid_until = _parse_chunk_timestamp(node.get("valid_until", ""))
    if valid_from is None and valid_until is None:
        return True, False

    query_after = _parse_chunk_timestamp(after or "")
    query_before = _parse_chunk_timestamp(before or "")

    if query_before is not None and valid_from is not None and valid_from >= query_before:
        return False, True
    if query_after is not None and valid_until is not None and valid_until < query_after:
        return False, True
    return True, True


def _format_timestamp_display(timestamp: str, intent: str = "") -> str:
    """Render chunk timestamps in a query-appropriate display format."""
    if not timestamp:
        return "unknown"

    dt = _parse_chunk_timestamp(timestamp)
    if dt is None:
        return timestamp

    if intent == "temporal":
        hour = dt.strftime("%I").lstrip("0") or "12"
        return (
            f"{dt.strftime('%A')}, {dt.strftime('%B')} {dt.day}, "
            f"{dt.year}, {hour}:{dt.strftime('%M')} {dt.strftime('%p')}"
        )

    return dt.strftime("%Y-%m-%d %H:%M")


def parse_transcript(
    path: Path,
    seen_uuids: set[str] | None = None,
    subchunk_min_text: int | None = None,
    *,
    start_offset: int = 0,
    stop_offset: int | None = None,
    turn_index_start: int = 0,
    session_id_override: str | None = None,
    max_line_bytes: int | None = None,
    skipped_lines: list[dict] | None = None,
) -> list[TranscriptChunk]:
    """Parse a Claude Code transcript JSONL file into semantic chunks.

    Each chunk represents one user->assistant turn, or a sub-chunk of a turn
    when the turn spans multiple tool-use cycles with distinct topics.

    Large turns (>1200 chars) with multiple tool cycles are split at tool
    boundaries — where the assistant processes tool output and begins a new
    action.  This prevents topical dilution in embeddings (e.g., coverage
    numbers buried in a lint-fix chunk).

    Args:
        path: Path to a .jsonl transcript file.
        seen_uuids: Set of already-seen (session_id, uuid) pairs for dedup.
                    Mutated in-place to add new entries.
        max_line_bytes: Per-line size ceiling. A JSONL line over this is
                       skipped entirely -- never handed to json.loads(), so
                       the giant string it would produce is never
                       materialized. Whole-file ceilings do not catch this
                       case: a file can be tiny while one line inside it is
                       huge (a single giant tool_result), and that one line's
                       json.loads + scrub_text passes alone were measured
                       driving peak RSS to ~3.5-3.7x the LINE's own size.
                       Defaults to SYNAPT_MAX_TRANSCRIPT_LINE_BYTES, or
                       DEFAULT_MAX_LINE_BYTES when unset.
        skipped_lines: If given, mutated in-place to append one
                      {"session_id", "byte_offset", "size"} dict per skipped
                      line -- mirrors seen_uuids' mutate-in-place contract.

    Returns:
        List of TranscriptChunk objects.
    """
    if seen_uuids is None:
        seen_uuids = set()
    line_ceiling = max_line_bytes if max_line_bytes is not None else _max_line_bytes()[0]

    chunks: list[TranscriptChunk] = []
    session_id = session_id_override or path.stem  # UUID from filename
    transcript_path = str(path)

    # Accumulator for current turn — segments track tool-boundary splits
    current_user_text = ""
    current_assistant_texts: list[str] = []
    current_tools: list[str] = []
    current_files: list[str] = []
    current_timestamp = ""
    current_tool_summaries: list[str] = []
    # Maps tool_use_id → (tool_name, tool_input) for matching results
    current_tool_use_map: dict[str, tuple[str, dict]] = {}
    turn_index = turn_index_start
    turn_start_offset = start_offset
    current_offset = start_offset

    # --- Sub-chunk segment tracking ---
    # Each segment represents one coherent work unit within a turn.
    # A new segment starts when assistant text follows a tool_result,
    # indicating the assistant processed output and shifted topics.
    _Seg = lambda: {"texts": [], "tools": [], "files": [], "summaries": []}
    current_segments: list[dict] = [_Seg()]
    saw_tool_result = False

    def _flush_turn(end_offset: int | None = None):
        nonlocal turn_index, current_segments, saw_tool_result
        if not current_user_text and not current_assistant_texts:
            return
        _end = end_offset if end_offset is not None else current_offset

        short_id = _short_sid(session_id)

        # Decide whether to sub-chunk: need ≥2 non-empty segments
        # and enough total text to justify splitting.
        nonempty_segs = [s for s in current_segments
                         if s["texts"] or s["summaries"]]

        total_text = sum(
            sum(len(t) for t in s["texts"]) +
            sum(len(t) for t in s["summaries"])
            for s in nonempty_segs
        )

        if subchunk_min_text is not None:
            _sub_chunk_min_text = subchunk_min_text
        else:
            _sub_chunk_min_text = int(os.environ.get("SYNAPT_SUBCHUNK_MIN_TEXT", "1200"))
        if len(nonempty_segs) >= 2 and total_text > _sub_chunk_min_text and _sub_chunk_min_text > 0:
            # --- Sub-chunk mode ---
            for seg_i, seg in enumerate(nonempty_segs):
                a_text = "\n".join(seg["texts"]).strip()
                if len(a_text) > 5000:
                    a_text = a_text[:5000] + "..."

                seg_tools = list(dict.fromkeys(seg["tools"]))
                seg_files = list(dict.fromkeys(seg["files"]))

                tc = "\n".join(s for s in seg["summaries"] if s)
                if tc:
                    try:
                        tc = scrub_text(tc)
                    except Exception as exc:
                        logger.debug("scrub_text failed on tool content, using raw: %s", error_trace(exc))
                if len(tc) > 3000:
                    tc = tc[:3000] + "..."

                # First sub-chunk gets the full user question;
                # subsequent ones get a brief context prefix.
                if seg_i == 0:
                    u_text = (current_user_text[:1500] + "..."
                              if len(current_user_text) > 1500
                              else current_user_text)
                else:
                    abbrev = current_user_text[:100]
                    if len(current_user_text) > 100:
                        abbrev += "..."
                    u_text = f"(context: User previously asked: {abbrev})"

                # Decision markers only on first sub-chunk
                if seg_i == 0:
                    dm = _detect_decision_markers(current_user_text, seg_tools)
                    if dm:
                        seg_tools.extend(dm)

                chunk = TranscriptChunk(
                    id=f"{short_id}:t{turn_index}",
                    session_id=session_id,
                    timestamp=current_timestamp,
                    turn_index=turn_index,
                    user_text=u_text,
                    assistant_text=a_text,
                    tools_used=seg_tools,
                    files_touched=seg_files,
                    tool_content=tc,
                    transcript_path=transcript_path,
                    byte_offset=turn_start_offset,
                    byte_length=_end - turn_start_offset,
                )
                chunks.append(chunk)
                turn_index += 1
        else:
            # --- Single-chunk mode (original behavior) ---
            assistant_text = "\n".join(current_assistant_texts).strip()
            if len(assistant_text) > 5000:
                assistant_text = assistant_text[:5000] + "..."
            tools_deduped = list(dict.fromkeys(current_tools))
            decision_markers = _detect_decision_markers(current_user_text, tools_deduped)
            if decision_markers:
                tools_deduped.extend(decision_markers)
            tool_content = "\n".join(s for s in current_tool_summaries if s)
            if tool_content:
                try:
                    tool_content = scrub_text(tool_content)
                except Exception as exc:
                    logger.debug("scrub_text failed on tool content, using raw: %s", error_trace(exc))
            if len(tool_content) > 3000:
                tool_content = tool_content[:3000] + "..."
            chunk = TranscriptChunk(
                id=f"{short_id}:t{turn_index}",
                session_id=session_id,
                timestamp=current_timestamp,
                turn_index=turn_index,
                user_text=(current_user_text[:1500] + "..."
                          if len(current_user_text) > 1500
                          else current_user_text),
                assistant_text=assistant_text,
                tools_used=tools_deduped,
                files_touched=list(dict.fromkeys(current_files)),
                tool_content=tool_content,
                transcript_path=transcript_path,
                byte_offset=turn_start_offset,
                byte_length=_end - turn_start_offset,
            )
            chunks.append(chunk)
            turn_index += 1

        # Reset segment tracking
        current_segments = [_Seg()]
        saw_tool_result = False

    with open(path, "rb") as f:
        if start_offset:
            f.seek(start_offset)
        for raw_line in f:
            line_start = current_offset
            line_bytes = len(raw_line)
            if stop_offset is not None and current_offset + line_bytes > stop_offset:
                break
            current_offset += line_bytes
            if line_ceiling is not None and line_bytes > line_ceiling:
                # Never reaches json.loads(): the whole point is to avoid
                # materializing the giant string at all, not just avoid
                # storing it -- json.loads + scrub_text on a multi-hundred-MB
                # line is what drives the RSS spike, and truncating the
                # PARSED result after the fact does not prevent that spike.
                if skipped_lines is not None:
                    skipped_lines.append({
                        "session_id": session_id,
                        "byte_offset": line_start,
                        "size": line_bytes,
                    })
                continue
            line = raw_line.strip()
            if not line:
                continue
            entry = read_entry(line)
            if entry is None:
                continue

            entry_type = entry.get("type", "")

            # Skip noise types
            if entry_type in SKIP_TYPES:
                continue

            # Dedup: skip already-seen entries (cumulative snapshot overlap)
            uuid = entry.get("uuid", "")
            if uuid:
                dedup_key = (session_id, uuid)
                if dedup_key in seen_uuids:
                    continue
                seen_uuids.add(dedup_key)

            # Here, before anything is picked out of it or cut: half a key no longer looks like one.
            if "message" in entry:
                try:
                    entry["message"] = scrub_value(entry["message"])
                except RecursionError:
                    continue  # nested too deep to scrub, so it is left out

            if _is_real_user_message(entry):
                # Flush previous turn — end boundary is this line's start
                # (so the previous turn doesn't include this new user message)
                _flush_turn(end_offset=line_start)
                turn_start_offset = line_start
                raw_user = _extract_user_text(entry)
                try:
                    current_user_text = scrub_text(raw_user)
                except Exception as exc:
                    logger.debug("scrub_text failed on user text, using raw: %s", error_trace(exc))
                    current_user_text = raw_user
                current_assistant_texts = []
                current_tools = []
                current_files = []
                current_tool_summaries = []
                current_tool_use_map = {}
                current_timestamp = entry.get("timestamp", "")
                current_segments = [_Seg()]
                saw_tool_result = False

            elif entry_type == "user":
                # Tool-result-only entry — capture AskUserQuestion responses
                # AND summarize all tool results for search indexing.
                if "AskUserQuestion" in current_tools:
                    result_text = _extract_tool_result_text(entry)
                    if result_text:
                        current_assistant_texts.append(f"User selected: {result_text}")
                        current_segments[-1]["texts"].append(f"User selected: {result_text}")
                # Summarize tool results
                content = entry.get("message", {}).get("content")
                if isinstance(content, list):
                    for block in content:
                        if not isinstance(block, dict):
                            continue
                        if block.get("type") != "tool_result":
                            continue
                        tool_use_id = block.get("tool_use_id", "")
                        result = block.get("content", "")
                        if isinstance(result, list):
                            # Extract text from nested blocks
                            result = "\n".join(
                                sub.get("text", "")
                                for sub in result
                                if isinstance(sub, dict) and sub.get("type") == "text"
                            )
                        if not isinstance(result, str):
                            continue
                        # Skip tool error results — infrastructure noise, not session context
                        if "<tool_use_error>" in result:
                            continue
                        tool_name, tool_input = current_tool_use_map.get(
                            tool_use_id, ("", {})
                        )
                        if tool_name:
                            summary = _summarize_tool_result(
                                tool_name, tool_input, result,
                            )
                            if summary:
                                current_tool_summaries.append(summary)
                                current_segments[-1]["summaries"].append(summary)
                saw_tool_result = True

            elif entry_type == "assistant":
                text, tools, files, tool_uses = _extract_assistant_content(entry)
                if text:
                    try:
                        text = scrub_text(text)
                    except Exception as exc:
                        logger.debug("scrub_text failed on assistant text, using raw: %s", error_trace(exc))
                    # Start a new segment when assistant text follows a tool
                    # result — the assistant has processed output and is likely
                    # shifting to a new action or topic.
                    if saw_tool_result and text.strip():
                        current_segments.append(_Seg())
                        saw_tool_result = False
                    current_assistant_texts.append(text)
                    current_segments[-1]["texts"].append(text)
                current_tools.extend(tools)
                current_files.extend(files)
                current_segments[-1]["tools"].extend(tools)
                current_segments[-1]["files"].extend(files)
                # Track tool invocations for matching with results
                for tu_id, tu_name, tu_input in tool_uses:
                    current_tool_use_map[tu_id] = (tu_name, tu_input)
                    input_summary = _summarize_tool_input(tu_name, tu_input)
                    if input_summary:
                        current_tool_summaries.append(input_summary)
                        current_segments[-1]["summaries"].append(input_summary)

    # Flush last turn
    _flush_turn()

    return chunks


# ---------------------------------------------------------------------------
# Session recency
# ---------------------------------------------------------------------------

#: Chunks with this turn index are journal entries rather than conversation.
JOURNAL_TURN_INDEX = -1


def normalize_timestamp(value: str) -> tuple[int, str]:
    """Return a sort key that compares timestamps by instant, not spelling.

    Timestamps reach the index in more than one ISO-8601 spelling — most end in
    ``Z``, a few carry an explicit ``+00:00`` offset, and some carry fractional
    seconds. Compared as raw text those spellings interleave wrongly: ``'Z'``
    (0x5A) outranks the ``'.'`` (0x2E) that opens a fraction, so
    ``03:00:00.500000+00:00`` sorts BELOW ``03:00:00Z`` despite being half a
    second later.

    Parsed values sort ahead of unparseable ones so that a malformed timestamp
    degrades to "oldest" rather than winning by accident. On the unparseable
    branch the raw string is the second element, so malformed values still order
    deterministically among themselves; two *parsed* values at the same instant
    tie outright and fall to the caller's sort stability, which is correct —
    they name the same moment, and inventing a winner between them would be
    ordering by spelling again.
    """
    if not value:
        return (0, "")
    try:
        text = value.strip()
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        parsed = datetime.fromisoformat(text)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return (1, f"{parsed.timestamp():020.6f}")
    except (ValueError, TypeError):
        return (0, value)


def _session_activity_key(chunks: list) -> tuple[int, str]:
    """Newest ACTIVITY in a session, ignoring when journals were written."""
    activity = [
        c.timestamp for c in chunks
        if getattr(c, "turn_index", 0) != JOURNAL_TURN_INDEX and c.timestamp
    ]
    if not activity:
        # Journal-only session: fall back so it still orders somewhere.
        activity = [c.timestamp for c in chunks if c.timestamp]
    if not activity:
        return (0, "")
    return max(normalize_timestamp(t) for t in activity)


# ---------------------------------------------------------------------------
# Knowledge-node embedding backfill
# ---------------------------------------------------------------------------

def backfill_knowledge_embeddings(
    db, provider, limit: int | None = None, batch: int = 64, on_error=None
) -> int:
    """Fill in embeddings for knowledge nodes that are missing them.

    ONE implementation, two triggers, deliberately. The background
    chunk-embedding build calls it unbounded (``limit=None``); ``recall_save``
    calls it bounded after a healthy save, so a store whose nodes were saved
    during a provider outage heals in the flow a user actually runs. A second
    copy of the batching and width rules is how those two would drift apart.

    ``limit`` is pushed into SQL by the accessor rather than applied here, so a
    long backlog is never fully materialised just to be sliced. ``batch`` is how
    many texts go to the provider at once.

    FAILURE IS SWALLOWED AND LOGGED, because both callers have already committed
    the work they were asked to do -- a node saved, a transcript indexed. A
    backfill that cannot run must not convert a successful write into a reported
    failure, and must not roll anything back. ``on_error``, when given, is called
    with the exception after that line, so a caller can tell a failure from a
    run that had nothing to fill.

    Returns the number of rows filled: 0 when there is nothing to do, no
    provider, or the provider failed.
    """
    if not db or not provider:
        return 0
    try:
        missing = db.get_knowledge_rowids_without_embeddings(limit)
        if not missing:
            return 0
        texts = [content[:500] for _, content in missing]
        rowids = [rowid for rowid, _ in missing]
        all_embs: list[list[float]] = []
        for i in range(0, len(texts), batch):
            all_embs.extend(provider.embed(texts[i:i + batch]))
        emb_mapping = dict(zip(rowids, all_embs))
        if not emb_mapping:
            return 0
        filled = db.save_knowledge_embeddings(emb_mapping, dict(missing))
        logger.info("Built embeddings for %d knowledge nodes", filled)
        return filled
    except Exception as e:
        logger.warning("Knowledge embedding build failed: %s", error_kind_line(e, EMBED_BUILD_HINT))
        if on_error is not None:
            on_error(e)
        return 0


# ---------------------------------------------------------------------------
# TranscriptIndex
# ---------------------------------------------------------------------------

NOT_BUILT_REASON = (
    "Chunk embeddings are not built for this store; search is keyword-only. "
    "Run `synapt recall build` (it waits until the embeddings are done) to build them."
)

# What a person can do about a background build that failed: the model did not load, or the store was not written.
EMBED_BUILD_HINT = ("check the network, the proxy setting and the model cache folder, and that the store's folder can be "
                    "written.")

# Chunks embedded per provider call. One name, so the build and its progress
# line cannot drift apart.
EMBED_BATCH = 64
# Chunk texts are read this many rows at a time by the build, so the build thread holds one slice of
# text rather than the whole store (a 353,165-chunk store grew the owner process from 825 M to 1.6 G
# when every text was read up front).
EMBED_SLICE = 4096
# Guards an index's build note, which the build thread writes and a search takes.
_BUILD_NOTE_LOCK = threading.Lock()
# The fill of facts with no vector (see TranscriptIndex._start_knowledge_fill) saves after each slice of this
# many, so a session that closes early keeps what it made, and sends this many texts to the provider at once: a
# search that needs the provider meanwhile waits for one such batch at most.
KNOWLEDGE_FILL_SLICE = 64
KNOWLEDGE_FILL_BATCH = 16
# A fill that fails is started once more for each opened index, then not again: a store that cannot be written or
# a model that always fails would otherwise cost a whole run of the model and a warning at every search. The last
# try's warning says so.
KNOWLEDGE_FILL_TRIES = 2
# The claim thread stops refreshing once no slice read or batch has finished for this many times the
# stale limit, so a build that is hung for good (a provider call that never returns) goes stale and the
# takeover path still works. A GUESS, like the stale limit itself.
EMBED_CLAIM_STALL_FACTOR = 4

# Several recall servers share one store, and a store allows one writer: only ONE process may embed it
# (the claim in the metadata table). A claim whose owner has not heartbeated for this long is its dead
# owner's, and the next opener takes it over. A POLICY GUESS: a batch of 64 took about 2 s in the box.
EMBED_CLAIM_STALE_S = 300.0


class TranscriptIndex:
    """Searchable index over transcript chunks.

    Supports BM25 keyword search and optional embedding-based semantic search.
    Chunks are organized by session and sorted newest-first for progressive
    time-ordered retrieval.
    """

    chunks_saved = False  # True once save() has put the chunks in the store, even if a later step of it stops

    def __init__(
        self,
        chunks: list[TranscriptChunk],
        use_embeddings: bool = False,
        cache_dir: Path | None = None,
        db: RecallDB | ShardedRecallDB | None = None,
        lazy_chunks: bool = False,
    ):
        # Sort by timestamp descending (most recent first)
        self.chunks = sorted(chunks, key=lambda c: c.timestamp, reverse=True)
        self._oldest_indexed_at = _oldest_indexed_date(self.chunks)
        self._lazy_chunks = lazy_chunks
        self._loaded_from = cache_dir  # the store's index folder, None when built in memory

        # Group by session for progressive search
        self.sessions: dict[str, list[TranscriptChunk]] = {}
        for chunk in self.chunks:
            self.sessions.setdefault(chunk.session_id, []).append(chunk)

        # Session order: most recent first, by latest ACTIVITY in the session.
        #
        # Journal chunks (turn_index -1) are excluded from the comparison: their
        # timestamp is when the journal was WRITTEN, and indexing stamps
        # auto-synthesised ones at build time. Including them lets a session
        # that has been dead for weeks acquire a timestamp of "now" and sort
        # above a live one — which is how a 2026-07-22 session won a
        # "newest session" contract on 2026-08-06 (recall#935).
        #
        # A session with nothing BUT journal chunks falls back to those, so it
        # still orders somewhere rather than disappearing.
        self._session_order = sorted(
            self.sessions.keys(),
            key=lambda sid: _session_activity_key(self.sessions[sid]),
            reverse=True,
        )

        # Turn index lookup: (session_id, turn_index) -> chunk for O(1) preceding turn
        # Exclude journal chunks (turn_index=-1) to avoid collisions
        self._turn_lookup: dict[tuple[str, int], TranscriptChunk] = {
            (c.session_id, c.turn_index): c for c in self.chunks
            if c.turn_index >= 0
        }

        # Search diagnostics (populated on empty results for caller inspection)
        self._last_diagnostics: SearchDiagnostics | None = None
        self._last_search_summary: SearchResultSummary | None = None
        self._last_conflicts: list[tuple[dict, dict]] = []
        self._last_knowledge_semantic_used = False
        self._facts_left_out: set = set()  # ids of saved facts the dates of the last search left out

        # Query result cache — avoids re-computing BM25/embedding/RRF for
        # identical queries within the same index lifetime. LRU with max 32 entries.
        self._query_cache: dict[
            tuple,
            tuple[str, SearchResultSummary | None, SearchDiagnostics | None],
        ] = {}
        self._query_cache_max = 32

        # Working memory — seeded from recent access_log for cross-session persistence
        from synapt.recall.working_memory import WorkingMemory
        self._working_memory = WorkingMemory()
        if db is not None:
            self._working_memory.seed_from_db(db)

        # Current session ID (set by MCP server for access tracking)
        self._current_session_id: str = ""
        # The MCP server wraps its own writes (access tracking, promotions) so they do not
        # read as another writer and reload the index on the next call.
        self._own_write = contextlib.nullcontext

        # Chunk ID -> index mapping (for rowid conversion)
        self._id_to_idx: dict[str, int] = {
            c.id: i for i, c in enumerate(self.chunks)
        }

        # SQLite backend (None = legacy BM25-only mode)
        self._db: RecallDB | None = db
        self._rowid_to_idx: dict[int, int] = {}
        self._idx_to_rowid: dict[int, int] = {}

        if db is not None and db.has_chunks():
            self._refresh_rowid_map()
        # The sessions the query tail suppressed when this index was read; with_tail compares them.
        self._suppressed_sessions: set[str] = set()
        if db is not None:
            with contextlib.suppress(Exception):
                self._suppressed_sessions = set(db.query_tail_suppressed_sessions())

        # Content profile — adapts filters and retrieval to content type
        from synapt.recall.content_profile import (
            adaptive_params,
            detect_content_profile,
            forced_content_profile,
        )
        if os.environ.get("SYNAPT_DISABLE_CONTENT_PROFILE"):
            from synapt.recall.content_profile import ContentProfile
            self.content_profile = ContentProfile(
                _type="code", file_refs=0, personal_refs=0, total_chunks=len(self.chunks)
            )
        else:
            forced = forced_content_profile(total_chunks=len(self.chunks))
            if forced is not None:
                self.content_profile = forced
            elif self._lazy_chunks and self._db is not None and self._idx_to_rowid:
                sample_size = min(len(self.chunks), 200)
                sample_rowids = [self._idx_to_rowid[i] for i in range(sample_size)]
                sample_chunks = [
                    chunk for _, chunk in sorted(
                        self._db.load_chunks_by_rowids(sample_rowids).items()
                    )
                ]
                self.content_profile = detect_content_profile(sample_chunks)
                self.content_profile.total_chunks = len(self.chunks)
            else:
                self.content_profile = detect_content_profile(self.chunks)
        self._adaptive = adaptive_params(self.content_profile)
        if self.content_profile.content_type != "code":
            logger.info(
                "Content profile: %s (file_refs=%d, personal=%d, chunks=%d)",
                self.content_profile.content_type,
                self.content_profile.file_refs,
                self.content_profile.personal_refs,
                self.content_profile.total_chunks,
            )

        # In-memory BM25 serves search only while FTS5 does not hold these
        # chunks. With a DB (the build path, which saves straight to FTS5) it
        # is built on first need, so a build never holds the token corpus.
        self._bm25: BM25 | None = None
        if self._db is None:
            self._bm25 = self._build_bm25()

        # Optional embedding index
        self._embeddings: list[list[float]] | None = None
        self._embed_provider = None
        # Pre-loaded embeddings for hybrid search — numpy-backed for memory
        # efficiency.  Loaded lazily on first search to avoid blocking init.
        self._all_embeddings: dict[int, list[float]] = {}
        self._knowledge_embeddings: dict[int, list[float]] = {}
        self._emb_matrix: "np.ndarray | None" = None
        self._emb_rowids: list[int] = []
        self._kn_emb_matrix: "np.ndarray | None" = None
        self._kn_emb_rowids: list[int] = []
        self._embeddings_loaded: bool = False
        # The generation the knowledge vectors were last read at, or None before the first read, and the
        # _knowledge_generation they were read at.
        self._knowledge_seen_generation: int | None = None
        self._knowledge_seen_fill: int = 0
        # One load at a time: a second search waits for the first instead of reading its half-done vectors.
        self._embeddings_load_lock = threading.Lock()
        # An opened store's text check (does the stored hash still match the chunks?) waits for the first
        # search that needs the chunk vectors: its answer only decides whether a rebuild starts, and it
        # reads the whole store, which a search over facts alone does not need.
        self._embedding_check_pending: bool = False
        # While that check waits, the first search over facts fills in the facts that have no vector, on a thread
        # of its own (see _start_knowledge_fill). Once per index; a fill that failed lets the next one try once more.
        self._knowledge_fill_started: bool = False
        self._knowledge_fill_tries: int = 0
        self._knowledge_fill_thread: threading.Thread | None = None
        self._cache_dir = cache_dir
        # Track embedding status for user-facing messages
        # disabled | active | unavailable | building | not built
        self._embedding_status: str = "disabled"
        self._embedding_reason: str = ""
        # True when the store holds vectors (of chunks or of knowledge) and no
        # provider was found to read them: search runs on words alone.
        self._vectors_unread: bool = False
        # (chunks embedded so far, chunks to embed) while a build runs; the
        # build thread writes it, search and stats read it.
        self._embedding_progress: tuple[int, int] = (0, 0)
        self._embedding_build_thread = None
        # Bumped under the lock each time a build finishes writing vectors, so
        # a search that loaded an older (or empty) matrix reloads on its next call.
        self._embeddings_generation: int = 0
        self._embeddings_seen_generation: int = 0
        # Bumped, under the same lock, by a fill of facts alone: the next search reads the knowledge vectors again,
        # never the chunk matrix for a few facts.
        self._knowledge_generation: int = 0
        self._embeddings_requested: bool = bool(use_embeddings)
        self._embeddings_generation_lock = threading.Lock()
        # Another process is filling this store right now: its vectors cover only part of the chunks
        # until it ends, and a search over part of them would rank the embedded chunks ahead of the
        # rest. Report "building" and stay keyword-only for this open (it picks the vectors up at its
        # next open).
        building_elsewhere = bool(use_embeddings and self._db is not None and self._building_elsewhere())
        if building_elsewhere:
            self._embedding_status = "building"
            self._embedding_progress = (self._db.embedded_chunk_count(), len(self._base_positions()))
            self._embedding_reason = (
                "Chunk embeddings are being built by another process; "
                "search is keyword-only for this session until it finishes."
            )
        if use_embeddings and not building_elsewhere:
            try:
                has_chunk_embeddings = self._db.has_embeddings() if self._db is not None else True
                # Only build embeddings if storage is available.
                if self._db is not None and self._lazy_chunks and has_chunk_embeddings and self._idx_to_rowid:
                    self._embedding_check_pending = True  # run by _ensure_embeddings_loaded
                elif self._db is None or self._idx_to_rowid:
                    self._load_or_build_embeddings(cache_dir)

                # If the index has no chunk embeddings yet, keep the fast
                # BM25 path for CHUNK search — but a store may still hold
                # KNOWLEDGE embeddings the save path wrote: recall_save
                # embeds every knowledge node regardless of transcript
                # chunks, so a knowledge-only store (zero chunks — the shape
                # any harness without transcript hooks has) carries vectors
                # its search path could never reach. When those vectors
                # exist, create the provider here; the model loads lazily on
                # the first query that uses them, so a store with neither
                # chunk nor knowledge embeddings keeps the BM25-only fast
                # path and pays nothing.
                if not has_chunk_embeddings and (
                    self._embedding_build_thread is not None or self._embedding_status == "building"
                ):
                    # A first build was started by the load above, and it set
                    # the status and provider itself BEFORE its thread started
                    # (a fast build can finish before this line runs, so this
                    # branch must not write them). Searches stay keyword-only
                    # until it finishes, then pick the vectors up (see
                    # _ensure_embeddings_loaded).
                    pass
                elif not has_chunk_embeddings:
                    has_knowledge_embeddings = bool(
                        self._db.get_knowledge_embeddings()
                    ) if self._db is not None else False
                    if has_knowledge_embeddings:
                        from synapt.recall.embeddings import INSTALL_MEANING, get_embedding_provider
                        provider = get_embedding_provider()
                        if provider:
                            self._embed_provider = provider
                            self._embedding_status = "active"
                            self._embedding_reason = (
                                "Knowledge-only semantic search: this store has no "
                                "transcript chunks, so saved knowledge is searched "
                                "through its embeddings."
                            )
                        else:
                            self._embedding_status = "unavailable"
                            self._vectors_unread = True
                            self._embedding_reason = (
                                f"No embedding provider found. For search by meaning, {INSTALL_MEANING}."
                            )
                    else:
                        self._embedding_status = "not built"
                        self._embedding_reason = NOT_BUILT_REASON
                else:
                    from synapt.recall.embeddings import INSTALL_MEANING, get_embedding_provider
                    provider = get_embedding_provider()
                    if provider:
                        self._embed_provider = provider
                        self._embedding_status = "active"
                        # Embedding data is loaded lazily via
                        # _ensure_embeddings_loaded() on first search call.
                    else:
                        self._embedding_status = "unavailable"
                        self._vectors_unread = True
                        self._embedding_reason = (
                            f"No embedding provider found. For search by meaning, {INSTALL_MEANING}."
                        )
            except Exception as e:
                # Its kind, not its text (SQLite's words pass, cut before a stored text they quote): the text can hold
                # a proxy address, and `recall build` prints the reason.
                line = error_kind_line(e, MODEL_FETCH_HINT)
                logger.warning("Embeddings unavailable: %s", line)
                self._embedding_status = "unavailable"
                self._embedding_reason = line

        # Cross-encoder reranking (Phase 2)
        from synapt.recall.reranker import is_reranker_enabled
        self._use_reranker = is_reranker_enabled()
        if self._use_reranker:
            logger.info("Cross-encoder reranking enabled")

    def _open_background_db(self):
        """Open a fresh DB handle for background embedding work."""
        if self._cache_dir is None:
            return self._db
        return ShardedRecallDB.open(self._cache_dir)

    def _chunk_texts_for_build(self, db, start: int, stop: int) -> list[str]:
        """Chunk text for index positions ``start`` to ``stop``, read through ``db``: the thread's OWN handle.

        A lazily loaded store keeps its chunk text in the database, and the index's own handle belongs
        to the thread that opened the index, so a build thread must never read through it (SQLite
        refuses, and the build used to fail at once on every real store). Nothing is written back into
        the index from this thread either: hydrating ``self.chunks`` is the search path's job.
        """
        chunks = self.chunks[start:stop]
        if not self._lazy_chunks or self._db is None:
            return [c.text[:500] for c in chunks]
        texts: list[str | None] = [None] * len(chunks)
        to_load: dict[int, int] = {}
        for k, chunk in enumerate(chunks):
            if chunk.user_text or chunk.assistant_text or chunk.tool_content or chunk.transcript_path:
                texts[k] = chunk.text[:500]
                continue
            rowid = self._idx_to_rowid.get(start + k)
            if rowid is not None:
                to_load[rowid] = k
        if to_load:
            loaded = db.load_chunks_by_rowids(list(to_load.keys()))
            for rowid, k in to_load.items():
                hydrated = loaded.get(rowid)
                if hydrated is not None:
                    texts[k] = hydrated.text[:500]
        return [t if t is not None else chunks[k].text[:500] for k, t in enumerate(texts)]

    def _start_claim_keeper(self, stop: threading.Event, lost: threading.Event, progress_at: list):
        """Refresh this build's claim every third of the stale limit until ``stop``; set ``lost`` if it is gone.

        It also gives up, and sets ``lost``, when ``progress_at[0]`` (a monotonic stamp the build moves after
        every slice read and batch) is older than EMBED_CLAIM_STALL_FACTOR stale limits: a hung build must
        not hold the claim for ever.

        It runs on its own database handle. Returns the thread, or None when this process holds no claim.
        """
        owner = getattr(self, "_embedding_build_owner", None)
        if owner is None:
            return None

        def keep() -> None:
            beat_db = None
            try:
                beat_db = self._open_background_db()
                if beat_db is None:
                    return
                interval = max(EMBED_CLAIM_STALE_S / 3.0, 0.2)
                while not stop.wait(interval):
                    if time.monotonic() - progress_at[0] > EMBED_CLAIM_STALL_FACTOR * EMBED_CLAIM_STALE_S:
                        logger.warning("Chunk-embedding build made no progress; letting its claim go stale.")
                        lost.set()
                        return
                    try:
                        if not beat_db.heartbeat_embedding_build(owner, EMBED_CLAIM_STALE_S):
                            lost.set()
                            return
                    except Exception as e:  # a busy store: try again at the next interval
                        logger.debug("Claim refresh failed, will retry: %s", error_reason(e, ": "))
            except Exception as e:
                logger.warning("Claim keeper could not start: %s", error_reason(e, ": "))
            finally:
                if beat_db is not None and beat_db is not self._db:
                    with contextlib.suppress(Exception):
                        beat_db.close()

        thread = threading.Thread(target=keep, name="recall-claim-keeper", daemon=True)
        thread.start()
        return thread

    def _build_embeddings_background(self, content_hash: str, first: bool = False, provider=None) -> None:
        """Build chunk + knowledge embeddings in a background thread.

        ``first`` is True for a store that had no chunk vectors: only then does
        this thread own the status ("building" while it runs, "active" when it
        ends, "not built" when it cannot finish).
        """
        db = None
        built = False
        keeper = None
        keeper_stop = threading.Event()
        try:
            db = self._open_background_db()
            if db is None:
                return
            if provider is None:
                from synapt.recall.embeddings import get_build_embedding_provider, take_build_note
                provider = get_build_embedding_provider()
                self._set_embedding_build_note(take_build_note())
            if provider is None:
                return
            from synapt.recall.embeddings import OwnChildWatch, get_embedding_provider, is_own_build_child
            watch = OwnChildWatch() if is_own_build_child(provider) else None

            # A side-table row has a negative rowid and nowhere to keep a vector; it is embedded once a build has
            # moved it into the base.
            base = self._base_positions()
            if not base:
                self._build_knowledge_embeddings(db=db, provider=provider)
                with self._embeddings_generation_lock:
                    self._embeddings_generation += 1  # what a search loaded while this ran is not the whole any more
                return
            total = len(base)
            if first:
                self._embedding_progress = (0, total)
            # A slice read, the child starting and the model loading can each outlast the stale limit on
            # a big store, and a claim that has gone stale cannot be revived (that is what lets a second
            # opener take it). So a thread refreshes the claim for as long as this build runs.
            claim_lost = threading.Event()
            keeper_stop = threading.Event()
            progress_at = [time.monotonic()]
            keeper = self._start_claim_keeper(keeper_stop, claim_lost, progress_at)
            # Save each batch as it is made: holding every vector as Python floats until the end
            # (what this did) is about 12 KB per chunk, so a 350,000-chunk store would need several
            # GB, and an interrupted build would lose everything it had done. The texts are read a
            # slice at a time for the same reason.
            # Only chunks with no vector are embedded, so a build that was interrupted resumes where it was.
            embedded = db.embedded_rowids()
            pending = {i for i in base if self._idx_to_rowid[i] not in embedded}
            done = total - len(pending)
            if first:
                self._embedding_progress = (done, total)
            # The flat mirror is synced once when the loop ends, however it ends, not after every batch.
            sync_mirror = getattr(db, "sync_flat_mirror", None)
            dirty: set = set()
            saved = 0
            try:
                for s in range(0, len(self.chunks), EMBED_SLICE):
                    stop = min(s + EMBED_SLICE, len(self.chunks))
                    positions = [i for i in range(s, stop) if i in pending]
                    if not positions:
                        continue
                    texts = self._chunk_texts_for_build(db, s, stop)
                    progress_at[0] = time.monotonic()
                    if claim_lost.is_set():
                        logger.warning("Chunk-embedding build lost its claim; another process has the store.")
                        return
                    for b in range(0, len(positions), EMBED_BATCH):
                        batch = positions[b:b + EMBED_BATCH]
                        embs = provider.embed([texts[i - s] for i in batch])
                        if claim_lost.is_set():
                            logger.warning("Chunk-embedding build lost its claim; not writing.")
                            return
                        batch_mapping: dict[int, list[float]] = {
                            self._idx_to_rowid[i]: emb for i, emb in zip(batch, embs)
                        }
                        if batch_mapping:
                            if sync_mirror is None:
                                db.save_embeddings(batch_mapping)
                            else:
                                dirty |= db.save_embeddings(batch_mapping, mirror=False)
                            saved += len(batch_mapping)
                        progress_at[0] = time.monotonic()
                        done += len(batch)
                        if first:
                            self._embedding_progress = (done, total)
                        owner = getattr(self, "_embedding_build_owner", None)
                        if owner is not None and not db.heartbeat_embedding_build(owner, EMBED_CLAIM_STALE_S):
                            logger.warning("Chunk-embedding build lost its claim; another process has the store.")
                            return
                        # Memory ran short while the build holds its own child: close it (the child exits and
                        # its memory is back at once) and go on in the search's. Once per build, never back, so
                        # it cannot flap; the chunks still pending are the only ones left, so nothing is redone.
                        short = watch.short() if watch is not None else None
                        if short is not None:
                            provider.close()
                            provider = get_embedding_provider()
                            watch = None
                            self._set_embedding_build_note(
                                f"the vector build gave back its own embedding helper at {done} of {total} chunks "
                                f"and goes on with the search's: {short}. A search may wait a moment while the "
                                f"build runs.")
                            if provider is None:
                                return
            finally:
                if sync_mirror is not None:
                    sync_mirror(dirty)

            if saved or not pending:
                db.set_metadata("embedding_hash", content_hash)
                built = True
                logger.info(
                    "Background embedding build complete: %d chunks",
                    saved,
                )
                # The vectors are written: a search that loaded an older matrix
                # must reload on its next call.
                with self._embeddings_generation_lock:
                    self._embeddings_generation += 1
                if first:
                    self._embedding_status = "active"
                    self._embedding_reason = ""

            self._build_knowledge_embeddings(db=db, provider=provider)
        except Exception as e:
            # Its kind, not its text (SQLite's words pass, cut before a stored text they quote): the text can hold a
            # proxy address, and the reason is shown.
            line = error_kind_line(e, EMBED_BUILD_HINT)
            logger.warning("Background embedding build failed: %s", line)
            if first and not built:
                self._embedding_status = "not built"
                self._embedding_reason = f"{NOT_BUILT_REASON} (the build failed: {line})"
        finally:
            if keeper is not None:
                keeper_stop.set()
                keeper.join(10)
            owner = getattr(self, "_embedding_build_owner", None)
            if owner is not None and db is not None:
                with contextlib.suppress(Exception):
                    db.release_embedding_build(owner)
            close = getattr(provider, "close", None) if provider is not None else None
            if close is not None and provider is not self._embed_provider:
                with contextlib.suppress(Exception):
                    close()  # the build's own reniced child, not the shared one
            if first and not built and self._embedding_status == "building":
                self._embedding_status = "not built"
                self._embedding_reason = NOT_BUILT_REASON
            if db is not None and db is not self._db:
                with contextlib.suppress(Exception):
                    db.close()

    def _build_knowledge_embeddings(self, db=None, provider=None) -> None:
        """Build embeddings for knowledge nodes that don't have them yet.

        Unbounded, and a thin wrapper on purpose: the bounded trigger
        (``recall_save``) and this one share ONE implementation in
        ``backfill_knowledge_embeddings``, so the batching and width rules
        cannot drift into two copies.
        """
        backfill_knowledge_embeddings(db or self._db, provider or self._embed_provider)

    def _start_knowledge_fill(self) -> None:
        """Fill in the facts that have no vector, on a thread of its own, while the text check still waits.

        The rebuild that check starts fills them in at its end, but the check now waits for the first search that
        needs the chunk vectors, so until then a search over facts would find such a fact by its words only. This
        runs the same backfill with the provider the search already holds (no second model, no second child), on
        its own handle, and takes no claim on the chunk build: a plain search must still start its rebuild. It
        never reads the chunks' text. The search does not wait for it; the next one reads what it filled.
        """
        if self._cache_dir is None:
            return  # the background handle would be the index's own
        with self._embeddings_generation_lock:
            if (self._knowledge_fill_started or self._knowledge_fill_tries >= KNOWLEDGE_FILL_TRIES
                    or not self._embedding_check_pending):
                return
            self._knowledge_fill_started = True
            self._knowledge_fill_tries += 1
        self._knowledge_fill_thread = threading.Thread(
            target=self._fill_knowledge_embeddings,
            args=(self._embed_provider,),
            daemon=True,
            name="synapt-knowledge-fill",
        )
        self._knowledge_fill_thread.start()

    def _fill_knowledge_embeddings(self, provider) -> None:
        """The body of the thread _start_knowledge_fill starts."""
        db = None
        failed = []
        try:
            db = self._open_background_db()
            # Slice after slice, each saved, so a session that closes early keeps what it made and the next one goes
            # on from there. The backfill swallows its own failure with one warning line and saves nothing of a
            # slice it could not finish; a slice that saves nothing ends the loop.
            while backfill_knowledge_embeddings(
                    db, provider, limit=KNOWLEDGE_FILL_SLICE, batch=KNOWLEDGE_FILL_BATCH, on_error=failed.append):
                # After each slice, not at the end: a search meanwhile finds what is made, and reads only the facts.
                with self._embeddings_generation_lock:
                    self._knowledge_generation += 1
            if failed:
                # The backfill's line serves the build too, so it cannot say what happens next; this one does.
                self._knowledge_fill_failed("Knowledge embedding fill did not finish")
            elif db.get_knowledge_rowids_without_embeddings(1):
                # Left over only because their text changed while it embedded them: no failure, so no warning, and
                # the next search over facts may embed the new text.
                self._knowledge_fill_started = False
        except Exception as e:
            # Its kind, not its text, as the build's line: the text can hold a proxy address. The hint's full stop
            # would come before the clause on what happens next.
            self._knowledge_fill_failed(
                "Knowledge embedding fill failed: %s", error_kind_line(e, EMBED_BUILD_HINT).rstrip("."))
        finally:
            if db is not None and db is not self._db:
                with contextlib.suppress(Exception):
                    db.close()

    def _knowledge_fill_failed(self, message: str, *args) -> None:
        """Log a failed fill's warning, and let a later search over facts start it again while it has tries left.

        The last try's warning says no more comes, so a person reading the log knows why the facts stay found by
        their words only, and that opening the store anew tries again.
        """
        if self._knowledge_fill_tries >= KNOWLEDGE_FILL_TRIES:
            logger.warning(message + "; recall will not try again until the store is opened anew", *args)
        else:
            logger.warning(message + "; a later search over facts may try once more", *args)
        self._knowledge_fill_started = False

    def _get_chunk(self, idx: int) -> TranscriptChunk:
        """Return a chunk, hydrating it from the DB on demand when needed."""
        chunk = self.chunks[idx]
        if not self._lazy_chunks or self._db is None:
            return chunk
        if chunk.user_text or chunk.assistant_text or chunk.tool_content or chunk.transcript_path:
            return chunk
        rowid = self._idx_to_rowid.get(idx)
        if rowid is None:
            return chunk
        loaded = self._db.load_chunk_by_rowid(rowid)
        if loaded is None and rowid < 0:
            loaded = self._load_rows({rowid: idx}).get(rowid)
        if loaded is None:
            return chunk
        self.chunks[idx] = loaded
        session_chunks = self.sessions.get(loaded.session_id, [])
        for pos, existing in enumerate(session_chunks):
            if existing.id == loaded.id:
                session_chunks[pos] = loaded
                break
        if loaded.turn_index >= 0:
            self._turn_lookup[(loaded.session_id, loaded.turn_index)] = loaded
        return loaded

    def _load_rows(self, rows: dict[int, int]) -> dict[int, TranscriptChunk]:
        """Read chunks by row number, given ``{row number: index into self.chunks}``.

        Another process that refreshes a session deletes its last side-table turns and writes them again under
        new numbers, and a full build moves them to the base. An index opened before that holds the old number,
        so a side-table row that is gone is read by its id.
        """
        loaded = self._db.load_chunks_by_rowids(list(rows))
        moved = {self.chunks[idx].id: rowid for rowid, idx in rows.items() if rowid < 0 and rowid not in loaded}
        if moved:
            loaded.update({moved[c.id]: c for c in self._db.load_chunks_by_ids(list(moved))})
        return loaded

    def _materialize_all_chunks(self, session_id: str | None = None) -> list[TranscriptChunk]:
        """Force hydration of all chunks, or of one session's, when a full-scan path needs raw text.

        recall#435: this used to call _get_chunk(i) once per chunk, issuing one
        single-row DB query per chunk (the dominant cost of a cold `stats` run
        against a large store -- 335,524 calls / 40.1s cumtime measured against
        167,762 chunks). load_chunks_by_rowids already exists and is already
        used the same way by list_sessions's own batch-hydration path; this
        collects every rowid that still needs hydrating and loads them in one
        batched call (SQLite-variable-limit-chunked inside load_chunks_by_rowids
        itself) instead of N individual round-trips.
        """
        if not self._lazy_chunks or self._db is None:
            return self.chunks
        # idx -> position within self.sessions[chunk.session_id]. self.sessions
        # was built in __init__ by walking self.chunks in order and appending
        # each chunk to its session's list, so replaying that same walk here
        # (over the CURRENT, not-yet-mutated self.chunks) reconstructs the
        # exact position each index lands at in its session list -- letting a
        # hydrated chunk be written back in O(1) instead of the O(session
        # length) linear id-scan this used to do per chunk (measured as the
        # new dominant frame, 22.3s tottime, once the batch-hydration fix
        # above resolved the DB N+1: a session_length^2 blowup for any one
        # large session, witnessed at 80,200 comparisons for a 400-chunk
        # session in this function's own test).
        to_load: dict[int, int] = {}
        session_position: dict[int, int] = {}
        session_counts: dict[str, int] = {}
        for i, chunk in enumerate(self.chunks):
            sid = chunk.session_id
            session_position[i] = session_counts.get(sid, 0)
            session_counts[sid] = session_position[i] + 1
            if session_id is not None and sid != session_id:
                continue
            if chunk.user_text or chunk.assistant_text or chunk.tool_content or chunk.transcript_path:
                continue
            rowid = self._idx_to_rowid.get(i)
            if rowid is not None:
                to_load[rowid] = i
        if not to_load:
            return self.chunks
        loaded_by_rowid = self._load_rows(to_load)
        for rowid, idx in to_load.items():
            loaded = loaded_by_rowid.get(rowid)
            if loaded is None:
                continue
            self.chunks[idx] = loaded
            session_chunks = self.sessions.get(loaded.session_id)
            if session_chunks is not None:
                pos = session_position.get(idx, -1)
                if 0 <= pos < len(session_chunks) and session_chunks[pos].id == loaded.id:
                    session_chunks[pos] = loaded
                else:
                    # Defensive fallback only: the precomputed position should
                    # always be correct (self.chunks's order and every chunk's
                    # session_id are stable across this call), so this branch
                    # is not expected to run. If some future change breaks
                    # that invariant, correctness still wins over speed here.
                    for scan_pos, existing in enumerate(session_chunks):
                        if existing.id == loaded.id:
                            session_chunks[scan_pos] = loaded
                            break
            if loaded.turn_index >= 0:
                self._turn_lookup[(loaded.session_id, loaded.turn_index)] = loaded
        return self.chunks

    def _ensure_embeddings_loaded(self) -> None:
        """Load embedding data on first access (lazy initialization).

        Populates ``_emb_matrix`` / ``_emb_rowids`` from the DB using
        numpy-backed bulk loading, avoiding millions of Python float
        objects.  The legacy ``_all_embeddings`` dict is filled only on the no-numpy path
        for any code paths that still reference it, and loads knowledge
        embeddings.

        Skips loading if embeddings were already injected (e.g. by tests).
        """
        if self._embeddings_loaded and self._embeddings_seen_generation == self._embeddings_generation:
            return
        with self._embeddings_load_lock:
            generation = self._embeddings_generation
            if self._embeddings_loaded and self._embeddings_seen_generation == generation:
                return  # another search loaded them while this one waited
            if self._embedding_check_pending:
                self._embedding_check_pending = False
                try:
                    self._load_or_build_embeddings_db()
                except Exception as e:
                    # The check only decides whether a rebuild starts; the vectors on disk still serve.
                    logger.warning("Embedding check failed: %s", error_kind_line(e, EMBED_BUILD_HINT))
            # A second pass happens only because a build finished since the first load.
            reloading = self._embeddings_loaded
            try:
                self._load_embeddings(reloading, generation)
            finally:
                # Set last: a search that finds them set without the lock reads a finished load.
                self._embeddings_seen_generation = generation
                self._embeddings_loaded = True

    def _ensure_knowledge_embeddings_loaded(self) -> None:
        """Load the knowledge vectors alone, for a search over facts: no text check, no chunk vectors.

        A load of the chunk vectors reads these too, so after one only a finished build, or a fill of facts (which
        reads these alone again, never the chunk matrix), reads them again.
        """
        if self._knowledge_current():
            return
        with self._embeddings_load_lock:
            if self._knowledge_current():
                return
            # Respect manually injected embeddings, as the full load does
            if (self._all_embeddings and not self._embeddings_loaded) or self._db is None:
                return
            generation, fill = self._embeddings_generation, self._knowledge_generation  # read before the store
            self._knowledge_embeddings = self._db.get_knowledge_embeddings()
            self._knowledge_seen_generation, self._knowledge_seen_fill = generation, fill

    def _knowledge_current(self) -> bool:
        """The knowledge vectors held were read since the last build and the last fill of facts."""
        generation = self._embeddings_generation
        if self._knowledge_generation != self._knowledge_seen_fill:
            return False
        if self._embeddings_loaded and self._embeddings_seen_generation == generation:
            return True  # the chunk load read them, or kept the ones a test put there
        return self._knowledge_seen_generation == generation

    def _load_embeddings(self, reloading: bool, generation: int) -> None:
        """The body of _ensure_embeddings_loaded, run under its lock."""
        # Respect manually injected embeddings (used in integration tests)
        if self._all_embeddings and not reloading:
            return
        if self._db is None:
            return
        try:
            import numpy as np
            matrix, rowids = self._db.get_all_embeddings_numpy()
            self._emb_matrix = matrix
            self._emb_rowids = rowids
            # The matrix is the only copy: a dict of Python float lists built from it held about nine times
            # the matrix's memory (969 MB beside 104 MB at 65k chunks). The dict stays for the no-numpy path.
            self._all_embeddings = {}
        except ImportError:
            # numpy is not installed: the dict loader is the only way to hold the vectors
            self._all_embeddings = self._db.get_all_embeddings()
            self._emb_matrix = None
            self._emb_rowids = []
        except Exception as exc:
            # Any other failure still falls back, but says so: the dict costs about nine times the matrix's memory.
            logger.warning("numpy embedding load failed (%s); loading embeddings as Python lists instead",
                           error_reason(exc, ": "))
            self._all_embeddings = self._db.get_all_embeddings()
            self._emb_matrix = None
            self._emb_rowids = []
        fill = self._knowledge_generation  # read before the store
        if self._knowledge_seen_generation != generation or self._knowledge_seen_fill != fill:
            # (else a search over facts read them at these generations)
            self._knowledge_embeddings = self._db.get_knowledge_embeddings()
            self._knowledge_seen_generation, self._knowledge_seen_fill = generation, fill

    def _has_chunk_embeddings(self) -> bool:
        """Chunk embeddings are loaded: the numpy matrix with at least one row, or (no numpy, or injected by a
        test) the legacy dict."""
        if self._emb_matrix is not None and len(self._emb_rowids) > 0:
            return True
        return bool(self._all_embeddings)

    def _rerank_candidates(
        self,
        query: str,
        candidates: list[tuple[int, float]],
    ) -> list[tuple[int, float]]:
        """Apply cross-encoder reranking if enabled."""
        if os.environ.get("SYNAPT_DISABLE_RERANKER"):
            return candidates
        if not self._use_reranker:
            return candidates
        try:
            from synapt.recall.reranker import rerank
            return rerank(query, candidates, self.chunks)
        except Exception as e:
            logger.warning("Reranking failed, using original order: %s", error_reason(e, ": "))
            return candidates

    # ------------------------------------------------------------------
    # Cross-session threading
    # ------------------------------------------------------------------

    # Build-time constants
    CROSS_LINK_MAX_PER_CHUNK = 3    # top-K neighbors per chunk
    CROSS_LINK_MIN_SIM = 0.35      # minimum cosine similarity for a link
    # Query-time constants
    CROSS_LINK_DISCOUNT = 0.7      # score multiplier for expanded results
    CROSS_LINK_MAX_EXPAND = int(os.environ.get("SYNAPT_CROSS_LINK_MAX_EXPAND", "3"))
    CROSS_LINKS_PER_SOURCE = 3     # links followed from one result
    # CROSS_LINK_DIVERSITY and SEGMENT_* removed — dual-view RRF was
    # hurting non-cross-session queries.  Link expansion alone is simpler
    # and doesn't disrupt the natural search ordering.

    def build_cross_session_links(self) -> int:
        """Compute and store cross-session nearest-neighbor links.

        For each chunk, find its top-K most similar chunks from OTHER sessions
        using cosine similarity on pre-computed embeddings. Links are stored in
        the SQLite chunk_links table.

        Returns the number of links created.
        """
        if _env_flag("SYNAPT_DISABLE_CROSS_LINKS"):
            return 0
        with phase("cross-session links: load embeddings"):
            self._ensure_embeddings_loaded()
        if not self._db or not self._has_chunk_embeddings():
            return 0
        import numpy as np

        rowids = self._emb_rowids if self._emb_matrix is not None else list(self._all_embeddings.keys())
        if len(rowids) < 2:
            return 0
        # The pairwise matrix below is n x n float32, which is the cost a watcher needs to see before it is paid.
        note(
            f"cross-session links: {len(rowids)} chunks with embeddings; the similarity matrix is "
            f"{len(rowids) ** 2 * 4 / 1e9:.3f} GB"
        )

        # Build session map and chunk ID map: rowid -> session_id, rowid -> chunk_id
        session_map = self._db.chunk_session_map()
        id_map = self._db.chunk_id_map()
        sessions = [session_map.get(r, "") for r in rowids]

        # Use pre-built numpy matrix if available, else build from dict
        if self._emb_matrix is not None:
            matrix = self._emb_matrix.copy()
        else:
            matrix = np.array(
                [self._all_embeddings[r] for r in rowids], dtype=np.float32,
            )
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        normed = matrix / norms

        # Full pairwise cosine similarity: one matrix product, which cannot tick, so it is bracketed
        with phase("cross-session links: similarity matrix"):
            sim_matrix = normed @ normed.T

        # Zero out self-similarity and same-session pairs
        mask_log = ProgressLog("cross-session links: same-session mask", len(rowids), "chunks")
        for i in range(len(rowids)):
            mask_log.tick(i + 1)
            sim_matrix[i, i] = -1.0
            for j in range(i + 1, len(rowids)):
                if sessions[i] == sessions[j]:
                    sim_matrix[i, j] = -1.0
                    sim_matrix[j, i] = -1.0
        mask_log.done()

        links: list[tuple[str, str, float]] = []
        k = self.CROSS_LINK_MAX_PER_CHUNK
        min_sim = self.CROSS_LINK_MIN_SIM

        top_log = ProgressLog("cross-session links: top-k", len(rowids), "chunks")
        for i in range(len(rowids)):
            top_log.tick(i + 1)
            row = sim_matrix[i]
            # Get top-K indices
            if len(rowids) > k:
                top_idx = np.argpartition(row, -k)[-k:]
            else:
                top_idx = np.arange(len(rowids))
            for j in top_idx:
                if row[j] >= min_sim:
                    src_id = id_map.get(rowids[i], str(rowids[i]))
                    tgt_id = id_map.get(rowids[int(j)], str(rowids[int(j)]))
                    links.append((src_id, tgt_id, float(row[j])))
        top_log.done()

        with phase("cross-session links: save links"):
            self._db.save_chunk_links(links)
        logger.info("Built %d cross-session links for %d chunks", len(links), len(rowids))
        return len(links)

    @staticmethod
    def _first_allowed(search, limit: int, allowed) -> list:
        """The first *limit* rows of a ranked search whose key (the first item) is in *allowed*; all of them for None.

        ``search(n)`` gives the best *n* rows, and every row for None. A window applied after the cut loses a row it
        allows whenever *limit* rows it leaves out come first, and a store drops the rows a running chat replaces after
        its own cut, so a short page is not the end of the list: whenever fewer than *limit* are kept, ask for every row.
        """
        rows = search(limit)
        if allowed is None:
            return rows
        kept = [row for row in rows if row[0] in allowed]
        if len(kept) < limit:
            kept = [row for row in search(None) if row[0] in allowed]
        return kept[:limit]

    def _nearest_rows(self, q_emb: list[float], limit: int, window: set[int] | None) -> list[tuple[int, float]]:
        """The database rows nearest in meaning to *q_emb*, best first: the first *limit* that *window* allows."""
        from synapt.recall.hybrid import embedding_search, embedding_search_numpy

        if self._emb_matrix is not None:
            matrix, rowids = self._emb_matrix, self._emb_rowids
            return self._first_allowed(
                lambda n: embedding_search_numpy(q_emb, matrix, rowids, limit=len(rowids) if n is None else n),
                limit, window,
            )
        vectors = self._all_embeddings
        return self._first_allowed(
            lambda n: embedding_search(q_emb, vectors, limit=len(vectors) if n is None else n), limit, window,
        )

    def _allowed(self, date_filter: set[int] | None, depth: str, agent_id: str | None) -> set[int] | None:
        """The chunk indexes a search may show, or None when it may show all of them.

        Inside the dates; only journal lines for a summary; for an agent, its own chunks and those of no agent.
        """
        summary, agent = depth == "summary", agent_id not in (None, "*")
        if date_filter is None and not summary and not agent:
            return None
        return {
            i for i in (range(len(self.chunks)) if date_filter is None else date_filter)
            if not (summary and self.chunks[i].turn_index >= 0)
            and not (agent and self.chunks[i].agent_id not in (None, agent_id))
        }

    def _allowed_rows(self, allowed: set[int] | None) -> set[int] | None:
        """The database rows of the chunks in *allowed*, or None for None."""
        if allowed is None:
            return None
        return {self._idx_to_rowid[i] for i in allowed if i in self._idx_to_rowid}

    def _expand_cross_session(
        self,
        candidates: list[tuple[int, float]],
        max_chunks: int,
        allowed: set[int] | None = None,
    ) -> list[tuple[int, float]]:
        """Expand results via pre-computed cross-session similarity links.

        Follows the top-K nearest-neighbor links from the best results to
        inject related chunks — including from already-represented sessions.
        This addresses the "right session, wrong chunk" problem where
        evidence is buried in a chunk whose primary topic differs from
        the query (e.g., coverage numbers in a lint-fix chunk).

        Preserves the original search ordering — only appends linked chunks
        after their source position.
        """
        if _env_flag("SYNAPT_DISABLE_CROSS_LINKS"):
            return candidates
        if not self._db:
            return candidates
        if len(candidates) < 3:
            return candidates

        # --- Cross-link expansion only ---
        # Don't re-rank candidates (dual-view RRF hurt non-cross-session
        # queries by disrupting the natural search order).  Instead, follow
        # pre-computed similarity links from top results to inject related
        # chunks — even from already-represented sessions, because the
        # problem is often having the RIGHT session but WRONG chunk.
        if not self._db.has_chunk_links():
            return candidates

        result = list(candidates)
        seen = {idx for idx, _ in result}

        # Map top result indices to chunk IDs for link lookup
        source_ids = []
        idx_to_chunk_id: dict[int, str] = {}
        chunk_id_to_idx: dict[str, int] = {}
        for idx, _ in result[:5]:
            if idx < len(self.chunks):
                cid = self._get_chunk(idx).id
                source_ids.append(cid)
                idx_to_chunk_id[idx] = cid
                chunk_id_to_idx[cid] = idx

        if not source_ids:
            return candidates

        # Build reverse map for all chunks (for target lookup)
        if not chunk_id_to_idx:
            return candidates
        for i, chunk in enumerate(self.chunks):
            if chunk.id not in chunk_id_to_idx:
                chunk_id_to_idx[chunk.id] = i

        # A link may not bring what the search itself leaves out, so under a filter every link of a source is read
        # and the first ones *allowed* holds are followed.
        neighbors = self._db.get_cross_links_batch(
            source_ids, limit_per=self.CROSS_LINKS_PER_SOURCE if allowed is None else len(self.chunks),
        )
        expansions = 0
        for src_id in source_ids:
            src_idx = chunk_id_to_idx.get(src_id)
            if src_idx is None:
                continue
            src_score = next(
                (s for i, s in result if i == src_idx), 0.0,
            )
            links = [(chunk_id_to_idx.get(tgt_id), sim) for tgt_id, sim in neighbors.get(src_id, [])]
            for tgt_idx, sim in self._first_allowed(lambda _n: links, self.CROSS_LINKS_PER_SOURCE, allowed):
                if tgt_idx is None or tgt_idx in seen:
                    continue
                exp_score = src_score * sim * self.CROSS_LINK_DISCOUNT
                # Insert after source position
                src_pos = next(
                    (i for i, (ci, _) in enumerate(result) if ci == src_idx),
                    len(result),
                )
                result.insert(src_pos + 1, (tgt_idx, exp_score))
                seen.add(tgt_idx)
                expansions += 1
                if expansions >= self.CROSS_LINK_MAX_EXPAND:
                    break
            if expansions >= self.CROSS_LINK_MAX_EXPAND:
                break

        return result

    def _refresh_rowid_map(self) -> None:
        """Build rowid <-> chunk-index mappings from the database."""
        if not self._db:
            return
        id_to_rowid = self._db.get_chunk_id_rowid_map()
        self._rowid_to_idx = {}
        self._idx_to_rowid = {}
        for i, chunk in enumerate(self.chunks):
            rowid = id_to_rowid.get(chunk.id)
            if rowid is not None:
                self._rowid_to_idx[rowid] = i
                self._idx_to_rowid[i] = rowid

    def _build_bm25(self) -> BM25:
        """Index every chunk's tokens in an in-memory BM25."""
        bm25 = BM25()
        corpus = []
        for chunk in self.chunks:
            tokens = _tokenize(chunk.text)
            # Boost tools and files by repeating them
            boost_text = " ".join(chunk.tools_used + chunk.files_touched)
            tokens.extend(_tokenize(boost_text))
            corpus.append(tokens)
        bm25.index(corpus)
        return bm25

    def _ensure_bm25(self) -> BM25:
        """The in-memory BM25, built on first need when a DB deferred it."""
        if self._bm25 is None:
            self._bm25 = self._build_bm25()
        return self._bm25

    def _load_or_build_embeddings(self, cache_dir: Path | None):
        """Build or load cached embeddings for all chunks."""
        if self._db is not None:
            return self._load_or_build_embeddings_db()

        # Legacy file-based cache
        cache_path = cache_dir / "transcript_embeddings.json" if cache_dir else None
        content_hash = self._content_hash()

        # Try cache first
        if cache_path and cache_path.exists():
            try:
                with open(cache_path, encoding="utf-8") as f:
                    cached = json.load(f)
                if cached.get("hash") == content_hash:
                    self._embeddings = cached["embeddings"]
                    return
            except (json.JSONDecodeError, KeyError):
                pass

        # Build embeddings. The caller has not set self._embed_provider yet on
        # this path (the constructor sets it after this returns), so resolve it
        # here; without it every legacy build failed on None.embed.
        provider = self._embed_provider
        if provider is None:
            from synapt.recall.embeddings import get_embedding_provider
            provider = get_embedding_provider()
        if provider is None:
            self._embeddings = None
            return
        texts = [c.text[:500] for c in self._materialize_all_chunks()]  # cap text length
        try:
            all_embs = []
            for i in range(0, len(texts), 64):
                batch = texts[i:i + 64]
                all_embs.extend(provider.embed(batch))
            self._embeddings = all_embs

            if cache_path:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                with open(cache_path, "w", encoding="utf-8") as f:
                    json.dump({"hash": content_hash, "embeddings": all_embs}, f)
        except Exception as e:
            logger.warning("Embedding build failed: %s", error_reason(e, ": "))
            self._embeddings = None

    def _load_or_build_embeddings_db(self):
        """Build or load embeddings using the SQLite backend.

        When embeddings are stale (content hash mismatch), the rebuild is
        deferred to a background thread so search returns immediately with
        BM25-only results. The next search after the build finishes will
        pick up the fresh embeddings via _ensure_embeddings_loaded().
        """
        if not self._db.has_embeddings():
            # A store with chunks and NO chunk embeddings used to return here,
            # so nothing ever built the first one. Start the build.
            self._start_first_chunk_embedding_build()
            return

        content_hash = self._content_hash()
        stored_hash = self._db.get_metadata("embedding_hash")

        if stored_hash == content_hash and self._db.has_embeddings():
            return  # Embeddings are current; fetch on demand during lookup

        # Stale embeddings: rebuild in background to avoid blocking search.
        # Search will use BM25-only until the build completes.
        logger.info(
            "Embedding hash mismatch (stored=%s, current=%s). "
            "Rebuilding in background...",
            (stored_hash or "none")[:8], content_hash[:8],
        )
        self._start_embedding_thread(content_hash)

    def _building_elsewhere(self) -> bool:
        """True when a live claim on this store belongs to another index (this process or another)."""
        try:
            claim = self._db.embedding_build_claim(EMBED_CLAIM_STALE_S)
        except Exception:
            return False
        return claim is not None and claim[0] != getattr(self, "_embedding_build_owner", None)

    def _start_first_chunk_embedding_build(self) -> None:
        """Start the background build for a store that holds chunks and no chunk vectors.

        The ONE place the first build is started. The constructor calls the loader
        only when the index holds chunks, so there is no chunk-count test here (it
        was unreachable, and a mutant that removed it survived). With no provider
        it does nothing and the constructor reports "not built" with the command.
        """
        from synapt.recall.embeddings import get_embedding_provider
        provider = get_embedding_provider()
        if provider is None:
            return
        self._embed_provider = provider
        self._embedding_status = "building"
        self._embedding_reason = (
            "Chunk embeddings are being built in the background; "
            "search is keyword-only until they finish."
        )
        self._embedding_progress = (0, len(self._base_positions()))
        # False means another index (this process or another server) already holds the build: this one
        # reports "building" from the store and starts nothing.
        self._start_embedding_thread(self._content_hash(), first=True)

    def _base_positions(self) -> list[int]:
        """Positions of the chunks that can hold a vector: stored, and in a file that takes one."""
        can_store = getattr(self._db, "can_store_vector", lambda rowid: rowid >= 0)
        return [i for i in range(len(self.chunks)) if can_store(self._idx_to_rowid.get(i, -1))]

    def _start_embedding_thread(self, content_hash: str, first: bool = False) -> bool:
        # Resolve the build's provider HERE, in the caller's thread, and hand it over: the
        # constructor decided to build because a provider exists, and a second lookup inside
        # the thread could find a different answer (a patched or reset provider cache).
        owner = f"{os.getpid()}:{id(self)}"
        if self._db is not None and not self._db.claim_embedding_build(owner, EMBED_CLAIM_STALE_S):
            logger.info("Chunk-embedding build already running on this store; not starting another.")
            return False
        from synapt.recall.embeddings import get_build_embedding_provider, take_build_note
        provider = get_build_embedding_provider()
        self._set_embedding_build_note(take_build_note())
        self._embedding_build_owner = owner
        self._embedding_build_thread = threading.Thread(
            target=self._build_embeddings_background,
            args=(content_hash, first, provider),
            daemon=True,
            name="synapt-embedding-build",
        )
        self._embedding_build_thread.start()
        return True

    def _set_embedding_build_note(self, note: str | None) -> None:
        with _BUILD_NOTE_LOCK:
            self._embedding_build_note = note

    def take_embedding_build_note(self) -> str | None:
        """Why the running build shares the search's embedding helper, said ONCE per build.

        A model reads every reply, and the same line on each search during a build is noise to it. None when
        there is nothing to say, it was said already, or the build has ended.
        """
        with _BUILD_NOTE_LOCK:
            note = getattr(self, "_embedding_build_note", None)
            self._embedding_build_note = None
        thread = getattr(self, "_embedding_build_thread", None)
        return note if thread is not None and thread.is_alive() else None

    def _content_hash(self) -> str:
        """Hash of chunk IDs + text content for embedding cache invalidation.

        Uses the DB-level content_hash() when available to avoid
        materializing all chunks into Python objects (#435).
        """
        if self._db is not None:
            return self._db.content_hash()
        h = hashlib.sha256()
        for c in self._materialize_all_chunks():
            h.update(
                f"{c.id}|{c.user_text}|{c.assistant_text}|{c.tool_content}\n"
                .encode()
            )
        return h.hexdigest()[:16]

    def _filter_by_date(
        self,
        after: str | None = None,
        before: str | None = None,
    ) -> set[int] | None:
        """Return indices of chunks within the date range, or None for all.

        Uses ISO 8601 string comparison — works because the format is
        lexicographically ordered. Accepts date-only ("2026-02-28") or
        datetime ("2026-02-28T10:00:00Z").
        """
        if not after and not before:
            return None
        valid = set()
        for i, chunk in enumerate(self.chunks):
            ts = chunk.timestamp
            if not ts:
                continue
            if after and ts < after:
                continue
            if before and ts >= before:
                continue
            valid.add(i)
        return valid

    def _apply_recency_decay(
        self,
        scores: list[float],
        half_life: float = 30.0,
        now: datetime | None = None,
    ) -> list[float]:
        """Multiply scores by exp(-age_days * ln2 / half_life) for time decay.

        Args:
            scores: Scores per chunk, same order as self.chunks.
            half_life: Days for score to decay to ~50%. Default 30.
            now: Reference time. Defaults to UTC now.

        Returns:
            New list of decayed scores.
        """
        if half_life <= 0:
            return list(scores)
        if now is None:
            now = datetime.now(timezone.utc)
        elif now.tzinfo is None:
            now = now.replace(tzinfo=timezone.utc)
        decay_rate = math.log(2) / half_life
        result = list(scores)
        for i, chunk in enumerate(self.chunks):
            if result[i] == 0.0 or not chunk.timestamp:
                continue
            try:
                ts = datetime.fromisoformat(chunk.timestamp.replace("Z", "+00:00"))
                if ts.tzinfo is None:
                    ts = ts.replace(tzinfo=timezone.utc)
                age_days = max((now - ts).total_seconds() / 86400.0, 0.0)
                result[i] *= math.exp(-decay_rate * age_days)
            except (ValueError, TypeError):
                pass
        return result

    def _admitted(
        self, rows: list[tuple[int, float]], allowed: set[int] | None, read: bool = True,
    ) -> list[tuple[int, float]]:
        """Search rows as (chunk index, score), only those *allowed* holds.

        With *read* on the text of each is read. A turn whose text has been read is shown as context of the next
        one, so reading an added line this early would make a line of today longer.
        """
        kept: list[tuple[int, float]] = []
        for rowid, score in rows:
            idx = self._rowid_to_idx.get(rowid)
            if idx is None or (allowed is not None and idx not in allowed):
                continue
            if read:
                self._get_chunk(idx)
            kept.append((idx, score))
        return kept

    def _weigh_added(
        self, more: list[tuple[int, float]], hits: list[tuple[int, float]], threshold_ratio: float,
        half_life: float, now: datetime | None,
    ) -> list[tuple[int, float]]:
        """The lines that only the end of a sentence brings in, weighted by age, best first.

        They have to pass the threshold set by *hits*, the scores of the plain search before age.
        """
        bar = max((score for _, score in hits or more), default=0.0) * max(threshold_ratio, 0.0)
        more = self._decay_candidates([row for row in more if row[1] >= bar], half_life, now=now, read=False)
        return sorted(more, key=lambda x: x[1], reverse=True)

    def _added_after(self, top: list[tuple[int, float]], more: list[tuple[int, float]], room: int, query: str) -> list[tuple[int, float]]:
        """The lines of *more* for the *room* left beside *top*, which is finished without them."""
        shown = {idx for idx, _ in top}
        rows = [row for row in more if row[0] not in shown]
        return self._rerank_candidates(query, rows)[:room] if rows and room > 0 else []

    def _with_neighbours(
        self, rows: list[tuple[int, float]], context: int, seen: set[int], allowed: set[int] | None = None,
    ) -> list[tuple[int, float]]:
        """Each line with the turns around it (grep -C), without those in *seen* and only those *allowed* holds."""
        expanded = []
        for idx, score in rows:
            if idx >= len(self.chunks):
                continue
            chunk = self._get_chunk(idx)
            sid = chunk.session_id
            ti = chunk.turn_index
            # Add surrounding turns from same session
            for offset in range(-context, context + 1):
                target_ti = ti + offset
                if target_ti < 0:
                    continue
                # Find chunk with matching session_id and turn_index
                for ci, c in enumerate(self.chunks):
                    if c.session_id == sid and c.turn_index == target_ti and ci not in seen:
                        if allowed is not None and ci not in allowed:
                            break
                        # Context chunks get the matched chunk's score (discounted)
                        ctx_score = score if offset == 0 else score * 0.5
                        expanded.append((ci, ctx_score))
                        seen.add(ci)
                        break
        return expanded

    def _decay_candidates(
        self,
        candidates: list[tuple[int, float]],
        half_life: float,
        now: datetime | None = None,
        read: bool = True,
    ) -> list[tuple[int, float]]:
        """Apply recency decay to (chunk_idx, score) candidate pairs.

        Same formula as _apply_recency_decay but for sparse candidate lists. For *read* see _admitted.
        """
        if half_life <= 0 or not candidates:
            return candidates
        if now is None:
            now = datetime.now(timezone.utc)
        elif now.tzinfo is None:
            now = now.replace(tzinfo=timezone.utc)
        decay_rate = math.log(2) / half_life
        for j, (idx, score) in enumerate(candidates):
            chunk = self._get_chunk(idx) if read else self.chunks[idx]
            if not chunk.timestamp:
                continue
            try:
                ts = datetime.fromisoformat(
                    chunk.timestamp.replace("Z", "+00:00")
                )
                if ts.tzinfo is None:
                    ts = ts.replace(tzinfo=timezone.utc)
                age_days = max((now - ts).total_seconds() / 86400.0, 0.0)
                candidates[j] = (idx, score * math.exp(-decay_rate * age_days))
            except (ValueError, TypeError):
                pass
        return candidates

    def _status_recency_multiplier(
        self,
        timestamp: str,
        now: datetime | None = None,
        half_life: float = 3.0,
    ) -> float:
        """Extra recency preference for status-style journal chunks.

        Status queries are asking for *current* open work. The general recency
        decay already helps, but old journal entries that happen to contain
        ``Next steps:`` can still compete too well with the latest carry-forward
        journal. This multiplier makes recent pending-work journals win more
        decisively without changing other intents.
        """
        if not timestamp:
            return 1.0
        if now is None:
            now = datetime.now(timezone.utc)
        elif now.tzinfo is None:
            now = now.replace(tzinfo=timezone.utc)
        try:
            ts = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
            if ts.tzinfo is None:
                ts = ts.replace(tzinfo=timezone.utc)
            age_days = max((now - ts).total_seconds() / 86400.0, 0.0)
        except (ValueError, TypeError):
            return 1.0

        decay_rate = math.log(2) / half_life
        freshness = math.exp(-decay_rate * age_days)
        return 1.0 + (1.5 * freshness)

    def _apply_threshold_with_diagnostics(
        self,
        candidates: list[tuple[int, float]],
        threshold_ratio: float,
        search_mode: str,
        date_filter_active: bool = False,
        sessions_searched: int = 0,
        reference_candidates: list[tuple[int, float]] | None = None,
        embeddings_available: bool = True,
        semantic_search_used: bool = False,
    ) -> list[tuple[int, float]]:
        """Apply threshold filtering and record diagnostics if no candidates exist.

        Expects *candidates* sorted by score descending (highest first), with
        only positive scores (pre-filtered by caller).  Sets
        ``self._last_diagnostics`` when candidates is empty (``no_matches``).
        ``reference_candidates`` lets callers threshold on the pre-boost score
        domain while still ranking on the current candidate scores.
        """
        if not candidates:
            self._last_diagnostics = SearchDiagnostics(
                total_chunks=len(self.chunks),
                total_sessions=len(self.sessions),
                candidates_found=0,
                search_mode=search_mode,
                date_filter_active=date_filter_active,
                sessions_searched=sessions_searched,
                embeddings_available=embeddings_available,
                semantic_search_used=semantic_search_used,
                reason="no_matches",
                oldest_indexed_at=self._oldest_indexed_at,
            )
            return []

        if threshold_ratio > 0:
            reference = reference_candidates or candidates
            cutoff = max(s for _, s in reference) * threshold_ratio
            ref_scores = {idx: score for idx, score in reference}
            filtered = [
                (i, s) for i, s in candidates
                if ref_scores.get(i, s) >= cutoff
            ]
        else:
            filtered = candidates

        return filtered

    def _get_preceding_turn(self, chunk: TranscriptChunk, allowed: set[int] | None = None) -> TranscriptChunk | None:
        """Find the chunk with turn_index - 1 in the same session (O(1) lookup), if *allowed* holds it."""
        if chunk.turn_index == 0:
            return None
        prev = self._turn_lookup.get((chunk.session_id, chunk.turn_index - 1))
        if prev is None or prev.agent_id not in (None, chunk.agent_id):
            return None  # another agent's turn is not context for this one
        idx = self._id_to_idx.get(prev.id)
        if allowed is not None and idx not in allowed:
            return None  # a turn the filters keep out is not context either
        if not self._lazy_chunks:
            return prev
        # The lookup holds headers. A side-table turn is read here, since the caller shows its text; a base turn
        # shows only when something else has read it, as before the side table had headers.
        return self._get_chunk(idx) if idx is not None and self._idx_to_rowid.get(idx, 0) < 0 else prev

    def lookup(
        self,
        query: str,
        max_chunks: int = 5,
        max_tokens: int = 500,
        max_sessions: int | None = None,
        after: str | None = None,
        before: str | None = None,
        half_life: float | None = None,
        threshold_ratio: float = 0.2,
        depth: str = "full",
        include_archived: bool = False,
        include_historical: bool = False,
        now: datetime | None = None,
        knowledge_boost: float | None = None,
        max_knowledge: int | None = None,
        min_confidence: float = 0.0,
        context: int = 0,
        agent_id: str | None = None,
        detect_contradictions: bool = True,
    ) -> str:
        """Search transcripts and return formatted context string.

        Grep-style parameters:
            min_confidence: Filter knowledge nodes below this confidence (0.0-1.0).
            context: Include N surrounding chunks per match (like grep -C N).

        Args:
            query: Search query (natural language or keywords).
            max_chunks: Maximum number of chunks to return.
            max_tokens: Approximate token budget (~4 chars/token).
            max_sessions: If set, only search N most recent sessions
                         (progressive mode). None = search all (global mode).
            after: Only include chunks with timestamp >= this ISO 8601 string.
            before: Only include chunks with timestamp < this ISO 8601 string.
            half_life: Days for recency decay to reach ~50%. 0 disables.
                None = use intent-based default (or 30.0 as fallback).
            threshold_ratio: Drop results below this fraction of top score. 0 disables.
            depth: "full" (default) = knowledge + journal + transcript.
                   "summary" = knowledge + journal only (no raw transcripts).
            include_archived: If True, include archived clusters in concise mode.
                In full mode, individual chunks are always searchable regardless.
            include_historical: If True, include superseded/contradicted knowledge
                nodes in results, clearly labeled as historical.
            now: Reference time for recency decay. Defaults to UTC now.
                Set to a conversation's last timestamp to enable meaningful
                recency bias on historical data.
            knowledge_boost: Override for knowledge node boost multiplier.
                None = use intent-classified default (typically 2.0).
            max_knowledge: Maximum number of knowledge blocks to include in
                the context. None = no cap (all qualifying nodes compete).
                Set to e.g. 5 to prevent knowledge from crowding out raw
                conversation chunks.
            detect_contradictions: When False, skip co-retrieval
                contradiction detection, so the search queues no pending
                contradictions. Default True.

        Returns:
            Formatted string ready for prompt injection, or empty string.
            When empty, ``self._last_diagnostics`` explains why.
        """
        self._last_diagnostics = None
        self._last_search_summary = None
        self._last_conflicts: list[tuple[dict, dict]] = []

        # Allow knowledge-only search even when no transcript chunks exist
        # (cold-start: recall_save was called but no conversations ingested)
        has_knowledge = self._db and self._db.knowledge_count() > 0
        if not self.chunks and not has_knowledge:
            self._last_diagnostics = SearchDiagnostics(
                total_chunks=0,
                total_sessions=0,
                reason="empty_index",
                oldest_indexed_at=None,
            )
            return ""

        # Check query cache — skip if max_tokens=0 (diagnostics-only mode)
        cache_key = (
            query, max_chunks, max_tokens, max_sessions, after, before,
            half_life, threshold_ratio, depth, include_archived,
            include_historical, now, knowledge_boost, max_knowledge,
            agent_id, detect_contradictions,
            # An answer cached while a build ran is keyword-only; once the build writes its vectors
            # the same question must be computed again, so the generation is part of the key. So is a fill of facts.
            self._embeddings_generation,
            self._knowledge_generation,
        )
        cached = self._query_cache.get(cache_key)
        if cached is not None:
            cached_result, cached_summary, cached_diagnostics = cached
            self._last_search_summary = (
                replace(cached_summary) if cached_summary is not None else None
            )
            self._last_diagnostics = (
                replace(cached_diagnostics)
                if cached_diagnostics is not None
                else None
            )
            return cached_result
        self._facts_left_out = set()

        # Query intent classification — adjusts search parameters based on
        # the type of information being sought (recency, embedding weight,
        # knowledge boost). Only overrides half_life when caller didn't
        # provide an explicit value (half_life is None).
        emb_weight = 1.0
        kb_default = 2.0
        intent = ""
        auto_range: tuple[str | None, str | None] | None = None  # a range the QUERY produced
        caller_set_half_life = half_life is not None
        if half_life is None:
            half_life = 60.0
        try:
            from synapt.recall.hybrid import (
                classify_query_intent, intent_search_params,
                extract_temporal_range,
            )
            # Ablation toggle: disable intent classification
            if os.environ.get("SYNAPT_DISABLE_INTENT"):
                intent = "general"
            else:
                intent = classify_query_intent(query)
            params = intent_search_params(intent)
            emb_weight = params.get("emb_weight", emb_weight)
            kb_default = params.get("knowledge_boost", kb_default)
            if not caller_set_half_life:
                half_life = params.get("half_life", half_life)
            # Intent-based max_knowledge (only if caller didn't set it)
            if max_knowledge is None and "max_knowledge" in params:
                max_knowledge = params["max_knowledge"]

            # Auto-extract date range from temporal expressions in query
            # (only when caller didn't provide explicit date filters)
            if (
                after is None
                and before is None
                and not _env_flag("SYNAPT_DISABLE_TEMPORAL_EXTRACTION")
            ):
                extracted_after, extracted_before = extract_temporal_range(query, now=now)
                if extracted_after is not None:
                    after = extracted_after
                    before = extracted_before
                    auto_range = (after, before)
                    logger.debug(
                        "Auto-extracted date range: after=%s, before=%s",
                        after, before,
                    )
        except Exception as exc:
            logger.debug("Intent classification failed, using defaults: %s", error_trace(exc))

        # Apply content-profile adjustments (after intent, before caller overrides)
        if hasattr(self, "_adaptive"):
            _ap = self._adaptive
            # Raise max_knowledge floor for personal/mixed content
            if max_knowledge is None and _ap.max_knowledge_default is not None:
                max_knowledge = _ap.max_knowledge_default
            elif max_knowledge is not None and _ap.max_knowledge_default is not None:
                max_knowledge = max(max_knowledge, _ap.max_knowledge_default)
            kb_default = kb_default + _ap.knowledge_boost_adjust

        # Apply caller override for knowledge boost (after intent classification)
        _knowledge_boost = knowledge_boost if knowledge_boost is not None else kb_default

        retrieval_query = augment_query_for_intent(query, intent) if intent else query

        query_tokens = _tokenize(retrieval_query)
        if not query_tokens:
            self._last_diagnostics = SearchDiagnostics(
                total_chunks=len(self.chunks),
                total_sessions=len(self.sessions),
                reason="empty_query",
                oldest_indexed_at=self._oldest_indexed_at,
            )
            return ""

        date_filter = self._filter_by_date(after, before)

        # A range the query itself produced ("in March") that matches no chunk would empty the whole
        # answer; the caller never asked for it, so drop it and say so. A range the caller passed stays.
        dropped_range = None
        if auto_range is not None and date_filter is not None and not date_filter:
            dropped_range = auto_range
            date_filter = None
            after = before = None

        if max_sessions is not None:
            result = self._progressive_lookup(
                retrieval_query, query_tokens, max_chunks, max_tokens, max_sessions,
                date_filter, after, before, half_life, threshold_ratio, depth,
                include_historical,
                emb_weight=emb_weight, knowledge_boost=_knowledge_boost,
                now=now, max_knowledge=max_knowledge,
                intent=intent, agent_id=agent_id,
                detect_contradictions=detect_contradictions,
            )
        else:
            result = self._global_lookup(
                retrieval_query, query_tokens, max_chunks, max_tokens, date_filter,
                after, before,
                half_life, threshold_ratio, depth, include_archived,
                include_historical,
                emb_weight=emb_weight, knowledge_boost=_knowledge_boost,
                now=now, max_knowledge=max_knowledge,
                intent=intent, min_confidence=min_confidence, context=context,
                agent_id=agent_id,
                detect_contradictions=detect_contradictions,
            )

        if dropped_range is not None:
            if result:
                result = f"{_describe_dropped_range(dropped_range)}\n{result}"
            self._last_diagnostics = replace(
                self._last_diagnostics or SearchDiagnostics(total_chunks=len(self.chunks)),
                date_filter_dropped=dropped_range,
            )
        limits = _describe_limits(
            after, before, agent_id, depth, max_sessions, len(self.sessions), bool(self._facts_left_out),
        )
        if not result and limits and self._last_diagnostics is not None:
            self._last_diagnostics = replace(self._last_diagnostics, limits=limits)

        # Cache the result (LRU eviction when full)
        if len(self._query_cache) >= self._query_cache_max:
            # Evict oldest entry
            oldest = next(iter(self._query_cache))
            del self._query_cache[oldest]
        cached_summary = (
            replace(self._last_search_summary)
            if self._last_search_summary is not None
            else None
        )
        cached_diagnostics = (
            replace(self._last_diagnostics)
            if self._last_diagnostics is not None
            else None
        )
        self._query_cache[cache_key] = (
            result,
            cached_summary,
            cached_diagnostics,
        )
        return result

    def _global_lookup(
        self,
        query: str,
        query_tokens: list[str],
        max_chunks: int,
        max_tokens: int,
        date_filter: set[int] | None = None,
        after: str | None = None,
        before: str | None = None,
        half_life: float = 30.0,
        threshold_ratio: float = 0.2,
        depth: str = "full",
        include_archived: bool = False,
        include_historical: bool = False,
        emb_weight: float = 1.0,
        knowledge_boost: float = 2.0,
        now: datetime | None = None,
        max_knowledge: int | None = None,
        intent: str = "",
        min_confidence: float = 0.0,
        context: int = 0,
        agent_id: str | None = None,
        detect_contradictions: bool = True,
    ) -> str:
        """Score all chunks globally, return top-K."""
        if self._db and (self._rowid_to_idx or self._db.knowledge_count() > 0):
            return self._global_lookup_fts(
                query, max_chunks, max_tokens, date_filter,
                after, before,
                half_life, threshold_ratio, depth, include_archived,
                include_historical,
                emb_weight=emb_weight, knowledge_boost=knowledge_boost,
                now=now, max_knowledge=max_knowledge, intent=intent,
                min_confidence=min_confidence, context=context,
                agent_id=agent_id,
                detect_contradictions=detect_contradictions,
            )
        return self._global_lookup_bm25(
            query, query_tokens, max_chunks, max_tokens, date_filter,
            half_life, threshold_ratio, depth,
            emb_weight=emb_weight, now=now, agent_id=agent_id,
        )

    def _global_lookup_fts(
        self,
        query: str,
        max_chunks: int,
        max_tokens: int,
        date_filter: set[int] | None,
        after: str | None,
        before: str | None,
        half_life: float,
        threshold_ratio: float,
        depth: str = "full",
        include_archived: bool = False,
        include_historical: bool = False,
        emb_weight: float = 1.0,
        knowledge_boost: float = 2.0,
        now: datetime | None = None,
        max_knowledge: int | None = None,
        intent: str = "",
        min_confidence: float = 0.0,
        context: int = 0,
        agent_id: str | None = None,
        detect_contradictions: bool = True,
    ) -> str:
        """Global lookup using FTS5 (SQLite backend)."""
        # Extract entities once and share across knowledge + FTS search
        query_entities = [] if _env_flag("SYNAPT_DISABLE_ENTITY_COLLECTION") else extract_entities(query)

        # Search knowledge nodes first (ranked higher via boost)
        knowledge_results = self._search_knowledge(
            query, max_chunks, include_historical=include_historical,
            knowledge_boost=knowledge_boost, emb_weight=emb_weight,
            query_entities=query_entities, intent=intent,
            after=after, before=before,
            detect_contradictions=detect_contradictions,
        )
        semantic_search_used = self._last_knowledge_semantic_used

        # Apply min_confidence filter (grep-style noise reduction)
        if min_confidence > 0 and knowledge_results:
            knowledge_results = [
                n for n in knowledge_results
                if n.get("confidence", 0) >= min_confidence
            ]

        allowed = self._allowed(date_filter, depth, agent_id)
        window = self._allowed_rows(allowed)

        def words(text: str, limit: int) -> list[tuple[int, float]]:
            return self._first_allowed(lambda n: self._db.fts_search(text, limit=-1 if n is None else n), limit, window)

        def raw(expression: str, limit: int) -> list[tuple[int, float]]:
            return self._first_allowed(
                lambda n: self._db.fts_search_raw(expression, limit=-1 if n is None else n), limit, window,
            )

        # Concise mode: search clusters directly, return only summaries
        if depth == "concise":
            if self._embed_provider:  # a keyword-only search has nothing to fill the vectors with
                self._start_knowledge_fill()  # after the facts were searched, so the search embeds its question first
            return self._concise_lookup(
                query, max_chunks, max_tokens, knowledge_results,
                include_archived,
                semantic_search_used=semantic_search_used,
                allowed=allowed,
                hits=() if allowed is None else raw(_escape_fts_query(query, use_or=True), max_chunks * 9),
            )

        fts_results = words(query, max_chunks * 10)
        if not fts_results and window is not None and len(_any_word_tokens(query)) > 1:
            # all words may be found only outside the filter; then any word will do, as when they are found nowhere
            fts_results = raw(_escape_fts_query(query, use_or=True), max_chunks * 10)
        sentence_ends = _sentence_end_rows(raw, query, max_chunks * 10 - len(fts_results))

        # Entity-anchored supplementary search: when the query mentions
        # entities, run two additional searches:
        # 1. Entity AND (content1 OR content2 OR ...) — finds entity
        #    chunks matching any content keyword. This is the key middle
        #    ground between strict AND (misses synonym/paraphrase) and
        #    pure entity search (too broad). Critical for multi-hop
        #    queries like "When did Caroline go to the LGBTQ support group?"
        #    where the AND query fails if the chunk uses "queer" instead.
        # 2. Entity-only search — catches chunks where entities co-occur
        #    but content words don't appear at all.
        #
        # For aggregation intent, entity-only search is the primary signal
        # since content terms ("activities", "partake") are too abstract to
        # match concrete answers ("plays guitar", "goes hiking"). Tier
        # discounts are reduced to near-parity with Tier 1.
        is_aggregation = intent == "aggregation"
        if query_entities and not _env_flag("SYNAPT_DISABLE_ENTITY_COLLECTION"):
            from synapt.recall.storage import (
                _build_entity_anchored_query,
                _FTS_WEIGHTS,
            )
            entity_tokens = sorted(query_entities)  # deterministic ordering
            all_tokens = _escape_fts_tokens(query)
            content_tokens = [t for t in all_tokens if t.lower().strip('"') not in query_entities]
            seen_rowids = {r for r, _ in fts_results}

            # Tier 2: Entity-anchored OR (entity AND (content1 OR content2 ...))
            # Discount: 0.95 — slightly below tier 1 (full AND) which has
            # stronger co-occurrence signal. Aggregation: 0.98 (near-parity).
            t2_discount = 0.98 if is_aggregation else 0.95
            if content_tokens:
                anchored_q = _build_entity_anchored_query(entity_tokens, content_tokens)
                if anchored_q:
                    try:
                        anchored_rows = raw(anchored_q, max_chunks * 8)
                        for rowid, score in anchored_rows:
                            if rowid not in seen_rowids:
                                fts_results.append((rowid, score * t2_discount))
                                seen_rowids.add(rowid)
                    except Exception as exc:
                        logger.debug(
                            "Entity-anchored FTS query failed: %s: %s",
                            anchored_q, error_trace(exc),
                        )

            # Tier 2.5: Per-entity search for multi-entity queries.
            # When the query mentions 2+ entities (e.g., "What do Jon and
            # Gina have in common?"), searching "jon AND gina" only finds
            # chunks where both co-occur. But the answer often requires
            # combining facts from individual entity chunks (Jon's hobbies
            # from one session + Gina's hobbies from another).
            # Aggregation: 0.95 discount (from 0.90) since per-entity is
            # the primary gathering mechanism.
            t25_discount = 0.95 if is_aggregation else 0.90
            if len(entity_tokens) >= 2 and content_tokens:
                for ent in entity_tokens:
                    per_ent_q = _build_entity_anchored_query([ent], content_tokens)
                    if per_ent_q:
                        try:
                            per_ent_rows = raw(per_ent_q, max_chunks * 4)
                            for rowid, score in per_ent_rows:
                                if rowid not in seen_rowids:
                                    fts_results.append((rowid, score * t25_discount))
                                    seen_rowids.add(rowid)
                        except Exception as exc:
                            logger.debug(
                                "Per-entity FTS query failed: %s: %s",
                                per_ent_q, error_trace(exc),
                            )

            # Tier 3: Entity-only search (broadest)
            # Discount: 0.85 — weakest signal, just entity mention.
            # For multi-entity queries, search each entity individually
            # to avoid requiring co-occurrence.
            # Aggregation: 0.95 discount and larger limits — entity-only
            # is the primary retrieval mechanism for gathering scattered
            # facts about a person/topic across many sessions.
            t3_discount_multi = 0.95 if is_aggregation else 0.80
            t3_discount_single = 0.95 if is_aggregation else 0.85
            t3_limit_multi = max_chunks * 6 if is_aggregation else max_chunks * 3
            t3_limit_single = max_chunks * 8 if is_aggregation else max_chunks * 5
            if len(entity_tokens) >= 2:
                for ent in entity_tokens:
                    ent_fts = words(ent, t3_limit_multi)
                    for rowid, score in ent_fts:
                        if rowid not in seen_rowids:
                            fts_results.append((rowid, score * t3_discount_multi))
                            seen_rowids.add(rowid)
            else:
                entity_query = " ".join(entity_tokens)
                entity_fts = words(entity_query, t3_limit_single)
                for rowid, score in entity_fts:
                    if rowid not in seen_rowids:
                        fts_results.append((rowid, score * t3_discount_single))
                        seen_rowids.add(rowid)

        # Convert rowids to chunk indices, only those the filters allow
        candidates = self._admitted(fts_results, allowed)
        shown = {rowid for rowid, _ in fts_results}
        more = self._admitted([row for row in sentence_ends if row[0] not in shown], allowed, read=False)
        reference_candidates = sorted(candidates, key=lambda x: x[1], reverse=True)

        # Recency decay — applied BEFORE RRF intentionally.
        # RRF is rank-based (not score-based), so decaying scores here biases
        # the *ranks* that RRF sees. Both BM25 and embedding lists are decayed
        # symmetrically, so recent results rank higher in both lists and RRF
        # naturally promotes them. This differs from pure RRF (score-agnostic)
        # but produces better results for session recall where recency matters.
        candidates = self._decay_candidates(candidates, half_life, now=now)
        more = self._weigh_added(more, reference_candidates, threshold_ratio, half_life, now)

        # Hybrid search: RRF fusion between BM25/FTS and embedding similarity.
        # Unlike the old additive boost (score + sim * 3.0), RRF can surface
        # results that BM25 missed entirely — critical for paraphrased queries.
        if self._embed_provider:  # a keyword-only search has nothing to compare the vectors with
            self._ensure_embeddings_loaded()
        if self._embed_provider and self._has_chunk_embeddings():
            try:
                from synapt.recall.hybrid import weighted_rrf_merge
                q_emb = self._embed_provider.embed_single(query)

                # BM25/FTS ranked list (idx, score)
                bm25_ranked = sorted(candidates, key=lambda x: x[1], reverse=True)
                bm25_ranked_ref = reference_candidates

                # Embedding ranked list (rowid, sim) → convert to (idx, sim)
                emb_raw = self._nearest_rows(q_emb, max_chunks * 10, window)
                semantic_search_used = True
                emb_ranked = self._admitted(emb_raw, allowed)
                emb_ranked_ref = list(emb_ranked)
                emb_ranked = self._decay_candidates(emb_ranked, half_life, now=now)

                # Weighted RRF merge — emb_weight from intent classification
                _bm25_floor = int(os.environ.get("SYNAPT_BM25_FLOOR", "0"))
                reference_candidates = weighted_rrf_merge(
                    bm25_ranked_ref, emb_ranked_ref, emb_weight=emb_weight,
                    bm25_floor=_bm25_floor,
                )
                merged = weighted_rrf_merge(
                    bm25_ranked, emb_ranked, emb_weight=emb_weight,
                    bm25_floor=_bm25_floor,
                )
                candidates = merged
            except Exception as e:
                logger.warning("Hybrid search failed, using BM25 only: %s", error_reason(e, ": "))
                candidates.sort(key=lambda x: x[1], reverse=True)
        else:
            logger.debug("Semantic search unavailable — using keyword matching only")
            candidates.sort(key=lambda x: x[1], reverse=True)

        top = [(i, s) for i, s in candidates[:max_chunks * 2] if s > 0]

        # Embeddings "available" must cover the knowledge-only store: the
        # provider may be active with knowledge embeddings and zero chunk
        # embeddings, and a miss that reports "semantic search unavailable"
        # tells an agent to install what it already has (measured: the line told an agent to install what it already has).
        has_emb = bool(
            self._embed_provider
            and (self._has_chunk_embeddings() or self._knowledge_embeddings)
        )
        top = self._apply_threshold_with_diagnostics(
            top, threshold_ratio, "fts_global",
            date_filter_active=date_filter is not None,
            reference_candidates=reference_candidates,
            embeddings_available=has_emb,
            semantic_search_used=semantic_search_used,
        )

        # Cross-encoder reranking (Phase 2): rerank after threshold so
        # threshold operates on RRF scores (correct domain), not cross-encoder
        # logits which can be negative and break ratio-based filtering.
        top = self._rerank_candidates(query, top)

        # Cross-session expansion: follow pre-computed links to ensure
        # results span multiple sessions when initial retrieval clusters.
        top = self._expand_cross_session(top, max_chunks, allowed)

        # Pass extra candidates to _format_results to compensate for
        # near-duplicate filtering — the token budget is the real limiter.
        # Context expansion (grep -C): for each matched chunk, also include
        # surrounding chunks from the same session.
        dedup_headroom = _dedup_limit(max_chunks)
        if context > 0:
            top = self._with_neighbours(top, context, set(), allowed)
        top = top[:dedup_headroom]
        room = dedup_headroom - len(top)
        more = self._added_after(top, more, room, query)
        if context > 0:
            more = self._with_neighbours(more, context, {idx for idx, _ in top}, allowed)[:room]
        return self._format_results(
            [*top, *more], max_tokens, added={idx for idx, _ in more},
            knowledge_results=knowledge_results,
            query=query,
            max_knowledge=max_knowledge,
            intent=intent,
            agent_id=agent_id,
            allowed=allowed,
        )

    def _concise_lookup(
        self,
        query: str,
        max_chunks: int,
        max_tokens: int,
        knowledge_results: list[dict] | None = None,
        include_archived: bool = False,
        semantic_search_used: bool = False,
        allowed: set[int] | None = None,
        hits: list[tuple[int, float]] | tuple = (),
    ) -> str:
        """Search clusters directly and return only summaries.

        Used by depth="concise" — shows high-level topic overview without
        individual chunk details. Each cluster is rendered as a compact block.

        With *allowed* (the chunks the filters let in), a topic is found and ranked by its chunks among *hits* (database
        rows already in *allowed*) and shows only their words; a hit in no topic shows as its turn, cut short.
        """
        loose: list[int] = []
        if allowed is not None:
            score_by_id: dict[str, tuple[float, int]] = {}
            for rowid, score in hits:
                idx = self._rowid_to_idx.get(rowid)
                if idx is not None:
                    score_by_id.setdefault(self.chunks[idx].id, (score, idx))
            best: dict[str, float] = {}
            topical: set[str] = set()
            for chunk_id, cluster_id in self._db.clusters_for_chunk_ids(list(score_by_id), include_archived):
                topical.add(chunk_id)
                best[cluster_id] = max(best.get(cluster_id, float("-inf")), score_by_id[chunk_id][0])
            cluster_hits = sorted(best.items(), key=lambda item: item[1], reverse=True)[:max_chunks * 3]
            loose = [idx for chunk_id, (_, idx) in score_by_id.items() if chunk_id not in topical][:max_chunks]
            more_hits = []
        else:
            cluster_hits = self._db.cluster_fts_search(
                query, limit=max_chunks * 3, include_archived=include_archived, sentence_ends=False,
            )
            # Fallback: if cluster FTS found nothing, search chunks and map to
            # parent clusters so concise mode has the same coverage as full mode.
            if not cluster_hits and self._db:
                cluster_hits = self._db.chunk_fts_to_clusters(
                    query, limit=max_chunks * 3, include_archived=include_archived,
                )
            # What only the end of a sentence brings in comes after all of the above and takes only the room left
            found = {cluster_id for cluster_id, _ in cluster_hits}
            more_hits = [row for row in self._db.cluster_fts_search(
                query, limit=max_chunks * 3, include_archived=include_archived,
            ) if row[0] not in found]
        if not cluster_hits and not knowledge_results and not more_hits and not loose:
            self._last_diagnostics = SearchDiagnostics(
                total_chunks=len(self.chunks),
                total_sessions=len(self.sessions),
                candidates_found=0,
                search_mode="concise",
                embeddings_available=bool(self._embed_provider),
                semantic_search_used=semantic_search_used,
                reason="no_matches",
                oldest_indexed_at=self._oldest_indexed_at,
            )
            return ""

        wm = self._working_memory
        lines = ["Past session context:"]
        token_count = 0
        access_items: list[dict] = []

        # Re-rank cluster hits by durability: durable clusters are more
        # valuable in concise mode (high-level context). Ephemeral clusters
        # (debugging narration, navigation) get score discounts. Computed
        # BEFORE the knowledge loop so a token reservation can be made for
        # it below — knowledge rows carry a static confidence*specificity*
        # knowledge_boost multiplier clusters never get, so without a floor
        # a handful of off-topic-but-boosted knowledge rows can consume the
        # entire budget before cluster_hits is even considered (reproduced
        # live: off-topic knowledge rows scoring 27-44 ran ahead of clusters
        # on-topic for the query, scoring ~12.65).
        _durability_mult = {"durable": 1.0, "mixed": 0.8, "ephemeral": 0.5}

        def ranked(rows: list[tuple[str, float]]) -> list[tuple[str, float, dict]]:
            hits = []
            for cluster_id, score in rows:
                info = self._db.get_cluster(cluster_id)
                if info is None:
                    continue
                dur = info.get("durability", "")
                mult = _durability_mult.get(dur, 0.7)  # unclassified = 0.7
                hits.append((cluster_id, score * mult, info))
            return sorted(hits, key=lambda x: x[1], reverse=True)

        ranked_hits = ranked(cluster_hits)

        # Reserve budget for at least the top MIN_CLUSTER_SURVIVORS cluster
        # hits so an off-topic knowledge row can never fully displace them —
        # a floor on cluster survival, not a floor on knowledge eligibility,
        # since knowledge and cluster scores are not on a comparable scale
        # (knowledge_boost alone can 2x a score; nothing on the cluster side
        # corresponds to it). When there are no cluster hits to reserve for
        # (e.g. the query only matches knowledge), the reservation is zero
        # and knowledge rows behave exactly as before.
        MIN_CLUSTER_SURVIVORS = 2
        reserved_tokens = 0
        for cluster_id, score, info in ranked_hits[:MIN_CLUSTER_SURVIVORS]:
            reserved_tokens += len(self._format_cluster_block(cluster_id, info, query=query, allowed=allowed)) // 4
        knowledge_ceiling = max(0, max_tokens - reserved_tokens)

        # Knowledge nodes first, but never past the reserved cluster floor.
        # The "show at least one item even if it's oversized" leniency only
        # applies when there is nothing else to fall back on (no cluster
        # hits) -- otherwise a single oversized knowledge block would still
        # consume the whole budget on its first iteration and defeat the
        # reservation above before it ever gets a chance to matter.
        plain_nodes = [node for node in knowledge_results or [] if not node.get("added")]
        more_nodes = [node for node in knowledge_results or [] if node.get("added")]
        for nodes, hits, ceiling in (
            (plain_nodes, ranked_hits, knowledge_ceiling), (more_nodes, ranked(more_hits), max_tokens),
        ):
            for node in nodes:
                block = self._format_knowledge_block(node)
                block_tokens = len(block) // 4
                allow_oversized_first = len(lines) == 1 and not ranked_hits
                if token_count + block_tokens > ceiling and not allow_oversized_first:
                    break
                lines.append(block)
                token_count += block_tokens
                item_id = node.get("id", "")
                access_items.append({
                    "item_type": "knowledge",
                    "item_id": item_id,
                    "score": node.get("score", 0.0),
                })
                wm.record("knowledge", item_id, node.get("content", ""))

            # Cluster summaries — pass query for snippet extraction
            for cluster_id, score, info in hits:
                block = self._format_cluster_block(cluster_id, info, query=query, allowed=allowed)
                block_tokens = len(block) // 4
                if token_count + block_tokens > max_tokens and len(lines) > 1:
                    break
                lines.append(block)
                token_count += block_tokens
                access_items.append({
                    "item_type": "cluster",
                    "item_id": cluster_id,
                    "score": score,
                })
                wm.record("cluster", cluster_id, info.get("topic", ""))

        for idx in loose:
            chunk = self._get_chunk(idx)
            header = self._format_chunk_block(idx).split("\n", 1)[0]
            turn = f"User: {chunk.user_text}\nAssistant: {chunk.assistant_text}"
            block = f"{header}\n{_extract_snippet(turn, query)}"
            if token_count + len(block) // 4 > max_tokens and len(lines) > 1:
                break
            lines.append(block)
            token_count += len(block) // 4

        # Record access (fire-and-forget)
        for item in access_items:
            if query:
                item["query"] = query
            if self._current_session_id:
                item["session_id"] = self._current_session_id
        if access_items and self._db:
            with self._own_write():
                try:
                    self._db.record_access(access_items, context="search")
                except Exception:
                    pass

                try:
                    from synapt.recall.promotion import (
                        check_promotions, execute_cheap_promotions,
                    )
                    for item in access_items:
                        actions = check_promotions(
                            self._db, item["item_type"], item["item_id"],
                        )
                        if actions:
                            execute_cheap_promotions(
                                self._db, item["item_type"],
                                item["item_id"], actions,
                            )
                except Exception:
                    pass

        if len(lines) <= 1:
            return ""
        return "\n".join(lines)

    def _global_lookup_bm25(
        self,
        query: str,
        query_tokens: list[str],
        max_chunks: int,
        max_tokens: int,
        date_filter: set[int] | None,
        half_life: float,
        threshold_ratio: float,
        depth: str = "full",
        emb_weight: float = 1.0,
        now: datetime | None = None,
        agent_id: str | None = None,
    ) -> str:
        """Global lookup using in-memory BM25 (legacy fallback)."""
        # BM25 path has no cluster FTS — concise mode requires FTS5
        if depth == "concise":
            self._last_diagnostics = SearchDiagnostics(
                total_chunks=len(self.chunks),
                total_sessions=len(self.sessions),
                candidates_found=0,
                search_mode="concise",
                embeddings_available=False,
                reason="no_matches",
                oldest_indexed_at=self._oldest_indexed_at,
            )
            return ""

        scores = self._ensure_bm25().score(query_tokens)

        # Zero out the chunks the filters leave out
        allowed = self._allowed(date_filter, depth, agent_id)
        if allowed is not None:
            for i in range(len(scores)):
                if i not in allowed:
                    scores[i] = 0.0

        reference_ranked = sorted(
            [(i, s) for i, s in enumerate(scores) if s > 0],
            key=lambda x: x[1], reverse=True,
        )

        if half_life > 0:
            scores = self._apply_recency_decay(scores, half_life=half_life, now=now)

        # Hybrid search: RRF fusion (same as FTS path but using in-memory BM25)
        semantic_search_used = False
        if self._embeddings and self._embed_provider:
            try:
                from synapt.recall.hybrid import (
                    embedding_search, weighted_rrf_merge,
                )
                q_emb = self._embed_provider.embed_single(query)

                # BM25 ranked list
                bm25_ranked = sorted(
                    [(i, s) for i, s in enumerate(scores) if s > 0],
                    key=lambda x: x[1], reverse=True,
                )
                bm25_ranked_ref = reference_ranked

                # Embedding ranked list (using in-memory embeddings)
                emb_dict = {i: emb for i, emb in enumerate(self._embeddings)}
                emb_raw = self._first_allowed(
                    lambda n: embedding_search(q_emb, emb_dict, limit=len(emb_dict) if n is None else n),
                    max_chunks * 10, allowed,
                )
                semantic_search_used = True
                emb_ranked = list(emb_raw)
                emb_ranked_ref = list(emb_ranked)

                reference_ranked = weighted_rrf_merge(
                    bm25_ranked_ref, emb_ranked_ref, emb_weight=emb_weight,
                )
                merged = weighted_rrf_merge(
                    bm25_ranked, emb_ranked, emb_weight=emb_weight,
                )
                top = [(i, s) for i, s in merged[:max_chunks * 2] if s > 0]
            except Exception as e:
                logger.warning("Hybrid search failed, using BM25 only: %s", error_reason(e, ": "))
                ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
                top = [(i, s) for i, s in ranked[:max_chunks * 2] if s > 0]
        else:
            ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
            top = [(i, s) for i, s in ranked[:max_chunks * 2] if s > 0]

        has_emb = bool(self._embeddings and self._embed_provider)
        top = self._apply_threshold_with_diagnostics(
            top, threshold_ratio, "bm25_global",
            date_filter_active=date_filter is not None,
            reference_candidates=reference_ranked,
            embeddings_available=has_emb,
            semantic_search_used=semantic_search_used,
        )

        # Cross-encoder reranking (Phase 2): after threshold (see fts_global)
        top = self._rerank_candidates(query, top)
        top = self._expand_cross_session(top, max_chunks, allowed)

        dedup_headroom = _dedup_limit(max_chunks)
        return self._format_results(top[:dedup_headroom], max_tokens, query=query, agent_id=agent_id, allowed=allowed)

    def _progressive_lookup(
        self,
        query: str,
        query_tokens: list[str],
        max_chunks: int,
        max_tokens: int,
        max_sessions: int,
        date_filter: set[int] | None = None,
        after: str | None = None,
        before: str | None = None,
        half_life: float = 30.0,
        threshold_ratio: float = 0.2,
        depth: str = "full",
        include_historical: bool = False,
        emb_weight: float = 1.0,
        knowledge_boost: float = 2.0,
        now: datetime | None = None,
        max_knowledge: int | None = None,
        intent: str = "",
        agent_id: str | None = None,
        detect_contradictions: bool = True,
    ) -> str:
        """Search sessions newest-first, stop early if enough hits found."""
        # Knowledge results are always searched globally (not per-session)
        knowledge_results = (
            self._search_knowledge(
                query, max_chunks, include_historical=include_historical,
                knowledge_boost=knowledge_boost, emb_weight=emb_weight,
                intent=intent, after=after, before=before,
                detect_contradictions=detect_contradictions,
            )
            if self._db else []
        )
        knowledge_semantic_search_used = self._last_knowledge_semantic_used

        if self._db and self._rowid_to_idx:
            return self._progressive_lookup_fts(
                query, max_chunks, max_tokens, max_sessions,
                date_filter, half_life, threshold_ratio,
                knowledge_results=knowledge_results,
                emb_weight=emb_weight,
                depth=depth,
                now=now,
                max_knowledge=max_knowledge,
                intent=intent,
                agent_id=agent_id,
                semantic_search_used=knowledge_semantic_search_used,
            )
        return self._progressive_lookup_bm25(
            query, query_tokens, max_chunks, max_tokens, max_sessions,
            date_filter, half_life, threshold_ratio,
            depth=depth,
            now=now,
            agent_id=agent_id,
        )

    def _progressive_lookup_fts(
        self,
        query: str,
        max_chunks: int,
        max_tokens: int,
        max_sessions: int,
        date_filter: set[int] | None,
        half_life: float,
        threshold_ratio: float,
        knowledge_results: list[dict] | None = None,
        depth: str = "full",
        emb_weight: float = 1.0,
        now: datetime | None = None,
        max_knowledge: int | None = None,
        intent: str = "",
        agent_id: str | None = None,
        semantic_search_used: bool = False,
    ) -> str:
        """Progressive session search using FTS5 (SQLite backend)."""
        hits: list[tuple[int, float]] = []
        sessions_searched = 0
        BM25_THRESHOLD = 2.0
        searched: set[str] = set()
        allowed = self._allowed(date_filter, depth, agent_id)
        window = self._allowed_rows(allowed)

        for session_id in self._session_order:
            if sessions_searched >= max_sessions:
                break

            fts_results = self._first_allowed(
                lambda n: self._db.fts_search_by_session(query, [session_id], limit=-1 if n is None else n),
                max_chunks * 5, window,
            )
            session_hits = self._admitted(fts_results, allowed)

            if not session_hits:
                continue

            searched.add(session_id)
            hits.extend(session_hits)
            sessions_searched += 1

            high_quality = sum(1 for _, s in hits if s > BM25_THRESHOLD)
            if high_quality >= 3 and len(hits) >= max_chunks:
                break

        # Sentence ends: from the sessions above, then from the newest others while max_sessions allows
        shown = {idx for idx, _ in hits}
        sentence_ends = _sentence_end_rows(
            lambda expression, limit: self._first_allowed(
                lambda n: self._db.fts_search_raw(expression, limit=-1 if n is None else n), limit, window,
            ),
            query, max_chunks * 2 - len(hits),
        )
        more = [row for row in self._admitted(sentence_ends, allowed, read=False) if row[0] not in shown]
        holding = {self.chunks[idx].session_id for idx, _ in more} - searched
        searched.update([sid for sid in self._session_order if sid in holding][:max(0, max_sessions - len(searched))])
        more = [row for row in more if self.chunks[row[0]].session_id in searched]
        sessions_searched = len(searched)
        reference_hits = sorted(hits, key=lambda x: x[1], reverse=True)

        # Recency decay — applied BEFORE RRF intentionally (see _global_lookup_fts
        # for rationale). Both BM25 and embedding lists are decayed symmetrically
        # so RRF ranks reflect recency bias consistently.
        hits = self._decay_candidates(hits, half_life, now=now)
        more = self._weigh_added(more, reference_hits, threshold_ratio, half_life, now)

        # Hybrid: merge FTS progressive hits with global embedding search.
        # Progressive FTS is session-scoped, but embeddings intentionally
        # search globally — semantic recall should be broader than keyword
        # recall, surfacing paraphrased matches from any session even when
        # max_sessions limits the BM25 search window.
        if self._embed_provider:  # a keyword-only search has nothing to compare the vectors with
            self._ensure_embeddings_loaded()
        if self._embed_provider and self._has_chunk_embeddings():
            try:
                from synapt.recall.hybrid import weighted_rrf_merge
                q_emb = self._embed_provider.embed_single(query)
                emb_raw = self._nearest_rows(q_emb, max_chunks * 5, window)
                semantic_search_used = True
                emb_ranked = self._admitted(emb_raw, allowed)
                emb_ranked_ref = list(emb_ranked)
                emb_ranked = self._decay_candidates(emb_ranked, half_life, now=now)

                bm25_ranked = sorted(hits, key=lambda x: x[1], reverse=True)
                reference_hits = weighted_rrf_merge(
                    reference_hits, emb_ranked_ref, emb_weight=emb_weight,
                )
                merged = weighted_rrf_merge(
                    bm25_ranked, emb_ranked, emb_weight=emb_weight,
                )
                hits = merged
            except Exception as e:
                logger.warning("Progressive hybrid failed: %s", error_reason(e, ": "))
                hits.sort(key=lambda x: x[1], reverse=True)
        else:
            hits.sort(key=lambda x: x[1], reverse=True)

        # Bound candidates before expensive operations
        hits = hits[:max_chunks * 2]

        hits = self._apply_threshold_with_diagnostics(
            hits, threshold_ratio, "fts_progressive",
            date_filter_active=date_filter is not None,
            sessions_searched=sessions_searched,
            reference_candidates=reference_hits,
            semantic_search_used=semantic_search_used,
        )

        # Cross-encoder reranking (Phase 2): after threshold (see fts_global)
        hits = self._rerank_candidates(query, hits)
        hits = self._expand_cross_session(hits, max_chunks, allowed)[:max_chunks]
        room = max_chunks - len(hits)
        more = self._added_after(hits, more, room, query)

        return self._format_results(
            [*hits, *more], max_tokens, added={idx for idx, _ in more},
            knowledge_results=knowledge_results,
            query=query,
            max_knowledge=max_knowledge,
            intent=intent,
            agent_id=agent_id,
            allowed=allowed,
        )

    def _progressive_lookup_bm25(
        self,
        query: str,
        query_tokens: list[str],
        max_chunks: int,
        max_tokens: int,
        max_sessions: int,
        date_filter: set[int] | None,
        half_life: float,
        threshold_ratio: float,
        depth: str = "full",
        now: datetime | None = None,
        agent_id: str | None = None,
    ) -> str:
        """Progressive session search using in-memory BM25 (legacy fallback)."""
        bm25_scores = self._ensure_bm25().score(query_tokens)
        allowed = self._allowed(date_filter, depth, agent_id)
        reference_scores = list(bm25_scores)

        if half_life > 0:
            bm25_scores = self._apply_recency_decay(
                bm25_scores, half_life=half_life, now=now,
            )

        session_chunk_indices: dict[str, list[int]] = {}
        for i, chunk in enumerate(self.chunks):
            if allowed is not None and i not in allowed:
                continue
            session_chunk_indices.setdefault(chunk.session_id, []).append(i)

        hits: list[tuple[int, float]] = []
        sessions_searched = 0
        BM25_THRESHOLD = 2.0

        for session_id in self._session_order:
            if sessions_searched >= max_sessions:
                break
            indices = session_chunk_indices.get(session_id, [])
            if not indices:
                continue
            session_hits = [(i, bm25_scores[i]) for i in indices if bm25_scores[i] > 0]
            session_hits.sort(key=lambda x: x[1], reverse=True)
            hits.extend(session_hits)
            sessions_searched += 1

            high_quality = sum(1 for _, s in hits if s > BM25_THRESHOLD)
            if high_quality >= 3 and len(hits) >= max_chunks:
                break

        reference_hits = [(i, reference_scores[i]) for i, _ in hits]
        reference_hits.sort(key=lambda x: x[1], reverse=True)
        hits.sort(key=lambda x: x[1], reverse=True)

        # Bound candidates before expensive operations
        hits = hits[:max_chunks * 2]

        hits = self._apply_threshold_with_diagnostics(
            hits, threshold_ratio, "bm25_progressive",
            date_filter_active=date_filter is not None,
            sessions_searched=sessions_searched,
            reference_candidates=reference_hits,
        )

        # Cross-encoder reranking (Phase 2): after threshold (see fts_global)
        hits = self._rerank_candidates(query, hits)
        hits = self._expand_cross_session(hits, max_chunks, allowed)

        return self._format_results(
            hits[:max_chunks], max_tokens,
            query=query,
            agent_id=agent_id,
            allowed=allowed,
        )


    def _session_time_bounds(self, session_id: str) -> tuple[str, str] | None:
        """The earliest and latest chunk timestamp of one session, as the chunk date filter reads timestamps.

        None when the session has no chunk here (pruned, archived, never indexed) or no chunk carries a timestamp.
        Cached per index: one pass over a session's chunks, however many nodes cite it.
        """
        cache = self.__dict__.setdefault("_session_bounds_cache", {})
        if session_id in cache:
            return cache[session_id]
        stamps = [c.timestamp for c in self.sessions.get(session_id, ()) if c.timestamp]
        cache[session_id] = (min(stamps), max(stamps)) if stamps else None
        return cache[session_id]

    def _knowledge_evidence_outside(
        self, node: dict, after: str | None, before: str | None,
    ) -> bool:
        """True when after/before exclude a knowledge node by the dates of the sessions it came from.

        created_at and updated_at are consolidation run-time, not event-time, so they are never used. The node's
        evidence is its source sessions, read with the chunk rule's own meaning: the node is out of ``after`` when the
        NEWEST chunk across its sessions is before ``after``, and out of ``before`` when the OLDEST chunk across them is
        at or after ``before``. A session that straddles the bound keeps the node. A node with no source session, or
        whose sessions resolve to no chunk, is kept: its chronology is unknown, and unknown is not excluded.
        """
        bounds = [
            b for b in (self._session_time_bounds(sid) for sid in node.get("source_sessions") or ()) if b
        ]
        if not bounds:
            return False
        if after and max(hi for _, hi in bounds) < after:
            return True
        if before and min(lo for lo, _ in bounds) >= before:
            return True
        return False


    def _search_knowledge(
        self,
        query: str,
        max_results: int = 5,
        include_historical: bool = False,
        knowledge_boost: float = 2.0,
        emb_weight: float = 1.0,
        query_entities: set[str] | None = None,
        intent: str = "",
        after: str | None = None,
        before: str | None = None,
        detect_contradictions: bool = True,
    ) -> list[dict]:
        """Search knowledge nodes via FTS5 + embedding hybrid.

        Returns a list of knowledge node dicts with an added 'score' key.
        Knowledge nodes are boosted by ``knowledge_boost`` vs chunk scores.
        If include_historical is True, also returns contradicted/superseded nodes.
        """
        self._last_knowledge_semantic_used = False
        if not self._db:
            return []
        try:
            # Aggregation queries gather facts scattered across many sessions,
            # so widen the search net to surface more knowledge nodes.
            search_mult = 4 if intent == "aggregation" else 2
            if after or before:
                # The date rule drops nodes AFTER this cut, so with a bound the cut must be wide enough that older
                # nodes outranking the in-window ones cannot fill it (measured on a real store: the plain top-2x came
                # back short in 6 of 36 query/bound pairs).
                search_mult *= 10
            fts_hits = self._db.knowledge_fts_search(
                query, limit=max_results * search_mult,
                include_historical=include_historical, sentence_ends=False,
            )
            # Kept apart from fts_hits: the merge and the gates below judge by what the plain search finds
            with_sentence_ends = dict(self._db.knowledge_fts_search(
                query, limit=max_results * search_mult, include_historical=include_historical,
            ))

            # Aggregation entity-only search: for queries like "What activities
            # does Melanie do?", content words ("activities", "do") are too
            # abstract to match knowledge nodes ("plays guitar"). Search by
            # entity name alone to gather all facts about the person/topic.
            if intent == "aggregation" and query_entities:
                seen_kn = {r for r, _ in fts_hits}
                for ent in sorted(query_entities):
                    ent_hits = self._db.knowledge_fts_search(
                        ent, limit=max_results * 3,
                        include_historical=include_historical, sentence_ends=False,
                    )
                    for rowid, score in self._db.knowledge_fts_search(
                        ent, limit=max_results * 3, include_historical=include_historical,
                    ):
                        with_sentence_ends.setdefault(rowid, score * 0.90)
                    for rowid, score in ent_hits:
                        if rowid not in seen_kn:
                            fts_hits.append((rowid, score * 0.90))
                            seen_kn.add(rowid)

            # Hybrid: also search knowledge embeddings
            if self._embed_provider:  # a keyword-only search has nothing to compare the vectors with
                self._ensure_knowledge_embeddings_loaded()
            emb_hits: list[tuple[int, float]] = []
            if self._embed_provider and self._knowledge_embeddings:
                try:
                    from synapt.recall.hybrid import embedding_search
                    q_emb = self._embed_provider.embed_single(query)
                    emb_hits = embedding_search(
                        q_emb, self._knowledge_embeddings,
                        limit=max_results * search_mult,
                    )
                    self._last_knowledge_semantic_used = True
                except Exception:
                    pass

            # Merge FTS and embedding results via RRF
            if fts_hits and emb_hits:
                from synapt.recall.hybrid import weighted_rrf_merge
                merged = weighted_rrf_merge(
                    fts_hits, emb_hits, emb_weight=emb_weight,
                )
            elif fts_hits:
                merged = fts_hits
            elif emb_hits:
                merged = emb_hits
            else:
                merged = []
            plain_rowids = {rowid for rowid, _ in merged}
            merged = _placed_after(merged, sorted(with_sentence_ends.items(), key=lambda x: x[1], reverse=True))
            if not merged:
                return []

            all_rowids = [r for r, _ in merged]
            # Use RRF-fused scores (not raw FTS/embedding scores) for ranking
            score_map = dict(merged)

            nodes_by_rowid = self._db.knowledge_by_rowid(all_rowids)
            # Coverage gate: require ≥1 distinct query token to appear in the
            # node content, OR a strong embedding match (sim > 0.4). This lets
            # semantic matches through even when BM25 tokens don't overlap.
            # Knowledge nodes are already distilled facts, so a single token
            # overlap (e.g. a person's name) is a meaningful signal.
            query_tokens = set(_search_tokens(query))
            # Words with letters beyond a to z count when they match and do not raise the bar: a question may name one
            # English word of a fact among many of its own.
            min_matches = max(1, round(sum(map(str.isascii, query_tokens)) * 0.2))
            plain_tokens = set(_tokenize(query))
            plain_min = max(1, round(sum(map(str.isascii, plain_tokens)) * 0.2))
            # Coverage gate: with keyword hits present, only a strong
            # embedding match (>0.4) bypasses the token-overlap requirement —
            # the merged ranking has keyword context, so weak semantic extras
            # are noise risk. On the semantic-only path (FTS found nothing —
            # the knowledge-only store a docs-only agent has), NO absolute
            # number separates related from unrelated: MiniLM's bands overlap
            # (measured pairs: a question-versus-fact pair can score
            # 0.307 while an unrelated pair scores 0.293 and a second
            # unrelated pair 0.225-0.213). The gate there is therefore
            # RELATIVE beside the absolute one: an emb-only hit must clear
            # 0.25 AND sit within 0.10 of the top hit — a strong hit pushes
            # near-miss noise out, and when nothing strong exists the
            # absolute floor keeps the weakest band out. Measured on the probe
            # pair: top 0.416 drops 0.293; a lone 0.307 top stands alone;
            # tops of 0.225 stay under the floor.
            if fts_hits:
                emb_rowids = {r for r, s in emb_hits if s > 0.4}
            else:
                top_sim = max(s for _, s in emb_hits) if emb_hits else 0.0
                emb_rowids = {
                    r for r, s in emb_hits
                    if s > 0.25 and s >= top_sim - 0.10
                }

            # Entity extraction: boost knowledge nodes mentioning query entities
            if query_entities is None:
                query_entities = extract_entities(query)

            # Filter expired knowledge nodes (valid_until in the past)
            now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%d")

            results = []
            seen_ids: set[str] = set()
            plain_ids: set[str] = set()
            for rowid in all_rowids:
                node = nodes_by_rowid.get(rowid)
                if not node:
                    continue
                # The loaded vectors are of facts that were active then; another process may have retired one since.
                if not include_historical and node.get("status", "active") != "active":
                    continue
                node_id = node.get("id", str(rowid))
                if node_id in seen_ids:
                    continue
                # Skip expired nodes unless include_historical is set
                if (
                    not include_historical
                    and not (intent == "temporal" and (after or before))
                    and knowledge_expired(node, now_iso)
                ):
                    continue  # Expired — skip
                temporal_overlap = True
                has_temporal_bounds = False
                if after or before:
                    # after/before bound saved knowledge for EVERY intent, as they bound chunks. A node is out when its
                    # validity window misses the bound, or when the sessions it came from do (see _knowledge_evidence_outside).
                    temporal_overlap, has_temporal_bounds = (
                        _knowledge_overlaps_temporal_window(node, after, before)
                    )
                    if not temporal_overlap or self._knowledge_evidence_outside(node, after, before):
                        self._facts_left_out.add(node.get("id"))
                        continue
                node_content = node.get("content", "")
                node_tokens = set(_search_tokens(node_content))
                token_overlap = len(query_tokens & node_tokens) >= min_matches
                strong_emb = rowid in emb_rowids
                # what today's gate lets in stays in: "release ... release." are two of its words and one of the search's
                plain_hit = rowid in plain_rowids and (
                    strong_emb or len(plain_tokens & set(_tokenize(node_content))) >= plain_min
                )
                if token_overlap or plain_hit or strong_emb:
                    conf = node.get("confidence", 0.5)
                    if not isinstance(conf, (int, float)):
                        conf = 0.5
                    # Confidence gate: low-confidence knowledge (<0.4) gets
                    # no boost to avoid polluting results with weak facts.
                    # Above the gate, scale by confidence AND specificity.
                    # Reuses consolidation's _lacks_specificity which checks
                    # file paths, versions, CLI flags, CamelCase/snake_case,
                    # PR/issue refs, and proper nouns. Short-but-specific
                    # facts like "Pin croniter to v1.3.8" get full boost.
                    if conf < 0.4:
                        effective_boost = 1.0
                    else:
                        if _env_flag("SYNAPT_DISABLE_SPECIFICITY_SCORING"):
                            specificity = 1.0
                        else:
                            from synapt.recall.consolidate import _lacks_specificity
                            if _lacks_specificity(node_content, threshold=200):
                                specificity = 0.5  # abstract/generic — reduced boost
                            else:
                                specificity = 1.0  # specific (paths, versions, names)
                        effective_boost = 1.0 + conf * specificity * knowledge_boost
                    # Entity boost: prefer knowledge about the specific
                    # entities mentioned in the query (e.g. person names).
                    if query_entities and not _env_flag("SYNAPT_DISABLE_ENTITY_COLLECTION"):
                        if any(e in node_content.lower() for e in query_entities):
                            effective_boost *= ENTITY_BOOST
                    # Category-intent alignment: boost knowledge nodes whose
                    # category matches the query intent. This ensures that
                    # decision queries surface decision nodes (not generic
                    # tooling/architecture), debug queries surface debugging
                    # nodes, etc.
                    node_cat = node.get("category", "")
                    aligned_cats = _CAT_INTENT_MAP.get(intent, set())
                    if node_cat in aligned_cats:
                        effective_boost *= 1.5
                    if (
                        intent == "temporal"
                        and temporal_overlap
                        and has_temporal_bounds
                    ):
                        effective_boost *= 1.2
                    raw_score = score_map.get(rowid, 0.0)
                    node["base_score"] = raw_score
                    node["score"] = raw_score * effective_boost
                    results.append(node)
                    seen_ids.add(node_id)
                    if plain_hit:
                        plain_ids.add(node_id)

            results.sort(key=lambda n: n.get("score", 0.0), reverse=True)
            # Nodes that only the end of a sentence brings in come last, after the weighting, so none pushes another out
            by_id = {n.get("id", ""): n for n in results}
            plain = [(key, n["score"]) for key, n in by_id.items() if key in plain_ids]
            added = [(key, n["score"]) for key, n in by_id.items() if key not in plain_ids]
            if plain and added:
                results = []
                for key, score in _placed_after(plain, added):
                    by_id[key]["score"] = score
                    results.append(by_id[key])
            for key, _ in added:
                by_id[key]["added"] = True

            # Confidence-based dedup: when multiple nodes share a lineage
            # (i.e. one superseded another), keep the highest-confidence one
            # as primary and demote others. This serves as the automatic
            # fallback when no user has resolved the contradiction.
            if include_historical:
                results = self._dedup_knowledge_by_lineage(results)

            # Co-retrieval conflict detection (Phase 8c): when two active
            # nodes in the same category have divergent content, queue a
            # pending contradiction for user review. Has its own try/except
            # internally — never disrupts search results. Callers that run many
            # searches nobody asked about pass detect_contradictions=False.
            # A node found by the end of a sentence alone is shown, but queues nothing.
            self._last_conflicts = (
                self._detect_co_retrieval_conflicts([n for n in results if n.get("id") in plain_ids])
                if detect_contradictions else []
            )

            return results
        except Exception:
            return []

    @staticmethod
    def _dedup_knowledge_by_lineage(nodes: list[dict]) -> list[dict]:
        """Within each lineage, keep only the highest-confidence node.

        Nodes without a lineage_id pass through unchanged. When two nodes
        share a lineage, the lower-confidence one is dropped — this is the
        confidence-based fallback for unresolved contradictions.
        """
        lineage_best: dict[str, dict] = {}
        no_lineage: list[dict] = []
        for node in nodes:
            lid = node.get("lineage_id", "")
            if not lid:
                no_lineage.append(node)
                continue
            existing = lineage_best.get(lid)
            if existing is None or node.get("confidence", 0) > existing.get("confidence", 0):
                lineage_best[lid] = node
        return no_lineage + list(lineage_best.values())

    def _detect_co_retrieval_conflicts(self, results: list[dict]) -> list[tuple[dict, dict]]:
        """Detect conflicting knowledge nodes in the same result set.

        When two active nodes share a category but have low keyword overlap
        (Jaccard < 0.3), they may contradict each other. Queues a pending
        contradiction for user review. Best-effort: never fails the search.

        Returns list of (old_node, new_node) pairs that were flagged, so
        callers can surface warnings in search results.
        """
        detected: list[tuple[dict, dict]] = []
        if not self._db or len(results) < 2:
            return detected
        # Only consider active, confident nodes
        active = [
            n for n in results
            if n.get("status", "active") == "active"
            and n.get("confidence", 0) >= 0.4
        ]
        if len(active) < 2:
            return detected
        try:
            # Pre-compute token sets once per node (avoids redundant
            # _tokenize calls in the pairwise loop)
            token_cache: dict[str, set[str]] = {}
            for node in active:
                nid = node.get("id", "")
                token_cache[nid] = set(_tokenize(node.get("content", "")))

            # Companion fix to the public recall#683 issue: ONE similarity
            # floor gates BOTH the queue insert and the search banner, so
            # the two surfaces stay one population. A co-retrieval pair is a
            # candidate contradiction only when its embedding cosine clears
            # the floor (the measured bands from the knowledge-semantic
            # work: unrelated pair 0.293, related pair 0.416, the same 0.4
            # value the keyword-hit coverage gate uses). Below the floor, or
            # on a store with no embeddings (BM25-only), the pair is neither
            # queued nor bannered: strictly a reduction of what gets
            # flagged, no new heuristic. Explicit contradictions (the
            # contradict tool's manual inserts, consolidation-detected rows)
            # are untouched.
            # Pass 1: token candidates only — no embeddings touched yet; the
            # detector reads embeddings only for the ids that survive this
            # filter. A pair whose either node lacks a stored embedding is
            # skipped, so a store saved mostly before embeddings existed
            # gets almost no co-retrieval flags until its nodes are
            # re-embedded.
            # Load all pending old_node_ids in one query
            pre_pending = {
                p["old_node_id"]
                for p in self._db.list_pending_contradictions()
            }
            pending_ids = set(pre_pending)

            # Group by category
            by_cat: dict[str, list[dict]] = {}
            for node in active:
                by_cat.setdefault(node.get("category", ""), []).append(node)

            candidates: list[tuple[dict, dict, float]] = []
            for cat_nodes in by_cat.values():
                if len(cat_nodes) < 2:
                    continue
                for i in range(len(cat_nodes)):
                    for j in range(i + 1, len(cat_nodes)):
                        a, b = cat_nodes[i], cat_nodes[j]
                        # Skip nodes already in the same lineage
                        lid_a = a.get("lineage_id", "")
                        lid_b = b.get("lineage_id", "")
                        if lid_a and lid_a == lid_b:
                            continue
                        # Compute keyword divergence
                        id_a = a.get("id", "")
                        id_b = b.get("id", "")
                        kw_a = token_cache.get(id_a, set())
                        kw_b = token_cache.get(id_b, set())
                        if not kw_a or not kw_b:
                            continue
                        jaccard = len(kw_a & kw_b) / len(kw_a | kw_b)
                        if jaccard >= 0.3:
                            continue  # Similar enough — not a conflict
                        # Check dedup against PRE-EXISTING pendings only in
                        # pass 1 (a pair queued this batch adds its old id in
                        # pass 2, the same as the pre-floor shape).
                        if id_a in pre_pending or id_b in pre_pending:
                            continue
                        # Token candidate (pass 1): embeddings are only
                        # read for ids that get this far.
                        candidates.append((a, b, jaccard))

            if not candidates:
                return detected

            # Pass 2: embeddings for the candidate ids only.
            cand_ids = sorted({n["id"] for pair in candidates for n in (pair[0], pair[1])})
            emb_by_id = self._db.get_knowledge_embeddings_by_ids(cand_ids)

            for a, b, jaccard in candidates:
                # Within-batch dedup: a node queued this batch must not pair
                # again — add_pending_contradiction does not dedup, so three
                # floor-clearing nodes would queue the same old node more
                # than once without this check.
                if a["id"] in pending_ids or b["id"] in pending_ids:
                    continue
                vec_a = emb_by_id.get(a["id"])
                vec_b = emb_by_id.get(b["id"])
                if vec_a is None or vec_b is None:
                    continue  # unmeasurable — neither queued nor bannered
                # Queue the lower-confidence node as the "old" one
                if a.get("confidence", 0) >= b.get("confidence", 0):
                    old, new = b, a
                else:
                    old, new = a, b
                # Banner gate — the similarity floor: the banner lists
                # only floor-clearing pairs.
                if _pair_clears_floor(vec_a, vec_b):
                    detected.append((old, new))
                # Queue insert — the same floor, its own gate at its
                # own site: dropping this one reds the no-row
                # witnesses while the no-banner witness stays green
                # (the pair of facts that proves the floor sits on
                # both).
                if not _pair_clears_floor(vec_a, vec_b):
                    continue
                self._db.add_pending_contradiction(
                    old_node_id=old["id"],
                    new_content=new.get("content", ""),
                    category=old.get("category", ""),
                    reason=f"Co-retrieved with conflicting node [{new['id']}]",
                    detected_by="co-retrieval",
                )
                pending_ids.add(old["id"])  # Prevent further dups this batch
                logger.debug(
                    "Co-retrieval conflict: [%s] vs [%s] (jaccard=%.2f)",
                    old["id"], new["id"], jaccard,
                )
        except Exception:
            pass  # Best-effort — never disrupt search
        return detected

    @staticmethod
    def _format_knowledge_block(node: dict) -> str:
        """Format a single knowledge node for search results."""
        conf = node.get("confidence", 0.5)
        conf_label = "high" if conf >= 0.7 else "medium" if conf >= 0.4 else "low"
        category = node.get("category", "unknown")
        content = node.get("content", "")
        sources = node.get("source_sessions", [])
        updated = (node.get("updated_at", "") or "")[:10]
        status = node.get("status", "active")

        # Freshness label from updated_at
        freshness = ""
        if updated and len(updated) >= 10:
            try:
                updated_dt = datetime.fromisoformat(updated)
                now = datetime.now(timezone.utc)
                if updated_dt.tzinfo is None:
                    updated_dt = updated_dt.replace(tzinfo=timezone.utc)
                days_ago = (now - updated_dt).days
                if days_ago == 0:
                    freshness = "today"
                elif days_ago == 1:
                    freshness = "yesterday"
                elif days_ago < 7:
                    freshness = f"{days_ago}d ago"
                elif days_ago < 30:
                    freshness = f"{days_ago // 7}w ago"
                else:
                    freshness = updated
            except (ValueError, TypeError):
                freshness = updated

        node_id = node.get("id", "")
        id_tag = f" #{node_id}" if node_id else ""

        # Historical/superseded/contradicted/retracted/contested labels
        if status == "contradicted":
            header = f"--- [knowledge{id_tag}, CONTRADICTED] {category} ---"
        elif status == "superseded":
            header = f"--- [knowledge{id_tag}, SUPERSEDED] {category} ---"
        elif status == "retracted":
            header = f"--- [knowledge{id_tag}, RETRACTED] {category} ---"
        elif status == "contested":
            # Fix B contested-memory-lifecycle reframe (internal design spec, section 10.6,
            # fixture d): shown only when
            # explicitly surfaced via include_historical=True -- hidden from default search by
            # the status != 'active' FTS gate (storage.py's knowledge_fts_search).
            header = f"--- [knowledge{id_tag}, CONTESTED] {category} ---"
        else:
            header = f"--- [knowledge{id_tag}] {category} ({conf_label}, {freshness or updated}) ---"

        # Temporal metadata with source attribution
        if sources:
            source_refs = ", ".join(s[:8] for s in sources[-5:])
            if len(sources) > 5:
                source_refs += f" +{len(sources) - 5} more"
            meta_parts = [f"Sources: {source_refs}"]
        else:
            meta_parts = []
        valid_from = node.get("valid_from")
        valid_until = node.get("valid_until")
        if valid_from and valid_until:
            meta_parts.append(f"Valid {valid_from[:10]} to {valid_until[:10]}")
        elif valid_from:
            meta_parts.append(f"Current since {valid_from[:10]}")

        # Supersession note — make it prominent
        note = node.get("contradiction_note", "")
        if status in ("contradicted", "superseded") and note:
            meta_parts.append(f"Note: {note}")

        meta_line = f"[{'. '.join(meta_parts)}]" if meta_parts else ""
        return f"{header}\n{content}\n{meta_line}" if meta_line else f"{header}\n{content}"

    def _format_conflict_notice(self) -> str:
        """Render a short user-facing notice for co-retrieval contradictions."""
        if not self._last_conflicts:
            return ""

        previews: list[str] = []
        for old, new in self._last_conflicts[:2]:
            old_text = (old.get("content", "") or old.get("id", "unknown"))[:50]
            new_text = (new.get("content", "") or new.get("id", "unknown"))[:50]
            previews.append(f'"{old_text}" vs "{new_text}"')

        summary = "; ".join(previews)
        extra = ""
        if len(self._last_conflicts) > 2:
            extra = f" (+{len(self._last_conflicts) - 2} more)"
        return (
            "[Potential contradiction detected in retrieved knowledge: "
            f"{summary}{extra}. Review with "
            "`recall_contradict(action=\"list\")`.]"
        )

    @staticmethod
    def _annotate_boosted_block(block: str, label: str) -> str:
        """Append a boost label to the first line of a rendered result block."""
        if not block:
            return block
        lines = block.splitlines()
        if not lines:
            return block
        lines[0] = f"{lines[0]} [{label}]"
        return "\n".join(lines)
    def _format_results(
        self,
        ranked: list[tuple[int, float]],
        max_tokens: int,
        knowledge_results: list[dict] | None = None,
        query: str = "",
        max_knowledge: int | None = None,
        intent: str = "",
        agent_id: str | None = None,
        added: set[int] | frozenset[int] = frozenset(),
        allowed: set[int] | None = None,
    ) -> str:
        """Format ranked chunk indices into a context string.

        A topic shows only the words of its chunks in *allowed* (all of them for None).
        The lines in *added*, and the facts marked so, are those that only the end of a sentence brings in.
        They are chosen after all others and by the limits those set, so none takes the room of a line of today.

        When clusters exist in the DB, chunks sharing a cluster are grouped
        and displayed as a single cluster summary block — saving token budget
        for more diverse results. Chunks not in any cluster (or sole
        representatives of a cluster) display as raw chunk blocks.
        """
        if not ranked and not knowledge_results:
            return ""

        lines = ["Past session context:"]
        token_count = 0

        # Build cluster grouping and interleave by relevance score
        if os.environ.get("SYNAPT_DISABLE_CLUSTERS"):
            cluster_groups, ungrouped = {}, ranked
        else:
            cluster_groups, ungrouped = self._group_by_cluster([row for row in ranked if row[0] not in added])
            ungrouped = [*ungrouped, *(row for row in ranked if row[0] in added)]
        later: set[tuple[str, str]] = set()  # (item type, item id) of what is chosen last

        # Build a unified emit list sorted by relevance.
        # Knowledge nodes, clusters, and raw chunks all compete on score.
        # Each item: (score, block_text, item_type, item_id, sort_ts) for
        # access tracking plus display-only chronological ordering.
        emit_items: list[tuple[float, str, str, str, str]] = []

        # Include knowledge nodes in the unified ranking instead of
        # unconditionally prepending them (#284). They compete fairly
        # with chunks/clusters — irrelevant knowledge nodes drop below
        # high-quality transcript chunks.
        # Track which chunk indices are already in ranked results
        ranked_indices = {idx for idx, _ in ranked if idx not in added}

        # Limit source expansion to prevent knowledge nodes from crowding out
        # regular ranked chunks. Each expanded knowledge node adds source chunks
        # that compete in the token budget — too many displace relevant results.
        # When max_knowledge is set, only expand sources for those top-N nodes.
        # When uncapped, limit to the top 10 nodes for source expansion.
        knowledge_to_expand = knowledge_results or []
        if knowledge_to_expand:
            sorted_kn = sorted(
                knowledge_to_expand, key=lambda n: n.get("score", 0.0), reverse=True
            )
            expand_limit = max_knowledge if max_knowledge is not None else 10
            knowledge_to_expand = sorted_kn[:expand_limit]

        # Only format knowledge blocks that could actually be emitted
        # (avoids wasting _format_knowledge_block calls on nodes past the cap).
        kn_sorted = sorted(
            (knowledge_results or []),
            key=lambda n: n.get("score", 0.0), reverse=True,
        )
        for node in kn_sorted:
            block = self._format_knowledge_block(node)
            node_score = node.get("score", 0.0)
            sort_ts = node.get("valid_from") or node.get("valid_until") or ""
            emit_items.append((node_score, block, "knowledge", node.get("id", ""), sort_ts))
            if node.get("added"):
                later.add(("knowledge", node.get("id", "")))

        # Source expansion only for the top knowledge nodes that will be emitted.
        # Use the unboosted base score (from FTS5/embedding) for source chunk
        # ranking — knowledge_boost should only elevate the knowledge block
        # itself, not inflate source chunk scores above regular ranked chunks.

        # Pre-build lookup indexes for O(1) source expansion:
        #   (session_id, turn_index) → [chunk_indices]
        #   session_id → [chunk_indices]
        _chunk_by_turn: dict[tuple[str, int], list[int]] = {}
        _chunks_by_session: dict[str, list[int]] = {}
        for i, chunk in enumerate(self.chunks):
            key = (chunk.session_id, chunk.turn_index)
            _chunk_by_turn.setdefault(key, []).append(i)
            _chunks_by_session.setdefault(chunk.session_id, []).append(i)

        max_per_node = 1 if max_knowledge is not None else 3
        sources: set[int] = set()
        for node in knowledge_to_expand:
            node_score = node.get("score", 0.0)
            base_score = node.get("base_score", node_score)
            source_offsets = node.get("source_offsets", [])
            source_sessions = node.get("source_sessions", [])
            if node_score <= 0:
                continue
            if not source_offsets and not source_sessions:
                continue
            if node.get("added"):  # shown without its sources: reading them here would change the lines of today (see _admitted)
                continue

            # Offset-based source expansion: emit compact snippets
            if source_offsets:
                snippets_emitted = 0
                for offset in source_offsets[:max_per_node]:
                    sid = offset.get("s", "")
                    tidx = offset.get("t", -1)
                    begin = offset.get("b", 0)
                    end = offset.get("e", 0)
                    key = (sid, tidx)
                    indices = _chunk_by_turn.get(key, [])
                    if not indices:
                        continue
                    i = indices[0]
                    if i in ranked_indices or (allowed is not None and i not in allowed):
                        continue
                    chunk = self._get_chunk(i)
                    # Agent scoping: skip source chunks from other agents
                    if agent_id not in (None, "*") and chunk.agent_id is not None and chunk.agent_id != agent_id:
                        continue
                    full_text = (chunk.user_text or "") + " " + (chunk.assistant_text or "")
                    snippet = full_text[begin:end].strip()
                    if not snippet:
                        continue
                    # Compact snippet block with source attribution
                    fpath = offset.get("f", "")
                    if fpath:
                        fname = Path(fpath).name
                        source_label = f"{fname} turn {tidx}"
                    else:
                        source_label = f"{_shown_sid(chunk)} turn {tidx}"
                    block = (
                        f"--- [source: {source_label}] ---\n"
                        f"{snippet}"
                    )
                    source_score = base_score * 0.6
                    emit_items.append((source_score, block, "chunk", chunk.id, chunk.timestamp))
                    ranked_indices.add(i)
                    sources.add(i)
                    snippets_emitted += 1
                if snippets_emitted > 0:
                    continue  # Skip keyword fallback

            # Keyword fallback: query-adaptive matching against source sessions
            if source_sessions and query:
                source_candidates: list[tuple[int, float]] = []
                query_toks = set(_tokenize(query))
                node_toks = set(_tokenize(node.get("content", "")))
                match_toks = query_toks | node_toks
                for sid in source_sessions:
                    for i in _chunks_by_session.get(sid, []):
                        if i in ranked_indices or (allowed is not None and i not in allowed):
                            continue
                        chunk = self._get_chunk(i)
                        if chunk.turn_index < 0:
                            continue
                        # Agent scoping: skip source chunks from other agents
                        if agent_id not in (None, "*") and chunk.agent_id is not None and chunk.agent_id != agent_id:
                            continue
                        chunk_toks = set(_tokenize(chunk.text))
                        overlap = len(chunk_toks & match_toks)
                        if overlap < 2:
                            continue
                        source_candidates.append((i, overlap))
                source_candidates.sort(key=lambda x: x[1], reverse=True)
                for i, overlap in source_candidates[:max_per_node]:
                    source_score = base_score * 0.6
                    cblock = self._format_chunk_block(i, intent=intent, query=query, allowed=allowed)
                    emit_items.append(
                        (source_score, cblock, "chunk", self._get_chunk(i).id, self._get_chunk(i).timestamp)
                    )
                    ranked_indices.add(i)
                    sources.add(i)

        for cluster_id, (cluster_info, member_indices, max_score) in cluster_groups.items():
            block = self._format_cluster_block(cluster_id, cluster_info, query=query, allowed=allowed)
            sort_ts = cluster_info.get("date_start", "") or cluster_info.get("date_end", "")
            emit_items.append((max_score, block, "cluster", cluster_id, sort_ts))

        # Track which chunk IDs are sub-chunks (fragments of a split turn).
        # Used below for per-session sub-chunk capping.
        _subchunk_ids: set[str] = set()

        for idx, score in ungrouped:
            if idx in added and idx in sources:
                continue
            chunk = self._get_chunk(idx)
            if idx in added:
                later.add(("chunk", chunk.id))
            if chunk.user_text.startswith("(context:"):
                _subchunk_ids.add(chunk.id)
            # Journal decision boost: journal chunks with "Decisions:" content
            # rank higher for decision-intent queries. This surfaces the raw
            # rationale instead of distilled knowledge nodes.
            if chunk.turn_index < 0:
                if intent == "decision" and "Decisions:" in chunk.assistant_text:
                    score *= 1.3
                elif intent == "status" and "Next steps:" in chunk.assistant_text:
                    score *= 1.5
                    score *= self._status_recency_multiplier(chunk.timestamp)
            block = self._format_chunk_block(idx, intent=intent, query=query, allowed=allowed)
            emit_items.append((score, block, "chunk", chunk.id, chunk.timestamp))

        # Apply adaptive score boosts before final sort:
        # 1. Working memory: items seen recently this session (1.5x / 2.0x)
        # 2. Access frequency: items drilled into in past sessions (up to 1.3x)
        #
        # IMPORTANT: boosts are capped so they can never promote a result above
        # the top unboosted score. This prevents working memory contamination
        # from previous queries from overriding relevance — boosts act as a
        # tiebreaker between similarly-scored results, not a rank override.
        wm = self._working_memory
        _disable_boosts = os.environ.get("SYNAPT_DISABLE_BOOSTS")
        if not _disable_boosts and emit_items:
            top_unboosted = max(s for s, _, _, _, _ in emit_items)
            boost_ceiling = top_unboosted * 0.95  # never exceed 95% of top score
            for i, (score, block, item_type, item_id, sort_ts) in enumerate(emit_items):
                wm_multiplier = wm.boost_multiplier(item_id)
                boosted = wm.boost_score(score, item_id)
                boosted = self._access_frequency_boost(boosted, item_type, item_id)
                if boosted != score:
                    boosted = min(boosted, max(score, boost_ceiling))
                    if boosted != score and wm_multiplier > 1.0:
                        block = self._annotate_boosted_block(
                            block,
                            f"boosted: working-memory {wm_multiplier:.1f}x",
                        )
                    emit_items[i] = (boosted, block, item_type, item_id, sort_ts)

        # Sort by score descending (highest relevance first)
        emit_items.sort(key=lambda x: x[0], reverse=True)
        # What only the end of a sentence brings in comes after everything else
        ranks = sorted(range(len(emit_items)), key=lambda n: emit_items[n][2:4] in later)
        counted = [item for item in emit_items if item[2] == "chunk" and item[2:4] not in later] or emit_items

        # Deduplication: skip chunks that are near-duplicates of already-
        # emitted items (Jaccard similarity > 0.6 on token sets). This frees
        # token budget for diverse results, especially on multi-hop queries.
        from synapt.recall.clustering import _jaccard

        emitted_token_sets: list[set[str]] = []
        knowledge_emitted = 0
        # A saved fact is not skipped by the step above: it compares whole printed
        # blocks, heading and date line included, and hid a fact that differs from
        # one already printed in a single word ("two cups"/"three cups"). A fact is
        # folded only under a printed fact in the same words (the test the build
        # merges by) and the same standing, with a line naming it. The standing is
        # the status and valid_until: with history asked for, a retracted fact and
        # today's fact in the same words both print, each under its own heading.
        # A fact the step would have skipped still prints, but it takes no place
        # under max_knowledge and joins no list the step compares against, so the
        # count and the comparisons stay what they were. It does spend tokens: at
        # max_tokens a later block can fall out.
        from synapt.recall.consolidate import _same_fact

        def _standing(n: dict) -> tuple[str, str]:
            return (n.get("status") or "active", n.get("valid_until") or "")

        fact_of = {n.get("id", ""): (n.get("content", ""), _standing(n)) for n in kn_sorted}
        printed_facts: list[tuple[int, str, tuple[str, str]]] = []  # (place in selected_blocks, content, standing)

        # Per-session cap: prevent one session (especially after sub-chunk
        # splitting) from flooding the output and crowding out other sessions.
        # Sub-chunks get a tighter cap (2) since they're fragments of one turn
        # and shouldn't monopolize a session's budget over full evidence turns.
        _cap_override = os.environ.get("SYNAPT_MAX_PER_SESSION")
        if _cap_override:
            _MAX_PER_SESSION = int(_cap_override)
            _MAX_SUBCHUNKS_PER_SESSION = int(os.environ.get("SYNAPT_MAX_SUBCHUNKS_PER_SESSION", str(max(1, int(_cap_override) // 2))))
        else:
            _chunk_sessions = set()
            for _, _, itype, iid, _ in counted:
                if itype == "chunk":
                    sid = iid.split(":")[0] if ":" in iid else ""
                    if sid:
                        _chunk_sessions.add(sid)
            _n_sessions = max(1, len(_chunk_sessions))
            _budget = sum(1 for _, _, t, _, _ in counted if t == "chunk")
            _MAX_PER_SESSION = max(2, _budget // _n_sessions)
            _MAX_SUBCHUNKS_PER_SESSION = max(1, _MAX_PER_SESSION // 2)
        session_emit_counts: dict[str, int] = {}
        session_subchunk_counts: dict[str, int] = {}
        selected_blocks: list[tuple[str, int, str]] = []

        emitted_access: list[dict] = []
        for rank in ranks:
            score, block, item_type, item_id, sort_ts = emit_items[rank]
            # Cap knowledge blocks to prevent them from crowding out raw chunks
            if item_type == "knowledge" and max_knowledge is not None:
                if knowledge_emitted >= max_knowledge:
                    continue
            # Per-session cap for chunks — two-tier:
            # 1. Sub-chunks capped at _MAX_SUBCHUNKS_PER_SESSION (fragments
            #    of one split turn shouldn't crowd out full evidence turns)
            # 2. Total chunks capped at _MAX_PER_SESSION
            if item_type == "chunk":
                sid = item_id.split(":")[0] if ":" in item_id else ""
                if sid:
                    is_sub = item_id in _subchunk_ids
                    if is_sub and session_subchunk_counts.get(sid, 0) >= _MAX_SUBCHUNKS_PER_SESSION:
                        continue
                    if session_emit_counts.get(sid, 0) >= _MAX_PER_SESSION:
                        continue
            block_tokens_set = set(_tokenize(block))
            dedup_threshold = getattr(
                getattr(self, "_adaptive", None), "dedup_jaccard",
                _DEDUP_JACCARD_THRESHOLD,
            )
            dedup_override = os.environ.get("SYNAPT_DEDUP_JACCARD")
            if dedup_override:
                try:
                    dedup_threshold = float(dedup_override)
                except ValueError:
                    pass
            dedup_on = not os.environ.get("SYNAPT_DISABLE_DEDUP")
            alike = False
            if item_type == "knowledge" and dedup_on:
                text, standing = fact_of.get(item_id, ("", ("active", "")))
                same = next((at for at, printed, printed_standing in printed_facts
                             if printed_standing == standing and _same_fact(printed, text)), None)
                if same is not None:
                    fold = f"[Also saved as #{item_id} in the same words; not shown]"
                    sort_ts_at, rank_at, block_at = selected_blocks[same]
                    selected_blocks[same] = (sort_ts_at, rank_at, f"{block_at}\n{fold}")
                    token_count += len(fold) // 4
                    continue
                # A fact the step would have skipped still prints, but takes no place under the cap
                alike = bool(block_tokens_set and emitted_token_sets) and any(
                    _jaccard(block_tokens_set, prev) > dedup_threshold for prev in emitted_token_sets)
            elif dedup_on:
                if block_tokens_set and emitted_token_sets:
                    if any(_jaccard(block_tokens_set, prev) > dedup_threshold
                           for prev in emitted_token_sets):
                        continue  # Skip near-duplicate
            block_tokens = len(block) // 4
            if token_count + block_tokens > max_tokens and selected_blocks:
                break
            selected_blocks.append((sort_ts, rank, block))
            token_count += block_tokens
            if not alike:  # nothing is then compared with a fact the step would have skipped
                emitted_token_sets.append(block_tokens_set)
            # Track session counts (total + sub-chunk separately)
            if item_type == "chunk":
                sid = item_id.split(":")[0] if ":" in item_id else ""
                if sid:
                    session_emit_counts[sid] = session_emit_counts.get(sid, 0) + 1
                    if item_id in _subchunk_ids:
                        session_subchunk_counts[sid] = session_subchunk_counts.get(sid, 0) + 1
            if item_type == "knowledge":
                if not alike:
                    knowledge_emitted += 1
                printed_facts.append((len(selected_blocks) - 1, *fact_of.get(item_id, ("", ("active", "")))))
            access_entry: dict = {
                "item_type": item_type,
                "item_id": item_id,
                "score": score,
            }
            emitted_access.append(access_entry)

        if intent == "temporal":
            selected_blocks.sort(key=lambda x: (x[0] == "", x[0], x[1]))
        lines.extend(block for _, _, block in selected_blocks)

        # Record access for all emitted items (fire-and-forget)
        all_access = emitted_access
        for item in all_access:
            if query:
                item["query"] = query
            if self._current_session_id:
                item["session_id"] = self._current_session_id
        if all_access and self._db:
            with self._own_write():
                try:
                    self._db.record_access(all_access, context="search")
                except Exception:
                    pass  # Never fail a search due to access tracking

                # Check promotions for emitted items (cheap actions only)
                try:
                    from synapt.recall.promotion import (
                        check_promotions, execute_cheap_promotions,
                    )
                    for item in all_access:
                        actions = check_promotions(
                            self._db, item["item_type"], item["item_id"],
                        )
                        if actions:
                            execute_cheap_promotions(
                                self._db, item["item_type"],
                                item["item_id"], actions,
                            )
                except Exception:
                    pass  # Never fail a search due to promotions

        # Populate working memory with emitted items
        # Build a lookup for knowledge node content
        knowledge_content = {
            node.get("id", ""): node.get("content", "")
            for node in (knowledge_results or [])
        }
        for item in emitted_access:
            content = ""
            if item["item_type"] == "chunk":
                idx = self._id_to_idx.get(item["item_id"])
                if idx is not None:
                    content = self._get_chunk(idx).assistant_text
            elif item["item_type"] == "knowledge":
                content = knowledge_content.get(item["item_id"], "")
            wm.record(item["item_type"], item["item_id"], content)

        conflict_notice = self._format_conflict_notice()
        if conflict_notice:
            lines.append(conflict_notice)

        if len(lines) <= 1:
            self._last_search_summary = SearchResultSummary(
                intent=intent,
                max_knowledge=max_knowledge,
                selected_blocks=0,
                chunk_blocks=0,
                knowledge_blocks=0,
                cluster_blocks=0,
            )
            return ""
        self._last_search_summary = SearchResultSummary(
            intent=intent,
            max_knowledge=max_knowledge,
            selected_blocks=len(emitted_access),
            chunk_blocks=sum(1 for item in emitted_access if item["item_type"] == "chunk"),
            knowledge_blocks=sum(1 for item in emitted_access if item["item_type"] == "knowledge"),
            cluster_blocks=sum(1 for item in emitted_access if item["item_type"] == "cluster"),
        )
        return "\n".join(lines)

    def _access_frequency_boost(
        self, score: float, item_type: str, item_id: str,
    ) -> float:
        """Apply a frequency boost based on persistent access history.

        Uses weighted_count (relevance-weighted sum of explicit accesses)
        as the signal. Each access contributes its unboosted relevance
        score instead of a flat +1, so high-relevance accesses count more
        than low-relevance ones. Falls back to explicit_count for old DBs
        that lack the weighted_count column.

        Boost: 1 + min(log2(count + 1) * 0.15, 0.3) -> capped at 1.3x.
        This is intentionally mild -- access history should nudge ranking,
        not dominate it. BM25 relevance remains the primary signal.
        """
        if not self._db:
            return score
        stats = self._db.get_access_stats(item_type, item_id)
        if stats is None or stats["explicit_count"] == 0:
            return score
        # Prefer weighted_count; fall back to explicit_count for un-migrated DBs
        count = stats.get("weighted_count", 0.0)
        if count <= 0:
            count = float(stats["explicit_count"])
        boost = 1.0 + min(math.log2(count + 1) * 0.15, 0.3)
        return score * boost

    def _group_by_cluster(
        self,
        ranked: list[tuple[int, float]],
    ) -> tuple[dict[str, tuple[dict, list[int], float]], list[tuple[int, float]]]:
        """Partition ranked results into cluster groups and ungrouped chunks.

        Returns:
            (cluster_groups, ungrouped) where cluster_groups maps
            cluster_id → (cluster_info_dict, [chunk_indices], max_score) and
            ungrouped is the list of (idx, score) not in any multi-member group.
        """
        if not self._db or self._db.cluster_count() == 0:
            return {}, ranked

        # Map each result chunk to its primary cluster and track scores.
        # Invariant: Phase 1 clustering produces non-overlapping clusters
        # (each chunk belongs to at most one). We use the first cluster_id
        # returned, with deterministic ORDER BY in clusters_for_chunk().
        cluster_members: dict[str, list[int]] = {}
        cluster_scores: dict[str, float] = {}

        for idx, score in ranked:
            chunk = self._get_chunk(idx)
            clusters = self._db.clusters_for_chunk(chunk.id)
            if clusters:
                cid = clusters[0]
                cluster_members.setdefault(cid, []).append(idx)
                cluster_scores[cid] = max(cluster_scores.get(cid, 0.0), score)

        # Only group clusters with 2+ result members (singletons stay raw)
        multi_member_cids = [cid for cid, m in cluster_members.items() if len(m) >= 2]
        cluster_groups: dict[str, tuple[dict, list[int], float]] = {}
        grouped_indices: set[int] = set()

        if multi_member_cids:
            for cid in multi_member_cids:
                cluster_info = self._db.get_cluster(cid)
                if cluster_info:
                    cluster_groups[cid] = (
                        cluster_info,
                        cluster_members[cid],
                        cluster_scores[cid],
                    )
                    grouped_indices.update(cluster_members[cid])

        ungrouped = [(idx, s) for idx, s in ranked if idx not in grouped_indices]
        return cluster_groups, ungrouped

    def _format_cluster_block(
        self,
        cluster_id: str,
        cluster_info: dict,
        query: str = "",
        allowed: set[int] | None = None,
    ) -> str:
        """Format a cluster as a summary block.

        When *query* is provided, the summary text is snippet-extracted to show
        only the most query-relevant sentence plus surrounding context, rather
        than the full (often noisy) cluster summary.

        When some of its chunks lie outside *allowed*, the stored heading and summary were written from those too, so
        the block is made from the chunks inside alone: their dates, count and sessions, and their words as summary.
        """
        topic = cluster_info.get("topic", "unknown")
        date_start = (cluster_info.get("date_start") or "")[:10]
        date_end = (cluster_info.get("date_end") or "")[:10]
        chunk_count = cluster_info.get("chunk_count", 0)
        session_ids = cluster_info.get("session_ids", [])
        inside = None
        if allowed is not None and self._db:
            members = [self._id_to_idx.get(cid) for cid in self._db.get_cluster_chunks(cluster_id)]
            if any(idx not in allowed for idx in members):
                inside = [self._get_chunk(idx) for idx in members if idx in allowed]
        if inside is not None:
            stamps = sorted(c.timestamp for c in inside if c.timestamp)
            topic = f"part of a topic of {chunk_count} chunks"
            date_start, date_end = (stamps[0][:10], stamps[-1][:10]) if stamps else ("", "")
            chunk_count = len(inside)
            session_ids = sorted({c.session_id for c in inside})

        # Date range display
        if date_start and date_end and date_start != date_end:
            date_display = f"{date_start} \u2013 {date_end}"
        elif date_start:
            date_display = date_start
        else:
            date_display = "unknown"

        header = f"--- [cluster: {topic}] {date_display}, {chunk_count} chunks ({cluster_id}) ---"
        parts = [header]

        # Try to get a stored summary
        summary = None
        if inside is not None:
            from synapt.recall.clustering import generate_concat_summary
            summary = generate_concat_summary(inside, max_tokens=200) if inside else ""
        elif self._db:
            stored = self._db.get_cluster_summary(cluster_id)
            if stored and not stored["stale"]:
                summary = stored["summary"]

        if not summary and inside is None:
            # Generate concat summary from FULL cluster membership (not just
            # search result hits) so the summary is representative of the
            # whole cluster. Read-only: don't cache during search — summaries
            # are cached during recall_build or recall_enrich.
            summary = self._generate_cluster_summary(cluster_id)

        if summary:
            # Snippet extraction: when a query is provided, pull the most
            # relevant sentence + context instead of the full summary.
            if query:
                summary = _extract_snippet(summary, query, context_lines=1)
            parts.append(summary)

        # Session references
        if session_ids:
            sess_display = ", ".join(s[:8] for s in session_ids[:4])
            if len(session_ids) > 4:
                sess_display += f" +{len(session_ids) - 4} more"
            parts.append(f"[Sessions: {sess_display}]")

        return "\n".join(parts)

    def _generate_cluster_summary(self, cluster_id: str) -> str:
        """Generate a concat summary from all chunks in a cluster."""
        if not self._db:
            return ""
        chunk_ids = self._db.get_cluster_chunks(cluster_id)
        if not chunk_ids:
            return ""
        # Look up chunks by ID
        member_chunks = []
        for cid in chunk_ids:
            idx = self._id_to_idx.get(cid)
            if idx is not None:
                member_chunks.append(self._get_chunk(idx))
        if not member_chunks:
            return ""
        from synapt.recall.clustering import generate_concat_summary
        return generate_concat_summary(member_chunks, max_tokens=200)

    @staticmethod
    def _find_query_span(
        query: str, text: str, margin: int = 40,
    ) -> tuple[int, int] | None:
        """Find the best-matching sentence span in *text* for *query*.

        Splits *text* into sentences, scores each by token overlap with
        *query*, then returns ``(begin, end)`` covering the best contiguous
        window of 1-3 sentences (plus *margin* chars of context).

        Returns ``None`` if no sentence has ≥2 overlapping tokens.
        """
        if not query or not text:
            return None

        sentence_spans: list[tuple[int, int, str]] = []
        for m in re.finditer(r'[^.!?\n]*[.!?\n]+(?:\s|$)|[^.!?\n]+$', text):
            sentence_spans.append((m.start(), m.end(), m.group()))
        if not sentence_spans:
            return None

        query_toks = set(_tokenize(query))
        if not query_toks:
            return None

        scored: list[tuple[int, int, int]] = []
        for begin, end, sent in sentence_spans:
            sent_toks = set(_tokenize(sent))
            overlap = len(query_toks & sent_toks)
            scored.append((begin, end, overlap))

        best_score = 0
        best_begin = 0
        best_end = 0
        for window in range(1, min(4, len(scored) + 1)):
            for i in range(len(scored) - window + 1):
                total = sum(scored[j][2] for j in range(i, i + window))
                if total > best_score:
                    best_score = total
                    best_begin = scored[i][0]
                    best_end = scored[i + window - 1][1]

        if best_score < 2:
            return None

        begin = max(0, best_begin - margin)
        end = min(len(text), best_end + margin)
        return (begin, end)

    def _format_chunk_block(self, idx: int, intent: str = "", query: str = "", allowed: set[int] | None = None) -> str:
        """Format a single chunk as a display block; the turn before it shows only if *allowed* holds it.

        When *query* is provided, attempts to extract the best-matching
        sentence span and emits a focused snippet instead of the full turn.
        Falls back to the full turn if no good span is found.
        """
        chunk = self._get_chunk(idx)
        ts_display = _format_timestamp_display(chunk.timestamp, intent=intent)
        turn_label = "journal" if chunk.turn_index == -1 else f"turn {chunk.turn_index}"
        # Freshness label for chunks — same style as knowledge nodes
        freshness = ""
        if chunk.timestamp and len(chunk.timestamp) >= 10:
            try:
                chunk_dt = _parse_chunk_timestamp(chunk.timestamp)
                if chunk_dt is None:
                    raise ValueError("unparseable timestamp")
                days_ago = (datetime.now(timezone.utc) - chunk_dt).days
                if days_ago == 0:
                    freshness = ", today"
                elif days_ago == 1:
                    freshness = ", yesterday"
                elif days_ago < 7:
                    freshness = f", {days_ago}d ago"
                elif days_ago < 30:
                    freshness = f", {days_ago // 7}w ago"
            except (ValueError, TypeError):
                pass
        header = f"--- [{ts_display} session {_shown_sid(chunk)}] {turn_label}{freshness} ---"

        # Query-aware snippet extraction (#340).  Configurable via
        # SYNAPT_SNIPPET_CONTEXT (#344):
        #   -1 or unset → no snippeting (default — full chunk)
        #    0           → tight snippets (40-char margin, original #340)
        #    N           → N chars of context margin on each side
        snippet_ctx = os.environ.get("SYNAPT_SNIPPET_CONTEXT")
        if snippet_ctx is None and os.environ.get("SYNAPT_ENABLE_SNIPPETS"):
            snippet_ctx = "0"  # backward compat for legacy env var
        if snippet_ctx is None:
            snippet_ctx = "-1"
        try:
            snippet_margin = int(snippet_ctx)
        except ValueError:
            snippet_margin = -1
        if query and snippet_margin >= 0:
            margin = snippet_margin if snippet_margin > 0 else 40
            asst = chunk.assistant_text or ""
            user = chunk.user_text or ""
            # Try assistant text first — that's the evidence source
            if len(asst) > 200:
                span = self._find_query_span(query, asst, margin=margin)
                if span:
                    begin, end = span
                    snippet = asst[begin:end].strip()
                    prefix = "..." if begin > 0 else ""
                    suffix = "..." if end < len(asst) else ""
                    return f"{header}\nAssistant: {prefix}{snippet}{suffix}"
            # Fall back to user text only for journal entries or user-heavy turns
            if len(user) > 300 and chunk.turn_index < 0:
                span = self._find_query_span(query, user, margin=margin)
                if span:
                    begin, end = span
                    snippet = user[begin:end].strip()
                    prefix = "..." if begin > 0 else ""
                    suffix = "..." if end < len(user) else ""
                    return f"{header}\n{prefix}{snippet}{suffix}"

        parts = [header]
        # Sub-chunks already embed context in their user_text — skip
        # the preceding turn context to save tokens.
        is_subchunk = chunk.user_text.startswith("(context:")
        if not is_subchunk:
            prev = self._get_preceding_turn(chunk, allowed)
            if prev and prev.user_text:
                ctx = prev.user_text[:200]
                if len(prev.user_text) > 200:
                    ctx += "..."
                parts.append(f"  (context: User previously asked: {ctx})")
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
        if chunk.files_touched and not is_subchunk:
            parts.append(f"[Files: {', '.join(chunk.files_touched[:5])}]")
        # Skip tool_content for sub-chunks — assistant_text already
        # summarizes the action, and tool details are noise.
        if chunk.tool_content and not is_subchunk:
            tc = chunk.tool_content[:400]
            if len(chunk.tool_content) > 400:
                tc += "..."
            parts.append(f"[Tools: {tc}]")

        return "\n".join(parts)

    # -------------------------------------------------------------------
    # Drill-down: full raw context for a turn
    # -------------------------------------------------------------------

    def read_turn_context(self, chunk_id: str) -> str:
        """Read full raw transcript content for a turn via byte offsets.

        Seeks to the stored byte_offset in the source transcript file and
        reads byte_length bytes, then extracts and formats all user messages,
        assistant text, tool uses with full inputs, and tool results.

        Returns formatted text with no cap — this is the detail view.
        """
        # Find chunk by ID (O(1) via index map)
        idx = self._id_to_idx.get(chunk_id)
        if idx is None:
            # The whole session id also finds a turn stored under the short name.
            sid, _, turn = chunk_id.rpartition(":t")
            held = self._id_to_idx.get(f"{_short_sid(sid)}:t{turn}")
            if held is not None and self.chunks[held].session_id == sid:
                idx = held
        chunk = self._get_chunk(idx) if idx is not None else None
        if chunk is None and self._db:
            # Try DB lookup
            row = self._db.chunk_location(chunk_id)
            if row:
                chunk = TranscriptChunk(
                    id=chunk_id,
                    session_id=row[3],
                    timestamp=row[5] or "",
                    turn_index=row[4],
                    user_text="",
                    assistant_text="",
                    transcript_path=row[0] or "",
                    byte_offset=row[1] if row[1] is not None else -1,
                    byte_length=row[2] if row[2] is not None else 0,
                )
        if chunk is None:
            return f"Chunk {chunk_id} not found."
        if not chunk.transcript_path or chunk.byte_offset < 0:
            return f"No transcript offset recorded for {chunk_id}."
        if not self._may_open(Path(chunk.transcript_path)):
            return f"Not opened: {chunk.transcript_path} is no session of this project."
        try:
            return self._read_raw_turn(chunk)
        except Exception as exc:
            return f"Error reading transcript: {exc}"

    def _may_open(self, transcript: Path) -> bool:
        """Whether the path in a row of this store may be opened. A store can come with a cloned project, and its
        rows then name what they like: a session is opened from the store's own copies, or when it says that it
        was started in this project."""
        for store in self._loaded_from.resolve().parents if self._loaded_from else ():
            if store.name == "recall" and store.parent.name == ".synapt":
                break
        else:
            return True  # built in this process, or an index the person named: no project brought it
        if _lies_in(transcript, store):
            return True
        cwd = _first_cwd(transcript)
        return cwd is not None and _lies_in(Path(cwd), store.parent.parent)

    @staticmethod
    def _read_raw_turn(chunk: TranscriptChunk) -> str:
        """Read and format raw JSONL entries for a turn."""
        path = Path(chunk.transcript_path)
        if not path.exists():
            return f"Transcript file not found: {path}"

        with open(path, "rb") as f:
            f.seek(chunk.byte_offset)
            raw = f.read(chunk.byte_length).decode("utf-8", errors="replace")

        parts = []
        ts = chunk.timestamp[:19] if chunk.timestamp else "unknown"
        parts.append(
            f"=== Full context: session {_shown_sid(chunk)} "
            f"turn {chunk.turn_index} [{ts}] ==="
        )

        for line in raw.split("\n"):
            entry = scrub_value(read_entry(line))  # the archived file may be older than a pattern
            if entry is None:
                continue
            etype = entry.get("type", "")
            if etype in SKIP_TYPES:
                continue
            queued_prompt = _queued_human_prompt(entry)
            if queued_prompt is not None:
                parts.append(f"\n[User]\n{queued_prompt}")
                continue
            content = entry.get("message", {}).get("content")
            if etype == "user" and isinstance(content, str) and content.strip():
                parts.append(f"\n[User]\n{content.strip()}")
            elif etype == "user" and isinstance(content, list):
                for block in content:
                    if not isinstance(block, dict):
                        continue
                    if block.get("type") == "text":
                        parts.append(f"\n[User]\n{block.get('text', '')}")
                    elif block.get("type") == "tool_result":
                        tu_id = block.get("tool_use_id", "?")
                        result = block.get("content", "")
                        if isinstance(result, list):
                            result = "\n".join(
                                s.get("text", "")
                                for s in result
                                if isinstance(s, dict) and s.get("type") == "text"
                            )
                        parts.append(f"\n[Tool Result for {tu_id}]\n{result}")
            elif etype == "assistant" and isinstance(content, list):
                for block in content:
                    if not isinstance(block, dict):
                        continue
                    if block.get("type") == "text":
                        parts.append(f"\n[Assistant]\n{block.get('text', '')}")
                    elif block.get("type") == "tool_use":
                        name = block.get("name", "?")
                        inp = json.dumps(block.get("input", {}), indent=2)
                        parts.append(f"\n[Tool Use: {name}]\n{inp}")

        return "\n".join(parts)

    # -------------------------------------------------------------------
    # Persistence
    # -------------------------------------------------------------------

    def save(self, directory: Path) -> None:
        """Save index to disk for fast reload."""
        directory.mkdir(parents=True, exist_ok=True)

        # Build manifest data (shared by both paths)
        sessions_info = {}
        for sid, session_chunks in self.sessions.items():
            timestamps = [c.timestamp for c in session_chunks if c.timestamp]
            sessions_info[sid] = {
                "chunk_count": len(session_chunks),
                "min_ts": min(timestamps) if timestamps else "",
                "max_ts": max(timestamps) if timestamps else "",
            }

        manifest = {
            "chunk_count": len(self.chunks),
            "session_count": len(self.sessions),
            "sessions": sessions_info,
            "build_timestamp": datetime.now().isoformat(),
        }

        if self._db is not None:
            # SQLite path
            self._db.save_chunks(self._materialize_all_chunks())
            self.chunks_saved = True
            self._db.retire_absorbed_query_tails()
            self._db.save_manifest(manifest)
            self._refresh_rowid_map()
            self._start_first_build_after_save()
            return

        # Legacy file-based path
        chunks_path = directory / "chunks.jsonl"
        with open(chunks_path, "w", encoding="utf-8") as f:
            for chunk in self._materialize_all_chunks():
                f.write(json.dumps(chunk.to_dict()) + "\n")

        h = hashlib.sha256()
        with open(chunks_path, "rb") as f:
            for block in iter(lambda: f.read(65536), b""):
                h.update(block)

        manifest["chunks_hash"] = h.hexdigest()[:16]
        atomic_json_write(manifest, directory / "manifest.json")

    def _start_first_build_after_save(self) -> None:
        """Start the first chunk-embedding build for an index whose chunks were saved only now.

        `synapt build` constructs the index BEFORE it saves the chunks, so the constructor saw a store
        with no chunks, reported "not built" and started nothing; once `save` has written the chunks
        and the row map is filled, nothing else would ever start the build, and the command printed
        that it was building the embeddings and finished without them. Only an index that asked for
        embeddings, was left "not built", and has chunks and no vectors starts one.
        """
        if (
            self._embeddings_requested
            and self._embedding_status == "not built"
            and self._db is not None
            and self._idx_to_rowid
            and not self._db.has_embeddings()
        ):
            self._start_first_chunk_embedding_build()

    @classmethod
    def with_tail(cls, old: TranscriptIndex) -> TranscriptIndex | None:
        """A new index over old's base chunks and the store's current query tail, or None to reload.

        A caller-tail refresh writes only the query-tail tables, so the base chunks a load would read
        are the ones old already holds. The tail's headers are read again, all of them, and the merge is
        the loader's own (sharded_db.ShardedRecallDB._merge_overlay_chunks): base chunks the tail
        replaces by id or suppresses by session drop out, the tail is added. old is not changed, so a
        reader still holding it sees one whole index. None when old cannot rebuild the merge: it is not
        a lazy store index, or a suppression or a tail id it hid has gone, since the base chunks that
        would come back are not in old.
        """
        db = old._db
        if db is None or not old._lazy_chunks or not old._idx_to_rowid:
            return None
        overlay = db.load_query_tail_chunk_headers()
        overlay_ids = {chunk.id for chunk in overlay}
        suppressed = db.query_tail_suppressed_sessions()
        old_overlay_ids = {old.chunks[i].id for i, rowid in old._idx_to_rowid.items() if rowid < 0}
        if not old_overlay_ids <= overlay_ids or not old._suppressed_sessions <= suppressed:
            return None
        # old's own tail chunks drop out here too: the check above put every one of their ids in overlay_ids.
        base = [
            chunk for chunk in old.chunks
            if chunk.id not in overlay_ids and chunk.session_id not in suppressed
        ]
        index = cls(base + overlay, use_embeddings=False, cache_dir=None, db=db, lazy_chunks=True)
        index._suppressed_sessions = suppressed
        index._loaded_from = old._loaded_from
        return index

    @classmethod
    def load(cls, directory: Path, use_embeddings: bool = False) -> TranscriptIndex:
        """Load a saved index from disk.

        Prefers recall.db (SQLite) if present.  Falls back to chunks.jsonl
        with automatic migration to SQLite.  Malformed JSON lines are
        skipped during migration.
        """
        db_path = directory / "recall.db"
        chunks_path = directory / "chunks.jsonl"

        # Prefer ShardedRecallDB (auto-detects monolithic recall.db or sharded layout)
        from synapt.recall.sharding import is_sharded
        if db_path.exists() or is_sharded(directory):
            import time

            from synapt.recall.storage import (
                LOAD_BUSY_TIMEOUT_S,
                _schema_reads_alone,
                quarantine_recall_db,
                wait_for_store,
            )
            # One bound for the whole load: the schema wait and every shard's open share it.
            t_end = time.monotonic() + LOAD_BUSY_TIMEOUT_S

            def store_reads() -> bool:
                # The look reads a store with a half-copied log whole, which can take longer than the wait. It waits
                # for nobody, so its time does not count against the bound.
                nonlocal t_end
                began = time.monotonic()
                try:
                    return _schema_reads_alone(db_path)
                finally:
                    t_end += time.monotonic() - began

            # A second pass opens the store another load put in place while this one waited on the quarantine lock.
            for _attempt in range(2):
                db = None
                try:
                    if db_path.exists() and store_reads():
                        # Only a main file that reads gets a plain connection: closing one on a damaged file drops its -wal.
                        wait_for_store(db_path, deadline=t_end)
                    elif db_path.exists() and not is_sharded(directory):
                        # No read-write connection may open on it: sqlite deletes the -wal when it closes one, and
                        # Windows cannot move a file this process holds open.
                        raise sqlite3.DatabaseError("recall.db is not a database")
                    db = ShardedRecallDB.open(directory, deadline=t_end)
                    chunks = db.load_chunk_headers()
                    return cls(
                        chunks,
                        use_embeddings=use_embeddings,
                        cache_dir=directory,
                        db=db,
                        lazy_chunks=True,
                    )
                except sqlite3.OperationalError as exc:
                    # A healthy store raises it too ("database is locked", "disk I/O error"); the file is never touched.
                    if db is not None:
                        with contextlib.suppress(Exception):
                            db.close()
                    # Asked of the text before any stored text it quotes: a decode error is raised on as it is.
                    if "locked" in sqlite_error_text(exc).lower():
                        raise sqlite3.OperationalError(
                            f"database is locked: {db_path} (waited {LOAD_BUSY_TIMEOUT_S:g} s)"
                        ) from exc
                    raise
                except sqlite3.DatabaseError as exc:
                    if db is not None:
                        with contextlib.suppress(Exception):
                            db.close()
                    if is_sharded(directory):
                        # A damaged sharded store is never moved; the caller names it.
                        raise
                    try:
                        st = os.stat(db_path)
                    except FileNotFoundError:
                        break
                    if store_reads():
                        # recall.db itself reads, so the error came from beside it; moving it aside would be wrong.
                        raise
                    if quarantine_recall_db(db_path, (st.st_dev, st.st_ino), exc) or not db_path.exists():
                        break
            # Fall through to JSONL path or empty index

        # Legacy JSONL — load and auto-migrate to SQLite
        if chunks_path.exists():
            chunks = []
            with open(chunks_path, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        chunks.append(TranscriptChunk.from_dict(json.loads(line)))
                    except (json.JSONDecodeError, KeyError):
                        continue  # Skip malformed lines

            # Migrate to SQLite
            db = RecallDB(db_path)
            index = cls(chunks, use_embeddings=use_embeddings, cache_dir=directory, db=db)
            index.save(directory)

            # Migrate embeddings from legacy JSON if present
            emb_path = directory / "transcript_embeddings.json"
            if emb_path.exists() and index._idx_to_rowid:
                try:
                    with open(emb_path, encoding="utf-8") as f:
                        cached = json.load(f)
                    old_embs = cached.get("embeddings", [])
                    old_hash = cached.get("hash")
                    if old_embs and old_hash == index._content_hash():
                        emb_mapping: dict[int, list[float]] = {}
                        for i, emb in enumerate(old_embs):
                            rowid = index._idx_to_rowid.get(i)
                            if rowid is not None:
                                emb_mapping[rowid] = emb
                        if emb_mapping:
                            db.save_embeddings(emb_mapping)
                            db.set_metadata("embedding_hash", index._content_hash())
                except (json.JSONDecodeError, KeyError, OSError):
                    pass

            # Clean up legacy files
            for old_file in [chunks_path, emb_path, directory / "manifest.json"]:
                with contextlib.suppress(OSError):
                    old_file.unlink()

            return index

        return cls([])

    # -------------------------------------------------------------------
    # File lookup
    # -------------------------------------------------------------------

    def lookup_files(
        self,
        pattern: str,
        max_chunks: int = 10,
        max_tokens: int = 500,
        after: str | None = None,
        before: str | None = None,
    ) -> str:
        """Find chunks that touched files matching the given pattern.

        Supports partial path matching: "repair.py" matches
        "src/graph/repair.py". Also matches basename-only.

        Results sorted newest-first (no BM25 scoring).
        """
        if not self.chunks or not pattern:
            return ""

        date_filter = self._filter_by_date(after, before)
        pattern_lower = pattern.lower()

        hits: list[tuple[int, float]] = []
        for i, chunk in enumerate(self._materialize_all_chunks()):  # read together, not one query a row
            if date_filter is not None and i not in date_filter:
                continue
            if not chunk.files_touched:
                continue
            for fp in chunk.files_touched:
                fp_lower = fp.lower()
                if pattern_lower in fp_lower or fp_lower.endswith("/" + pattern_lower):
                    hits.append((i, 1.0))
                    break

        if not hits:
            return ""

        # Sort newest-first by timestamp
        hits.sort(key=lambda x: self._get_chunk(x[0]).timestamp, reverse=True)
        return self._format_results(hits[:max_chunks], max_tokens, query=pattern)

    # -------------------------------------------------------------------
    # Session browsing
    # -------------------------------------------------------------------

    def list_sessions(
        self,
        max_sessions: int = 20,
        after: str | None = None,
        before: str | None = None,
    ) -> list[dict]:
        """Return recent sessions with summary info, newest-first."""
        candidates = []
        for session_id in self._session_order:
            chunks = self.sessions[session_id]

            timestamps = [c.timestamp for c in chunks if c.timestamp]
            if not timestamps:
                continue

            latest_ts = max(timestamps)
            earliest_ts = min(timestamps)

            if after and latest_ts < after:
                continue
            if before and earliest_ts >= before:
                continue

            transcript_chunks = [c for c in chunks if c.turn_index >= 0]
            candidates.append((
                session_id,
                chunks,
                transcript_chunks,
                earliest_ts,
            ))
            if len(candidates) >= max_sessions:
                break

        hydrated_by_id: dict[str, TranscriptChunk] = {}
        if self._lazy_chunks and self._db is not None:
            rows: dict[int, int] = {}
            for _, chunks, _, _ in candidates:
                for chunk in chunks:
                    idx = self._id_to_idx.get(chunk.id)
                    rowid = self._idx_to_rowid.get(idx) if idx is not None else None
                    if rowid is not None:
                        rows[rowid] = idx
            hydrated_by_id = {chunk.id: chunk for chunk in self._load_rows(rows).values()}
        else:
            hydrated_by_id = {
                chunk.id: chunk
                for _, chunks, _, _ in candidates
                for chunk in chunks
            }

        results = []
        for session_id, chunks, transcript_chunks, earliest_ts in candidates:
            # First user message as summary (skip journal chunks)
            sorted_chunks = sorted(transcript_chunks or chunks, key=lambda c: c.turn_index)
            first_msg = ""
            for c in sorted_chunks:
                full = hydrated_by_id.get(c.id, c)
                if full.user_text:
                    first_msg = full.user_text[:120]
                    if len(full.user_text) > 120:
                        first_msg += "..."
                    break

            all_files = set()
            for c in chunks:
                full = hydrated_by_id.get(c.id, c)
                all_files.update(full.files_touched)

            results.append({
                "session_id": session_id,
                "date": earliest_ts[:10],
                "turn_count": len(transcript_chunks),
                "first_message": first_msg,
                "files_count": len(all_files),
            })

        return results

    def session_tail(self, session_id: str) -> list[TranscriptChunk]:
        """Return one session's conversation turns, hydrated, oldest-first.

        Hydration is the point of this method. :meth:`load` returns *headers
        only* (``lazy_chunks=True``), so reading ``user_text`` off
        ``self.sessions[sid]`` yields empty strings rather than raising — a
        caller that skips hydration reports an empty session instead of failing.

        Chunks with a negative ``turn_index`` are excluded: that value is the
        sentinel for synthesized journal content, not conversation.
        """
        self._materialize_all_chunks(session_id)
        turns = [
            self._get_chunk(self._id_to_idx[header.id])
            for header in self.sessions.get(session_id, [])
            if header.turn_index >= 0
        ]
        turns.sort(key=lambda c: c.turn_index)
        return turns

    # -------------------------------------------------------------------
    # Stats
    # -------------------------------------------------------------------

    def stats(self) -> dict:
        """Return summary statistics about the index."""
        if not self.chunks:
            return {"chunk_count": 0, "session_count": 0}

        timestamps = [c.timestamp for c in self.chunks if c.timestamp]
        if self._db is not None:
            # Aggregate in SQL over the stored JSON-array
            # columns. The two set-comprehensions here previously each
            # triggered a full _materialize_all_chunks() hydration pass
            # (the triple materialization: cmd_stats's load + both of
            # these) -- 92% of cmd_stats cumulative time on the shared
            # -chunk index. The SQL path fetches no chunk bodies; suppressed
            # sessions and query-tail overlay replacement are handled at
            # the db layer for parity with the visible-chunk population.
            tools, files = self._db.distinct_tools_files()
        else:
            # No db (memory/JSONL path): chunks are fully loaded; one
            # fused pass replaces the two separate materializations.
            tools = set()
            files = set()
            for c in self.chunks:
                tools.update(c.tools_used)
                files.update(c.files_touched)
        return {
            "chunk_count": len(self.chunks),
            "session_count": len(self.sessions),
            "date_range": {
                "earliest": min(timestamps) if timestamps else "",
                "latest": max(timestamps) if timestamps else "",
            },
            "avg_chunks_per_session": len(self.chunks) / max(len(self.sessions), 1),
            "total_tools_used": len(tools),
            "total_files_touched": len(files),
            "embeddings_active": (
                self._embeddings is not None
                or (self._db is not None and self._db.has_embeddings())
            ),
            "embedding_provider": (
                type(self._embed_provider).__name__
                if self._embed_provider else None
            ),
            "storage_backend": "sqlite" if self._db else "memory",
            "knowledge_count": (
                self._db.knowledge_count() if self._db else 0
            ),
        }


# ---------------------------------------------------------------------------
# Project path utilities
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _GitSide:
    """What the ``.git`` FILE of a checkout leads to: the common git folder of the repository it names, whether it
    names an entry for a linked worktree there, and whether that repository names the checkout back (*known*)."""

    common: Path
    linked: bool
    known: bool


def _git_side(path: Path) -> _GitSide | None:
    """The git side of the checkout whose .git FILE is in *path*; None for a .git folder or none.

    An unpacked archive can bring a ``.git`` file that names any repository on this computer. So the other side has
    to say it as well: the repository's own ``worktrees/<name>/gitdir`` names *path*, or, for a submodule, the
    ``core.worktree`` of its git folder does. Nothing of a repository that does not is used.
    """
    git_path = path / ".git"
    # A real directory is the main worktree already; a file is a linked worktree, a submodule or a repository with
    # its git folder elsewhere
    if git_path.is_dir() or not git_path.is_file():
        return None
    try:
        common_dir = ask_git(path, "rev-parse", "--path-format=absolute", "--git-common-dir", text=True, timeout=5)
        if common_dir is None or common_dir.returncode != 0:
            return None
        common = Path(common_dir.stdout.strip())
        named = path / git_path.read_text(encoding="utf-8", errors="surrogateescape").partition("gitdir:")[2].strip()
        if named.resolve().parent == (common / "worktrees").resolve():
            back = (named / "gitdir").read_text(encoding="utf-8", errors="surrogateescape").strip()
            return _GitSide(common, True, bool(back) and _same_directory(str((named / back).parent), path))
        if named.resolve() != common.resolve():
            return _GitSide(common, False, False)
        for file in ("config", "config.worktree"):  # with a sparse checkout git keeps the setting in the second
            said = ask_git(path, "config", "--file", str(common / file), "--get", "core.worktree", text=True, timeout=5)
            submodule = said.stdout.strip() if said is not None else ""
            if submodule and _same_directory(str(common / submodule), path):
                return _GitSide(common, False, True)
        return _GitSide(common, False, False)
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired):
        return None


def _main_root_of(side: _GitSide | None) -> Path | None:
    """The main worktree root for a :func:`_git_side`; None unless it is a linked worktree its repository knows."""
    # --git-common-dir returns e.g. /Users/me/Development/rd/.git
    # The main worktree root is its parent
    # A submodule, or a repository made with --separate-git-dir, has its git folder as its common folder: no main
    # worktree, it is a project of its own.
    return side.common.parent if side is not None and side.linked and side.known else None


def _git_main_worktree_root(path: Path) -> Path | None:
    """If *path* is a linked git worktree that its repository knows, return the main worktree's root.

    Returns *None* if *path* is not in a git repo, is already the main worktree (``.git`` is a directory, not a
    gitdir pointer file), is a submodule, or names a repository that does not name it back.
    """
    return _main_root_of(_git_side(path))


_gripspace_cache: dict[str, tuple[Path | None, float]] = {}
_GRIPSPACE_CACHE_TTL = 60.0  # seconds


def _is_gr1_cache_root(home: Path) -> bool:
    """True when ``home/.grip`` is gr1's machine-level bare-repo cache and not a gr2 workspace.

    gr1 keeps that cache at ``$GRIP_CACHE_DIR`` or ``$HOME/.grip/cache`` (grip
    src/core/workspace_cache.rs), so at $HOME the ``.grip`` marker is ambiguous. Read as a
    workspace, every folder under $HOME resolved to $HOME, and with any repo directly under it
    (``~/.nvm``) the env-bound marker write planted ``$HOME/.synapt/gripspace-root``. A
    ``.grip`` holding nothing but ``cache`` (dotfiles aside), with no ``grip.toml`` beside it,
    is the cache; anything else gr2 writes there (a spec, per-desk state) keeps it a workspace.
    """
    if (home / "grip.toml").is_file():
        return False
    try:
        names = {p.name for p in (home / ".grip").iterdir() if not p.name.startswith(".")}
    except OSError:
        return False
    return names <= {"cache"}


def _has_workspace_grip(folder: Path) -> bool:
    """True when ``folder/.grip`` marks a workspace, and is not only gr1's machine cache.

    That cache sits in the REAL home folder, which is not always ``Path.home()``: a process whose
    HOME is redirected (a test, a sandbox) walks up through it from below, took it for a workspace
    and read and wrote the real store. So a cache-only ``.grip`` is no workspace anywhere, with two
    exceptions away from HOME: an EMPTY ``.grip`` still counts, and so does one beside a
    ``.gitgrip``, because gr1 once kept its cache inside each workspace.
    """
    if not (folder / ".grip").is_dir():
        return False
    if not _is_gr1_cache_root(folder):
        return True
    if folder.resolve() == Path.home().resolve():
        return False
    return not (folder / ".grip" / "cache").is_dir() or (folder / ".gitgrip").is_dir()


def _find_gripspace_root(path: Path) -> Path | None:
    """Walk up from *path* to find the gr1 or gr2 workspace root.

    Returns the gripspace root path, or *None* if not inside a gripspace.
    Analogous to ``_git_main_worktree_root`` but for multi-repo gripspaces.

    A gr2 workspace is marked by ``.grip/``. For gr1, distinguishes between a
    **gripspace root** (has ``.gitgrip/griptrees.json``) and a **linked
    griptree** (has ``.gitgrip/griptree.json`` — singular).
    When a linked griptree is found, resolves back to the gripspace root via
    the git worktree pointer in any sub-repo.

    Stops at ``$HOME`` to avoid matching stray ``.gitgrip/`` directories
    above the user's project hierarchy.  Results are cached per resolved path
    with a 60-second TTL so long-running processes (MCP server) pick up
    gripspace changes without restart.
    """
    import time

    current = path.resolve()
    cache_key = str(current)
    cached = _gripspace_cache.get(cache_key)
    if cached is not None:
        value, ts = cached
        if time.monotonic() - ts < _GRIPSPACE_CACHE_TTL:
            return value

    home = Path.home().resolve()
    while current != current.parent:
        gitgrip = current / ".gitgrip"
        if gitgrip.is_dir():
            # Linked griptree has griptree.json (singular) — always resolve
            # to parent gripspace, even if griptrees.json also exists (which
            # happens when `gr` clones the full directory structure).
            if (gitgrip / "griptree.json").exists():
                root = _resolve_griptree_parent(current, known=True)
                if root is not None:
                    _gripspace_cache[cache_key] = (root, time.monotonic())
                    return root
                # Membership is ASSERTED here but could not be VERIFIED. Use
                # the strongest signal that actually was verified: ".grip" is
                # positive evidence this directory is a workspace, so fall
                # through to it rather than reporting nothing.
                #
                # Without this, reordering the two markers would make things
                # WORSE for exactly this population: such a directory used to
                # short-circuit on ".grip" and resolve to itself, and would
                # instead resolve to nothing — fragmenting a store that
                # previously cohered, which is the failure this function is
                # being changed to prevent.
                if (current / ".grip").is_dir():
                    _gripspace_cache[cache_key] = (current, time.monotonic())
                    return current
                # No membership we can verify and no locality evidence either.
                # Return None EXACTLY as before, and deliberately do NOT keep
                # walking upward. Continuing the walk might well find a better
                # answer, but it would be a NEW behaviour for a case this
                # change is not about, and it would break the property that
                # makes this change checkable: every directory either improves
                # or is unchanged, and nothing else moves.
                _gripspace_cache[cache_key] = (None, time.monotonic())
                return None
            # Gripspace root has only griptrees.json (plural), no singular
            if (gitgrip / "griptrees.json").exists():
                _gripspace_cache[cache_key] = (current, time.monotonic())
                return current
            # Standalone-clone gripspace (new-agent-gripspace.sh) carries
            # neither griptree.json nor griptrees.json -- it registers as
            # an entry in a DIFFERENT gripspace's registry rather than
            # owning its own. Its own manifest at
            # .gitgrip/spaces/main/gripspace.yml is real, populated, and
            # is the only marker this shape of gripspace has, so accept
            # it as a fourth root signal. Without this, such a gripspace
            # is invisible to every store this function feeds (recall,
            # journal, channel) and the walk falls through to $HOME.
            # Same family as recall#974 and recall#936.
            if (gitgrip / "spaces" / "main" / "gripspace.yml").exists():
                _gripspace_cache[cache_key] = (current, time.monotonic())
                return current

        # MEMBERSHIP BEATS LOCALITY. gr2 owns one .grip/ namespace at the
        # workspace root, and spawned units live beneath it, so recognizing
        # that marker makes their shared index and knowledge land at the
        # containing workspace instead of at each unit cwd. That is still
        # true, and it is why this check exists.
        #
        # It is consulted AFTER the gr1 membership markers above, because the
        # two answer different questions: ".grip" asks "am I a workspace
        # containing units?", while .gitgrip/griptree.json asks "whose larger
        # whole am I a part of?". A directory can hold both, and store
        # resolution needs the second — a member's data belongs to the
        # workspace it is a member of. Checked first, ".grip" would shadow the
        # membership claim entirely: the directory resolves to itself, its
        # data lands where no other surface in that workspace looks, and
        # nothing anywhere reports a problem.
        if _has_workspace_grip(current):
            _gripspace_cache[cache_key] = (current, time.monotonic())
            return current
        # Don't walk above $HOME
        if current == home:
            break
        current = current.parent
    _gripspace_cache[cache_key] = (None, time.monotonic())
    return None


def _is_initialized_store(recall_dir: Path) -> bool:
    """Return True only if *recall_dir* (a ``.synapt/recall`` path) is a
    genuinely initialized recall store, not merely a directory that exists.

    ``is_dir()`` is not sufficient: other tools can create ``.synapt/recall/``
    for reasons that have nothing to do with recall ever having been used
    there. Measured directly (Stromus, 2026-09-05): ``gr spawn`` writes
    ``.synapt/recall/spawn_state.json`` as a side-file under the clone it
    runs from, so a bare ``gitgrip/.synapt/recall`` directory existed on a
    real desk holding nothing but that one unrelated file -- and the
    nearest-existing-store check below, keyed on ``is_dir()`` alone, treated
    it as an initialized store and routed resolution away from the real
    gripspace store to reach it.

    A store is genuinely initialized once recall itself has written to it:
    ``knowledge.jsonl`` (the first thing ``recall_save`` writes), an index
    database (``recall.db`` or the sharded ``index.db``, written by
    ``recall_build``), or a per-worktree journal (``recall_journal``'s first
    write). Any one of these is sufficient; a directory holding only
    side-files from other tools is not.
    """
    if (recall_dir / "knowledge.jsonl").exists():
        return True
    index_dir = recall_dir / "index"
    if (index_dir / "recall.db").exists() or (index_dir / "index.db").exists():
        return True
    worktrees_dir = recall_dir / "worktrees"
    if worktrees_dir.is_dir():
        return any(worktrees_dir.glob("*/journal.jsonl"))
    return False


# A person's own files in a .synapt/recall folder, as patterns under it: the file that switches capture off, reminders,
# settings, copied transcripts. Files other tools or recall's machinery leave there (spawn_state.json, hook-runs.jsonl,
# catch-up-gave-nothing.txt, locks) are not among them.
OWN_FILES = ("no-auto-capture", "reminders.json", "config.json", "worktrees/*/transcripts/*.jsonl")


def _holds_own_files(recall_dir: Path) -> bool:
    """True when *recall_dir* is an initialized store or holds one of OWN_FILES as a regular file, empty or not.

    The walk up, the look down and the line for a store further up ask this, so a subfolder whose folder holds only
    the file that switches capture off keeps its no. _is_initialized_store stays the question "does it hold history".
    The look down asks this of up to LOOK_DOWN_FOLDERS folders at every start, most of them without a store, so a
    folder that is not there is answered by one question.
    """
    if not recall_dir.is_dir():
        return False
    if _is_initialized_store(recall_dir):
        return True
    try:
        return any(p.is_file() for pattern in OWN_FILES for p in recall_dir.glob(pattern))
    except OSError:
        return False


BEFORE_IMPORT_PREFIX = "recall.before-import-"
INCOMING_PREFIX = "recall.incoming-"
INDEX_BEFORE_PREFIX = "index.before-import-"
_INDEX_BEFORE_PREFIX_0_31 = "index.before-merge-"  # what 0.31 called it while a merge ran
INDEX_INCOMING_PREFIX = "index.incoming-"


def _by_stamp(folder: Path, prefix: str) -> dict[str, Path]:
    """The folders in *folder* whose name starts with *prefix*, keyed by the stamp after it."""
    return {p.name[len(prefix):]: p for p in sorted(folder.glob(prefix + "*")) if p.is_dir()}


def _import_leftovers(store: Path) -> tuple[dict[str, Path], dict[str, Path]]:
    """The earlier stores and the incoming copies beside *store*, each keyed by the stamp in its name."""
    return _by_stamp(store.parent, BEFORE_IMPORT_PREFIX), _by_stamp(store.parent, INCOMING_PREFIX)


def _import_stopped_midway(store: Path) -> bool:
    """True when *store* is missing and an earlier store sits beside an incoming copy."""
    if store.exists():
        return False
    before, incoming = _import_leftovers(store)
    return bool(before and incoming)


def _repair_stopped_import(store: Path) -> None:
    """Put the earlier store back when a replace import stopped between its two renames.

    Only a pair with one stamp says so. An earlier store alone is a finished import whose new store was removed
    later, maybe on purpose, so it is left where it is. Anything else is refused, never answered with an empty store.
    """
    before, incoming = _import_leftovers(store)
    if not before or not incoming:
        return
    pairs = before.keys() & incoming.keys()
    if len(pairs) != 1:
        raise ShownValueError(
            f"No recall store at {store}. Earlier stores: {', '.join(map(str, before.values()))}. "
            f"Unfinished imports: {', '.join(map(str, incoming.values()))}. Nothing was changed. "
            f"To go back to an earlier store, rename it to {store}. To start empty, move all of these away."
        )
    stamp = pairs.pop()
    kept = before[stamp]
    try:
        kept.rename(store)
    except OSError:
        if not store.exists():
            raise
        return  # another process put it back first
    print(f"synapt: an import stopped before it finished. Your earlier store is back at {store}. "
          f"What the import had copied is at {incoming[stamp]}. You can delete it.", file=sys.stderr)


def _earlier_indexes(store: Path) -> dict[str, Path]:
    """The earlier indexes that merges left in *store*, under this version's name and the one of 0.31, by stamp."""
    return _by_stamp(store, _INDEX_BEFORE_PREFIX_0_31) | _by_stamp(store, INDEX_BEFORE_PREFIX)


def repair_stopped_merge(store: Path) -> None:
    """Put the earlier index back when a merge stopped between its two renames, and remove what a stop left behind.

    Call it with the build lock of *store* held. An earlier index and an incoming copy with one stamp say that the
    second rename never came. An earlier index alone is kept from a finished merge: it is never removed here.
    """
    index = store / "index"
    before, incoming = _earlier_indexes(store), _by_stamp(store, INDEX_INCOMING_PREFIX)
    for stamp in sorted(before.keys() & incoming.keys()):
        made = ""
        if index.exists():  # a program made a new one in the gap; keep it, out of the way
            aside = store / f"index.made-during-merge-{stamp}"
            index.rename(aside)
            made = f" A program had made a new index in between; it is kept at {aside}."
        before.pop(stamp).rename(index)
        print(f"synapt: an import stopped before it finished. Your earlier index is back at {index}.{made} "
              "Run the same import again to finish it.", file=sys.stderr)
    # A copy that never came into place is not needed: the same import makes it again.
    for left in incoming.values():
        shutil.rmtree(left, ignore_errors=True)


def _repair_missing_index(store: Path) -> None:
    """Repair a stopped merge in *store*, whose index is missing. Does nothing while a merge or a build still runs."""
    if not _earlier_indexes(store):
        return
    from synapt.recall.cli import _acquire_build_lock, _release_build_lock

    lock = _acquire_build_lock(store, timeout=0)
    if lock is None:
        return
    try:
        repair_stopped_merge(store)
    finally:
        _release_build_lock(lock)


def _nearest_existing_store_root(path: Path, stop_at: Path | None = None) -> Path | None:
    """Walk up from *path* and return the NEAREST ancestor (including
    *path* itself) whose ``.synapt/recall`` store holds history or own
    files, stopping at *stop_at* (inclusive) if given, else at ``$HOME``
    or the filesystem root. Returns ``None`` if none exists in that range.

    A store deliberately initialized at a root NESTED under an agent desk
    (e.g. a test-isolation directory a level below the desk's own
    gripspace) is not itself a git worktree or a gripspace boundary, so the
    walk-up in ``project_data_dir`` used to skip straight past it to the
    ENCLOSING desk's root -- a root nested under a desk is never isolated.
    This check runs BEFORE the boundary is
    accepted in the ambient (no env override, no explicit project_dir)
    branch: an already-initialized store at or below the git/gripspace
    boundary wins over that boundary, because it is the more specific,
    already-established coordinate.

    ``stop_at`` is load-bearing, not cosmetic: an unbounded walk toward
    ``$HOME`` treats ANY existing store between the caller's boundary and
    home as if it were nested under the caller's own project, which is not
    the claim this check is allowed to make. Measured directly (2026-09-05):
    a stray ``.synapt/recall`` leaked at the shared macOS ``$TMPDIR`` root
    by an unrelated earlier run silently hijacked five pre-existing
    ambient-resolution tests the moment this function's walk was allowed to
    pass their fixture's own gripspace boundary looking for something
    nearer -- the exact "walked past the wrong thing" failure this function
    exists to fix, one boundary further out. Bounding the walk at the
    caller-supplied boundary means a store outside that boundary can never
    be mistaken for one nested inside it, leaked debris included. It never
    walks PAST an existing store to find an ancestor's -- only the nearest
    one, starting from *path*.
    """
    home = Path.home().resolve()
    limit = stop_at.resolve() if stop_at is not None else home
    current = path.resolve()
    while True:
        store = current / ".synapt" / "recall"
        if _holds_own_files(store) or _import_stopped_midway(store):
            return current
        if current == limit or current == home or current == current.parent:
            return None
        current = current.parent


def _resolve_griptree_parent(griptree_path: Path, *, known: bool = False) -> Path | None:
    """Resolve a linked griptree back to its parent gripspace root.

    Uses the git worktree pointer in any sub-repo to find the main worktree,
    then walks up from there to find the gripspace root.

    With *known*, only a sub-repo that its repository names back counts, and no link: a clone can hold a link to
    another project's checkout, and an archive a pointer to it. Without, a pointer alone is enough, also a dead one:
    for the marker, where a parent found means the folder is NOT used.
    """
    # Find any sub-repo with a .git file (linked worktree pointer)
    try:
        children = list(griptree_path.iterdir())
    except OSError:
        return None
    for child in children:
        # The folder that was checked is the one to walk up from: the path as written can pass through another project.
        if known:
            main_repo_root = None if child.is_symlink() else main_checkout(child)
        else:
            main_repo_root = _main_checkout_as_written(child)
        # Walk up from main repo to find gripspace root
        candidate = main_repo_root
        home = Path.home().resolve()
        try:
            while candidate is not None and candidate != candidate.parent:
                if (candidate / ".gitgrip" / "griptrees.json").exists():
                    return candidate
                if candidate == home:
                    break
                candidate = candidate.parent
        except OSError:  # a folder on the way that may not be opened
            continue
    return None


def _main_checkout_as_written(folder: Path) -> Path | None:
    """The main checkout that the ``.git`` file of *folder* names, taken at its word. Never a reason to use a store."""
    git_path = folder / ".git"
    if not git_path.is_file():
        return None
    try:
        content = git_path.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    if not content.startswith("gitdir:"):
        return None
    # .git file contains: "gitdir: /path/to/main/.git/worktrees/<name>/"
    named = Path(content.split(":", 1)[1].strip())
    return next((above.parent for above in (named, *named.parents) if above.name == ".git"), None)


# Claude Code cuts a longer project folder name here and adds a hash.
_CLAUDE_NAME_LIMIT = 200


def project_slug(project_dir: Path | None = None) -> str:
    """Convert a project path to Claude Code's directory slug format.

    Claude Code stores per-project data at ~/.claude/projects/<slug>/
    where the slug is the absolute path with every character that is no
    ASCII letter or digit replaced by ``-``: separators, spaces, dots and
    underscores alike. A name longer than 200 is cut there and ends in ``-``
    and a short hash of the path.

    Examples:
        /Users/me/Development/synapse → -Users-me-Development-synapse
        /Users/me/my app/web_ui.v2 → -Users-me-my-app-web-ui-v2
        C:\\Code\\fp-loom → C--Code-fp-loom
    """
    p = (project_dir or Path.cwd()).resolve()
    # Counted as JavaScript counts: a character beyond the 16-bit range is two.
    raw = str(p).encode("utf-16-le", "surrogatepass")
    units = [raw[i] | raw[i + 1] << 8 for i in range(0, len(raw), 2)]
    name = "".join(chr(u) if u < 128 and chr(u).isalnum() else "-" for u in units)
    if len(name) <= _CLAUDE_NAME_LIMIT:
        return name
    number = 0
    for unit in units:
        number = (number * 31 + unit) & 0xFFFFFFFF
    number = min(number, 0x100000000 - number)  # the size of a signed 32-bit number
    ending = ""
    while number or not ending:
        number, digit = divmod(number, 36)
        ending = "0123456789abcdefghijklmnopqrstuvwxyz"[digit] + ending
    return f"{name[:_CLAUDE_NAME_LIMIT]}-{ending}"


def separator_slug(project_dir: Path | None = None) -> str:
    """The path with only its separators replaced by ``-``, the name recall itself has always given a project.

    It still names what recall wrote under it, and it is a second place to look for a project's transcripts.
    """
    p = (project_dir or Path.cwd()).resolve()
    return str(p).replace("\\", "/").replace(":", "/").replace("/", "-")


def _first_cwd(transcript: Path) -> str | None:
    """The directory a Claude Code session was started in, or None when its first lines do not say."""
    try:
        with open(transcript, "rb") as f:  # a first line can be long, and only the one with the directory is decoded
            for line in itertools.islice(f, 50):
                if b'"cwd"' not in line:
                    continue
                try:
                    cwd = json.loads(line.decode("utf-8", "replace")).get("cwd")
                except (ValueError, AttributeError, RecursionError):
                    continue
                if isinstance(cwd, str) and cwd:
                    return cwd
    except OSError:
        pass
    return None


def _same_directory(cwd: str, project: Path) -> bool:
    """The disk decides: another case, or an accent stored apart, can still be the same directory."""
    try:
        return os.path.samefile(cwd, project)
    except (OSError, ValueError):
        return os.path.normcase(Path(cwd).resolve()) == os.path.normcase(project.resolve())


def _is_another_project(folder: Path, project: Path) -> bool:
    """True when the sessions in *folder* that name a directory all name another one than *project*.

    ``my_app`` and ``my-app`` share one Claude Code folder. One that names none is taken.
    """
    cwds = _started_in(folder)
    return bool(cwds) and not any(_same_directory(cwd, project) for cwd in cwds)


def _lies_in(path: Path, project: Path) -> bool:
    """True when *path*, with its links followed, is *project* or lies below it."""
    try:
        real, root = path.resolve(), project.resolve()
    except (OSError, RuntimeError, ValueError):
        return False
    return real == root or root in real.parents


_KEEP_FIRST_CWDS_FROM = 64  # a chat takes about a millisecond to open: fewer are read again each time
_KEEP_FIRST_CWDS_EVERY = 500  # a hook may be stopped after a few seconds, and the next one goes on from here
_first_cwds: dict[str, dict[str, list]] = {}


def _first_cwds_file(folder: Path) -> Path:
    """Under the home folder and never in a store: a project may bring its store along, and with it a false answer."""
    name = hashlib.sha256(str(folder).encode("utf-8", "surrogatepass")).hexdigest()[:24]
    return Path.home() / ".synapt" / "chat-folders" / f"{name}.json"


def _started_in(folder: Path) -> set[str]:
    """Every directory in which a session in *folder* says it was started.

    Each chat is opened once and its answer kept by file name, size and time, in this process and, for a folder
    with many, in a file, so that a session start does not open thousands of them.
    """
    key = str(folder)
    kept = _first_cwds.get(key)
    if kept is None:
        try:
            kept = json.loads(_first_cwds_file(folder).read_text(encoding="utf-8"))
        except (OSError, ValueError, RecursionError):
            kept = {}
        if not isinstance(kept, dict):
            kept = {}
    now: dict[str, list] = {}
    opened = 0
    for transcript in folder.glob("*.jsonl"):
        try:
            state = transcript.stat()
        except OSError:
            continue
        before = kept.get(transcript.name)
        if (
            isinstance(before, list) and before[:2] == [state.st_size, state.st_mtime_ns] and len(before) == 3
            and (before[2] is None or isinstance(before[2], str))
        ):
            now[transcript.name] = before
            continue
        opened += 1
        now[transcript.name] = [state.st_size, state.st_mtime_ns, _first_cwd(transcript)]
        if opened % _KEEP_FIRST_CWDS_EVERY == 0:
            _keep_first_cwds(_first_cwds_file(folder), {**kept, **now})
    _first_cwds[key] = now
    if opened >= _KEEP_FIRST_CWDS_FROM:
        _keep_first_cwds(_first_cwds_file(folder), now)
    return {cwd for _, _, cwd in now.values() if cwd is not None}


def _keep_first_cwds(file: Path, now: dict[str, list]) -> None:
    """Written whole and then put in place. Without it the next process only takes longer."""
    try:
        file.parent.mkdir(parents=True, exist_ok=True)
        fd, new = tempfile.mkstemp(dir=file.parent, prefix=file.name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                json.dump(now, stream)
            os.replace(new, file)
        except BaseException:
            os.unlink(new)
            raise
    except (OSError, ValueError):
        pass


def _started_elsewhere(folder: Path, project: Path) -> str | None:
    """A directory outside *project* in which a session in *folder* was started, or None when there is none.

    ``work/dev`` and ``work-dev`` get one Claude Code folder. A project may not take the other's sessions, so
    such a folder is taken by neither. A directory that is gone counts too: its disk may only be unplugged.
    The repositories of one workspace share a store, so they may share a folder.
    """
    root = _find_gripspace_root(project)
    ours = root if root is not None and _lies_in(project, root) else project
    for cwd in sorted(_started_in(folder)):
        if not _same_directory(cwd, project) and not _lies_in(Path(cwd), ours):
            return cwd
    return None


def _holds_a_session_of(folder: Path, project: Path) -> bool:
    """True when a session in *folder* says that it was started in *project*."""
    return any(_same_directory(cwd, project) for cwd in _started_in(folder))


def claude_project_folders(
    project_dir: Path | None = None, left_out: dict[Path, str] | None = None,
) -> list[Path]:
    """Every folder in which Claude Code may keep *project_dir*, existing or not, configured root first.

    A folder that is not taken because of a session started elsewhere goes into *left_out*, with that directory.
    """
    project = (project_dir or Path.cwd()).resolve()
    name, other = project_slug(project), separator_slug(project)
    found: list[Path] = []
    for root in claude_projects_roots(relative_to=project_dir or Path.cwd()):
        if name == other or not _is_another_project(root / name, project):
            found.append(root / name)
        elif left_out is not None and (elsewhere := _started_elsewhere(root / name, project)) is not None:
            left_out[root / name] = elsewhere
        if len(name) > _CLAUDE_NAME_LIMIT:
            # An earlier Claude Code ended a cut name in another way. Other
            # projects share the first part, so a session has to say it is ours.
            start = name[: _CLAUDE_NAME_LIMIT + 1]
            found.extend(
                folder for folder in sorted(root.glob(f"{start}*"))
                if folder.name != name and _holds_a_session_of(folder, project)
            )
        elif name != other:
            found.append(root / other)
    taken: list[Path] = []
    for folder in found:
        elsewhere = _started_elsewhere(folder, project)
        if elsewhere is None:
            taken.append(folder)
        elif left_out is not None:
            left_out[folder] = elsewhere
    return taken


def _worktree_name(project_dir: Path | None = None) -> str:
    """Return the stable worktree or workspace name for per-worktree data.

    For the main worktree at ``/Users/me/Development/rd``, returns ``rd``.
    For a linked worktree at ``/Users/me/Development/poe``, returns ``poe``.

    ``SYNAPT_RECALL_WORKTREE`` overrides the basename when set and no explicit
    *project_dir* was passed. It exists as the companion to
    ``SYNAPT_RECALL_ROOT``: redirecting only the store root would file this
    caller's per-worktree data under its cwd basename inside the shared store —
    potentially another workspace's namespace, which is cross-attribution
    rather than sharing.
    """
    if project_dir is None:
        env_name = os.environ.get("SYNAPT_RECALL_WORKTREE")
        if env_name:
            if "/" in env_name or "\\" in env_name or env_name in (".", ".."):
                raise ShownValueError(
                    f"SYNAPT_RECALL_WORKTREE must be a bare namespace label, "
                    f"got {env_name!r}. A path component here would relocate "
                    f"per-worktree files outside worktrees/."
                )
            return env_name

    current = (project_dir or Path.cwd()).resolve()
    grip_root = _find_gripspace_root(current)
    # A gr2 workspace (`.grip` marker) is ONE per-worktree bucket: a constituent
    # repo's own `.git` must NOT mint a per-repo slice, or a session standing in
    # the repo and a session standing at the workspace root write to different
    # buckets keyed on the cwd basename. The workspace boundary wins over any
    # constituent `.git` below it. gr1 gripspaces (no `.grip`) keep their
    # per-constituent-repo buckets via the walk below.
    #
    # THE BUCKET IS LOCALITY, NOT MEMBERSHIP (recall#974). `_find_gripspace_root`
    # resolves a linked griptree (`.gitgrip/griptree.json`) to its PARENT gripspace
    # by membership, so its index and knowledge cohere with the parent's store —
    # correct for the STORE. But a linked griptree is a DISTINCT desk that shares
    # the store while keeping its own history, so the per-worktree journal bucket
    # must use the linked griptree's OWN name, not the parent's. Returning
    # `grip_root.name` here (the membership-resolved parent) collapsed a linked
    # griptree and its parent gr2 workspace into one bucket, and each read the
    # other's entries (measured live: `synapt` and its linked griptree `synapt-dev`
    # both landed in the `synapt` bucket). So when membership proves we are inside a
    # gr2 workspace, take the NEAREST `.grip` by LOCALITY as the desk instead.
    if grip_root is not None and (grip_root / ".grip").is_dir():
        home = Path.home().resolve()
        candidate = current
        while candidate != candidate.parent:
            if _has_workspace_grip(candidate):
                return candidate.name
            if candidate == home:
                break
            candidate = candidate.parent
        return grip_root.name
    candidate = current
    while candidate != candidate.parent:
        # A .git marker identifies the root of either a main checkout or a
        # linked worktree. It is a directory in the former and a file in the
        # latter. Keep walking only until the nearest such root so a
        # constituent repository retains its own bucket inside a shared
        # gripspace store.
        if (candidate / ".git").exists():
            return candidate.name
        if (candidate / ".gitgrip" / "griptree.json").exists():
            return candidate.name
        if candidate == grip_root:
            break
        candidate = candidate.parent

    # A non-git directory inside a gripspace still belongs to the workspace.
    # This mirrors data-root resolution and prevents a cwd subdirectory from
    # becoming a second, silently partial journal bucket.
    if grip_root is not None:
        return grip_root.name
    return current.name


# ---------------------------------------------------------------------------
# Data-root policy seam
# ---------------------------------------------------------------------------
# A consumer may install a callable consulted with (operation, path) when a
# recall data root is resolved, before any directory is created or migrated.
# With no policy installed this is a no-op and behaviour is unchanged.

_data_root_policy = None


def set_data_root_policy(policy):
    """Install a recall data-root policy; returns the previous one."""
    global _data_root_policy
    previous = _data_root_policy
    _data_root_policy = policy
    return previous


def _guard_data_root(operation: str, path: Path) -> Path:
    """Consult the installed policy, then return *path* unchanged."""
    policy = _data_root_policy
    if policy is not None:
        policy(operation, path)
    return path


# Recall no longer follows this file, since it comes with the project. Where one stands, session start says so.
_GRIPSPACE_ROOT_MARKER_RELPATH = Path(".synapt") / "gripspace-root"


def _gripspace_has_registered_repo(root: Path) -> bool:
    """True when *root* is a POPULATED gripspace: something (``gr spawn``,
    ``gr repo add``) has actually registered at least one member repo,
    rather than *root* being a hand-built directory that merely carries a
    gripspace marker with nothing inside it.

    Read using only the OSS-visible signals ``project_transcript_dirs``
    already reads for the same purpose (declared griptrees, direct child
    ``.git`` repos, ``.worktrees/*``) -- this deliberately never parses any
    gr2 workspace/agent/repo manifest for identity content, which stays
    premium (see the Identity Test in claude.md).
    """
    griptrees_json = root / ".gitgrip" / "griptrees.json"
    if griptrees_json.is_file():
        try:
            data = json.loads(griptrees_json.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            data = {}
        if data.get("griptrees"):
            return True
    try:
        children = list(root.iterdir())
    except OSError:
        children = []
    for child in children:
        if not child.is_dir():
            continue
        if (child / ".git").exists():
            return True
        if child.name == ".worktrees":
            try:
                worktrees = list(child.iterdir())
            except OSError:
                worktrees = []
            if any(wt.is_dir() and (wt / ".git").exists() for wt in worktrees):
                return True
    return False


_INVERTED_MARKER_WARNED: set[str] = set()
_REBIND_REFUSAL_WARNED: set[str] = set()


def _griptree_worktree_is_live(griptree_path: Path) -> bool:
    """True when *griptree_path* has at least one sub-repo whose ``.git`` file
    points at a linked worktree directory that STILL EXISTS.

    ``_resolve_griptree_parent`` derives the parent by string-walking the
    ``gitdir:`` path and never checks that the worktree it names is still
    there, so a linked griptree whose worktree has been pruned (``git worktree
    remove``) -- leaving ``griptree.json`` and the ``.git`` pointer behind --
    still resolves a parent from a dead pointer. This confirms the pointer is
    live, so the own-child guard rests on a real membership rather than a stale
    one. It takes the pointer at its word on purpose: a true answer here only makes
    recall refuse to save a marker, and never leads it into the folder named.
    """
    try:
        children = list(griptree_path.iterdir())
    except OSError:
        return False
    for child in children:
        git_path = child / ".git"
        if git_path.is_file():
            try:
                content = git_path.read_text(encoding="utf-8").strip()
            except OSError:
                continue
            if content.startswith("gitdir:"):
                gitdir = Path(content.split(":", 1)[1].strip())
                if gitdir.exists():
                    return True
    return False


def _marker_target_is_own_child(
    marker_dir: Path, target: Path, *, require_live: bool = True
) -> bool:
    """True when *target* is a LINKED griptree (``.gitgrip/griptree.json``)
    whose parent gripspace is *marker_dir* itself.

    This is the one shape a shared-gripspace-root marker must never take: a
    gripspace ROOT recording a redirect to one of its OWN member griptrees.
    Following it collapses the parent's presence, cursors and per-desk buckets
    onto a child desk -- the "one directory, two identities" store collision,
    the sibling of ``_persist``'s unpopulated-root guard (recall#1124). Linked
    children correctly point UP at the parent (``self_root == resolved`` there,
    so ``_persist`` returns early and never writes); only a parent pointing
    DOWN at a child is inverted.

    ``require_live`` splits the two call sites, because the safe direction is
    opposite for each:

    - The WRITE refusal (``require_live=True``, the default) must be NARROW: a
      target whose worktree has been pruned (``.git`` pointer dangling) is no
      longer a live child, so refusing a legitimate marker to it would
      OVER-block a real write. Bias to "not own child" when membership cannot
      be confirmed live.
    - The READ "treat as stale" test (``require_live=False``) must be STRICT:
      a recorded marker naming an own child by structure is inverted whether
      or not the worktree still exists, and FOLLOWING it collapses the parent
      onto that child's store. A pruned child still has its ``.grip`` /
      ``.synapt/recall`` and is still the wrong store to resolve onto, so the
      read must reject it regardless of liveness (the under-block a liveness-
      gated read would allow).

    Scoped to this predicate rather than ``_resolve_griptree_parent`` so
    general gripspace resolution (``_find_gripspace_root``) is unchanged; only
    the marker guard narrows, and only on the write side.
    """
    try:
        target = target.resolve()
    except OSError:
        return False
    if not (target / ".gitgrip" / "griptree.json").is_file():
        return False
    parent = _resolve_griptree_parent(target)
    try:
        if parent is None or parent.resolve() != marker_dir.resolve():
            return False
    except OSError:
        return False
    if require_live:
        return _griptree_worktree_is_live(target)
    return True


def _warn_inverted_marker_once(marker_dir: Path, target: Path) -> None:
    """Log an ignored inverted marker once per (marker_dir, target) pair, so a
    long-running MCP server that re-resolves on every call reports the stale
    redirect exactly once rather than on every message."""
    key = f"{marker_dir}=>{target}"
    if key in _INVERTED_MARKER_WARNED:
        return
    _INVERTED_MARKER_WARNED.add(key)
    import sys

    print(
        f"[recall] ignoring an inverted gripspace-root marker for "
        f"{marker_dir} in {allowed_file()}: it names {target}, one "
        f"of this gripspace's own linked griptrees (a parent->child redirect "
        f"that would collapse two desks onto one store). Resolving by walk-up "
        f"instead; remove the marker to silence this.",
        file=sys.stderr,
    )


def _persist_shared_gripspace_root(resolved: Path, env_var: str) -> None:
    """Record *resolved* as the shared coordinate for the CALLER's own
    gripspace, in the person's own file (synapt.allowed), so a later call with no env var in its shell (a bare CLI
    invocation) can converge on the same root an env-bound call (the MCP
    server, always gr-spawned) used.

    Best-effort: this is a side effect of a resolution that already
    succeeded via the env var, so a write failure (read-only fs, permission)
    must not turn a working env-bound call into a failure.

    Routed through ``_guard_data_root`` before touching disk, exactly like
    ``project_data_dir``'s own write target: a test-isolated caller whose
    cwd happens to walk up into a REAL gripspace (rather than a tmp_path
    fixture) must not have this side effect plant a real file, the same
    contract project_data_dir already enforces for its own store root.

    Refuses when the caller's own gripspace is not itself POPULATED (no
    registered repo) -- a real agent worktree is created by ``gr spawn`` /
    ``gr repo add`` and always has at least one member repo; a hand-built
    scratch directory that merely carries a bare gripspace marker never
    does. Without this, an ambient ``GRIPSPACE_ROOT`` still set in a shell
    poisons the FIRST scratch gripspace it happens to be run from with a
    marker pointing at the real team root, and every later env-less call
    from that scratch dir silently converges on the real store too
    (recall#1124, the marker half of a 2026-09-05 incident; #1123 is the
    resolver half). An explicit ``project_dir`` argument still bypasses this
    entire function (named intent, never ambient) -- see the caller.
    """
    self_root = _find_gripspace_root(Path.cwd())
    if self_root is None:
        return
    if self_root == resolved:
        # SELF-BINDING (P2): an env-bound call whose root IS the caller's own
        # gripspace is the strongest first-binding signal there is -- bind
        # the root to itself if no marker exists, so a root is bound first by
        # an agent physically inside it, not by a caller whose env names
        # another root and not by a hand-written file. A gripspace with no
        # marker is otherwise bound by the FIRST read from a caller naming a
        # different root (the marker's content cannot distinguish a legitimate
        # sibling desk's binding from a different-root one without an identity
        # signal). Narrowed to
        # PHYSICAL PRESENCE (cwd IS the root): a call from a linked child
        # whose walk-up resolves UP to this root is a call from a DIFFERENT
        # gripspace, and it must not write into the parent's marker dir.
        if Path.cwd().resolve() == self_root:
            if _recorded_root(self_root) is None:
                _guard_data_root("gripspace_root_marker", allowed_file())
                _record_root(self_root, resolved)
        return
    if not _gripspace_has_registered_repo(self_root):
        import sys

        print(
            f"[recall] refusing to persist a shared-gripspace-root marker: "
            f"{self_root} is not a populated gripspace (no registered "
            f"repo) -- not binding it to {resolved} from {env_var}. "
            f"Register a repo first (gr spawn / gr repo add) if this "
            f"binding is intentional.",
            file=sys.stderr,
        )
        return
    if _marker_target_is_own_child(self_root, resolved):
        import sys

        print(
            f"[recall] refusing to persist a shared-gripspace-root marker: "
            f"{resolved} is one of {self_root}'s own linked griptrees, so a "
            f"marker here would make this gripspace root redirect to its own "
            f"child (collapsing two desks onto one store). Not binding it from "
            f"{env_var}. A linked child resolves UP to this root already; a "
            f"root must not resolve DOWN to a child.",
            file=sys.stderr,
        )
        return
    _guard_data_root("gripspace_root_marker", allowed_file())
    # FIRST BINDING WINS (a live instance, 2026-09-23 04:12): the marker
    # this gripspace already carries may name a DIFFERENT live gripspace (a
    # self-binding, or a binding made by an earlier env-bound call), and an
    # env var in THIS process's shell is ambient evidence from a caller
    # whose cwd is here, not authority to rebind it. The live instance: a
    # process whose GRIPSPACE_ROOT named a different populated gripspace ran
    # a read from inside this one; both existing refusals passed, and the
    # read REWROTE this root's own marker -- every env-less call from that
    # cwd then resolved the other root's store for as long as the rewrite
    # stood. So: an existing marker naming a different LIVE gripspace is not
    # replaced. A STALE marker (recorded target gone) may still be rebound:
    # that is the recovery path the staleness machinery exists for, and the
    # env-bound call is the only caller that can perform it.
    existing = _recorded_root(self_root)
    if existing is not None and existing.is_dir() and _is_gripspace_root_marker_dir(existing):
        if existing.resolve() == resolved:
            return
        import sys

        _key = f"{self_root}=>{resolved}"
        if _key in _REBIND_REFUSAL_WARNED:
            return
        _REBIND_REFUSAL_WARNED.add(_key)
        print(
            f"[recall] refusing to rebind the shared-gripspace-root "
            f"marker of {self_root}: it already names the live gripspace "
            f"{existing}, and {resolved} (from {env_var}) is a different "
            f"live root. First binding wins; a rebind is an explicit act "
            f"-- set SYNAPT_RECALL_ROOT for a one-shot override, or run "
            f"in {self_root}: synapt recall allow --root <folder>",
            file=sys.stderr,
        )
        return
    _record_root(self_root, resolved)


def _recorded_root(workspace: Path) -> Path | None:
    """The root the person's own file names for *workspace*."""
    root = allowed(workspace).get("root")
    return Path(root) if isinstance(root, str) and os.path.isabs(root) else None


def _record_root(workspace: Path, root: Path) -> None:
    try:
        allow(workspace, root=str(root))
    except (OSError, NotAllowed):
        pass


def unfollowed_root_file(project_dir: Path | None = None) -> str | None:
    """One line when this workspace has the file recall once followed to another workspace, and the person's own file
    does not say which root it uses; else None. What the file names is not shown: it may be a stranger's text."""
    if project_dir is None and any(os.environ.get(name) for name in ("SYNAPT_RECALL_ROOT", "GRIPSPACE_ROOT")):
        return None
    workspace = _find_gripspace_root(project_dir or Path.cwd())
    if workspace is None or _recorded_root(workspace) is not None:
        return None
    file = workspace / _GRIPSPACE_ROOT_MARKER_RELPATH
    if not file.is_file():
        return None
    try:
        if not file.is_symlink() and file.read_text(encoding="utf-8").strip() == str(workspace):
            return None
    except (OSError, ValueError):
        pass
    return (f"this workspace has a file {_GRIPSPACE_ROOT_MARKER_RELPATH} that names another workspace, and recall no "
            "longer follows it, so memory shared with that one is not shown here. Only if you share it on purpose, "
            "run in this workspace: synapt recall allow --root <that folder>")


def _is_gripspace_root_marker_dir(path: Path) -> bool:
    """True when *path* itself (not a walk-up) carries a gripspace marker.

    Checked directly against the recorded path, not via ``_find_gripspace_root``
    (which would walk further up and could find a DIFFERENT, unrelated
    gripspace above a moved/renamed target -- that would silently swap
    which coordinate the marker names rather than correctly reporting the
    recorded one as gone).
    """
    return (path / ".gitgrip").is_dir() or _has_workspace_grip(path)


def _read_shared_gripspace_root_marker() -> tuple[Path | None, Path | None]:
    """Read what an earlier env-bound call persisted for the CALLER's own
    gripspace in the person's own file, so an env-less call (bare CLI) converges without requiring
    the env var in its own shell.

    Returns ``(resolved, stale_target)``: *resolved* is the marker's target
    when it still names a real gripspace, else None; *stale_target* is the
    recorded path when a marker existed but no longer names one (a moved
    coordinator tree or a deleted gripspace must not redirect a worktree
    forever), else None. No marker at all yields ``(None, None)`` -- staleness
    is reported only when a marker existed and was found untrustworthy, never
    invented for the "no marker ever written" case.
    """
    self_root = _find_gripspace_root(Path.cwd())
    if self_root is None:
        return None, None
    recorded = _recorded_root(self_root)
    if recorded is None:
        return None, None
    if recorded.is_dir() and _is_gripspace_root_marker_dir(recorded):
        # STRICT on read (require_live=False): an inverted marker naming an own
        # child must not be followed whether or not the child's worktree is
        # still live -- a pruned child keeps its .grip/.synapt store and is
        # still the wrong coordinate to resolve onto. Liveness gates the WRITE
        # refusal only.
        if _marker_target_is_own_child(self_root, recorded, require_live=False):
            # An inverted parent->child marker: this gripspace root names one
            # of its own linked griptrees. Do not follow it (that collapses two
            # desks onto one store); report it stale so the resolver walks up,
            # which resolves this root to ITSELF. Logged once.
            _warn_inverted_marker_once(self_root, recorded)
            return None, recorded
        return recorded, None
    return None, recorded


def _resolve_root_and_source(project_dir: Path | None = None) -> tuple[Path | None, str]:
    """Return ``(path, source)`` -- the resolved override root (or None to
    fall through to a filesystem walk-up) and a short label naming what
    chose it: ``env:SYNAPT_RECALL_ROOT``, ``env:GRIPSPACE_ROOT``,
    ``marker:<path>``, or ``walk-up`` (optionally naming an ignored stale
    marker). One shared implementation so ``_resolve_project_root_override``
    (the resolution machinery) and ``describe_root_source`` (disclosure)
    cannot drift into disagreeing about which source actually applied.

    Shared by ``project_data_dir`` (Tier-3 local/state store) and
    ``channel._read_manifest_url`` (Tier-2 global/log store) so an override
    honored by one resolver is honored by both. Before this,
    ``SYNAPT_RECALL_ROOT`` was consulted only here:
    a caller who set it to redirect the local store (a reconstruction
    scratch dir, an export ``--path``, a test isolation helper) got the log
    store routed to the real gripspace's Tier-2 global path while the state
    store correctly followed the override — two different gripspaces, not
    the by-design "log Tier-2, state Tier-3" split.

    Precedence, consulted only when *project_dir* is None (an explicitly-
    passed project_dir is a deliberate root that suppresses every env
    override, e.g. export/import ``--path``):
      1. ``SYNAPT_RECALL_ROOT``
      2. ``GRIPSPACE_ROOT``
      3. a marker an earlier call under 1 or 2 persisted in this gripspace
         (recall#936: a bare CLI invocation carries neither env var, but
         should still converge on the coordinate an MCP server call already
         established for this same gripspace) -- ignored, not followed, if
         its recorded target no longer names a real gripspace (a moved
         coordinator tree or a deleted gripspace must not redirect a
         worktree forever)
    Must exist: silently resolving under a mistyped root presents an empty
    history as a real answer.
    """
    if project_dir is not None:
        return None, "walk-up"
    for var in ("SYNAPT_RECALL_ROOT", "GRIPSPACE_ROOT"):
        env_val = os.environ.get(var)
        if not env_val:
            continue
        resolved = Path(env_val).expanduser().resolve()
        if not resolved.is_dir():
            raise ShownValueError(
                f"{var} points at a directory that does not exist: "
                f"{resolved}. Refusing to resolve under a mistyped root — "
                f"unset the variable or create the workspace first."
            )
        if var == "GRIPSPACE_ROOT":
            # SYNAPT_RECALL_ROOT is a deliberate, narrow escape hatch (test
            # isolation, reconstruction scratch dirs, export/import --path)
            # and must have no side effects beyond its own resolution -- it
            # is not the "bound at launch" mechanism recall#936 narrowed to,
            # and persisting a marker for it broke exactly the test pattern
            # SYNAPT_RECALL_ROOT exists for: caller cwd stays a real
            # checkout while the store itself is redirected. Only
            # GRIPSPACE_ROOT (gr spawn's uniform per-agent binding) gets
            # persisted for a later env-less call to converge on.
            _persist_shared_gripspace_root(resolved, var)
        return resolved, f"env:{var}"
    marker_root, stale_target = _read_shared_gripspace_root_marker()
    if marker_root is not None:
        return marker_root, f"marker:{marker_root}"
    if stale_target is not None:
        return None, f"walk-up (stale marker ignored: {stale_target})"
    return None, "walk-up"


def _resolve_project_root_override(project_dir: Path | None = None) -> Path | None:
    """Return the explicit env-var root override, or a previously-persisted
    shared-root marker, or None to fall through to a filesystem walk-up.

    See ``_resolve_root_and_source`` for the full precedence and rationale;
    this is the thin wrapper used by ``project_data_dir`` and
    ``channel._read_manifest_url``, which need only the path.
    """
    return _resolve_root_and_source(project_dir)[0]


def describe_root_source(project_dir: Path | None = None) -> str:
    """One-word-ish label naming what chose the resolved gripspace root:
    ``env:GRIPSPACE_ROOT``, ``env:SYNAPT_RECALL_ROOT``, ``marker:<path>``,
    or ``walk-up`` (naming an ignored stale marker when one was found).

    Disclosure-only: a reader of the existing store-resolution lines
    (channel state/log store, the startup provenance line) should be able
    to see that a marker -- rather than a live env var -- picked the
    coordinate, per the same visibility discipline as the orphaned-store
    line (recall#936, item 2, follow-on).
    """
    return _resolve_root_and_source(project_dir)[1]


def _root_around(root: Path, *, walks: bool) -> Path | None:
    """The root whose store recall uses from *root*, or None when nothing around it says so.

    *walks* as for :func:`_walk_around`.
    """
    nearest_store_root, boundary, _top = _walk_around(root, walks=walks)
    return nearest_store_root if nearest_store_root is not None else boundary


def _walk_around(root: Path, *, walks: bool) -> tuple[Path | None, Path | None, Path | None]:
    """The nearest store's root on the way up (None when not looked for or none), the root that bounds the walk, and
    the top of the checkout holding *root* (None outside one).

    *walks* is True for the folder a command runs in: recall climbs to the checkout's top, which bounds the walk and
    holds the store when no store is on the way. False for a path handed over by name: no climb and no walk; the
    top is that path itself when it holds a .git, else none, so a named path is used itself, as before the climb
    came, unless it is a linked worktree's top (its main folder is used) or lies in a gripspace (its root is used).
    """
    # Priority 1: git worktree → resolve to main worktree root, from the checkout's top, not only at it
    if walks:
        top = _git_top_holding(root)
    else:
        top = root if os.path.lexists(root / ".git") else None
    side = _git_side(top if top is not None else root)
    main_root = _main_root_of(side)
    boundary = main_root

    # Priority 2: GitGrip gripspace → resolve to gripspace root
    # If CWD (or resolved root) is inside a gripspace, prefer the
    # gripspace root so all constituent repos share one recall index.
    grip_root = _find_gripspace_root(boundary if boundary is not None else root)
    if grip_root is not None:
        boundary = grip_root

    # Priority 3: a plain checkout's top bounds the walk below, and holds the store when none is on the way. A path
    # handed over by name is its own top or has none, so it keeps its own store here, as before.
    walks_on_up = False
    if boundary is None and top is not None:
        boundary = top
        if side is not None and not (side.common.parent / ".git").is_dir():
            # A submodule, or a repository with its git folder elsewhere: a store already made on the way up, past
            # its top, is used as before, so history kept in the project around it is not left behind. Where none
            # is, recall made one beside its git folder, inside the outer project's .git for a submodule: one made
            # there is still used when that git folder names this checkout back, since nothing is moved; with
            # neither, the store goes at its own top.
            # A .git file that names somebody's main checkout, which does not name it back, is none of these.
            walks_on_up = True
            left_in_git = side.common.parent
            if side.known and _nearest_existing_store_root(left_in_git, stop_at=left_in_git) is not None:
                boundary = left_in_git

    # Priority 0c (ambient only): an already-initialized store nested
    # strictly between `root` and `boundary` (inclusive of both ends)
    # wins over the boundary -- it is the more specific, already-
    # established coordinate, and the walk-up must not skip past it to
    # an enclosing desk's root. Bounded at `boundary` on purpose: a
    # store existing further out, between the boundary and $HOME, is
    # not nested under this project and must never hijack resolution --
    # see _nearest_existing_store_root's docstring for the leaked-store
    # incident that made this bound load-bearing rather than cosmetic.
    # Skipped when project_data_dir was passed a project_dir: a deliberate
    # root is the caller's own choice, same as its env-override suppression.
    # A linked worktree BESIDE its main folder never passes the boundary going
    # up, so a walk bounded there ran on to $HOME or / and took any store it
    # met on the way: a shared projects folder, or debris at the temp folder's
    # root. A store is used because the worktree belongs to it, not because a
    # path upward reaches it; so stop at the workspace the worktree itself lies
    # in, else at the worktree's top. With nothing found, the boundary wins as before.
    # Only when the main folder is a real checkout: a worktree of a bare
    # repository has a .git FILE too, and its "main folder" is then the bare
    # repository's parent; it walks as before. A submodule, or a repository made
    # with --separate-git-dir, walks on up (Priority 3).
    stop_at = boundary if boundary is not None else root
    main_is_a_checkout = main_root is None or (main_root / ".git").is_dir()
    if walks_on_up:
        stop_at = None
    elif main_is_a_checkout and not root.is_relative_to(stop_at.resolve()):
        stop_at = _workspace_holding(root) or top or root
        if walks and main_root is not None and not root.is_relative_to(main_root.resolve()):
            _note_entries_left_above(top or root, stop_at)
    nearest_store_root = _nearest_existing_store_root(root, stop_at=stop_at) if walks else None
    return nearest_store_root, boundary, top


# The look down from a checkout's top for a store a subfolder made before recall used the top: folders this deep
# below the top, at most this many of them. A store made deeper is not named.
LOOK_DOWN_DEPTH = 2
LOOK_DOWN_FOLDERS = 2000
# The stores found below named in the session-start banner; the others are counted.
BELOW_NAMED = 2
_LOOK_DOWN_SKIP = frozenset({"node_modules", "venv", "build", "dist", "target", "__pycache__"})


def _stores_below(top: Path) -> list[Path]:
    """The stores holding history or own files in folders below *top*, at most LOOK_DOWN_DEPTH deep and LOOK_DOWN_FOLDERS looked at.

    Never enters a dot folder, a folder in _LOOK_DOWN_SKIP, or one holding its own .git (another project), and goes
    past a folder it cannot read.
    """
    found: list[Path] = []
    level = [top]
    looked = 0
    for _depth in range(LOOK_DOWN_DEPTH):
        below: list[Path] = []
        for folder in level:
            try:
                entries = sorted(os.scandir(folder), key=lambda e: e.name)
            except OSError:
                continue
            for entry in entries:
                if looked >= LOOK_DOWN_FOLDERS:
                    return found
                try:
                    if entry.name.startswith(".") or entry.name in _LOOK_DOWN_SKIP or not entry.is_dir(
                        follow_symlinks=False
                    ):
                        continue
                    child = Path(entry.path)
                    looked += 1
                    if os.path.lexists(child / ".git"):
                        continue
                    if _holds_own_files(child / ".synapt" / "recall"):
                        found.append(child / ".synapt" / "recall")
                except OSError:
                    continue
                below.append(child)
        level = below
    return found


_other_stores_said: set[tuple[str, str]] = set()
_TOPS_LOOKED_BELOW: set[str] = set()
# The same news for the session-start banners, each with the store in use it speaks of, kept even when the stderr line
# was said before in the process. One process can meet several projects, and a start shows only its own store's.
_other_store_notices: list[tuple[Path, str]] = []


def other_store_notices(used: Path) -> list[str]:
    """The notices about stores near *used*, the store in use."""
    return [notice for store, notice in _other_store_notices if store == used]


def _say_other_store(used: Path, other: Path, line: str, notice: str | None = None) -> None:
    """Print *line* on stderr, once per process for the pair of stores; keep *notice* for session start."""
    if notice is not None and (used, notice) not in _other_store_notices:
        _other_store_notices.append((used, notice))
    key = (str(used), str(other))
    if key in _other_stores_said:
        return
    _other_stores_said.add(key)
    print(line, file=sys.stderr)


def _name_other_stores(used_root: Path, boundary: Path | None, top: Path | None, *, roots_left_out: bool) -> None:
    """One line on stderr for each other store a person may take for the one in use: the store further up that a
    nearer one won over, a store a subfolder made below the checkout's top, and a store a root variable names that
    the command leaves out.

    The look down runs once per top per process, found or not, and is marked as looked at before it runs, so a
    look that fails is not paid for again: a long-running MCP server resolves on every call. A store a subfolder
    gains after that is named by the next process.
    """
    used = used_root / ".synapt" / "recall"
    if boundary is not None and boundary != used_root and _holds_own_files(boundary / ".synapt" / "recall"):
        _say_other_store(
            used, boundary / ".synapt" / "recall",
            f"recall: using the store at {used}, the nearest on the way up; another store is at "
            f"{boundary / '.synapt' / 'recall'}.",
            f"INFO: recall is using the store at {used}, the nearest on the way up. Another store is at "
            f"{boundary / '.synapt' / 'recall'}.",
        )
    if top is not None and used_root == top and str(top) not in _TOPS_LOOKED_BELOW:
        _TOPS_LOOKED_BELOW.add(str(top))
        try:
            below = _stores_below(top)
        except Exception:
            below = []
        for other in below:
            _say_other_store(
                used, other,
                f"recall: using the store at {used}; another store is at {other}, which recall uses from "
                f"{other.parent.parent} and the folders below it.",
            )
        # One banner for all of them, two named: session start cuts its whole text at a byte budget, and a banner
        # for each store below would push the journal out of it.
        if below:
            notice = f"INFO: recall is using the store at {used}." + "".join(
                f" Another store is at {other}; recall uses that one from {other.parent.parent} and the folders "
                "below it." for other in below[:BELOW_NAMED]
            )
            if len(below) > BELOW_NAMED:
                notice += f" Recall found these and {len(below) - BELOW_NAMED} more below this folder."
            if (used, notice) not in _other_store_notices:
                _other_store_notices.append((used, notice))
    if roots_left_out:
        for var in ("SYNAPT_RECALL_ROOT", "GRIPSPACE_ROOT"):
            value = os.environ.get(var)
            if not value:
                continue
            other = Path(value).expanduser().resolve() / ".synapt" / "recall"
            if other != used:
                _say_other_store(
                    used, other,
                    f"recall: {var} names the store at {other}; this command uses the store at {used}, the one "
                    "of the folder it runs in.",
                )
            break


class _WorkingFolder(type(Path())):
    """The folder a command runs in, handed down as its project by the commands that write a whole project's talk.

    project_data_dir walks from it as a save does, an older store in a subfolder included, but leaves out
    SYNAPT_RECALL_ROOT, GRIPSPACE_ROOT and the marker, as it did when these commands handed over the plain folder: a
    build in one project must not write its talk into the store a variable names for another.
    """


def working_folder() -> Path:
    """The current folder, marked so that project_data_dir finds its store as a save does, root variables left out."""
    return _WorkingFolder(Path.cwd()).resolve()


def _workspace_holding(folder: Path) -> Path | None:
    """The nearest folder at or above *folder*, short of ``$HOME``, that is a workspace where it stands.

    LOCALITY, not membership: a gr1 linked griptree counts as its own folder here, where
    ``_find_gripspace_root`` would name its parent gripspace, which is not above it and so
    could not end a walk upward from it.
    """
    home = Path.home().resolve()
    for candidate in (folder, *folder.parents):
        if candidate == home:
            return None
        if _has_workspace_grip(candidate) or (candidate / ".gitgrip").is_dir():
            return candidate
    return None


_ENTRIES_LEFT_ABOVE_LOOKED: set[str] = set()
_ENTRIES_LEFT_ABOVE_NOTED: set[str] = set()


def _note_entries_left_above(worktree: Path, stop_at: Path) -> None:
    """Say once on stderr when a store above a beside worktree holds a folder filed under its name.

    Recall once used such a store from the worktree, and what it wrote there stays. The folder is found by
    name only, so in a shared folder it can as well hold another project's worktree of the same name; the
    line says so. Only looks for the folder: reads nothing in that store and moves nothing. Looks once per
    worktree per process, found or not, and says it once per folder, so a long-running MCP server that
    resolves on every call neither walks again nor repeats it. A folder made above after the first look is
    not seen until the next process: recall no longer writes there from here.
    """
    if str(worktree) in _ENTRIES_LEFT_ABOVE_LOOKED:
        return
    _ENTRIES_LEFT_ABOVE_LOOKED.add(str(worktree))
    name = _worktree_name(worktree)
    left = _folder_filed_above(stop_at, name)
    if left is not None and str(left) not in _ENTRIES_LEFT_ABOVE_NOTED:
        _ENTRIES_LEFT_ABOVE_NOTED.add(str(left))
        import sys

        print(f"[recall] a store above this worktree, {left}, holds entries filed under this worktree's name "
              f"({name}). If recall was run here before, they are its earlier entries; recall no longer uses "
              f"that store from here. Nothing there was read or moved.", file=sys.stderr)


def _folder_filed_above(stop_at: Path, name: str) -> Path | None:
    """The nearest ``.synapt/recall/worktrees/<name>`` above *stop_at*, up to the home folder; only looks."""
    home = Path.home().resolve()
    for candidate in stop_at.parents:
        left = candidate / ".synapt" / "recall" / "worktrees" / name
        if left.is_dir():
            return left
        if candidate == home:
            return None
    return None


def store_used_from(folder: Path) -> Path:
    """The store recall uses when run in *folder* with no root set. Only looks; nothing is made or moved."""
    folder = folder.resolve()
    return (_root_around(folder, walks=True) or folder) / ".synapt" / "recall"


def capture_stop(folder: Path | None = None) -> CaptureStop | None:
    """The no-auto-capture that switches automatic capture off for *folder* (the working folder when None), or None.

    One in the folder or in any folder above it, up to the top of the git checkout holding it, holds for everything
    below it: a subfolder with a store of its own is covered by a no at the top. The one in the store in use counts
    as well, wherever that store lies (a linked worktree's main folder, a gripspace root, the project around a
    submodule). synapt.no_capture.capture_stop looks; this hands it the store in use. The SessionEnd checkpoint,
    which may not import recall, hands it the store it writes to.
    """
    start = (folder or Path.cwd()).resolve()
    return _capture_stop(
        start, lambda: project_data_dir() if folder is None else project_data_dir(_WorkingFolder(start)))


def project_data_dir(project_dir: Path | None = None) -> Path:
    """Return the root synapt recall data directory.

    ALL recall data lives under ``<root>/.synapt/recall/``:
    shared data (index, knowledge) at the root, and per-worktree data
    (transcripts, journal) under ``worktrees/<name>/``.

    Root resolution priority (env roots consulted only when *project_dir* is
    not passed — an explicitly-passed project_dir is a deliberate root that
    suppresses the env override, e.g. export/import ``--path``):
      0. ``SYNAPT_RECALL_ROOT`` — an explicit workspace root, wins. Must exist:
         silently minting under a mistyped root presents an empty history as a
         real answer.
      0b. ``GRIPSPACE_ROOT`` — the workspace root gr already computes and
         exports on every spawn. Replaces the walk-up below, which cannot reach
         a workspace from an agent worktree that is its filesystem SIBLING. Must
         exist (same refuse-never-mint rule).
      1. Git worktree → main worktree root
      2. GitGrip gripspace → gripspace root (all constituent repos share
         one index; each sub-repo gets its own ``worktrees/<name>/`` subdir)
      3. The top of the plain checkout holding the folder, short of $HOME
         (a submodule is a checkout of its own). Only with no *project_dir*,
         or a :func:`working_folder`: a *project_dir* handed over as a plain
         path is not climbed from, so a named subfolder keeps its own store,
         or gets one there, as before.
      4. CWD as fallback — EXCEPT $HOME, which is never a store root (a store
         above every project is structurally wrong): a named error, not a mint.
    With no *project_dir*, or a :func:`working_folder`, a store already made
    on the way up to that root wins over it; a working folder still leaves
    the env roots out. Another store found near the one used is named in one
    line on stderr (see :func:`_name_other_stores`).

    Auto-migrates from two legacy locations (under the explicit override
    too — an overridden root may be a pre-rename workspace):
      1. ``.synapse/recall/``  → ``.synapt/recall/``
      2. ``.synapse-recall/``  → ``.synapt/recall/``
    """
    # Priority 0/0b (SYNAPT_RECALL_ROOT then GRIPSPACE_ROOT): shared with
    # channel._read_manifest_url via _resolve_project_root_override so the
    # override is honored identically by the local/state store and the
    # global/log store — see that function's docstring for why.
    env_resolved = _resolve_project_root_override(project_dir)

    if env_resolved is not None:
        # No early return: the override selects the ROOT and then flows
        # through the same legacy-migration tail as an inferred root. An
        # override pointed at a pre-rename workspace would otherwise resolve
        # to a .synapt path that does not exist while the real history sits
        # in .synapse — an empty store presenting as an empty history.
        root = env_resolved
    else:
        root = (project_dir or Path.cwd()).resolve()
        walks = project_dir is None or isinstance(project_dir, _WorkingFolder)

        nearest_store_root, boundary, top = _walk_around(root, walks=walks)
        around = nearest_store_root if nearest_store_root is not None else boundary
        if walks:
            _name_other_stores(around or root, boundary, top, roots_left_out=project_dir is not None)
        if around is not None:
            root = around
        elif project_dir is None and root == Path.home().resolve():
            # AMBIENT inference (no project_dir passed) that falls all the way to
            # $HOME — a store sitting above every project on the machine — is
            # structurally wrong (store-resolution contract invariant 2), and a
            # silent mint there presents an empty history as a real answer
            # (invariant 4). Refuse with a named error. Scoped to the None-branch
            # on purpose: an explicitly-passed project_dir is a deliberate root
            # (export/import --path) and the caller owns that choice, just as it
            # suppresses the env override above.
            raise ShownValueError(
                "recall could not resolve a workspace root and refuses to mint a "
                f"store at $HOME ({root}). Set GRIPSPACE_ROOT (gr exports it on "
                "spawn) or SYNAPT_RECALL_ROOT, or run from inside the workspace."
            )

    return store_at_root(root)


def store_at_root(root: Path) -> Path:
    """The store inside *root* itself, for a root that is already worked out.

    Never walks up, so a plain folder inside a workspace or a checkout keeps its own store. Moves a store from its
    two older places when the new one does not exist.
    """
    new_dir = root / ".synapt" / "recall"

    # Guarded before the legacy-migration tail below, which renames real
    # directories on disk. A consumer may install a policy that refuses a
    # resolved data root; with none installed this is a no-op.
    _guard_data_root("project_data_dir", new_dir)
    require_store_stays_inside(root)

    if not new_dir.exists():
        _repair_stopped_import(new_dir)
    elif not (new_dir / "index").exists():
        _repair_missing_index(new_dir)

    if not new_dir.exists():
        # Tier 1: .synapse/recall/ (intermediate rename era)
        mid_dir = root / ".synapse" / "recall"
        if mid_dir.is_dir():
            new_dir.parent.mkdir(parents=True, exist_ok=True)
            mid_dir.rename(new_dir)
            # Clean up empty .synapse/ parent if nothing else is inside
            synapse_parent = root / ".synapse"
            if synapse_parent.is_dir() and not any(synapse_parent.iterdir()):
                synapse_parent.rmdir()
        else:
            # Tier 2: .synapse-recall/ (legacy flat location)
            old_dir = root / ".synapse-recall"
            if old_dir.is_dir():
                new_dir.parent.mkdir(parents=True, exist_ok=True)
                old_dir.rename(new_dir)

    return new_dir


def project_worktree_dir(project_dir: Path | None = None) -> Path:
    """Return the per-worktree data directory inside the shared ``.synapt/``.

    Lives at ``<main>/.synapt/recall/worktrees/<worktree-name>/``.
    Each worktree gets its own subdirectory for transcripts and journal.

    **Auto-migrates** from the legacy flat layout on first access:
    moves ``transcripts/`` and ``journal.jsonl`` from the data root into
    ``worktrees/<main-name>/`` for the main worktree.
    """
    wt_name = _worktree_name(project_dir)
    data_dir = project_data_dir(project_dir)
    wt_dir = data_dir / "worktrees" / wt_name

    # Auto-migrate legacy flat layout → worktrees/<name>/
    # Only applies to the main worktree (linked worktrees never had flat data).
    # Race-safe: if two processes migrate concurrently, the loser's rename()
    # raises FileNotFoundError (source already moved) — we catch and continue.
    if not wt_dir.exists():
        legacy_transcripts = data_dir / "transcripts"
        legacy_journal = data_dir / "journal.jsonl"
        has_legacy = legacy_transcripts.is_dir() or legacy_journal.exists()

        if has_legacy:
            wt_dir.mkdir(parents=True, exist_ok=True)
            try:
                if legacy_transcripts.is_dir() and not legacy_transcripts.is_symlink():
                    legacy_transcripts.rename(wt_dir / "transcripts")
                    legacy_transcripts.symlink_to(wt_dir / "transcripts")
            except (FileNotFoundError, FileExistsError, OSError):
                pass  # Another process already migrated or symlinked
            try:
                if legacy_journal.exists() and not legacy_journal.is_symlink():
                    legacy_journal.rename(wt_dir / "journal.jsonl")
            except (FileNotFoundError, FileExistsError, OSError):
                pass  # Another process already migrated

    return wt_dir


def project_index_dir(project_dir: Path | None = None) -> Path:
    """Return the shared index directory.

    Index, clusters, and knowledge are shared across all worktrees.
    Lives at ``<main>/.synapt/recall/index/``.
    """
    return project_data_dir(project_dir) / "index"


def project_archive_dir(project_dir: Path | None = None) -> Path:
    """Return the per-worktree transcript archive directory.

    Lives at ``<main>/.synapt/recall/worktrees/<name>/transcripts/``.
    """
    return project_worktree_dir(project_dir) / "transcripts"


def claude_projects_roots(relative_to: Path | None = None) -> list[Path]:
    """Where Claude Code keeps per-project transcripts, the configured root first.

    Claude Code writes under ``$CLAUDE_CONFIG_DIR/projects`` when that variable is
    set and under ``~/.claude/projects`` otherwise. Both are read: a session run
    under a configured directory and an earlier one run without it belong to the
    same project, and reading only the default root left every configured-root
    session invisible to resume and build. Listed once each, by resolved path.

    The variable may name several directories separated by commas, read in the
    order given, and ``~/.config/claude`` is read too when it holds a
    ``projects`` directory, before ``~/.claude``: the roots other transcript
    readers (ccusage) look in, so a session under any of them is not invisible.

    After ``~/.claude``, each ``~/.claude-accounts/<account>/projects`` directory
    is read too, sorted by path, so a session kept under a per-account directory
    is found without ``--source``. Callers differ: ``_claude_memory_dir`` and
    ``project_transcript_dir`` take the first root that holds what they look for,
    so an earlier root still wins there; ``project_transcript_dirs`` (what
    ``recall build`` reads), ``project_transcript_dirs_any_root`` and the CLI's
    directory list collect every root, so a project kept under both ``~/.claude``
    and an account now reads the transcripts from both. A gripspace's ``memory/``
    that exists only under an account is now admitted and indexed as its Claude
    Code memory.

    A listed directory that is not absolute (after ``~`` expands) is relative to
    the directory Claude Code ran in, which for a project's transcripts is the
    project itself (measured: ``CLAUDE_CONFIG_DIR=relcfg claude -p`` wrote
    ``./relcfg/projects/<slug>/``). So it resolves against *relative_to* when a
    caller reading one project passes it, and is skipped otherwise: a walker over
    every project has no single directory it could be relative to.
    """
    roots: list[Path] = []
    for configured in os.environ.get("CLAUDE_CONFIG_DIR", "").split(","):
        configured = configured.strip()
        if not configured:
            continue
        listed = Path(configured).expanduser()
        if not listed.is_absolute():
            if relative_to is None:
                continue
            listed = Path(relative_to).resolve() / listed
        roots.append(listed / "projects")
    xdg_style = Path.home() / ".config" / "claude" / "projects"
    if xdg_style.is_dir():
        roots.append(xdg_style)
    roots.append(Path.home() / ".claude" / "projects")
    accounts = Path.home() / ".claude-accounts"
    roots.extend(sorted(p for p in accounts.glob("*/projects") if p.is_dir()))
    unique: list[Path] = []
    seen: set[Path] = set()
    for root in roots:
        key = root.resolve()
        if key not in seen:
            seen.add(key)
            unique.append(root)
    return unique


def project_transcript_dirs_any_root(
    project_dir: Path | None = None, left_out: dict[Path, str] | None = None,
) -> list[Path]:
    """Every Claude Code transcript directory for one project, across the roots of
    ``claude_projects_roots``, configured root first. Only directories holding a
    transcript are returned."""
    return [d for d in claude_project_folders(project_dir, left_out) if d.is_dir() and any(d.glob("*.jsonl"))]


def project_transcript_dir(project_dir: Path | None = None) -> Path | None:
    """Return the Claude Code transcript directory for a project.

    The configured root (``$CLAUDE_CONFIG_DIR``) wins when it holds transcripts,
    because that is where the running session writes. Returns None if no root
    has a directory with transcripts.
    """
    found = project_transcript_dirs_any_root(project_dir)
    return found[0] if found else None


def chat_folders_left_out(project_dir: Path | None = None) -> list[str]:
    """One line for each chat folder of this project that is not read because another directory's sessions are in it.

    For a build the person runs. A session start does not say it again each time.
    """
    left_out: dict[Path, str] = {}
    taken = project_transcript_dirs(project_dir, left_out)
    return [
        f"Not read: {_shown(folder)}. It holds chats started in {_shown(Path(elsewhere))}, outside this project, "
        "and recall cannot tell whose memory it is."
        for folder, elsewhere in left_out.items() if folder not in taken
    ]


def project_transcript_dirs(
    project_dir: Path | None = None, left_out: dict[Path, str] | None = None,
) -> list[Path]:
    """Return all Claude Code transcript directories for a project.

    When working in a git worktree, Claude Code creates transcripts under
    a slug derived from the *worktree* path.  This function returns transcript
    directories for both the main worktree and the current worktree (if
    different), so that ``recall build`` archives sessions from all worktrees.

    In a gripspace, also discovers transcripts from:
    - direct child repos (directories with ``.git``)
    - linked worktrees under ``.worktrees/*`` (also directories with ``.git``)
    - declared griptrees from ``.gitgrip/griptrees.json`` even when they live
      outside the gripspace root directory, if the griptree itself points back
      at this root

    The files of a project may name another project's directory, or link to it. That alone brings none of its
    sessions here: with links followed, a directory lies in the gripspace or proves that it belongs to it.
    """
    actual_dir = (project_dir or Path.cwd()).resolve()
    dirs: list[Path] = []
    seen: set[Path] = set()

    def _maybe_add_transcript_dir(path: Path, named_by: Path | None = None) -> None:
        if path.resolve() in seen:
            return
        if named_by is not None and not _lies_in(path, named_by):
            return
        seen.add(path.resolve())
        # Two projects can share a folder: it is added once.
        dirs.extend(d for d in project_transcript_dirs_any_root(path, left_out) if d not in dirs)

    # Always include the actual CWD's transcript dir
    _maybe_add_transcript_dir(actual_dir)

    # If in a linked worktree, also include the main worktree's transcript dir
    main_root = _git_main_worktree_root(actual_dir)
    if main_root is not None:
        _maybe_add_transcript_dir(main_root)

    # If in a gripspace, discover transcripts from all constituent repos
    # plus linked worktrees under .worktrees/* and declared griptrees from
    # .gitgrip/griptrees.json. Active agent sessions often run from sibling
    # griptrees like synapt-global rather than from direct child repos.
    grip_root = _find_gripspace_root(actual_dir)
    if grip_root is not None:
        griptrees_json = grip_root / ".gitgrip" / "griptrees.json"
        if griptrees_json.is_file():
            try:
                data = json.loads(griptrees_json.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                data = {}
            for meta in data.get("griptrees", {}).values():
                path_str = meta.get("path")
                if isinstance(path_str, str) and path_str:
                    tree = Path(path_str)
                    own = _marker_target_is_own_child(grip_root, tree, require_live=False)
                    _maybe_add_transcript_dir(tree, None if own else grip_root)
        try:
            children = sorted(grip_root.iterdir())
        except OSError:
            children = []
        for child in children:
            if child.is_dir() and (child / ".git").exists():
                _maybe_add_transcript_dir(child, grip_root)
            elif child.is_dir() and child.name == ".worktrees":
                try:
                    worktrees = sorted(child.iterdir())
                except OSError:
                    worktrees = []
                for wt in worktrees:
                    if wt.is_dir() and (wt / ".git").exists():
                        _maybe_add_transcript_dir(wt, grip_root)

    return dirs


def all_worktree_archive_dirs(project_dir: Path | None = None) -> list[Path]:
    """Return archive directories from all worktrees.

    Since all worktree data lives under ``<main>/.synapt/recall/worktrees/``,
    this simply globs for ``worktrees/*/transcripts/`` directories that
    contain archived transcripts.  No ``git worktree list`` needed.
    """
    data_dir = project_data_dir(project_dir)
    worktrees_root = data_dir / "worktrees"
    if not worktrees_root.is_dir():
        return []

    dirs: list[Path] = []
    for wt_dir in sorted(worktrees_root.iterdir()):
        archive = wt_dir / "transcripts"
        if archive.is_dir() and any(archive.glob("*.jsonl")):
            dirs.append(archive)
    return dirs


# ---------------------------------------------------------------------------
# Journal → chunk converter
# ---------------------------------------------------------------------------


def _journal_entry_to_chunk(entry, scrub_text) -> TranscriptChunk:
    """Convert a single JournalEntry to a TranscriptChunk."""
    user_text = f"Session focus: {entry.focus}" if entry.focus else ""

    parts: list[str] = []
    if entry.done:
        parts.append("Done: " + " - ".join(entry.done))
    if entry.decisions:
        parts.append("Decisions: " + " - ".join(entry.decisions))
    if entry.next_steps:
        parts.append("Next steps: " + " - ".join(entry.next_steps))
    if entry.branch:
        parts.append(f"Branch: {entry.branch}")
    assistant_text = "\n".join(parts)

    # Scrub secrets from journal content (matches transcript parser behavior)
    try:
        user_text = scrub_text(user_text)
        assistant_text = scrub_text(assistant_text)
    except Exception:
        pass  # Use unscrubbed text rather than losing the entry

    # Stable content-based ID: hash of session_id + timestamp
    session_short = _short_sid(entry.session_id) if entry.session_id else entry.timestamp[:10]
    ts_hash = hashlib.sha256(
        f"{entry.session_id}:{entry.timestamp}".encode()
    ).hexdigest()[:8]
    chunk_id = f"{session_short}:journal:{ts_hash}"
    session_id = entry.session_id or f"journal-{entry.timestamp}"

    return TranscriptChunk(
        id=chunk_id,
        session_id=session_id,
        timestamp=entry.timestamp,
        turn_index=-1,
        user_text=user_text,
        assistant_text=assistant_text,
        files_touched=[scrub_text(f) for f in entry.files_modified],
        # Journal entries are session-bound display metadata. The journal
        # schema does not carry source-authored stable agent identity, so the
        # ambient runtime must not turn them into session-routing evidence.
        agent_id=None,
    )


def parse_journal_entries(journal_path: Path) -> list[TranscriptChunk]:
    """Convert journal entries into searchable TranscriptChunks.

    Each JournalEntry becomes one chunk with turn_index=-1 as a sentinel
    to distinguish journal chunks from regular transcript turns.

    When multiple entries share a session_id, non-auto entries (manual or
    enriched) take priority over auto-stubs. This supports the append-only
    pattern where enriched entries are appended rather than replacing stubs.

    Args:
        journal_path: Path to journal.jsonl file.

    Returns:
        List of TranscriptChunks, one per selected journal entry.
    """
    from synapt.recall.journal import _read_all_entries
    from synapt.recall.scrub import scrub_text

    if not journal_path.exists():
        return []

    # Phase 1: Read all entries, grouped by session_id. The journal's own
    # reader passes over a damaged line, so one cannot stop the build.
    entries_by_session: dict[str, list] = {}
    for entry in _read_all_entries(journal_path):
        if not entry.has_content():
            continue
        key = entry.session_id or entry.timestamp
        entries_by_session.setdefault(key, []).append(entry)

    # Phase 2: For each session, drop auto-stubs if a better entry exists
    selected = []
    for _sid, entries in entries_by_session.items():
        non_auto = [e for e in entries if not e.auto]
        if non_auto:
            selected.extend(non_auto)
        else:
            # Only auto-stubs; keep the most recent one
            selected.append(max(entries, key=lambda e: e.timestamp))

    # Phase 3: Convert selected entries to TranscriptChunks
    return [_journal_entry_to_chunk(entry, scrub_text) for entry in selected]


# ---------------------------------------------------------------------------
# Multi-file index builder
# ---------------------------------------------------------------------------

#: One pathological transcript must not be able to hold a store's only index
#: build indefinitely -- a 3.5 GB transcript in one project directory froze a
#: store's index for 20+ minutes with no visible cause. Measured throughput
#: is linear, ~10 MB/s (synapt.dev, 2026-09-02) -- the cost of parsing a file
#: this size is bounded, not runaway -- but a real, currently-active,
#: NON-pathological session was independently found at 1.41 GB, so the
#: ceiling must sit clearly above legitimate large sessions, not just above
#: "normal-looking" ones. 2 GiB is ~30% above that observed legitimate file
#: and ~40% below the flagged 3.5 GB pathological one -- a judgment call from
#: two data points, which is exactly why it is env-overridable.
DEFAULT_MAX_TRANSCRIPT_FILE_BYTES = 2 * 1024 * 1024 * 1024

#: A single JSONL LINE well over this is what a whole-file ceiling cannot
#: see coming: the file can sit well under DEFAULT_MAX_TRANSCRIPT_FILE_BYTES
#: while one line inside it is huge. Measured (synapt.dev, 2026-09-02): a
#: single 400-600 MB line drives peak RSS to ~3.5-3.7x the LINE's own size
#: (json.loads + scrub_text's 16 regex passes each transiently copy the
#: string) -- far worse than normal content's ~0.44x. No real "legitimate
#: giant single line" calibration point exists the way the 1.41 GB whole-file
#: one did, so this is reasoned from the multiplier instead: even at the
#: worst observed ~3.7x, 50 MB cannot push one line's RSS impact past
#: ~185 MB, while sitting far above any ordinary turn's content.
DEFAULT_MAX_LINE_BYTES = 50 * 1024 * 1024


def _int_env_override(var_name: str, default: int) -> tuple[int, str | None]:
    """Read an integer env override; never silently swallow a malformed one.

    Returns (value, warning). A missing or empty var is not a malformed
    override -- warning is None. A present-but-unparseable value falls back
    to *default* AND returns a warning naming the bad string, so the caller
    can surface it (build_index prints it and adds it to config_warnings)
    rather than the override vanishing with no trace.
    """
    override = os.environ.get(var_name)
    if not override:
        return default, None
    try:
        return int(override), None
    except ValueError:
        return default, (
            f"{var_name}={override!r} is not a valid integer; using default {default}"
        )


def _max_transcript_file_bytes() -> tuple[int, str | None]:
    return _int_env_override(
        "SYNAPT_MAX_TRANSCRIPT_FILE_BYTES", DEFAULT_MAX_TRANSCRIPT_FILE_BYTES
    )


def _max_line_bytes() -> tuple[int, str | None]:
    return _int_env_override(
        "SYNAPT_MAX_TRANSCRIPT_LINE_BYTES", DEFAULT_MAX_LINE_BYTES
    )


def build_index(
    source_dir: Path,
    use_embeddings: bool = False,
    cache_dir: Path | None = None,
    incremental_manifest: dict | None = None,
    db: RecallDB | None = None,
    subchunk_min_text: int | None = None,
    max_file_bytes: int | None = None,
    max_line_bytes: int | None = None,
) -> TranscriptIndex:
    """Build a TranscriptIndex from a directory of .jsonl transcript files.

    Args:
        source_dir: Directory containing .jsonl transcript files.
        use_embeddings: Whether to compute embeddings.
        cache_dir: Directory for caching embeddings.
        incremental_manifest: If provided, skip files already indexed
                             (by checking source_files in manifest).
        max_file_bytes: Per-file size ceiling. A file over this is skipped,
                       not parsed, so one pathological transcript cannot hold
                       up the rest of the build. Defaults to
                       SYNAPT_MAX_TRANSCRIPT_FILE_BYTES, or
                       DEFAULT_MAX_TRANSCRIPT_FILE_BYTES when unset.
        max_line_bytes: Per-line size ceiling within a file that IS parsed.
                       See parse_transcript's docstring for why a whole-file
                       ceiling alone does not cover this case. Defaults to
                       SYNAPT_MAX_TRANSCRIPT_LINE_BYTES, or
                       DEFAULT_MAX_LINE_BYTES when unset.

    Returns:
        TranscriptIndex over all parsed chunks. Carries four attributes,
        always present (empty when nothing was skipped/warned) so a caller
        can rely on them without a hasattr check:
        - `.skipped_oversize`: {"name", "dir", "size"} dicts, one per file
          skipped for size.
        - `.config_warnings`: one string per malformed env override this
          call encountered (falls back to the safe default; a bad override
          is visible, never a silent no-op).
        - `.skipped_lines`: {"session_id", "byte_offset", "size"} dicts, one
          per line skipped for size (see max_line_bytes above). Unlike
          skipped_oversize, a line skip does not mean the file was skipped --
          the file's other lines still parsed and are reflected in the
          returned chunks.
        - `.failed_files`: {"name", "dir"} dicts, one per file whose reading
          failed. The next build must read them again.
    """
    config_warnings: list[str] = []
    if max_file_bytes is not None:
        ceiling = max_file_bytes
    else:
        ceiling, warning = _max_transcript_file_bytes()
        if warning:
            config_warnings.append(warning)
            print(f"[synapt] {warning}")
    if max_line_bytes is not None:
        line_ceiling = max_line_bytes
    else:
        line_ceiling, warning = _max_line_bytes()
        if warning:
            config_warnings.append(warning)
            print(f"[synapt] {warning}")

    jsonl_files = sorted(source_dir.glob("*.jsonl"))
    if not jsonl_files:
        print(f"[synapt] No .jsonl files found in {source_dir}")
        empty = TranscriptIndex([])
        empty.skipped_oversize = []
        empty.config_warnings = config_warnings
        empty.skipped_lines = []
        empty.failed_files = []
        return empty

    forced_subchunk = os.environ.get("SYNAPT_FORCE_SUBCHUNK_MIN_TEXT")
    if subchunk_min_text is None and forced_subchunk:
        try:
            subchunk_min_text = int(forced_subchunk)
        except ValueError:
            pass

    # Filter for incremental builds — skip files whose mtime AND size match
    # Keyed on (source dir, name), never the basename alone: `source_files` is
    # ONE flat list spanning every build source, so two worktrees archiving the
    # same session name yield two entries. Under a basename key the second
    # overwrites the first, and the loser's stamp can never match its own file —
    # so it re-parses on every incremental build, forever, with no error.
    #
    # The key uses the source dir's BASENAME, which is unique only because the
    # build sources are siblings under one root. A future multi-root source
    # list can collide here the same way basenames collide today, and would
    # need the fuller path. Impossible by topology now; stated so that whoever
    # adds the second root meets this instead of rediscovering it.
    already_indexed: dict[tuple[str, str], tuple[float, int]] = {}
    # Manifests written before entries carried "dir" keep the old flat key.
    # They cannot distinguish colliding basenames — that is the defect — but a
    # legacy manifest is better than forcing one full rebuild on upgrade, and
    # the next build rewrites the manifest in the scoped form.
    legacy_indexed: dict[str, tuple[float, int]] = {}
    if incremental_manifest:
        for src in incremental_manifest.get("source_files", []):
            stamp = (src.get("mtime", 0), src.get("size", 0))
            src_dir = src.get("dir")
            if src_dir is None:
                legacy_indexed[src["name"]] = stamp
            else:
                already_indexed[(src_dir, src["name"])] = stamp

    from synapt.recall.codex import is_codex_transcript, parse_codex_transcript

    all_chunks: list[TranscriptChunk] = []
    seen_uuids: set[str] = set()
    skipped = 0
    parsed_files: list[Path] = []  # Track which files were actually parsed
    skipped_oversize: list[dict] = []
    skipped_lines: list[dict] = []
    failed_files: list[dict] = []

    for filepath in jsonl_files:
        stamp = already_indexed.get((filepath.parent.name, filepath.name))
        if stamp is None:
            stamp = legacy_indexed.get(filepath.name)
        if stamp is not None:
            stored_mtime, stored_size = stamp
            stat = filepath.stat()
            if stat.st_mtime == stored_mtime and stat.st_size == stored_size:
                skipped += 1
                continue
        else:
            stat = filepath.stat()
        # An oversize file is NEVER recorded into `already_indexed`'s source --
        # that list is built by the caller (cli.py) unconditionally globbing
        # the archive, deliberately excluding whatever this call reports here
        # (see skipped_oversize). So this check re-runs, cheaply (one stat,
        # already paid above), on every build: the file is re-reported every
        # time rather than silently absorbed into "already indexed" forever,
        # which would look identical to a file that WAS successfully parsed.
        if stat.st_size > ceiling:
            skipped_oversize.append({
                "name": filepath.name,
                "dir": filepath.parent.name,
                "size": stat.st_size,
            })
            print(
                f"  {filepath.name}: SKIPPED (oversize, {stat.st_size:,} bytes > "
                f"ceiling {ceiling:,} bytes; override with "
                f"SYNAPT_MAX_TRANSCRIPT_FILE_BYTES)"
            )
            continue
        try:
            if is_codex_transcript(filepath):
                chunks = parse_codex_transcript(filepath, seen_uuids=seen_uuids)
            else:
                chunks = parse_transcript(filepath, seen_uuids=seen_uuids,
                                          subchunk_min_text=subchunk_min_text,
                                          max_line_bytes=line_ceiling,
                                          skipped_lines=skipped_lines)
            all_chunks.extend(chunks)
            parsed_files.append(filepath)
            print(f"  {filepath.name}: {len(chunks)} turns")
        except Exception as e:
            print(f"  {filepath.name}: ERROR - {sqlite_error_text(e)}")
            failed_files.append({"name": filepath.name, "dir": filepath.parent.name})

    if skipped:
        print(f"[synapt] Skipped {skipped} already-indexed files")
    if skipped_oversize:
        print(f"[synapt] Skipped {len(skipped_oversize)} oversize file(s) "
              f"(not indexed, not searchable)")
    if skipped_lines:
        total_skipped_line_bytes = sum(s["size"] for s in skipped_lines)
        print(f"[synapt] Skipped {len(skipped_lines)} oversize line(s) within "
              f"otherwise-parsed files, {total_skipped_line_bytes:,} bytes "
              f"(not indexed, not searchable)")
    print(f"[synapt] Total: {len(all_chunks)} chunks from {len(jsonl_files) - skipped} files")

    # Auto-detect content profile and re-parse if sub-chunking should differ.
    # Personal content needs full turns (subchunk=0); code benefits from splitting.
    # Only re-parses when caller didn't explicitly set subchunk_min_text.
    if subchunk_min_text is None and all_chunks:
        from synapt.recall.content_profile import (
            adaptive_params,
            detect_content_profile,
            forced_content_profile,
        )
        profile = forced_content_profile(total_chunks=len(all_chunks)) or detect_content_profile(all_chunks)
        profile_threshold = adaptive_params(profile).subchunk_min_text
        default_threshold = int(os.environ.get("SYNAPT_SUBCHUNK_MIN_TEXT", "1200"))
        if profile_threshold != default_threshold:
            has_subchunks = any(c.user_text.startswith("(context:") for c in all_chunks)
            if has_subchunks and profile_threshold == 0:
                # Personal content was sub-chunked — re-parse without splitting
                logger.info("Content profile %s: re-parsing without sub-chunking",
                            profile.content_type)
                all_chunks = []
                seen_uuids_reparse: set[str] = set()
                for filepath in parsed_files:
                    try:
                        if is_codex_transcript(filepath):
                            chunks = parse_codex_transcript(filepath, seen_uuids=seen_uuids_reparse)
                        else:
                            chunks = parse_transcript(filepath, seen_uuids=seen_uuids_reparse,
                                                      subchunk_min_text=0,
                                                      max_line_bytes=line_ceiling)
                        all_chunks.extend(chunks)
                    except Exception as e:
                        print(f"  {filepath.name}: ERROR - {sqlite_error_text(e)}")
                        failed_files.append({"name": filepath.name, "dir": filepath.parent.name})
                print(f"[synapt] Re-parsed: {len(all_chunks)} chunks (sub-chunking disabled)")

    settle_turn_names(all_chunks, {})  # the full build settles them again, against the store
    result = TranscriptIndex(all_chunks, use_embeddings=use_embeddings, cache_dir=cache_dir, db=db)
    result.skipped_oversize = skipped_oversize
    result.config_warnings = config_warnings
    result.skipped_lines = skipped_lines
    result.failed_files = failed_files
    return result

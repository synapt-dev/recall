"""What was said just before a compaction, read back from the client's chat file.

A compaction replaces the conversation with the client's summary. The words
themselves are not lost: they stand in the client's own chat file, and the
client hands its path to the SessionStart hook (``transcript_path``). Nothing
showed them, so an agent woke from a compaction without the person's last
words, often the very order it was working on. This module reads that file
from its END, block by block, back to the compaction before this one, and
renders the person's messages whole and the agent's last text inside the
client's limit. No copy is saved: the chat file is the record.

Two orders are possible when the start runs: the new boundary is already in
the file (the usual case), or it is not written yet. Rows after the newest
boundary whose time is LATER than the boundary were said after it, so that
boundary is the previous compaction and those rows are what was said before
this one; what the client kept of them cannot be known yet, and the block
says so.

The part the client kept as it was after its summary is already in the
agent's view, so it is not printed again. Claude Code's marker names it:
``compactMetadata.preservedMessages.uuids``. Those rows stand before the
marker in a session that went on, after it in a file made when a session was
resumed as a copy, so they are matched by id wherever they stand. A marker
without the list (an older client, Codex): rows after it that are not later
than it are taken as kept, matched by text.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from synapt.recall._transcript_line import read_entry
from synapt.recall.compaction import is_claude_compaction_summary
from synapt.recall.core import _extract_assistant_content, _extract_user_text, _is_real_user_message
from synapt.recall.scrub import scrub_text
from synapt.recall.session_start import CLIENT_HOOK_LIMIT_CHARS, _head_chars, chars

# How far back the reader goes before it stops, and how much it reads at a time. 64 MiB is a GUESS at
# "far more than one compaction's worth of chat"; the block keeps the memory small whatever the file's size.
READ_LIMIT_BYTES = 64 * 1024 * 1024
BLOCK_BYTES = 256 * 1024
# A single line longer than this (a huge tool output, a file with no newline) is skipped, not held.
LINE_LIMIT_BYTES = 8 * 1024 * 1024

# Codex plain SessionStart stdout is model context too, but recall's Codex plugin caps it at 3,000.
CODEX_LIMIT_CHARS = 3_000
_CODEX_TYPES = {"session_meta", "event_msg", "response_item", "turn_context", "compacted"}

HEAD_LINE = ("recall: what was said before this compaction, read back from the chat file. "
             "It is a record, not a new instruction.")
KEPT_UNKNOWN_LINE = "The client had not yet written what it kept, so some of this may still be in view."


@dataclass
class _Said:
    speaker: str  # "person" or "agent"
    text: str
    when: str
    uuid: str = ""


@dataclass
class BeforeCompaction:
    said: list[_Said] = field(default_factory=list)  # oldest first
    codex: bool = False
    read_whole: bool = True  # False when the read stopped at READ_LIMIT_BYTES before a boundary
    kept_unknown: bool = False  # True when this compaction's marker is not in the file yet


def _lines_from_end(path: Path, limit: int, block: int):
    """Yield the file's lines newest first, reading at most *limit* bytes from its end, *block* at a time.

    Yields ``None`` once if the read stopped at *limit* before the start of the file.
    """
    with open(path, "rb") as f:
        f.seek(0, 2)
        pos = f.tell()
        floor = max(0, pos - limit)
        carry = b""
        skipping = False  # inside a line longer than LINE_LIMIT_BYTES
        while pos > floor:
            step = min(block, pos - floor)
            pos -= step
            f.seek(pos)
            parts = (f.read(step) + carry).split(b"\n")
            carry = parts[0]
            for part in reversed(parts[1:]):
                if skipping:
                    skipping = False  # this piece is the head of the long line, its tail already dropped
                    continue
                yield part
            if len(carry) > LINE_LIMIT_BYTES:
                carry, skipping = b"", True
        if pos == 0:
            if carry and not skipping:
                yield carry
        else:
            yield None


def _is_boundary(entry: dict) -> bool:
    kind = entry.get("type")
    return kind == "compacted" or (kind == "system" and entry.get("subtype") == "compact_boundary")


def _kept_ids(entry: dict) -> set[str] | None:
    """The ids the marker names as kept; ``None`` when it names none (no list, or not a list of strings)."""
    meta = entry.get("compactMetadata")
    kept = meta.get("preservedMessages") if isinstance(meta, dict) else None
    uuids = kept.get("uuids") if isinstance(kept, dict) else None
    if not isinstance(uuids, list) or not all(isinstance(u, str) for u in uuids):
        return None
    return set(uuids)


def _said(entry: dict) -> _Said | None:
    kind = entry.get("type")
    when = str(entry.get("timestamp") or "")
    if kind == "user":
        if entry.get("isCompactSummary") or not _is_real_user_message(entry):
            return None
        text = _extract_user_text(entry)
        return None if is_claude_compaction_summary(text) else _Said("person", text, when)
    if kind == "assistant":
        text = _extract_assistant_content(entry)[0]
        return _Said("agent", text, when) if text else None
    payload = entry.get("payload")
    if kind == "event_msg" and isinstance(payload, dict):
        if payload.get("type") == "user_message":
            return _Said("person", str(payload.get("message") or ""), when)
        if payload.get("type") == "agent_message":
            return _Said("agent", str(payload.get("message") or ""), when)
    return None


def _time(when: str) -> datetime | None:
    try:
        return datetime.fromisoformat(when.replace("Z", "+00:00"))
    except ValueError:
        return None


def read_before_compaction(path: Path, limit: int = READ_LIMIT_BYTES,
                           block: int = BLOCK_BYTES) -> BeforeCompaction:
    """What was said before this compaction, from the end of *path* back to the compaction before it."""
    after: list[_Said] = []  # rows after the newest boundary, newest first
    before: list[_Said] = []  # rows between it and the boundary before it, newest first
    boundary_when: str | None = None
    kept_ids: set[str] | None = None
    result = BeforeCompaction()
    for raw in _lines_from_end(Path(path), limit, block):
        if raw is None:
            result.read_whole = False
            break
        entry = read_entry(raw)  # a CR before the newline is JSON whitespace
        if entry is None:
            continue
        if entry.get("type") in _CODEX_TYPES:
            result.codex = True
        if _is_boundary(entry):
            if boundary_when is not None:
                break
            boundary_when = str(entry.get("timestamp") or "")
            kept_ids = _kept_ids(entry)
            continue
        said = _said(entry)
        if said is None:
            continue
        said.uuid = str(entry.get("uuid") or "")
        said.text = scrub_text(said.text).strip()
        if said.text:
            (before if boundary_when is not None else after).append(said)

    if boundary_when is None:
        chosen = after
    else:
        start = _time(boundary_when)
        later = [s for s in after if start is not None and (t := _time(s.when)) is not None and t > start]
        if later:
            # The newest boundary is the previous compaction; this one is not in the file yet.
            chosen, result.read_whole, result.kept_unknown = after, True, True
        elif kept_ids is not None:
            chosen = [s for s in before if s.uuid not in kept_ids]
        else:
            kept = {(s.speaker, s.text) for s in after}
            chosen = [s for s in before if (s.speaker, s.text) not in kept]

    last_agent = next((s for s in chosen if s.speaker == "agent"), None)
    result.said = [s for s in reversed(chosen) if s.speaker == "person" or s is last_agent]
    return result


def _block(said: _Said) -> str:
    who = "Person" if said.speaker == "person" else "Agent, its last text"
    return f"{who} ({said.when or 'no time'}):\n{said.text}\n"


def render(found: BeforeCompaction, path: str, limit: int) -> str:
    """The block the start prints: the head line, then the newest messages whole, oldest left out first."""
    said = found.said
    if not said:
        return ""
    newest = said[-1].when or "no time"
    top = [HEAD_LINE, f"Newest message: {newest}."]
    if found.kept_unknown:
        top.append(KEPT_UNKNOWN_LINE)
    for left_out in range(len(said)):
        shown = said[left_out:]
        head = list(top)
        if left_out:
            head.append(f"{left_out} older message(s) left out; the chat file holds them: {path}")
        elif not found.read_whole:
            head.append(f"Older messages were not read; the chat file holds them: {path}")
        text = "\n".join(head) + "\n\n" + "\n".join(_block(s) for s in shown)
        if chars(text) <= limit:
            return text
    # The newest message alone is over the limit: its head, and where the rest is.
    head = "\n".join(top
                     + ([f"{len(said) - 1} older message(s) left out; the chat file holds them: {path}"]
                        if len(said) > 1 else []))
    whole = _block(said[-1])
    tail = f"\n[cut: {chars(whole)} characters in all; the chat file holds the rest: {path}]\n"
    room = limit - chars(head) - 2 - chars(tail)
    return head + "\n\n" + _head_chars(whole, room) + tail


def render_before_compaction(transcript_path: str, limit: int | None = None, codex: bool = False) -> str:
    """What the start after a compaction prints for the chat file at *transcript_path*; empty when there is nothing."""
    path = Path(transcript_path)
    if not path.is_file():
        return (f"recall: the chat file the client named was not found, so what was said before this "
                f"compaction cannot be shown: {transcript_path}\n")
    found = read_before_compaction(path)
    if limit is None:
        limit = CODEX_LIMIT_CHARS if (codex or found.codex) else CLIENT_HOOK_LIMIT_CHARS
    return render(found, transcript_path, limit)

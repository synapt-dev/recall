"""What was said just before a compaction, read back from the client's chat file.

A compaction replaces the conversation with the client's summary. The words
themselves are not lost: they stand in the client's own chat file, and the
client hands its path to the SessionStart hook (``transcript_path``). Nothing
showed them, so an agent woke from a compaction without the person's last
words, often the very order it was working on. This module reads that file
from its END, block by block, past the compactions before this one: the
person's words from before them have been through two summaries, so they are
the most bent. It stops when the room is held or at the read limit. No copy is
saved: the chat file is the record.

The block is chosen by what the client loses, not by what came last. When the
start runs on Claude Code, the new marker is not yet in the file, and the
client has kept its summary and some of the last rows (a few or a great many;
nothing in the file says which at that moment). So the person's own words come
first, newest first, as far back as their share of the room allows: they are
short, and they are what a summary bends; when they do not all fit, the chat's
first message, which says what the work was for, goes in after the newest.
Then the agent's answers, newest first, without the very last one, which the
client keeps. Codex keeps the
person's words by itself and drops the agent's answers, so on Codex the block
holds only the agent's last answers.

A marker in the file is a compaction before this one and says nothing about
this one (the read goes on past it; the older summary and an older block are
not the person's words), unless it is newer than everything said: then it is this
compaction's, and its ``compactMetadata.preservedMessages.uuids`` name the rows
the client kept, which are left out wherever they stand (before the marker in
a session that went on, after it in a file made when a session was resumed as
a copy).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from synapt.recall._transcript_line import read_entry
from synapt.recall.compaction import is_claude_compaction_summary
from synapt.recall.core import (
    _extract_assistant_content,
    _extract_user_text,
    _is_real_user_message,
    _queued_human_prompt,
)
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

# The person's share of the room on Claude Code (GUESS, a choice: their words are what a summary bends). What
# they leave unused is the agent's. One message longer than ONE_MESSAGE_CHARS is cut (GUESS), so a pasted text
# cannot push the others out.
PERSON_SHARE = 0.7
ONE_MESSAGE_CHARS = 2_000
# The text the read holds for each speaker, at most (twice the largest room, as each shows at most
# ONE_MESSAGE_CHARS of a message). Past it the read counts and keeps no text, so a long chat costs the count only.
HOLD_CHARS = 2 * CLIENT_HOOK_LIMIT_CHARS

# A message of the person shorter than this (GUESS) is mostly an answer ("yes, the second one"): the block gives
# the agent's last sentence before it along with it, at most QUESTION_CHARS of it (GUESS).
SHORT_MESSAGE_CHARS = 80
QUESTION_CHARS = 300

_RECORD = "They are a record of what was said, not a new order."
TOP_LINE = ("The person wrote these messages in this chat. They are copied word for word from the chat file "
            "{path}, from before the compaction. " + _RECORD)
# When a shown message of the person is cut or had a secret removed, "word for word" alone would be untrue.
TOP_LINE_MARKED = ("The person wrote these messages in this chat. They are copied from the chat file {path}, "
                   "from before the compaction, word for word except where a message is marked as cut or a secret "
                   "as removed. " + _RECORD)
# No message of the person in the block (Codex keeps them by itself).
TOP_LINE_AGENT = ("These are the agent's own answers in this chat, copied from the chat file {path}, from before "
                  "the compaction. " + _RECORD)
PERSON_HEAD = "The person's words, newest first:"
AGENT_HEAD = "The agent's answers, newest first, without the very last one:"
CODEX_AGENT_HEAD = "The agent's answers, newest first:"
# Rows a program put in a person's place: the client's notices and command output, and this block itself.
_NOT_SAID_STARTS = ("<task-notification>", "<local-command-stdout>", "<local-command-stderr>",
                    "<bash-stdout>", "<bash-stderr>",
                    # this block itself, as it is written now and as it was
                    TOP_LINE.split(".")[0], TOP_LINE_AGENT.split(",")[0],
                    "recall: what was said before this compaction")


@dataclass
class _Said:
    speaker: str  # "person" or "agent"
    text: str
    when: str
    uuid: str = ""
    digest: int = 0  # the words' hash, for a message counted past HOLD_CHARS whose text is not held
    before: str = ""  # for a short message of the person: the agent's last sentence before it


@dataclass
class BeforeCompaction:
    said: list[_Said] = field(default_factory=list)  # newest first
    codex: bool = False
    read_whole: bool = True  # False when the read stopped at READ_LIMIT_BYTES before a boundary
    kept_by_id: bool = False  # True when this compaction's marker named what the client kept
    first: _Said | None = None  # the person's first message in the chat, which says what the work was for
    # What the block gave, for the run row (no text): messages in and left out of each speaker, and why empty.
    counts: dict = field(default_factory=dict)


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
    queued = _queued_human_prompt(entry)
    if queued is not None:
        return _Said("person", queued, when)
    if kind == "user":
        if entry.get("isCompactSummary") or entry.get("isMeta") or not _is_real_user_message(entry):
            return None
        text = _extract_user_text(entry)
        if is_claude_compaction_summary(text) or text.lstrip().startswith(_NOT_SAID_STARTS):
            return None
        return _Said("person", text, when)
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


def read_before_compaction(path: Path, limit: int = READ_LIMIT_BYTES,
                           block: int = BLOCK_BYTES) -> BeforeCompaction:
    """What was said before this compaction, from the end of *path* back past the compactions before it."""
    after: list[_Said] = []  # rows after the newest marker, newest first
    before: list[_Said] = []  # rows before it, when it is this compaction's, newest first
    kept_ids: set[str] | None = None
    current = False  # the newest marker is this compaction's
    older = False  # a marker of a compaction before this one was met; its ids say nothing about this one
    held = {"person": 0, "agent": 0}  # the text held for each speaker, as it would be shown
    seen: set[tuple] = set()  # a message met twice (a resumed copy holds the kept rows again) is shown once
    result = BeforeCompaction()
    waiting: list[_Said] = []  # short messages of the person, waiting for the agent's words before them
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
            ids = _kept_ids(entry)
            # Newer than everything said, but for the rows it names itself as kept: this compaction's marker.
            # Otherwise it is a compaction before, says nothing about this one, and the read goes on past it.
            if current or older or not all(ids is not None and s.uuid in ids for s in after):
                older = True
                continue
            current, kept_ids = True, ids
            continue
        said = _said_row(entry)
        if said is None:
            continue
        # Before the kept rows are left out: the question may be one the client keeps.
        if said.speaker == "agent" and waiting:
            sentence = _last_sentence(said.text)
            for answer in waiting:
                answer.before = sentence
            waiting.clear()
        if current and kept_ids is not None and said.uuid in kept_ids:
            continue
        key = (said.speaker, said.text, said.when)
        if key in seen:
            continue
        seen.add(key)
        if said.speaker == "person" and chars(said.text) < SHORT_MESSAGE_CHARS:
            waiting.append(said)
        if held[said.speaker] >= HOLD_CHARS:
            said.digest, said.text = hash(said.text), ""
        else:
            held[said.speaker] += min(chars(said.text), ONE_MESSAGE_CHARS)
        (before if current else after).append(said)

    result.said, result.kept_by_id = (before if current else after), current and kept_ids is not None
    first = _first_person(Path(path), limit)
    if first is not None and not (kept_ids and first.uuid in kept_ids):
        # Read again from the end (no marker before it, or one that kept it): that row, so it is shown once.
        result.first = next((s for s in result.said if _same(first, s)), first)
        result.first.text = first.text  # counted past HOLD_CHARS, its words were not held
    return result


def _said_row(entry: dict) -> _Said | None:
    said = _said(entry)
    if said is None:
        return None
    said.uuid = str(entry.get("uuid") or "")
    said.text = scrub_text(said.text).strip()
    return said if said.text else None


def _last_sentence(text: str) -> str:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip() and not ln.strip().startswith("```")]
    if not lines:
        return ""
    last = re.split(r"(?<=[.!?])\s+", lines[-1])[-1]
    return last if chars(last) <= QUESTION_CHARS else "..." + last[-QUESTION_CHARS:]


def _same(a: _Said, b: _Said) -> bool:
    """The same message met twice: same words, same time (a copied row may carry an id of its own)."""
    return (a.digest or hash(a.text), a.when) == (b.digest or hash(b.text), b.when)


def _first_person(path: Path, limit: int) -> _Said | None:
    """The person's first message in *path*, read from its start, at most *limit* bytes; a too-long line is skipped."""
    read = 0
    with open(path, "rb") as f:
        while read < limit:
            line = f.readline(LINE_LIMIT_BYTES + 1)
            if not line:
                return None
            read += len(line)
            if len(line) > LINE_LIMIT_BYTES:
                while line and not line.endswith(b"\n"):  # the rest of the long line, a block at a time
                    line = f.readline(BLOCK_BYTES)
                    read += len(line)
                continue
            entry = read_entry(line)
            said = _said_row(entry) if entry is not None else None
            if said is not None and said.speaker == "person":
                return said
    return None


def _block(said: _Said, path: str, first: _Said | None = None, beside: bool = True) -> str:
    who = "Person" if said.speaker == "person" else "Agent"
    mark = ", the chat's first message" if said is first else ""
    text = said.text
    if chars(text) > ONE_MESSAGE_CHARS:
        text = (_head_chars(text, ONE_MESSAGE_CHARS)
                + f"\n[cut: {chars(said.text)} characters in all; the chat file holds the rest: {path}]")
    if beside and said.before:
        text = f"[the agent's last sentence before it: {said.before}]\n{text}"
    return f"{who} ({said.when or 'no time'}{mark}):\n{text}\n"


def _fill(said: list[_Said], path: str, room: int, first: _Said | None = None) -> list[str]:
    """The blocks of *said*, newest first, as many as fit in *room*; the newest always, cut to fit if need be."""
    blocks: list[str] = []
    used = 0
    for s in said:
        block = _block(s, path, first)
        if used + chars(block) + 1 > room:
            block = _block(s, path, first, beside=False)  # no room for the question: the answer stays
        if used + chars(block) + 1 > room:
            if not blocks and room > 0:
                blocks.append(_head_chars(block, room - 1))
            break
        blocks.append(block)
        used += chars(block) + 1
    return blocks


def render(found: BeforeCompaction, path: str, limit: int) -> str:
    """The block the start prints: the top line, the person's words, then the agent's answers, newest first."""
    people = [s for s in found.said if s.speaker == "person"]
    agents = [s for s in found.said if s.speaker == "agent"]
    if found.codex:
        people, agent_head = [], CODEX_AGENT_HEAD
    else:
        agent_head = AGENT_HEAD
        if not found.kept_by_id:
            agents = agents[1:]  # the very last answer: the client keeps it in every run
    found.counts = {"client": "codex" if found.codex else "claude", "person_in": 0, "agent_in": 0,
                    "person_out": len(people), "agent_out": len(agents)}
    if not people and not agents:
        found.counts["reason"] = "nothing_said"
        return ""
    # The foot, with the most it can count, sized before the room is shared out.
    foot_room = chars(_foot(len(people), len(agents), found.read_whole, path))
    top_room = chars(TOP_LINE_MARKED.format(path=path))  # the longest of the top lines
    room = limit - 1 - top_room - 2 - chars(PERSON_HEAD) - 1 - chars(agent_head) - 2 - foot_room
    person_room = int(PERSON_SHARE * limit) - top_room - chars(PERSON_HEAD) - 3
    person_blocks = _fill(people, path, person_room)
    shown_people = len(person_blocks)
    first = found.first
    if shown_people < len(people) and first is not None:
        # Not all fit: the newest, then the chat's first message, which says what the work was for, then those
        # between. Shown newest first all the same, so the first message stands last.
        place = {id(s): i for i, s in enumerate(people)}
        order = [people[0], *([] if first is people[0] else [first]), *(s for s in people[1:] if s is not first)]
        filled = _fill(order, path, person_room, first)
        taken = sorted(zip(order, filled), key=lambda pair: place.get(id(pair[0]), len(people)))
        person_blocks = [block for _, block in taken]
        shown_people = sum(1 for s, _ in taken if id(s) in place)
    agent_room = room - sum(chars(b) + 1 for b in person_blocks)
    agent_blocks = _fill(agents, path, agent_room)
    parts = [_top_line(people, person_blocks, path, first), ""]
    if person_blocks:
        parts += [PERSON_HEAD, *person_blocks]
    if agent_blocks:
        parts += [agent_head, *agent_blocks]
    parts.append(_foot(len(people) - shown_people, len(agents) - len(agent_blocks), found.read_whole, path))
    found.counts.update(person_in=len(person_blocks), agent_in=len(agent_blocks),
                        person_out=len(people) - shown_people, agent_out=len(agents) - len(agent_blocks))
    text = "\n".join(p for p in parts if p is not None).rstrip("\n") + "\n"
    return text if chars(text) < limit else _head_chars(text, limit - 1)


def _top_line(people: list[_Said], blocks: list[str], path: str, first: _Said | None) -> str:
    """Whose words stand below; "word for word" only when every message of the person shown is whole."""
    if not blocks:
        return TOP_LINE_AGENT.format(path=path)
    whole = {_block(s, path, mark, beside) for s in people if "[REDACTED:" not in s.text
             and chars(s.text) <= ONE_MESSAGE_CHARS for mark in (None, first) for beside in (True, False)}
    return (TOP_LINE if all(b in whole for b in blocks) else TOP_LINE_MARKED).format(path=path)


def _foot(people_out: int, agents_out: int, read_whole: bool, path: str) -> str | None:
    lines = []
    if people_out:
        count = "1 more message of the person is" if people_out == 1 else f"{people_out} more messages of the person are"
        lines.append(f"{count} not shown; ask recall_search or open the chat file: {path}")
    if agents_out:
        lines.append(f"Older ones left out: {agents_out} of the agent's answers; the chat file holds them: {path}")
    if lines:
        return "\n".join(lines)
    if not read_whole:
        return f"Older messages were not read; the chat file holds them: {path}"
    return None


def render_before_compaction(transcript_path: str, limit: int | None = None, codex: bool = False) -> str:
    """What the start after a compaction prints for the chat file at *transcript_path*; empty when there is nothing."""
    return before_compaction(transcript_path, limit, codex)[0]


def before_compaction(transcript_path: str, limit: int | None = None, codex: bool = False) -> tuple[str, dict]:
    """The block, and what it gave for the run row: counts and the client, or the reason it is empty; no text."""
    path = Path(transcript_path)
    if not path.is_file():
        return (f"recall: the chat file the client named was not found, so what was said before this "
                f"compaction cannot be shown: {transcript_path}\n",
                {"client": "codex" if codex else "claude", "reason": "chat_not_found"})
    found = read_before_compaction(path)
    found.codex = found.codex or codex
    if limit is None:
        limit = CODEX_LIMIT_CHARS if found.codex else CLIENT_HOOK_LIMIT_CHARS
    text = render(found, transcript_path, limit)
    return text, found.counts

"""Transcript-tree scrubbing built on shared stdlib-only primitives."""

from __future__ import annotations

import json
import os
import re
import tempfile
from pathlib import Path

from synapt.scrub import (
    PATTERNS,
    says_secret,
    scrub_named,
    scrub_text,
    strip_markdown_formatting,
    strip_system_artifacts,
)

__all__ = [
    "PATTERNS",
    "scrub_jsonl",
    "scrub_line",
    "scrub_text",
    "scrub_to_save",
    "strip_markdown_formatting",
    "strip_system_artifacts",
]


# Fields of a transcript line that are not text: changing one breaks a link, a check or a picture.
# Listed by full name. A rule such as "ends in id" would also spare an access key id.
_KEEP_WHOLE = frozenset({
    "id", "uuid", "parentUuid", "logicalParentUuid", "leafUuid", "sessionId", "session_id",
    "messageId", "message_id", "requestId", "promptId", "agentId", "tool_use_id", "toolUseID",
    "parentToolUseID", "sourceToolAssistantUUID", "call_id", "turn_id", "thread_id",
    "conversation_id", "current_node", "parent",
    "type", "role", "timestamp", "create_time", "update_time", "version", "cli_version", "model",
    "cwd", "path", "filePath", "file_path", "transcript_path", "gitBranch", "commit_hash",
    "signature", "thoughtSignature", "encrypted_content",
})
# A picture written as an address, and nothing else: a text that only begins like one is a text.
_PICTURE_ADDRESS = re.compile(r"data:image/[\w.+-]+;base64,[A-Za-z0-9+/]*={0,2}")
_PICTURE_DATA = re.compile(r"[A-Za-z0-9+/]*={0,2}")
_KEY_MARK = re.compile(r"-----(BEGIN|END)[A-Z \t]*PRIVATE KEY-----")
# What a tool was given or gave back: any name can hold text here, so no name is spared.
_FREE_FORM = frozenset({"input", "arguments", "toolUseResult", "output"})


#: Said in the reply when a text was changed before it was saved. It never says what was taken out.
TAKEN_OUT = "Something that looked like a secret was taken out before saving."


def scrub_to_save(*texts: str | None) -> tuple[list[str | None], str]:
    """*texts* cleaned, and the line for the reply: ``TAKEN_OUT`` when any of them changed, else empty."""
    clean = [scrub_text(t) if t else t for t in texts]
    return clean, TAKEN_OUT if clean != list(texts) else ""


def scrub_jsonl(src: Path, dst: Path | None = None) -> Path:
    """Scrub secrets from every text in a JSONL transcript, whichever program wrote it.

    A line with nothing to take out is kept byte for byte, and a file with no such line is not
    written again. A file is replaced whole, so a stop part way leaves the old one.
    """
    src = Path(src)
    dst = src if dst is None else Path(dst)
    target = Path(os.path.realpath(dst))  # through a link, so that a link stays one
    fd, tmp = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.", suffix=".tmp")
    try:
        changed = False
        with open(fd, "w", encoding="utf-8", errors="surrogateescape", newline="") as out, open(
                src, encoding="utf-8", errors="surrogateescape", newline="") as stream:
            for raw in stream:
                new = scrub_line(raw)
                changed = changed or new != raw
                out.write(new)
        if changed or dst != src:
            if target.exists():
                os.chmod(tmp, target.stat().st_mode & 0o777)
            os.replace(tmp, target)
    finally:
        Path(tmp).unlink(missing_ok=True)
    return dst


def scrub_line(raw: str) -> str:
    """Scrub one line of a transcript. One with nothing to take out comes back as it was."""
    body = raw.strip()
    if not body:
        return raw
    try:
        entry = json.loads(body, object_pairs_hook=_named_once)
        new = scrub_value(entry)
    except (ValueError, RecursionError):
        return scrub_text(raw)
    if new == entry:
        return raw
    # Same spacing and escaping as the line had: other readers look for text such as '"type":"user"'.
    seps = (",", ":") if re.match(r'\{"[^"]*":\S', body) else None
    end = raw[len(raw.rstrip()):]
    text = json.dumps(new, ensure_ascii=body.isascii(), separators=seps)
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:  # half an emoji can only be written as its escape
        text = json.dumps(new, separators=seps)
    return text + end


def _named_once(pairs: list[tuple]) -> dict:
    """One JSON object. When a name stands in it twice, or holds the start or end of a private key, its text is
    better scrubbed as a whole: json would drop the first of two, and a value would not show what it belongs to."""
    found = dict(pairs)
    if len(found) < len(pairs) or any("PRIVATE KEY-" in name for name in found):
        raise ValueError("scrub this text as a whole")
    return found


def scrub_value(value, *, free: bool = False):
    """Return *value* with secrets taken out of every string in it; ids, times and pictures stay."""
    texts: list[str] = []
    _collect(value, free, texts)
    return _rebuild(value, free, iter(_cut_split_keys(texts)))


def _stays(holder: dict, key: str, item, free: bool) -> bool:
    """Whether *item*, under *key* in *holder*, is an id, a time or a picture and not a text."""
    if not isinstance(item, str):
        return False
    if key == "data" and holder.get("type") == "base64" and str(holder.get("media_type")).startswith("image/"):
        return _PICTURE_DATA.fullmatch(item) is not None
    return not free and key in _KEEP_WHOLE


def _collect(value, free: bool, texts: list[str]) -> None:
    """Add every text in *value* to *texts*, in the order in which ``_rebuild`` asks for them."""
    if isinstance(value, str):
        texts.append(value)
    elif isinstance(value, list):
        for item in value:
            _collect(item, free, texts)
    elif isinstance(value, dict):
        for key, item in value.items():
            if not _stays(value, key, item, free):
                _collect(item, free or key in _FREE_FORM, texts)


def _cut_split_keys(texts: list[str]) -> list[str]:
    """Cut a private key that begins in one text and ends in a later one, such as a file given line by line."""
    begin, spans = None, []
    for number, text in enumerate(texts):
        for mark in _KEY_MARK.finditer(text) if "PRIVATE KEY-" in text else ():
            if mark[1] == "BEGIN":
                begin = begin or (number, mark.start())
            elif begin:
                if begin[0] < number:  # a key whole in one text is left to the patterns
                    spans.append((*begin, number, mark.end()))
                begin = None
    for first, start, last, end in reversed(spans):
        texts[last] = "[REDACTED:key]" + texts[last][end:]
        texts[first + 1:last] = ["[REDACTED:key]"] * (last - first - 1)
        texts[first] = texts[first][:start] + "[REDACTED:key]"
    return texts


def _rebuild(value, free: bool, texts, name=None):
    """*value* with its texts scrubbed. *name* is the field it stands under: a name can say that its value is a secret."""
    if isinstance(value, str):
        text = next(texts)
        if _PICTURE_ADDRESS.fullmatch(text):
            return text
        text = scrub_string(text)
        return scrub_named(name, text) if says_secret(name) else text
    if isinstance(value, list):
        return [_rebuild(item, free, texts, name) for item in value]
    if not isinstance(value, dict):
        return value
    return {
        (scrub_string(key) if free else key):
            item if _stays(value, key, item, free) else _rebuild(item, free or key in _FREE_FORM, texts, key)
        for key, item in value.items()
    }


def scrub_string(text: str) -> str:
    """Scrub one string. JSON inside it is scrubbed value by value, so that it stays valid JSON."""
    body = text.strip()
    if body[:1] in ("{", "[") and body[-1:] in ("}", "]"):
        try:
            inner = json.loads(body, object_pairs_hook=_named_once)
            new = scrub_value(inner, free=True)
        except (ValueError, RecursionError):
            return scrub_text(text)
        if new != inner:
            return text.replace(body, json.dumps(new, ensure_ascii=body.isascii()), 1)
    return scrub_text(text)

"""One line of a transcript, in the shape its readers expect.

Other programs write the files. A line that cannot be used must cost that line: an error inside a
reader costs the whole session.
"""

from __future__ import annotations

import json


def read_entry(line: bytes | str) -> dict | None:
    """The entry on *line*, or None when it holds none. What is no whole sign becomes U+FFFD: a byte that is
    no UTF-8, or the half of an emoji that a program cut in two, which no database takes.

    ``message`` and ``payload`` are dicts when they are there, their content a string or a list, and
    what a reader takes for a text or a name is a string: empty where the file has something else.
    """
    try:
        text = line.decode("utf-8", "replace") if isinstance(line, bytes) else line
        entry = whole_signs(json.loads(text), text)
    except (ValueError, RecursionError):  # no JSON, or nested too deep to read
        return None
    if not isinstance(entry, dict):
        return None
    _strings(entry, "type", "uuid", "timestamp")
    for name in ("message", "payload"):
        if name not in entry:
            continue
        held = entry[name] = entry[name] if isinstance(entry[name], dict) else {}
        _strings(held, "type", "role", "id", "name", "message", "timestamp")
        content = held.get("content")
        if not isinstance(content, (str, list, type(None))):
            held["content"] = None
        for block in _dicts(content):
            _strings(block, "type", "text", "name", "id", "tool_use_id")
            if not isinstance(block.get("input", {}), dict):
                block["input"] = {}
            _strings(block.get("input", {}), "file_path", "old_string", "new_string")
            for part in _dicts(block.get("content")):
                _strings(part, "text")
    return entry


def whole_signs(value, text: str):
    """*value*, read by json from *text*, with each half of an emoji that stands alone as U+FFFD, in keys and values
    at any depth. Two halves side by side are the one emoji they make. Only an escape ("\\ud83d") holds a half.
    """
    if "\\ud" not in text and "\\uD" not in text:
        return value
    whole = json.dumps(value, ensure_ascii=False).encode("utf-16", "surrogatepass").decode("utf-16", "replace")
    return json.loads(whole)


def _dicts(content) -> list[dict]:
    return [block for block in content if isinstance(block, dict)] if isinstance(content, list) else []


def _strings(held: dict, *names: str) -> None:
    for name in names:
        if name in held and not isinstance(held[name], str):
            held[name] = ""

"""Read the label out of a judge's reply."""

from __future__ import annotations

import re

_PAIR = re.compile(r"""["']label["']\s*:\s*["']\s*([A-Za-z_ ]+?)\s*["']""", re.IGNORECASE)
# The last word, in capitals as the prompt spells it, and standing alone: at the start of the reply, on its own
# line, or after the end of a sentence. "The answer is not **CORRECT**" is no label.
_LAST = re.compile(r"(?:^|[.!?:;\n])[\s*`\"'({]*(CORRECT|WRONG)[\s.!*`\"')}]*$")
_WORD = re.compile(r"\b(CORRECT|WRONG)\b")
LABELS = ("CORRECT", "WRONG")


def read_label(text: str | None) -> str | None:
    """CORRECT, WRONG, or None when the reply gives no one label.

    The prompts ask for a sentence, then the label: as ``{"label": ...}`` or alone at the end. Only that
    counts. A sentence that says "correct" says nothing about the verdict, so "The answer is CORRECT" is
    None too: it is counted as unread, and the reply is kept for a person to read. So is a reply that
    gives one label and then the other.
    """
    text = text or ""
    pairs = list(_PAIR.finditer(text))
    if pairs:
        # A judge may think again behind its JSON: a label word there counts beside the pair's. Inside the
        # object it does not, since a reason may come after the label.
        behind = text[pairs[-1].end():].split("}", 1)[-1]
        found = {p.group(1).upper() for p in pairs} | set(_WORD.findall(behind))
    else:
        found = set(_WORD.findall(text)) if _LAST.search(text) else {text.strip().upper()}
    label = found.pop() if len(found) == 1 else None
    return label if label in LABELS else None


def count_unread(rows: list[dict]) -> int:
    """How many judged rows had a reply without one clear label. They score 0, so say how many there are."""
    unread = sum(1 for row in rows if "judge_reply" in row and row["judge_label"] is None)
    if unread:
        print(f"  WARNING: {unread} judge replies gave no clear label and score 0; see judge_reply in the results")
    return unread

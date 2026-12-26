"""Does the text a memory system returned hold the words of an evidence turn?

The look goes by words, so it treats every layout alike: a header proves nothing,
and words without one count. It answers WHOLE, PART or NONE, and where it cannot
tell, SHORT (the turn has too few words) or ELSEWHERE (all its words also stand in
another turn or in the question). A system that rewrites what it stores has no turn to find;
its adapter says so with ``returns_transcript = False`` and is not measured.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable

WHOLE, PART, NONE = "whole", "part", "none"
SHORT, ELSEWHERE = "short", "same_words_elsewhere"  # out of the average, counted apart
RUN = 12  # words in a row that must agree
LEAST = 6  # a turn with fewer words stands in any text by chance

_LABEL = re.compile(r"^\s*(?:User:|Assistant:|\[Tools:|\[Files:.*$|--- \[.*$)", re.M)
_WORD = re.compile(r"\w+")


def words(text: str) -> list[str]:
    """The words of *text*, without the labels a transcript view puts before them."""
    return _WORD.findall(_LABEL.sub(" ", text).lower())


def runs(text: str, size: int = RUN) -> set[tuple[str, ...]]:
    """Every run of *size* words; a shorter text is one run, and one under LEAST words has none."""
    found = words(text)
    if len(found) < LEAST:
        return set()
    return {tuple(found[i:i + size]) for i in range(max(1, len(found) - size + 1))}


def shared_runs(turns: Iterable[str], size: int = RUN) -> set[tuple[str, ...]]:
    """The runs that stand in more than one of *turns*: they do not tell which turn was returned."""
    seen: Counter = Counter()
    for turn in turns:
        seen.update(runs(turn, size))
    return {run for run, times in seen.items() if times > 1}


def look(turn: str, returned: str, *, shared: Iterable = (), question: str = "", size: int = RUN) -> str:
    """How much of *turn* stands in *returned*."""
    every = runs(turn, size)
    if not every:
        return SHORT
    own = every - set(shared) - runs(question, size)
    if not own:
        return ELSEWHERE
    text = " " + " ".join(words(returned)) + " "
    there = sum(" " + " ".join(run) + " " in text for run in own)
    return WHOLE if there == len(own) else PART if there else NONE

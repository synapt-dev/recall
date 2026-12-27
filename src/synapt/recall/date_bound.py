"""Read the ``after``/``before`` bound a caller passes, once, at the door.

Stored times are compared as text, so a bound must be text that sorts right against every way a time is stored:
``2026-12-26T12:00:00Z``, ``2026-12-26T12:00:00.000Z`` and ``2026-12-26T12:00:00+00:00``. A day is given back as
it is (``2026-12-26``); a time is turned to UTC and given back without a zone, and without a fraction when it falls
on a whole second (``2026-12-26T12:00:00``), so it is a prefix of every stored form of that very instant. A bound
with a fraction is exact only against stored times that carry one: a turn of that very second stored without a
fraction (``12:00:00Z``) counts as later than ``12:00:00.500``. Anything else is refused: a guessed date searches
the wrong days and says nothing.
"""

from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone

# Written without datetime.fromisoformat: on Python 3.10 it reads less than 3.11 does.
_BOUND = re.compile(
    r"(\d{4})-(\d{2})-(\d{2})"
    r"(?:[T ](\d{2}):(\d{2})(?::(\d{2})(?:\.(\d+))?)?"
    r"(Z|[+-]\d{2}:?\d{2})?)?",
    re.ASCII,  # a day goes back as it was typed, so its digits must be the ones stored times are written in
)


class DateBoundError(ValueError):
    """An ``after``/``before`` value recall cannot read; its message is the line to show."""


def refusal(word: str) -> str:
    return (
        f"Error: {word} is not a date recall can read. Nothing was searched. "
        "Write a day as 2026-12-26 or a time as 2026-12-26T14:00:00Z; days are counted in UTC."
    )


def read_bound(word: str | None) -> str | None:
    """The bound as comparable text, None when left out (None or blank); raises DateBoundError otherwise."""
    if word is None or not word.strip():
        return None
    text = word.strip()
    match = _BOUND.fullmatch(text)
    if match is None:
        raise DateBoundError(refusal(word))
    year, month, day, hour, minute, second, fraction, zone = match.groups()
    try:
        if hour is None:
            datetime(int(year), int(month), int(day))
            return text
        micro = int((fraction or "0")[:6].ljust(6, "0"))
        moment = datetime(
            int(year), int(month), int(day), int(hour), int(minute), int(second or 0), micro,
            tzinfo=timezone.utc,
        )
        if zone and zone != "Z":
            sign = 1 if zone[0] == "+" else -1
            hours, minutes = int(zone[1:3]), int(zone[-2:])
            if hours > 23 or minutes > 59:
                raise ValueError(zone)
            moment -= sign * timedelta(hours=hours, minutes=minutes)
    except (ValueError, OverflowError):
        raise DateBoundError(refusal(word)) from None
    out = moment.strftime("%Y-%m-%dT%H:%M:%S")
    millis = moment.microsecond // 1000
    return f"{out}.{millis:03d}" if millis else out


def read_bounds(after: str | None, before: str | None) -> tuple[str | None, str | None]:
    return read_bound(after), read_bound(before)


def with_zone(bound: str | None) -> str | None:
    """A bound ``read_bound`` gave back, as a search source gets it: a time says its zone, a day stays a day.

    Stored text is compared without a zone; a source written by somebody else could take such a time for local time.
    """
    return f"{bound}+00:00" if bound and "T" in bound else bound

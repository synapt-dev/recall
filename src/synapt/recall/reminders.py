"""Session reminders — lightweight nudges surfaced at session start.

Storage: .synapt/recall/reminders.json (small mutable JSON array).
Reminders auto-clear after being shown once unless marked sticky.

A file that cannot be read as a list is never written over: a read says so and changes nothing, and an add keeps
the file as it was beside itself first. An entry that is not a reminder, or has a wrong kind of value in one of its
fields, goes back into the file as it was.
"""

from __future__ import annotations

import json
import logging
import re
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from synapt.recall.core import atomic_json_write, project_index_dir

logger = logging.getLogger(__name__)

_FIELDS = ("id", "text", "created_at", "sticky", "shown_count")


def _reminders_path(project_dir: Path | None = None) -> Path:
    """Return path to reminders.json in the project's .synapt/recall/ dir."""
    index_dir = project_index_dir(project_dir)
    return index_dir.parent / "reminders.json"


class RemindersUnreadable(ValueError):
    """The reminders file is there but cannot be read as a list. *data* holds its bytes as read."""

    def __init__(self, path: Path, why: str, data: bytes, refused: str = ""):
        self.path, self.why, self.data = path, why, data
        tail = refused or "nothing was changed, and it can be mended by hand"
        super().__init__(f"the reminders file {path} cannot be read ({why}); {tail}")


def said_for_failure(exc: Exception) -> str:
    """One line for a reminders file that could not be read or written. Never a reminder's text."""
    if isinstance(exc, RemindersUnreadable):
        return str(exc)
    where = f" {exc.filename}" if getattr(exc, "filename", None) else ""
    return (f"the reminders file{where} could not be read or written ({getattr(exc, 'strerror', None) or type(exc).__name__}); "
            "nothing was changed")


@dataclass
class Reminder:
    """A single reminder item."""

    id: str
    text: str
    created_at: str  # ISO 8601
    sticky: bool = False
    shown_count: int = 0
    # Keys this version does not know, kept as they were so a save gives them back.
    unknown: dict = field(default_factory=dict, repr=False, compare=False)

    def to_dict(self) -> dict:
        d = {name: getattr(self, name) for name in _FIELDS}
        d.update((k, v) for k, v in self.unknown.items() if k not in d)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> Reminder:
        if not isinstance(d, dict):
            raise TypeError("a reminder is a JSON object")
        # A value of a wrong kind would raise later, in a compare or a format, and stop the whole command.
        for name in ("id", "text", "created_at"):
            if name in d and not isinstance(d[name], str):
                raise TypeError(f"a reminder's {name} is a string")
        if d.get("id") == "":
            raise TypeError("a reminder's id is not empty")
        if "sticky" in d and not isinstance(d["sticky"], bool):
            raise TypeError("a reminder's sticky is true or false")
        if "shown_count" in d and (isinstance(d["shown_count"], bool) or not isinstance(d["shown_count"], int)):
            raise TypeError("a reminder's shown_count is a whole number")
        return cls(**{k: d[k] for k in _FIELDS if k in d}, unknown={k: v for k, v in d.items() if k not in _FIELDS})


@dataclass
class ReminderFile:
    """What the file holds: the reminders, and the entries that could not be read as one, as they were."""

    reminders: list[Reminder]
    unread: list = field(default_factory=list)


def read_entries(path: Path) -> list:
    """The file's list as it was; [] when it is not there or is empty. Raises RemindersUnreadable, or the OSError."""
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        return []
    if not data:  # zero bytes hold nothing to keep
        return []
    try:
        items = json.loads(data.decode("utf-8"))
    except UnicodeDecodeError:
        raise RemindersUnreadable(path, "it holds a byte that is not UTF-8", data) from None
    except (ValueError, RecursionError):
        raise RemindersUnreadable(path, "it is not JSON", data) from None
    if not isinstance(items, list):
        raise RemindersUnreadable(path, "it is JSON but not a list", data)
    return items


def read_reminders(path: Path | None = None) -> ReminderFile:
    """Read the file: an entry that is not a reminder is kept aside as it was, never dropped."""
    path = path or _reminders_path()
    got = ReminderFile([])
    for item in read_entries(path):
        try:
            got.reminders.append(Reminder.from_dict(item))
        except (TypeError, KeyError):
            got.unread.append(item)
    return got


def load_reminders(path: Path | None = None) -> list[Reminder]:
    """Load all reminders from disk.

    Skips entries that are not reminders (``read_reminders`` keeps them). A file that cannot be read as a list
    raises RemindersUnreadable rather than reading as empty: an empty answer would let the next save write over it.
    """
    return read_reminders(path).reminders


def save_reminders(reminders: list[Reminder], path: Path | None = None, unread: list = ()) -> None:
    """Atomically save reminders to disk, then the entries in *unread* as they were."""
    path = path or _reminders_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_json_write([r.to_dict() for r in reminders] + list(unread), path)


def keep_unreadable(exc: RemindersUnreadable) -> Path:
    """Copy the file that could not be read beside itself, under a name no earlier copy has, with its mode.

    Raises RemindersUnreadable saying nothing was saved when no copy can be made.
    """
    from synapt.recall.transcript_pack import _set_aside

    try:
        kept = _set_aside(exc.path, exc.data)
    except OSError as e:
        raise RemindersUnreadable(exc.path, exc.why, exc.data,
                                  f"no copy of it could be made ({e.strerror or type(e).__name__}), so nothing was "
                                  "saved and the file is as it was") from None
    return kept


def add_reminder(
    text: str, sticky: bool = False, path: Path | None = None, said: list[str] | None = None,
) -> Reminder:
    """Add a new reminder and persist to disk, without what looks like a secret in *text*.

    A file that cannot be read is kept beside itself first, and *said* gets one sentence of where.
    """
    from synapt.recall.scrub import scrub_text

    path = path or _reminders_path()
    try:
        got = read_reminders(path)
    except RemindersUnreadable as exc:
        kept = keep_unreadable(exc)
        got = ReminderFile([])
        if said is None:  # a caller that shows nothing: the log is the only word left
            logger.warning("reminders file %s could not be read (%s); kept as %s", path, exc.why, kept)
        else:
            said.append(f"The earlier reminders file could not be read ({exc.why}); it is kept as it was at {kept}, "
                        "and it can be mended by hand.")
    reminder = Reminder(
        id=uuid.uuid4().hex[:8],
        text=scrub_text(text),
        created_at=datetime.now(timezone.utc).isoformat(),
        sticky=sticky,
    )
    got.reminders.append(reminder)
    save_reminders(got.reminders, path, got.unread)
    return reminder


def clear_reminder(reminder_id: str | None = None, path: Path | None = None) -> int:
    """Clear a specific reminder by ID, or all reminders if ID is None.

    Returns the number of reminders removed. Entries that are not reminders stay: nobody was shown them to clear.
    """
    path = path or _reminders_path()
    got = read_reminders(path)
    kept = [r for r in got.reminders if reminder_id is not None and r.id != reminder_id]
    removed = len(got.reminders) - len(kept)
    if removed:
        save_reminders(kept, path, got.unread)
    return removed


def unread_sentence(count: int) -> str:
    """How many entries could not be read as a reminder; "" for none."""
    if not count:
        return ""
    if count == 1:
        return "1 entry in the file could not be read as a reminder; it is kept as it was."
    return f"{count} entries in the file could not be read as a reminder; they are kept as they were."


def clear_and_say(reminder_id: str | None = None, path: Path | None = None) -> str:
    """Clear as ``clear_reminder`` does and say what was done and what stands."""
    path = path or _reminders_path()
    count = clear_reminder(reminder_id, path)
    got = read_reminders(path)
    tail = f" {unread_sentence(len(got.unread))}" if got.unread else ""
    if count:
        return f"Cleared {count} reminder(s).{tail}"
    if reminder_id is not None and got.reminders:
        n = len(got.reminders)
        return f"No reminder has the id {reminder_id}; {n} stand{'s' if n == 1 else ''}.{tail}"
    if reminder_id is not None:
        return f"No reminder has the id {reminder_id}; none stand.{tail}"
    return f"No reminders to clear.{tail}"


def get_pending(path: Path | None = None) -> list[Reminder]:
    """Get reminders that should be shown at session start.

    Non-sticky reminders: shown_count < 1 (show once, then auto-clear).
    Sticky reminders: always returned.
    """
    path = path or _reminders_path()
    reminders = load_reminders(path)
    return [r for r in reminders if r.sticky or r.shown_count < 1]


def mark_shown(reminder_ids: list[str] | None = None, path: Path | None = None) -> None:
    """Increment shown_count for given reminders and remove expired non-sticky ones.

    If reminder_ids is None, marks all pending reminders as shown.
    """
    path = path or _reminders_path()
    got = read_reminders(path)
    reminders = got.reminders
    if not reminders:
        return

    target_ids = set(reminder_ids) if reminder_ids else {r.id for r in reminders}
    for r in reminders:
        if r.id in target_ids:
            r.shown_count += 1

    # Remove non-sticky reminders that have been shown
    reminders = [r for r in reminders if r.sticky or r.shown_count < 1]
    save_reminders(reminders, path, got.unread)


# What ends a reminder the session start's clip printed as its beginning only: never shown whole, so never taken out.
BEGUN_TAIL = " … (recall_remind list)"

# The heading of the printed list, on one line: as format_for_session_start writes it, and as the clip does.
_HEADING = re.compile(r"(?:^| \| )Reminders(?: \((\d+); \d+ sticky; showing (\d+)\))?:")
# What follows the clip's list when it left reminders out, on one line.
_WITHHELD_NOTE = " | … (+"


def mark_written(pending: list[Reminder], written: str, path: Path | None = None) -> None:
    """Mark shown the reminders in *pending* that stand whole in the list in *written*, the text already written
    out and flushed.

    Call it after the write, never before: a write that fails leaves every reminder in the file. ``mark_shown``
    reads the file again and marks by id, so a reminder added meanwhile stays as it was. The list is walked from its
    heading in the order it was printed; one printed as its beginning is stepped over unmarked, and one the clip left
    out is passed by. A reminder's words elsewhere in the text, in a journal line or in another reminder, do not
    count: that one may be withheld.
    """
    shown = _on_one_line(written)

    def ends_part(at: int) -> bool:
        return at == len(shown) or shown.startswith(" | ", at)

    for heading in reversed(list(_HEADING.finditer(shown))):  # the list comes after what may quote one
        ids, at = [], heading.end()
        # Only the clip leaves reminders out, as many as its heading says, and its withheld note then ends the list.
        left_out = int(heading.group(1)) - int(heading.group(2)) if heading.group(1) else 0
        passed = False
        for r in pending:
            raw = "  " + _line(r)
            whole = " | " + _on_one_line(raw)
            # Of a reminder of several lines the clip keeps only those that open an item: printed, but not whole.
            short = " | " + _on_one_line("\n".join(part for part in raw.splitlines() if part.startswith("  - ")))
            # One that did not fit is printed as its beginning and BEGUN_TAIL: printed, but not whole.
            cut = shown.find(BEGUN_TAIL, at)
            if shown.startswith(whole, at):
                ids.append(r.id)
                at += len(whole)
            elif shown.startswith(short, at) and ends_part(at + len(short)):  # not the start of another's line
                at += len(short)
            elif shown.startswith(" | ", at) and cut > at and short[3:].startswith(shown[at + 3:cut]):
                at = cut + len(BEGUN_TAIL)
            elif left_out > 0:  # the clip left it out: the next one may stand here
                left_out -= 1
                passed = True
            else:
                break
        if passed and not shown.startswith(_WITHHELD_NOTE, at):
            ids = []  # not the clip's list
        if ids:  # an empty list would mark every reminder
            mark_shown(ids, path)
            return


def pop_pending(path: Path | None = None) -> list[Reminder]:
    """Get pending reminders and mark them shown in a single load-save cycle.

    Returns the pending reminders. Non-sticky ones are removed from disk;
    sticky ones have their shown_count incremented.
    """
    path = path or _reminders_path()
    got = read_reminders(path)
    reminders = got.reminders
    if not reminders:
        return []
    pending = [r for r in reminders if r.sticky or r.shown_count < 1]
    if not pending:
        return []
    # Mark shown
    pending_ids = {r.id for r in pending}
    for r in reminders:
        if r.id in pending_ids:
            r.shown_count += 1
    # Remove expired non-sticky
    reminders = [r for r in reminders if r.sticky or r.shown_count < 1]
    save_reminders(reminders, path, got.unread)
    return pending


def _line(r: Reminder) -> str:
    """A reminder as it is printed. Its text may hold line ends."""
    return f"- {'[sticky] ' if r.sticky else ''}{r.text} (id: {r.id})"


def _on_one_line(text: str) -> str:
    """*text* as ``recall startup --compact`` prints it, so a reminder of several lines is found in every form."""
    return " | ".join(part.strip() for part in text.splitlines() if part.strip())


def format_for_session_start(reminders: list[Reminder]) -> str:
    """Format pending reminders for hook output at session start."""
    if not reminders:
        return ""
    lines = ["Reminders:"]
    for r in reminders:
        lines.append("  " + _line(r))
    return "\n".join(lines)

"""Session journal — structured session logging with auto-extraction.

Storage: .synapt/recall/worktrees/<name>/journal.jsonl (per-worktree, append-only).
Each entry records what was done, key decisions, and next steps.
"""

from __future__ import annotations

import json
import logging
import os
import re
import subprocess
from dataclasses import dataclass, field, asdict, replace
from datetime import datetime, timezone
from pathlib import Path

from synapt.out_of_git import keep_out_of_git
from synapt.recall._transcript_line import read_entry, whole_signs
from synapt.recall.core import (
    project_index_dir,
    project_transcript_dir,
    project_transcript_dirs_any_root,
    project_worktree_dir,
)
from synapt.recall._llm_util import truncate_at_word as _tw

logger = logging.getLogger(__name__)

# New entries a plain consolidation waits for before it sends any; failed groups go whatever the number.
# It stands here, not in consolidate.py, so the command line can show it without loading that module.
MIN_NEW_ENTRIES = 3

# Paths that are always noise in journal file lists (checked after normalising to /)
_NOISE_PATH_SEGMENTS = ("/.claude/", "/private/tmp/")


def _norm(p: str) -> str:
    """Normalise path separators to forward slash for cross-platform comparison."""
    return p.replace("\\", "/")


_DRIVE = re.compile(r"/?([A-Za-z]):(?=/)|/([A-Za-z])(?=/)")


def _norm_drive(p: str) -> str:
    """Write the drive of a normalised Windows path one way: ``c:/x``, ``/c/x`` and ``/c:/x`` become ``C:/x``.

    ``/c/x`` is Git Bash's form. Only for a project that is itself on a drive letter: elsewhere ``/c/x`` is
    an ordinary folder.
    """
    return _DRIVE.sub(lambda m: (m[1] or m[2]).upper() + ":", p, count=1) if _DRIVE.match(p) else p


# --- Field collapse ----------------------------------------------------
#
# When a tool-call parameter's closing tag is dropped, the emitter consumes
# everything downstream into that parameter's value -- the following parameters
# *including their tags* and the invoke terminator.  The call still succeeds,
# so the trailing fields simply arrive empty and the entry reads as partially
# filled rather than malformed.  Nothing goes red anywhere.
#
# These literals cannot occur in ordinary prose, which makes the check
# deterministic rather than heuristic.  The alternative -- "warn when one field
# is long and the next is empty" -- false-positives on a legitimately empty
# field, and a check that cries wolf gets ignored.
COLLAPSE_SIGNATURES: tuple[str, ...] = (
    "</focus>",
    "</done>",
    "</decisions>",
    "</next_steps>",
    "</invoke>",
    "<parameter name=",
    # Shape C (real store, 2026-08-26): every closing tag dropped, so sibling
    # fields arrive as BARE OPENING tags inside the unclosed value.  Exact,
    # case-sensitive field names only; "<donee>" or "<Done>" do not match.
    "<focus>",
    "<done>",
    "<decisions>",
    "<next_steps>",
)

# The journal fields a collapse can carry, in schema order.
_TEXT_FIELDS = ("focus", "done", "decisions", "next_steps")

_HEAD_BOUNDARY = re.compile(r"</(?:focus|done|decisions|next_steps)>")

# Both shapes found in real stored data:
#   <parameter name="next_steps">VALUE</next_steps>
#   <next_steps>VALUE</next_steps>
_SEGMENT = re.compile(
    r'<parameter\s+name="(?P<pname>[a-z_]+)"\s*>(?P<pval>.*?)</(?P=pname)>'
    r"|<(?P<tag>[a-z_]+)>(?P<tval>.*?)</(?P=tag)>",
    re.DOTALL,
)

# Shape C: an opening field tag with no closer; the value runs to the next
# opening field tag or the end of the text.
_BARE_OPENER = re.compile(
    r"<(?P<name>focus|done|decisions|next_steps)>(?P<val>.*?)(?=<(?:focus|done|decisions|next_steps)>|\Z)",
    re.DOTALL,
)


class JournalFieldCollapse(ValueError):
    """A journal field carries tool-call markup from an unclosed parameter."""


def is_collapsed(text: object) -> bool:
    """True if *text* carries a tool-call parameter tag."""
    return isinstance(text, str) and any(sig in text for sig in COLLAPSE_SIGNATURES)


def recover_collapsed(text: str) -> tuple[str, dict[str, list[str]]]:
    """Split a collapsed value back into its parts.

    Returns ``(head, swallowed)`` where *head* is the value the field was
    actually meant to carry and *swallowed* maps field name to the values that
    were consumed into it.  Clean text recovers to itself with no swallowed
    fields, so this is safe to call unconditionally.

    Recovery rather than truncation is deliberate: the swallowed text is real
    work somebody wrote.  Cutting at the tag would satisfy a "no markup
    remains" check while silently discarding it.
    """
    if not is_collapsed(text):
        return text, {}

    boundary = _HEAD_BOUNDARY.search(text)
    if boundary:
        head, remainder = text[: boundary.start()], text[boundary.end():]
    else:
        # No named closing tag -- only a stray "</invoke>" or an opening
        # parameter tag.  Cut at the first signature we can find.
        cut = min(text.find(s) for s in COLLAPSE_SIGNATURES if s in text)
        head, remainder = text[:cut], text[cut:]

    swallowed: dict[str, list[str]] = {}
    for match in _SEGMENT.finditer(remainder):
        name = match.group("pname") or match.group("tag")
        value = match.group("pval") if match.group("pname") else match.group("tval")
        if name not in _TEXT_FIELDS:
            continue
        value = (value or "").strip()
        if value:
            swallowed.setdefault(name, []).append(value)
    if not swallowed:
        # Shape C: bare openers, no closers.  Each field runs from its opening
        # tag to the next opening tag (or the end).
        for match in _BARE_OPENER.finditer(remainder):
            value = match.group("val").strip()
            if value:
                swallowed.setdefault(match.group("name"), []).append(value)
    return head.strip(), swallowed


def _entry_collapses(entry: JournalEntry) -> list[tuple[str, str]]:
    """Return ``(field_name, value)`` for every collapsed value on *entry*."""
    found: list[tuple[str, str]] = []
    for name in _TEXT_FIELDS:
        raw = getattr(entry, name, None)
        values = [raw] if isinstance(raw, str) else (raw or [])
        for value in values:
            if is_collapsed(value):
                found.append((name, value))
    return found


def split_journal_field(text: str) -> list[str]:
    """Split a journal field into items, preferring newlines over semicolons.

    Semicolons are ordinary punctuation in the prose these fields carry, so
    splitting on them silently fragments sentences and strips their subject --
    an entry that reads as terse notes rather than as damage. Newlines are how
    the fields are actually written, one item per line.

    Newline-first keeps every existing single-line caller working unchanged:
    with no newline present the semicolon behaviour is exactly what it was.
    """
    if "\n" in text:
        parts = text.split("\n")
    else:
        parts = text.split(";")
    return [item.strip() for item in parts if item.strip()]


def _served(values: list[str]) -> list[str]:
    """Drop collapsed values from anything about to be displayed.

    A collapsed value stays in the store -- it is the resolution marker that
    breaks the carry-forward loop -- but it is never shown to anyone.
    """
    return [v for v in values if not is_collapsed(v)]


def _filter_project_files(
    files: list[str] | set[str],
    project_root: str | None = None,
) -> list[str]:
    """Filter file paths to only include project-relevant files.

    Removes:
    - ~/.claude/ internals (plans, tool results, hooks, settings)
    - /private/tmp/ temp files
    - Absolute paths outside the project root (other projects)

    Relative paths are kept as-is (already project-scoped).
    Absolute paths under project_root are converted to relative.
    """
    if not project_root:
        project_root = str(Path.cwd())
    # Normalise to forward slashes for cross-platform prefix matching
    prefix = _norm(project_root).rstrip("/") + "/"
    on_drive = re.match(r"[A-Za-z]:/", prefix) is not None
    if on_drive:
        prefix = _norm_drive(prefix)

    result: set[str] = set()
    for fp in files:
        if not fp or fp.isspace():
            continue
        norm_fp = _norm(fp)
        # Skip known noise paths
        if any(seg in norm_fp for seg in _NOISE_PATH_SEGMENTS):
            continue
        # Relative paths are already project-scoped (no leading / or drive letter).
        # From Python 3.13 on, isabs on Windows is False for "/c/Users/me/x.py",
        # which has no drive letter, so the leading slash is asked for as well.
        if on_drive:
            norm_fp = _norm_drive(norm_fp)
        if not (os.path.isabs(fp) or norm_fp.startswith("/") or (on_drive and norm_fp[1:3] == ":/")):
            result.add(fp)
            continue
        # Absolute paths: keep only if under project root
        if norm_fp.startswith(prefix):
            result.add(norm_fp[len(prefix):])
        # else: absolute path outside project — skip
    return sorted(result)


def _journal_path(project_dir: Path | None = None) -> Path:
    """Return path to journal.jsonl for this worktree.

    Journal is per-worktree — each worktree tracks its own session history.
    Lives at ``<main>/.synapt/recall/worktrees/<name>/journal.jsonl``.
    """
    return project_worktree_dir(project_dir) / "journal.jsonl"


# Bytes of sibling journals one wake may read. On the largest measured root (42
# siblings, the two largest ~6.6 MiB) 8 MiB names all 40 at ~54 ms warm; 1 and 4
# MiB check none, since the newest sibling is usually one of the two large ones.
NEWER_JOURNAL_READ_CAP = 8 << 20


@dataclass(frozen=True)
class NewerJournalNotChecked:
    """Siblings left unread because reading them would pass ``NEWER_JOURNAL_READ_CAP``."""

    count: int


def newer_journal_line(found: tuple[Path, str] | NewerJournalNotChecked | None) -> str | None:
    """The one wake line for a ``newer_journal_elsewhere`` result, shared by both wake paths."""
    if found is None:
        return None
    if isinstance(found, NewerJournalNotChecked):
        return f"newer journal: not checked, {found.count} sibling journals over the read bound"
    return f"newer journal at {found[0]} ({found[1]})"


def newer_journal_elsewhere(
    path: Path, newest: str | None
) -> tuple[Path, str] | NewerJournalNotChecked | None:
    """Name a sibling worktree journal under the same root holding an entry newer than *newest*.

    Read side only: the wake reads ``path`` (this cwd's worktree store), but a session
    started from another cwd on the same root writes to its own ``worktrees/<name>/``.
    Returns the newest such (path, timestamp), or None. Fails soft.

    *newest* None means nothing is shown (no floor); a *newest* that does not parse
    returns None, since no sibling can be judged newer than it. Siblings are read
    newest file-mtime first, and one whose mtime is not after the floor is skipped
    unread; this misses only an entry stamped later than its file's last write.
    Reading stops before passing ``NEWER_JOURNAL_READ_CAP`` bytes; if nothing newer
    was found by then, a ``NewerJournalNotChecked`` says how many were left unread.
    """
    unparsable = datetime.min.replace(tzinfo=timezone.utc)

    def _key(ts: str) -> float | None:
        # A zone-less value is UTC, as everywhere else journals are ordered.
        try:
            when = _timestamp_order(ts)
        except (TypeError, AttributeError):
            return None
        return None if when == unparsable else when.timestamp()

    floor = None
    if newest is not None:
        floor = _key(newest)
        if floor is None:
            return None
    best: tuple[float, Path, str] | None = None
    try:
        siblings = []
        for other in path.parent.parent.glob("*/journal.jsonl"):
            if other == path:
                continue
            try:
                st = other.stat()
            except OSError:
                continue
            siblings.append((st.st_mtime, st.st_size, other))
    except OSError:
        return None
    siblings.sort(key=lambda s: s[0], reverse=True)
    if floor is not None:
        siblings = [s for s in siblings if s[0] > floor]
    spent = 0
    for i, (_mtime, size, other) in enumerate(siblings):
        if spent + size > NEWER_JOURNAL_READ_CAP:
            if best is None:
                return NewerJournalNotChecked(len(siblings) - i)
            break
        spent += size
        try:
            entries = [e for e in _read_all_entries(other) if e.has_content()]
        except Exception:
            continue
        for entry in entries:
            when = _key(entry.timestamp)
            if when is None or (floor is not None and when <= floor):
                continue
            if best is None or when > best[0]:
                best = (when, other, entry.timestamp)
    return None if best is None else (best[1], best[2])


@dataclass
class JournalEntry:
    """One session's journal entry."""

    timestamp: str  # ISO 8601
    session_id: str = ""
    branch: str = ""
    focus: str = ""  # What this session was about
    done: list[str] = field(default_factory=list)  # What got accomplished
    decisions: list[str] = field(default_factory=list)  # Key decisions made
    next_steps: list[str] = field(default_factory=list)  # What to do next session
    files_modified: list[str] = field(default_factory=list)
    git_log: list[str] = field(default_factory=list)  # Recent commits
    auto: bool = False       # True if synthesized at build time
    enriched: bool = False   # True if LLM-enriched
    griptree: str = ""       # Agent's griptree identity (e.g., "synapt/synapt")
    agent_id: str = ""       # Agent's stable identity (e.g., "apollo-001"); empty
                             # when only a session-scoped fallback is available —
                             # the session id lives in session_id, never here.
    repair: bool = False     # True if written by repair_journal

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> JournalEntry:
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})

    def has_content(self) -> bool:
        """True if the entry has any user-provided or auto-extracted content."""
        return bool(
            self.focus or self.done or self.decisions or self.next_steps
            or self.files_modified
        )

    def has_rich_content(self) -> bool:
        """True if entry has semantic content beyond just file paths."""
        return bool(self.focus or self.done or self.decisions or self.next_steps)


def append_entry(
    entry: JournalEntry,
    path: Path | None = None,
    allow_collapsed: bool = False,
) -> Path:
    """Append a journal entry to the JSONL file.

    Uses exclusive file locking to prevent interleaved writes
    when multiple processes append concurrently (e.g., background enrich
    + SessionEnd hook).

    Raises :class:`JournalFieldCollapse` if any text field carries tool-call
    markup.  This is the single write point, so no caller can bypass it.
    Refusing beats accepting: a collapsed value that lands in ``next_steps``
    can never be matched by a ``done`` item, so carry-forward re-injects it
    every session and it becomes immortal.  The caller still holds the content
    and can resend it correctly; the store cannot un-replicate it later.

    *allow_collapsed* exists for :func:`repair_journal`, whose corrective entry
    must reference the original text verbatim to mark it resolved.
    """
    if not allow_collapsed:
        collapses = _entry_collapses(entry)
        if collapses:
            field, value = collapses[0]
            sig = next(s for s in COLLAPSE_SIGNATURES if s in value)
            raise JournalFieldCollapse(
                f"journal field {field!r} carries tool-call markup {sig!r} — an "
                f"unclosed parameter swallowed the fields after it, so the "
                f"trailing fields are empty rather than missing. Resend with "
                f"shorter field values."
            )
    path = path or _journal_path()
    # The first journal write can be what makes the store: keep it out of git, as a build or a hook does.
    store = next((p for p in path.parents if p.name == "recall" and p.parent.name == ".synapt"), None)
    if store is not None:
        keep_out_of_git(store)
    path.parent.mkdir(parents=True, exist_ok=True)
    from synapt.recall._filelock import write_line
    with _open_locked(path, "a+") as f:
        write_line(f, json.dumps(entry.to_dict()))
        # lock released on close
    return path


_LOOKS = 5


def _open_locked(path: Path, mode: str):
    """Open *path* and hold an exclusive lock on the file that is at *path* now.

    compact_journal renames a new file over the journal while it holds the
    lock on the old one.  A caller that was waiting for that lock wakes on a
    file no longer at *path*; whatever it writes there, or renames from it, is
    lost.  So after the lock comes a second look, and a stale file is closed
    and *path* opened again.

    The looks are bounded by ``_LOOKS``: some network and FUSE mounts give a
    new inode number at every stat, and a save that never returns is worse
    than the rare lost entry.  The last open is kept without a look, as before
    the looks existed, so a journal that vanished each time ends in the file
    that open made.  Where compaction does not rename (``_RENAME_OVER_OPEN``
    False) there is nothing to look for and the first open is kept.
    """
    from synapt.recall._filelock import lock_exclusive
    for look in range(_LOOKS):
        f = open(path, mode) if "b" in mode else open(path, mode, encoding="utf-8")
        try:
            lock_exclusive(f)
            if not _RENAME_OVER_OPEN or look == _LOOKS - 1:
                return f
            held, now = os.fstat(f.fileno()), os.stat(path)
        except FileNotFoundError:
            f.close()
            if not mode.startswith("a"):
                raise
            continue
        except BaseException:
            f.close()
            raise
        if (held.st_dev, held.st_ino) == (now.st_dev, now.st_ino):
            return f
        f.close()


def read_latest(path: Path | None = None, meaningful: bool = False) -> JournalEntry | None:
    """Read the most recent journal entry.

    If *meaningful* is True, skip auto-extracted entries that have no
    focus/done/decisions/next — these are noise from the SessionEnd hook.

    A *focus* alone does not qualify an ``auto=True`` entry (recall#937):
    ``auto_extract_entry`` derives focus from every session's first user
    message unconditionally, including a ``/clear``'s own harness markup or
    a coordinator's dispatch text captured as if it were the agent's own
    intent. Universal-presence fields carry no signal. A hand-written entry
    can still be "just a focus" and count — a human choosing to write only
    that down is a real, if thin, bridge; an auto-extractor doing the same
    on every session is not.
    """
    if not meaningful:
        entries = read_entries(path, n=1)
        return entries[0] if entries else None
    # Already deduped+sorted newest-first, so first with rich content wins
    for entry in read_entries(path, n=50):
        if entry.done or entry.decisions or entry.next_steps:
            return entry
        if entry.focus and not entry.auto:
            return entry
    return None


def read_previous_meaningful(
    current_session_id: str = "",
    path: Path | None = None,
) -> JournalEntry | None:
    """Read the most recent meaningful entry from a prior session.

    If *current_session_id* is provided, entries from the same session are
    skipped so repeated writes do not carry forward their own next steps.

    Same auto-focus-only exclusion as :func:`read_latest` (recall#937): this
    checks it locally rather than tightening ``has_rich_content()`` itself,
    which also gates the write path in ``cli.py``/``server.py`` and is left
    unchanged pending a separate look at whether it needs the same rule.
    """
    for entry in read_entries(path, n=50):
        if not entry.has_rich_content():
            continue
        if entry.auto and not (entry.done or entry.decisions or entry.next_steps):
            continue
        if current_session_id and entry.session_id == current_session_id:
            continue
        return entry
    return None


def read_entries(path: Path | None = None, n: int = 5) -> list[JournalEntry]:
    """Read the last N journal entries (most recent first).

    Deduplicates by session_id (keeps the newest manual/auto entry; richness
    breaks an exact-timestamp tie)
    and sorts by timestamp descending. Does NOT assume the file is
    chronologically ordered.
    """
    path = path or _journal_path()
    if not path.exists():
        return []
    raw = _read_all_entries(path)
    deduped = _dedup_entries(raw)
    deduped.sort(key=lambda e: _timestamp_order(e.timestamp), reverse=True)
    return deduped[:n]


def _read_all_entries(path: Path) -> list[JournalEntry]:
    """Read every entry from a journal JSONL file."""
    return _parse_journal_bytes(path.read_bytes())[0]


def _entry_richness(entry: JournalEntry) -> tuple:
    """Score an entry for dedup ranking.

    Manual entries still beat auto-extracted stubs, but within either class the
    newest write wins before field count. A resumed runtime can reuse a session
    id: letting an older, richer entry win there retains completed work and
    hides the current entry's next steps, which are the continuity handoff.

    Returns a tuple that sorts higher for the retained entry:
    (not auto, normalized timestamp, rich field count).
    """
    rich_count = sum(bool(f) for f in (entry.focus, entry.done, entry.decisions, entry.next_steps))
    return (not entry.auto, _timestamp_order(entry.timestamp), rich_count)


def _timestamp_order(timestamp: str) -> datetime:
    """Return a deterministic chronological ordering key for a journal timestamp.

    Offset-aware values are normalized to UTC. Legacy offset-naive values are
    interpreted as UTC because their original timezone is not recoverable from
    disk. An unparseable legacy value sorts before any parseable timestamp so
    it cannot displace a known newer journal entry.
    """
    if timestamp.endswith("Z"):
        timestamp = f"{timestamp[:-1]}+00:00"
    try:
        parsed = datetime.fromisoformat(timestamp)
    except ValueError:
        return datetime.min.replace(tzinfo=timezone.utc)
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    try:
        return parsed.astimezone(timezone.utc)
    except OverflowError:
        return datetime.min.replace(tzinfo=timezone.utc)


def _dedup_entries(entries: list[JournalEntry]) -> list[JournalEntry]:
    """Keep the highest-priority entry per session_id.

    Priority: non-auto > auto, then newest timestamp, then most rich fields
    (focus/done/decisions/next_steps).
    Entries without a session_id are kept as-is.
    """
    best: dict[str, JournalEntry] = {}
    no_sid: list[JournalEntry] = []
    for entry in entries:
        if not entry.session_id:
            no_sid.append(entry)
            continue
        existing = best.get(entry.session_id)
        if existing is None or _entry_richness(entry) > _entry_richness(existing):
            best[entry.session_id] = entry
    return list(best.values()) + no_sid


def _compact_for_storage(
    entries: list[JournalEntry], lost: list[str] | None = None,
) -> list[JournalEntry]:
    """Choose which entries journal.jsonl keeps on disk.

    Storage is not the read view. :func:`_dedup_entries` serves one entry per
    session because the newest write's next_steps are the handoff; storage keeps
    every manual entry, so a session's earlier checkpoints are not replaced by
    its later ones. Removed here, and only here:

    1. a row identical to an earlier row (an archive merge appends copies);
    2. an auto entry whose session has a manual entry;
    3. in a session with only auto entries, every auto but the newest.

    Entries without a session_id follow rule 1 only.  *lost* holds, for each
    entry, what reading its line dropped or changed (see :func:`_lost_in_reading`);
    two rows are identical only when that is the same too.
    """
    seen_rows: set[str] = set()
    unique: list[JournalEntry] = []
    for i, entry in enumerate(entries):
        row = json.dumps(entry.to_dict(), sort_keys=True)
        if lost is not None:
            row += "\n" + lost[i]
        if row in seen_rows:
            continue
        seen_rows.add(row)
        unique.append(entry)

    has_manual = {e.session_id for e in unique if e.session_id and not e.auto}
    newest_auto: dict[str, JournalEntry] = {}
    for entry in unique:
        if entry.session_id and entry.auto and entry.session_id not in has_manual:
            existing = newest_auto.get(entry.session_id)
            if existing is None or _entry_richness(entry) > _entry_richness(existing):
                newest_auto[entry.session_id] = entry

    kept: list[JournalEntry] = []
    for entry in unique:
        if not entry.session_id or not entry.auto:
            kept.append(entry)
        elif newest_auto.get(entry.session_id) is entry:
            kept.append(entry)
    return kept


# Windows opens a file without the right to rename over it, and compact_journal
# holds the journal open while it renames, so there the rename is refused every
# time and compaction keeps the in-place rewrite.
_RENAME_OVER_OPEN = os.name != "nt"


def compact_journal(path: Path | None = None) -> int:
    """Physically dedup and sort journal.jsonl.

    Reads all entries, removes exact duplicate rows and auto entries (see
    :func:`_compact_for_storage`; every manual entry is kept, so a session's
    checkpoints all survive), sorts chronologically, and writes the result to
    a second name that is renamed over the journal, so a stop leaves the old
    file or the new one, never half of one.  If the rename is refused the
    journal is left as it was and 0 is returned.  A second file left by a
    stopped tidy is taken away by the next one, under the lock, even when
    that one has nothing to remove.

    On Windows the journal is still rewritten in place (see
    ``_RENAME_OVER_OPEN``), so a stop there can still cut it short.

    Holds an exclusive lock on the journal file itself for the whole
    read-dedup-rename cycle, so concurrent append_entry calls block and
    cannot sneak in entries that would be silently dropped; see
    :func:`_open_locked` for the waiters that wake on the renamed-over file.

    A line that cannot be read is kept as it was, after the good ones (see
    :func:`_parse_journal_bytes`); it never causes a rewrite on its own and is
    never counted as removed.

    Note: entries with session_id="" are removed only when they are an exact
    copy of an earlier row; they are never collapsed by session.

    Returns the number of duplicate entries removed.
    """
    path = path or _journal_path()
    if not path.exists():
        return 0
    # All concurrent append_entry callers flock the same path and will block
    # until we close this fd, which is after the rename.
    try:
        f = _open_locked(path, "r+")
    except FileNotFoundError:
        return 0
    with f:
        # A tidy stopped between writing the second file and renaming it
        # leaves a whole copy of the journal there; take it away now, under
        # the lock, so it is never the file of a tidy still holding it.  On
        # Windows no tidy writes one, but one carried over is taken too.
        real = Path(os.path.realpath(path))
        half = real.with_name(f".{real.name}.tmp")
        try:
            half.unlink(missing_ok=True)
        except OSError:
            pass
        # Check for empty file AFTER acquiring the lock.  stat() before open()
        # is a TOCTOU race: a concurrent append_entry could write between the
        # stat() and the flock(), causing us to miss newly written entries.
        # seek(0, 2) in text mode is CPython/POSIX-specific (delegates to the
        # underlying binary fd's seek, well-defined on POSIX).  Not guaranteed
        # by the Python language spec but reliable on all supported platforms
        # (macOS/Linux, CPython ≥ 3.9).
        if f.seek(0, 2) == 0:  # seek to EOF; position 0 means file is empty
            return 0
        f.seek(0)  # reset to start for reading
        # Read bytes, not text: a line that is no UTF-8 must not stop the
        # whole tidy, and it has to go back into the file as it was.
        entries, damaged, own = _parse_journal_bytes(f.buffer.read())
        deduped = _compact_for_storage(
            entries, [_lost_in_reading(e, line) for e, line in zip(entries, own)])
        removed = len(entries) - len(deduped)
        if removed == 0:
            return 0
        deduped.sort(key=lambda e: _timestamp_order(e.timestamp))
        # A kept entry goes back as its own line: a value read as empty, or a
        # key this version does not know, is not the reader's to drop.
        # By id(): this holds only while _compact_for_storage hands back the
        # entry objects it was given, never copies of them.
        line_of = {id(entry): line for entry, line in zip(entries, own)}
        text = b"".join(line_of[id(entry)] + b"\n" for entry in deduped)
        # A line the reader could not read is kept, byte for byte, after the
        # good ones and in the order it had among the damaged.  Every reader
        # sorts what it reads, so where it stands changes nothing it shows.
        data = text + b"".join(line + b"\n" for line in damaged)
        if not _RENAME_OVER_OPEN:
            f.buffer.seek(0)
            f.buffer.truncate(0)
            f.buffer.write(data)
            f.buffer.flush()
            return removed
        # The lock on f is the lock _replace_text asks for: every compaction
        # holds it on the file at path, so the second name has one writer.
        # Bytes, not text: a damaged line may be no UTF-8.
        from synapt.recall.archive import _replace_text
        try:
            _replace_text(path, data)
        except OSError:
            half.unlink(missing_ok=True)
            return 0
    return removed


def _parse_journal_bytes(
    raw: bytes,
) -> tuple[list[JournalEntry], list[bytes], list[bytes]]:
    """Split a journal's bytes into the entries read and the lines that could not be.

    A damaged line is one that is no strict UTF-8, no JSON, JSON but no object,
    or an object JournalEntry will not take: a needed field missing, a time
    that is not text, or a session that is a list or an object (the readers
    sort by the time and hash the session).  Any other wrong type is read: a
    text where a list belongs is a list of that text, an item of a list that is
    not text is dropped, and every other wrong value, null among them, is the
    field's empty value; a flag is true only when it is true.  Half of an
    emoji that stands alone is read as U+FFFD (see
    :func:`_journal_line_object`).  A damaged line comes back as it stood,
    without its line end; blank lines are dropped.  The third list holds
    each entry's own line, in the order of the entries.
    """
    entries: list[JournalEntry] = []
    damaged: list[bytes] = []
    own: list[bytes] = []
    for line in raw.split(b"\n"):
        if not line.strip():
            continue
        entry = _journal_line_entry(line)
        if entry is None:
            damaged.append(line)
        else:
            entries.append(entry)
            own.append(line)
    return entries, damaged, own


def damaged_line_numbers(path: Path) -> list[int]:
    """The numbers of the lines of the journal at *path* that it cannot read (see :func:`_parse_journal_bytes`)."""
    return [number for number, line in enumerate(path.read_bytes().split(b"\n"), 1)
            if line.strip() and _journal_line_entry(line) is None]


def _journal_line_entry(line: bytes) -> JournalEntry | None:
    """The entry on one journal line that is not blank, or None when it is damaged (see :func:`_parse_journal_bytes`)."""
    d = _journal_line_object(line)
    try:
        if d is None:
            raise TypeError("not an object")
        entry = JournalEntry.from_dict(d)
        if not isinstance(entry.timestamp, str):
            raise TypeError("timestamp is not text")
        if isinstance(entry.session_id, (list, dict)):
            raise TypeError("session_id cannot be one")
        for name, kind in _JOURNAL_FIELD_TYPES.items():
            value = getattr(entry, name)
            if kind is list and isinstance(value, str):
                setattr(entry, name, [value])
            elif not isinstance(value, kind):
                setattr(entry, name, kind())
            elif kind is list and not all(isinstance(v, str) for v in value):
                # Recall writes text here and the readers join, strip and
                # split the items, so an item that is not text is dropped.
                setattr(entry, name, [v for v in value if isinstance(v, str)])
        for name in ("auto", "enriched", "repair"):
            setattr(entry, name, _journal_flag(getattr(entry, name)))
    except TypeError:
        return None
    return entry


def _journal_flag(value: object) -> bool:
    """A flag (auto, enriched, repair) as the journal reads it.

    Only true is true.  Any other value, the text "false" among them, is
    false, the empty value every field of a wrong type is read as: an entry
    whose auto flag cannot be read counts as written by a person, so the tidy
    keeps it.
    """
    return value is True


# The type each journal field is read as.  The flags (auto, enriched, repair)
# are read by :func:`_journal_flag`.
_JOURNAL_FIELD_TYPES = {
    "timestamp": str, "session_id": str, "branch": str, "focus": str,
    "griptree": str, "agent_id": str, "done": list, "decisions": list,
    "next_steps": list, "files_modified": list, "git_log": list,
}


def _lost_in_reading(entry: JournalEntry, line: bytes) -> str:
    """What reading *line* into *entry* dropped or changed, as one string.

    The keys JournalEntry does not know, and the values it read as something
    else (a wrong type).  A line written out with the defaults filled in loses
    nothing, so it is still a copy of the short line it came from.
    """
    d = _journal_line_object(line, whole=False) or {}
    fields = JournalEntry.__dataclass_fields__
    return json.dumps(
        {k: v for k, v in d.items() if k not in fields or getattr(entry, k) != v},
        sort_keys=True)


def _journal_line_object(line: bytes, whole: bool = True) -> dict | None:
    """The JSON object on one journal line, or None when the line holds none.

    None for a line that is no strict UTF-8, no JSON, JSON but no object, a
    number json will not convert (ValueError) or nesting too deep (RecursionError).
    Half of an emoji written alone as an escape ("\\ud83d") is read as U+FFFD,
    as a transcript line is (the readers hash, store and print the text); with
    *whole* false it is read as it stands, so two lines apart only in it differ.
    """
    try:
        text = line.decode("utf-8")
        d = json.loads(text)
        if whole:
            d = whole_signs(d, text)
    except (UnicodeError, json.JSONDecodeError, ValueError, RecursionError):
        return None
    return d if isinstance(d, dict) else None


def format_for_session_start(entry: JournalEntry) -> str:
    """Format a journal entry's key info for hook output at session start."""
    lines = []
    ts = entry.timestamp[:16]  # Trim to minute precision

    # Collapsed values stay in the store as resolution markers but are never
    # displayed — see _served().
    if entry.focus and not is_collapsed(entry.focus):
        lines.append(f"Last session ({ts}): {entry.focus}")

    # Open threads FIRST. This read is BOUNDED, so ordering is not taste here --
    # whatever leads consumes the window. Completed work is recoverable from git
    # and the board; an unrecorded open question is recoverable from nowhere.
    for label, items in (
        ("Next steps:", _served(entry.next_steps)),
        ("Decisions:", _served(entry.decisions)),
        ("Done:", _served(entry.done)),
    ):
        if items:
            lines.append(label)
            lines.extend(f"  - {item}" for item in items)

    return "\n".join(lines) if lines else ""


def format_entry_full(entry: JournalEntry) -> str:
    """Format a journal entry for display (journal --show)."""
    lines = [f"## {entry.timestamp[:16]}"]
    if entry.branch:
        lines.append(f"**Branch:** {entry.branch}")
    if entry.focus and not is_collapsed(entry.focus):
        lines.append(f"**Focus:** {entry.focus}")
    # Same order as the session-start read. This surface is unbounded, so the
    # ordering is not forced here -- but two surfaces that teach different
    # priorities are their own defect, and a human reading top-down also stops.
    for heading, items in (
        ("\n### Next", _served(entry.next_steps)),
        ("\n### Decisions", _served(entry.decisions)),
        ("\n### Done", _served(entry.done)),
    ):
        if items:
            lines.append(heading)
            lines.extend(f"- {item}" for item in items)
    if entry.files_modified:
        lines.append(f"\n### Files ({len(entry.files_modified)})")
        for f in entry.files_modified[:15]:
            lines.append(f"- {f}")
        if len(entry.files_modified) > 15:
            lines.append(f"  ... and {len(entry.files_modified) - 15} more")
    if entry.git_log:
        lines.append("\n### Commits")
        for c in entry.git_log:
            lines.append(f"- {c}")
    return "\n".join(lines)


def format_write_confirmation(
    entry: JournalEntry,
    explicit_next_steps: list[str] | None = None,
    report: "CarryReport | None" = None,
) -> str:
    """Format a write response without conflating carried-forward work.

    Journal storage keeps unresolved prior next steps on the new entry so they
    remain visible next session.  The write response needs a clearer UX: steps
    supplied by the caller stay under ``Next``; unresolved prior steps are
    rendered under a separate carry-forward heading that, when a ``report`` is
    given, states what the filter did (carried / retired by done / withheld)
    and how to retire a carried step.
    """
    explicit_steps = [
        step.strip()
        for step in (explicit_next_steps or [])
        if step and step.strip()
    ]
    explicit_keys = {_step_key(step) for step in explicit_steps}
    if not explicit_keys:
        display_next: list[str] = []
        carried = [step for step in entry.next_steps if step and step.strip()]
    else:
        display_next = []
        carried = []
        for step in entry.next_steps:
            if not step or not step.strip():
                continue
            if _step_key(step) in explicit_keys:
                display_next.append(step)
            else:
                carried.append(step)

    text = format_entry_full(replace(entry, next_steps=display_next))
    parts = [text]
    if report is not None:
        # Always, zeros included: a filter that retired something and a filter
        # that had nothing to do must not render identically (recall#984).
        retired = f"{report.retired_by_done} retired by done"
        if report.retired_earlier:
            retired += f" ({report.retired_earlier} already retired earlier this session)"
        parts.append(f"\nCarry-forward: {report.carried} carried, {retired}, {report.withheld} withheld.")
    if carried:
        parts.append("\n### Carried Forward Next Steps")
        parts.extend(f"- {step}" for step in carried)
        parts.append("To retire a carried step next time, list its exact text under done.")
    return "\n".join(part for part in parts if part)


# recall#984: a carried step carries its age, the carry is bounded, and the bound
# announces itself.  Retirement stays EXACT on purpose: a near-miss must never
# retire (a wrongly retired step is gone; a stale one is at least visible).
CARRY_LIMIT = 20
WITHHELD_PREFIX = "[carry bound]"
_STAMP_RE = re.compile(r"\s*\[carried since (\d{4}-\d{2}-\d{2})\]\s*$")


def strip_carry_stamp(step: str) -> tuple[str, str | None]:
    """Split ``"text [carried since YYYY-MM-DD]"`` into ``(text, date)``.

    Returns ``(step, None)`` when there is no stamp.
    """
    m = _STAMP_RE.search(step)
    if not m:
        return step.strip(), None
    return step[: m.start()].strip(), m.group(1)


def is_withheld_marker(step: str) -> bool:
    """True for the synthetic line that announces a bounded carry."""
    return step.strip().startswith(WITHHELD_PREFIX)


def _step_key(step: str) -> str:
    """Normalize a next-step string for exact matching (the age stamp is ignored,
    so ``done`` can name a carried step with or without its stamp; leading
    ``"- "`` bullets are also ignored, since the tool's own carry-forward
    response renders each carried step as ``f"- {step}"`` -- recall#984:
    copying that displayed line verbatim, exactly as the tool's own
    instruction says to, must not silently fail to retire because of a
    formatting artifact the tool itself introduced. Stripped REPEATEDLY, not
    once (recall#984 v2): a done item can already carry a bullet in storage
    (auto-extraction, or a copy-paste that included one), and the read-back
    renderers add another on top for display -- "- - <step>" -- so a single
    strip leaves one bullet behind and the match still fails."""
    bare, _ = strip_carry_stamp(step)
    bare = bare.strip()
    while bare.startswith("- "):
        bare = bare[2:]
    return " ".join(bare.split()).casefold()


@dataclass
class CarryReport:
    """What the carry-forward filter did, so a filter that removed nothing can
    say so instead of looking identical to one with nothing to remove."""

    carried: int = 0
    retired_by_done: int = 0  # steps THIS write's own ``done`` retired
    withheld: int = 0
    oldest_since: str | None = None
    # Steps only this session's EARLIER writes retired. Matched the same way (so a step retired minutes ago does not
    # come back) but reported apart: counting them as "retired by done" made write 2 re-claim write 1's work.
    retired_earlier: int = 0


def session_done_items(session_id: str, path: Path | None = None) -> list[str]:
    """Every ``done`` item this session has already written to the journal.

    The retirement predicate below sees only the CURRENT write's ``done``. That
    is enough when the previous entry comes from an earlier session, but not when
    this write skips its own session's entries -- ``read_previous_meaningful``
    does, by design, so that a session does not carry forward its own next steps.
    A step retired by write 1 is still present in the pre-session entry that
    write 2 compares against, so without this union write 2 resurrects it and the
    step keeps instructing the next session's reader. Reported by a client.

    The RAW entries are read, not ``read_entries``: that view dedupes to one
    entry per session, so the session's own earlier writes would be missing from
    it and the union would silently equal the newest entry -- the defect wearing
    the fix's clothes.
    """
    path = path or _journal_path()
    if not session_id or not path.exists():
        return []
    items: list[str] = []
    for entry in _read_all_entries(path):
        if entry.session_id != session_id:
            continue
        items.extend(entry.done or [])
    return items


def merge_carried_forward_with_report(
    current_next_steps: list[str],
    current_done: list[str],
    previous_entry: JournalEntry | None,
    same_session_done: list[str] | None = None,
) -> tuple[list[str], CarryReport]:
    """Merge unresolved prior-session next steps into the current entry.

    Carries forward prior next steps unless the current entry already includes
    them or marks them done (exact text, stamp ignored).  New next steps stay
    first; carried items append in the previous entry's order, each stamped
    ``[carried since YYYY-MM-DD]`` with the date of the entry it was first
    written in (an existing stamp is preserved, never refreshed).  At most
    ``CARRY_LIMIT`` carried items are kept; the rest are withheld and a final
    marker line says how many and the oldest date, so the truncation is visible.
    """
    report = CarryReport()
    merged = [
        step.strip()
        for step in current_next_steps
        if step and step.strip() and not is_collapsed(step) and not is_withheld_marker(step)
    ]
    seen = {_step_key(step) for step in merged}
    # Matching still uses the RAW done list: a collapsed value recorded there
    # by repair_journal is exactly what marks the original step resolved.
    done = {_step_key(item) for item in current_done if item and item.strip()}
    # Kept apart from ``done`` only for the REPORT: a step both lists name is this write's retirement.
    earlier = {_step_key(item) for item in (same_session_done or []) if item and item.strip()} - done
    done |= earlier
    # Plus what this session retired in its EARLIER writes: the
    # previous entry this write compares against is from before the session, so
    # without them a retirement made minutes ago is invisible and the step comes
    # back. One predicate, two sources -- never a second retirement rule.

    if not previous_entry or not previous_entry.next_steps:
        return merged, report

    origin_date = (previous_entry.timestamp or "")[:10]
    carried: list[tuple[str, str]] = []  # (stamped text, since)
    for step in previous_entry.next_steps:
        clean = step.strip()
        if not clean or is_withheld_marker(clean):
            # The marker describes the PREVIOUS carry; it is regenerated below.
            continue
        if is_collapsed(clean):
            # The replication vector: a malformed step can never appear in a
            # done list, so without this it rides forward every session.
            continue
        key = _step_key(clean)
        if key in seen:
            continue
        if key in done:
            if key in earlier:
                report.retired_earlier += 1
            else:
                report.retired_by_done += 1
            continue
        bare, since = strip_carry_stamp(clean)
        since = since or origin_date
        stamped = f"{bare} [carried since {since}]" if since else bare
        carried.append((stamped, since))
        seen.add(key)

    kept, withheld = carried[:CARRY_LIMIT], carried[CARRY_LIMIT:]
    merged.extend(text for text, _ in kept)
    report.carried = len(kept)
    report.withheld = len(withheld)
    dates = sorted(d for _, d in carried if d)
    report.oldest_since = dates[0] if dates else None
    if withheld:
        oldest_withheld = min((d for _, d in withheld if d), default=None)
        marker = f"{WITHHELD_PREFIX} {len(withheld)} carried steps withheld"
        if oldest_withheld:
            marker += f"; oldest since {oldest_withheld}"
        marker += "; recall_journal action=pending lists every unresolved step"
        merged.append(marker)
    return merged, report


def merge_carried_forward_next_steps(
    current_next_steps: list[str],
    current_done: list[str],
    previous_entry: JournalEntry | None,
) -> list[str]:
    """Back-compatible wrapper: the merged list only (see the ``_with_report`` form)."""
    merged, _ = merge_carried_forward_with_report(current_next_steps, current_done, previous_entry)
    return merged


def pending_next_steps(path: Path | None = None) -> list[str]:
    """Return unresolved next_steps from recent journal entries.

    Scans all next_steps across recent entries and returns those that
    have not appeared in any entry's ``done`` list.  Deduplicates by
    normalized key, preserving the most recent wording.
    """
    path = path or _journal_path()
    entries = read_entries(path, n=20)
    if not entries:
        return []

    # The retirement set comes from the RAW entries, never the deduped view above.
    # ``read_entries`` keeps only the NEWEST entry per session, so a ``done`` list
    # written by an earlier write in the same session is discarded and the
    # retirement it records becomes invisible -- the reader serves a step the
    # session retired, and the write that retired it reported doing so.
    # ``session_done_items`` reads the raw entries for exactly this reason; this is
    # its read-side twin, so a retirement made earlier in the session counts here
    # too.
    #
    # The window stays on SESSIONS, not on raw rows: the raw read is narrowed to the
    # sessions ``read_entries`` actually kept, so widening the done set does not
    # widen what counts as a recent session.
    #
    # ``next_steps`` below stay on the DEDUPED entries, deliberately: the newest
    # write's list is the handoff, so a step a newer same-session write dropped must
    # not come back through a raw union of next_steps.
    sessions = {entry.session_id for entry in entries}
    all_done: set[str] = set()
    for entry in _read_all_entries(path):
        if entry.session_id not in sessions:
            continue
        for item in entry.done:
            if item and item.strip():
                all_done.add(_step_key(item))

    # Collect all next_steps across entries (newest first), dedup by key
    seen: set[str] = set()
    pending: list[str] = []
    for entry in entries:
        for step in entry.next_steps:
            if not step or not step.strip():
                continue
            if is_collapsed(step):
                continue  # never serve tool-call markup
            if is_withheld_marker(step):
                continue  # the bound's own announcement is not a step
            key = _step_key(step)
            if key in all_done or key in seen:
                continue
            pending.append(step)
            seen.add(key)

    return pending


def repair_journal(path: Path | None = None, dry_run: bool = False) -> dict:
    """Recover content swallowed by collapsed fields, append-only.

    Appends ONE corrective entry that carries the recovered text in its proper
    fields and lists every collapsed value verbatim under ``done``.  That
    marking is not bookkeeping: ``done`` is the store's own "this is resolved"
    grammar, and it is what stops carry-forward from re-injecting a malformed
    step next session.  Nothing is rewritten or deleted — the original lines
    stay exactly as written.

    Returns a report; with *dry_run* the report is produced and nothing is
    written.
    """
    path = Path(path) if path else _journal_path()
    report = {
        "path": str(path),
        "root": "",
        "line_count": 0,
        "total_entries": 0,
        "contaminated_entries": 0,
        "repaired_entries": 0,
        "recovered_fields": {},
        "dry_run": dry_run,
    }
    if not path.exists():
        return report

    # Raw line count is reported alongside the parsed entry count on purpose.
    # Unparseable lines are skipped silently, so a store whose line count
    # exceeds its entry count has lost records that no other number reveals.
    with open(path, "rb") as f:
        report["line_count"] = sum(1 for line in f if line.strip())

    entries = _read_all_entries(path)
    report["total_entries"] = len(entries)

    # Everything a previous repair pass already accounted for.
    already = {
        _step_key(value)
        for entry in entries
        if entry.repair
        for value in entry.done
    }

    collapsed_values: list[str] = []
    recovered: dict[str, list[str]] = {}
    contaminated = 0
    for entry in entries:
        if entry.repair:
            continue
        hits = _entry_collapses(entry)
        if not hits:
            continue
        contaminated += 1
        for field, value in hits:
            if _step_key(value) in already:
                continue
            collapsed_values.append(value)
            head, swallowed = recover_collapsed(value)
            if head:
                recovered.setdefault(field, []).append(head)
            for name, values in swallowed.items():
                recovered.setdefault(name, []).extend(values)

    report["contaminated_entries"] = contaminated
    report["repaired_entries"] = len(collapsed_values)
    report["recovered_fields"] = {k: len(v) for k, v in recovered.items()}
    if dry_run or not collapsed_values:
        return report

    # The recovered text must itself be clean — a repair pass that injected
    # what the guard refuses would be laundering the contamination.
    def clean(name: str) -> list[str]:
        return [v for v in recovered.get(name, []) if not is_collapsed(v)]

    # Parsing a field is not recovering it (Atlas, r2 on v1 of shape C): the
    # report counted a swallowed <done> that this entry then never carried.
    # Every recovered field lands on the corrective entry's OWN surface for
    # that field. ``done`` keeps the contaminated values FIRST and verbatim --
    # they are the loop-breaking marker -- and the clean recovered done values
    # follow them. ``focus`` is a scalar, so recovered focus text is appended
    # to the repair's own focus rather than replacing it.
    focus = "Journal field-collapse repair"
    recovered_focus = clean("focus")
    if recovered_focus:
        focus += " (recovered focus: " + " | ".join(recovered_focus) + ")"
    corrective = JournalEntry(
        timestamp=datetime.now(timezone.utc).isoformat(),
        focus=focus,
        done=collapsed_values + clean("done"),
        decisions=clean("decisions"),
        next_steps=clean("next_steps"),
        repair=True,
    )
    append_entry(corrective, path, allow_collapsed=True)
    return report


def format_repair_report(report: dict) -> str:
    """Render a repair report — always naming the store it examined.

    The empty case is the one that needs the path most.  A bare "nothing to
    repair" is indistinguishable from having examined the wrong store, and
    that is not hypothetical: the command resolves its data root from the
    working directory, and a desk whose writes land under a different root
    gets a clean, confident, false report.  Naming the path turns an
    unfalsifiable claim into an auditable one.

    Line count is reported next to entry count because they can disagree:
    unparseable lines are skipped silently, so ``lines > entries`` is the only
    signal that records were dropped.
    """
    path = report.get("path") or "<no store>"
    root = report.get("root")
    where = f"{path}" if not root else f"{path}  [root {root}]"
    lines = report.get("line_count", 0)
    total = report.get("total_entries", 0)

    if not total:
        return f"{where}: 0 entries ({lines} lines) — nothing examined"

    counted = f"{total} entries / {lines} lines"
    if lines != total:
        counted += f" — {lines - total} unparseable line(s) skipped"

    bad = report.get("contaminated_entries", 0)
    if not bad:
        return f"{where}: {counted}, 0 contaminated"

    verb = "would recover" if report.get("dry_run") else "recovered"
    fields = report.get("recovered_fields") or {}
    return (
        f"{where}: {counted}, {bad} contaminated, "
        f"{verb} {report.get('repaired_entries', 0)} value(s) {fields}"
    ).rstrip()


def sweep_stores(root: Path | str, dry_run: bool = False) -> list[dict]:
    """Repair every per-worktree journal under *root*, naming each one.

    Returns one report per store.  A root holding no stores still returns a
    single report carrying the root, because "swept and found nothing" and
    "swept the wrong root" are otherwise the same sentence.
    """
    root = Path(root)
    reports: list[dict] = []
    for store in sorted((root / "worktrees").glob("*/journal.jsonl")):
        report = repair_journal(store, dry_run=dry_run)
        report["root"] = str(root)
        reports.append(report)
    if not reports:
        reports.append({
            "path": str(root / "worktrees"),
            "root": str(root),
            "line_count": 0,
            "total_entries": 0,
            "contaminated_entries": 0,
            "repaired_entries": 0,
            "recovered_fields": {},
            "dry_run": dry_run,
        })
    return reports


# How far extract_session_id will look before giving up. Modern transcripts
# carry the id on line 1; legacy ones within the first few dozen lines. The
# bound is generous for that and still O(1) in transcript size.
SESSION_ID_SCAN_MAX_LINES = 2000
SESSION_ID_SCAN_MAX_BYTES = 8_000_000


def _session_id_from_record(d: object) -> str:
    """The session id one transcript line carries, in every format met so far.

    * Claude Code, current: any record with a ``sessionId`` string — the
      first is a ``custom-title`` on line 1.
    * Claude Code, legacy: ``progress`` records (also ``sessionId``).
    * Codex archives: ``session_meta.payload.id``.
    """
    if not isinstance(d, dict):
        return ""
    if d.get("type") == "session_meta":
        payload = d.get("payload")
        sid = payload.get("id", "") if isinstance(payload, dict) else ""
        return sid if isinstance(sid, str) else ""
    sid = d.get("sessionId")
    return sid if isinstance(sid, str) else ""


def extract_session_id(
    path: Path | str,
    max_lines: int = SESSION_ID_SCAN_MAX_LINES,
    max_bytes: int = SESSION_ID_SCAN_MAX_BYTES,
) -> str:
    """Read the session id from a transcript, scanning a BOUNDED prefix.

    Returns "" when no line in the first *max_lines* lines / *max_bytes*
    bytes carries an id, or the file cannot be read.

    Why bounded, and why any-line: this used to accept only ``progress`` and
    ``session_meta`` records. Modern transcripts have neither — the id sits on
    line 1 in a ``custom-title`` record — so on 111 of 160 archived files the
    scan read the ENTIRE file (1.4 GB in one case) at every session start,
    returned "", never journaled the session, and did it all again next
    start. That is where the session-start hook's 60s timeout went. A miss
    that stops at the bound is the only kind that cannot become that.
    """
    seen_bytes = 0
    try:
        with open(path, "rb") as f:
            for n, line in enumerate(f, start=1):
                if n > max_lines:
                    break
                seen_bytes += len(line)
                if seen_bytes > max_bytes:
                    break
                line = line.strip()
                if not line:
                    continue
                sid = _session_id_from_record(read_entry(line))
                if sid:
                    return sid
    except OSError:
        pass
    return ""


def _transcript_sort_key(f: Path) -> tuple:
    """Sort key for transcript JSONL files: (mtime, name) descending.

    Wraps stat() in a try/except to guard against a TOCTOU race where a file
    is deleted between glob() and stat() — which would raise FileNotFoundError
    inside sorted().  Deleted files fall to the end of the sort (mtime=0.0).
    The filename tiebreaker makes the sort deterministic when two files share
    the same 1-second mtime granularity.
    """
    try:
        return (f.stat().st_mtime, f.name)
    except OSError:
        return (0.0, f.name)


def transcripts_newest_first(project: Path | None = None) -> list[Path]:
    """Every transcript file for the project (Claude Code and Codex), newest first."""
    project = (project or Path.cwd()).resolve()
    candidates: list[Path] = []

    for transcript_dir in project_transcript_dirs_any_root(project):
        candidates.extend(transcript_dir.glob("*.jsonl"))

    try:
        from synapt.recall.codex import discover_codex_sessions, list_codex_transcripts
        codex_dir = discover_codex_sessions()
        if codex_dir:
            candidates.extend(list_codex_transcripts(codex_dir, project_dir=project))
    except Exception:
        pass

    return sorted(candidates, key=_transcript_sort_key, reverse=True)


def latest_transcript_path(project: Path | None = None) -> str | None:
    """Find the most recently modified transcript file for the project."""
    jsonl_files = transcripts_newest_first(project)
    return str(jsonl_files[0]) if jsonl_files else None


def _get_branch(cwd: str) -> str:
    """Get current git branch name."""
    try:
        result = subprocess.run(
            ["git", "-C", cwd, "branch", "--show-current"],
            capture_output=True, text=True, timeout=5,
        )
        return result.stdout.strip()
    except Exception:
        return ""


def _get_recent_commits(cwd: str, n: int = 5) -> list[str]:
    """Get last N git commits as one-liners."""
    try:
        result = subprocess.run(
            ["git", "-C", cwd, "log", "--oneline", f"-{n}"],
            capture_output=True, text=True, timeout=5,
        )
        return result.stdout.strip().split("\n") if result.stdout.strip() else []
    except Exception:
        return []


class FolderFacts:
    """The branch, recent commits, griptree and agent id of one folder, each asked once, when first wanted.

    Each may start git, so a run that writes many entries hands one of these to every entry: the folder is the
    same for all of them. An answer that failed (git missing, failing or past its timeout) is kept as the empty
    answer it gave, not asked again.
    """

    def __init__(self, cwd: str):
        self.cwd = cwd
        self._answers: dict[str, object] = {}

    def _once(self, name: str, ask):
        if name not in self._answers:
            self._answers[name] = ask()
        return self._answers[name]

    def identity(self) -> tuple[str, str]:
        """(griptree, agent id); the agent id is empty unless it names a real agent."""
        return self._once("identity", _agent_identity)

    def branch(self) -> str:
        return self._once("branch", lambda: _get_branch(self.cwd))

    def recent_commits(self) -> list[str]:
        return list(self._once("log", lambda: _get_recent_commits(self.cwd)))


def _agent_identity() -> tuple[str, str]:
    """(griptree, agent id) from the channel system; what was found before an error is kept."""
    griptree = ""
    try:
        from synapt.recall.channel import _resolve_griptree, _agent_id
        griptree = _resolve_griptree()
        resolved = _agent_id()
        # A session-scoped fallback (s_xxxxxxxx) is what _agent_id() returns for
        # an unregistered session; it is NOT an agent identity. Storing it in
        # agent_id makes the row unattributable-by-agent while looking attributed.
        # The session is already captured in session_id, so record a real agent
        # identity or nothing. Same s_-is-session-shaped convention
        # the channel path uses for from_display (channel.py). _agent_id() itself
        # is untouched — channel presence legitimately uses the s_ ephemeral form.
        return griptree, "" if resolved.startswith("s_") else resolved
    except Exception:
        return griptree, ""  # Channel module may not be available


def auto_extract_entry(
    transcript_path: str | Path | None = None,
    cwd: str | None = None,
    *,
    folder: FolderFacts | None = None,
    unread_raises: bool = False,
) -> JournalEntry:
    """Build a journal entry by extracting context from the environment.

    Populates branch, files_modified, and git_log automatically.
    The focus/done/decisions/next fields are left empty for the model
    (or user) to fill via CLI flags or MCP tool.

    *folder*: the facts of *cwd*, handed in by a caller that writes only an
    entry with content, such as the session-start catch-up. They are then
    asked only for an entry with content, so a session that changed no
    project file starts no git. Without it they are asked every time.

    *unread_raises*: a transcript that is gone or cannot be read raises
    OSError (after the same warning) instead of giving an empty entry, so a
    caller that remembers empty answers can tell the two apart.
    """
    cwd = cwd or str(Path.cwd())
    now = datetime.now(timezone.utc)

    session_id = ""
    files_modified: list[str] = []

    # Parse transcript if available
    if transcript_path and Path(transcript_path).exists():
        files_set: set[str] = set()
        try:
            from synapt.recall.codex import is_codex_transcript, parse_codex_transcript

            if is_codex_transcript(Path(transcript_path)):
                chunks = parse_codex_transcript(Path(transcript_path))
                if chunks:
                    session_id = chunks[0].session_id
                for chunk in chunks:
                    files_set.update(chunk.files_touched)
            else:
                with open(transcript_path, "rb") as f:
                    for line in f:
                        d = read_entry(line)
                        if d is None:
                            continue
                        if not session_id:
                            session_id = _session_id_from_record(d)
                        if d.get("type") == "assistant":
                            for block in d.get("message", {}).get("content", []) or []:
                                if not isinstance(block, dict):
                                    continue
                                fp = block.get("input", {}).get("file_path", "") if isinstance(block.get("input"), dict) else ""
                                if fp:
                                    files_set.add(fp)
        except OSError as exc:  # the entry goes on without it, and a later start reads the file again
            logger.warning("journal: %s could not be read: %s", transcript_path, exc)
            if unread_raises:
                raise
            files_set = set()
        files_modified = _filter_project_files(files_set, project_root=cwd)
    elif transcript_path and unread_raises:
        raise FileNotFoundError(transcript_path)

    entry = JournalEntry(
        timestamp=now.isoformat(),
        session_id=session_id,
        files_modified=files_modified,
        auto=True,  # Auto-extracted; cleared if user adds rich content
    )
    if folder is None:
        folder = FolderFacts(cwd)
    elif not entry.has_content():
        return entry
    entry.griptree, entry.agent_id = folder.identity()
    entry.branch = folder.branch()
    entry.git_log = folder.recent_commits()
    return entry


def _read_all_session_ids(journal_path: Path) -> set[str]:
    """Read all session_ids from journal.jsonl."""
    ids: set[str] = set()
    if not journal_path.exists():
        return ids
    for line in journal_path.read_bytes().split(b"\n"):
        d = _journal_line_object(line)
        sid = d.get("session_id", "") if d else ""
        try:
            if sid:
                ids.add(sid)
        except TypeError:
            continue
    return ids


# In the folder's own store, beside its transcripts, not beside the journal: a root variable can send the journal to
# another store, and this file names this folder's transcripts. Not *.jsonl, so no reader of that folder (export,
# upload, sibling journals) takes it for a journal or a transcript.
GAVE_NOTHING_FILE = "catch-up-gave-nothing.txt"
_GAVE_NOTHING_HEADER = (
    b"# rule 1: transcripts the session-start catch-up read that gave no journal entry, "
    b"one JSON line each: [folder, path, size, mtime_ns]"
)


class GaveNothing:
    """The transcripts the session-start catch-up read for *folder* and that gave no entry, by size and time.

    A transcript is skipped while its size and time are those of a line; one that grows or is touched is read again.
    The answer belongs to the folder it was learned for: one store can be shared by several folders, and a
    transcript that changed nothing in one may have changed files in another. Lines are appended one at a time;
    when more than half of them are stale the file is written anew and renamed over the old one. Two starts at
    once can lose each other's lines (one more read later), never make a wrong one.

    The memory may never cost an entry or a start: a file that is missing, unreadable, torn, of another rule or
    not UTF-8 counts what it can and the rest is read; a failure to write turns it off for the run, quietly.
    """

    def __init__(self, path: Path, folder: str):
        self.path = path
        self.folder = folder
        self._mine: dict[tuple, bytes] = {}  # (path, size, mtime_ns) -> line, of this folder
        self._others: list[bytes] = []  # lines of other folders, kept as they are
        self._used: set[tuple] = set()
        self._added: list[bytes] = []
        self._lines = 0  # lines after the header, good or not
        self._torn = False  # the last line has no end: a write was cut
        self._renew = False  # no header of this rule: the next write starts a new file
        self._rewritten = False
        self._on = True
        try:
            data = path.read_bytes()
        except FileNotFoundError:
            self._renew = True
            return
        except OSError as exc:
            self._off(exc)
            return
        lines = data.split(b"\n")
        whole, self._torn = lines[:-1], lines[-1] != b""
        if not whole or whole[0].rstrip(b"\r") != _GAVE_NOTHING_HEADER:
            self._renew = True
            return
        for raw in whole[1:]:
            self._lines += 1
            try:
                row = json.loads(raw.decode("utf-8"))
            except (ValueError, RecursionError):
                continue
            if not (isinstance(row, list) and len(row) == 4 and all(isinstance(v, str) for v in row[:2])
                    and all(type(v) is int for v in row[2:])):
                continue
            if row[0] == folder:
                self._mine[tuple(row[1:])] = raw
            else:
                self._others.append(raw)

    def _off(self, exc: OSError) -> None:
        if self._on:
            logger.info("journal: catch-up memory %s not used: %s", self.path, exc)
        self._on = False

    def knows(self, transcript: Path, st: os.stat_result) -> bool:
        """True when *transcript*, at the size and time of *st*, was read for this folder and gave nothing."""
        key = (str(transcript), st.st_size, st.st_mtime_ns)
        if key in self._mine:
            self._used.add(key)
            return True
        return False

    def add(self, transcript: Path, st: os.stat_result) -> None:
        """Remember that *transcript*, at the size and time of *st* (taken before it was read), gave nothing."""
        if not self._on:
            return
        line = json.dumps([self.folder, str(transcript), st.st_size, st.st_mtime_ns]).encode("ascii")
        self._added.append(line)
        if self._renew:
            self._rewrite()
            return
        try:
            with open(self.path, "ab") as f:
                f.write((b"\n" if self._torn else b"") + line + b"\n")
            self._torn = False
        except OSError as exc:
            self._off(exc)

    def finish(self) -> None:
        """Write the file anew when more than half of its lines are stale, so it does not grow without end."""
        stale = self._lines - len(self._others) - len(self._used)
        if self._on and not self._rewritten and stale * 2 > self._lines + len(self._added):
            self._rewrite()

    def _rewrite(self) -> None:
        keep = self._others + [self._mine[key] for key in self._mine if key in self._used] + self._added
        tmp = self.path.with_name(f"{self.path.name}.{os.getpid()}.tmp")
        try:
            with open(tmp, "wb") as f:
                f.write(b"".join(line + b"\n" for line in [_GAVE_NOTHING_HEADER, *keep]))
            os.replace(tmp, self.path)  # closed first, for Windows
        except OSError as exc:
            try:
                tmp.unlink()
            except OSError:
                pass
            self._off(exc)
            return
        self._renew = self._torn = False
        self._rewritten = True


def synthesize_journal_stubs(
    sessions: dict,
    journal_path: Path | None = None,
    project_root: str | None = None,
) -> int:
    """Synthesize lightweight journal entries for sessions without one.

    Scans the session grouping for sessions that have no corresponding
    journal entry. For each, creates a stub with:
      - focus: first user message (turn 0)
      - files_modified: union of files_touched across all turns
      - auto=True tag for later LLM enrichment

    Args:
        sessions: dict mapping session_id → list of TranscriptChunks.
        journal_path: Path to journal.jsonl. Default: project journal path.
        project_root: Project root for filtering file paths. Default: cwd.

    Returns:
        Number of stubs synthesized.
    """
    from synapt.recall.scrub import strip_system_artifacts

    journal_path = journal_path or _journal_path()
    existing_ids = _read_all_session_ids(journal_path)

    count = 0
    for session_id, chunks in sorted(sessions.items()):
        if session_id in existing_ids:
            continue

        # Only consider transcript chunks (turn_index >= 0)
        transcript_chunks = [c for c in chunks if c.turn_index >= 0]
        if not transcript_chunks:
            continue

        # Find turn 0 for focus (strip system artifacts for already-indexed data)
        sorted_chunks = sorted(transcript_chunks, key=lambda c: c.turn_index)
        focus = ""
        for chunk in sorted_chunks:
            msg = strip_system_artifacts(chunk.user_text.strip())
            if msg:
                focus = _tw(msg, 200)
                break

        # Collect all files touched, filtering noise paths
        files_set: set[str] = set()
        for c in transcript_chunks:
            files_set.update(c.files_touched)
        files_modified = _filter_project_files(files_set, project_root=project_root)

        # Use earliest timestamp
        timestamp = min(
            (c.timestamp for c in transcript_chunks if c.timestamp),
            default="",
        )
        if not timestamp:
            continue

        entry = JournalEntry(
            timestamp=timestamp,
            session_id=session_id,
            focus=focus,
            files_modified=files_modified,
            auto=True,
        )
        if entry.has_content():
            append_entry(entry, journal_path)
            count += 1

    return count

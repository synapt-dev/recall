"""Scrubbed copies of transcripts in the archive, and what each copy was made from.

A scrubbed copy can be smaller than its original, so its size no longer tells whether the original
has grown. A small record beside each copy (``<name>.jsonl.source``) holds the size and time of the
original, and how much of it is already in the copy. Growth is judged by that record. When the part
that was read before is unchanged, only the new lines are scrubbed. A record that does not fit the
copy, because something else has written it since, counts as none.

An import, or an older version, can leave a copy that was not made from the original here. Then the
two are compared line by line, both scrubbed. One takes the place of the other only when it begins
with it; when they part, both are kept, the other one as ``<name>.other-<hash>.jsonl``.
"""

from __future__ import annotations

import glob
import hashlib
import json
import os
import re
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterable, Iterator

from synapt.recall._filelock import lock_exclusive
from synapt.recall.scrub import scrub_jsonl, scrub_line

RECORD_SUFFIX = ".source"
_FIELDS = ("size", "mtime_ns", "read_to", "sha256", "copy_size", "copy_to")
_BLOCK = 1 << 20
HOOK_SECONDS = 20.0


class CopyBudget:
    """How long an archive step may take when nobody asked for it, as in a hook.

    It is looked at between two files, so one file is always finished, and what is done is recorded.
    The next step goes on with the files that wait.
    """

    def __init__(self, seconds: float = HOOK_SECONDS):
        self.seconds = seconds
        self.waiting = 0
        self._end: float | None = None

    def allows(self) -> bool:
        """Whether one more file may be started. The clock starts with the first one."""
        now = time.monotonic()
        if self._end is None:
            self._end = now + self.seconds
        elif now >= self._end:
            self.waiting += 1
            return False
        return True

    def words(self) -> str:
        """One line about the files that wait, or nothing."""
        if not self.waiting:
            return ""
        return (f"{self.waiting} archived transcript(s) still wait to be scrubbed or updated; "
                "the next run goes on, and `synapt recall build` does them all.")


def _record_path(copy: Path) -> Path:
    return copy.with_name(copy.name + RECORD_SUFFIX)


def read_record(copy: Path) -> dict | None:
    """What *copy* was made from, or None when there is no readable record or it is not about this copy."""
    try:
        record = json.loads(_record_path(copy).read_text(encoding="utf-8"))
        now = copy.stat().st_size
    except (OSError, ValueError):
        return None
    if not isinstance(record, dict) or not all(
            isinstance(record.get(name), str if name == "sha256" else int) for name in _FIELDS):
        return None
    return record if record["copy_size"] == now else None


def original_size(copy: Path, copy_size: int) -> int:
    """The size of the original that *copy* holds: from the record, else the size of the copy itself."""
    record = read_record(copy)
    return record["size"] if record else copy_size


def _whole(line: bytes) -> bool:
    """Whether *line* is all there: it has its end, or it is JSON without one."""
    if line.endswith(b"\n"):
        return True
    try:
        json.loads(line)
    except ValueError:
        return False
    except RecursionError:
        return True  # nested too deep to tell, and to call it cut off could drop it for another file's line
    return True


def _same(one: bytes, other: bytes) -> bool:
    """Whether two lines say the same. An older version wrote every line anew, with other spaces."""
    if one.rstrip(b"\r\n") == other.rstrip(b"\r\n"):
        return True
    try:
        # as text and not as values, because Python holds 1 and true for equal
        return json.dumps(json.loads(one)) == json.dumps(json.loads(other))
    except (ValueError, RecursionError):
        return False


def _begins_with(file: Path, start: Path) -> bool:
    """Whether *file* begins with every line of *start*. Empty lines do not count, nor does an unfinished last one."""
    with open(file, "rb") as longer, open(start, "rb") as shorter:
        lines = filter(bytes.strip, longer)
        return all(_same(line, next(lines, b"")) or not _whole(line) for line in filter(bytes.strip, shorter))


def _keep_beside(file: Path, copy: Path) -> bool:
    """Keep the scrubbed *file*, which parts from *copy*, under a name of its own. False when it is held already."""
    others = sorted(copy.parent.glob(f"{glob.escape(copy.stem)}.other-*.jsonl"))
    if any(_begins_with(other, file) for other in others):
        return False
    target = next((other for other in others if _begins_with(file, other)), None)
    if target is None:
        digest = hashlib.sha256()
        with open(file, "rb") as stream:
            _pass_bytes(stream, file.stat().st_size, digest.update)
        target = copy.with_name(f"{copy.stem}.other-{digest.hexdigest()[:12]}.jsonl")
        print(f"  Two versions of {copy.name} part from each other. Both are kept, the second as {target.name}",
              file=sys.stderr)
    os.replace(file, target)
    return True


def _scrub_kept(copy: Path) -> None:
    """Scrub *copy* where it lies, and leave its time as it is."""
    stat = copy.stat()
    scrub_jsonl(copy)
    os.utime(copy, ns=(stat.st_atime_ns, stat.st_mtime_ns))


def scrub_again(copy: Path) -> None:
    """Scrub a copy with the patterns of today, for a rescrub. Its record goes on fitting it."""
    with _locked(copy):
        record = read_record(copy)
        _scrub_kept(copy)
        size = copy.stat().st_size
        if record and record["copy_size"] != size:
            _write_record(copy, {**record, "copy_size": size, "copy_to": 0, "read_to": 0})


def take_in(file: Path, copy: Path) -> bool:
    """Take a transcript from elsewhere, scrubbed. False when all of it is held here already."""
    # The second version there may be the first one here, so it is compared under the name of the talk itself.
    copy = copy.with_name(re.sub(r"(\.other-[0-9a-f]{12})+$", "", copy.stem) + ".jsonl")
    with _locked(copy), tempfile.TemporaryDirectory(dir=copy.parent, prefix=".take-in-") as beside:
        stat = file.stat()
        new = scrub_jsonl(file, Path(beside) / copy.name)
        os.utime(new, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        if copy.exists():
            if read_record(copy) is None:
                _scrub_kept(copy)
            if _begins_with(copy, new):
                return False
            if not _begins_with(new, copy):
                return _keep_beside(new, copy)
        os.replace(new, copy)
        return True


@contextmanager
def _locked(copy: Path) -> Iterator[None]:
    with open(copy.parent / ".copy.lock", "a", encoding="utf-8") as lock:
        lock_exclusive(lock)
        yield


@contextmanager
def _replacing(target: Path) -> Iterator:
    """A file beside *target* that takes its place when the block ends without an error."""
    fd, name = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.", suffix=".tmp")
    try:
        os.close(fd)
        with open(name, "wb") as out:
            yield out
        os.replace(name, target)
    finally:
        Path(name).unlink(missing_ok=True)


def _write_record(copy: Path, record: dict) -> None:
    with _replacing(_record_path(copy)) as out:
        out.write(json.dumps(record).encode("utf-8"))


def _pass_bytes(stream, count: int, *sinks) -> int:
    """Hand *count* bytes of *stream* to each sink. Returns how many there were."""
    done = 0
    while done < count and (block := stream.read(min(_BLOCK, count - done))):
        for sink in sinks:
            sink(block)
        done += len(block)
    return done


def _already_read(source: Path, record: dict | None):
    """The hash over the part of *source* that is in *copy* already, or None when it must be read anew."""
    if not record or not record["read_to"]:
        return None
    digest = hashlib.sha256()
    with open(source, "rb") as stream:
        _pass_bytes(stream, record["read_to"], digest.update)
    return digest if digest.hexdigest() == record["sha256"] else None


class _Held(Exception):
    """The copy that is there has all of the source, and more."""


def _copy(source: Path, copy: Path, record: dict | None) -> bool:
    """Write *copy* from *source*. False when a copy that came from elsewhere has all of it, and more."""
    from_elsewhere = copy.exists() and not (record and record["read_to"])
    if from_elsewhere:
        _scrub_kept(copy)
    stat = source.stat()  # before the read, so that what is written meanwhile counts as new next time
    digest = _already_read(source, record)
    read_to, copy_to = (record["read_to"], record["copy_to"]) if digest else (0, 0)
    digest = digest or hashlib.sha256()
    try:
        with _replacing(copy) as out:
            if copy_to:
                with open(copy, "rb") as old:
                    _pass_bytes(old, copy_to, out.write)
            end = copy_to
            with open(source, "rb") as stream:
                stream.seek(read_to)
                for raw in stream:
                    # surrogateescape: a byte that is no text goes through as it is and stops nothing
                    new = scrub_line(raw.decode("utf-8", "surrogateescape")).encode("utf-8", "surrogateescape")
                    out.write(new)
                    end += len(new)
                    if raw.endswith(b"\n"):  # a last line without an end may still grow, so it is read again
                        digest.update(raw)
                        read_to += len(raw)
                        copy_to = end
            out.flush()
            if from_elsewhere and not _begins_with(Path(out.name), copy):
                if _begins_with(copy, Path(out.name)):
                    raise _Held
                _keep_beside(copy, copy)
    except _Held:
        _write_record(copy, dict(size=stat.st_size, mtime_ns=stat.st_mtime_ns, read_to=0, sha256="",
                                 copy_size=copy.stat().st_size, copy_to=0))
        return False
    os.utime(copy, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    _write_record(copy, dict(size=max(stat.st_size, read_to), mtime_ns=stat.st_mtime_ns, read_to=read_to,
                             sha256=digest.hexdigest(), copy_size=end, copy_to=copy_to))
    return True


def _adopt(copy: Path) -> None:
    """Scrub a copy made before there were records, and record it. It has the size and time of its original."""
    stat = copy.stat()
    _scrub_kept(copy)
    _write_record(copy, dict(size=stat.st_size, mtime_ns=stat.st_mtime_ns, read_to=0, sha256="",
                             copy_size=copy.stat().st_size, copy_to=0))


def _holds(copy: Path, source: Path) -> bool:
    """Whether *copy* already has all it should have of *source*."""
    if not copy.exists():
        return False
    now = source.stat()
    # Equal size is not equal content: an edit can keep the length, and only the time shows it.
    if record := read_record(copy):
        return now.st_size < record["size"] or (
            now.st_size == record["size"] and now.st_mtime_ns <= record["mtime_ns"])
    there = copy.stat()
    return now.st_size == there.st_size and now.st_mtime_ns <= there.st_mtime_ns


def update_copy(source: Path, copy: Path) -> bool:
    """Bring the scrubbed *copy* up to *source*. True when it was written from the source.

    An unchanged source is skipped. A source shorter than what the copy was made from (cut by /clear,
    or replaced) never takes its place.
    """
    if read_record(copy) and _holds(copy, source):
        return False  # the usual case: nothing to write, so nothing to wait for
    with _locked(copy):
        record = read_record(copy)
        if _holds(copy, source):
            if record is None:
                _adopt(copy)
            return False
        return _copy(source, copy, record)


def _up_to_date(source: Path, copy: Path) -> bool:
    return bool(read_record(copy)) and _holds(copy, source)


def update_copies(pairs: Iterable[tuple[Path, Path]], budget: CopyBudget | None = None) -> list[Path]:
    """Bring each copy up to its source, all of them or as far as *budget* goes. Returns those written.

    With a budget, a copy that lacks something of its source goes before one that only waits to be
    scrubbed, and the newest first: the session that runs now does not wait behind old files.
    """
    if budget is not None:
        pairs = [pair for pair in pairs if not _up_to_date(*pair)]
        pairs.sort(key=lambda pair: (_holds(pair[1], pair[0]), -pair[0].stat().st_mtime_ns))
    return [copy for source, copy in pairs
            if (budget is None or budget.allows()) and update_copy(source, copy)]

"""Seal CLOSED transcript sessions of a project dir into a content-addressed
pack + idx under the store, per the packfile design's working-first proof
(steps 1-3), promoted to a shipped verb.

No dictionary, no blob dedupe, no live-session slicing -- the same scope as
the proof. Loose bytes are NEVER truncated or deleted by this module; a pack
is an additional, verifiable receipt over bytes that still exist on disk.

Streaming throughout: sealing reads a session in fixed-size chunks (never
``Path.read_bytes()``), so a multi-GB transcript never loads whole into
memory. Verification streams the compressed member straight off disk through
``_BoundedFileReader`` rather than materializing it whole before
decompressing, for the same reason.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import zlib
from dataclasses import dataclass, field
from pathlib import Path

from synapt.recall._filelock import lock_exclusive, write_line

CHUNK_SIZE = 1 << 20  # 1 MiB streaming read/compress chunk

PACK_DIRNAME = "pack"
PACK_FILENAME = "sessions.pack"
IDX_FILENAME = "sessions.idx.jsonl"


def pack_dir(index_dir: Path) -> Path:
    return index_dir / PACK_DIRNAME


def pack_path(index_dir: Path) -> Path:
    return pack_dir(index_dir) / PACK_FILENAME


def idx_path(index_dir: Path) -> Path:
    return pack_dir(index_dir) / IDX_FILENAME


class _BoundedFileReader:
    """A read-only file-like view onto at most ``limit`` bytes read from
    ``f`` starting at its current position. Handed to ``GzipFile`` so
    verification streams the compressed member straight off disk instead of
    materializing it whole in memory first -- the earlier form
    (``f.read(compressed_length)`` into a ``BytesIO``) held the ENTIRE
    compressed member in memory before decompression ever started, which
    defeated the "streaming throughout" claim for any large member (measured:
    a 25.2 MB peak against a 21.7 MB compressed member). ``GzipFile`` only
    ever calls ``.read(size)`` on its ``fileobj``, so this is sufficient."""

    def __init__(self, f, limit: int) -> None:
        self._f = f
        self._remaining = limit

    def read(self, size: int = -1) -> bytes:
        if self._remaining <= 0:
            return b""
        if size < 0 or size > self._remaining:
            size = self._remaining
        data = self._f.read(size)
        self._remaining -= len(data)
        return data


@dataclass(frozen=True)
class SealReceipt:
    session_id: str
    sha256: str
    raw_length: int
    compressed_length: int
    line_count: int
    pack_offset: int
    verified: bool


@dataclass
class SealResult:
    receipts: list[SealReceipt] = field(default_factory=list)
    skipped_already_packed: list[str] = field(default_factory=list)
    total_raw_bytes: int = 0
    total_compressed_bytes: int = 0

    @property
    def sealed_count(self) -> int:
        return len(self.receipts)


def read_idx(index_dir: Path) -> list[dict]:
    """Every row currently in this index's pack idx, oldest first. Empty
    list (never an error) when no pack has been sealed yet."""
    p = idx_path(index_dir)
    if not p.exists():
        return []
    rows = []
    with p.open("rb") as f:
        for number, line in enumerate(f, 1):
            # Skipping a damaged row would hide its packed session: a seal
            # would pack it again and a lookup would say it is not packed.
            row = _parse_idx_line(line)
            if row is _BLANK:
                continue
            if row is None:
                raise PackIndexDamaged(
                    f"line {number} of {p} is damaged and cannot be read; "
                    f"the packed sessions are not touched, so keep the pack "
                    f"folder as it is and run `synapt recall pack repair` "
                    f"to see what can be mended"
                )
            rows.append(row)
    return rows


_BLANK = object()


def _parse_idx_line(line: bytes):
    """The row on one idx line, ``_BLANK`` for an empty line, or None when
    the line cannot be read: cut JSON, a cut inside a letter, not a row."""
    line = line.strip()
    if not line:
        return _BLANK
    try:
        row = json.loads(line.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    return row if _row_shape_ok(row) else None


def _row_shape_ok(row) -> bool:
    """A row has its five fields: two strings and three whole numbers of
    nought or more (True and False are not numbers here), the offset below
    2**63, past which no file can seek. Every writer (seal, fetch, repair)
    has always written all five."""
    if not isinstance(row, dict):
        return False
    if not all(isinstance(row.get(k), str) for k in ("session_id", "sha256")):
        return False
    return all(type(row.get(k)) is int and row[k] >= 0
               for k in ("pack_offset", "compressed_length", "raw_length")) and row["pack_offset"] < 2**63


def _file_name_ok(session_id: str) -> bool:
    """Whether a session id can be a file name in one folder."""
    return session_id not in ("", ".", "..") and "/" not in session_id and "\\" not in session_id


def _append_idx_row(idx_file: Path, row: dict) -> None:
    """Append one row under the idx lock, to the idx that is at its path once
    the lock is held: a repair renames a new idx over the one a waiter
    opened."""
    from synapt.recall.journal import _open_locked

    with _open_locked(idx_file, "a+") as f:
        # a repair that ran between this member's pack write and this lock
        # may have made its row already
        f.seek(0)
        for line in f.buffer.read().split(b"\n"):
            held = _parse_idx_line(line)
            if isinstance(held, dict) and (held.get("pack_offset"), held.get("sha256")) == (
                row["pack_offset"], row["sha256"]):
                return
        f.seek(0, 2)
        write_line(f, json.dumps(row))


class PackIndexDamaged(ValueError):
    """A line of the pack idx cannot be read as a row."""


def session_pack_row(index_dir: Path, session_id: str) -> dict | None:
    """The idx row for a session, or None if it has no packed segment."""
    for row in read_idx(index_dir):
        if row["session_id"] == session_id:
            return row
    return None


def _streaming_seal_one(source: Path, dest_pack: Path) -> tuple[str, int, int, int]:
    """Stream ``source`` into a gzip member appended to ``dest_pack``.
    Returns (sha256_hex, raw_length, compressed_length, line_count).
    Never reads the whole source into memory."""
    sha = hashlib.sha256()
    raw_length = 0
    line_count = 0
    offset_before = dest_pack.stat().st_size if dest_pack.exists() else 0
    with dest_pack.open("ab") as out_f, gzip.GzipFile(fileobj=out_f, mode="wb") as gz:
        with source.open("rb") as in_f:
            while True:
                chunk = in_f.read(CHUNK_SIZE)
                if not chunk:
                    break
                sha.update(chunk)
                raw_length += len(chunk)
                line_count += chunk.count(b"\n")
                gz.write(chunk)
    compressed_length = dest_pack.stat().st_size - offset_before
    return sha.hexdigest(), raw_length, compressed_length, line_count


def _streaming_verify_one(pack_file: Path, row: dict) -> bool:
    """Re-read the segment this row claims, streaming, and confirm its sha256
    and byte length match what was recorded. Never trusts the write path's
    own claim about itself."""
    sha = hashlib.sha256()
    raw_length = 0
    with pack_file.open("rb") as f:
        f.seek(row["pack_offset"])
        bounded = _BoundedFileReader(f, row["compressed_length"])
        with gzip.GzipFile(fileobj=bounded, mode="rb") as gz:
            while True:
                chunk = gz.read(CHUNK_SIZE)
                if not chunk:
                    break
                sha.update(chunk)
                raw_length += len(chunk)
    return sha.hexdigest() == row["sha256"] and raw_length == row["raw_length"]


def seal_closed_sessions(
    project_dir: Path,
    index_dir: Path,
    *,
    live_session_id: str | None = None,
) -> SealResult:
    """Seal every CLOSED session under ``project_dir`` (every ``*.jsonl`` file
    except ``live_session_id``, which is the currently-writing transcript and
    is never sealed) into the pack under ``index_dir``. Idempotent: a session
    already present in the idx is skipped, never re-sealed or re-verified
    here (use ``verify_pack`` to re-check existing segments). Loose files are
    never truncated or removed."""
    pdir = pack_dir(index_dir)
    pdir.mkdir(parents=True, exist_ok=True)
    already = {row["session_id"] for row in read_idx(index_dir)}

    result = SealResult()
    idx_file = idx_path(index_dir)
    pfile = pack_path(index_dir)

    for source in sorted(project_dir.glob("*.jsonl")):
        session_id = source.stem
        if session_id == live_session_id:
            continue
        if session_id in already:
            result.skipped_already_packed.append(session_id)
            continue

        offset_before = pfile.stat().st_size if pfile.exists() else 0
        sha, raw_length, compressed_length, line_count = _streaming_seal_one(source, pfile)
        row = {
            "kind": "transcript",
            "sha256": sha,
            "source_path": str(source),
            "session_id": session_id,
            "raw_length": raw_length,
            "line_count": line_count,
            "pack_offset": offset_before,
            "compressed_length": compressed_length,
            "indexed_by": None,
            "parser_version": None,
        }
        verified = _streaming_verify_one(pfile, row)
        _append_idx_row(idx_file, row)
        result.receipts.append(
            SealReceipt(
                session_id=session_id,
                sha256=sha,
                raw_length=raw_length,
                compressed_length=compressed_length,
                line_count=line_count,
                pack_offset=offset_before,
                verified=verified,
            )
        )
        result.total_raw_bytes += raw_length
        result.total_compressed_bytes += compressed_length

    return result


@dataclass
class VerifyResult:
    ok: list[str] = field(default_factory=list)
    sha_mismatch: list[str] = field(default_factory=list)
    length_mismatch: list[str] = field(default_factory=list)
    boundary_violation: list[str] = field(default_factory=list)
    unreadable: list[tuple[str, str]] = field(default_factory=list)

    @property
    def all_ok(self) -> bool:
        return not (self.sha_mismatch or self.length_mismatch or self.boundary_violation or self.unreadable)


def verify_pack(index_dir: Path) -> VerifyResult:
    """Re-verify every row in the idx against the pack bytes it claims,
    streaming. A row fails on:
    - SHA mismatch: the decompressed bytes don't hash to the recorded sha256.
    - Length mismatch: the decompressed byte count doesn't match raw_length.
    - Boundary violation: the decompressed bytes are non-empty and don't end
      on a line boundary ("never mid-line", per the design doc)."""
    result = VerifyResult()
    pfile = pack_path(index_dir)
    for row in read_idx(index_dir):
        sha = hashlib.sha256()
        raw_length = 0
        ends_clean = True
        last_byte = b""
        try:
            with pfile.open("rb") as f:
                f.seek(row["pack_offset"])
                bounded = _BoundedFileReader(f, row["compressed_length"])
                with gzip.GzipFile(fileobj=bounded, mode="rb") as gz:
                    while True:
                        chunk = gz.read(CHUNK_SIZE)
                        if not chunk:
                            break
                        sha.update(chunk)
                        raw_length += len(chunk)
                        last_byte = chunk[-1:]
        except EOFError:
            result.unreadable.append((row["session_id"], "the pack ends before this session does"))
            continue
        except (gzip.BadGzipFile, zlib.error, OSError) as exc:
            result.unreadable.append((row["session_id"], f"its bytes in the pack are damaged ({exc})"))
            continue
        if bounded._remaining > 0:
            # the member ended and the pack did too, short of the row's length
            result.unreadable.append(
                (row["session_id"], f"its row gives it {row['compressed_length']} bytes in the pack, "
                                    f"and the pack ends {bounded._remaining} byte(s) sooner"))
            continue
        if raw_length > 0:
            ends_clean = last_byte == b"\n"

        if sha.hexdigest() != row["sha256"]:
            result.sha_mismatch.append(row["session_id"])
        elif raw_length != row["raw_length"]:
            result.length_mismatch.append(row["session_id"])
        elif not ends_clean:
            result.boundary_violation.append(row["session_id"])
        else:
            result.ok.append(row["session_id"])
    return result


@dataclass
class RepairResult:
    """What a repair found. ``nameless`` holds packed sessions no loose
    transcript or named remote can name; while any is left nothing changes."""

    damaged_lines: list[tuple[int, bytes]] = field(default_factory=list)
    remade: list[tuple[dict, str]] = field(default_factory=list)
    nameless: list[dict] = field(default_factory=list)
    unaccounted: list[tuple[int, int]] = field(default_factory=list)
    # a row with no whole session of its sha256 at its offset (cut, past the
    # pack's end, missing or empty pack, bytes of another sha256): the row,
    # a loose copy or None, a remote segment or None, the folders looked at,
    # and loose files of its name with whether their first raw_length bytes
    # hash to the row
    unreadable: list[tuple[dict, str | None, str | None, list, list]] = field(default_factory=list)
    no_index: str | None = None
    set_aside: Path | None = None
    written: bool = False
    # the person asked by name to drop damaged lines beside unread bytes
    drop_damaged: bool = False

    @property
    def beside_unread(self) -> bool:
        # a damaged line may be the row of a session in bytes no walk read
        return bool(self.damaged_lines and self.unaccounted)

    @property
    def stopped(self) -> bool:
        return bool(self.nameless) or (self.beside_unread and not self.drop_damaged)

    @property
    def to_mend(self) -> bool:
        return bool(self.damaged_lines or self.remade)


def _walk_members(pack_file: Path, start: int = 0):
    """Yield each gzip member of the pack from byte ``start`` as the five
    fields a row takes from it, plus its header time and first bytes;
    streaming, never the whole member in memory. A member that does not end
    (a seal stopped in the middle) is yielded as ``{"unended": offset}`` and
    the walk stops."""
    import zlib

    offset = start
    with pack_file.open("rb") as f:
        f.seek(start)
        pending = b""
        while True:
            d = zlib.decompressobj(31)
            sha, raw_length, line_count, head, consumed = hashlib.sha256(), 0, 0, b"", 0
            mtime = None
            while not d.eof:
                data = pending or f.read(CHUNK_SIZE)
                pending = b""
                if not data:
                    break
                if mtime is None and len(data) >= 8:
                    mtime = int.from_bytes(data[4:8], "little")
                try:
                    out = d.decompress(data)
                except zlib.error:
                    yield {"unended": offset}
                    return
                sha.update(out)
                raw_length += len(out)
                line_count += out.count(b"\n")
                if len(head) < 200:
                    head += out[: 200 - len(head)]
                if d.eof:
                    pending = d.unused_data
                    consumed += len(data) - len(pending)
                else:
                    consumed += len(data)
            if consumed == 0:
                return
            if not d.eof:
                yield {"unended": offset}
                return
            yield {
                "sha256": sha.hexdigest(),
                "raw_length": raw_length,
                "line_count": line_count,
                "pack_offset": offset,
                "compressed_length": consumed,
                "mtime": mtime,
                "head": head,
            }
            offset += consumed


def _next_member_start(pack_file: Path, after: int) -> int | None:
    """The first offset past ``after`` where a whole gzip member starts (a
    seal after a torn member packs right behind it), or None. Reads by
    chunks; the last two bytes of one chunk go before the next, so a member
    whose first three bytes lie across the edge is found."""
    magic = b"\x1f\x8b\x08"
    with pack_file.open("rb") as f:
        f.seek(after + 1)
        base, carry = after + 1, b""
        while True:
            chunk = f.read(CHUNK_SIZE)
            if not chunk:
                return None
            data = carry + chunk
            at = data.find(magic)
            while at != -1:
                first = next(_walk_members(pack_file, base + at), None)
                if first is not None and "unended" not in first:
                    return base + at
                at = data.find(magic, at + 1)
            carry = data[-(len(magic) - 1):]
            base += len(data) - len(carry)


def _loose_by_sha(dirs) -> dict[str, Path]:
    found: dict[str, Path] = {}
    for d in dirs:
        if not d.is_dir():
            continue
        for p in sorted(d.glob("*.jsonl")):
            sha = hashlib.sha256()
            with p.open("rb") as f:
                for chunk in iter(lambda: f.read(CHUNK_SIZE), b""):
                    sha.update(chunk)
            found.setdefault(sha.hexdigest(), p)
    return found


def _whole_copy(row: dict, loose: dict, listed: dict, remote_dir: Path | None) -> tuple[str | None, str | None]:
    """Where a whole copy of a session the pack cannot give back is: its
    loose transcript, or its segment at the remote once its bytes are read
    and hash to the row; (None, None) when neither is."""
    if row.get("sha256") in loose:
        return str(loose[row["sha256"]]), None
    if row.get("sha256") in listed:
        from synapt.recall.transcript_pack_origin import (
            RemoteSegmentCorrupt, _remote_segment_path, _verify_downloaded_segment)

        seg = _remote_segment_path(remote_dir, row["sha256"])
        try:
            _verify_downloaded_segment(seg.read_bytes(), row)
        except (OSError, RemoteSegmentCorrupt):
            return None, None
        return None, str(seg)
    return None, None


def _same_name(row: dict, dirs: list[Path]) -> tuple[list[Path], list[tuple[Path, bool]]]:
    """The folders looked in, and each loose file there of the session's name
    with another sha256, with whether its first raw_length bytes hash to the
    row (a session resumed after its seal holds the sealed one at its start)."""
    looked = list(dict.fromkeys(d for d in dirs if d.is_dir()))
    sid, length = row["session_id"], row["raw_length"]
    found: list[tuple[Path, bool]] = []
    if not _file_name_ok(sid):
        return looked, found
    for d in looked:
        p = d / f"{sid}.jsonl"
        if not p.is_file():
            continue
        # In chunks, never held whole: a damaged row can claim any length.
        sha, left = hashlib.sha256(), length
        try:
            with p.open("rb") as f:
                while left and (chunk := f.read(min(left, CHUNK_SIZE))):
                    sha.update(chunk)
                    left -= len(chunk)
        except OSError:
            continue
        found.append((p, left == 0 and sha.hexdigest() == row.get("sha256")))
    return looked, found


def _row_is_member(row: dict, whole: dict[int, dict]) -> bool:
    """Whether the whole member at the row's offset has the row's sha256,
    raw_length and compressed_length."""
    member = whole.get(row["pack_offset"])
    return member is not None and all(member[k] == row[k] for k in ("sha256", "raw_length", "compressed_length"))


class PackRemoteUnreadable(ValueError):
    """The remote named to a repair is not there, or its list cannot be read."""


def _read_repair_remote(remote_dir: Path) -> dict[str, dict]:
    """The remote's list by sha256, or one plain sentence of why it cannot
    be read."""
    from synapt.recall.transcript_pack_origin import read_remote_manifest

    if not remote_dir.is_dir():
        raise PackRemoteUnreadable(f"the remote {remote_dir} is not a folder that exists; nothing was changed")
    try:
        rows = read_remote_manifest(remote_dir)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise PackRemoteUnreadable(
            f"a line of the remote's list at {remote_dir} is damaged and cannot be read ({exc}); "
            f"nothing was changed"
        ) from None
    return {r["sha256"]: r for r in rows if isinstance(r, dict) and isinstance(r.get("sha256"), str)}


def _set_aside(idx_file: Path, data: bytes) -> Path:
    """Copy the idx as it was to a new name beside it, never over an earlier
    copy, and make sure the copy is on disk before anything else is written.
    The copy has the idx's own mode from its creation, so it is never open
    to more people than the idx was, not even for a moment."""
    import os
    import stat
    import time

    mode = stat.S_IMODE(idx_file.stat().st_mode)
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    for n in range(1, 1000):
        name = f"{idx_file.name}.damaged-{stamp}" + ("" if n == 1 else f"-{n}")
        copy = idx_file.with_name(name)
        try:
            fd = os.open(copy, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), mode)
            with os.fdopen(fd, "wb") as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
        except FileExistsError:
            continue
        return copy
    raise FileExistsError(f"no free name for a copy of {idx_file}")


def repair_idx(
    index_dir: Path,
    transcript_dirs: list[Path],
    remote_dir: Path | None = None,
    *,
    write: bool = False,
    drop_damaged: bool = False,
) -> RepairResult:
    """Read the idx under its lock and say what can be mended: a packed
    session with no row gets one again only when whole (its name from the
    loose transcript with the same sha256, or from ``remote_dir``'s list);
    damaged lines are dropped only when every packed session has a whole
    row, and beside bytes cut short only with ``drop_damaged``. With
    ``write`` the lock is held for the whole run, the idx as it was is set
    aside first, and the new idx is renamed over it. Never writes the pack,
    never deletes a transcript, never touches a remote."""
    from synapt.recall.archive import _replace_text
    from synapt.recall.journal import _RENAME_OVER_OPEN, _open_locked

    import contextlib

    result = RepairResult(drop_damaged=drop_damaged)
    idx_file = idx_path(index_dir)
    pfile = pack_path(index_dir)
    listed = _read_repair_remote(remote_dir) if remote_dir is not None else {}
    had = idx_file.exists()
    if not had and not pfile.exists():
        return result
    if write and not _RENAME_OVER_OPEN:
        raise OSError("pack repair --write cannot rename over an open pack index on Windows yet")
    if write:
        f = _open_locked(idx_file, "a+")
        f.seek(0)
        data = f.buffer.read()
    elif not idx_file.exists():
        f, data = contextlib.nullcontext(), b""
    else:
        # only read: lock the file that is there, create nothing
        f = idx_file.open("rb")
        lock_exclusive(f)
        data = f.read()
    if not data.strip():
        result.no_index = "empty" if had else "missing"

    @contextlib.contextmanager
    def _unmade():
        # the "a+" open made an index that was not there; unless the run
        # writes one, take it away while the lock is held, so the folder is
        # as it was (a seal waiting for that lock looks again and opens anew)
        try:
            yield
        finally:
            if write and not had and not data and not result.written:
                idx_file.unlink(missing_ok=True)

    with f, _unmade():
        # (line number, line, row); two rows may name one offset
        kept: list[tuple[int, bytes, dict]] = []
        for number, line in enumerate(data.split(b"\n"), 1):
            row = _parse_idx_line(line)
            if row is _BLANK:
                continue
            if row is None:
                result.damaged_lines.append((number, line))
                continue
            kept.append((number, line, row))

        whole: dict[int, dict] = {}
        start = 0 if pfile.exists() else None
        while start is not None:
            torn = None
            for member in _walk_members(pfile, start):
                if "unended" in member:
                    torn = member["unended"]
                    break
                whole[member["pack_offset"]] = member
            start = None
            if torn is not None:
                # go on from the next place a whole member starts; the bytes
                # before it are accounted for by nobody
                start = _next_member_start(pfile, torn)
                result.unaccounted.append((torn, start if start is not None else pfile.stat().st_size))

        # a row stands only when the member at its offset has its sha256,
        # raw_length and compressed_length, as --verify reads it; every other
        # row is cut, past the end, or names other bytes
        standing = {row["pack_offset"] for _, _, row in kept if _row_is_member(row, whole)}
        lost = [m for at, m in sorted(whole.items()) if at not in standing]
        cut = [(number, line, row) for number, line, row in kept if not _row_is_member(row, whole)]
        if lost or cut:
            # no transcript folder of the project is None: drop it here, once
            dirs = [d for d in transcript_dirs if d is not None] + sorted(
                {Path(row["source_path"]).parent for _, _, row in kept if isinstance(row.get("source_path"), str)}
            )
            loose = _loose_by_sha(dirs)
            for member in lost:
                fields = {k: member[k] for k in ("sha256", "raw_length", "line_count", "pack_offset", "compressed_length")}
                if member["sha256"] in loose:
                    source = loose[member["sha256"]]
                    name, kind, where = source.stem, "transcript", str(source)
                    source_path = str(source)
                elif isinstance(listed.get(member["sha256"], {}).get("session_id"), str):
                    named = listed[member["sha256"]]
                    name, kind, where = named["session_id"], named.get("kind", "transcript"), str(remote_dir)
                    source_path = None
                else:
                    result.nameless.append(member)
                    continue
                row = {"kind": kind, "sha256": fields["sha256"], "source_path": source_path,
                       "session_id": name, "raw_length": fields["raw_length"],
                       "line_count": fields["line_count"], "pack_offset": fields["pack_offset"],
                       "compressed_length": fields["compressed_length"],
                       "indexed_by": None, "parser_version": None}
                result.remade.append((row, where))
            # a row whose bytes, by place or by sha256, have a row made again
            # in this run goes with the damaged lines, in the same write as
            # its replacement; one that cannot be made again stays, named
            made = {(r["pack_offset"], r["sha256"]) for r, _ in result.remade}
            for number, line, row in cut:
                if any(row["pack_offset"] == at or row["sha256"] == sha for at, sha in made):
                    result.damaged_lines.append((number, line))
                else:
                    result.unreadable.append((row, *_whole_copy(row, loose, listed, remote_dir), *_same_name(row, dirs)))
            result.damaged_lines.sort()

        if not write or result.stopped or not result.to_mend:
            return result
        if data:
            result.set_aside = _set_aside(idx_file, data)
        dropped = {number for number, _ in result.damaged_lines}
        new_lines = [line.strip().decode("utf-8") for number, line, _ in kept if number not in dropped]
        new_lines += [json.dumps(row) for row, _ in result.remade]
        _replace_text(idx_file, "".join(line + "\n" for line in new_lines))
        result.written = True
    return result


def format_seal_receipt(receipt: SealReceipt) -> str:
    return (
        f"sealed {receipt.session_id[:8]} "
        f"sha={receipt.sha256[:12]} "
        f"bytes={receipt.raw_length} "
        f"compressed={receipt.compressed_length} "
        f"lines={receipt.line_count} "
        f"verify={'OK' if receipt.verified else 'FAILED'}"
    )

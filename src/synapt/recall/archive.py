"""Transcript archiving and cloud sync for synapt recall.

Handles copying Claude Code transcripts into the project-local archive
(.synapt/recall/transcripts/) and optional HuggingFace sync for
cross-machine portability.

Data flow:
    Claude Code writes to ~/.claude/projects/<slug>/*.jsonl
    archive_transcripts() copies new files -> .synapt/recall/transcripts/
    build_index() reads from the archive (not from ~/.claude/)
    upload_to_hf() pushes new transcripts to HF dataset
    download_from_hf() pulls missing transcripts from HF dataset
"""

from __future__ import annotations

import contextlib
import copy
import io
import json
import os
import re
import secrets
import shlex
import shutil
import sqlite3
import stat
import sys
import tarfile
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

from synapt.allowed import allow, allowed
from synapt.recall.core import (
    BEFORE_IMPORT_PREFIX, INCOMING_PREFIX, INDEX_BEFORE_PREFIX, INDEX_INCOMING_PREFIX, project_archive_dir,
    project_data_dir, repair_stopped_merge, store_at_root, store_used_from,
)
from synapt.recall.scrub import scrub_jsonl
from synapt.out_of_git import keep_out_of_git
from synapt.recall.transcript_copy import CopyBudget, take_in, update_copies

ARCHIVE_FORMAT_VERSION = "1"
ARCHIVE_EXTENSION = ".synapt-archive"
# What an archive may hold. Export writes these and import reads these, matched exactly; any other name is skipped.
_ROOT_EXPORT_FILES = (
    "compaction-summaries.json",
    "dedup_decisions.jsonl",
    "knowledge.jsonl",
    "reminders.json",
)
_EXPORT_DIRS = ("channels", "index", "worktrees")
# What SQLite, a lock or a half-done write leaves beside a database. It belongs to the running store, and comes and goes.
_SIDE_FILES = (".db-wal", ".db-shm", ".db-journal", ".db.tmp", ".lock")
_EXPORT_WAIT_S = 60.0  # for a build to end, as long as another build would wait
# Settings and sync state belong to the machine they are on: never exported, never imported, kept by a replace.
_LOCAL_FILES = (
    "config.json",
    "last_sync_time",
    "no-auto-capture",
    "sync-refused.txt",
    "upload_manifest.json",
)
# Facts a rewrite set aside (knowledge.SET_ASIDE_NAME): never exported, kept by a replace, and counted as data.
_KEPT_BY_REPLACE = ("knowledge-set-aside.jsonl",)


def _data_dir(project_dir: Path) -> Path:
    """Resolve the synapt recall data directory for a project (shared root)."""
    return project_data_dir(project_dir)


def _resolve_project_dir(project_dir: Path | None) -> Path:
    """Resolve the workspace root, honoring the env roots when unset.

    ``project_data_dir`` returns ``<root>/.synapt/recall``; the archive code
    wants ``<root>``. Derive it from the resolved data dir so the env overrides
    (``SYNAPT_RECALL_ROOT``, then ``GRIPSPACE_ROOT``), git-worktree, and
    gripspace inference all apply identically to the archive verbs and to every
    other recall surface -- and verify the expected suffix
    before stripping it (the same defense ``channel.py`` uses) rather than
    trusting a blind ``parents[1]``.
    """
    if project_dir is not None:
        return Path(project_dir).resolve()
    data_dir = project_data_dir(None)
    if data_dir.parent.name == ".synapt" and data_dir.name == "recall":
        return data_dir.parent.parent
    raise RuntimeError(
        f"resolved recall data dir has an unexpected shape: {data_dir} "
        f"(expected <root>/.synapt/recall); refusing to guess the root"
    )


class StoreElsewhere(ValueError):
    """A root named by --path from which recall uses another store; *used_root* holds that store."""

    def __init__(self, message: str, root: Path, used_root: Path) -> None:
        super().__init__(message)
        self.root = root
        self.used_root = used_root


def _store_for_archive(project_dir: Path | None, verb: str, unchanged: str) -> tuple[Path, Path]:
    """The root and the store an export reads or an import writes; the store is always inside that root.

    A root passed by name from which recall uses another store raises StoreElsewhere, a ValueError.
    """
    root = _resolve_project_dir(project_dir).resolve()
    if project_dir is not None:
        used = store_used_from(root)
        if used.resolve() != (root / ".synapt" / "recall").resolve():
            raise StoreElsewhere(
                f"with no root set, recall run in {root} uses the store at {used}, not one in that folder. "
                f"{unchanged} "
                f"To {verb} that store, name {used.parent.parent}. "
                f"To {verb} the folder, set SYNAPT_RECALL_ROOT={shlex.quote(str(root))} and leave out --path.",
                root,
                used.parent.parent,
            )
    return root, store_at_root(root)


def _has_index(index_dir: Path) -> bool:
    """True when *index_dir* contains a recall DB in any supported layout."""
    return (index_dir / "recall.db").exists() or (index_dir / "index.db").exists()


def _archive_output_path(project_dir: Path, output_path: Path | None) -> Path:
    """Resolve the export destination path."""
    if output_path is not None:
        return output_path.expanduser().resolve()
    return (project_dir / f"{project_dir.name}{ARCHIVE_EXTENSION}").resolve()


def _json_dumps(obj: dict) -> bytes:
    """Serialize JSON deterministically for archive metadata."""
    return json.dumps(obj, indent=2, sort_keys=True).encode("utf-8")


def _file_count(path: Path, pattern: str) -> int:
    """Count files under *path* matching *pattern*."""
    if not path.exists():
        return 0
    return sum(1 for _ in path.glob(pattern))


def _top_level_export_paths(data_dir: Path) -> list[Path]:
    """Return exportable root-level state files."""
    return [data_dir / name for name in _ROOT_EXPORT_FILES if (data_dir / name).is_file()]


def _is_data(path: Path) -> bool:
    """A file of the store itself, and not one that a program left or is still writing beside it."""
    return path.is_file() and not path.name.startswith(".") and not path.name.endswith(_SIDE_FILES)


def _iter_export_paths(
    data_dir: Path,
    *,
    include_transcripts: bool,
    include_channels: bool,
) -> list[tuple[Path, str]]:
    """Return archive members as ``(absolute_path, archive_name)`` pairs."""
    members: list[tuple[Path, str]] = []

    index_dir = data_dir / "index"
    if index_dir.is_dir():
        from synapt.recall.generations import current_generation_dir, generations_root

        # Of the generations only the one in use: the one before it goes with the next build, and a new one may be half done
        others, in_use = generations_root(index_dir), current_generation_dir(index_dir)
        for path in sorted(p for p in index_dir.rglob("*") if _is_data(p)):
            if path.is_relative_to(others) and not (in_use and path.is_relative_to(in_use)):
                continue
            members.append((path, path.relative_to(data_dir).as_posix()))

    if include_channels:
        channels_dir = data_dir / "channels"
        if channels_dir.is_dir():
            for path in sorted(p for p in channels_dir.rglob("*") if _is_data(p)):
                members.append((path, path.relative_to(data_dir).as_posix()))

    worktrees_root = data_dir / "worktrees"
    if worktrees_root.is_dir():
        for wt_dir in sorted(p for p in worktrees_root.iterdir() if p.is_dir()):
            journal_path = wt_dir / "journal.jsonl"
            if journal_path.is_file():
                members.append((journal_path, journal_path.relative_to(data_dir).as_posix()))
            transcript_dir = wt_dir / "transcripts"
            if include_transcripts and transcript_dir.is_dir():
                for path in sorted(p for p in transcript_dir.glob("*.jsonl") if p.is_file()):
                    members.append((path, path.relative_to(data_dir).as_posix()))

    for path in _top_level_export_paths(data_dir):
        members.append((path, path.relative_to(data_dir).as_posix()))

    members.sort(key=lambda item: item[1])
    return members


def _archive_manifest(
    project_dir: Path,
    data_dir: Path,
    *,
    include_transcripts: bool,
    include_channels: bool,
) -> dict:
    """Build manifest metadata for a portable recall archive."""
    from synapt.recall import __version__ as synapt_version
    from synapt.recall.sharded_db import ShardedRecallDB

    index_dir = data_dir / "index"
    worktrees_root = data_dir / "worktrees"

    chunk_count = 0
    knowledge_count = 0
    shard_count = 0
    is_sharded = False
    if _has_index(index_dir):
        db = ShardedRecallDB.open(index_dir)
        try:
            chunk_count = db.chunk_count()
            knowledge_count = len(db.load_knowledge_nodes(status=None))
            shard_count = db.shard_count
            is_sharded = not db.is_monolithic
        finally:
            db.close()

    transcripts_count = 0
    journals_count = 0
    worktree_names: list[str] = []
    if worktrees_root.is_dir():
        for wt_dir in sorted(p for p in worktrees_root.iterdir() if p.is_dir()):
            worktree_names.append(wt_dir.name)
            if (wt_dir / "journal.jsonl").exists():
                journals_count += 1
            if include_transcripts:
                transcripts_count += _file_count(wt_dir / "transcripts", "*.jsonl")

    channel_files = 0
    if include_channels:
        channel_files = _file_count(data_dir / "channels", "*.jsonl")

    return {
        "version": ARCHIVE_FORMAT_VERSION,
        "synapt_version": synapt_version,
        "created_at": datetime.now(timezone.utc).isoformat(),
        # The RESOLVED data directory the bytes actually came from, recorded
        # after git-worktree and gripspace inference -- not the caller's
        # folder. Reported by the CLI and MCP surfaces so a wrong-store
        # export cannot hide behind plausible-looking counts (recall#963
        # naming contract).
        "data_dir": str(data_dir),
        "source_project": project_dir.name,
        "chunk_count": chunk_count,
        "knowledge_count": knowledge_count,
        "shard_count": shard_count,
        "is_sharded": is_sharded,
        "worktrees": worktree_names,
        "worktree_count": len(worktree_names),
        "transcript_count": transcripts_count,
        "journal_count": journals_count,
        "channel_file_count": channel_files,
        "includes_transcripts": include_transcripts,
        "includes_channels": include_channels,
    }


def _tar_add_bytes(tf: tarfile.TarFile, arcname: str, data: bytes) -> None:
    """Add a bytes payload as a deterministic tar member."""
    info = tarfile.TarInfo(arcname)
    info.size = len(data)
    info.mode = 0o644
    info.mtime = 0
    tf.addfile(info, io.BytesIO(data))


def _tar_add_file(tf: tarfile.TarFile, path: Path, arcname: str) -> None:
    """Add a file to the tar with deterministic metadata."""
    info = tarfile.TarInfo(arcname)
    stat = path.stat()
    info.size = stat.st_size
    info.mode = 0o644
    info.mtime = 0
    with open(path, "rb") as f:
        tf.addfile(info, f)


def _whole_copy(path: Path, scratch: Path) -> Path:
    """*path* itself or, for a SQLite database, a checked copy of it under *scratch*.

    A database that is in use cannot be copied as a file: what a writer added may still be in its -wal, and pages
    that change during the copy leave it malformed. SQLite's own backup reads one moment of it, the -wal included.
    """
    if path.suffix != ".db":
        return path
    with open(path, "rb") as f:
        if f.read(16) != b"SQLite format 3\0":
            return path
    copied = scratch / "database.db"
    copied.unlink(missing_ok=True)
    problem = ""
    # Read-only first: closing a read-write connection on a damaged file drops its -wal. A healthy database
    # without a -shm may refuse that, and then the plain connection is safe.
    for source in (f"{path.resolve().as_uri()}?mode=ro", path.resolve().as_uri()):
        try:
            with contextlib.closing(sqlite3.connect(source, uri=True, timeout=30)) as src, \
                    contextlib.closing(sqlite3.connect(copied)) as dst:
                src.backup(dst)
                # The copy travels without side files, and a database in WAL mode cannot be opened read-only without them.
                dst.execute("PRAGMA journal_mode=DELETE")
                problem = dst.execute("PRAGMA quick_check(1)").fetchone()[0]
            break
        except sqlite3.OperationalError as exc:
            problem = str(exc)
        except sqlite3.DatabaseError as exc:
            problem = str(exc)
            break
    if problem != "ok":
        raise ValueError(f"the database {path} could not be copied whole ({problem}). No archive was written.")
    return copied


def export_recall_archive(
    project_dir: Path | None = None,
    output_path: Path | None = None,
    *,
    exclude_transcripts: bool = False,
    exclude_channels: bool = False,
) -> tuple[Path, dict]:
    """Export portable recall state to a ``.synapt-archive`` tar.gz file.

    *project_dir* is the workspace root to export. Pass ``None`` to resolve it
    the same way every other recall surface does -- ``SYNAPT_RECALL_ROOT``
    first, then ``GRIPSPACE_ROOT``, then git/gripspace inference, then the
    current directory ($HOME is refused, never used). Callers should only pass an
    explicit root when they genuinely know it: ``project_data_dir`` consults
    the env override ONLY when no root is passed, so a caller that forwards
    ``Path.cwd()`` does not merely skip the override, it suppresses it. That
    is how ``recall export`` silently exported the wrong store.

    The store read is the one inside that root, never one further up. An
    explicit root from which recall uses another store raises ValueError, and a
    store with nothing to export raises FileNotFoundError; neither writes a file.

    The archive takes its name only when it is whole: an export that fails leaves
    an earlier archive of that name as it was. It holds the build lock, since a build
    removes shards; RuntimeError when a build keeps it for a minute.
    """
    project_dir, data_dir = _store_for_archive(project_dir, "export", "Nothing was written.")
    include_transcripts = not exclude_transcripts
    include_channels = not exclude_channels
    members = _iter_export_paths(
        data_dir,
        include_transcripts=include_transcripts,
        include_channels=include_channels,
    )
    if not members:
        raise FileNotFoundError(f"No recall data found at {data_dir}. Nothing was written.")

    output_path = _archive_output_path(project_dir, output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    earlier = output_path.exists()
    # The rename at the end would replace a pipe, or a file somebody protected, without asking.
    if earlier and not output_path.is_file():
        raise ValueError(f"{output_path} is not a file. No archive was written.")
    if earlier and not output_path.stat().st_mode & 0o200:
        raise ValueError(f"{output_path} is write-protected. No archive was written.")

    from synapt.recall.cli import _release_build_lock

    part = output_path.with_name(f".{output_path.name}.{secrets.token_hex(4)}.part")
    lock = _take_build_lock(data_dir, "No archive was written.", wait=_EXPORT_WAIT_S)
    try:
        manifest = _archive_manifest(
            project_dir,
            data_dir,
            include_transcripts=include_transcripts,
            include_channels=include_channels,
        )
        _refuse_lost_generation(data_dir / "index")
        # Listed again under the lock: a build may have ended while this waited.
        members = _iter_export_paths(
            data_dir,
            include_transcripts=include_transcripts,
            include_channels=include_channels,
        )
        # The mode of the earlier archive goes on before the first byte: a private one is never open while it is replaced.
        part.touch(mode=0o600 if earlier else 0o666, exist_ok=False)
        if earlier:
            shutil.copymode(output_path, part)
        with tempfile.TemporaryDirectory(prefix=".synapt-recall-export-", dir=output_path.parent) as scratch, \
                tarfile.open(part, "w:gz", format=tarfile.PAX_FORMAT) as tf:
            _tar_add_bytes(tf, "manifest.json", _json_dumps(manifest))
            for path, arcname in members:
                _tar_add_file(tf, _whole_copy(path, Path(scratch)), arcname)
        os.replace(part, output_path)
    finally:
        part.unlink(missing_ok=True)
        _release_build_lock(lock)

    return output_path, manifest


def _load_archive_manifest(archive_path: Path) -> dict:
    """Read and validate the manifest from a recall archive."""
    with tarfile.open(archive_path, "r:*") as tf:
        member = tf.getmember("manifest.json")
        manifest_file = tf.extractfile(member)
        if manifest_file is None:
            raise ValueError("Archive manifest is missing")
        manifest = json.loads(manifest_file.read().decode("utf-8"))
    version = str(manifest.get("version", ""))
    if version != ARCHIVE_FORMAT_VERSION:
        raise ValueError(
            f"Unsupported archive version {version!r}; expected {ARCHIVE_FORMAT_VERSION!r}"
        )
    return manifest


def _refuse_cut_archive(tf: tarfile.TarFile, members: list[tarfile.TarInfo]) -> None:
    """Raise ValueError when the archive stops between two files.

    A whole tar ends with two empty blocks. One that was never finished has none, and Python reads it without a word.
    """
    end = max((m.offset_data + -(-m.size // tarfile.BLOCKSIZE) * tarfile.BLOCKSIZE for m in members), default=0)
    tf.fileobj.seek(end)
    if tf.fileobj.read(2 * tarfile.BLOCKSIZE) != bytes(2 * tarfile.BLOCKSIZE):
        raise ValueError("this archive is cut off: the export that wrote it did not finish. Nothing was changed.")


def _refuse_lost_generation(index_dir: Path) -> None:
    """Raise ValueError when a split index names a generation that is gone: it would be packed as an empty one."""
    from synapt.recall.generations import CURRENT_FILENAME, current_generation_dir
    from synapt.recall.sharding import is_sharded, list_shards

    if is_sharded(index_dir) and (index_dir / CURRENT_FILENAME).exists() \
            and not list_shards(current_generation_dir(index_dir) or index_dir):
        raise ValueError(f"the index at {index_dir} names shards that are not there. No archive was written. "
                         "Run `synapt recall build`, then export again.")


def _turns_in(path: Path) -> int:
    """How many turns the database *path* holds; 0 when it is not there or cannot be read."""
    if not path.exists():
        return 0
    db = sqlite3.connect(path)
    try:
        return db.execute("SELECT count(*) FROM chunks").fetchone()[0]
    except sqlite3.Error:
        return 0
    finally:
        db.close()


def _refuse_missing_shards(index_dir: Path, manifest: dict) -> None:
    """Raise ValueError when the index has fewer shards than the archive says: a build ran beside the export."""
    from synapt.recall.generations import current_generation_dir
    from synapt.recall.sharding import list_shards

    held = len(list_shards(current_generation_dir(index_dir) or index_dir))
    named = manifest.get("shard_count") or 0
    # A split index without a shard reads its turns from recall.db, and the export counts that file as one. But a
    # split leaves that file behind: it stands for the shard only when it holds the turns the archive names.
    if held < named and not held and _turns_in(index_dir / "recall.db") >= max(manifest.get("chunk_count") or 0, 1):
        held = 1
    if held < named:
        raise ValueError(f"this archive names {named} index shards and holds {held}: a build ran while it was "
                         "written. Nothing was changed. Export again from the store it came from.")


def _safe_extract_archive(archive_path: Path, dest_dir: Path) -> bool:
    """Extract the known archive members under *dest_dir* with path traversal protection.

    Returns True when the archive held a config file, which is never extracted.
    """
    root = dest_dir.resolve()
    held_config = False
    with tarfile.open(archive_path, "r:*") as tf:
        members = tf.getmembers()
        _refuse_cut_archive(tf, members)
        for member in members:
            if member.name == "manifest.json" or not member.isfile():
                continue
            target = (root / member.name).resolve()
            if not target.is_relative_to(root):
                raise ValueError(f"Unsafe archive member path: {member.name}")
            # Judge the resolved path: "index/../config.json" is config.json.
            parts = target.relative_to(root).parts
            known = parts[0] in _EXPORT_DIRS if len(parts) > 1 else parts in {(n,) for n in _ROOT_EXPORT_FILES}
            if not known:
                held_config = held_config or [p.lower() for p in parts] == ["config.json"]
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            extracted = tf.extractfile(member)
            if extracted is None:
                continue
            with open(target, "wb") as f:
                shutil.copyfileobj(extracted, f)
    return held_config


def _worktree_name_map(extracted_dir: Path, project_dir: Path) -> dict[str, str]:
    """Map archived worktree names onto destination worktree names.

    If the archive contains exactly one worktree and it differs from the
    current worktree name, remap it to the current worktree so imported
    transcripts/journal are immediately visible from the destination.
    Multi-worktree archives preserve names verbatim.
    """
    from synapt.recall.core import _worktree_name

    worktrees_root = extracted_dir / "worktrees"
    if not worktrees_root.is_dir():
        return {}

    archived = sorted(p.name for p in worktrees_root.iterdir() if p.is_dir())
    current = _worktree_name(project_dir)
    if len(archived) == 1 and archived[0] != current:
        return {archived[0]: current}
    return {name: name for name in archived}


def _copytree_contents(src: Path, dst: Path) -> None:
    """Copy all contents from *src* into *dst*."""
    dst.mkdir(parents=True, exist_ok=True)
    for path in sorted(src.rglob("*")):
        rel = path.relative_to(src)
        target = dst / rel
        if path.is_dir():
            target.mkdir(parents=True, exist_ok=True)
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)


def _merge_transcript_archives(src_dir: Path, dst_dir: Path) -> int:
    """Merge transcript archive files with size-based dedup semantics."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    merged = 0
    for src_file in sorted(src_dir.glob("*.jsonl")):
        merged += take_in(src_file, dst_dir / src_file.name)
    return merged


def _merge_jsonl_lines(src_path: Path, dst_path: Path, *, journal: bool = False) -> int:
    """Append unique raw JSONL lines from *src_path* into *dst_path*.

    The lines already there are read only once the lock is held: another writer may add a line between a read and the
    lock, and it would then be written twice. A *journal* is opened with the journal's own lock and second look: a
    compaction renames a new file over the journal, and what was read or written before is lost.

    A line that is no UTF-8 is carried over as the bytes it is, and found again on the next merge.
    """
    if not src_path.exists():
        return 0
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    from synapt.recall._filelock import lock_exclusive, write_line
    if journal:
        from synapt.recall.journal import _open_locked

        out = _open_locked(dst_path, "a+")
        out.reconfigure(errors="surrogateescape")
    else:
        out = open(dst_path, "a+", encoding="utf-8", errors="surrogateescape")

    added = 0
    with out:
        if not journal:
            lock_exclusive(out)
        out.seek(0)
        existing = {line.rstrip("\n") for line in out if line.strip()}
        out.seek(0, 2)
        with open(src_path, encoding="utf-8", errors="surrogateescape") as src:
            for line in src:
                raw = line.rstrip("\n")
                if not raw or raw in existing:
                    continue
                write_line(out, raw)
                existing.add(raw)
                added += 1
    return added


def _replace_text(path: Path, text: str | bytes) -> None:
    """Write *text* to a second name and rename it over *path*: a stop leaves the old file or the new one, never half.

    Bytes are written as they are; text as UTF-8, with the line ends of the platform.

    The second name is always the same, so call it with the build lock held. A linked *path* stays a link, and a file
    that was closed to others stays closed.
    """
    path = Path(os.path.realpath(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    half = path.with_name(f".{path.name}.tmp")
    half.unlink(missing_ok=True)
    mode = stat.S_IMODE(path.stat().st_mode) if path.exists() else None
    # The mode is there before the first word is: a chmod afterwards would leave the text open for a moment.
    fd = os.open(half, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666 if mode is None else mode)
    with os.fdopen(fd, "wb") if isinstance(text, bytes) else os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(text)
    if mode is not None:
        os.chmod(half, mode)  # gives back what the umask took
    os.replace(half, path)


def _merge_reminders(src_path: Path, dst_path: Path) -> dict:
    """Merge reminder JSON arrays by reminder ID; returns what the summary says.

    An imported file that cannot be read is passed over and named. This store's file that cannot be read is kept
    beside itself before the imported list is written; when it cannot be kept, or cannot be read at all, it is left
    as it is. An entry of this store's file that has no ID goes back as it was.
    """
    from synapt.recall.reminders import RemindersUnreadable, keep_unreadable, read_entries, said_for_failure

    try:
        src_items = read_entries(src_path)
    except (RemindersUnreadable, OSError):
        return {"reminders_unread": True}
    said = {}
    try:
        dst_items = read_entries(dst_path)
    except RemindersUnreadable as exc:
        try:
            said["reminders_kept"] = str(keep_unreadable(exc))
        except RemindersUnreadable as refused:
            return {"reminders_not_merged": said_for_failure(refused)}
        dst_items = []
    except OSError as exc:
        return {"reminders_not_merged": said_for_failure(exc)}

    def has_id(item) -> bool:
        return isinstance(item, dict) and isinstance(item.get("id"), str) and bool(item["id"])

    merged: dict[str, dict] = {}
    for item in dst_items:
        if has_id(item):
            merged[item["id"]] = item
    for item in src_items:
        if has_id(item):
            merged[item["id"]] = item
    left = [item for item in dst_items if not has_id(item)]

    _replace_text(dst_path, json.dumps(list(merged.values()) + left, indent=2, sort_keys=True))
    return said


def _write_knowledge_jsonl(nodes: list[dict], path: Path, keep: list[bytes] = (), held=None,
                           set_aside: list | None = None) -> None:
    """Rewrite ``knowledge.jsonl`` from deduplicated knowledge nodes, then the lines *keep* that held no fact, as they were.

    *held* is the save lock the caller took on *path* before it read the file; without one this takes it. What the
    rewrite sets aside goes into *set_aside* (see ``knowledge._replace_store``).
    """
    from synapt.recall.knowledge import _replace_store, _store_locked

    ordered = sorted(nodes, key=lambda n: (n.get("updated_at", ""), n.get("id", "")))
    text = "".join(json.dumps(node, sort_keys=True) + "\n" for node in ordered).encode("utf-8")
    data = text + b"".join(line + b"\n" for line in keep)
    if held is not None:
        _replace_store(held, path, data, set_aside)
        return
    with _store_locked(path, create=True) as f:
        _replace_store(f, path, data, set_aside)


def _merge_knowledge_nodes(local_nodes: list[dict], imported_nodes: list[dict]) -> list[dict]:
    """Merge knowledge nodes by ID, keeping the newest version."""
    merged: dict[str, dict] = {}
    for node in local_nodes:
        if node.get("id"):
            merged[node["id"]] = node
    for node in imported_nodes:
        node_id = node.get("id")
        if not node_id:
            continue
        existing = merged.get(node_id)
        if existing is None or node.get("updated_at", "") >= existing.get("updated_at", ""):
            merged[node_id] = node
    return list(merged.values())


def _is_empty(chunk) -> bool:
    return not (chunk.user_text or chunk.assistant_text or chunk.tool_content)


def _merge_chunks(local_chunks, imported_chunks):
    """Merge transcript chunks by stable chunk ID. The local chunk wins, unless it is empty and the other is not.

    Two sessions can share the short id that names their turns, one in each store. So the imported turns are
    named against ours first; ours keep their names.
    """
    from synapt.recall.core import settle_turn_names

    settle_turn_names(imported_chunks, {c.id: c.session_id for c in local_chunks})
    merged: dict[str, object] = {}
    for chunk in local_chunks:
        merged[chunk.id] = chunk
    for chunk in imported_chunks:
        if chunk.id not in merged or (_is_empty(merged[chunk.id]) and not _is_empty(chunk)):
            merged[chunk.id] = chunk
    chunks = list(merged.values())
    chunks.sort(key=lambda c: (c.timestamp, c.session_id, c.turn_index, c.id))
    return chunks


def _merge_pending_contradictions(local_items: list[dict], imported_items: list[dict]) -> list[dict]:
    """Merge pending contradictions by semantic key. The local row wins; the archive's fills only what it leaves empty."""
    merged: dict[tuple, dict] = {}
    for item in local_items + imported_items:
        key = (
            item.get("old_node_id"),
            item.get("new_content"),
            item.get("category"),
            item.get("reason"),
            tuple(item.get("source_sessions", [])),
            item.get("claim_text"),
        )
        merged[key] = {**item, **{name: value for name, value in merged.get(key, {}).items() if value not in (None, "")}}
    return list(merged.values())


def _manifest_from_chunks(chunks: list, extra_manifests: list[dict]) -> dict:
    """Build merged manifest metadata from transcript chunks."""
    sessions: dict[str, dict] = {}
    for chunk in chunks:
        entry = sessions.setdefault(
            chunk.session_id,
            {"chunk_count": 0, "min_ts": chunk.timestamp or "", "max_ts": chunk.timestamp or ""},
        )
        entry["chunk_count"] += 1
        if chunk.timestamp:
            if not entry["min_ts"] or chunk.timestamp < entry["min_ts"]:
                entry["min_ts"] = chunk.timestamp
            if not entry["max_ts"] or chunk.timestamp > entry["max_ts"]:
                entry["max_ts"] = chunk.timestamp

    source_files: list[str] = []
    for manifest in extra_manifests:
        for path in manifest.get("source_files", []) or []:
            if path not in source_files:
                source_files.append(path)

    result = {
        "chunk_count": len(chunks),
        "session_count": len(sessions),
        "sessions": sessions,
        "build_timestamp": datetime.now(timezone.utc).isoformat(),
    }
    if source_files:
        result["source_files"] = source_files
    return result


def _load_index_state(index_dir: Path, *, with_text: bool) -> tuple[list, dict, list[dict], list[dict]]:
    """Load chunks, manifest, knowledge, and pending contradictions from *index_dir*.

    A loaded index holds its chunks without their text until something asks for it. Pass with_text=True when the
    chunks are saved again: it is read here, before the store closes.
    """
    if not _has_index(index_dir):
        return [], {}, [], []

    from synapt.recall.core import TranscriptIndex

    index = TranscriptIndex.load(index_dir, use_embeddings=False)
    try:
        db = index._db
        manifest = db.load_manifest() if db else {}
        knowledge = db.load_knowledge_nodes(status=None) if db else []
        pending = db.list_pending_contradictions() if db else []
        chunks = headers = list(index.chunks)
        if with_text:
            chunks = index._materialize_all_chunks()
            # A chunk that was not read is still its header: the same object, with no text and no transcript path.
            unread = [c for c, h in zip(chunks, headers) if c is h and _is_empty(c) and not c.transcript_path]
            if index._lazy_chunks and unread:
                raise RuntimeError(f"some chunks in {index_dir} could not be read. Nothing was changed.")
        return chunks, manifest, knowledge, pending
    finally:
        if index._db is not None:
            index._db.close()


def _folder_bytes(folder: Path) -> int:
    return sum(p.stat().st_size for p in folder.rglob("*") if p.is_file())


def _carry_over(index_dir: Path, incoming: Path) -> bool:
    """Take the search history and the packed transcripts of *index_dir* into *incoming*, where they still fit: a merge
    keeps the names of the local turns. False when the history could not be read; it is then in the earlier index only.
    """
    from synapt.recall.transcript_pack import pack_dir

    if pack_dir(index_dir).is_dir():
        shutil.copytree(pack_dir(index_dir), pack_dir(incoming))
    history, copy = index_dir / "access.db", incoming / "access.db"
    if not history.is_file():
        return True
    try:
        # SQLite's own copy: the last rows may still be in the -wal, and another program may be writing
        with contextlib.closing(sqlite3.connect(history, timeout=30)) as src, contextlib.closing(sqlite3.connect(copy)) as dst:
            src.backup(dst)
            whole = dst.execute("PRAGMA quick_check(1)").fetchone()[0] == "ok"
    except sqlite3.OperationalError:  # a full disk, a lock: not the file's fault, so the import stops and changes nothing
        raise
    except sqlite3.DatabaseError:
        whole = False
    if not whole:
        copy.unlink(missing_ok=True)
        return False
    shutil.copymode(history, copy)
    return True


def _has_history_or_packs(index_dir: Path) -> bool:
    """True when *index_dir*, opened once by this version, holds recorded searches or packed transcripts."""
    from synapt.recall.transcript_pack import read_idx

    if read_idx(index_dir):
        return True
    if not (index_dir / "access.db").is_file():
        return False
    try:
        with contextlib.closing(sqlite3.connect(index_dir / "access.db")) as conn:
            return any(conn.execute(f"SELECT 1 FROM {t} LIMIT 1").fetchone()
                       for t in ("access_log", "access_stats", "access_log_archive"))
    except sqlite3.DatabaseError:
        return False


def _swap_in_index(new_index: Path, index_dir: Path) -> tuple[Path | None, bool]:
    """Put a copy of *new_index* at *index_dir*. Return where the earlier index is kept, or None if it held no data, and
    whether its search history came along. Call it with the build lock held.

    The copy is made beside the live index and swapped in by two renames, so a failed copy never touches the live
    one. A stop between the renames is repaired by ``core.repair_stopped_merge``. The new index takes over the modes
    of the live one, so an index that was closed to others stays closed.
    """
    stamp = f"{int(time.time())}-{secrets.token_hex(4)}"
    incoming = index_dir.with_name(INDEX_INCOMING_PREFIX + stamp)
    before = index_dir.with_name(INDEX_BEFORE_PREFIX + stamp)
    try:
        for path in (new_index, *new_index.rglob("*")):
            live = index_dir / path.relative_to(new_index)
            if live.exists():
                shutil.copymode(live, path)
        incoming.mkdir(mode=0o700)  # closed while it is filled; copytree sets its mode last
        history_carried = _carry_over(index_dir, incoming)
        shutil.copytree(new_index, incoming, dirs_exist_ok=True, ignore=shutil.ignore_patterns("access.db*"))
        if index_dir.exists():
            index_dir.rename(before)
        incoming.rename(index_dir)
    except BaseException:
        if before.exists():
            repair_stopped_merge(index_dir.parent)
        shutil.rmtree(incoming, ignore_errors=True)
        raise
    if any(_is_data(p) for p in before.rglob("*")):
        return before, history_carried
    shutil.rmtree(before, ignore_errors=True)
    return None, history_carried


def _refuse_linked_index(index_dir: Path) -> None:
    """A merge puts a new folder at *index_dir*. Over a link that would cut the store off from the index it shares."""
    real = os.path.realpath(index_dir)
    if real != os.path.join(os.path.realpath(index_dir.parent), index_dir.name):
        raise ValueError(f"the index at {index_dir} is a link to {real}. Nothing was changed. "
                         "Import into the store that holds the index itself.")


def _rebuild_merged_index(
    target_index_dir: Path,
    local_index_dir: Path,
    imported_index_dir: Path,
) -> dict:
    """Merge two indexes semantically and rewrite a clean destination index."""
    from synapt.recall.core import TranscriptIndex
    from synapt.recall.knowledge import left_out, read_nodes, shown_by_lines
    from synapt.recall.storage import RecallDB

    local_chunks, local_manifest, local_nodes, local_pending = _load_index_state(local_index_dir, with_text=True)
    # The file of saved facts is written first and wins, as in every sync. The index may be missing, or be behind it.
    local_file = target_index_dir.parent / "knowledge.jsonl"
    archived_file = imported_index_dir.parent / "knowledge.jsonl"
    saved = {n.id: n.to_dict() for n in read_nodes(local_file)}
    local_nodes = [n for n in local_nodes if n.get("id") not in saved] + list(saved.values())
    build_owed = not local_chunks and any(target_index_dir.parent.glob("worktrees/*/transcripts/*.jsonl"))
    imported_chunks, imported_manifest, imported_nodes, imported_pending = _load_index_state(
        imported_index_dir, with_text=True)
    # A fact can be in the archive's file and not in its index. Where both have it, the index's row is used.
    indexed = {n.get("id") for n in imported_nodes}
    imported_nodes += [n.to_dict() for n in read_nodes(archived_file) if n.id not in indexed]
    # A fact a bad line of either file names is carried as its lines, all of them, from both files; the file step keeps
    # them as they are. Its row comes from what those lines show together, or there is none: a row of either index
    # holds no revision, so it cannot tell a line hidden now from a later save.
    hidden = left_out(local_file, archived_file)
    local_nodes, imported_nodes = (
        [n for n in nodes if n.get("id") not in hidden] for nodes in (local_nodes, imported_nodes))

    merged_chunks = _merge_chunks(local_chunks, imported_chunks)
    merged_nodes = _merge_knowledge_nodes(local_nodes, imported_nodes)
    merged_nodes += [n.to_dict() for n in shown_by_lines(hidden, local_file, archived_file)]
    merged_pending = _merge_pending_contradictions(local_pending, imported_pending)
    merged_manifest = _manifest_from_chunks(
        merged_chunks,
        [local_manifest, imported_manifest],
    )

    with tempfile.TemporaryDirectory(prefix="synapt-recall-merge-") as tmp:
        tmp_index = Path(tmp) / "index"
        tmp_index.mkdir(parents=True, exist_ok=True)
        db = RecallDB(tmp_index / "recall.db")
        try:
            index = TranscriptIndex(
                merged_chunks,
                use_embeddings=False,
                cache_dir=tmp_index,
                db=db,
            )
            index.save(tmp_index)
            db.save_knowledge_nodes(merged_nodes)
            for item in merged_pending:
                db.add_pending_contradiction(
                    old_node_id=item.get("old_node_id"),
                    new_content=item.get("new_content", ""),
                    category=item.get("category", ""),
                    reason=item.get("reason", ""),
                    source_sessions=item.get("source_sessions", []),
                    detected_by=item.get("detected_by", "archive-import"),
                    claim_text=item.get("claim_text"),
                    valid_from=item.get("valid_from"),
                    valid_until=item.get("valid_until"),
                    new_node_id=item.get("new_node_id"),
                )
            db.save_manifest(merged_manifest)
            # What consolidation took on either side stays taken; written here, so a merge that stops before the
            # swap leaves the store's own list as it was.
            from synapt.recall.consolidate import merged_consolidation_state
            from synapt.recall.sharding import live_store_path
            for key, value in merged_consolidation_state(
                    live_store_path(local_index_dir), sorted(local_index_dir.parent.glob("worktrees/*/journal.jsonl")),
                    live_store_path(imported_index_dir),
                    sorted(imported_index_dir.parent.glob("worktrees/*/journal.jsonl"))).items():
                db.set_metadata(key, value)
        finally:
            db.close()

        kept, history_carried = _swap_in_index(tmp_index, target_index_dir)

    return {
        "chunk_count": len(merged_chunks),
        "knowledge_count": len(merged_nodes),
        "pending_contradiction_count": len(merged_pending),
        "build_owed": build_owed,
        "kept_index": str(kept) if kept else None,
        "kept_index_bytes": _folder_bytes(kept) if kept else 0,
        "history_unread": not history_carried,
        "archive_extras_left_out": _has_history_or_packs(imported_index_dir),
        "saved": saved,
    }


def store_holds_data(store: Path) -> bool:
    """True when *store* has any file besides locks, a build's running marker, logs, settings and sync state. A linked folder counts as data."""
    if not store.is_dir():
        return False
    for path in store.rglob("*"):
        rel = path.relative_to(store)
        if path.is_dir() and not path.is_symlink():
            continue
        if rel.parts[0].endswith(".lock.waiting") or path.name.endswith((".lock", ".log")):
            continue
        if rel.as_posix() not in _LOCAL_FILES + (
            "hook-runs.jsonl", "build-deferrals.jsonl", "spawn_state.json", "build.running",
        ):
            return True
    return False


def _take_build_lock(store: Path, unchanged: str = "Nothing was changed.", wait: float = 0) -> int:
    """The build lock of *store*, or RuntimeError when a build still holds it after *wait* seconds."""
    from synapt.recall.cli import _acquire_build_lock, _build_lock_busy_message

    lock = _acquire_build_lock(store, timeout=wait)
    if lock is None:
        raise RuntimeError(f"a build is using {store} ({_build_lock_busy_message(store)}). "
                           f"{unchanged} Try again when it ends.")
    return lock


def _swap_in_store(new_store: Path, store: Path) -> Path | None:
    """Put a copy of *new_store* at *store*; return where the earlier store is kept, or None if it held no data.

    The copy is made beside the live store and swapped in by two renames, so a failed copy never touches the live
    one. A stop between the renames is repaired by ``core._repair_stopped_import``.
    """
    from synapt.recall.cli import _release_build_lock

    stamp = f"{int(time.time())}-{secrets.token_hex(4)}"
    incoming = store.with_name(INCOMING_PREFIX + stamp)
    before = store.with_name(BEFORE_IMPORT_PREFIX + stamp)
    store.parent.mkdir(parents=True, exist_ok=True)
    lock = _take_build_lock(store) if store.exists() else None
    try:
        shutil.copytree(new_store, incoming)
        if store.exists():
            if os.name == "nt" and lock is not None:  # Windows does not rename a folder with an open file in it
                _release_build_lock(lock)
                lock = None
            store.rename(before)
        incoming.rename(store)
    except BaseException:
        if before.exists():
            if store.exists():  # something made a new store in the gap; keep it, out of the way
                store.rename(store.with_name(f"recall.made-during-import-{stamp}"))
            before.rename(store)
        shutil.rmtree(incoming, ignore_errors=True)
        raise
    finally:
        if lock is not None:
            _release_build_lock(lock)
    if store_holds_data(before):
        return before
    shutil.rmtree(before, ignore_errors=True)
    return None


def import_notes(summary: dict) -> list[str]:
    """The lines a person needs after an import, for the command and the tool."""
    notes = []
    if summary.get("settings_skipped"):
        notes.append("Settings in the archive were not imported. Yours are unchanged.")
    if summary.get("kept_store"):
        notes.append(f"Your earlier store is kept at {summary['kept_store']} "
                     f"({summary.get('kept_bytes', 0) / 1e6:.1f} MB). Delete it when you no longer need it.")
        notes.append("Restart your agent so it opens the new store.")
    if summary.get("kept_index"):
        notes.append(f"Your earlier index is kept at {summary['kept_index']} "
                     f"({summary.get('kept_index_bytes', 0) / 1e6:.1f} MB). It holds your earlier memory in full, and "
                     "`synapt recall redact` does not change it. Delete it when you no longer need it.")
        notes.append("Restart your agent so it opens the new index. Do not work in recall while an import runs: "
                     "what is saved or searched then can be missing from the new index.")
    if summary.get("reminders_kept"):
        notes.append(f"Your reminders file could not be read, so the archive's reminders were written in its place. "
                     f"It is kept as it was at {summary['reminders_kept']}, and it can be mended by hand.")
    if summary.get("reminders_not_merged"):
        notes.append(f"The archive's reminders were not merged in: {summary['reminders_not_merged']}.")
    if summary.get("reminders_unread"):
        notes.append("The reminders file in the archive could not be read, so no reminders were taken from it. "
                     "Yours are unchanged.")
    if summary.get("history_unread"):
        notes.append("Your search history could not be read, so the new index starts without it. "
                     "The file is still in the earlier index.")
    if summary.get("archive_extras_left_out"):
        notes.append("The search history and packed transcripts of the archive were not merged in. "
                     "They are still in the archive.")
    if summary.get("build_owed"):
        notes.append("Your index was missing or empty, so your earlier turns are not in the merged one. "
                     "Run `synapt recall build` to bring them back.")
    if summary.get("set_aside"):
        notes.append(summary["set_aside"])
    if summary.get("knowledge_not_written"):
        notes.append(f"Your saved facts file was NOT rewritten and is as it was: {summary['knowledge_not_written']}. "
                     "The index holds the facts of the archive; import it again when the file can be written.")
    return notes


def import_recall_archive(
    project_dir: Path | None,
    archive_path: Path,
    *,
    mode: str | None = None,
) -> dict:
    """Import a portable recall archive into *project_dir*.

    ``mode="replace"`` restores the archived data and keeps this store's own
    settings and sync state (``_LOCAL_FILES``). The earlier store is kept beside
    the new one; the summary carries it as ``kept_store`` and ``kept_bytes``.
    ``mode="merge"`` merges transcripts, journals, channels, reminders,
    and reconstructs a merged monolithic recall index from both sources. This
    store's own search history and packed transcripts stay in use; its earlier
    index is kept beside the new one (``kept_index``, ``kept_index_bytes``).

    With no mode, an import into a store without data is a replace, and one into
    a store that holds data raises ValueError and changes nothing.

    *project_dir* follows the same rule as :func:`export_recall_archive`:
    ``None`` resolves via ``SYNAPT_RECALL_ROOT`` / ``GRIPSPACE_ROOT`` and
    inference; an explicit root suppresses the override, so pass one only when
    you truly know it. The root is worked out once and the archive lands in the
    store inside it, never in one further up. An explicit root from which recall
    uses another store raises ValueError and changes nothing.

    The returned summary's ``data_dir`` is the RESOLVED destination store
    this import wrote into, recorded after inference. The archive's own
    origin store (its manifest ``data_dir``) is carried as
    ``source_data_dir`` so the two are never confused: one names where the
    bytes came from, the other where they landed. Archives written before
    the manifest carried ``data_dir`` have no provenance to report, and the
    key is omitted rather than set to ``None``, so absent reads as absent.
    ``settings_skipped`` is True when the archive held a config file.
    """
    if mode not in {None, "replace", "merge"}:
        raise ValueError("mode must be 'replace' or 'merge'")
    project_dir, data_dir = _store_for_archive(project_dir, "import into", "Nothing was changed.")
    if mode is None:
        if store_holds_data(data_dir):
            raise ValueError(
                f"the store at {data_dir} already holds data. Nothing was changed. Choose merge to add the archive to "
                "it, or replace to swap it for the archive (your earlier store is kept beside it). "
                "On the command line: --merge or --replace."
            )
        mode = "replace"
    archive_path = archive_path.expanduser().resolve()
    manifest = _load_archive_manifest(archive_path)

    with tempfile.TemporaryDirectory(prefix="synapt-recall-import-") as tmp, contextlib.ExitStack() as at_end:
        extracted_dir = Path(tmp) / "archive"
        extracted_dir.mkdir(parents=True, exist_ok=True)
        settings_skipped = _safe_extract_archive(archive_path, extracted_dir)
        _refuse_missing_shards(extracted_dir / "index", manifest)

        if mode == "replace":
            wt_map = _worktree_name_map(extracted_dir, project_dir)
            for src_name, dst_name in wt_map.items():
                if src_name == dst_name:
                    continue
                src_wt = extracted_dir / "worktrees" / src_name
                dst_wt = extracted_dir / "worktrees" / dst_name
                if src_wt.exists() and not dst_wt.exists():
                    src_wt.rename(dst_wt)

            for name in _LOCAL_FILES + _KEPT_BY_REPLACE:
                if (data_dir / name).is_file():
                    shutil.copy2(data_dir / name, extracted_dir / name)
            kept = _swap_in_store(extracted_dir, data_dir)
            summary = dict(manifest)
            summary["kept_store"] = str(kept) if kept else None
            summary["kept_bytes"] = _folder_bytes(kept) if kept else 0
            source_store = summary.pop("data_dir", None)
            if source_store is not None:
                summary["source_data_dir"] = source_store
            summary["data_dir"] = str(data_dir)
            summary["mode"] = "replace"
            summary["settings_skipped"] = settings_skipped
            return summary

        # Merge mode
        from synapt.recall.cli import _release_build_lock

        data_dir.mkdir(parents=True, exist_ok=True)
        at_end.callback(_release_build_lock, _take_build_lock(data_dir))  # held to the end of the merge
        _refuse_linked_index(data_dir / "index")
        repair_stopped_merge(data_dir)

        # The index first: it reads every chunk of both stores, and refuses before anything is written.
        merged_index_stats = _rebuild_merged_index(
            data_dir / "index",
            data_dir / "index",
            extracted_dir / "index",
        )

        saved = merged_index_stats.pop("saved")

        # Merge per-worktree transcripts and journals
        imported_worktrees = extracted_dir / "worktrees"
        if imported_worktrees.is_dir():
            from synapt.recall.journal import compact_journal

            wt_map = _worktree_name_map(extracted_dir, project_dir)
            for wt_dir in sorted(p for p in imported_worktrees.iterdir() if p.is_dir()):
                dst_wt_name = wt_map.get(wt_dir.name, wt_dir.name)
                dst_wt = data_dir / "worktrees" / dst_wt_name
                src_transcripts = wt_dir / "transcripts"
                if src_transcripts.is_dir():
                    _merge_transcript_archives(src_transcripts, dst_wt / "transcripts")
                src_journal = wt_dir / "journal.jsonl"
                if src_journal.is_file():
                    _merge_jsonl_lines(src_journal, dst_wt / "journal.jsonl", journal=True)
                    compact_journal(dst_wt / "journal.jsonl")

        # Merge channels by appending unique JSONL lines. Leave local DB/cursors intact.
        imported_channels = extracted_dir / "channels"
        if imported_channels.is_dir():
            dst_channels = data_dir / "channels"
            for src_file in sorted(imported_channels.glob("*.jsonl")):
                _merge_jsonl_lines(src_file, dst_channels / src_file.name)

        # Merge small root-level state files.
        imported_reminders = extracted_dir / "reminders.json"
        reminders_said = {}
        if imported_reminders.is_file():
            reminders_said = _merge_reminders(imported_reminders, data_dir / "reminders.json")

        imported_dedup = extracted_dir / "dedup_decisions.jsonl"
        if imported_dedup.is_file():
            _merge_jsonl_lines(imported_dedup, data_dir / "dedup_decisions.jsonl")

        imported_summaries = extracted_dir / "compaction-summaries.json"
        if imported_summaries.is_file() and not (data_dir / imported_summaries.name).exists():
            shutil.copy2(imported_summaries, data_dir / imported_summaries.name)

        from synapt.recall.knowledge import (
            SetAsideFailed, _store_locked, kept_lines, left_out, read_nodes, set_aside_note, unreadable_lines)

        set_aside: list = []
        not_set_aside = ""

        # Regenerate knowledge.jsonl from merged DB state if we have one.
        merged_chunks, _manifest, merged_nodes, _pending = _load_index_state(data_dir / "index", with_text=False)
        kn = data_dir / "knowledge.jsonl"
        archived = extracted_dir / "knowledge.jsonl"
        brought = kept_lines(archived, left_out(archived))
        # The store's file is read under the lock a save takes, held to the replace, so no save lands in between.
        with _store_locked(kn, create=bool(merged_nodes or brought)) as held:
            # A line of either file that holds no fact is kept as it was, and so is every line of a fact such a line
            # names, which is not written from the merged facts. One the store has already is not added again, so
            # the same archive imported twice adds its lines once.
            hidden = left_out(kn, archived)
            # A line both files hold takes the archive's place: at one revision the line read last is shown, and
            # shown_by_lines, which gave the index its row, read the archive's file last.
            own = kept_lines(kn, hidden)
            brought = list(dict.fromkeys(reversed(kept_lines(archived, hidden))))[::-1]
            both = set(brought)
            added = len(both - set(own))
            keep = [line for line in own if line not in both] + brought
            bad = set(unreadable_lines(kn)) | set(unreadable_lines(archived))
            unreadable = sum(line in bad for line in keep)
            # With no fact on either side the file is still written when the archive brings lines, or they would be
            # lost.
            if merged_nodes or added:
                # What another program saved or changed since the merge read the file stays; a sync takes it into
                # the index.
                late = {n.id: n.to_dict() for n in read_nodes(kn) if n.to_dict() != saved.get(n.id)}
                merged_nodes = [n for n in merged_nodes if n.get("id") not in late] + list(late.values())
                try:
                    _write_knowledge_jsonl([n for n in merged_nodes if n.get("id") not in hidden], kn, keep, held,
                                           set_aside)
                except SetAsideFailed as exc:
                    # The file stays as it was; the index already holds the merged facts, and the next import of
                    # the same archive writes the file.
                    not_set_aside = str(exc)

        summary = dict(manifest)
        summary.update(merged_index_stats)
        source_store = summary.pop("data_dir", None)
        if source_store is not None:
            summary["source_data_dir"] = source_store
        summary["data_dir"] = str(data_dir)
        summary["mode"] = "merge"
        summary["saved_lines_unreadable"] = unreadable
        summary.update(reminders_said)
        summary["set_aside"] = set_aside_note(set_aside, kn)
        summary["knowledge_not_written"] = not_set_aside
        summary["settings_skipped"] = settings_skipped
        summary["session_count"] = len({c.session_id for c in merged_chunks})
        return summary


# ---------------------------------------------------------------------------
# Sync configuration
# ---------------------------------------------------------------------------

DEFAULT_CONFIG = {
    "sync": {
        "provider": None,  # "hf" when configured
        "repo_id": None,
        "auto_sync": False,
        "extra_files": [],  # project-relative paths to upload alongside transcripts
    }
}


def load_sync_config(project_dir: Path) -> dict:
    """Load sync config from .synapt/recall/config.json, or return defaults."""
    config_path = _data_dir(project_dir) / "config.json"
    if config_path.exists():
        try:
            with open(config_path, encoding="utf-8") as f:
                return json.load(f)
        except (json.JSONDecodeError, OSError):
            pass
    return copy.deepcopy(DEFAULT_CONFIG)


def save_sync_config(project_dir: Path, config: dict) -> Path:
    """Save sync config to .synapt/recall/config.json (atomic write)."""
    from synapt.recall.core import atomic_json_write

    config_path = _data_dir(project_dir) / "config.json"
    config_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_json_write(config, config_path)
    return config_path


def agree_to_upload(project_dir: Path, repo_id: str) -> None:
    """Keep that the person chose *repo_id* for this project's store."""
    allow(_data_dir(project_dir).parent.parent, upload=repo_id)


def require_agreed_upload(project_dir: Path, repo_id: object) -> None:
    """Return only when the person chose *repo_id* for this store on this computer; else SyncRefused, and a note that
    session start prints."""
    store = _data_dir(project_dir)
    if isinstance(repo_id, str) and allowed(store.parent.parent).get("upload") == repo_id:
        return
    shown = re.sub(r"[^\w./-]", "?", str(repo_id))[:120]
    exc = SyncRefused(
        f"The settings of this project name {shown} for its transcripts, and nobody chose that on this computer. "
        f"Nothing was sent. If it is yours, run: synapt recall setup --sync hf:{shown}"
    )
    _keep_refusal(store, exc)
    raise exc


def _keep_refusal(store: Path, exc: Exception) -> None:
    try:
        store.mkdir(parents=True, exist_ok=True)
        (store / SYNC_REFUSED_FILE).write_text(f"{exc}\n", encoding="utf-8")
    except OSError:
        pass


# ---------------------------------------------------------------------------
# Local archiving
# ---------------------------------------------------------------------------


def archive_transcripts(project_dir: Path, source_dir: Path, budget: CopyBudget | None = None) -> list[Path]:
    """Copy new transcript files from Claude Code's source dir to the project archive.

    Each copy is scrubbed as it is made. Skips a source whose size AND time are
    those the copy was made from (see ``transcript_copy``). Reads it again if it
    grew, or was modified without changing length. Preserves the copy when the
    source shrinks (e.g., /clear truncated the transcript).

    Args:
        project_dir: Root of the project (where .synapt/recall/ lives).
        source_dir: Claude Code transcript dir (~/.claude/projects/<slug>/).
        budget: how long the step may take, for a hook; without one it does every file.

    Returns:
        List of newly copied file paths in the archive.
    """
    archive_dir = project_archive_dir(project_dir)
    keep_out_of_git(project_data_dir(project_dir))
    archive_dir.mkdir(parents=True, exist_ok=True)

    return update_copies(
        ((src_file, archive_dir / src_file.name) for src_file in sorted(source_dir.glob("*.jsonl"))), budget)


# ---------------------------------------------------------------------------
# HuggingFace sync
# ---------------------------------------------------------------------------


def _text_of(file: Path) -> str:
    try:
        return file.read_text(encoding="utf-8", errors="replace") if file.is_file() else ""
    except OSError:
        return ""


def _get_hf_token() -> str | None:
    """The person's Hugging Face token, from HF_TOKEN. A project's .env is not asked: that key may be another's."""
    return os.environ.get("HF_TOKEN") or None


SYNC_REFUSED_FILE = "sync-refused.txt"


class SyncRefused(RuntimeError):
    """An upload was not started; the message says why and what to do."""


def _repo_private_setting(api, repo_id: str):
    return getattr(api.repo_info(repo_id, repo_type="dataset", timeout=10), "private", None)


def _require_private_repo(api, repo_id: str) -> None:
    """Return only when the dataset repo reads back as private; create it when it cannot be read.

    An existing repo is never changed. The setting is read again after a create, which ignores the private
    argument when the repo is already there. A failed create does not decide: a token may write to a repo it
    cannot create. Only a plain True passes.
    """
    settings = f"https://huggingface.co/datasets/{repo_id}/settings"
    try:
        private = _repo_private_setting(api, repo_id)
    except Exception:
        try:
            api.create_repo(repo_id, repo_type="dataset", private=True, exist_ok=True)
        except Exception:
            pass  # the read below decides
        try:
            private = _repo_private_setting(api, repo_id)
        except Exception as exc:
            raise SyncRefused(
                f"The settings of {repo_id} could not be read ({type(exc).__name__}). Nothing was uploaded now. "
                "Check the repo name, your token and the network, then try again."
            ) from exc
    if private is True:
        return
    if private is False:
        raise SyncRefused(
            f"{repo_id} is public: anyone can read the transcripts already in it. Nothing was uploaded now. "
            f"Make it private at {settings}"
        )
    raise SyncRefused(
        f"{repo_id} does not say whether it is private. Nothing was uploaded now. Check it at {settings}"
    )


UPLOAD_COPIES_DIR = "upload_copies"
_LEFT_COPY_AGE_S = 3600


def _upload_copy(project_dir: Path, suffix: str) -> Path:
    """An empty file in the store for the scrubbed copy of one upload; only its owner can read it."""
    folder = _data_dir(project_dir) / UPLOAD_COPIES_DIR
    folder.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=folder, suffix=suffix)
    os.close(fd)
    return Path(name)


def remove_left_copies(data_dir: Path) -> None:
    """Remove the copies a killed upload left behind. A younger one may belong to an upload that still runs."""
    for left in (data_dir / UPLOAD_COPIES_DIR).glob("*"):
        try:
            if time.time() - left.stat().st_mtime > _LEFT_COPY_AGE_S:
                left.unlink(missing_ok=True)
        except OSError:
            pass


def _record_upload(project_dir: Path, uploaded_sizes: dict[str, int]) -> None:
    """Write the upload time and list now, after each file, so that an upload that is stopped leaves both true."""
    from synapt.recall.core import atomic_json_write

    atomic_json_write(uploaded_sizes, _data_dir(project_dir) / "upload_manifest.json")
    _set_last_sync_time(project_dir)


def upload_to_hf(
    project_dir: Path,
    repo_id: str,
    token: str | None = None,
    extra_files: list[str] | None = None,
) -> int:
    """Upload new transcript archives to HuggingFace dataset.

    Compares local archive files against what's already on HF, uploads only
    new or changed files. A file that fails is skipped; returns count of uploaded files.
    Sends only to a private repo.

    Args:
        project_dir: Project root containing .synapt/recall/transcripts/.
        repo_id: HuggingFace dataset repo ID (e.g., "user/synapt-session-logs").
        token: HF API token. Falls back to _get_hf_token().
        extra_files: Project-relative paths to upload alongside transcripts
            (e.g., ["docs/audit.jsonl"]).  Scrubbed like the transcripts. One
            that is not text, or resolves outside the project, is skipped with a printed line.

    Returns:
        Number of files uploaded.

    Raises:
        SyncRefused: the repo is not private, or its setting could not be read. Nothing was sent.
    """
    token = token or _get_hf_token()
    if not token:
        if any("HF_TOKEN=" in _text_of(folder / ".env") for folder in {project_dir, Path.cwd()}):
            print("synapt: nothing was uploaded. HF_TOKEN is not set in your environment, and a token in a project's "
                  ".env is no longer used.", file=sys.stderr)
        return 0

    try:
        from huggingface_hub import HfApi
    except ImportError:
        return 0

    api = HfApi(token=token)
    # The hook's stderr is not shown to the user, so a refusal also leaves a note that session start prints
    # until a later check passes.
    note = _data_dir(project_dir) / SYNC_REFUSED_FILE
    try:
        _require_private_repo(api, repo_id)
    except SyncRefused as exc:
        _keep_refusal(note.parent, exc)
        raise
    try:
        note.unlink(missing_ok=True)
    except OSError:
        pass

    # --- Transcript upload from all worktrees ---
    from synapt.recall.core import all_worktree_archive_dirs

    # Collect (worktree_name, file) pairs for namespaced upload
    local_entries: list[tuple[str, Path]] = []
    for archive_dir in all_worktree_archive_dirs(project_dir):
        # archive_dir is <main>/.synapt/recall/worktrees/<name>/transcripts/
        wt_name = archive_dir.parent.name
        for f in sorted(archive_dir.glob("*.jsonl")):
            local_entries.append((wt_name, f))

    # Track uploads by worktree-qualified key: "<wt_name>/<filename>" -> size
    manifest_path = _data_dir(project_dir) / "upload_manifest.json"
    uploaded_sizes: dict[str, int] = {}
    try:
        if manifest_path.exists():
            uploaded_sizes = json.loads(manifest_path.read_text())
    except (json.JSONDecodeError, OSError):
        pass

    remove_left_copies(_data_dir(project_dir))

    # Scrub secrets before uploading to HF
    from synapt.recall.scrub import scrub_text

    uploaded = 0
    for wt_name, local_file in local_entries:
        manifest_key = f"{wt_name}/{local_file.name}"
        local_size = local_file.stat().st_size
        if manifest_key in uploaded_sizes and local_size == uploaded_sizes[manifest_key]:
            continue
        # Backward compat: also skip if tracked under the old flat key
        if local_file.name in uploaded_sizes and local_size == uploaded_sizes[local_file.name]:
            # Migrate manifest key to namespaced format
            uploaded_sizes[manifest_key] = uploaded_sizes.pop(local_file.name)
            continue
        tmp_path: Path | None = None
        try:
            tmp_path = _upload_copy(project_dir, ".jsonl")
            scrub_jsonl(local_file, tmp_path)
            api.upload_file(
                path_or_fileobj=str(tmp_path),
                path_in_repo=f"transcripts/{wt_name}/{local_file.name}",
                repo_id=repo_id,
                repo_type="dataset",
            )
            uploaded_sizes[manifest_key] = local_size
            uploaded += 1
            _record_upload(project_dir, uploaded_sizes)
        except Exception:
            continue
        finally:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)

    # --- Extra project files (e.g., audit.jsonl) — scrubbed, no dedup ---
    for rel_path in (extra_files or []):
        fp = project_dir / rel_path
        if not fp.exists():
            continue
        if not fp.resolve().is_relative_to(project_dir.resolve()):
            print(f"synapt: Not sent: {rel_path} is outside the project.", file=sys.stderr)
            continue
        tmp_path = None
        try:
            tmp_path = _upload_copy(project_dir, fp.suffix)
            if fp.suffix == ".jsonl":
                scrub_jsonl(fp, tmp_path)
            else:
                tmp_path.write_bytes(scrub_text(fp.read_bytes().decode("utf-8")).encode("utf-8"))
            api.upload_file(
                path_or_fileobj=str(tmp_path),
                path_in_repo=fp.name,
                repo_id=repo_id,
                repo_type="dataset",
            )
            uploaded += 1
            _record_upload(project_dir, uploaded_sizes)
        except UnicodeDecodeError:
            print(f"synapt: Not sent: {rel_path} is not text, so it cannot be scrubbed.", file=sys.stderr)
            continue
        except Exception:
            continue
        finally:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)

    return uploaded


# ---------------------------------------------------------------------------
# Sync debounce — avoid repeated HF uploads during active sessions
# ---------------------------------------------------------------------------

_SYNC_DEBOUNCE_FILE = "last_sync_time"


def _get_last_sync_time(project_dir: Path) -> float:
    """Read the last sync timestamp from .synapt/recall/last_sync_time."""
    ts_path = _data_dir(project_dir) / _SYNC_DEBOUNCE_FILE
    try:
        return float(ts_path.read_text().strip())
    except (FileNotFoundError, ValueError, OSError):
        return 0.0


def _set_last_sync_time(project_dir: Path) -> None:
    """Write the current timestamp to .synapt/recall/last_sync_time."""
    ts_path = _data_dir(project_dir) / _SYNC_DEBOUNCE_FILE
    ts_path.parent.mkdir(parents=True, exist_ok=True)
    ts_path.write_text(str(time.time()))


def should_sync(project_dir: Path, min_interval_minutes: int = 10) -> bool:
    """Check if enough time has passed since the last sync.

    Args:
        project_dir: Project root.
        min_interval_minutes: Minimum minutes between syncs.

    Returns:
        True if a sync should proceed, False if debounced.
    """
    last = _get_last_sync_time(project_dir)
    elapsed = time.time() - last
    return elapsed >= (min_interval_minutes * 60)


def download_from_hf(project_dir: Path, repo_id: str, token: str | None = None) -> int:
    """Download missing transcript archives from HuggingFace dataset.

    Handles both old flat layout (``transcripts/<session>.jsonl``) and
    new worktree-namespaced layout (``transcripts/<wt>/<session>.jsonl``).
    Old flat files go into the current worktree's archive.  Namespaced
    files go into the matching ``worktrees/<wt>/transcripts/`` dir.

    Only downloads files not already present locally. Non-fatal.

    Returns:
        Number of files downloaded.
    """
    token = token or _get_hf_token()
    if not token:
        return 0

    try:
        from huggingface_hub import HfApi, hf_hub_download
    except ImportError:
        return 0

    api = HfApi(token=token)
    try:
        repo_files = api.list_repo_files(repo_id, repo_type="dataset", token=token)
    except Exception:
        return 0

    remote_transcripts = [f for f in repo_files if f.startswith("transcripts/") and f.endswith(".jsonl")]

    # Build set of all locally known transcript filenames across all worktrees
    from synapt.recall.core import all_worktree_archive_dirs
    local_by_wt: dict[str, set[str]] = {}  # wt_name -> set of filenames
    for ad in all_worktree_archive_dirs(project_dir):
        wt_name = ad.parent.name
        local_by_wt[wt_name] = {f.name for f in ad.glob("*.jsonl")}

    # Current worktree's archive for flat (legacy) files
    default_archive = project_archive_dir(project_dir)
    default_wt_name = default_archive.parent.name
    local_by_wt.setdefault(default_wt_name, set())

    data_dir = _data_dir(project_dir)
    downloaded = 0
    for remote_path in remote_transcripts:
        parts = remote_path.split("/")  # ["transcripts", ...] or ["transcripts", "wt", "file"]

        if len(parts) == 3:
            # Namespaced: transcripts/<wt>/<session>.jsonl
            wt_name, filename = parts[1], parts[2]
        elif len(parts) == 2:
            # Legacy flat: transcripts/<session>.jsonl
            wt_name, filename = default_wt_name, parts[1]
        else:
            continue

        # Skip if already present in the matching worktree
        if filename in local_by_wt.get(wt_name, set()):
            continue

        # Determine target archive dir
        target_dir = data_dir / "worktrees" / wt_name / "transcripts"
        target_dir.mkdir(parents=True, exist_ok=True)

        try:
            # Download to HF cache, then copy to our archive.  We can't use
            # local_dir because hf_hub_download recreates the repo path
            # structure (transcripts/<wt>/file.jsonl) which doesn't match
            # our worktrees/<wt>/transcripts/ layout.  HF manages cache
            # cleanup automatically.
            cached = hf_hub_download(
                repo_id, remote_path,
                repo_type="dataset",
                token=token,
            )
            shutil.copy2(cached, target_dir / filename)
            local_by_wt.setdefault(wt_name, set()).add(filename)
            downloaded += 1
        except Exception:
            continue

    return downloaded

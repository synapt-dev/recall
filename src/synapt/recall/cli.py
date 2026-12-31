#!/usr/bin/env python3
"""CLI for synapt: build, search, and inspect per-project session indexes.

Usage:
    # One-time setup: build index, register MCP, install hook
    synapt recall setup

    # Setup with HuggingFace sync
    synapt recall setup --sync hf:user/dataset-name

    # Build index for current project
    synapt recall build

    # Build with explicit source
    synapt recall build --source ~/.claude/projects/-Users-me-Development-myproject

    # Build from ChatGPT export
    synapt recall build --chatgpt-archive ~/Downloads/chatgpt-export.zip

    # Build from HuggingFace
    HF_TOKEN=... synapt recall build --hf user/dataset-name

    # Search current project's index
    synapt recall search "quality curve" --max-chunks 5

    # Progressive search (most recent sessions first)
    synapt recall search "harness bug" --max-sessions 3

    # Search with date filtering
    synapt recall search "what errors" --after 2026-02-28 --before 2026-03-01

    # Index stats
    synapt recall stats

    # Sync transcripts to/from HuggingFace
    synapt recall sync push
    synapt recall sync pull
    synapt recall sync both

    # Install global hooks (SessionStart, SessionEnd, PreCompact)
    synapt recall install-hook

    # Hook-triggered rebuild (called by PreCompact hook)
    synapt recall rebuild
    synapt recall rebuild --sync
"""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import os
import re
import shlex
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from synapt._models._utils import error_kind_line, error_reason, error_trace, sqlite_error_text
from synapt.allowed import NotAllowed, allow, allowed, allowed_file, has_store
from synapt.ask_git import ask_git, checkout_holding
from synapt.recall._transcript_line import read_entry
from synapt.starting import WITHOUT_THE_FOLDER, own_python, program
from synapt.recall.core import (
    atomic_json_write,
    format_size,
    TranscriptIndex,
    build_index,
    capture_stop,
    project_data_dir,
    project_index_dir,
    working_folder,
    _WorkingFolder,
    project_archive_dir,
    project_worktree_dir,
    separator_slug,
    project_transcript_dir,
    project_transcript_dirs,
    all_worktree_archive_dirs,
    chat_folders_left_out,
    _gripspace_has_registered_repo,
    _is_real_user_message,
    _extract_user_text,
    _extract_assistant_content,
)
from synapt.recall.chatgpt import parse_chatgpt_archive
from synapt.recall.progress import ProgressLog, phase
from synapt.recall.storage import _schema_reads_alone  # noqa: F401  (moved; cli callers and tests import it here)
from synapt.recall.embeddings import INSTALL_MEANING, NO_PROVIDER_NOTE, get_embedding_provider
from synapt.out_of_git import keep_out_of_git
from synapt.recall.transcript_copy import CopyBudget
from synapt.recall.journal import (
    MIN_NEW_ENTRIES,
    latest_transcript_path,
    extract_session_id,
    _journal_path,
    _read_all_session_ids,
    auto_extract_entry,
    append_entry,
    split_journal_field,
)

logger = logging.getLogger("synapt.recall.cli")

_WAKE_JOURNAL_ENTRY_LIMIT = 3


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _resolve_index_dir(args: argparse.Namespace) -> Path:
    """Resolve the index directory from args or cwd."""
    if getattr(args, "index", None):
        return Path(args.index).expanduser()
    if getattr(args, "out", None):
        return Path(args.out).expanduser()
    return project_index_dir()


def _index_gripspace_root(index_dir: Path) -> Path | None:
    """The workspace root implied by *index_dir*'s own canonical layout
    (``<root>/.synapt/recall/index``). None if index_dir is not that shape --
    a ``--index`` pointed at something else cannot be safely mapped back to a
    root (same reasoning ``cold_no_caller_refresh`` already applies before it
    will touch build.lock: its ``"custom_store"`` outcome)."""
    resolved = index_dir.resolve()
    parent = resolved.parent
    if resolved.name == "index" and parent.name == "recall" and parent.parent.name == ".synapt":
        return parent.parent.parent
    return None


def _canonical_index_shape(path: Path) -> bool:
    """True when *path*, exactly as spelled, is ``<root>/.synapt/recall/index``. No resolving."""
    return path.name == "index" and path.parent.name == "recall" and path.parent.parent.name == ".synapt"


def _deferral_notice_for_index(index_dir: Path, *, own_store: bool = False) -> "str | None":
    """The memory-floor notice for the store that owns *index_dir*, or None.

    The source of truth is where the WRITER writes: ``project_data_dir(project)``, unresolved, which
    ``project_index_dir()`` is defined as the parent of. So:

    * *own_store* (the wake, and a resume with no ``--index``): the index IS the ambient store's own, so read its
      parent as spelled. No guard and no resolve: a store whose own canonical index is a symlink still finds its
      notice, because the writer wrote beside the link, not beside its target.
    * an explicit ``--index``: if the path as spelled is the canonical layout, read its parent as spelled; else if it
      resolves to the canonical layout (a link from a non-store directory), read the RESOLVED parent; else the index
      cannot be safely mapped back to a store (``_index_gripspace_root`` says so) and there is no notice, rather than
      another directory's history. The two cases need different directories, so neither "always resolve" nor
      "never resolve" is right.
    """
    from synapt.recall.build_deferrals import deferral_notice

    index_dir = Path(index_dir)
    if own_store or _canonical_index_shape(index_dir):
        return deferral_notice(index_dir.parent, index_dir)
    if _index_gripspace_root(index_dir) is None:
        return None
    resolved = index_dir.resolve()
    return deferral_notice(resolved.parent, resolved)


def _refuse_if_index_disagrees_with_source(
    args: argparse.Namespace, index_dir: Path, source_dir: Path
) -> None:
    """recall#1123: an ambient index_dir (no explicit ``--index``) resolved
    via ``GRIPSPACE_ROOT``/``SYNAPT_RECALL_ROOT`` can point at a DIFFERENT
    workspace than source_dir (cwd). Left unchecked, a caller that goes on
    to rebuild (resume's cold no-caller path is the one that does) takes
    THAT workspace's real build.lock and rebuilds ITS index using THIS
    cwd's content: a cross-workspace index corruption, not merely a wrong
    read.

    v3 (Stromus's R2 on v2, m_4422aa09): a bare root-vs-root COMPARISON
    refuses a shape that is legitimate BY DESIGN -- every real agent desk on
    this host is a filesystem SIBLING of the team's shared GRIPSPACE_ROOT,
    so ``source_root != index_root`` is true for every correctly-spawned
    desk, not just for a poisoned one. The fix is a DISCRIMINATOR, not a
    comparison: refuse only when source_dir's OWN gripspace is not itself
    POPULATED (no registered repo), reusing recall#1124's
    ``_gripspace_has_registered_repo`` -- the same signal that already
    distinguishes a real ``gr spawn``/``gr repo add`` worktree from a
    hand-built scratch dir for the marker-persistence half of this same
    incident. A populated source proves this cwd was deliberately set up as
    a desk; an unpopulated one is indistinguishable from the scratch dir a
    stray env var poisoned in the original incident.

    KNOWN LIMITATION, filed privately rather than detailed here: a
    populated gripspace belonging to a DIFFERENT TEAM than the one
    GRIPSPACE_ROOT names is not caught by this check -- "populated" only
    proves SOME repo is registered, not that it is the SAME team's. Closing
    that gap needs a registry signal this function does not have.

    Refuses before anything can touch build.lock, printing both paths and
    the fix. Skipped when ``--index`` was passed explicitly -- an explicit
    override is a deliberate choice (``project_data_dir`` suppresses the
    same env override the same way when project_dir is passed explicitly),
    and it is also the fix this refusal points the caller at.
    """
    if getattr(args, "index", None):
        return
    index_root = _index_gripspace_root(index_dir)
    if index_root is None:
        return
    source_root = project_data_dir(source_dir).parent.parent
    if index_root.resolve() == source_root.resolve():
        return
    if _gripspace_has_registered_repo(source_root):
        return
    print(
        "Error: index and source disagree on which workspace they belong to.",
        file=sys.stderr,
    )
    # Resolved for printing, not just for the comparison above: source_root and
    # index_root are already resolved (project_data_dir / _index_gripspace_root
    # both call .resolve() internally), but the raw source_dir/index_dir
    # arguments are not -- on Windows, an unresolved path can render in the
    # short 8.3 form (RUNNER~1) while its resolved sibling renders long
    # (runneradmin), so printing them unresolved beside their resolved roots
    # made the two lines of the SAME error message use two different spellings
    # of the same directory.
    print(f"  source (cwd):     {source_dir.resolve()}  ->  workspace {source_root}", file=sys.stderr)
    print(f"  index (ambient):  {index_dir.resolve()}  ->  workspace {index_root}", file=sys.stderr)
    print(
        "This usually means GRIPSPACE_ROOT or SYNAPT_RECALL_ROOT is set to a "
        "different workspace than your current directory. Fix the environment "
        "variable, or pass --index explicitly if you really mean to target "
        "that store.",
        file=sys.stderr,
    )
    sys.exit(1)


def _check_legacy_index() -> Path | None:
    """Check for old ~/.synapse-recall/<slug>/ index location."""
    slug = separator_slug()
    legacy = Path.home() / ".synapse-recall" / slug
    if os.path.exists(legacy) and (  # not legacy.exists(): the name can be too long for a file
        (legacy / "recall.db").exists() or (legacy / "chunks.jsonl").exists()
    ):
        return legacy
    return None


def _ensure_gitignore(project_dir: Path, store: Path) -> str:
    """Keep *store*, ``<root>/.synapt/recall``, out of git. Returns "" when git leaves it out, else what is wrong and what to do.

    Two places say so. The one inside .synapt/ goes with the store: in a linked worktree that lies in the main checkout,
    and git does not read a project's .gitignore that is a link. The entry in the project's own file is the one people see.
    """
    problems = [_ignore_from_inside(store.parent), _add_to_gitignore(project_dir)]
    here = next(folder for folder in (store, *store.parents) if folder.is_dir())
    try:
        asked = ask_git(here, "check-ignore", "-q", os.path.join(os.path.realpath(store), "x"), timeout=10)
        ignored = asked is None or asked.returncode in (0, 128)  # 128: git takes it for no repository
    except (OSError, subprocess.SubprocessError):
        ignored = not all(problems)
    if ignored:
        return ""
    why = "; ".join(filter(None, problems)) or "a rule of yours takes it in"
    return f"{store.parent}, which holds your transcripts ({why}). Add .synapt/ to .git/info/exclude of that checkout"


def _ignore_from_inside(folder: Path) -> str:
    """Give *folder* a .gitignore of its own that leaves out all of it. One that says something already stays."""
    path = folder / ".gitignore"
    try:
        folder.mkdir(parents=True, exist_ok=True)
        if not path.exists() or not path.read_bytes().strip():
            path.write_bytes(b"# Written by synapt: this folder holds your transcripts.\n*\n")
        return ""
    except OSError as exc:
        return f"could not write {path}: {exc.strerror or exc}"


def _add_to_gitignore(project_dir: Path) -> str:
    """Add .synapt/ to .gitignore if not already present. Returns "" when it is there, else why it is not.

    The file is the user's: it is added to, never written anew in place, so a stop at any moment leaves their lines, and
    its line ends and any byte that is not UTF-8 stay as they are.
    """
    path = project_dir / ".gitignore"
    entry, old_entries = b".synapt/", (b".synapse-recall/", b".synapse/")
    if path.is_symlink():
        # An entry there would help nobody, and the file may serve other projects too: it is left alone.
        return f"git does not read {path}, since it is a link"
    try:
        content = path.read_bytes() if path.exists() else b""
        lines = content.splitlines(keepends=True)
        names = [line.rstrip(b"\r\n") for line in lines]
        if entry in names:
            return ""
        if any(name in old_entries for name in names):
            _replace_file(path, b"".join(
                entry + line[len(name):] if name in old_entries else line for name, line in zip(names, lines)))
            return ""
        end = b"\r\n" if b"\r\n" in content else b"\n"
        with open(path, "ab") as f:
            f.write((b"" if not content or content.endswith(b"\n") else end) + entry + end)
        return ""
    except OSError as exc:
        return f"could not write {path}: {exc.strerror or exc}"


def _replace_file(path: Path, content: bytes) -> None:
    """Put *content* in the place of the file at *path* in one step, with the same mode."""
    fd, part = tempfile.mkstemp(dir=path.parent, prefix=f"{path.name}.")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(content)
        shutil.copymode(path, part)
        os.replace(part, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(part)
        raise


def _build_lock_busy_message(data_dir: Path, name: str = "build.lock") -> str:
    """Who holds the lock, from the stamp the holder wrote on acquire."""
    try:
        stamp = (data_dir / name).read_text(encoding="utf-8").strip()
    except OSError:
        stamp = ""
    return f"held by {stamp}" if stamp else "holder unknown"


def _build_lock_waiting_dir(data_dir: Path, name: str = "build.lock") -> Path:
    """Directory holding one marker file per in-progress WAITER for *name*.

    A directory of per-waiter markers (rather than one shared marker file)
    means concurrent waiters never clobber each other's presence: each
    creates and removes only its own entry, so the marker set stays correct
    under any number of simultaneous waiters without its own locking.
    """
    return data_dir / f"{name}.waiting"


def build_lock_has_waiter(data_dir: Path, name: str = "build.lock") -> bool:
    """True if at least one caller is currently WAITING (non-zero timeout)
    for *name*, per the marker directory ``_build_lock_waiting_dir`` writes.

    This is a fairness HINT, not a guarantee: a crashed waiter can leave a
    stale marker (costs a holder an unnecessary yield, never a correctness
    problem), and a marker written after this check is invisible to it (the
    same window every polling design has). Used by a lock holder that wants
    to yield to a real waiter rather than immediately re-acquiring.
    """
    waiting_dir = _build_lock_waiting_dir(data_dir, name)
    try:
        return any(waiting_dir.iterdir())
    except OSError:
        return False


class CorruptRecallDBError(sqlite3.DatabaseError):
    """The store's recall.db is not a database a build can open.

    A subclass of sqlite3.DatabaseError, so a caller that already catches that keeps catching it.
    """


def _open_build_db(db_path: Path):
    """Open the monolithic recall.db for a build, or refuse without touching it.

    The build never repairs this file. recall.db holds pending contradictions and the access log, which a
    build cannot regenerate, and any fact that is not in knowledge.jsonl, so a delete-and-rebuild
    is a data loss the user did not ask for. The file stays byte-for-byte as it was and the message
    names the recovery step.
    """
    from synapt.recall.storage import RecallDB

    try:
        return RecallDB(db_path)
    except sqlite3.OperationalError:
        # A subclass of DatabaseError, and a healthy store raises it: "database is locked" behind
        # another process's write, "disk I/O error". Telling a user to move a healthy store aside
        # would be wrong, so these keep their own error.
        raise
    except sqlite3.DatabaseError as exc:
        if _schema_reads_alone(db_path):
            # recall.db itself reads, so the error came from something the open touches beside it (access.db,
            # where it moves legacy access rows) or from a later step; naming recall.db would be wrong.
            raise
        raise CorruptRecallDBError(
            f"{db_path} is not a readable SQLite database ({exc}). The build stopped and left it "
            "untouched: it can hold contradictions, and facts missing from knowledge.jsonl, that a build cannot regenerate. "
            f"To recover, move it aside and keep it (with any {db_path.name}-wal and "
            f"{db_path.name}-shm beside it), then run `synapt recall build` again."
        ) from exc


# The last step of a build that found nothing to read, and compared the saved facts with the index.
ONLY_FACTS = "only_facts"


def _index_saved_facts(db, project_dir: Path | None) -> bool:
    """Bring the saved facts that only their file has into the index, and say so. A failure never stops the build.

    True when there is a file of facts and it was compared.
    """
    from synapt.recall.knowledge import _knowledge_path, carry_corrections, index_saved_facts

    try:
        path = _knowledge_path(project_dir)
        carry_corrections(path, project_index_dir(project_dir))
        added, damaged = index_saved_facts(db, path)
    except Exception as exc:
        print(f"  Saved facts: could not be compared with the index ({error_kind_line(exc, 'unreadable')}). "
              "Run the build again.")
        return False
    if added:
        print(f"  Saved facts: {added} brought into the index from knowledge.jsonl")
    if damaged:
        print(f"  Saved facts: {damaged} left out, because their lines in {path} are damaged")
    return path.exists()


def _acquire_build_lock(data_dir: Path, timeout: float = 60.0, name: str = "build.lock") -> "int | None":
    """Acquire an exclusive file lock for index builds (or, by *name*, for any
    other single-flight job such as ``catchup``).

    Returns the lock file descriptor on success, None if the lock could not
    be acquired within *timeout* seconds (another holder is running). On
    success the holder stamps ``pid … since …`` into the file, so a waiter
    that gives up can say WHO it waited on rather than only that it waited.

    When *timeout* is positive (a genuine wait, not a single-shot probe),
    this call is visible to ``build_lock_has_waiter`` for its whole
    duration, so a holder cycling the same lock between chunks of its own
    work can detect a waiter and yield instead of winning every re-acquire
    race by default (the gap between a release and the holder's own
    re-acquire attempt is microseconds; a waiter polling every 0.5s almost
    never lands inside it otherwise).
    """
    import errno
    import time
    import uuid
    from synapt.recall._filelock import lock_exclusive_nb

    lock_path = data_dir / name
    keep_out_of_git(data_dir)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR)

    waiting_marker: Path | None = None
    if timeout > 0:
        waiting_dir = _build_lock_waiting_dir(data_dir, name)
        try:
            waiting_dir.mkdir(parents=True, exist_ok=True)
            marker = waiting_dir / f"{os.getpid()}-{uuid.uuid4().hex[:8]}"
            marker.touch()
            waiting_marker = marker
        except OSError:
            waiting_marker = None  # best-effort: a fairness hint, not a guarantee

    deadline = time.monotonic() + timeout
    try:
        while True:
            try:
                lock_exclusive_nb(fd)
                try:
                    os.ftruncate(fd, 0)
                    os.lseek(fd, 0, os.SEEK_SET)
                    os.write(fd, f"pid {os.getpid()} since {datetime.now().astimezone().isoformat(timespec='seconds')}\n".encode())
                except OSError:
                    pass  # the stamp is a courtesy; the lock is the guarantee
                return fd
            except OSError as exc:
                # Only retry on lock contention; other errors are fatal
                if exc.errno not in (errno.EAGAIN, errno.EWOULDBLOCK, errno.EACCES):
                    os.close(fd)
                    return None
                if time.monotonic() >= deadline:
                    os.close(fd)
                    return None
                time.sleep(0.5)
    finally:
        if waiting_marker is not None:
            try:
                waiting_marker.unlink(missing_ok=True)
            except OSError:
                pass


def _release_build_lock(fd: int) -> None:
    """Release the build file lock."""
    from synapt.recall._filelock import unlock
    try:
        unlock(fd)
    finally:
        os.close(fd)


@dataclass(frozen=True)
class ColdRefreshOutcome:
    """Result of a cold no-caller resume refresh, for the render label and tests.

    ``reason`` is one of: ``queued_background`` (R3.1: the lock was free, so a
    detached background process was spawned to do the incremental build; THIS
    call never blocked on it and the render proceeds on the current, still-
    possibly-stale index -- see ``cold_no_caller_refresh``'s docstring for why
    the free-lock leg no longer builds inline), ``lock_held`` (the build lock
    was busy -- including a recall#1018 ghost lock, or another background
    catchup already spawned -- so no new one was queued and the read never
    waited), ``no_source`` (no source to refresh from), ``custom_store`` (a
    non-canonical ``--index`` this refresh cannot map to a build root),
    ``error`` (ANY refresh failure -- source discovery, data-dir resolution,
    lock acquisition, or lock release; the read proceeds on the stale index).
    ``refreshed``/``up_to_date`` are retired reason values (pre-R3.1: the
    free-lock leg built inline and could report them) kept only so old test
    fixtures reading this docstring have somewhere to look; no code path
    returns them anymore. The two cursor fields are the index build
    timestamps before and after THIS call only -- for ``queued_background``
    they are always equal, since nothing was built in this process.
    """

    attempted: bool
    refreshed: bool
    source: str
    cursor_before: str
    cursor_after: str
    reason: str


def _newest_source_file(project_dir: Path) -> Path | None:
    """The most recently modified transcript source that BELONGS to this project.

    Pure filesystem discovery over the same roots the build reads -- this
    worktree's live transcript dirs, every worktree's archive, and the Codex
    sessions dir. No caller resolution, no identity: on a cold launch there is
    no caller, and the freshest source is simply the newest file by mtime.

    Project scope is load-bearing (this change's R1 (Sentinel)). The transcript-dir
    and archive roots are already project-owned by construction, so an rglob of
    them stays in scope. The Codex sessions dir is NOT -- it holds every
    project's rollouts under one tree -- so it is filtered through
    list_codex_transcripts(project_dir=...) rather than rglob'd raw. Without the
    filter, an unrelated newer rollout from another project is selected as "the
    freshest source" and triggers a build for a project that owns no sources,
    violating the no_source/no-build bound.
    """
    from synapt.recall.codex import discover_codex_sessions, list_codex_transcripts

    # Roots that are project-scoped by construction; rglob stays in scope.
    #
    # project_dir here is cmd_resume's implicit Path.cwd() fallback (resume
    # has no --project flag), never a deliberate override. project_transcript_dirs
    # is pure filesystem/cwd discovery -- it never touches project_data_dir --
    # so it correctly keeps project_dir. But all_worktree_archive_dirs and
    # project_archive_dir resolve the STORE root via project_data_dir, which
    # treats ANY passed project_dir as a deliberate root that suppresses
    # SYNAPT_RECALL_ROOT/GRIPSPACE_ROOT (see that function's docstring). An
    # implicit cwd is not a deliberate override, so threading it through here
    # silently defeated a caller's env-based store isolation (recall#967) --
    # pass None so the store stays ambient, matching how project_data_dir's
    # OTHER callers in this same chain already resolve it.
    roots: list[Path] = []
    roots.extend(project_transcript_dirs(project_dir))
    roots.extend(all_worktree_archive_dirs(None))
    archive = project_archive_dir(None)
    if archive.exists():
        roots.append(archive)

    candidates: list[Path] = []
    seen: set[Path] = set()
    for root in roots:
        resolved = root.resolve()
        if resolved in seen or not root.exists():
            continue
        seen.add(resolved)
        candidates.extend(root.rglob("*.jsonl"))

    # Codex: filter to this project's rollouts only, never the whole tree.
    codex = discover_codex_sessions()
    if codex is not None:
        candidates.extend(list_codex_transcripts(codex, project_dir=project_dir))

    newest: Path | None = None
    newest_mtime = -1.0
    for path in candidates:
        try:
            mtime = path.stat().st_mtime
        except OSError:
            continue
        if mtime > newest_mtime:
            newest, newest_mtime = path, mtime
    return newest


# R3.1 (recall#435): the detached background build cold_no_caller_refresh spawns.
# Mirrors the acquire/build/release sequence that USED to run inline in the
# free-lock leg, byte-for-byte the same args to _archive_and_build_locked, just
# moved into a process whose lifetime is independent of the resume call that
# spawned it. sys.argv[1]/[2] are store_root/project_dir; a lock that is busy
# by the time this actually runs (a race against another queued refresh) exits
# quietly -- the caller who wins does the work, exactly like the old inline
# non-blocking acquire behaved.
_BACKGROUND_COLD_REFRESH_SCRIPT = (
    WITHOUT_THE_FOLDER + "\n"
    "from pathlib import Path\n"
    "from synapt.recall.cli import (\n"
    "    _acquire_build_lock, _release_build_lock, _archive_and_build_locked, project_data_dir,\n"
    ")\n"
    "from synapt.recall.cli import _HOST_BUILD_LOCK, _host_synapt_dir\n"
    "from synapt.recall.build_deferrals import caller_facts, record_build\n"
    "import json\n"
    "store_root = Path(sys.argv[1])\n"
    "project_dir = Path(sys.argv[2])\n"
    "caller = caller_facts()\n"
    "if len(sys.argv) > 3:\n"
    "    try:\n"
    "        caller['spawned_by'] = json.loads(sys.argv[3])\n"
    "    except ValueError:\n"
    "        pass\n"
    "data_dir = project_data_dir(store_root)\n"
    "host_fd = _acquire_build_lock(_host_synapt_dir(), timeout=0, name=_HOST_BUILD_LOCK)\n"
    "if host_fd is not None:\n"
    "    try:\n"
    "        fd = _acquire_build_lock(data_dir, timeout=0.0)\n"
    "        if fd is not None:\n"
    "            try:\n"
    "                built = _archive_and_build_locked(\n"
    "                    store_root, None, use_embeddings=False, incremental=True,\n"
    "                    chatgpt_archive=None, source_dir=project_dir, skip_clustering=True,\n"
    "                )\n"
    "                if built is not None:\n"
    "                    record_build(data_dir, caller=caller)\n"
    "            finally:\n"
    "                _release_build_lock(fd)\n"
    "    finally:\n"
    "        _release_build_lock(host_fd)\n"
)


def cold_no_caller_refresh(project_dir: Path, index_dir: Path) -> ColdRefreshOutcome:
    """Check whether the newest source can be refreshed, and QUEUE it -- never block.

    Contract (durable-checkpoint follow-on): the caller is resume, which has already
    established there is NO caller session and the index is STALE. This NEVER WAITS
    ON A HELD BUILD LOCK, and (R3.1, recall#435) never runs the build itself either:

      * try-acquire the build lock NON-BLOCKING (timeout 0). If it is held --
        the recall#1018 ghost-lock case included, or a background catchup this
        function already queued a moment ago -- return immediately having
        queued NOTHING new, so resume falls back to the durable-checkpoint block.
      * otherwise release the lock immediately (it was only a probe: is anyone
        already rebuilding?) and spawn a DETACHED background process that
        re-acquires the lock itself and runs the exact same OSS incremental
        build (no embeddings) this function used to run inline. This call
        returns the instant the process is spawned -- it does not wait for it,
        so it cannot cost the caller the build's own duration.

    Measured why this exists (Stromus, 2026-09-05, real 167,762-chunk store):
    the OLD synchronous free-lock leg cost ~14 minutes of foreground wall time
    on a real refire. An interactive `resume` blocking for 14 minutes on a
    background maintenance operation is a correctness bug wearing a
    freshness feature's clothes; the render must answer from the CURRENT
    index within the interactive budget and let the rebuild catch up
    independently of this process's lifetime. ``queued_background`` is
    honest about this: the render is not fresher than it was before the
    call, only headed there.

    Never raises: EVERY failure in this check -- source discovery, data-dir
    resolution, lock acquisition, or lock release -- degrades to the stale
    render, which is strictly what resume did before this existed.
    """
    from synapt.recall.freshness import check_index_freshness

    def _build_ts() -> str:
        try:
            return check_index_freshness(project_dir, index_dir=index_dir).build_timestamp or ""
        except Exception:
            return ""

    before = _build_ts()
    # Source discovery walks the filesystem (rglob/stat/resolve/exists) and can
    # itself raise OSError — a permission-denied root, a racing unlink, a broken
    # mount. That is BEFORE the lock, so it sat outside the build-error/lock
    # degradation boundary and could abort the cold read instead of falling back
    # to the durable-checkpoint block. Catch it here so discovery, like the build,
    # degrades to the stale render (this change's R2 (Atlas)).
    try:
        source = _newest_source_file(project_dir)
    except OSError:
        return ColdRefreshOutcome(True, False, "", before, before, "error")
    if source is None:
        return ColdRefreshOutcome(True, False, "", before, before, "no_source")

    # Resolve the STORE separately from the SOURCE. resume LOADS the index from
    # index_dir; the refresh must lock, archive and build into THAT SAME store,
    # or a spawned desk whose cwd is a filesystem SIBLING of the store's root
    # would freshen a cwd-derived SECONDARY store and reload the untouched stale
    # one, leaving the durable-checkpoint fruit stale (this change's R2 (Atlas)). Thread the
    # ALREADY-RESOLVED index_dir the caller loaded, not a re-resolution from cwd:
    # project_dir (cwd) stays the SOURCE scope for _newest_source_file above and
    # for the transcript/rollout discovery threaded below.
    #
    # A canonical store index is ``<root>/.synapt/recall/index``, so its root is
    # three parents up. A --index that is NOT that layout is a store we cannot map
    # to a build root (checking the layout rather than blindly trusting
    # index.parent — this change's R2 (Atlas)), so degrade to the stale render rather
    # than freshen a DIFFERENT store.
    _p = index_dir.parent
    if not (index_dir.name == "index" and _p.name == "recall" and _p.parent.name == ".synapt"):
        return ColdRefreshOutcome(True, False, source.name, before, before, "custom_store")
    # Resolving the store data dir and acquiring the lock touch the filesystem (an
    # unresolvable root raises ValueError; mkdir + os.open on the lock parent raise
    # OSError — a lock parent that is a regular file yields NotADirectoryError).
    # Those sat outside the degradation boundary and escaped cmd_resume; guard the
    # whole acquire lifecycle so it degrades like the build.
    try:
        store_root = index_dir.resolve().parent.parent.parent
        data_dir = project_data_dir(store_root)
        lock_fd = _acquire_build_lock(data_dir, timeout=0.0)
    except (OSError, ValueError):
        return ColdRefreshOutcome(True, False, source.name, before, before, "error")
    if lock_fd is None:
        # Ghost-lock control: the lock is held (possibly by a dead holder,
        # recall#1018, or a background catchup this function itself already
        # queued a moment ago). Queue nothing new, wait for nothing; the
        # caller renders the durable-checkpoint block and only that.
        return ColdRefreshOutcome(True, False, source.name, before, before, "lock_held")
    # The lock was free at this instant -- that is all this probe establishes.
    # Release it immediately rather than holding it across a spawn (a lock
    # held by THIS process while a background process starts under it would
    # make the child's own acquire race pointlessly against its own parent).
    try:
        _release_build_lock(lock_fd)
    except OSError:
        pass
    # The same memory gate catchup and precompact apply before an automatic build: a
    # read verb must not start a heavy build those paths would have refused. A refusal
    # queues nothing and leaves a deferral row; an unreadable instrument is not a
    # memory verdict, so it proceeds, as catchup does.
    verdict, numbers = _host_memory_verdict()
    if verdict == "refuse":
        _floor, _source, _note = _resolve_build_min_free_gb()
        print(f"[resume] background refresh deferred: memory gate REFUSE ({numbers}; "
              f"{_note or f'floor from {_source}'})", file=sys.stderr)
        try:
            from synapt.recall.build_deferrals import record_deferral
            record_deferral(data_dir, "cold_refresh", numbers)
        except Exception:  # noqa: BLE001 -- a trace must never break resume
            pass
        return ColdRefreshOutcome(True, False, source.name, before, before, "memory_floor")
    # recall#1123 hardening, preserved: name both paths on every cold rebuild,
    # even the (only) case that reaches here today -- store and source already
    # agree. cmd_resume's own refusal only guards ITS ambient resolution; a
    # future caller of cold_no_caller_refresh that skips that guard, or a bug
    # that narrows the guard's scope, still leaves a legible trail of which
    # store was queued to rebuild from which source, rather than silence
    # either way.
    print(f"[resume] queuing background refresh of store {store_root} from source {project_dir}", file=sys.stderr)
    try:
        # The child's own parent is gone by the time it reads it (resume returns at
        # once), so the spawner hands over its facts for the child's built row.
        from synapt.recall.build_deferrals import caller_facts
        subprocess.Popen(
            [sys.executable, "-c", _BACKGROUND_COLD_REFRESH_SCRIPT, str(store_root), str(project_dir),
             json.dumps(caller_facts())],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True,
        )
    except OSError:
        return ColdRefreshOutcome(True, False, source.name, before, before, "error")
    return ColdRefreshOutcome(True, False, source.name, before, before, "queued_background")


def _build_journal_files(project_dir: Path) -> list[Path]:
    """Every journal file this build reads: local, plus each other worktree's.

    Extracted so the no-op SIGNATURE and the build itself cannot read different
    sets. Two independent derivations of "the inputs" are two chances to
    disagree, and a signature covering fewer files than the build reads produces
    a FALSE no-op -- the build reports "up to date" while a real change sits
    unindexed, which is the one failure direction with no external symptom.
    """
    from synapt.recall.journal import _journal_path

    local_journal = _journal_path(project_dir)
    files = [local_journal]
    # Every <main>/.synapt/recall/worktrees/<name>/journal.jsonl, whether or not
    # that worktree has archived transcripts beside it: a journal written by
    # hand in a worktree with no chats is still that worktree's journal.
    for wt_journal in sorted((project_data_dir(project_dir) / "worktrees").glob("*/journal.jsonl")):
        if wt_journal.resolve() != local_journal.resolve() and wt_journal.is_file():
            files.append(wt_journal)
    return files


class BuildStoppedByPressure(BaseException):
    """The build was stopped MID-RUN because the host turned while it ran.

    Distinct from a refusal at admission: that one never starts, this one starts and is
    taken down. They are different events to report, so they are different exceptions.

    **IT DERIVES FROM ``BaseException`` AND NOT ``Exception``, AND THAT IS LOAD-BEARING
    RATHER THAN STYLISTIC.** The stop is delivered by ``PyThreadState_SetAsyncExc``, which
    raises it at an ORDINARY bytecode boundary -- so if it were an ``Exception``, an ordinary
    ``except Exception`` would catch it, and the very function this watchdog wraps carries
    **seven** of them (1074, 1308, 1320, 1368, 1386, 1395, 1496). Line 1074 is a 37-line
    loop over every ``*.jsonl`` with per-file hashing, so with a 15-second sampling interval
    the main thread sits inside one of those regions for a large fraction of a multi-minute
    build. Swallowed, the body runs to COMPLETION, a completion receipt is written, and the
    operator is told nothing. This is the same reason ``KeyboardInterrupt`` is not an
    ``Exception``.

    Two readers found this independently, on the same clause, by running the author's own
    witness harness with the build body in the shape the real site has.
    """


# How often the monitor samples the gate while a build runs. Long enough to cost nothing on
# a healthy host, short enough that a build cannot ride a fresh refusal far.
_PRESSURE_MONITOR_INTERVAL_S = 15.0


class _PressureWatchdog:
    """Sample the host gate WHILE a build runs, and stop it when the host turns.

    Admission answers one question at one instant, and the 2026-09-30 incident is what that costs: on
    2026-09-30 a build passed the gate at 07:09 on a host that still had memory, then grew to
    about 5.6 GB and held the kernel at pressure level 4 while the fleet was loaded. Nothing
    was looking. This looks.

    **THE BOUND IS STATED RATHER THAN IMPLIED: stopping is a raise in the MAIN thread, which
    lands at the next BYTECODE boundary.** A single long call inside C code is therefore not
    interrupted part-way -- the embedding loop is Python-level per batch, so the stop is
    reached between batches and never in the middle of one. A monitor that could not
    interrupt at all would only be a reporter, and saying which one this is matters more than
    the mechanism.

    An unreadable gate is NOT a reason to stop a build; that is this module's existing
    doctrine for a broken instrument, and it is why a sample that raises is skipped rather
    than treated as pressure.
    """

    def __init__(self, interval: float = _PRESSURE_MONITOR_INTERVAL_S) -> None:
        import threading

        self.interval = interval
        self.stopped_because = ""
        self.samples = 0
        self._stop = threading.Event()
        self._thread: "threading.Thread | None" = None
        self._main_thread_id = threading.get_ident()
        # THE FLAG IS GUARDED BY A LOCK, AND THAT IS WHAT MAKES THE OUTCOME A TOTAL ORDER
        # RATHER THAN A RACE. `__exit__` sets `_stop` and joins with a BOUNDED timeout, so a
        # sample already inside `_host_memory_verdict` can outlive the join -- and then set the
        # flag AFTER the caller has read it, which writes a completion receipt for a build the
        # stop message calls "nothing was recorded". That is the same lie this lane exists to
        # remove, one window further in. It needs a sysctl to take longer than the join, which
        # needs a loaded host, which is exactly when a build is running.
        #
        # With the lock the three acts -- set `_stop`, set the flag, read the flag -- are
        # SEQUENCED: a sample that finishes after the stop request is DISCARDED, because the
        # build has already returned and a stop then means nothing; and a sample that finishes
        # before it is seen by the reader. Neither interleaving can produce the lie.
        self._flag_lock = threading.Lock()

    def _loop(self) -> None:
        while not self._stop.wait(self.interval):
            self.samples += 1
            try:
                verdict, numbers = _host_memory_verdict()
            except Exception:  # noqa: BLE001 -- unreadable instrument, not pressure
                continue
            if verdict == "refuse":
                with self._flag_lock:
                    if self._stop.is_set():
                        return  # the build has already returned; a stop now means nothing
                    self.stopped_because = numbers
                self._raise_in_main()
                return

    def stop_reason(self) -> str:
        """The reason this watchdog stopped the build, or ``""``. Read under the flag lock."""
        with self._flag_lock:
            return self.stopped_because

    def _raise_in_main(self) -> None:
        import ctypes

        ctypes.pythonapi.PyThreadState_SetAsyncExc(
            ctypes.c_long(self._main_thread_id),
            ctypes.py_object(BuildStoppedByPressure),
        )

    def __enter__(self) -> "_PressureWatchdog":
        import threading

        self._thread = threading.Thread(
            target=self._loop, daemon=True, name="recall-pressure-watchdog"
        )
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> bool:
        with self._flag_lock:
            self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        return False  # never swallow: a stop must reach the caller that releases the lock


KEYWORD_ONLY_LINE = (
    "Embeddings are not built for this store; it searches by keyword only."
)


BUILDING_LINE = (
    "Embeddings are not built for this store yet; building them now "
    "(this waits until they are done)."
)


# What `synapt init` says, once, when no embedding provider is at work. It stands
# in place of the resolver's setup lines, which setup keeps off the terminal.
WORDS_ONLY_SETUP_LINE = (
    f"Search looks for your words. For search by meaning, {INSTALL_MEANING}."
)

# What `synapt recall search` says, once, when the store holds vectors and
# neither sentence-transformers nor Ollama is here to read them.
VECTORS_UNREAD_LINE = (
    "Searching by words only: this store was also searchable by meaning, but "
    "nothing here can read its vectors now (sentence-transformers is not "
    f"installed and no Ollama model answers). To get it back: {INSTALL_MEANING}, "
    "or start the Ollama model that made them."
)


def _provider_at_work() -> bool:
    """Whether an embedding provider resolves here; a resolver that raises counts as none."""
    from synapt.recall.embeddings import get_embedding_provider
    try:
        return get_embedding_provider() is not None
    except Exception:
        return False


def _no_embeddings_line() -> str:
    """What to say before a build on a store with no chunk embeddings.

    With a provider the build starts them and ``_wait_for_embeddings`` waits;
    without one the store stays keyword-only, and the line says so.
    """
    from synapt.recall.embeddings import get_embedding_provider
    try:
        provider = get_embedding_provider()
    except Exception:
        provider = None
    return BUILDING_LINE if provider else KEYWORD_ONLY_LINE


def _wait_for_embeddings(index, poll: float = 2.0, say=print) -> None:
    """Wait for the chunk-embedding build the index started, printing progress.

    The build thread is a daemon: a one-shot CLI that returned without waiting
    would exit in the middle of it and leave partial or no vectors.
    """
    import threading

    thread = getattr(index, "_embedding_build_thread", None)
    if not isinstance(thread, threading.Thread):
        # No build of ours. If another process holds the store's one build, wait for it too: a one-shot
        # `synapt build` that returned now would report a store that is still being filled.
        if getattr(index, "_embedding_status", None) == "building" and getattr(index, "_db", None) is not None:
            from synapt.recall.core import EMBED_CLAIM_STALE_S
            total = index._embedding_progress[1]
            last = None
            while True:
                while index._db.embedding_build_claim(EMBED_CLAIM_STALE_S) is not None:
                    done = index._db.embedded_chunk_count()
                    if done != last:
                        say(f"[build] Embeddings: {done} of {total} chunks (another process is building them)")
                        last = done
                    time.sleep(poll)
                done = index._db.embedded_chunk_count()
                if done >= total:
                    say(f"[build] Embeddings: {done} of {total} chunks")
                    return
                # The other one ended before the work did: the rest is this build's. False: a third was quicker.
                if index._start_embedding_thread(index._content_hash(), first=True):
                    thread = index._embedding_build_thread
                    break
        else:
            return
    last = None
    while thread.is_alive():
        thread.join(poll)
        progress = getattr(index, "_embedding_progress", (0, 0))
        if progress != last and progress[1] and thread.is_alive():
            say(f"[build] Embeddings: {progress[0]} of {progress[1]} chunks")
            last = progress
    done, total = getattr(index, "_embedding_progress", (0, 0))
    status = getattr(index, "_embedding_status", "")
    if status == "active":
        say(f"[build] Embeddings: {done} of {total} chunks")
    else:
        say(f"[build] Embeddings: {status}. {getattr(index, '_embedding_reason', '')}".rstrip())


def _store_has_embeddings(project: Path) -> bool:
    """Whether a build of *project* will compute embeddings.

    The build always opens a SQLite store (sharded or not), and
    ``TranscriptIndex._load_or_build_embeddings_db`` returns early unless
    ``db.has_embeddings()`` is true. Ask that same question here, read-only:
    no DDL, no migrations, no write lock, and no store created where none
    exists yet (a new store has none). A store that will not open is reported
    as having none; the build's own open of that store then decides what happens.
    A WAL-mode store in a directory this process cannot write fails the plain
    read-only open (it needs a -shm); it is read again as immutable.
    """
    import sqlite3
    index_dir = project_index_dir(project)
    from synapt.recall.sharding import is_sharded
    from synapt.recall.sharded_db import ShardedRecallDB
    if not is_sharded(index_dir) and not (index_dir / "recall.db").exists():
        return False
    for immutable in (False, True):
        try:
            db = ShardedRecallDB.open_readonly(index_dir, immutable=immutable)
            try:
                return db.has_embeddings()
            finally:
                db.close()
        except sqlite3.OperationalError:
            continue
        except (sqlite3.DatabaseError, OSError):
            return False
    return False


def _has_saved_chunks(index_dir: Path) -> bool:
    """Whether a search has anything to read there. Read-only; a store that is there and will not open counts."""
    import sqlite3
    from synapt.recall.sharding import is_sharded
    from synapt.recall.sharded_db import ShardedRecallDB
    if (index_dir / "chunks.jsonl").exists():
        return True
    if not is_sharded(index_dir) and not (index_dir / "recall.db").exists():
        return False
    try:
        db = ShardedRecallDB.open_readonly(index_dir)
        try:
            return db.has_chunks()
        finally:
            db.close()
    except (sqlite3.Error, OSError):
        return True


#: What a build that returned no index says, by the phase it ended in. The stopped cases differ
#: in what the user has: the old index untouched, or the new one live with the later steps missing.
BUILD_NOT_FINISHED = {
    "lock_timeout": "Another build is running, so this one did not start.",
    "stopped_before_save": (
        "The index was not changed: searches use the one from before. Run the same command again "
        "when more memory is free."
    ),
    "stopped_first_build": (
        "No index was saved yet, so there is nothing to search. Run the same command again when "
        "more memory is free."
    ),
    "stopped_after_save": (
        "The new index is saved and searchable. Topic groups and links may be incomplete until "
        "the next build; run it again when more memory is free."
    ),
    "stopped_unsure_save": (
        "Could not tell whether the new index went live, because its pointer could not be read: "
        "searches use it or the one from before. Run the same command again when more memory is free."
    ),
}

#: Written beside the build lock when a build takes it, and removed only when that build's save stands
#: or it found nothing to save. A build killed from outside removes nothing, and one that fails or is
#: stopped before its save leaves it, so the file outlives them: that is how a later search or init
#: knows the last build did not finish, when no line of the build could say so.
BUILD_RUNNING_FILENAME = "build.running"


def _mark_build_running(data_dir: Path) -> None:
    """Leave the marker for the build that holds the lock. Never raises: the build does not depend on it."""
    try:
        (data_dir / BUILD_RUNNING_FILENAME).write_text(f"pid {os.getpid()}\n", encoding="utf-8")
    except OSError:
        pass


def _clear_build_running(data_dir: Path) -> None:
    """Remove the marker, before the lock is released, so the next build's own marker is never removed."""
    try:
        (data_dir / BUILD_RUNNING_FILENAME).unlink(missing_ok=True)
    except OSError:
        pass


def _build_lock_held(data_dir: Path) -> bool:
    """Whether a process holds the build lock now. Asks without writing the holder's stamp."""
    from synapt.recall._filelock import lock_exclusive_nb, unlock

    try:
        fd = os.open(str(data_dir / "build.lock"), os.O_RDWR)
    except OSError:
        return False
    try:
        lock_exclusive_nb(fd)
    except OSError:
        return True
    else:
        unlock(fd)
        return False
    finally:
        os.close(fd)


def unfinished_build_line(index_dir: Path) -> str:
    """One sentence when the last build of this index did not finish, else "". Never raises.

    A marker with the lock held is a build still running. A marker with the lock free is a build
    that died holding it: the kernel releases a lock, but nothing removes the marker.
    """
    try:
        data_dir = Path(index_dir).parent
        if not (data_dir / BUILD_RUNNING_FILENAME).exists():
            return ""
        saved = _has_saved_chunks(Path(index_dir))
        if _build_lock_held(data_dir):
            # Said only over an empty index: over a saved one, the search answers from what is saved.
            return "" if saved else "A build of this index is running now; search again when it has finished."
        if saved:
            return (
                "The last index build did not finish, so this index may be missing recent chats or "
                "topic groups. Run `synapt init` again to finish it."
            )
        return (
            "The last index build did not finish, so nothing was saved to search yet. Run `synapt init` "
            "again to finish it."
        )
    except Exception:  # noqa: BLE001 -- a notice must never break the search it is attached to
        return ""


def _archive_and_build(
    project_dir: Path,
    source_dirs: list[Path] | None = None,
    use_embeddings: bool = True,
    incremental: bool = False,
    chatgpt_archive: str | None = None,
    progress: Callable[[str], None] | None = None,
    skip_clustering: bool = False,
    rescrub: bool = False,
    copy_budget: CopyBudget | None = None,
    on_saved: Callable[[], None] | None = None,
) -> TranscriptIndex | None:
    """Archive transcripts and build the index. Shared by build/rebuild/setup.

    Acquires an exclusive file lock so only one process builds at a time.
    Other worktrees' builds will wait up to 60s for the lock.

    1. Archive transcripts from Claude Code source dir -> .synapt/recall/transcripts/
    2. Build index from archive (not directly from ~/.claude/)

    *skip_clustering*: recall#435. Full-corpus topic clustering (cluster_chunks
    over every transcript-only chunk, not just what this build added) is O(total
    store size), not O(what changed) -- on a ~168k-chunk store it is the single
    most expensive phase of a build and has OOM-killed two independent processes
    doing it (2026-09-05, this store). Defaults to False so every existing
    explicit build/rebuild/setup caller is unchanged; the one caller that sets it
    True is cold_no_caller_refresh's silent, automatic rebuild during a bare
    resume, which per Layne's 2026-08-25 ruling on recall#435 must return in
    seconds, not race a background clustering pass to an OOM. Clustering moves to
    a separate maintenance operation (follow-on; the nightly runner is the named
    home), not gone -- a build made with this set simply leaves new chunks
    unclustered until that maintenance op next runs, same tradeoff `maintain`'s
    own LLM-upgrade summaries already accept for the same reason.

    *rescrub*: this rebuild follows a scrub of the archived files. If it is stopped before the
    save, the notice names rescrub and not an ordinary build, which would keep the old text.
    *copy_budget*: how long the archive step may take, for a build that a hook started.
    *on_saved*: called once the new index is live (a new reader searches it), before the steps that
    follow. A caller uses it to tell an error after the save from one before it.

    Returns the final TranscriptIndex, or None if no chunks were found or the build did not
    finish. *progress* tells the two apart: its last phase is a BUILD_NOT_FINISHED key then.
    """
    data_dir = project_data_dir(project_dir)
    if progress:
        progress("waiting_for_lock")
    lock_fd = _acquire_build_lock(data_dir)
    if lock_fd is None:
        if progress:
            progress("lock_timeout")
        print(f"  Warning: another build is in progress (timed out waiting for lock; {_build_lock_busy_message(data_dir)})")
        return None

    _mark_build_running(data_dir)
    # Set only when a save stands or there was nothing to save; an error or a stop before the save leaves the marker.
    finished = False
    saved: list[bool] = []

    def mark_saved() -> None:
        saved.append(True)
        if on_saved:
            on_saved()

    watchdog: "_PressureWatchdog | None" = None
    try:
        # Inside the try: whatever fails from here on, the lock is released.
        from synapt.recall.generations import read_current_generation
        index_dir = data_dir / "index"
        live_before = read_current_generation(index_dir)
        with _PressureWatchdog() as watchdog:
            built = _archive_and_build_locked(
                project_dir, source_dirs, use_embeddings, incremental, chatgpt_archive,
                progress, skip_clustering=skip_clustering, on_saved=mark_saved,
                copy_budget=copy_budget,
            )
        # THE WATCHDOG'S FLAG DECIDES THE OUTCOME, NOT THE EXCEPTION -- and the difference is
        # a real hole rather than a style choice.
        #
        # The stop is delivered by `PyThreadState_SetAsyncExc`, which raises an ORDINARY
        # exception at an ORDINARY bytecode boundary. So an ordinary `except Exception`
        # catches it, and this module's own build body carries SEVEN of them (1074, 1308,
        # 1320, 1368, 1386, 1395, 1496). Where one of those sits between two bytecode
        # boundaries the exception is SWALLOWED: the body runs to completion, `built` comes
        # back non-None, and a completion receipt is written -- the one outcome this guard
        # exists to prevent. A test whose build stub has no `except` cannot see it.
        #
        # The flag cannot be swallowed. The watchdog thread sets it BEFORE it raises, and it
        # is read HERE, after the body has returned however it returned. Both routes -- the
        # exception propagating, and the exception being eaten -- converge on the same line.
        # Read through the locked accessor, not the attribute: the lock is what sequences this
        # read against a sample that may still be in flight (see `_flag_lock`).
        why = watchdog.stop_reason() if watchdog is not None else ""
        if why:
            raise BuildStoppedByPressure(why)
        if built is not None:
            # every build/rebuild/setup/precompact/catchup/MCP build passes through here
            from synapt.recall.build_deferrals import record_build
            record_build(data_dir)
        finished = True
        return built
    except BuildStoppedByPressure:
        # NOT a completed build: `record_build` is deliberately not called, because a
        # stopped build must not leave a receipt that reads like a finished one. The
        # `finally` below releases the lock, which is the whole reason this stop is an
        # exception rather than an os._exit -- a killed holder leaves a lock no one clears.
        why = watchdog.stop_reason() if watchdog is not None else "pressure"
        # The pointer is asked too: a stop can land after the new index went live and before
        # the save returned. One that cannot be read leaves that unknown, and the stop is still
        # what is reported, not the read's error.
        kept, unsure = bool(saved), False
        if not kept:
            try:
                kept = read_current_generation(index_dir) != live_before
            except OSError:
                unsure = True
        finished = kept and not unsure
        if unsure:
            phase_name = "stopped_unsure_save"
        elif kept:
            phase_name = "stopped_after_save"
        else:
            phase_name = "stopped_before_save" if _has_saved_chunks(index_dir) else "stopped_first_build"
        print(
            f"  Build STOPPED mid-run: the host went under memory pressure while this build "
            f"ran ({why}). {BUILD_NOT_FINISHED[phase_name]}",
            file=sys.stderr,
        )
        from synapt.recall.build_deferrals import record_stop
        record_stop(data_dir, why, saved=kept, rescrub=rescrub)
        if progress:
            progress(phase_name)
        return None
    finally:
        if finished:
            _clear_build_running(data_dir)
        _release_build_lock(lock_fd)


# Set once a build has given every session its own turn names; without it a plain build looks for lost turns.
TURN_NAMES_KEY = "turn_names"
TURN_NAMES_VERSION = "v2"


def _files_sharing_a_short_name(build_sources: list[Path], db) -> set[str]:  # noqa: ANN001
    """Names of the archived files whose session shares its short id with another session, on disk or stored."""
    from synapt.recall.codex import transcript_session_id
    from synapt.recall.core import _short_sid

    files = {fp: transcript_session_id(fp) for src in build_sources for fp in src.glob("*.jsonl")}
    sharing: dict[str, set[str]] = {}
    for session_id in {*files.values(), *db.session_ids()}:
        sharing.setdefault(_short_sid(session_id), set()).add(session_id)
    return {fp.name for fp, session_id in files.items() if len(sharing[_short_sid(session_id)]) > 1}


def _turns_not_read(db, index_dir: Path, read: list) -> list:  # noqa: ANN001
    """The stored turns of every session that is not in *read*, scrubbed, for a build that starts from nothing.

    They come from a ChatGPT export (recall keeps no copy of it), from an index that was merged in, or from
    a transcript that is gone or could not be read. A session that was read wins whole, and so does a file that
    gave turns: a Codex talk whose head could not be read was stored under its file's name, not its id. So no
    turn is there twice. A ChatGPT turn has no file, and its empty path is no file that was read. The index may
    be the only place that holds the others, so one that cannot be read stops the build: the save that follows
    would replace it without them.
    """
    import dataclasses

    from synapt.recall.scrub import scrub_text

    try:
        stored = db.load_turns_not_read({c.session_id for c in read})
    except (sqlite3.DatabaseError, ValueError) as exc:
        raise CorruptRecallDBError(
            f"the index in {index_dir} could not be read ({exc}). The build stopped before replacing it, because it "
            "can hold saved facts, and turns that are stored nowhere else, such as those of a ChatGPT export. To "
            "build without them, move that folder aside and keep it, then run `synapt recall build` again."
        ) from exc
    files_read = {c.transcript_path for c in read if c.transcript_path}
    kept = [
        dataclasses.replace(
            c,  # it may have been stored before its reader scrubbed anything
            user_text=scrub_text(c.user_text),
            assistant_text=scrub_text(c.assistant_text),
            tool_content=scrub_text(c.tool_content),
            tools_used=[scrub_text(t) for t in c.tools_used],
            files_touched=[scrub_text(f) for f in c.files_touched],
            text="",  # built again from the fields above
        )
        for c in stored
        if c.transcript_path not in files_read
    ]
    if kept:
        there = {path for path in {c.transcript_path for c in kept} if path and Path(path).exists()}
        print(f"  Kept {len(kept)} turn(s) of {len({c.session_id for c in kept})} session(s) that this build did not "
              f"read. {sum(c.transcript_path not in there for c in kept)} of them have no transcript here, such as "
              "those of a ChatGPT export. They stay in the index")
    return kept


def _archive_and_build_locked(
    project_dir: Path,
    source_dirs: list[Path] | None,
    use_embeddings: bool,
    incremental: bool,
    chatgpt_archive: str | None,
    progress: Callable[[str], None] | None = None,
    source_dir: Path | None = None,
    skip_clustering: bool = False,
    on_saved: Callable[[], None] | None = None,
    copy_budget: CopyBudget | None = None,
) -> TranscriptIndex | None:
    """Inner build logic — caller must hold the build lock.

    *project_dir* is the STORE scope: index, archive, worktree, channel, journal
    and knowledge paths all resolve from it. *source_dir*, when given, is the
    SOURCE scope — the only two inputs that live OUTSIDE the store (raw Claude
    transcripts and the project-owned Codex rollouts). It defaults to
    *project_dir*, so every existing caller is unchanged. The two differ only for
    a cold no-caller resume, where the source is cwd but the store must be the
    GRIPSPACE_ROOT one the load reads, never a cwd-derived secondary store
    (this change's R2 (Atlas)).

    *skip_clustering*: see _archive_and_build's docstring (recall#435).
    *on_saved*: called once the new index is live, before the steps that follow it.
    """
    import time as _time

    from synapt.recall.archive import archive_transcripts
    from synapt.recall.codex import archive_codex_transcripts
    from synapt.recall.storage import RecallDB

    # Passed on only when there is one, so the common call stays as it was for existing callers and mocks.
    budgeted = {"budget": copy_budget} if copy_budget else {}
    effective_source = source_dir if source_dir is not None else project_dir
    build_t0 = _time.monotonic()
    index_dir = project_index_dir(project_dir)
    archive_dir = project_archive_dir(project_dir)

    # Step 1: Archive transcripts from Claude Code's source dir
    if progress:
        progress("archiving")
    if not source_dirs:
        source_dirs = project_transcript_dirs(effective_source)

    if source_dirs:
        for src in source_dirs:
            copied = archive_transcripts(project_dir, src, **budgeted)
            if copied:
                print(f"  Archived {len(copied)} new transcript(s) from {src}")

    # Only pass the store split when source and store actually differ, so the
    # common single-store call stays byte-identical for existing callers/mocks.
    if effective_source is project_dir:
        codex_copied = archive_codex_transcripts(project_dir, **budgeted)
    else:
        codex_copied = archive_codex_transcripts(effective_source, store_dir=project_dir, **budgeted)
    if codex_copied:
        print(f"  Archived {len(codex_copied)} Codex transcript(s)")

    # Step 2: Determine what to build from — aggregate all worktree archives
    build_sources: list[Path] = []
    for wt_archive in all_worktree_archive_dirs(project_dir):
        build_sources.append(wt_archive)
    # Include this worktree's archive if not already found by worktree discovery
    if archive_dir.exists() and any(archive_dir.glob("*.jsonl")):
        resolved = archive_dir.resolve()
        if resolved not in {p.resolve() for p in build_sources}:
            build_sources.append(archive_dir)

    # Fall back to direct source if no archives exist yet (first run)
    if not build_sources and source_dirs:
        build_sources = [source_dirs[0]]

    # Step 3: Open or create SQLite database (shard-aware)
    index_dir.mkdir(parents=True, exist_ok=True)
    from synapt.recall.sharding import is_sharded
    if is_sharded(index_dir):
        from synapt.recall.sharded_db import ShardedRecallDB
        db = ShardedRecallDB.open(index_dir)
        print(f"  Sharded layout: {db.shard_count} data shard(s)")
    else:
        db = _open_build_db(index_dir / "recall.db")

    # Fingerprint the inputs and short-circuit a no-op run.
    #
    # NOT before all work: archiving (Step 1) has already run and scanned the
    # source dirs by this point. It copied nothing -- which is exactly why the
    # signature matches, since the signature is path, size and mtime -- but the
    # skip line must not claim a stage was skipped when it executed. An operator
    # reads that line and stops looking, so it says what actually happened.
    #
    # A fast build and a broken build look identical from outside unless the
    # build says which stages it skipped, so the no-op path REPORTS as well as
    # returning early. Computed unconditionally, not only when incremental, so a
    # full rebuild still leaves a baseline for the next incremental run --
    # otherwise the first incremental build after any full one can never be a
    # no-op and the signal looks broken.
    #
    # `is_noop` fails toward doing the work when the prior signature is absent,
    # malformed, or version-mismatched. That asymmetry is deliberate: a wrong
    # "changed" costs one unnecessary build, while a wrong "unchanged" leaves
    # real content unindexed and prints a reassuring line about it.
    from synapt.recall.build_delta import (
        MANIFEST_KEY as SIGNATURE_KEY,
        compute_input_signature,
        is_noop,
        signature_from_manifest,
        signature_to_manifest,
    )
    from synapt.recall.channel import _channels_dir

    # The ChatGPT export is parsed into the index on every build, so it is a
    # build input and must be a signed one (Atlas, r2 on v3).
    archive_paths = [Path(chatgpt_archive).expanduser()] if chatgpt_archive else []

    def _readonly_signature():
        """Signature over the inputs the build only READS.

        Keyed on `build_sources` -- the ARCHIVE the build actually parses -- and
        not on `source_dirs`, the outside directories Step 1 copies FROM. Signing
        the copy source cannot see anything reaching the archive by another route
        (Codex rollouts are copied straight from the Codex sessions directory and
        never pass through source_dirs at all), and it mis-times everything else:
        a transcript written after Step 1's copy is present in source_dirs and
        absent from the archive, so it gets signed as parsed without having been.
        Sign what is PARSED, not what it was copied from (Stromus, r1 on v6).

        Journals are excluded deliberately: the build WRITES them (auto-journal
        stubs), so they differ before and after by design and cannot be used to
        detect an outside arrival. Everything here is content the build treats
        as immutable for the duration of the run, which makes a difference
        between two samples of it proof that something landed mid-build.
        """
        return compute_input_signature(
            source_dirs=build_sources,
            channels_dir=_channels_dir(project_dir),
            archive_paths=archive_paths,
        )

    readonly_before = _readonly_signature()
    build_signature = compute_input_signature(
        source_dirs=build_sources,
        channels_dir=_channels_dir(project_dir),
        journal_paths=_build_journal_files(project_dir),
        archive_paths=archive_paths,
    )
    # A store written before turn names were settled may have lost turns of sessions that share the first
    # 8 characters of their id, while its file list says their files are done. Read those files once more.
    unsettled = (
        _files_sharing_a_short_name(build_sources, db)
        if incremental and db.get_metadata(TURN_NAMES_KEY) != TURN_NAMES_VERSION
        else set()
    )
    from synapt.recall.compaction import compaction_index_ready
    if (
        incremental
        and not unsettled
        and compaction_index_ready(project_dir)
        and is_noop(signature_from_manifest(db.load_manifest()), build_signature)
    ):
        print("  Up to date: no transcript, channel or journal input changed")
        print("  Skipped: parse, enrich, index (archive scanned; nothing new)")
        _index_saved_facts(db, project_dir)
        # Loaded with the caller's word on embeddings, so a store with none starts them here as a full build does.
        return TranscriptIndex.load(index_dir, use_embeddings=use_embeddings)

    # Step 4: Load existing data for incremental builds
    incremental_manifest = None
    existing_chunks = []
    if incremental:
        manifest = db.load_manifest()
        if manifest.get("chunk_count"):
            incremental_manifest = manifest
            existing_chunks = db.load_chunks()
            print(f"  Incremental: {len(existing_chunks)} existing chunks")
        elif (index_dir / "manifest.json").exists():
            # Fallback: legacy JSON manifest
            try:
                with open(index_dir / "manifest.json", encoding="utf-8") as f:
                    incremental_manifest = json.load(f)
                existing_index = TranscriptIndex.load(index_dir)
                existing_chunks = existing_index.chunks
                print(f"  Incremental: {len(existing_chunks)} existing chunks")
            except (json.JSONDecodeError, OSError) as exc:
                print(f"  Warning: corrupt manifest, falling back to full rebuild ({exc})")
                incremental_manifest = None
                existing_chunks = []

    parse_manifest = incremental_manifest
    if incremental_manifest and unsettled:
        print(f"  Reading {len(unsettled)} file(s) again: their sessions share a short id")
        parse_manifest = {
            **incremental_manifest,
            "source_files": [
                src for src in incremental_manifest.get("source_files", [])
                if src.get("name") not in unsettled
            ],
        }

    # Strip old journal chunks — they'll be re-parsed fresh below
    all_chunks = [c for c in existing_chunks if c.turn_index >= 0]

    # Detect content profile from existing chunks (if available) to set
    # sub-chunk threshold. Personal content disables sub-chunking to
    # preserve full conversation turns for retrieval (#455).
    _subchunk_min = None  # None = use default (1200)
    if all_chunks:
        from synapt.recall.content_profile import detect_content_profile, adaptive_params
        _profile = detect_content_profile(all_chunks)
        _subchunk_min = adaptive_params(_profile).subchunk_min_text
        if _subchunk_min != 1200:
            logger.info("build: content profile %s → subchunk_min_text=%d",
                         _profile.content_type, _subchunk_min)

    # Build from archived transcripts (BM25-only, no DB needed for parsing)
    if progress:
        progress("parsing")
    logger.info("build: parsing transcripts from %d source(s)...", len(build_sources))
    skipped_oversize: list[dict] = []
    skipped_lines: list[dict] = []
    failed_files: list[dict] = []
    config_warnings: list[str] = []
    # Each file's stamp is taken BEFORE it is read. The next build skips a file whose stamp matches,
    # so a stamp taken afterwards would cover words added since the read, and they would stay out.
    stamps = [
        (build_source, fp, fp.stat())
        for build_source in build_sources
        for fp in sorted(build_source.glob("*.jsonl"))
    ]
    for build_source in build_sources:
        index = build_index(
            build_source,
            use_embeddings=False,
            incremental_manifest=parse_manifest,
            subchunk_min_text=_subchunk_min,
        )
        all_chunks.extend(index.chunks)
        skipped_oversize.extend(index.skipped_oversize)
        skipped_lines.extend(index.skipped_lines)
        failed_files.extend(index.failed_files)
        # Same env override is resolved once per build_source; dedupe by text
        # rather than plumbing it through as a single shared value, since
        # each call already independently prints its own warning line.
        for warning in index.config_warnings:
            if warning not in config_warnings:
                config_warnings.append(warning)
    logger.info("build: parsed %d chunks in %.1fs", len(all_chunks), _time.monotonic() - build_t0)

    # ChatGPT archive (separate source)
    if chatgpt_archive:
        archive_path = Path(chatgpt_archive).expanduser()
        print(f"\n[build] Parsing ChatGPT archive {archive_path} ...")
        chatgpt_chunks = parse_chatgpt_archive(archive_path)
        print(f"[build] Parsed {len(chatgpt_chunks)} ChatGPT chunks")
        all_chunks.extend(chatgpt_chunks)

    # Asked of "nothing was loaded" and not of the flag: a build without its list of files starts from nothing too.
    # Here, so that the kept turns get their names and their journal stubs together with the turns just read.
    if incremental_manifest is None:
        all_chunks.extend(_turns_not_read(db, index_dir, read=all_chunks))

    # Channel messages → searchable chunks
    try:
        from synapt.recall.channel import _channels_dir, _read_messages, ChannelMessage
        from synapt.recall.core import TranscriptChunk
        from synapt.recall.scrub import scrub_text
        import hashlib as _hashlib
        ch_dir = _channels_dir(project_dir)
        if ch_dir.exists():
            channel_chunks = []
            for ch_file in sorted(ch_dir.glob("*.jsonl")):
                ch_name = ch_file.stem
                messages = _read_messages(ch_file)
                # Group consecutive messages into chunks (max 10 per chunk)
                for i in range(0, len(messages), 10):
                    batch = messages[i:i+10]
                    if not batch:
                        continue
                    body_parts = []
                    for msg in batch:
                        if msg.type in ("message", "directive"):
                            body_parts.append(f"{msg.from_agent}: {msg.body}")
                    if not body_parts:
                        continue
                    text = scrub_text("\n".join(body_parts))
                    seed = f"ch_{ch_name}_{batch[0].timestamp}_{i}"
                    chunk_id = f"ch_{_hashlib.sha256(seed.encode()).hexdigest()[:12]}:t{i//10}"
                    chunk = TranscriptChunk(
                        id=chunk_id,
                        session_id=f"channel_{ch_name}",
                        timestamp=batch[0].timestamp,
                        turn_index=i // 10,
                        user_text="",
                        assistant_text=text,
                    )
                    channel_chunks.append(chunk)
            if channel_chunks:
                all_chunks.extend(channel_chunks)
                print(f"  Channels: {len(channel_chunks)} chunks from {len(list(ch_dir.glob('*.jsonl')))} channel(s)")
    except Exception as exc:
        logger.debug("Channel indexing failed: %s", error_reason(exc, ": "))

    # Tier 1: Synthesize auto-journal stubs for sessions without entries
    from synapt.recall.journal import _journal_path, synthesize_journal_stubs
    from synapt.recall.core import parse_journal_entries

    journal_files = _build_journal_files(project_dir)
    # Recomputed rather than taken as journal_files[0]: relying on the
    # helper's ordering would make a harmless reordering there a silent
    # bug here.
    local_journal = _journal_path(project_dir)

    transcript_chunks = [c for c in all_chunks if c.turn_index >= 0]
    if transcript_chunks:
        sessions: dict[str, list] = {}
        for c in transcript_chunks:
            sessions.setdefault(c.session_id, []).append(c)
        # Only synthesize stubs into the local journal
        synthesized = synthesize_journal_stubs(sessions, local_journal, project_root=str(project_dir))
        if synthesized:
            print(f"  Auto-journal: {synthesized} stub(s) synthesized")

    # THE JOURNAL READ BOUNDARY. Stub synthesis is done; parsing has not begun.
    # This is the journal state the index is about to reflect, and it is the
    # only sample that can tell the build's OWN writes from an outside arrival:
    # everything before this line is ours, everything after it is somebody
    # else's. v4 excluded journals from the arrival guard entirely to avoid
    # mistaking synthesis for an arrival -- correct about our writes, and it
    # surrendered every genuine journal arrival along with them (Atlas, r2 on
    # v4: an entry appended after the index save was certified as indexed and
    # the next run returned zero of it). Excluding a class to suppress a false
    # positive gives up the true positives in the same motion.
    # ONE FULL SAMPLE, TAKEN HERE, AND IT IS THE ONE THAT GETS PERSISTED.
    # v5 compared journals, then compared read-only inputs, then computed a
    # THIRD signature to store -- so the value written to the manifest was never
    # the value that was checked, and anything arriving in between was certified
    # as indexed without being read (Atlas, r2 on v5: measured, three signature
    # computations after the index write). Two samples of the same quantity are
    # not the same sample. The stored signature is therefore taken HERE, before
    # any guard runs, and the guards only decide whether to keep it: nothing that
    # happens later can enter a value that was already computed.
    signature_at_read = compute_input_signature(
        source_dirs=build_sources,
        channels_dir=_channels_dir(project_dir),
        journal_paths=journal_files,
        archive_paths=archive_paths,
    )
    readonly_at_read = _readonly_signature()

    # Journal entries → searchable chunks from ALL worktrees
    for journal_file in journal_files:
        if journal_file.exists():
            journal_chunks = parse_journal_entries(journal_file)
            if journal_chunks:
                print(f"  Journal: {len(journal_chunks)} entries from {journal_file.parent.name}")
                all_chunks.extend(journal_chunks)

    if not all_chunks:
        # A store whose ONLY source content is an oversize-skipped file (no
        # other transcripts, journal entries or channel messages) never
        # reaches the manifest write below -- still print the skip here so
        # it is visible in this build's own output, even though it will not
        # persist into the freshness banner until a build with other content
        # runs. Narrow edge case; the manifest/freshness path above handles
        # the realistic one (a pathological file alongside real content).
        if skipped_oversize:
            total_skipped_bytes = sum(s["size"] for s in skipped_oversize)
            print(
                f"  Skipped (oversize): {len(skipped_oversize)} file(s), "
                f"{format_size(total_skipped_bytes)} not indexed -- see "
                "SYNAPT_MAX_TRANSCRIPT_FILE_BYTES"
            )
        if skipped_lines:
            total_skipped_line_bytes = sum(s["size"] for s in skipped_lines)
            print(
                f"  Skipped (oversize line): {len(skipped_lines)} line(s), "
                f"{format_size(total_skipped_line_bytes)} not indexed -- see "
                "SYNAPT_MAX_TRANSCRIPT_LINE_BYTES"
            )
        if _index_saved_facts(db, project_dir) and progress:
            progress(ONLY_FACTS)
        return None

    # Dedup by chunk id. One session read twice drops out here; two sessions never may.
    from synapt.recall.core import settle_turn_names
    settle_turn_names(all_chunks, db.names_beside({c.session_id for c in all_chunks}))
    deduped = []
    seen_ids: dict[str, str] = {}
    left_out: list[str] = []
    for chunk in all_chunks:
        if chunk.id not in seen_ids:
            seen_ids[chunk.id] = chunk.session_id
            deduped.append(chunk)
        elif seen_ids[chunk.id] != chunk.session_id:
            left_out.append(chunk.session_id)
    if left_out:
        print(
            f"  WARNING: {len(left_out)} turn(s) from {len(set(left_out))} session(s) left out: "
            "another session already has their name"
        )

    # Build final index with SQLite backend
    if progress:
        progress("indexing")
    logger.info("build: saving %d chunks to FTS5 index...", len(deduped))
    save_t0 = _time.monotonic()
    final_index = TranscriptIndex(
        deduped,
        use_embeddings=use_embeddings,
        cache_dir=index_dir,
        db=db,
    )
    final_index.skipped_oversize = skipped_oversize
    final_index.config_warnings = config_warnings
    final_index.skipped_lines = skipped_lines
    # The old "nothing changed" mark goes before the save and comes back only at the very end, so a
    # build that stops anywhere in between is never followed by one that says "Up to date".
    db.delete_metadata(SIGNATURE_KEY)
    try:
        final_index.save(index_dir)
    finally:
        if on_saved and final_index.chunks_saved:
            on_saved()
    logger.info("build: FTS5 save complete in %.1fs", _time.monotonic() - save_t0)

    # The file list is saved HERE, as soon as the chunks are live, and not at the end: a build stopped
    # in the later steps would otherwise read every finished file again. The compaction summaries go
    # first, because their step reads the same list to decide which files it has already handled.
    # Compaction handoffs get an explicit continuity-metadata projection, so
    # SessionStart need not rely on their incidental ordinary-turn shape or
    # reopen and scan a transcript.
    compaction_indexed = True
    try:
        from synapt.recall.compaction import update_compaction_summary_index
        update_compaction_summary_index(
            build_sources,
            project=project_dir,
            previous_manifest=incremental_manifest,
        )
    except Exception as exc:
        compaction_indexed = False
        logger.warning("Compaction summary indexing failed: %s", error_reason(exc, ": "))

    # Store source file info in DB metadata
    #
    # Oversize-skipped files are EXCLUDED from source_files
    # deliberately: this list is what the next incremental build's
    # already_indexed stamp-match reads (core.py build_index), and a stamp
    # match there means "unchanged since a successful parse" -- true for
    # every entry here except an oversize file, which was never parsed at
    # all. Including it would make it match its own stamp on the very next
    # build and vanish into the ordinary "already indexed" skip path forever,
    # indistinguishable from content that WAS successfully searched. Leaving
    # it out means the ceiling check re-runs (one cheap stat) and re-reports
    # it every build instead.
    #
    # A file with a SKIPPED LINE is not excluded the same way: its other
    # lines DID parse successfully, so its stamp genuinely reflects what is
    # in the index (minus the one line, which will be skipped again on the
    # next build regardless of the stamp match). skipped_lines is threaded
    # through as its own manifest key purely for visibility, not staleness.
    #
    # A file whose reading failed is left out too, so that the next build reads it again.
    not_read = {(s["dir"], s["name"]) for s in [*skipped_oversize, *failed_files]}
    source_files = []
    for build_source, fp, st in stamps:
        if (build_source.name, fp.name) in not_read:
            continue
        source_files.append({
            "name": fp.name,
            # Exact identity for sidecar projections such as compaction
            # summaries. ``dir`` remains for the transcript parser's
            # backwards-compatible incremental key.
            "source_path": str(fp),
            # The source dir scopes the name. This list is FLAT across every
            # build source, so two worktrees archiving the same session name
            # produce two entries that are indistinguishable without it, and
            # a basename-keyed reader silently keeps only one of them.
            "dir": build_source.name,
            "mtime": st.st_mtime,
            "size": st.st_size,
        })
    db.save_manifest({
        "source_files": source_files,
        "skipped_oversize": skipped_oversize,
        "skipped_lines": skipped_lines,
    })
    db.set_metadata(TURN_NAMES_KEY, TURN_NAMES_VERSION)

    # Cluster chunks by topic similarity. recall#435: full-corpus, O(store
    # size) not O(what changed) -- skipped for the automatic, silent rebuild
    # a bare resume triggers (cold_no_caller_refresh), which must return in
    # seconds. New chunks stay unclustered until the next build that does not
    # skip this (an explicit `synapt build`/`rebuild`, or the follow-on
    # maintenance operation) -- named tradeoff, not a silent gap: transcript_only
    # is still computed below (Phase 10 auto-tagging reads it), just not passed
    # through cluster_chunks.
    transcript_only = [c for c in deduped if c.turn_index >= 0]
    if skip_clustering:
        if progress:
            progress("clustering_skipped")
        logger.info(
            "build: skipping full-corpus clustering (recall#435) -- %d transcript "
            "chunks stay unclustered until the next non-skipping build",
            sum(1 for c in transcript_only),
        )
        print(
            f"  Clusters: skipped ({len(transcript_only)} chunks unclustered until "
            "the next full build/maintenance pass, recall#435)"
        )
    if progress and not skip_clustering:
        progress("clustering")
    if not skip_clustering:
        logger.info("build: clustering %d transcript chunks...", sum(1 for c in transcript_only))
    from synapt.recall.clustering import cluster_chunks as _cluster_chunks, generate_concat_summary
    if not skip_clustering and transcript_only:
        clusters = _cluster_chunks(transcript_only)
        if clusters:
            # Build chunk ID → TranscriptChunk lookup for summary generation
            chunk_map = {c.id: c for c in transcript_only}
            memberships = []
            for cl in clusters:
                for cid in cl["chunk_ids"]:
                    memberships.append((cl["cluster_id"], cid, cl["created_at"]))
            # Enrich each cluster with search_text from member chunk content.
            # Include user_text, tools, and files so concise-mode search
            # can find clusters by what users asked, not just assistant answers.
            search_log = ProgressLog("clusters: search text", len(clusters), "clusters")
            for position, cl in enumerate(clusters, 1):
                search_log.tick(position)
                member_chunks = [chunk_map[cid] for cid in cl["chunk_ids"] if cid in chunk_map]
                texts: list[str] = []
                for c in member_chunks:
                    if c.assistant_text:
                        texts.append(c.assistant_text)
                    if c.user_text:
                        texts.append(c.user_text)
                    if c.tools_used:
                        texts.append(" ".join(c.tools_used))
                    if c.files_touched:
                        texts.append(" ".join(c.files_touched))
                joined = " ".join(texts)
                if len(joined) > 4000:
                    joined = joined[:4000].rsplit(" ", 1)[0]
                cl["search_text"] = joined
            search_log.done()

            clusters_receipt = db.save_clusters(clusters, memberships)
            # Pre-generate concat summaries at build time (read path stays pure).
            # Skip clusters that already have LLM summaries (preserved across rebuilds).
            llm_cluster_ids = {
                r["cluster_id"]
                for r in db.index_conn.execute(
                    "SELECT cluster_id FROM cluster_summaries WHERE method = 'llm'"
                ).fetchall()
            }
            summaries_log = ProgressLog("clusters: summaries", len(clusters), "clusters")
            for position, cl in enumerate(clusters, 1):
                summaries_log.tick(position)  # before the skip, so a run of already-summarised clusters still moves n/N
                if cl["cluster_id"] in llm_cluster_ids:
                    continue  # Already has LLM summary
                member_chunks = [chunk_map[cid] for cid in cl["chunk_ids"] if cid in chunk_map]
                if member_chunks:
                    summary = generate_concat_summary(member_chunks, max_tokens=200)
                    if summary:
                        db.save_cluster_summary(cl["cluster_id"], summary)
            summaries_log.done()
            clusters_line = f"  Clusters: {len(clusters)} topic clusters from {sum(c['chunk_count'] for c in clusters)} chunks"
            dangling_removed = clusters_receipt.get("dangling_removed", 0)
            if dangling_removed:
                clusters_line += f" ({dangling_removed} dangling row(s) removed)"
            print(clusters_line)
        else:
            print("  Clusters: none (chunks may not be related enough)")

    # Auto-tag clusters + build timeline arcs (Phase 10)
    try:
        from synapt.recall.journal import (
            _read_all_entries, _journal_path, _dedup_entries,
        )
        from synapt.recall.tagging import extract_tags as _extract_tags
        from synapt.recall.timeline import (
            build_timeline_clusters,
            save_timeline_clusters,
        )

        # Read journal entries from ALL worktrees (not just local) and
        # dedup by session_id, preferring enriched over auto stubs.
        all_journal_entries: list = []
        for jf in journal_files:
            if jf.exists():
                all_journal_entries.extend(_read_all_entries(jf))
        j_entries = _dedup_entries(all_journal_entries)

        # Tag topic clusters with issue refs, branches, keywords
        if transcript_only:
            tagged = 0
            all_clusters = db.load_clusters()
            tags_log = ProgressLog("clusters: tags", len(all_clusters), "clusters")
            for position, cl in enumerate(all_clusters, 1):
                tags_log.tick(position)
                if cl["cluster_type"] != "topic":
                    continue
                tags = _extract_tags(cl, j_entries)
                if tags:
                    said = db.index_conn.execute(
                        "SELECT search_text FROM clusters WHERE cluster_id = ?", (cl["cluster_id"],)
                    ).fetchone()[0]
                    # A build that skips the grouping finds the tags of the build before it at the end.
                    new_search = said.removesuffix(" " + " ".join(cl["tags"])) + " " + " ".join(tags)
                    db.index_conn.execute(
                        "UPDATE clusters SET tags = ?, search_text = ? "
                        "WHERE cluster_id = ?",
                        (json.dumps(tags), new_search, cl["cluster_id"]),
                    )
                    tagged += 1
            tags_log.done()
            if tagged:
                db.index_conn.commit()
                # FTS is kept in sync by the clusters_au trigger on UPDATE;
                # save_timeline_clusters() also does a full FTS rebuild.
                print(f"  Tags: {tagged} topic clusters tagged")

        # Build timeline arcs from session grouping
        timeline = build_timeline_clusters(db, j_entries)
        if timeline:
            save_timeline_clusters(db, timeline)
            print(f"  Timeline: {len(timeline)} arcs")
    except Exception as exc:
        logger.warning("Phase 10 (tagging/timeline) failed: %s", error_trace(exc))

    # Process pending promotions (advance tiers based on access stats)
    try:
        from synapt.recall.promotion import process_build_promotions
        with phase("build: promotions"):
            promo = process_build_promotions(db)
        promo_total = sum(promo.values())
        if promo_total:
            print(f"  Promotions: {promo['summaries_upgraded']} summaries, "
                  f"{promo['candidates_flagged']} candidates, "
                  f"{promo['knowledge_promoted']} knowledge")
    except Exception:
        pass  # Never fail a build due to promotions

    # THE SUMMARY GRINDER IS NOT RUN FROM A BUILD.
    #
    # `upgrade_large_cluster_summaries` makes LLM calls, so it is unbounded work
    # of a different KIND from everything else here: the rest of a build is
    # local and its cost scales with what changed, while this scales with an
    # external service and runs on every build regardless. It also sat inside a
    # bare `except: pass`, so a build reported success whether it worked, did
    # nothing, or failed -- which is the state that makes a cost invisible.
    #
    # Its explicit home is the `maintain` subcommand, which does not exist yet.
    #
    # WHAT IS AND IS NOT LOST IN THE MEANTIME. Summaries come in TWO TIERS, and
    # every loose sentence about this change has been wrong by collapsing them:
    #
    #   CONCAT is the baseline, and it is unaffected. The clustering step above
    #   pre-generates a concat summary for EVERY cluster on every build, skipping
    #   only those that already hold an LLM one. So no cluster is left without a
    #   summary by this change.
    #
    #   LLM is the upgrade, and it has two triggers. `process_build_promotions`
    #   upgrades by ACCESS TIER and still runs. The removed pass upgraded by
    #   SIZE, independent of access -- which is why its query looked for
    #   clusters where `method = 'llm'` was absent.
    #
    # So the residual is exactly this: a cluster that is large but rarely
    # searched keeps its concat summary and waits for `maintain` to be UPGRADED
    # to LLM quality. It does not go unsummarized.
    #
    # Recorded at this length because two earlier drafts of this comment said
    # "summaries stop being generated" and then "no longer gets a summary" --
    # the same error twice, from writing "summary" unqualified in a system that
    # has two tiers of them.

    # Maintain adaptive memory: decay, archival, log compaction
    try:
        with phase("build: decay scores"):
            decayed = db.recompute_decay_scores()
        with phase("build: archive cold clusters"):
            archived = db.archive_cold_clusters()
        with phase("build: compact access log"):
            compacted = db.compact_access_log()
        parts = []
        if archived:
            parts.append(f"{len(archived)} clusters archived")
        if compacted:
            parts.append(f"{compacted} log entries compacted")
        if parts:
            print(f"  Memory maintenance: {', '.join(parts)}")
    except Exception as exc:
        logger.debug("Memory maintenance failed: %s", error_reason(exc, ": "))

    # Compact + dedup knowledge nodes
    try:
        from synapt.recall.knowledge import (
            SetAsideFailed, carry_corrections, dedup_knowledge_nodes, compact_knowledge, _knowledge_path,
            format_dedup_pairs, hidden_by_merge, set_aside_note,
        )
        # Always compact first — removes same-ID duplicates from append-only JSONL
        kn_path = _knowledge_path(project_dir)
        set_aside: list = []
        merged_pairs: list = []
        lookalikes: list = []
        try:
            if kn_path.exists():
                carry_corrections(kn_path, index_dir)  # before the merge, which copies the file over the index
                with phase("knowledge: compact"):
                    compacted = compact_knowledge(kn_path, set_aside)
                if compacted and set_aside:
                    print(f"  Knowledge compact: removed {compacted} line(s); among them earlier facts, set aside below")
                elif compacted:
                    print(f"  Knowledge compact: removed {compacted} stale version(s)")
            # Then merge semantically similar nodes (different IDs, same content)
            with phase("knowledge: dedup"):
                merged = dedup_knowledge_nodes(
                    threshold=0.7, project_dir=project_dir,
                    merged_pairs=merged_pairs, lookalikes=lookalikes, set_aside=set_aside,
                )
        except SetAsideFailed as exc:
            print(f"  Knowledge compact: NOT DONE, your saved facts are as they were: {exc}")
            merged = 0
        if set_aside:
            print(f"  {set_aside_note(set_aside, kn_path)}")
        if merged or lookalikes:
            _print_facts_on_any_terminal()
        if merged:
            print(f"  Knowledge dedup: merged {merged} fact(s) saying the same words")
            for line in format_dedup_pairs(merged_pairs, "same as"):
                print(f"    {line}")
        if lookalikes:
            print(f"  Knowledge dedup: {len(lookalikes)} look-alike pair(s) left in place")
            for line in format_dedup_pairs(lookalikes, "looks like"):
                print(f"    {line}")
        hidden = hidden_by_merge(project_dir)
        if hidden:
            print(f"  Knowledge: {len(hidden)} fact(s) hidden by an older merge although "
                  f"the words differ; see 'synapt recall hidden'")
    except Exception as exc:
        logger.debug("Knowledge dedup failed: %s", error_reason(exc, ": "))
    _index_saved_facts(db, project_dir)

    # Build cross-session links (pre-computed nearest neighbors across sessions)
    if use_embeddings and final_index._has_chunk_embeddings():
        try:
            n_links = final_index.build_cross_session_links()
            if n_links:
                print(f"  Cross-session links: {n_links} links across {len(set(c.session_id for c in deduped))} sessions")
        except Exception as exc:
            logger.debug("Cross-session linking failed: %s", error_reason(exc, ": "))

    # Persist the signature so the NEXT run can tell "nothing changed" from "no
    # idea". Written last and alone: the file list was saved right after the
    # chunks, and a list without a signature is exactly what a stopped build must
    # leave, since the next run then does the work instead of skipping it.
    # RECOMPUTED, not the pre-build value. The build MUTATES ONE OF ITS OWN
    # SIGNED INPUTS: it synthesizes auto-journal stubs, so the journal on disk
    # after a build differs from the journal it read. Storing the pre-build
    # signature means the next run computes a different digest from an unchanged
    # workspace and the no-op can NEVER fire -- measured: pre 26636950,
    # post f4d4491d, on a workspace nobody touched in between.
    #
    # What is stored is therefore "the input state as of the end of this build",
    # which is exactly what the next run's pre-build signature is compared against.
    #
    # BUT A RECOMPUTE ALSO PICKS UP ARRIVALS. Anything that landed between the
    # index write and this line gets stat'd into the stored signature while
    # never having been read, so the next run compares equal, prints "Up to
    # date", and the content is invisible until something else happens to
    # change the digest. Measured on v3: a transcript dropped after the index
    # save was certified as indexed and returned zero content (Atlas, r2).
    #
    # So the signature is stored ONLY when the read-only inputs are unchanged
    # since the build read them. When they are not, the manifest keeps its file
    # list and carries NO signature, which `signature_from_manifest` resolves to
    # None and `is_noop` resolves to work. Failing toward one unnecessary build
    # is the same asymmetry the no-op check already documents, applied to the
    # one window where the build cannot vouch for its own inputs.
    #
    # TWO WINDOWS, TWO COMPARISONS, AND THE PERSISTED VALUE IS OLDER THAN BOTH.
    #   1. start -> read boundary: read-only inputs must not have moved while
    #      transcripts, channels and the archive were being parsed. Journals are
    #      excluded from THIS one only, because the build writes them in this
    #      window and would otherwise flag its own synthesis as an arrival.
    #   2. read boundary -> now: the full input set, all four classes, must be
    #      unchanged. Recomputed over the CURRENT sets rather than the ones read,
    #      so a file that APPEARED mid-build also fails -- the safe direction.
    # What is stored is `signature_at_read`, sampled before either comparison,
    # so an arrival at any later point -- including after this very check --
    # cannot be inside it. The next run then computes a different digest and
    # does the work.
    #
    # The first comparison is witnessed by the channel-arrival test. It
    # originally guarded mid-parse TRANSCRIPT arrivals; keying the signature on
    # `build_sources` subsumed that case, leaving it responsible for channels
    # and the archive, which are parsed before the journal read boundary.
    # Its witness pins store resolution through the explicit env seam rather
    # than inferring it from cwd -- an earlier attempt inferred, was defeated by
    # its own inference, and was wrongly reported as blocked by test isolation.
    if skipped_oversize:
        total_skipped_bytes = sum(s["size"] for s in skipped_oversize)
        print(
            f"  Skipped (oversize): {len(skipped_oversize)} file(s), "
            f"{format_size(total_skipped_bytes)} not indexed -- see "
            "SYNAPT_MAX_TRANSCRIPT_FILE_BYTES"
        )
    if skipped_lines:
        total_skipped_line_bytes = sum(s["size"] for s in skipped_lines)
        print(
            f"  Skipped (oversize line): {len(skipped_lines)} line(s), "
            f"{format_size(total_skipped_line_bytes)} not indexed -- see "
            "SYNAPT_MAX_TRANSCRIPT_LINE_BYTES"
        )
    inputs_stable = (
        readonly_at_read.digest == readonly_before.digest
        and compute_input_signature(
            source_dirs=build_sources,
            channels_dir=_channels_dir(project_dir),
            journal_paths=_build_journal_files(project_dir),
            archive_paths=archive_paths,
        ).digest == signature_at_read.digest
    )
    if inputs_stable and compaction_indexed and not failed_files:
        db.save_manifest(signature_to_manifest(signature_at_read))
    elif not compaction_indexed:
        print("  Note: compaction summary indexing failed; next run will not skip")
    elif failed_files:
        print(f"  Note: {len(failed_files)} transcript(s) could not be read; next run will try again")
    else:
        print("  Note: input changed during the build; next run will not skip")

    if progress:
        progress("finalizing")
    logger.info("build: complete in %.1fs (%d chunks)", _time.monotonic() - build_t0, len(deduped))
    return final_index


def discover_transcript_dirs() -> list[Path]:
    """Find all Claude Code project transcript directories.

    Scans ``<root>/*/`` under every root of ``claude_projects_roots``
    (configured roots first) for directories containing .jsonl files, sorted
    alphabetically within each root. A directory reached through two roots is
    listed once.
    """
    from synapt.recall.core import claude_projects_roots

    dirs = []
    seen: set[Path] = set()
    for base in claude_projects_roots():
        if not base.is_dir():
            continue
        for d in sorted(base.iterdir()):
            if d.is_dir() and any(d.glob("*.jsonl")) and d.resolve() not in seen:
                seen.add(d.resolve())
                dirs.append(d)
    return dirs


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------

_SPLIT_EXPERIMENTAL_WARNING = (
    "WARNING: sharded split mode is still experimental. "
    "Verify end-to-end sharded search results before treating split shards as production-safe."
)


def cmd_split(args: argparse.Namespace) -> None:
    """Split monolithic recall.db into quarterly shards."""
    from synapt.recall.sharding import split_monolithic_db, estimate_split
    index_dir = project_index_dir()
    print(_SPLIT_EXPERIMENTAL_WARNING, file=sys.stderr)

    if args.dry_run:
        plan = split_monolithic_db(index_dir, dry_run=True)
        print("Split plan (dry run):")
        total = 0
        for name, count in sorted(plan.items()):
            if name == "index.db":
                print(f"  {name}: knowledge, clusters, metadata")
            else:
                print(f"  {name}: {count} chunks")
                total += count
        print(f"  Total: {total} chunks across {len(plan) - 1} shard(s)")
        return

    try:
        plan = split_monolithic_db(index_dir)
        total = sum(v for k, v in plan.items() if k != "index.db")
        shards = len(plan) - 1  # Exclude index.db
        print(f"Split complete: {total} chunks across {shards} quarterly shard(s)")
        for name, count in sorted(plan.items()):
            if name != "index.db":
                print(f"  {name}: {count} chunks")
        print(f"\nOriginal recall.db preserved. Delete it manually after verifying.")
    except FileNotFoundError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
    except RuntimeError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


def _configure_codex_cwd_cache(index_dir: Path) -> None:
    """Arm the process-wide Codex session-cwd cache (recall#1125) for
    *index_dir* and guarantee it flushes at exit.

    Shared by every command whose call graph can reach
    ``list_codex_transcripts``/``caller_transcripts`` — a top-level command
    that reads Codex sessions without arming this cache pays the unscoped
    machine-wide scan cost the cache exists to avoid every single call,
    exactly as resume did before recall#1125's first fix. ``atexit`` covers
    early ``sys.exit`` paths the same way it does in ``cmd_resume``.
    """
    import atexit

    from synapt.recall.codex import configure_cwd_cache, flush_cwd_cache

    configure_cwd_cache(index_dir)
    atexit.register(flush_cwd_cache)


def cmd_build(args: argparse.Namespace) -> None:
    """Build a transcript index from local files, HuggingFace, or ChatGPT."""
    if getattr(args, "check_floor", False):
        # Before ANY index resolution: the check reads the host and nothing else.
        sys.exit(_check_build_floor())
    project = working_folder()
    index_dir = project_index_dir(project)
    # recall#1123 hardening: index_dir is derived FROM project here, so this
    # can only fire if a future change gives cmd_build its own ambient
    # index resolution -- an invariant assertion, not a live guard today.
    _refuse_if_index_disagrees_with_source(args, index_dir, project)
    _configure_codex_cwd_cache(index_dir)
    use_emb = not args.no_embeddings

    # Re-scrub archives if requested
    rescrubbed = False
    if getattr(args, "rescrub", False):
        from synapt.recall.transcript_copy import scrub_again

        archive_dirs = list(all_worktree_archive_dirs(project))
        archive_dir = project_archive_dir(project)
        if archive_dir.exists() and archive_dir.resolve() not in {p.resolve() for p in archive_dirs}:
            archive_dirs.append(archive_dir)

        total = 0
        for ad in archive_dirs:
            for jsonl_file in sorted(ad.glob("*.jsonl")):
                scrub_again(jsonl_file)
                total += 1
        if total:
            print(f"[build] Re-scrubbed {total} archived transcript(s)")
            args.incremental = False  # Force full rebuild after rescrub
            rescrubbed = True

    # Check for legacy index
    legacy = _check_legacy_index()
    if legacy:
        print(f"[build] Note: legacy index found at {legacy}")
        print(f"[build] New location: {index_dir}")
        print()

    from synapt.recall.codex import _has_buildable_transcripts
    from synapt.recall.knowledge import _knowledge_path

    source_dirs: list[Path] = []
    if args.source:
        for src in args.source:
            source_dirs.append(Path(src).expanduser())

    if args.hf:
        hf_dir = _download_hf_transcripts(args.hf)
        if hf_dir:
            source_dirs.append(hf_dir)

    if not source_dirs and not args.chatgpt_archive:
        auto_dirs = project_transcript_dirs()
        for line in chat_folders_left_out():
            print(f"[build] {line}", file=sys.stderr)
        if auto_dirs:
            source_dirs = auto_dirs
            for td in auto_dirs:
                print(f"[build] Found project transcripts at {td}")
        elif (
            not all_worktree_archive_dirs(project) and not _has_buildable_transcripts(project)
            and not _knowledge_path(project).exists()
            and not any(f.is_file() and f.stat().st_size for f in _build_journal_files(project))
        ):
            # No live Claude transcripts, no archived transcripts, no
            # discoverable Codex sessions, no saved facts AND no journal entry
            # for this project — nothing to build. A journal written by hand
            # in a folder with no chats is read by the build like any other.
            #
            # The Codex arm is the one this guard was missing. `_archive_and_build`
            # runs `archive_codex_transcripts` unconditionally, so a codex-only
            # project HAD work to do and this pre-check refused it before the
            # sweep ever ran. A guard must ask the same question as the step it
            # gates; this one asked a narrower one and won.
            print("Error: no transcripts found for current project.", file=sys.stderr)
            print("Specify --source, --hf, or --chatgpt-archive explicitly.", file=sys.stderr)
            sys.exit(1)

    if use_emb and not _store_has_embeddings(project):
        print(f"[build] {_no_embeddings_line()}")
    elif use_emb:
        print("[build] Computing embeddings (this may take a moment) ...")

    phases: list[str] = []
    try:
        final_index = _archive_and_build(
            project,
            source_dirs=source_dirs or None,
            use_embeddings=use_emb,
            incremental=args.incremental,
            chatgpt_archive=args.chatgpt_archive,
            progress=phases.append,
            rescrub=rescrubbed,
        )
    except CorruptRecallDBError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(2)

    if not final_index and phases and phases[-1] == ONLY_FACTS:
        print("[build] Done! No transcripts to read; the saved facts were compared with the index.")
        _print_store_damage(project)
        return
    if not final_index:
        # A build that was stopped, or never got the lock, has already said so.
        if not (phases and phases[-1] in BUILD_NOT_FINISHED):
            print("Error: no chunks found.", file=sys.stderr)
        sys.exit(1)

    _wait_for_embeddings(final_index)
    stats = final_index.stats()
    print(f"\n[build] Done!")
    print(f"  Chunks: {stats['chunk_count']}")
    print(f"  Sessions: {stats['session_count']}")
    if stats.get("date_range"):
        print(f"  Date range: {stats['date_range']['earliest'][:10]} -> {stats['date_range']['latest'][:10]}")
    # index_dir is the store this build wrote: derived from the working directory with an explicit project, which
    # suppresses the environment's store roots. The zero-argument resolver reads those roots and names another store.
    print(f"  Saved to: {index_dir}")
    _print_store_damage(project)
    _catch_up_id_index()


def _print_store_damage(project: Path) -> None:
    """Name each store file with lines its reader cannot read; a clean store prints nothing."""
    from synapt.recall.store_damage import said_after_build

    for line in said_after_build(project):
        print(f"  {line}")


def _catch_up_id_index() -> None:
    """Bring the channel id index up to each room log's end after a build.

    Only an existing channel store is caught up; a build never creates one.
    A failure is printed and never fails the build.
    """
    from synapt.recall import channel

    try:
        if channel._db_path().exists():
            channel.id_refs_catch_up()
    except Exception as exc:
        print(f"[build] id index catch-up failed: {type(exc).__name__}: {sqlite_error_text(exc)}", file=sys.stderr)


def cmd_code(args: argparse.Namespace) -> None:
    """Code symbols plus team memory for one plain-language query."""
    from synapt.recall.server import recall_code

    print(
        recall_code(
            args.query,
            repo_root=args.repo_root,
            max_symbols=args.max_symbols,
            max_chunks=args.max_chunks,
        )
    )


def cmd_why(args: argparse.Namespace) -> None:
    """Who last wrote FILE:LINE, and which recorded sessions touched the file around then."""
    from synapt.recall import code_git
    from synapt.recall.sharding import is_sharded
    from synapt.recall.why import why

    try:
        root = args.repo_root or code_git.top_of(".")
        index_dir = _resolve_index_dir(args)
        has_index = (
            (index_dir / "recall.db").exists()
            or (index_dir / "chunks.jsonl").exists()
            or is_sharded(index_dir)
        )
        index = TranscriptIndex.load(index_dir, use_embeddings=False) if has_index else None
        print(why(index, root, args.target, window_hours=args.window_hours, max_chunks=args.max_chunks))
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)


def _read_date_bounds(args: argparse.Namespace) -> None:
    """Read --after/--before before anything is searched; an unreadable date exits 2."""
    from synapt.recall.date_bound import DateBoundError, read_bounds

    try:
        args.after, args.before = read_bounds(args.after, args.before)
    except DateBoundError as exc:
        print(exc, file=sys.stderr)
        sys.exit(2)


def cmd_search(args: argparse.Namespace) -> None:
    """Search the transcript index."""
    import time
    from synapt.recall.config import load_config
    from synapt.recall.sharding import is_sharded

    profile = getattr(args, "profile", False)

    _read_date_bounds(args)
    index_dir = _resolve_index_dir(args)
    if (
        not (index_dir / "recall.db").exists()
        and not (index_dir / "chunks.jsonl").exists()
        and not is_sharded(index_dir)
    ):
        print(f"Error: no index found at {index_dir}", file=sys.stderr)
        print("Run 'synapt recall build' or 'synapt recall setup' first.", file=sys.stderr)
        sys.exit(1)

    # Resolve max_tokens: CLI flag → config → default (500 for CLI)
    max_tokens = args.max_tokens
    if max_tokens is None:
        max_tokens = min(500, load_config().get_max_tokens())

    from synapt.recall.generations import PointerUnreadable

    try:
        t0 = time.perf_counter()
        index = TranscriptIndex.load(index_dir, use_embeddings=True)
        t_load = time.perf_counter()

        result = index.lookup(
            args.query,
            max_chunks=args.max_chunks,
            max_tokens=max_tokens,
            max_sessions=args.max_sessions,
            after=args.after,
            before=args.before,
            detect_contradictions=not getattr(args, "no_detect_contradictions", False),
        )
        t_search = time.perf_counter()
    except PointerUnreadable as exc:
        # Its own sentence says what to do; a traceback would add nothing but noise.
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)

    # The store held vectors and nothing reads them now: search fell from meaning
    # to words, so say so once. A provider refused for its width says it itself.
    from synapt.recall.embeddings import no_provider_because
    if getattr(index, "_vectors_unread", False) and no_provider_because() == "absent":
        print(VECTORS_UNREAD_LINE, file=sys.stderr)

    unfinished = unfinished_build_line(index_dir)
    if result:
        print(result)
        if unfinished:
            print(f"Note: {unfinished}", file=sys.stderr)
    else:
        print(f"No results found. {unfinished}" if unfinished else "No results found.")

    if profile:
        t_total = t_search - t0
        emb_status = index._embedding_status
        emb_loaded = getattr(index, "_embeddings_loaded", "n/a")
        chunk_count = len(index.chunks)
        emb_matrix = getattr(index, "_emb_matrix", None)
        numpy_info = f"{emb_matrix.shape[0]}x{emb_matrix.shape[1]} float32" if emb_matrix is not None else "dict"
        print(f"\n--- Profile ---", file=sys.stderr)
        print(f"  Index load:    {t_load - t0:.3f}s", file=sys.stderr)
        print(f"  Search:        {t_search - t_load:.3f}s", file=sys.stderr)
        print(f"  Total:         {t_total:.3f}s", file=sys.stderr)
        print(f"  Chunks:        {chunk_count}", file=sys.stderr)
        print(f"  Embeddings:    {emb_status} (loaded: {emb_loaded}, storage: {numpy_info})", file=sys.stderr)
        print(f"  FTS backend:   {'sqlite' if index._rowid_to_idx else 'bm25'}", file=sys.stderr)


_DEFAULT_BENCHMARK_QUERIES = [
    "what was discussed last session",
    "how does authentication work",
    "debug error in production",
    "configuration settings",
    "performance optimization",
    "test coverage for module",
    "API endpoint changes",
    "migration plan",
]


def cmd_benchmark(args: argparse.Namespace) -> None:
    """Run search pipeline benchmarks and report timing statistics."""
    import time
    from synapt.recall.sharding import is_sharded

    index_dir = Path(args.index) if args.index else _resolve_index_dir(args)
    if (
        not (index_dir / "recall.db").exists()
        and not (index_dir / "chunks.jsonl").exists()
        and not is_sharded(index_dir)
    ):
        print(f"Error: no index found at {index_dir}", file=sys.stderr)
        sys.exit(1)

    iterations = args.iterations
    queries = args.queries.split(";") if args.queries else _DEFAULT_BENCHMARK_QUERIES
    json_output = args.json_output

    # Phase 1: Cold start (index load)
    t0 = time.perf_counter()
    index = TranscriptIndex.load(index_dir, use_embeddings=True)
    t_cold = (time.perf_counter() - t0) * 1000  # ms

    chunk_count = len(index.chunks)
    session_count = len(index.sessions)
    emb_status = index._embedding_status
    emb_matrix = getattr(index, "_emb_matrix", None)
    numpy_storage = emb_matrix is not None

    # Memory footprint estimate (rough: list container + ~1KB per chunk for strings)
    import sys as _sys
    mem_bytes = _sys.getsizeof(index.chunks)
    mem_bytes += chunk_count * 1024  # ~1KB average per chunk (strings, metadata)
    if emb_matrix is not None:
        mem_bytes += emb_matrix.nbytes
    all_emb = getattr(index, "_all_embeddings", {})
    if all_emb:
        mem_bytes += _sys.getsizeof(all_emb)
    mem_mb = mem_bytes / (1024 * 1024)

    # Phase 2: Query latencies
    query_results = []
    for q in queries:
        latencies = []
        for _ in range(iterations):
            # Clear query cache between iterations
            index._query_cache.clear()
            t_start = time.perf_counter()
            result = index.lookup(q, max_chunks=5, max_tokens=500)
            t_end = time.perf_counter()
            latencies.append((t_end - t_start) * 1000)  # ms

        latencies.sort()
        n = len(latencies)
        p50 = latencies[n // 2]
        p95 = latencies[int(n * 0.95)] if n >= 20 else latencies[-1]
        p99 = latencies[int(n * 0.99)] if n >= 100 else latencies[-1]
        mean = sum(latencies) / n
        has_results = bool(result)

        query_results.append({
            "query": q,
            "mean_ms": round(mean, 2),
            "p50_ms": round(p50, 2),
            "p95_ms": round(p95, 2),
            "p99_ms": round(p99, 2),
            "min_ms": round(latencies[0], 2),
            "max_ms": round(latencies[-1], 2),
            "has_results": has_results,
        })

    # Phase 3: Second load (warm filesystem cache)
    index2 = None
    t_w0 = time.perf_counter()
    index2 = TranscriptIndex.load(index_dir, use_embeddings=True)
    t_warm = (time.perf_counter() - t_w0) * 1000
    del index2

    # Output
    if json_output:
        output = {
            "cold_start_ms": round(t_cold, 2),
            "warm_start_ms": round(t_warm, 2),
            "queries": query_results,
            "index_info": {
                "chunk_count": chunk_count,
                "session_count": session_count,
                "embedding_status": emb_status,
                "numpy_storage": numpy_storage,
                "memory_mb": round(mem_mb, 2),
                "index_dir": str(index_dir),
            },
            "config": {
                "iterations": iterations,
                "query_count": len(queries),
            },
        }
        print(json.dumps(output, indent=2))
    else:
        print("Recall Search Benchmark")
        print("=" * 50)
        print(f"  Index:         {index_dir}")
        print(f"  Chunks:        {chunk_count}")
        print(f"  Sessions:      {session_count}")
        print(f"  Embeddings:    {emb_status} ({'numpy' if numpy_storage else 'dict'})")
        print(f"  Memory:        {mem_mb:.1f} MB")
        print()
        print(f"  Cold start:    {t_cold:.0f} ms")
        print(f"  Warm start:    {t_warm:.0f} ms")
        print()
        print(f"  Query Latencies ({iterations} iterations)")
        print(f"  {'Query':<35} {'p50':>7} {'p95':>7} {'mean':>7}")
        print(f"  {'-'*35} {'-'*7} {'-'*7} {'-'*7}")
        for qr in query_results:
            label = qr["query"][:33] + ".." if len(qr["query"]) > 35 else qr["query"]
            hit = "" if qr["has_results"] else " (no hits)"
            print(f"  {label:<35} {qr['p50_ms']:>6.1f}ms {qr['p95_ms']:>6.1f}ms {qr['mean_ms']:>6.1f}ms{hit}")
        print()

        # Summary
        all_means = [qr["mean_ms"] for qr in query_results]
        overall_p50 = sorted(all_means)[len(all_means) // 2]
        print(f"  Overall p50:   {overall_p50:.1f} ms")
        print(f"  Total queries: {len(queries) * iterations}")


def cmd_pack(args: argparse.Namespace) -> None:
    """Run one pack verb. A damaged idx line stops every verb; the person
    gets the sentence and a non-zero exit, never a traceback."""
    from synapt.recall import transcript_pack as tp

    try:
        _cmd_pack(args)
    except tp.PackIndexDamaged as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)


def _cmd_pack(args: argparse.Namespace) -> None:
    """Seal every CLOSED transcript session of the current project into a
    content-addressed pack + idx under the index. Loose bytes are never
    truncated or deleted -- a pack is an additional, verifiable receipt."""
    from synapt.recall import transcript_pack as tp
    from synapt.recall.core import project_transcript_dir

    index_dir = _resolve_index_dir(args)

    # push/fetch, like --verify, only ever touch index_dir and (for push) the
    # remote directory -- neither needs a project transcript directory, so
    # this must run before that resolution too.
    verb = getattr(args, "verb", None)
    if verb == "repair":
        _cmd_pack_repair(args, index_dir)
        return
    if verb in ("push", "fetch"):
        from synapt.recall import transcript_pack_origin as tpo

        remote = getattr(args, "remote", None)
        if not remote:
            print(f"Error: pack {verb} needs a remote directory argument", file=sys.stderr)
            sys.exit(2)
        remote_dir = Path(remote)
        if verb == "push":
            result = tpo.push_to_remote(index_dir, remote_dir)
            for sha in result.transferred:
                print(f"push {sha[:12]}")
            print(
                f"pushed {result.transferred_count} segment(s) to {remote_dir}; "
                f"{len(result.already_present)} already present"
            )
        else:
            try:
                result = tpo.fetch_from_remote(remote_dir, index_dir)
            except (tpo.RemoteSegmentCorrupt, tpo.RemoteNotFound) as exc:
                print(f"Error: {exc}", file=sys.stderr)
                sys.exit(1)
            for sha in result.transferred:
                print(f"fetch {sha[:12]}")
            print(
                f"fetched {result.transferred_count} segment(s) from {remote_dir}; "
                f"{len(result.already_present)} already present"
            )
        return

    # --verify only ever reads the existing pack + idx under index_dir; it
    # has no dependency on a project transcript directory, so the project-dir
    # resolution below (and its "no transcript directory" refusal) must not
    # run first -- a caller re-verifying an index from a cwd with no
    # transcripts of its own must not be refused before verification starts.
    if getattr(args, "verify", False):
        result = tp.verify_pack(index_dir)
        for session_id in result.ok:
            print(f"verify {session_id[:8]} OK")
        for session_id in result.sha_mismatch:
            print(f"verify {session_id[:8]} SHA_MISMATCH", file=sys.stderr)
        for session_id in result.length_mismatch:
            print(f"verify {session_id[:8]} LENGTH_MISMATCH", file=sys.stderr)
        for session_id in result.boundary_violation:
            print(f"verify {session_id[:8]} BOUNDARY_VIOLATION", file=sys.stderr)
        for session_id, why in result.unreadable:
            print(f"verify {session_id[:8]} UNREADABLE: {why}", file=sys.stderr)
        print(f"Verified {len(result.ok)} OK, {len(result.sha_mismatch) + len(result.length_mismatch) + len(result.boundary_violation) + len(result.unreadable)} failed.")
        if not result.all_ok:
            sys.exit(1)
        return

    project_dir = project_transcript_dir(Path.cwd())
    if project_dir is None or not project_dir.exists():
        print("Error: no transcript directory found for this project", file=sys.stderr)
        sys.exit(1)

    # The runtime that invoked this command names itself in its env (same
    # convention as cmd_startup): without it the seal cannot exclude the
    # live, still-growing transcript.
    current_session_id = (
        os.environ.get("CLAUDE_CODE_SESSION_ID")
        or os.environ.get("CODEX_THREAD_ID")
        or os.environ.get("SYNAPT_SESSION_ID")
        or None
    )

    result = tp.seal_closed_sessions(project_dir, index_dir, live_session_id=current_session_id)
    for receipt in result.receipts:
        print(tp.format_seal_receipt(receipt))
    if result.skipped_already_packed:
        print(f"skipped {len(result.skipped_already_packed)} already-packed session(s)")
    print(
        f"Sealed {result.sealed_count} session(s): "
        f"{result.total_raw_bytes:,} bytes -> {result.total_compressed_bytes:,} compressed."
    )
    failed = [r for r in result.receipts if not r.verified]
    if failed:
        for r in failed:
            print(f"seal {r.session_id[:8]} verify=FAILED", file=sys.stderr)
        sys.exit(1)


# the gunzip line repair prints is for sh; on Windows it names the file alone
_SH_LINE = os.name != "nt"


def _cmd_pack_repair(args: argparse.Namespace, index_dir: Path) -> None:
    """Say what a damaged pack idx needs; with --write, mend it. Exit 0 only
    when the idx has nothing left to mend."""
    import datetime

    from synapt.recall import transcript_pack as tp
    from synapt.recall.core import project_transcript_dir

    write = getattr(args, "write", False)
    remote = getattr(args, "remote", None)
    try:
        result = tp.repair_idx(
            index_dir,
            [project_transcript_dir(Path.cwd())],
            Path(remote) if remote else None,
            write=write,
            drop_damaged=getattr(args, "drop_damaged", False),
        )
    except (OSError, tp.PackRemoteUnreadable) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)

    if result.no_index:
        print(f"There is no pack index (the file is {result.no_index}); every packed session is without a row.")
    for number, line in result.damaged_lines:
        print(f"line {number}: damaged ({len(line)} bytes)")
    for row, where in result.remade:
        print(f"session {row['session_id']}: row lost, made again whole from {where}")
    for member in result.nameless:
        when = (
            datetime.datetime.fromtimestamp(member["mtime"], datetime.timezone.utc).strftime("%Y-%m-%d %H:%MZ")
            if member["mtime"] else "date unknown"
        )
        print(f"packed session with no name: sealed {when}, {member['raw_length']} bytes, sha256 {member['sha256']}")
        if getattr(args, "show_text", False):
            print(f"  first words: {member['head'][:120].decode('utf-8', 'replace')!r}")
    for begin, end in result.unaccounted:
        print(f"bytes {begin} to {end} of the pack hold a session that was cut short; they are left as they are")
    for row, loose, seg, looked, same_name in result.unreadable:
        said = (f"session {row['session_id']}: no whole session is at its row's place in the pack "
                f"(cut, past its end, or bytes that hash to another sha256), so it cannot be read from the pack; ")
        if loose:
            print(said + f"a whole copy is the loose transcript {loose}, which is read as it is")
        elif seg and not _SH_LINE:
            print(said + f"a whole copy is at {seg}, a gzip file of the session; no command to get it "
                  f"back is printed, as none has been run on Windows")
        elif seg and not tp._file_name_ok(row["session_id"]):
            print(said + f"a whole copy is at {seg}; its session name {row['session_id']!r} is not one a file "
                  f"can have, so no command to get it back is printed")
        elif seg:
            # a name in this folder that is not there yet; the subshell's
            # noclobber refuses if one appears before the line is run
            target = f"{row['session_id']}.jsonl"
            n = 1
            while os.path.lexists(target):
                n += 1
                target = f"{row['session_id']}.restored-{n}.jsonl"
            print(said + f"a whole copy is at {seg}; get it back with: "
                  f"(set -C; gunzip -c -- {shlex.quote(str(seg))} > {shlex.quote(target)})")
        else:
            where = ", ".join(str(d) for d in looked) or "no folder"
            there = (f"and none at the remote {remote}" if remote
                     else "no remote was named, and a remote may hold it")
            print(said + f"no loose transcript with its sha256 in {where}; {there}")
        for path, holds in (s for s in same_name if str(s[0]) != loose):
            if holds:
                print(f"  {path} has another sha256; its first {row['raw_length']} bytes hash to the row, "
                      f"so it holds the session")
            else:
                print(f"  {path} has another sha256 and its first {row['raw_length']} bytes do not hash to the row")

    def _unreadable_exit():
        # rc 1: a session the index names cannot be read, so the pack is not
        # whole, and a script reading rc 0 would take it for whole
        if result.unreadable:
            print(f"Not mended: {len(result.unreadable)} session(s) cannot be read from the pack; "
                  f"repair never writes the pack.", file=sys.stderr)
            sys.exit(1)

    from synapt.recall import journal

    bytes_cut = " and ".join(f"{begin} to {end}" for begin, end in result.unaccounted)
    if result.beside_unread and not result.drop_damaged:
        said = "Stopped: a damaged line may be the row of a session in those bytes, so nothing was changed"
        if journal._RENAME_OVER_OPEN:
            # the step as a line to copy, with what this call was given
            step = ["synapt", "recall", "pack", "repair", *([remote] if remote else []), "--drop-damaged",
                    "--write", *(["--index", args.index] if getattr(args, "index", None) else [])]
            said += (f". To drop the damaged line(s) all the same, with the pack index as it is set aside beside it "
                     f"first, run: {' '.join(shlex.quote(s) for s in step)}")
        else:
            said += "; --write cannot mend it on Windows yet."
        print(said, file=sys.stderr)
        if not result.nameless:
            sys.exit(1)

    if result.stopped:
        print(
            f"Stopped: {len(result.nameless)} packed session(s) have no name, so nothing was changed. "
            f"Put the transcript with that sha256 back in its folder, or name the remote that holds it: "
            f"synapt recall pack repair <remote>",
            file=sys.stderr,
        )
        if result.beside_unread and result.drop_damaged:
            print("The damaged line(s) beside bytes cut short are not what is left: --drop-damaged drops them "
                  "once every packed session has a name.", file=sys.stderr)
        sys.exit(1)
    if result.beside_unread and not result.written:
        # asked for by name: what the person gives up, said before
        print(f"--drop-damaged would drop {len(result.damaged_lines)} damaged line(s) although they may be the "
              f"rows of sessions in bytes {bytes_cut} of the pack, which would then have no row; the pack index "
              f"as it is would first be set aside beside it under a new name, never deleted.")
    if not result.to_mend:
        _unreadable_exit()
        print("Nothing to mend.")
        return
    if not write:
        then = ("run again with --write to do it." if journal._RENAME_OVER_OPEN
                else "--write cannot mend it on Windows yet; nothing was changed.")
        print(
            f"Would make {len(result.remade)} row(s) again and drop {len(result.damaged_lines)} damaged line(s); "
            f"{then}"
        )
        sys.exit(1)
    if result.set_aside:
        print(f"Set the pack index as it was aside at {result.set_aside}")
    print(f"Made {len(result.remade)} row(s) again and dropped {len(result.damaged_lines)} damaged line(s).")
    if result.beside_unread:
        # and after
        print(f"The {len(result.damaged_lines)} dropped line(s) may have been the rows of sessions in bytes "
              f"{bytes_cut} of the pack; the pack index as it was lies at {result.set_aside}")
    _unreadable_exit()


def resolve_model_states() -> list[tuple[str, str, str]]:
    """Resolve each configured model to (key, model_name, state).

    The stats display must agree with what the runtime actually
    resolves. State is "active", "not installed", or "unknown: Ollama did
    not answer in Ns". Probed cheaply (no model is loaded to answer a stats
    question):

    - embedding: the same resolution the search runtime uses
      (get_embedding_provider — sentence-transformers import or a reachable
      Ollama); None means the BM25-only line the runtime prints is true and
      the row must say so;
    - reranker: the sentence-transformers stack (reranker.py's CrossEncoder
      import);
    - summarization: its encoder-decoder chain (a converted ONNX model, or
      the transformers import, or a decoder-only fallback stack);
    - enrichment / consolidation: their decoder-only stacks (mlx-lm, or a
      reachable Ollama server).
    """
    cfg = _load_config_safe()
    provider = get_embedding_provider()
    ollama = _ollama_reachable()
    st = _stack_importable("sentence_transformers")
    mlx = _stack_importable("mlx_lm")
    transformers = _stack_importable("transformers")
    onnx_model = _onnx_model_available(cfg.get_model("summarization"))

    ollama_state = "active" if ollama is True else (
        f"unknown (Ollama did not answer in {_OLLAMA_PROBE_TIMEOUT:g}s)"
        if ollama is None else "not installed"
    )
    rows: list[tuple[str, str, str]] = []
    for key in ("embedding", "summarization", "enrichment", "consolidation", "reranker"):
        model = cfg.get_model(key)
        if key == "embedding":
            state = "active" if provider is not None else "not installed"
        elif key == "reranker":
            state = "active" if st else "not installed"
        elif key == "summarization":
            state = (
                "active"
                if (onnx_model or transformers or mlx or ollama is True)
                else ollama_state if ollama is None else "not installed"
            )
        else:  # decoder-only tasks: MLX -> Ollama (plugin backends not probed)
            state = (
                "active" if (mlx or ollama is True)
                else ollama_state if ollama is None
                else "not installed"
            )
        rows.append((key, model, state))
    return rows


_OLLAMA_PROBE_TIMEOUT = 2.0


def _ollama_reachable() -> bool | None:
    """Can an Ollama server actually serve? The runtime's own probe shape
    (OllamaEmbeddings.embed, keep_alive=0 — nothing stays resident), BOUNDED:
    a bare TCP connect would call a reachable-but-empty server usable, which
    is the overclaim this display exists to kill. Returns True (serves), None
    (did not answer inside the probe timeout — the display says "unknown"),
    or False (answered and refused — no usable model)."""
    import urllib.request
    from synapt.recall.embeddings import OllamaEmbeddings
    api_url = OllamaEmbeddings().api_url
    payload = json.dumps({
        "model": OllamaEmbeddings().model,
        "input": ["model-status probe"],
        "keep_alive": "0",
    }).encode("utf-8")
    req = urllib.request.Request(
        api_url, data=payload, headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(req, timeout=_OLLAMA_PROBE_TIMEOUT) as resp:
            json.loads(resp.read())
        return True
    except TimeoutError:
        # A server that ACCEPTS and never answers inside the bound raises a
        # bare TimeoutError from getresponse (urllib does not wrap it in
        # URLError): that is "unknown", not "not installed" — a cold Ollama
        # loading its embed model is exactly this case.
        return None
    except urllib.error.URLError as e:
        if isinstance(getattr(e, "reason", None), TimeoutError) or "timed out" in str(e).lower():
            return None
        return False
    except Exception:
        return False


def print_model_status(
    rows: list[tuple[str, str, str]], backend: str | None = None
) -> None:
    """Print the model table honestly: the header says Active
    Models only when at least one provider resolved; otherwise the section is
    Configured models and every row says it is not installed — agreeing with
    the "No embedding provider found" line the same run prints. A row whose
    Ollama probe timed out says unknown, never active. A configured backend
    override (not auto) is kept as its own row (R2 A5: kept from the old
    display)."""
    any_active = any(state == "active" for _, _, state in rows)
    print()
    print("Active Models" if any_active else "Configured models (none installed in this environment)")
    print("-" * 40)
    for key, model, state in rows:
        print(f"  {key:16s}  {model}  [{state}]")
    if backend and backend != "auto":
        print(f"  {'backend':16s}  {backend}")


def _load_config_safe():
    from synapt.recall.config import load_config
    return load_config()


def _stack_importable(module_name: str) -> bool:
    """Cheap provider-stack probe: importable in THIS process, no model load."""
    try:
        return importlib.util.find_spec(module_name) is not None
    except (ImportError, ValueError, ModuleNotFoundError):
        return False


def _onnx_model_available(model_name: str) -> bool:
    """Is a converted ONNX model present for this model? Disk check only."""
    try:
        from synapt._models.onnx_client import OnnxClient
        return OnnxClient.is_available(model_name)
    except Exception:
        return False


def _set_aside_part() -> None:
    """The part of ``recall hidden`` for facts a rewrite of the store set aside: ids and counts, never their words."""
    from synapt.recall.knowledge import set_aside_facts

    entries = set_aside_facts()
    offered = [e for e in entries if e["status"] == "active"]
    print("Set aside by a build, because a later fact took the id:")
    if not offered:
        print("  none to bring back.")
    for e in offered:
        made = e.get("created_at") if isinstance(e.get("created_at"), str) else ""
        made = f"  made {made[:10]}" if re.fullmatch(r"\d{4}-\d\d-\d\d", made[:10]) else ""
        print(f"  {e['new_id']}{made}  {len(e['text'])} chars  (its id {e['id']} now holds another fact)")
    if len(entries) > len(offered):
        print(f"  {len(entries) - len(offered)} more kept with the status they had (retracted, forgotten or replaced); "
              "not offered back.")
    if offered:
        print("  Read one: synapt recall hidden --show <id>. Bring one back: synapt recall hidden --restore <id>. "
              "Let one go: synapt recall hidden --drop <id>")
        print("  One of these can be an older version of a fact you changed, if it was changed before recall kept "
              "the date a fact was made. Read it with --show; if it is, drop it, or leave it.")


def _show_set_aside(new_id: str) -> bool:
    """--show for a fact a rewrite set aside: its words, dates and status; nothing changes. False when no entry has
    exactly that id."""
    from synapt.recall.knowledge import set_aside_facts

    entry = next((e for e in set_aside_facts() if e["new_id"] == new_id), None)
    if entry is None:
        return False
    dates = []
    for name, said in (("created_at", "made"), ("set_aside_at", "set aside")):
        value = entry.get(name)
        if isinstance(value, str) and re.fullmatch(r"\d{4}-\d\d-\d\d", value[:10]):
            dates.append(f"{said} {value[:10]}")
    _print_facts_on_any_terminal()
    print(f"{new_id}  status {entry['status']}  {'  '.join(dates) or 'no date kept'}  (its id was {entry['id']})")
    print(entry["text"])
    tags = [t for t in entry.get("tags") or () if isinstance(t, str)] if isinstance(entry.get("tags"), list) else []
    if tags:
        from synapt.recall.scrub import scrub_text

        print(f"tags: {', '.join(scrub_text(t) for t in tags)}")
    print("Nothing was changed: the fact is still set aside.")
    return True


def _restore_set_aside(new_id: str) -> bool:
    """--restore for a fact a rewrite set aside. False when no set-aside fact has that id; exits on a refusal."""
    from synapt.recall.knowledge import restore_set_aside

    done, entry = restore_set_aside(new_id)
    if done == "unknown":
        return False
    if done == "refused":
        print(f"Not brought back: {new_id} was set aside with the status {entry['status']}, not as an active fact. "
              f"Drop it with: synapt recall hidden --drop {new_id}", file=sys.stderr)
        sys.exit(5)
    if done == "taken":
        print(f"Not brought back: another fact now holds the id {new_id}. The set-aside fact is kept.", file=sys.stderr)
        sys.exit(5)
    _print_facts_on_any_terminal()
    if done == "already":
        print(f"Already back as {new_id}: {entry['text']}")
    else:
        print(f"Brought back {new_id}; search shows it again: {entry['text']}")
    return True


def cmd_hidden(args: argparse.Namespace) -> None:
    """List facts an older dedup hid although their words differ, facts a rewrite set aside, and facts put down by
    someone not recorded that consolidate leaves alone; or bring ONE back.

    Exit 0: listed, shown, or the fact is back, or dropped. 4: --show, --restore or --drop named an id that is in no
    part of the list. 5: --restore named a set-aside fact that was not active, or whose id another fact holds now.
    --drop removes the last saved copy of the fact; the session transcript it came from may still hold its words.
    """
    from synapt.recall.knowledge import drop_set_aside, hidden_by_merge, put_down_unrecorded, restore_hidden

    if args.show:
        if not _show_set_aside(args.show):
            print(f"Not in the list of facts set aside: {args.show}; give the whole id the list shows",
                  file=sys.stderr)
            sys.exit(4)
        return
    if args.drop:
        if not drop_set_aside(args.drop):
            print(f"Not in the list of facts set aside: {args.drop}; nothing was changed", file=sys.stderr)
            sys.exit(4)
        print(f"Dropped {args.drop}: the last saved copy of this fact is gone from this store. The session "
              "transcript it came from may still be in the store and hold its words.")
        return
    if args.restore and _restore_set_aside(args.restore):
        return
    if args.restore:
        if not restore_hidden(args.restore):
            print(f"Not in the list of hidden facts: {args.restore}", file=sys.stderr)
            sys.exit(4)
        print(f"Brought back {args.restore}; search shows it again.")
        return
    _set_aside_part()
    hidden = hidden_by_merge()
    put_down = put_down_unrecorded()
    _print_facts_on_any_terminal()
    if not hidden and not put_down:
        print("No facts hidden by a merge whose words differ, and none put down by someone not recorded.")
        return
    if hidden:
        print("Hidden by an older merge although the words differ:")
        for node, hider, standing in hidden:
            print(f"{node.id}  {node.content}")
            print(f"    hidden by {hider.id}  {hider.content}")
            if standing.id != hider.id:
                print(f"    which stands under {standing.id}  {standing.content}")
    if put_down:
        print("Put down, by whom is not recorded:")
        print("    consolidate will not write these back by itself, even when your notes say them again.")
        for node, replaced_by in put_down:
            print(f"{node.id}  {node.status}  {node.content}")
            if replaced_by is not None:
                print(f"    replaced by {replaced_by.id}  {replaced_by.content}")
    print(f"{len(hidden) + len(put_down)} fact(s). Bring one back: synapt recall hidden --restore <id>")


def cmd_redact(args: argparse.Namespace) -> None:
    """Remove one value from every row of a knowledge node, in the jsonl and the index.

    Exit 0: the value is gone from every place checked. 3: counts above 0 remain (printed, never
    the value), or --clean-file could not clean the index file. 4: the node id has no row. 5: the value
    is empty. 6: the value sits in a structural field (an id, status, date, category, session id);
    nothing was written. Counts only, never the value.
    """
    from synapt.recall import redact as _redact
    from synapt.recall.core import BEFORE_IMPORT_PREFIX
    from synapt.recall.sharded_db import ShardedRecallDB
    from synapt.recall.sharding import is_sharded, list_shards, live_store_path

    raw = sys.stdin.read() if args.value_file == "-" else Path(args.value_file).read_text(encoding="utf-8")
    value = raw[:-1] if raw.endswith("\n") else raw
    index_dir = _resolve_index_dir(args)
    jsonl = index_dir.parent / "knowledge.jsonl"   # <root>/.synapt/recall/{index,knowledge.jsonl}
    db = live_store_path(index_dir)
    try:
        res = _redact.redact_node_value(args.id, value, jsonl, db)
    except _redact.EmptyValue:
        print("redact: the value is empty; nothing was read or written", file=sys.stderr)
        sys.exit(5)
    except _redact.StructuralValue as exc:
        print(f"redact: the value sits in a structural field ({exc}); nothing was written, not even a backup", file=sys.stderr)
        sys.exit(6)
    except _redact.NodeNotFound:
        print(f"redact: no row for node {args.id} in {jsonl}; nothing was written", file=sys.stderr)
        sys.exit(4)
    except sqlite3.OperationalError:
        print("redact: NOT DONE: another program is using the index, or it could not be written. knowledge.jsonl may "
              "already be rewritten, the index is not. Stop your agents and run this again", file=sys.stderr)
        sys.exit(3)
    print(
        f"redact: rewrote {res.rows_rewritten} row(s) of {args.id}; left in knowledge.jsonl: {res.jsonl_left}, "
        f"in the index tables: {res.db_left}, in knowledge_fts: {res.fts_left}, in the masked backup "
        f"({res.backup_dir}): {res.backup_left}"
    )
    if res.set_aside_file is not None:
        print(f"redact: left in the facts a build set aside ({res.set_aside_file}): {res.set_aside_left}")
    for old, new in res.set_aside_renamed:
        print(f"redact: the set-aside fact {old} is now {new}; use that id with 'synapt recall hidden'")
    print(
        f"redact: NOT touched by this command: transcript chunks still holding the value: {res.chunks_left} "
        "(-1 = not measured); other stores and their backups were not opened."
    )
    print("redact: also not touched: journals, saved transcripts, channel messages, compaction summaries and reminders. "
          "If the value is in a journal or a transcript, a later build can bring it back into the index.")
    if db.exists():
        print(
            "redact: also not touched: access.db, which keeps what you searched for. If you searched for this value, "
            "it is still there."
        )
        if is_sharded(index_dir):
            whole = index_dir / "recall.db"
            # The same question an open asks: with no shard at all, recall reads the transcripts from recall.db.
            has_shards = bool(list_shards(ShardedRecallDB._data_shard_dir(index_dir)))
            if has_shards:
                print("redact: this store keeps its transcripts in other files (shards), which were not opened; "
                      "the transcript count above does not cover them.")
            if whole.exists() and not has_shards:
                print(f"redact: also not touched: {whole}. It can still hold the value. Do NOT delete it: this store has "
                      "no other transcript files, and recall still reads your transcripts from it. The transcript count "
                      "above does not cover it.")
            elif whole.exists():
                print(f"redact: also not touched: {whole}, the index file from before this store was split. It can still "
                      "hold the value. Delete it, and any file beside it whose name begins with recall.db, when you no "
                      "longer need it.")
    for kept in sorted(p for p in index_dir.glob(".split_tmp_*") if p.is_dir()):
        print(f"redact: also not touched: {kept}, left by a split that was stopped. It can still hold the value. Delete "
              "it when no split is running.")
    store = index_dir.parent
    for kept in sorted(p for p in (*store.parent.glob(BEFORE_IMPORT_PREFIX + "*"), *store.glob("index.*")) if p.is_dir()):
        print(f"redact: also not touched: {kept}, kept from an import. It can still hold the value. Delete it when you "
              "no longer need it.")
    for kept in sorted(p for p in index_dir.glob("*.corrupt-*") if p.is_file()):
        print(f"redact: also not touched: {kept}, set aside by an earlier load as damaged. It can still hold the value, "
              "and facts that are nowhere else. Delete it when you no longer need them.")
    for kept in sorted(p for p in store.glob("reminders.json.damaged-*") if p.is_file()):
        print(f"redact: also not touched: {kept}, a reminders file that could not be read, kept as it was. It can "
              "still hold the value. Delete it when you no longer need it.")
    file_clean = True
    if db.exists() and not args.clean_file:
        print("redact: old bytes of the value can still be in the index file. To clear them, stop your agents and "
              "run the same command with --clean-file.")
    elif db.exists():
        file_clean = _clean_store_file(db, value)
    if not res.clean:
        print("redact: the value is still held (counts above); other rows or copies carry it", file=sys.stderr)
    if not (res.clean and file_clean):
        sys.exit(3)


def _clean_store_file(db: Path, value: str) -> bool:
    """The --clean-file step of ``recall redact``: rewrite the index file and say what is left. True = clean."""
    from synapt.recall import redact as _redact

    print(f"redact: rewriting {db}; on a large store this can take minutes, and other programs wait for it", flush=True)
    done = _redact.clean_store_file(db, value)
    for table, count in done.rows_left.items():
        print(f"redact: {table}: {count} row(s) still hold the value; this command does not change them", file=sys.stderr)
    if done.reason:
        print(f"redact: index file NOT CLEAN: {done.reason}. What was redacted above stays redacted", file=sys.stderr)
    elif not done.clean:
        print(f"redact: index file NOT CLEAN: the value is in {done.bytes_left} place(s) of it", file=sys.stderr)
    else:
        print("redact: index file rewritten; no copy of the value was found in it. Old copies in the free space of "
              "the disk are not reached.")
    if not done.reason and done.word_left:
        print(f"redact: the longest word of the value is in {done.word_left} place(s) of the file; other text may use it too")
    return done.clean


def cmd_stats(args: argparse.Namespace) -> None:
    """Show index statistics."""
    from synapt.recall.sharding import is_sharded

    index_dir = _resolve_index_dir(args)
    stop = None
    with contextlib.suppress(Exception):  # the line is told where it can be; the stats stand without it
        stop = capture_stop()
    if (
        not (index_dir / "recall.db").exists()
        and not (index_dir / "manifest.json").exists()
        and not is_sharded(index_dir)
    ):
        print(f"Error: no index found at {index_dir}", file=sys.stderr)
        if stop is not None:
            print(stop.line(), file=sys.stderr)
        sys.exit(1)

    from synapt.recall.sharded_db import open_for_stats

    db, stats = open_for_stats(index_dir)
    if db is None:
        index = TranscriptIndex.load(index_dir, use_embeddings=False)
        db, stats = index._db, index.stats()

    # Load manifest from DB or legacy file
    manifest: dict = {}
    try:
        if db:
            manifest = db.load_manifest()
        elif (index_dir / "manifest.json").exists():
            with open(index_dir / "manifest.json", encoding="utf-8") as f:
                manifest = json.load(f)
    except Exception:
        pass

    print("Transcript Index Stats")
    print("=" * 40)
    print(f"  Project:          {Path.cwd()}")
    print(f"  Index:            {index_dir}")
    if stop is not None:
        print(f"  {stop.line()}")
    print(f"  Chunks:           {stats.get('chunk_count', 0)}")
    print(f"  Sessions:         {stats.get('session_count', 0)}")
    print(f"  Avg chunks/sess:  {stats.get('avg_chunks_per_session', 0):.1f}")
    if stats.get("date_range"):
        dr = stats["date_range"]
        print(f"  Date range:       {dr['earliest'][:10]} -> {dr['latest'][:10]}")
    print(f"  Unique tools:     {stats.get('total_tools_used', 0)}")
    print(f"  Unique files:     {stats.get('total_files_touched', 0)}")
    print(f"  Built:            {manifest.get('build_timestamp', 'unknown')[:19]}")

    total_size = sum(fp.stat().st_size for fp in index_dir.iterdir() if fp.is_file())
    print(f"  Index size:       {format_size(total_size)}")

    # Show archive stats
    archive_dir = project_archive_dir()
    if archive_dir.exists():
        archive_files = list(archive_dir.glob("*.jsonl"))
        archive_size = sum(f.stat().st_size for f in archive_files)
        print(f"  Archived:         {len(archive_files)} transcripts ({format_size(archive_size)})")

    source_files = manifest.get("source_files", [])
    if source_files:
        total_source = sum(sf.get("size", 0) for sf in source_files)
        print(f"  Source files:     {len(source_files)} ({format_size(total_source)})")

    # Cluster stats
    if db:
        n_clusters = db.cluster_count()
        if n_clusters > 0:
            print(f"  Clusters:         {n_clusters}")
        db.close()

    # The store files are those beside the index read: an index of another shape names no store, so nothing is said.
    from synapt.recall.store_damage import said_for_index

    for line in said_for_index(index_dir):
        print(f"  {line}")

    # Model configuration — resolved, not wished-for: a model is
    # listed active only when its provider resolves in this process; the
    # display agrees with the "No embedding provider found" line the same
    # run prints.
    try:
        cfg = _load_config_safe()
        print_model_status(resolve_model_states(), backend=cfg.backend)
    except Exception as e:
        logger.debug("Failed to resolve model status: %s", error_reason(e, ": "))


def cmd_sessions(args: argparse.Namespace) -> None:
    """List recent sessions with date, turn count, and first message."""
    from synapt.recall.sharding import is_sharded

    _read_date_bounds(args)
    index_dir = _resolve_index_dir(args)
    if (
        not (index_dir / "recall.db").exists()
        and not (index_dir / "chunks.jsonl").exists()
        and not is_sharded(index_dir)
    ):
        print(f"Error: no index found at {index_dir}", file=sys.stderr)
        print("Run 'synapt recall build' or 'synapt recall setup' first.", file=sys.stderr)
        sys.exit(1)

    from synapt.recall.resume import load_resume_index

    index = load_resume_index(index_dir)
    try:
        sessions = index.list_sessions(
            max_sessions=args.max_sessions,
            after=args.after,
            before=args.before,
        )
    finally:
        db = getattr(index, "_db", None)
        if db is not None:
            db.close()

    if not sessions:
        print("No sessions found.")
        return

    print(f"Recent sessions ({len(sessions)}):")
    for s in sessions:
        print(
            f"  {s['date']}  {s['session_id'][:8]}  "
            f"{s['turn_count']} turns  {s['files_count']} files  "
            f"[{s['source_root']}]  \"{s['first_message']}\""
        )


def cmd_resume(args: argparse.Namespace) -> None:
    """Print the tail of a session so a fresh session can pick up where it stopped.

    Four outcomes are kept distinguishable because they have different fixes:
    index and source disagree on which workspace they belong to (exit 1 —
    fix the environment or pass --index), no index at all (exit 1 — build
    one), an index with no sessions (exit 0 — nothing to resume), and a
    session id that does not resolve (exit 1 — the request was wrong).
    Collapsing them would send the reader down the wrong path.
    """
    from synapt.recall.journal import _journal_path
    from synapt.recall.resume import (
        ResumeError,
        build_resume_view,
        caller_transcripts,
        format_resume,
        load_resume_index,
    )
    from synapt.recall.sharding import is_sharded

    index_dir = _resolve_index_dir(args)
    project = getattr(args, "project", None) or working_folder()
    _refuse_if_index_disagrees_with_source(args, index_dir, project)

    if (
        not (index_dir / "recall.db").exists()
        and not (index_dir / "chunks.jsonl").exists()
        and not is_sharded(index_dir)
    ):
        print(f"Error: no index found at {index_dir}", file=sys.stderr)
        print("Run 'synapt recall build' or 'synapt init' first.", file=sys.stderr)
        # The gap reads live transcripts, not the index, so it still answers here.
        _print_transcript_gap(args, project)
        sys.exit(1)

    # recall#1125: every caller of _session_cwd (this function's own loop
    # below, plus every list_codex_transcripts caller reached through the
    # freshness check and the cold-path archive) shares one process-wide
    # cache keyed off this index_dir, so a resume that opens a Codex rollout
    # file once does not reopen it on the next call as long as it is
    # unchanged.
    _configure_codex_cwd_cache(index_dir)

    caller_sources = caller_transcripts(project)

    # Cold no-caller refresh (durable-checkpoint follow-on): on a cold cross-runtime
    # launch there is no caller transcript, so the caller-tail refresh has
    # nothing to act on and the shared index may be months stale. When there is
    # no caller AND the index is stale, try a NON-BLOCKING incremental refresh of
    # the newest source before loading, and label what it refreshed. It never
    # WAITS ON A HELD BUILD LOCK: a held lock or any refresh error degrades to the
    # stale render plus the durable-checkpoint block. A free-lock build
    # runs synchronously and delays the render by its own (no-embeddings) duration.
    refresh_label = None
    background_catchup_label = None
    cold_freshness = None  # source-aware verdict carried into _attach_freshness
    if not caller_sources:
        from synapt.recall.freshness import check_index_freshness

        # The cold trigger must be SOURCE-AWARE. The cheap archive-vs-index check
        # cannot see a live source appended to but never re-archived (deep says
        # stale, cheap says fresh), so the cheap trigger left the pristine cold
        # case rendering an old tail with NO stale banner — the "honest stale
        # index plus durable block" fallback was not honest, it was silent.
        # Go DEEP, and scope the live enumeration to cwd (the SOURCE) against the
        # store's archive so a spawned desk sees its own fresher source. This
        # costs one archive+sources scan on every cold no-caller resume (~1.2 s
        # on the store it was measured against; the module docstring carries the
        # size caveat).
        try:
            cold_freshness = check_index_freshness(
                project, index_dir=index_dir, deep=True, source_dir=project
            )
        except Exception:
            cold_freshness = None
        if cold_freshness is not None and cold_freshness.stale:
            outcome = cold_no_caller_refresh(project, index_dir)
            if outcome.refreshed:
                refresh_label = (
                    f"source {outcome.source}, index "
                    f"{outcome.cursor_before or '(unrecorded)'} → {outcome.cursor_after}"
                )
            elif outcome.reason == "queued_background":
                # R3.1: a bare resume never blocks on the incremental rebuild
                # anymore (recall#435 -- 14 minutes of foreground wall on the
                # real 167,762-chunk store). Say honestly that THIS render is
                # still the pre-catchup index, and how far behind it is, so a
                # stale answer is a labeled one, not a silent one.
                stale_count = len(cold_freshness.new_files) + len(cold_freshness.changed_files)
                background_catchup_label = (
                    f"{stale_count} source file(s) behind "
                    f"(source {outcome.source}) -- incremental rebuild queued in the "
                    "background, not waited on; this render is the pre-catchup index"
                )
            # Carry the verdict so the later cheap _attach_freshness cannot erase a
            # known-stale state. After a build ran (refreshed / up_to_date)
            # RECOMPUTE the source-aware verdict against the same source/store so
            # the render reflects the post-build state; on a no-build leg
            # (lock_held / error / custom_store) KEEP the known-stale verdict, or
            # the cheap attach would report the un-refreshed index as fresh —
            # exactly the missing-STALE-banner defect this fixes.
            if outcome.reason in ("refreshed", "up_to_date"):
                try:
                    cold_freshness = check_index_freshness(
                        project, index_dir=index_dir, deep=True, source_dir=project
                    )
                except Exception:
                    # Keep the pre-build stale verdict: a stale banner over a
                    # freshened index is safe; a missing banner over a stale one is
                    # the defect this change fixes.
                    pass

    index = load_resume_index(index_dir)

    try:
        try:
            view = build_resume_view(
                index,
                session_id=getattr(args, "session", None),
                limit=getattr(args, "turns", None) or 10,
                journal_path=_journal_path(),
                caller_sources=caller_sources,
                agent_id=os.environ.get("SYNAPT_AGENT_ID"),
            )
        except ResumeError as exc:
            # An empty index is an honest empty state, not a failure to act on.
            if not index._session_order:
                print("No sessions indexed yet. Nothing to resume.")
                return
            print(f"Error: {exc}", file=sys.stderr)
            sys.exit(1)
    finally:
        db = getattr(index, "_db", None)
        if db is not None:
            db.close()

    # Freshness is attached AFTER the view is built, so build_resume_view keeps
    # its no-implicit-I/O contract and the check can never change what is shown
    # -- only what the reader is told about it.
    #
    # The deep leg runs on the SUSPICIOUS COMBINATION: the cheap leg says fresh
    # and the view is empty. That is exactly when the deep leg's cost (~1.2 s on
    # the store it was measured against) is worth spending,
    # because it is the moment an "empty" verdict either becomes load-bearing
    # or turns out to be an un-archived session. Everywhere else the cheap leg
    # (~24 ms there) answers, and a stale verdict needs no second opinion.
    view = _attach_freshness(view, args, precomputed=cold_freshness)
    view = _attach_unclean_end(view, args)

    # On a cold/stale resume the tail-bound journal path can miss the freshest
    # durable entry (bound to a session the stale index never saw). Surface the
    # newest journal above the tail when the index is stale or no caller session
    # resolved. Read-only; gated so a fresh index with a caller shows nothing.
    from synapt.recall.resume import attach_durable_checkpoint

    view = attach_durable_checkpoint(view, _journal_path())
    view.refresh_label = refresh_label
    view.background_catchup_label = background_catchup_label

    # The MCP recall_resume tool wraps its output with the
    # query-time freshness line (server.py:_query_freshness_line /
    # _with_query_freshness); this CLI command never did, so a CLI caller
    # saw only the older archive-staleness warning above and no signal at
    # all about whether THIS session's own tail is fresh. Reuse the same
    # helpers server.py already built and tested rather than duplicating
    # the logic -- refresh-current-session exceptions render as an
    # ERROR-state line; _with_query_freshness appends that line.
    from synapt.recall.server import _query_freshness_line, _with_provenance, _with_query_freshness

    freshness_line = _query_freshness_line(index_dir)
    # Provenance: appended the same way the
    # freshness line is -- a version number alone does not pin which code
    # answered this resume; a repointed editable install can keep reporting
    # the same declared version while the linked worktree underneath it
    # changes out from under every running process.
    # What changed since the previous session goes first, above the tail.
    from synapt.recall.resume import what_changed_block

    print(what_changed_block(caller_sources, index_dir, getattr(args, "project", None),
                             os.environ.get("SYNAPT_AGENT_ID")))
    print()
    print(_with_provenance(_with_query_freshness(format_resume(view), freshness_line)))
    _print_transcript_gap(args, project)
    from synapt.recall.build_deferrals import deferral_notice
    notice = _deferral_notice_for_index(
        index_dir, own_store=not getattr(args, "index", None) and not getattr(args, "out", None))
    if notice:
        print(notice)


def _gap_since(args) -> tuple[float, str]:
    """The gap's start: --since, else the newest authored journal, else -6h."""
    import time as _time

    from synapt.recall.journal import _journal_path
    from synapt.recall.resume import GAP_DEFAULT_HOURS, _timestamp_epoch, authored_journals

    raw = getattr(args, "since", None)
    if raw:
        match = re.fullmatch(r"-?(\d+)h", raw.strip())
        if match:
            return _time.time() - int(match.group(1)) * 3600, f"--since {raw}"
        epoch = _timestamp_epoch(raw.strip())
        if not epoch:
            raise ValueError(f"--since must be an ISO time or Nh, got {raw!r}")
        return epoch, f"--since {raw}"
    journals = authored_journals(_journal_path(getattr(args, "project", None)))
    if journals:
        newest = max(journals, key=lambda e: _timestamp_epoch(e.timestamp))
        epoch = _timestamp_epoch(newest.timestamp)
        if epoch:
            return epoch, "the newest authored journal"
    return _time.time() - GAP_DEFAULT_HOURS * 3600, f"no authored journal, so the last {GAP_DEFAULT_HOURS}h"


def _print_transcript_gap(args, project) -> None:
    """Print what was typed to this desk in the sessions before the live one.

    Never raises past a one-line note: the gap is the wake's backstop when the
    index is stale, so its own failure must be visible and must not take the
    rest of the resume with it.
    """
    from synapt.recall.resume import (
        GAP_HIDE_ENV,
        caller_transcripts,
        format_transcript_gap,
        gap_hide_pattern,
        gather_transcript_gap,
    )

    try:
        since, source = _gap_since(args)
        gap = gather_transcript_gap(
            caller_transcripts(Path(project)),
            since=since,
            since_source=source,
            hide=gap_hide_pattern(os.environ.get(GAP_HIDE_ENV)),
            live_session_id=(getattr(args, "live_session", None)
                             or os.environ.get("CLAUDE_CODE_SESSION_ID") or None),
        )
    except Exception as exc:  # noqa: BLE001 - reported, never swallowed
        print(f"TRANSCRIPT GAP: not read ({type(exc).__name__}: {sqlite_error_text(exc)})")
        return
    print()
    print(format_transcript_gap(gap))


def _attach_unclean_end(view, args):
    """Judge the SELECTED session, not the newest transcript: the process
    running `synapt resume` is usually itself the newest transcript.
    Never raises; None means NOT CHECKED."""
    try:
        from synapt.recall.journal import _journal_path
        from synapt.recall.resume import (
            authored_journals,
            caller_transcripts,
            detect_unclean_end,
        )
        from synapt.checkpoint import read_checkpoint

        project = getattr(args, "project", None) or Path.cwd()
        sources = [
            item for item in caller_transcripts(project)
            if item.session_id == view.session_id
        ]
        view.unclean_end = detect_unclean_end(
            sources,
            checkpoint=read_checkpoint(Path(project)),
            # Ambient journal store when the caller did not pass a deliberate
            # project (the wake case): resolve the session-consistent store via
            # the env override rather than cwd. An explicit args.project stays the
            # deliberate export/import target. (dual-use wake fix)
            authored_journals=authored_journals(
                _journal_path(getattr(args, "project", None))
            ),
        )
    except Exception:
        pass
    return view


def _attach_freshness(view, args, *, precomputed=None):
    """Return *view* with an index-freshness verdict attached.

    Never raises: a failure to compute freshness must not break the command it
    annotates. On failure the verdict stays ``None``, which the renderer treats
    as NOT CHECKED rather than as fresh.

    ``precomputed`` is a verdict the caller already computed for THIS render — the
    cold no-caller path computes a source-aware (deep) verdict at its trigger and,
    on a no-build leg, that verdict is the only record that the index is stale.
    When it is given it is attached verbatim and no scan runs here, so the later
    cheap check cannot silently reclassify a known-stale index as fresh, and the
    deep scan is not paid twice.
    """
    import dataclasses

    from synapt.recall.freshness import check_index_freshness

    if precomputed is not None:
        return dataclasses.replace(view, freshness=precomputed)

    # Bind to the index the RENDER loaded, not to a separately-resolved
    # project. `resume` has no --project, so resolving one here meant freshness
    # answered about the cwd's store while the view came from --index: a real
    # stale index could be reported as fine.
    index_dir = _resolve_index_dir(args)
    project = getattr(args, "project", None)
    try:
        result = check_index_freshness(project, index_dir=index_dir)
        if not result.stale and not view.turns:
            result = check_index_freshness(project, index_dir=index_dir, deep=True)
    except Exception:
        return view
    return dataclasses.replace(view, freshness=result)


def _say_what_waits(budget: CopyBudget) -> None:
    if budget.waiting:
        print(f"synapt: {budget.words()}", file=sys.stderr)


def cmd_rebuild(args: argparse.Namespace) -> None:
    """Incremental rebuild triggered by hooks. Auto-discovers current project."""
    project = working_folder()

    if not project_transcript_dirs(project):
        return

    _configure_codex_cwd_cache(project_index_dir(project))

    final_index = _archive_and_build(
        project,
        use_embeddings=False,
        incremental=True,
        copy_budget=(budget := CopyBudget()),
    )

    if final_index:
        stats = final_index.stats()
        print(f"synapt: rebuilt index ({stats['chunk_count']} chunks)", file=sys.stderr)
    _say_what_waits(budget)

    # Optional sync after rebuild
    if getattr(args, "sync", False):
        _sync_after_rebuild(project)

    # Optional enrichment of auto-stubs
    enrich_n = getattr(args, "enrich", 0)
    if enrich_n and final_index:
        try:
            from synapt.recall.enrich import enrich_all, _MLX_AVAILABLE
            if _MLX_AVAILABLE:
                count = enrich_all(
                    project_dir=project,
                    max_entries=enrich_n,
                )
                if count:
                    print(f"  Enriched {count} journal stub(s)", file=sys.stderr)
        except Exception:
            pass  # Enrichment is best-effort; don't break the hook


def cmd_rescrub(args: argparse.Namespace) -> None:
    """Re-scrub archived transcripts with updated secret patterns.

    Runs scrub_again() on all archived transcript files in-place, then
    does a full (non-incremental) rebuild so the index reflects the
    cleaned transcripts. Use after updating scrub patterns to retroactively
    remove secrets that slipped through earlier builds.
    """
    from synapt.recall.transcript_copy import scrub_again

    project = working_folder()
    archive_dirs = list(all_worktree_archive_dirs(project))
    archive_dir = project_archive_dir(project)
    if archive_dir.exists() and archive_dir.resolve() not in {p.resolve() for p in archive_dirs}:
        archive_dirs.append(archive_dir)

    if not archive_dirs:
        print("No archived transcripts found.", file=sys.stderr)
        sys.exit(1)

    total = 0
    for ad in archive_dirs:
        for jsonl_file in sorted(ad.glob("*.jsonl")):
            scrub_again(jsonl_file)  # in-place
            total += 1
    print(f"[rescrub] Scrubbed {total} archived transcript(s)")

    if not args.no_rebuild:
        _configure_codex_cwd_cache(project_index_dir(project))
        print("[rescrub] Rebuilding index from scrubbed transcripts ...")
        use_emb = not getattr(args, "no_embeddings", False)
        phases: list[str] = []
        try:
            final_index = _archive_and_build(
                project,
                use_embeddings=use_emb,
                incremental=False,  # Full rebuild — must re-index everything
                progress=phases.append,
                rescrub=True,
            )
        except CorruptRecallDBError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            sys.exit(2)
        if final_index:
            stats = final_index.stats()
            print(f"[rescrub] Done! {stats['chunk_count']} chunks, {stats['session_count']} sessions")
        elif phases and phases[-1] in BUILD_NOT_FINISHED:
            words = BUILD_NOT_FINISHED[phases[-1]]
            if phases[-1] in ("stopped_before_save", "lock_timeout") and _has_saved_chunks(project_index_dir(project)):
                # An ordinary build keeps the text the index already holds for a turn, so it is no way out here.
                when = "the other build has ended" if phases[-1] == "lock_timeout" else "more memory is free"
                words = (
                    "The archived files are scrubbed, but the index still holds the old text. Run `synapt recall "
                    f"rescrub` again when {when}; `synapt recall build` keeps the old text."
                )
            print(f"[rescrub] Warning: the rebuild did not finish. {words}", file=sys.stderr)
        else:
            print("[rescrub] Warning: rebuild produced no chunks", file=sys.stderr)
    else:
        print("[rescrub] Skipping rebuild (--no-rebuild). The index still holds the old text until you run "
              "'synapt recall rescrub' without this flag; 'synapt recall build' keeps it.")


def _sync_after_rebuild(project: Path) -> None:
    """Push new transcripts to HF if sync is configured and debounce allows."""
    from synapt.recall.archive import SyncRefused, load_sync_config, require_agreed_upload, should_sync, upload_to_hf

    config = load_sync_config(project)
    sync = config.get("sync", {})
    if sync.get("provider") == "hf" and sync.get("auto_sync") and sync.get("repo_id"):
        extra = sync.get("extra_files", [])
        try:
            require_agreed_upload(project, sync["repo_id"])
            if not should_sync(project):
                return
            uploaded = upload_to_hf(project, sync["repo_id"], extra_files=extra)
        except SyncRefused as exc:
            print(f"synapt: sync refused. {exc}", file=sys.stderr)
            return
        if uploaded:
            print(f"synapt: synced {uploaded} file(s) to HF", file=sys.stderr)


def cmd_archive(args: argparse.Namespace) -> None:
    """Archive transcripts locally without indexing."""
    from synapt.recall.archive import archive_transcripts

    project = Path.cwd().resolve()
    transcript_all = project_transcript_dirs(project)
    if not transcript_all:
        return  # New project, no transcripts yet — not an error

    total_copied: list[str] = []
    for transcript_dir in transcript_all:
        # None, not the cwd: an explicit root suppresses SYNAPT_RECALL_ROOT, and pack and every other verb
        # resolve the archive through it.
        copied = archive_transcripts(None, transcript_dir)
        if copied:
            total_copied.extend(copied)
            print(f"Archived {len(copied)} transcript(s) from {transcript_dir}", file=sys.stderr)
    if not total_copied:
        print("All transcripts already archived.", file=sys.stderr)


def _refuse_store_elsewhere(what: str, exc: "StoreElsewhere", words: list[str]) -> None:
    """Say why --path was refused and the two commands that work, each as it is to be typed; exit 1."""
    prog = _entered_prog()
    line = " ".join(shlex.quote(w) for w in words)
    print(f"{what} failed: {exc}", file=sys.stderr)
    print(f"  For the store recall uses there:  {prog} {line} --path {shlex.quote(str(exc.used_root))}",
          file=sys.stderr)
    print(f"  For that folder's own store:      SYNAPT_RECALL_ROOT={shlex.quote(str(exc.root))} {prog} {line}",
          file=sys.stderr)
    sys.exit(1)


def cmd_export(args: argparse.Namespace) -> None:
    """Export portable recall state to a .synapt-archive file."""
    from synapt.recall.archive import StoreElsewhere, export_recall_archive

    # Do NOT default to Path.cwd() here: an explicit root suppresses the
    # SYNAPT_RECALL_ROOT / GRIPSPACE_ROOT overrides inside project_data_dir.
    # None means "resolve like every other recall verb".
    project = Path(args.path).expanduser().resolve() if getattr(args, "path", None) else None
    try:
        output_path, manifest = export_recall_archive(
            project,
            Path(args.output).expanduser() if args.output else None,
            exclude_transcripts=args.exclude_transcripts,
            exclude_channels=args.exclude_channels,
        )
    except StoreElsewhere as exc:
        words = ["export"] + ([args.output] if args.output else [])
        words += [flag for flag, on in (("--exclude-transcripts", args.exclude_transcripts),
                                         ("--exclude-channels", args.exclude_channels)) if on]
        _refuse_store_elsewhere("Export", exc, words)
    except Exception as exc:
        print(f"Export failed: {sqlite_error_text(exc)}", file=sys.stderr)
        sys.exit(1)

    # Name the resolved store (recall#963 reporting contract): a bare count is
    # exactly the report shape that let a wrong-store export hide.
    print(f"Exported recall archive to {output_path}")
    print(f"  store={manifest.get('data_dir', '?')}")
    print(
        f"  chunks={manifest.get('chunk_count', 0)} "
        f"knowledge={manifest.get('knowledge_count', 0)} "
        f"worktrees={manifest.get('worktree_count', 0)}"
    )


def cmd_import(args: argparse.Namespace) -> None:
    """Import portable recall state from a .synapt-archive file."""
    from synapt.recall.archive import StoreElsewhere, import_notes, import_recall_archive

    # Same rule as export: None resolves via SYNAPT_RECALL_ROOT / GRIPSPACE_ROOT
    # + inference.
    project = Path(args.path).expanduser().resolve() if getattr(args, "path", None) else None
    mode = "merge" if args.merge else "replace" if args.replace else None
    try:
        summary = import_recall_archive(
            project,
            Path(args.archive),
            mode=mode,
        )
    except StoreElsewhere as exc:
        _refuse_store_elsewhere("Import", exc, ["import", args.archive] + ([f"--{mode}"] if mode else []))
    except Exception as exc:
        print(f"Import failed: {sqlite_error_text(exc)}", file=sys.stderr)
        sys.exit(1)

    print(f"Imported recall archive from {Path(args.archive).expanduser().resolve()}")
    print(
        f"  mode={summary.get('mode')} "
        f"chunks={summary.get('chunk_count', 0)} "
        f"knowledge={summary.get('knowledge_count', 0)} "
        f"store={summary.get('data_dir', '?')}"
    )
    for line in import_notes(summary):
        print(f"  {line}")
    from synapt.recall.consolidate import entries_waiting, waiting_line

    waiting = waiting_line(entries_waiting(project))
    if waiting:
        print(f"  {waiting}")


def _find_live_transcript(project: Path, session_id: str) -> Path | None:
    """The live transcript ``<session_id>.jsonl`` under the first Claude Code root
    that holds it ($CLAUDE_CONFIG_DIR first, then ~/.claude), or None."""
    from synapt.recall.core import project_transcript_dirs_any_root

    for transcript_dir in project_transcript_dirs_any_root(project):
        target = transcript_dir / f"{session_id}.jsonl"
        if target.exists():
            return target
    return None


def _newest_live_transcript(project: Path) -> Path | None:
    """The most recently modified live transcript of ``project`` across every
    Claude Code root, or None."""
    from synapt.recall.core import project_transcript_dirs_any_root

    files = [f for d in project_transcript_dirs_any_root(project) for f in d.glob("*.jsonl")]
    return max(files, key=lambda f: f.stat().st_mtime) if files else None


def cmd_transcript(args: argparse.Namespace) -> None:
    """Display or save a session transcript."""
    from synapt.recall.archive import archive_transcripts

    project = Path.cwd().resolve()
    transcript_dir = project_transcript_dir(project)

    # A missing live directory does not end a replay by id: the archived copy is still there
    # Only the paths that need the live directory refuse without it.
    if not transcript_dir and (not args.session_id or args.save or args.list):
        print("No transcript directory found for this project.", file=sys.stderr)
        sys.exit(1)

    # Find the transcript file
    if args.session_id:
        target = _find_live_transcript(project, args.session_id)
        if target is None and transcript_dir:
            target = transcript_dir / f"{args.session_id}.jsonl"
        if target is None or not target.exists():
            # Also check archive
            archive = project_archive_dir(None)
            target = archive / f"{args.session_id}.jsonl"
            if target.exists():
                print(f"Live session file not found; reading the archived copy {target}", file=sys.stderr)
        if not target.exists():
            print(f"Session not found: {args.session_id}", file=sys.stderr)
            # List available sessions
            _list_available_sessions(transcript_dir, project)
            sys.exit(1)
    else:
        # Find current/most recent session by mtime, under every Claude Code root
        target = _newest_live_transcript(project)
        if target is None:
            print("No transcript files found.", file=sys.stderr)
            sys.exit(1)

    # --save: archive it locally
    if args.save:
        copied = archive_transcripts(None, transcript_dir)
        if copied:
            print(f"Archived {len(copied)} transcript(s) to .synapt/recall/transcripts/", file=sys.stderr)
        else:
            print("Already archived.", file=sys.stderr)
        return

    # --list: show available sessions
    if args.list:
        _list_available_sessions(transcript_dir, project)
        return

    # Display the transcript
    session_id = target.stem
    size = target.stat().st_size
    print(f"Session: {session_id}")
    print(f"File: {target}")
    print(f"Size: {format_size(size)}")
    print("=" * 60)

    turn_count = 0
    with open(target, "rb") as f:
        for line in f:
            entry = read_entry(line)
            if entry is None:
                continue

            if _is_real_user_message(entry):
                user_text = _extract_user_text(entry)
                if not user_text or "<command-name>" in user_text:
                    continue
                turn_count += 1
                ts = entry.get("timestamp", "")
                header = f"--- Turn {turn_count} ---"
                if ts:
                    header = f"--- Turn {turn_count} [{ts[:19]}] ---"
                print(f"\n{header}")
                print(f"User: {user_text[:2000]}")

            elif entry.get("type") == "assistant":
                text, tools, _files, _tool_uses = _extract_assistant_content(entry)
                if text or tools:
                    if text:
                        print(f"Assistant: {text[:2000]}")
                    if tools:
                        print(f"  [Tools: {', '.join(tools)}]")

    print(f"\n{'=' * 60}")
    print(f"Total turns: {turn_count}")


def _list_available_sessions(transcript_dir: Path | None, project: Path) -> None:
    """List available transcript sessions."""
    archive = project_archive_dir(None)

    # Gather all unique session IDs from both source and archive
    sessions: dict[str, tuple[float, int, str]] = {}  # id -> (mtime, size, location)

    for d, label in [(transcript_dir, "live"), (archive, "archived")]:
        if d is None or not d.exists():
            continue
        for f in d.glob("*.jsonl"):
            sid = f.stem
            st = f.stat()
            if sid not in sessions or st.st_mtime > sessions[sid][0]:
                sessions[sid] = (st.st_mtime, st.st_size, label)

    if not sessions:
        print("No sessions found.")
        return

    print(f"{'Session ID':<40} {'Size':>10} {'Location':>10}  Modified")
    print("-" * 90)
    for sid, (mtime, size, loc) in sorted(sessions.items(), key=lambda x: x[1][0], reverse=True):
        dt = datetime.fromtimestamp(mtime).strftime("%Y-%m-%d %H:%M")
        print(f"{sid:<40} {format_size(size):>10} {loc:>10}  {dt}")


def _journal_flag_refusal(args: argparse.Namespace) -> str | None:
    """A reason to refuse this flag combination, or None.

    Every flag `journal` accepts must either do what it says or stop the command
    before anything is written. ``--dry-run`` and ``--all-stores`` only mean
    something under ``--repair``; accepted anywhere else they were ignored, and a
    ``--write --dry-run`` wrote. ``--write`` beside another mode ran the other
    mode and silently did not write the entry. Both are refused here, exit 2.
    """
    if not getattr(args, "repair", False):
        for attr, flag in (("dry_run", "--dry-run"), ("all_stores", "--all-stores")):
            if getattr(args, attr, False):
                return (f"{flag} applies only with --repair and would be ignored here; "
                        "refusing so that nothing is done on a flag that does nothing.")
    if getattr(args, "write", False):
        clash = [flag for attr, flag in (("read", "--read"), ("list", "--list"),
                                         ("show", "--show"), ("repair", "--repair"))
                 if getattr(args, attr, None)]
        if clash:
            return (f"--write cannot be combined with {', '.join(clash)}: only one mode would "
                    "run, and the entry you asked for would not be written.")
    return None


def _journal_file_arg(args: argparse.Namespace) -> Path | None:
    """The journal FILE named by ``--path``, or None to resolve the live one.

    ``--path`` names the file in every mode (``--repair`` reads it its own way, so
    it is left to that branch). A directory is refused: guessing a file inside it
    is how a fixture lands in the wrong store.
    """
    explicit = getattr(args, "path", None)
    if not explicit or getattr(args, "repair", False):
        return None
    target = Path(explicit).expanduser()
    if target.is_dir():
        print(f"synapt recall journal: --path names the journal FILE, but {target} is a directory.",
              file=sys.stderr)
        sys.exit(2)
    return target


def cmd_journal(args: argparse.Namespace) -> None:
    """Display or write session journal entries."""
    from synapt.recall.journal import (
        append_entry,
        auto_extract_entry,
        format_entry_full,
        format_for_session_start,
        format_write_confirmation,
        latest_transcript_path,
        merge_carried_forward_with_report,
        read_entries,
        read_latest,
        read_previous_meaningful,
        session_done_items,
    )

    refusal = _journal_flag_refusal(args)
    if refusal:
        print(f"synapt recall journal: {refusal}", file=sys.stderr)
        sys.exit(2)
    journal_file = _journal_file_arg(args)

    if args.read:
        entry = read_latest(path=journal_file, meaningful=True)
        if not entry:
            return  # Silent — no meaningful journal yet (hook context)
        text = format_for_session_start(entry)
        if text:
            print(text)
        return

    if args.list:
        n = args.show if args.show else 5
        entries = read_entries(path=journal_file, n=n)
        if not entries:
            print("No journal entries yet.")
            return
        for i, entry in enumerate(entries):
            if i > 0:
                print("\n---\n")
            print(format_entry_full(entry))
        return

    if args.show:
        if args.show < 1:
            print("--show requires a positive integer.", file=sys.stderr)
            sys.exit(1)
        entries = read_entries(path=journal_file, n=args.show)
        if not entries:
            print("No journal entries yet.")
            return
        if args.show > len(entries):
            print(f"Only {len(entries)} journal entries exist.", file=sys.stderr)
        idx = min(args.show - 1, len(entries) - 1)
        print(format_entry_full(entries[idx]))
        return

    if getattr(args, "repair", False):
        from synapt.recall.journal import (
            _journal_path, format_repair_report, repair_journal, sweep_stores,
        )
        from synapt.recall.core import project_data_dir

        dry = getattr(args, "dry_run", False)
        explicit = getattr(args, "path", None)

        # Every line below names the store it examined. A bare "nothing to
        # repair" is indistinguishable from having examined the wrong store,
        # and the data root is resolved from the working directory — so a desk
        # whose writes land under a different root gets a clean, false report.
        if getattr(args, "all_stores", False):
            root = Path(explicit) if explicit else project_data_dir()
            reports = sweep_stores(root, dry_run=dry)
        elif explicit:
            reports = [repair_journal(Path(explicit), dry_run=dry)]
        else:
            reports = [repair_journal(_journal_path(), dry_run=dry)]

        for report in reports:
            print(format_repair_report(report))

        repaired = sum(r["repaired_entries"] for r in reports)
        if dry and repaired:
            print(f"\nDry run — nothing written. {repaired} value(s) would be "
                  f"recovered. Re-run without --dry-run to apply.")
        return

    if not args.write:
        print(
            "Usage: synapt recall journal "
            "[--read | --write | --list | --show N | --repair]",
            file=sys.stderr,
        )
        print("  --write is required to create a journal entry.", file=sys.stderr)
        sys.exit(1)

    # --write: auto-extract + merge CLI args
    project = Path.cwd().resolve()
    transcript_path = latest_transcript_path(project)
    entry = auto_extract_entry(transcript_path=transcript_path, cwd=str(project))
    previous_entry = read_previous_meaningful(entry.session_id, path=journal_file)

    # Merge CLI-provided fields
    if args.focus:
        entry.focus = args.focus
    if args.done:
        entry.done = split_journal_field(args.done)
    if args.decisions:
        entry.decisions = split_journal_field(args.decisions)
    explicit_next_steps = list(entry.next_steps)
    if args.next:
        entry.next_steps = split_journal_field(args.next)
        explicit_next_steps = list(entry.next_steps)
    entry.next_steps, carry_report = merge_carried_forward_with_report(
        entry.next_steps,
        entry.done,
        previous_entry,
        same_session_done=session_done_items(entry.session_id, path=journal_file),
        # What THIS session already retired in earlier writes: previous_entry is
        # from before the session by design, so without this a step retired
        # minutes ago comes back on the next write.
    )

    # Clear auto flag if user provided rich content
    if entry.has_rich_content():
        entry.auto = False

    # Persist auto-stubs even without rich content — enrich fills them in later.
    # Session-start display already filters to has_rich_content() entries.
    if entry.auto and not entry.has_rich_content():
        if not entry.has_content():
            print("No content to journal (no files modified, no fields provided).", file=sys.stderr)
            return
        path = append_entry(entry, path=journal_file)
        sid = entry.session_id[:8] if entry.session_id else "unknown"
        print(f"Auto-stub saved for enrichment ({sid})", file=sys.stderr)
        return
    # Skip completely empty entries (no files, no fields)
    if not entry.has_content():
        print("No content to journal (no files modified, no fields provided).", file=sys.stderr)
        return

    path = append_entry(entry, path=journal_file)
    print(f"Journal entry written to {path}", file=sys.stderr)
    print(format_write_confirmation(entry, explicit_next_steps, report=carry_report))


def cmd_enrich(args: argparse.Namespace) -> None:
    """Enrich auto-generated journal stubs using a local MLX model."""
    project = working_folder()
    model = args.model

    init_from = getattr(args, "init_from", None)
    if init_from:
        from synapt.recall.enrich import enrich_transcript_segments
        transcript_path = Path(init_from).expanduser().resolve()
        if not transcript_path.exists():
            print(f"[enrich] Transcript not found: {transcript_path}", file=sys.stderr)
            return
        gap = getattr(args, "gap_minutes", 60)
        print(f"[init] Segmenting transcript: {transcript_path.name}")
        print(f"[init] Gap threshold: {gap} minutes")
        count = enrich_transcript_segments(
            transcript_path=transcript_path,
            project_dir=project,
            model=model,
            dry_run=args.dry_run,
            max_entries=args.max_entries,
            adapter_path=getattr(args, "adapter_path", ""),
            gap_minutes=gap,
        )
        if count:
            action = "would be enriched" if args.dry_run else "enriched"
            print(f"\n[init] Done! {count} segments {action}.")
        else:
            print("[init] No segments to enrich.")
        return

    from synapt.recall.enrich import enrich_all
    print(f"[enrich] Enriching auto-journal stubs with {model} ...")

    count = enrich_all(
        project_dir=project,
        model=model,
        dry_run=args.dry_run,
        max_entries=args.max_entries,
        adapter_path=getattr(args, "adapter_path", ""),
    )

    if count:
        action = "would be enriched" if args.dry_run else "enriched"
        print(f"\n[enrich] Done! {count} entries {action}.")
    else:
        print("[enrich] No entries to enrich (all sessions already have journal entries).")


def cmd_consolidate(args: argparse.Namespace) -> None:
    """Extract durable knowledge from journal entries (memory consolidation)."""
    if getattr(args, "show", False):
        from synapt.recall.knowledge import read_nodes, format_knowledge_for_display
        nodes = read_nodes()
        if not nodes:
            print("No knowledge nodes yet. Run `synapt recall consolidate` to extract knowledge from journal entries.")
            return
        active = [n for n in nodes if n.status == "active"]
        other = [n for n in nodes if n.status != "active"]
        print(f"Knowledge nodes: {len(active)} active, {len(other)} inactive\n")
        if active:
            print("Active:")
            print(format_knowledge_for_display(active))
        if other:
            print("\nInactive:")
            print(format_knowledge_for_display(other))
        return

    if getattr(args, "list_merges", False):
        from synapt.recall.consolidate import list_merges
        from synapt.recall.knowledge import _knowledge_path

        if not _knowledge_path(working_folder()).exists():
            print("[consolidate] No saved facts here, so there is nothing to merge.")
            return
        path, count = list_merges(working_folder())
        print(f"[consolidate] {count} saved fact(s) say the same words as another and would be merged. "
              f"Nothing was changed. The list: {path}")
        if count:
            print("[consolidate] To make a merged fact active again: "
                  "recall_save(node_id=<its id>, content=<the fact>, restore=true)")
        return

    from synapt.recall.consolidate import (
        consolidate, _resolve_consolidation_model, failed_groups_detail, inference_refusal_detail,
        set_aside_detail,
    )

    project = working_folder()
    # Resolve here rather than passing None through, so the line below prints the model
    # that will actually be used instead of "None" when the flag is omitted.
    model = _resolve_consolidation_model(args.model)

    print(f"[consolidate] Analyzing journal entries with {model} ...")

    result = consolidate(
        project_dir=project,
        model=model,
        dry_run=args.dry_run,
        force=args.force,
        min_entries=args.min_entries,
        adapter_path=getattr(args, "adapter_path", ""),
    )
    if result.groups_set_aside:
        print(f"[consolidate] {set_aside_detail(result)}")
    from synapt.recall.consolidate import taking_line

    for line in (result.taken_note, taking_line(result) if not args.dry_run else ""):
        if line:
            print(f"[consolidate] {line}")
    if result.taken_changed:
        print(f"[consolidate] {result.taken_changed} taken before have new words since; they are not sent again.")

    if args.dry_run:
        if result.clusters_found:
            print(f"\n[consolidate] Dry run: {result.entries_processed} entries, "
                  f"{result.clusters_found} clusters found.")
        else:
            print(f"\n[consolidate] Dry run: {result.entries_processed} entries, "
                  f"no clusters found (entries may not be related enough).")
        return

    # Every model call failed, so "nothing extracted" would be a false all-clear.
    if result.inference_unavailable:
        print(f"[consolidate] refused: {inference_refusal_detail(result, model)}", file=sys.stderr)
        sys.exit(1)

    parts = []
    if result.nodes_created:
        parts.append(f"{result.nodes_created} created")
    if result.nodes_corroborated:
        parts.append(f"{result.nodes_corroborated} corroborated")
    if result.nodes_contradicted:
        parts.append(f"{result.nodes_contradicted} contradicted")
    if result.nodes_contested:
        parts.append(f"{result.nodes_contested} contested")
    if result.nodes_deduped:
        parts.append(f"{result.nodes_deduped} deduped")

    if result.groups_failed:
        print(f"\n[consolidate] {failed_groups_detail(result)}")
        if parts:
            print(f"[consolidate] Knowledge nodes: {', '.join(parts)}.")
    elif parts:
        print(f"\n[consolidate] Done! Knowledge nodes: {', '.join(parts)}.")
    else:
        print(f"\n[consolidate] No knowledge extracted from {result.entries_processed} entries.")
    for line in result.left_alone:
        print(f"[consolidate] {line}")

    # What the content filters turned away. Diagnostics, so stderr; stdout above is unchanged.
    if result.nodes_rejected:
        shown = "; ".join(f'"{w}"' for w in result.rejected_preview)
        print(f"[consolidate] the model returned {result.nodes_emitted} node(s); "
              f"{result.nodes_rejected} rejected by the content filters"
              f"{': ' + shown if shown else ''}.", file=sys.stderr)
    if result.groups_failed:
        sys.exit(1)


def cmd_remind(args: argparse.Namespace) -> None:
    """Manage session reminders."""
    from synapt.recall.reminders import (
        RemindersUnreadable,
        add_reminder,
        clear_and_say,
        read_reminders,
        get_pending,
        mark_written,
        format_for_session_start,
        said_for_failure,
        unread_sentence,
    )

    if args.pending:
        try:
            pending = get_pending()
        except (RemindersUnreadable, OSError) as exc:
            print(f"Reminders: {said_for_failure(exc)}")  # one line, exit 0: a hook runs this
            return
        if not pending:
            return  # Silent — no reminders (hook context)
        _print_facts_on_any_terminal()
        text = format_for_session_start(pending)
        print(text, flush=True)
        try:  # only what was written out is shown; a print that failed took nothing out
            mark_written(pending, text)
        except (RemindersUnreadable, OSError) as exc:
            print(f"Reminders: {said_for_failure(exc)}", file=sys.stderr)
        return

    if args.list:
        try:
            got = read_reminders()
        except (RemindersUnreadable, OSError) as exc:
            print(f"Reminders: {said_for_failure(exc)}", file=sys.stderr)
            sys.exit(1)
        if not got.reminders:
            print("No reminders.")
        for r in got.reminders:
            sticky = " [sticky]" if r.sticky else ""
            shown = f" (shown {r.shown_count}x)" if r.shown_count > 0 else ""
            print(f"  {r.id}  {r.text}{sticky}{shown}")
        if got.unread:
            print(unread_sentence(len(got.unread)))
        return

    if args.clear is not None:
        # --clear with optional ID (empty string means clear all)
        rid = args.clear if args.clear else None
        try:
            print(clear_and_say(rid))
        except (RemindersUnreadable, OSError) as exc:
            print(f"Reminders: {said_for_failure(exc)}", file=sys.stderr)
            sys.exit(1)
        return

    # Default: add a reminder
    if not args.text:
        print("Usage: synapt recall remind \"text to remember\"", file=sys.stderr)
        sys.exit(1)

    said: list[str] = []
    try:
        reminder = add_reminder(args.text, sticky=args.sticky, said=said)
    except (RemindersUnreadable, OSError) as exc:
        print(f"Reminder not added: {said_for_failure(exc)}", file=sys.stderr)
        sys.exit(1)
    sticky_label = " (sticky)" if args.sticky else ""
    print(f"Added reminder{sticky_label}: {reminder.text} (id: {reminder.id})")
    for line in said:
        print(line)
    if reminder.text != args.text:
        from synapt.recall.scrub import TAKEN_OUT

        print(TAKEN_OUT)


# The inputs each `channel` action uses. Any other input the caller gives is
# refused before anything runs: accepting a flag and ignoring it reports
# success for something that did not happen. A new flag or action must be
# added here, and tests/recall/test_channel_cli_unused_flags.py checks every
# action against every input the parser defines.
_CHANNEL_ACTION_INPUTS: dict[str, frozenset[str]] = {
    "post": frozenset({"channel", "message", "pin", "type"}),
    "read": frozenset({"channel", "limit", "since", "detail"}),
    "who": frozenset(),
    "join": frozenset({"channel", "name"}),
    "leave": frozenset({"channel"}),
    "heartbeat": frozenset(),
    "unread": frozenset(),
    "pin": frozenset({"channel", "message"}),
    "directive": frozenset({"channel", "message", "to"}),
    "mute": frozenset({"channel", "target"}),
    "unmute": frozenset({"channel", "target"}),
    "kick": frozenset({"channel", "target"}),
    "broadcast": frozenset({"message"}),
    "list": frozenset(),
    "search": frozenset({"channel", "message"}),
    "chat": frozenset({"channel", "name", "target", "limit"}),
    "read_message": frozenset({"channel", "message", "offset", "length"}),
    "watch": frozenset({"channel", "message", "rooms", "since", "include_mine",
                         "all_rooms"}),
    "latest": frozenset({"channel", "n", "catch_up"}),
}

_CHANNEL_INPUT_LABELS = {"channel": "<channel>", "message": "<message>",
                         "rooms": "<room>...", "include_mine": "--include-mine",
                         "all_rooms": "--all",
                         "catch_up": "--catch-up"}

_CHANNEL_INPUT_HINTS = {
    ("post", "name"): (
        "; to post as another agent, run 'synapt recall channel join "
        "<channel> --name <name>' first, then post without --name"
    ),
}


# Every input the `channel` parser defines, in the order refusals check them.
_CHANNEL_INPUT_DESTS = ("channel", "message", "limit", "since", "pin", "type",
                        "to", "target", "detail", "name", "offset", "length",
                        "rooms", "include_mine", "all_rooms", "n", "catch_up")


def _channel_inputs_given(args: argparse.Namespace) -> list[str]:
    """Inputs the caller actually gave (every channel input defaults to None or False)."""
    given = []
    for dest in _CHANNEL_INPUT_DESTS:
        value = getattr(args, dest, None)
        if value is not None and value is not False and value != []:
            given.append(dest)
    return given


def _refuse_unused_channel_inputs(action: str, args: argparse.Namespace) -> None:
    used = _CHANNEL_ACTION_INPUTS[action]
    for dest in _channel_inputs_given(args):
        if dest in used:
            continue
        label = _CHANNEL_INPUT_LABELS.get(dest, "--" + dest)
        # The value is never echoed: it may carry anything, escapes included.
        print(
            f"synapt recall channel {action}: {label} is not used by '{action}'"
            f"{_CHANNEL_INPUT_HINTS.get((action, dest), '; remove it')}",
            file=sys.stderr,
        )
        sys.exit(1)


def _channel_latest_cli(args: argparse.Namespace) -> None:
    """synapt recall channel latest <id> [--n N] [--catch-up]: exit 0 found, 3 none, 7 unknown."""
    from synapt.recall.channel import _ID_TOKEN_RE, channel_latest, id_refs_catch_up
    token = args.channel
    if not token:
        print("Usage: synapt recall channel latest <id> [--n 3] [--catch-up]", file=sys.stderr)
        sys.exit(1)
    if not _ID_TOKEN_RE.fullmatch(token):
        print("synapt recall channel latest: not an id the index holds "
              "(m_ + 8 hex, N.NNNNN..., cN.NN)", file=sys.stderr)
        sys.exit(2)
    n = args.n if args.n is not None else 3
    if n < 1:
        print("synapt recall channel latest: --n must be at least 1", file=sys.stderr)
        sys.exit(2)
    if args.catch_up:
        id_refs_catch_up()
    result = channel_latest(token, n=n)
    if result["unknown"] is not None:
        print(f"? ({result['unknown']})")
        sys.exit(7)
    for room, count in sorted(result.get("skipped", {}).items()):
        print(f"skipped {count} unreadable line(s) in {room}")
    if not result["posts"]:
        print("none")
        sys.exit(3)
    for p in result["posts"]:
        excerpt = " ".join(p["excerpt"].split())
        print(f"  #{p['channel']} {p['timestamp'][:16]}  {p['from']}: {excerpt}")


def cmd_channel(args: argparse.Namespace) -> None:
    """Cross-worktree agent communication channels."""
    from synapt.recall.channel import (
        channel_join,
        channel_leave,
        channel_post,
        channel_read,
        channel_read_message,
        channel_who,
        channel_heartbeat,
        channel_unread,
        channel_pin,
        channel_directive,
        channel_mute,
        channel_unmute,
        channel_kick,
        channel_broadcast,
        channel_list_channels,
    )

    action = args.action
    if action == "broadcast" and args.message is None:
        # Documented form: broadcast "message". With one positional, argparse
        # fills the channel slot; broadcast has no channel, so it is the body.
        args.message, args.channel = args.channel, None
    _refuse_unused_channel_inputs(action, args)
    if action == "latest":
        _channel_latest_cli(args)
        return
    channel = args.channel or "dev"

    if action == "join":
        join_kwargs: dict = {"channel": channel}
        if getattr(args, "name", None):
            join_kwargs["display_name"] = args.name
        print(channel_join(**join_kwargs))
    elif action == "leave":
        print(channel_leave(channel=channel))
    elif action == "post":
        if not args.message:
            print("Usage: synapt recall channel post <channel> \"message\"", file=sys.stderr)
            sys.exit(1)
        post_kwargs: dict = {
            "channel": channel,
            "message": args.message,
            "pin": args.pin,
        }
        if getattr(args, "type", None):
            post_kwargs["msg_type"] = args.type
        from synapt.recall.channel import ChannelNameError
        try:
            print(channel_post(**post_kwargs))
        except ChannelNameError as e:
            print(f"synapt recall channel post: {e}", file=sys.stderr)
            sys.exit(2)
    elif action == "read":
        limit = args.limit if args.limit is not None else 20
        read_kwargs: dict = {"channel": channel, "limit": limit, "since": args.since,
                             "surface": "cli"}
        if getattr(args, "detail", None):
            read_kwargs["detail"] = args.detail
        from synapt.recall.channel import SinceError
        try:
            print(channel_read(**read_kwargs))
        except SinceError as e:
            print(f"synapt recall channel read: {e}", file=sys.stderr)
            sys.exit(2)
    elif action == "watch":
        from synapt.recall.channel import WatchRoomError, channel_watch
        rooms = [r for r in (args.channel, args.message, *(args.rooms or [])) if r is not None]
        try:
            channel_watch(rooms, since=args.since, include_mine=args.include_mine,
                          all_rooms=args.all_rooms)
        except WatchRoomError as e:
            print(f"synapt recall channel watch: {e}", file=sys.stderr)
            sys.exit(2)
    elif action == "read_message":
        if not args.message:
            print("Usage: synapt recall channel read_message <channel> <id> "
                  "[--offset N] [--length N]", file=sys.stderr)
            sys.exit(1)
        rm_kwargs: dict = {"channel": channel}
        if args.offset is not None:
            rm_kwargs["offset"] = args.offset
        if args.length is not None:
            rm_kwargs["length"] = args.length
        print(channel_read_message(args.message, **rm_kwargs))
    elif action == "who":
        print(channel_who())
    elif action == "heartbeat":
        print(channel_heartbeat())
    elif action == "unread":
        counts = channel_unread()
        if not counts:
            print("No channel memberships -- join a channel first.")
        else:
            print("## Unread messages")
            for ch, count in sorted(counts.items()):
                marker = f" ({count} new)" if count > 0 else ""
                print(f"  #{ch}: {count}{marker}")
    elif action == "pin":
        if not args.message:
            print("Usage: synapt recall channel pin <channel> \"message_id\"", file=sys.stderr)
            sys.exit(1)
        print(channel_pin(channel=channel, message_id=args.message))
    elif action == "directive":
        if not args.message or not args.to:
            print("Usage: synapt recall channel directive <channel> \"message\" --to <agent>", file=sys.stderr)
            sys.exit(1)
        print(channel_directive(channel=channel, message=args.message, to=args.to))
    elif action == "mute":
        if not args.target:
            print("Usage: synapt recall channel mute <channel> --target <agent>", file=sys.stderr)
            sys.exit(1)
        print(channel_mute(target=args.target, channel=channel))
    elif action == "unmute":
        if not args.target:
            print("Usage: synapt recall channel unmute <channel> --target <agent>", file=sys.stderr)
            sys.exit(1)
        print(channel_unmute(target=args.target, channel=channel))
    elif action == "kick":
        if not args.target:
            print("Usage: synapt recall channel kick <channel> --target <agent>", file=sys.stderr)
            sys.exit(1)
        print(channel_kick(target=args.target, channel=channel))
    elif action == "broadcast":
        if not args.message:
            print("Usage: synapt recall channel broadcast \"message\"", file=sys.stderr)
            sys.exit(1)
        print(channel_broadcast(message=args.message))
    elif action == "list":
        channels = channel_list_channels()
        if not channels:
            print("No channels yet.")
        else:
            print("Channels: " + ", ".join(f"#{c}" for c in channels))
    elif action == "search":
        if not args.message:
            print("Usage: synapt recall channel search <channel> \"query\"", file=sys.stderr)
            sys.exit(1)
        from synapt.recall.channel import channel_search
        results = channel_search(args.message, channel=channel)
        if not results:
            print("No matching messages.")
        else:
            for r in results:
                ts = r["timestamp"][:16]
                print(f"  [{r['message_id']}] #{r['channel']} {ts}  {r['from']}: {r['body']}")
    elif action == "rename":
        if not args.message:
            print("Usage: synapt recall channel rename <channel> \"new name\"", file=sys.stderr)
            sys.exit(1)
        from synapt.recall.channel import channel_rename
        print(channel_rename(new_name=args.message))
    elif action == "chat":
        from synapt.recall.channel_chat import main as chat_main
        chat_main(
            channel=channel,
            name=args.name or args.target,  # --target kept for older callers
            poll=float(args.limit) if args.limit is not None else 1.0,
        )


_GLOBAL_HOOKS: dict[str, dict[str, str | int]] = {
    "SessionStart": {
        "command": "synapt recall hook session-start",
        "timeout": 60,
        "matcher": "startup|resume|clear|compact|fork",
    },
    "SessionEnd": {"command": "synapt recall checkpoint --event-json -", "timeout": 3},
    "PreCompact": {"command": "synapt recall hook precompact", "timeout": 300},
}


class HookSettingsError(Exception):
    """~/.claude/settings.json exists but cannot be merged into without losing the user's other settings."""

    def __init__(self, path: Path, reason: str):
        super().__init__(f"{path} {reason}")
        self.path = path
        self.reason = reason


def _hook_tail(command: str) -> str:
    """A hook command without its executable word, when that word is synapt (bare or an absolute path, synapt.exe too).

    Matching hooks by this tail is what makes a hook written with one synapt path the SAME hook as one written
    with another, so re-installing from a different venv replaces the entry instead of adding a second.
    """
    try:
        words = shlex.split(command)
    except ValueError:
        return command
    name = re.split(r"[\\/]", words[0])[-1] if words else ""
    if name == "synapt" or name.lower() == "synapt.exe":  # setup on Windows writes ...\synapt.EXE
        return " ".join(words[1:])
    return command


def _hook_command(template: str, executable: str | None) -> str:
    """A hook command from its bare template, with the executable word replaced by an absolute path when given."""
    if executable is None:
        return template
    return f"{shlex.quote(executable)} {_hook_tail(template)}"


def _synapt_executable() -> str | None:
    """The absolute path of the synapt on PATH, or None when there is no such executable file."""
    found = shutil.which("synapt")
    if not found:
        return None
    path = Path(found).absolute()
    return str(path) if path.is_file() else None


def _install_global_hooks(executable: str | None = None) -> int:
    """Register synapt hooks in ~/.claude/settings.json.

    ``executable`` is the absolute path of synapt the hook commands call (None keeps the bare name, which only
    resolves when Claude Code starts with synapt on PATH). A hook already present under another synapt path is
    rewritten to this one, never doubled. Raises HookSettingsError, and writes nothing, when the file exists and
    is not a JSON object: the old behaviour treated it as empty and replaced it, losing every other setting.

    Returns number of hooks newly installed (0 if all already present).
    """
    settings_path = Path.home() / ".claude" / "settings.json"
    settings: dict = {}
    if settings_path.exists():
        try:
            settings = json.loads(settings_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            raise HookSettingsError(settings_path, "does not parse as JSON") from None
        except OSError as exc:
            raise HookSettingsError(settings_path, f"cannot be read ({exc.__class__.__name__})") from None
        if not isinstance(settings, dict):
            raise HookSettingsError(settings_path, "is not a JSON object")
        if not isinstance(settings.get("hooks", {}), dict):
            raise HookSettingsError(settings_path, 'has a "hooks" entry that is not a JSON object')

    hooks = settings.setdefault("hooks", {})
    installed = 0
    migrated = 0

    # Migrate renamed commands and the former unbounded default SessionEnd.
    # The heavy handler remains available explicitly, but must not coexist
    # with the bounded checkpoint in automatic hook configuration.
    _OLD_HOOK_PREFIX = "synapse recall hook "
    _OBSOLETE_COMMANDS = {"synapt recall hook session-end"}
    for event in list(hooks.keys()):
        matchers = hooks.get(event, [])
        for m in matchers:
            if not isinstance(m, dict):
                continue
            inner = m.get("hooks", [])
            filtered = [
                h for h in inner
                if not (
                    isinstance(h, dict)
                    and (
                        h.get("command", "").startswith(_OLD_HOOK_PREFIX)
                        or h.get("command") in _OBSOLETE_COMMANDS
                    )
                )
            ]
            if len(filtered) < len(inner):
                migrated += len(inner) - len(filtered)
            m["hooks"] = filtered

    for event, hook_cfg in _GLOBAL_HOOKS.items():
        command = _hook_command(str(hook_cfg["command"]), executable)
        tail = _hook_tail(command)
        timeout = hook_cfg.get("timeout", 60)
        desired_matcher = str(hook_cfg.get("matcher", ""))
        matchers = hooks.setdefault(event, [])

        # Move an existing command when its source matcher changed. In
        # particular, the old catch-all SessionStart must stop launching on a
        # compaction-triggered start.
        for matcher in matchers:
            if not isinstance(matcher, dict):
                continue
            matcher_value = str(matcher.get("matcher") or "")
            if matcher_value == desired_matcher:
                continue
            inner = matcher.get("hooks", [])
            filtered = [
                hook for hook in inner
                if not (isinstance(hook, dict) and _hook_tail(str(hook.get("command", ""))) == tail)
            ]
            if len(filtered) < len(inner):
                migrated += len(inner) - len(filtered)
            matcher["hooks"] = filtered

        # Check if our command is already registered under the right matcher.
        already = False
        for m in matchers:
            if not (isinstance(m, dict) and str(m.get("matcher") or "") == desired_matcher):
                continue
            for h in m.get("hooks", []):
                if not (isinstance(h, dict) and _hook_tail(str(h.get("command", ""))) == tail):
                    continue
                already = True
                if executable is not None and h.get("command") != command:
                    h["command"] = command
                    migrated += 1
        if already:
            continue

        # Find or create the event's required matcher.
        target = None
        for m in matchers:
            if (
                isinstance(m, dict)
                and str(m.get("matcher") or "") == desired_matcher
            ):
                target = m
                break
        entry = {"type": "command", "command": str(command), "timeout": int(timeout)}
        if target is None:
            matchers.append({"matcher": desired_matcher, "hooks": [entry]})
        else:
            target.setdefault("hooks", []).append(entry)
        installed += 1

    if installed or migrated:
        settings_path.parent.mkdir(parents=True, exist_ok=True)
        atomic_json_write(settings, settings_path)

    return installed


def _catchup_archive_and_journal(
    project: Path, *transcript_dirs: Path, budget: CopyBudget | None = None,
) -> None:
    """Ensure all transcripts are archived and journaled.

    Called at session-start to catch up after /clear or crash where
    session-end didn't fire. Archives new/grown transcripts and writes
    journal entries for any sessions not already journaled.

    This is separate from _archive_and_build's synthesize_journal_stubs
    because it uses auto_extract_entry (which reads the actual transcript
    file for richer extraction) rather than synthesizing from index chunks.

    Every folder is copied first, and the journal runs once over all of them.
    A journal run per folder read each un-journaled session of the whole
    archive again for every folder, at every session start. When a copy
    fails, the folders copied before it are still journaled, and the error
    goes on. Ctrl-C or an exit during a copy stops at once, with no journal
    run; the next catch-up journals what was copied.
    """
    from synapt.recall.archive import archive_transcripts

    archive_dir = project_archive_dir(project)
    # Per name, the folder at which a run per folder first saw it, and the first
    # folder holding it, so the journal visits names in the order it did.
    first_seen: dict[str, tuple[int, Path]] = {}

    def journal() -> None:
        if not transcript_dirs:
            return
        # Journal from the archive (not source) — the archive has the full pre-/clear
        # content, while the source may be truncated after /clear.
        archived = {f.name for f in archive_dir.glob("*.jsonl")} if archive_dir.is_dir() else set()
        _journal_unjournaled(project, [
            archive_dir / name if name in archived else f  # Archive overrides source
            for name, (_, f) in sorted(first_seen.items(), key=lambda item: (item[1][0], item[0]))
        ])

    try:
        for n, transcript_dir in enumerate(transcript_dirs):
            # Archive transcripts (copies from Claude Code's dir to .synapt/recall/transcripts/)
            copied = archive_transcripts(project, transcript_dir, **({"budget": budget} if budget else {}))
            if copied:
                print(f"  Catch-up: archived {len(copied)} transcript(s)", file=sys.stderr)
            for f in sorted(transcript_dir.glob("*.jsonl")):
                first_seen.setdefault(f.name, (n, f))
            if archive_dir.is_dir():
                for f in sorted(archive_dir.glob("*.jsonl")):
                    first_seen.setdefault(f.name, (n, f))
    except Exception:
        # Not KeyboardInterrupt or SystemExit: those stop at once, and the next start
        # journals what this one copied.
        journal()
        raise
    journal()


def _journal_unjournaled(project: Path, transcripts: list[Path]) -> None:
    """Write a journal entry for each of *transcripts* whose session has none, in the order given."""
    from synapt.recall.journal import (
        GAVE_NOTHING_FILE,
        FolderFacts,
        GaveNothing,
        _journal_path,
        _read_all_session_ids,
        append_entry,
        auto_extract_entry,
    )

    # Ambient (None): auto-journal writes must land in the SAME session-consistent
    # store the wake reads and the manual `recall journal` verb writes. Writing to
    # the cwd store here while readers resolve ambiently would split auto- and
    # manual journals across two stores (dual-use wake fix).
    journal_path = _journal_path()
    existing_ids = _read_all_session_ids(journal_path)
    journaled = 0
    # Branch, log, griptree and agent id may each start git, and are the same for every file: asked once a run,
    # and only for an entry that will be written.
    folder = FolderFacts(str(project))
    # The transcripts read before for this folder that gave no entry, asked before any open. A session with
    # an entry is still told by its id, as before, so its file is still opened for that. Kept in this folder's own
    # store, where the copy step put its transcripts, not beside the journal: a root variable can send the journal
    # to another store, and these lines name this folder's transcripts. The copy step made that folder; with no
    # folder there the memory is off for the run, and none is made.
    gave_nothing = GaveNothing(project_worktree_dir(project) / GAVE_NOTHING_FILE, str(project))

    for src_file in transcripts:
        # Size and time before the read: a transcript that grows while it is read is read again next start.
        try:
            st = os.stat(src_file)
        except OSError:
            st = None
        if st is not None and gave_nothing.knows(src_file, st):
            continue

        # Extract session_id from this transcript
        session_id = extract_session_id(src_file)
        if not session_id or session_id in existing_ids:
            continue

        # Write a journal entry for this un-journaled session
        try:
            entry = auto_extract_entry(
                transcript_path=str(src_file), cwd=str(project), folder=folder, unread_raises=True,
            )
        except OSError:  # not remembered: read again next start
            continue
        if entry.has_content():
            append_entry(entry, journal_path)
            existing_ids.add(session_id)  # Prevent duplicates within this loop
            journaled += 1
            print(f"  Catch-up: journaled session {session_id[:8]}", file=sys.stderr)
        elif st is not None:
            gave_nothing.add(src_file, st)
    gave_nothing.finish()

    if journaled:
        print(f"  Catch-up: wrote {journaled} journal entry(ies)", file=sys.stderr)


def generate_startup_context(
    project: Path,
    *,
    include_continuity: bool = True,
    current_session_id: str | None = None,
    reminders_to_mark: list | None = None,
) -> list[str]:
    """Generate startup context lines for any tool (Claude, Codex, etc.).

    Returns a list of context strings covering:
    - Branch-aware journal context
    - Open PR status
    - Recent journal entries
    - Knowledge nodes
    - Pending reminders
    - Pending contradictions
    - Channel unread summary
    - Pending directives

    This is the shared core used by both cmd_hook (Claude SessionStart)
    and cmd_startup (Codex / tool-agnostic startup). Side effects like
    background indexing, archiving, and enrichment are NOT included here;
    those belong in cmd_hook which runs inside Claude's hook lifecycle.

    With *reminders_to_mark* the pending reminders are read, not taken out: they are put in that list, for the
    caller to mark with reminders.mark_written once its text is written out. Without it they are taken out here.
    """
    continuity_lines: list[str] = []
    lines: list[str] = []
    journal_lines: list[str] = []
    compaction_line: str | None = None
    latest_authored_journal_timestamp: str | None = None
    authored_entries: list = []

    # 1. Branch-aware context
    try:
        from synapt.recall.journal import _get_branch
        branch = _get_branch(str(project))
        if branch and branch not in ("main", "master"):
            from synapt.recall.journal import _read_all_entries, _journal_path
            all_entries = []
            # Ambient (None): the wake must read the SAME journal store the
            # session's own recall/journal verbs read -- workspace-aware via
            # GRIPSPACE_ROOT -- not the cwd. An explicit project=cwd suppresses
            # the env override (the deliberate export/import --path contract) and
            # reads a blank/wrong store when cwd != workspace (dual-use wake fix).
            # `project` still drives the branch legs below, which ARE cwd facts.
            jf = _journal_path()
            if jf.exists():
                all_entries.extend(_read_all_entries(jf))
            branch_entries = [e for e in all_entries if e.branch == branch]
            if branch_entries:
                latest = sorted(branch_entries, key=lambda e: e.timestamp)[-1]
                if latest.focus:
                    continuity_lines.append(f"Branch context ({branch}): {latest.focus}")
                    if latest.decisions:
                        continuity_lines.append(f"  Decisions: {'; '.join(latest.decisions[:3])}")
                    if latest.next_steps:
                        continuity_lines.append(f"  Next steps: {'; '.join(latest.next_steps[:3])}")
    except Exception:
        pass

    # 2. Open PR status for current branch
    try:
        from synapt.recall.journal import _get_branch
        branch = _get_branch(str(project))
        if branch and branch not in ("main", "master"):
            import subprocess as _sp
            # gh sends a usage event of its own unless it is turned off; the
            # person did not ask for one here. A value they set themselves stays.
            gh_env = dict(os.environ)
            gh_env.setdefault("GH_TELEMETRY", "false")
            pr_result = _sp.run(
                [program("gh"), "pr", "list", "--head", branch, "--state", "open",
                 "--json", "number,title,reviews,url", "--limit", "1"],
                capture_output=True, text=True, timeout=10, env=gh_env,
                cwd=checkout_holding(project),  # gh asks git, in the folder gh is started in
            )
            if pr_result.returncode == 0 and pr_result.stdout.strip() not in ("", "[]"):
                import json as _json
                prs = _json.loads(pr_result.stdout)
                for pr in prs:
                    n_reviews = len(pr.get("reviews", []))
                    continuity_lines.append(f"Open PR: #{pr['number']} -- {pr['title']} ({n_reviews} review(s))")
    except Exception:
        pass

    # 3. Journal entries. The read is bounded, so its omissions are part of
    # the result rather than an invisible implementation detail.
    try:
        from synapt.recall.journal import _read_all_entries, _journal_path, _dedup_entries
        from synapt.recall.journal import format_for_session_start, newer_journal_elsewhere, newer_journal_line
        # Ambient (None): resolve the session-consistent journal store, not cwd
        # (see the branch-context leg above; dual-use wake fix).
        jf = _journal_path()
        if jf.exists():
            all_entries = _dedup_entries(_read_all_entries(jf))
            rich = [e for e in all_entries if e.has_rich_content()]
            rich.sort(key=lambda e: e.timestamp, reverse=True)
            shown_entries = rich[:_WAKE_JOURNAL_ENTRY_LIMIT]
            journal_lines.append(
                "Journal read: "
                + json.dumps(
                    {
                        "shown": len(shown_entries),
                        "withheld": len(rich) - len(shown_entries),
                        "oldest_shown_at": (
                            shown_entries[-1].timestamp if shown_entries else None
                        ),
                    },
                    separators=(",", ":"),
                )
            )
            # A files-only authored checkpoint still supersedes an older raw
            # transcript tail even though it is not rich enough to render.
            authored = [
                entry for entry in all_entries
                if not entry.auto and entry.has_content()
            ]
            authored.sort(key=lambda entry: entry.timestamp, reverse=True)
            authored_entries = list(authored)
            if authored:
                latest_authored_journal_timestamp = authored[0].timestamp
            for entry in shown_entries:
                journal_lines.append(format_for_session_start(entry))
            newer = newer_journal_line(newer_journal_elsewhere(
                jf, shown_entries[0].timestamp if shown_entries else None
            ))
            if newer:
                journal_lines.append(newer)
        else:
            newer = newer_journal_line(newer_journal_elsewhere(jf, None))
            if newer:
                journal_lines.append(newer)
    except Exception:
        pass

    # 4. Latest runtime-authored compaction handoff. This sidecar is refreshed
    # by transcript indexing, so startup remains O(1) in transcript size.
    try:
        from synapt.recall.compaction import (
            format_agent_compaction_directive,
            format_compaction_summary,
            latest_agent_compaction_directive,
            latest_compaction_summary,
        )
        agent_id = os.environ.get("SYNAPT_AGENT_ID")
        agent_name = (
            os.environ.get("SYNAPT_AGENT_NAME") or os.environ.get("AGENT_NAME")
        )
        summary = None
        directive = latest_agent_compaction_directive(project, agent_name)
        if agent_id and directive:
            compaction_line = format_agent_compaction_directive(directive)
        else:
            summary = latest_compaction_summary(project, agent_id=agent_id)
        if not compaction_line and summary:
            compaction_line = format_compaction_summary(summary)
    except Exception:
        pass

    # 5a. Unclean end: the newest PREVIOUS transcript has no journal within
    # the grace window and no SessionEnd checkpoint of its own. A crash runs
    # no SessionEnd, so the checkpoint on disk (if any) is some other
    # session's; without this block that other tail renders as the bridge and
    # nothing says hours of work have no record (measured 2026-08-31). The
    # block carries the crashed session's OWN bounded tail and leads the wake.
    try:
        from synapt.recall.resume import format_unclean_end, gather_unclean_end

        # Exclusion is a call-site guarantee: a caller that cannot name the
        # session that is starting must not publish this verdict, or the wake
        # reports itself (the generic `synapt recall startup` path, Atlas r1).
        found = None
        if current_session_id:
            found = gather_unclean_end(
                project,
                exclude_session_id=current_session_id,
                authored=authored_entries,
            )
        if found:
            tail = None
            try:
                from synapt.checkpoint import capture_checkpoint

                tail = capture_checkpoint({
                    "transcript_path": str(found.transcript_path),
                    "session_id": found.session_id,
                    "cwd": str(project),
                    "hook_event_name": "SessionStart",
                    "reason": "unclean-end",
                })
            except Exception:
                tail = None
            continuity_lines.insert(0, format_unclean_end(found, tail))
    except Exception:
        pass

    # 5b. Transcript gap: what was typed to this desk in the sessions before
    # this one, read from the live transcripts, which the index can lag by
    # hours. Unlike the O(1) blocks above, this reads each session in the gap
    # in full: O(transcript size), measured 0.42 s for 55 MB. Like 5a, it runs only when the caller names the session that is
    # starting (exclusion by identity), and it renders only when an earlier
    # session sits in the gap. Bounded per session to fit the wake's
    # transcript_gap cap (session_start); the render says what it withheld and
    # how to read all of it.
    try:
        if current_session_id:
            from synapt.recall.resume import (
                GAP_DEFAULT_HOURS,
                GAP_HIDE_ENV,
                _timestamp_epoch,
                caller_transcripts,
                format_transcript_gap,
                gap_hide_pattern,
                gather_transcript_gap,
            )
            import time as _time

            if latest_authored_journal_timestamp and _timestamp_epoch(latest_authored_journal_timestamp):
                gap_since = _timestamp_epoch(latest_authored_journal_timestamp)
                gap_source = "the newest authored journal"
            else:
                gap_since = _time.time() - GAP_DEFAULT_HOURS * 3600
                gap_source = f"no authored journal, so the last {GAP_DEFAULT_HOURS}h"
            gap = gather_transcript_gap(
                caller_transcripts(project),
                since=gap_since,
                since_source=gap_source,
                hide=gap_hide_pattern(os.environ.get(GAP_HIDE_ENV)),
                live_session_id=current_session_id,
            )
            # A clean end still writes after its own journal (the session goes on
            # a little), so a gap with sessions but nothing typed is not news.
            if any(sess.messages or sess.files_written for sess in gap.sessions):
                position = 1 if continuity_lines and continuity_lines[0].startswith("UNCLEAN END") else 0
                continuity_lines.insert(
                    position, format_transcript_gap(gap, max_chars=300, max_messages=6)
                )
    except Exception:
        pass

    # 5. Raw SessionEnd recovery checkpoint, but only while it is newer than
    # the latest authored journal. Once an authored handoff catches up, it is
    # authoritative and the raw tail disappears from startup.
    try:
        from synapt.checkpoint import (
            format_checkpoint,
            is_newer_than,
            read_checkpoint,
        )
        checkpoint = read_checkpoint(project)
        if checkpoint and is_newer_than(checkpoint, latest_authored_journal_timestamp):
            continuity_lines.append(format_checkpoint(checkpoint))
    except Exception:
        pass

    # Raw current-facing evidence must survive the startup byte budget before
    # older authored history. The compaction handoff follows it, then journals.
    if compaction_line:
        continuity_lines.append(compaction_line)
    continuity_lines.extend(journal_lines)

    # 6. Knowledge nodes
    try:
        from synapt.recall.knowledge import _knowledge_path, format_knowledge_for_session_start, with_corrections
        kn_text = format_knowledge_for_session_start(with_corrections(_knowledge_path(), project_index_dir(None)))
        if kn_text:
            lines.append(kn_text)
    except Exception:
        pass

    # 7. Pending reminders
    try:
        from synapt.recall.reminders import (
            RemindersUnreadable, get_pending, pop_pending, said_for_failure, format_for_session_start as fmt_reminders,
        )
        try:
            if reminders_to_mark is None:
                pending = pop_pending()
            else:
                pending = get_pending()
                reminders_to_mark.extend(pending)
        except (RemindersUnreadable, OSError) as exc:
            pending = []
            lines.append(f"Reminders: {said_for_failure(exc)}")
        if pending:
            lines.append(fmt_reminders(pending))
    except Exception:
        pass

    # 8. Pending contradictions
    try:
        from synapt.recall.server import format_contradictions_for_session_start
        contradictions_text = format_contradictions_for_session_start()
        if contradictions_text:
            lines.append(contradictions_text)
    except Exception:
        pass

    # 9. Channel unread summary
    try:
        from synapt.recall.channel import channel_join, channel_unread, channel_read
        role = "agent" if os.environ.get("SYNAPT_AGENT_ID") else "human"
        channel_join("dev", role=role)
        counts = channel_unread()
        if counts:
            unread_parts = [f"#{ch}: {n}" for ch, n in sorted(counts.items()) if n > 0]
            if unread_parts:
                lines.append(f"Channel: {', '.join(unread_parts)} unread")
            total_unread = sum(counts.values())
            if total_unread > 0:
                # A quiet night reads five messages in full. A backlog reads
                # one line per message up to thirty, so the wake covers what
                # happened rather than the three newest posts (2026-08-31:
                # eleven unread, three rendered, the two verdicts that
                # mattered withheld).
                if total_unread > 5:
                    summary = channel_read(
                        "dev", limit=min(total_unread, 30), show_pins=False, detail="min",
                    )
                else:
                    summary = channel_read("dev", limit=total_unread, show_pins=False)
                if summary:
                    lines.append(f"\nRecent #dev messages:\n{summary}")
    except Exception:
        pass

    # 10. Pending directives
    try:
        from synapt.recall.channel import check_directives
        directives = check_directives()
        if directives:
            lines.append(f"\nPending directives:\n{directives}")
    except Exception:
        pass

    return (continuity_lines if include_continuity else []) + lines


def _gripspace_root(project: Path) -> Path:
    """Return the configured or nearest gripspace root, or project."""
    env_root = os.environ.get("GRIPSPACE_ROOT")
    if env_root:
        root = Path(env_root).expanduser()
        if (root / ".gitgrip").is_dir():
            return root

    root = project
    while root != root.parent:
        if (root / ".gitgrip").is_dir():
            return root
        root = root.parent
    return project


def _agent_startup_config(project: Path, agent_name: str) -> dict[str, object]:
    """Load the current agent's startup config from .gitgrip/agents.toml."""
    if not agent_name:
        return {}

    agents_toml = _gripspace_root(project) / ".gitgrip" / "agents.toml"
    if not agents_toml.exists():
        return {}

    try:
        try:
            import tomllib
        except ImportError:
            import tomli as tomllib  # type: ignore[no-redef]
        with open(agents_toml, "rb") as f:
            cfg = tomllib.load(f)
    except Exception:
        return {}

    agent_cfg = cfg.get("agents", {}).get(agent_name, {})
    spawn_cfg = cfg.get("spawn", {})
    if not isinstance(agent_cfg, dict):
        return {}

    merged: dict[str, object] = {}
    if isinstance(spawn_cfg, dict):
        merged["channel"] = spawn_cfg.get("channel")
    merged.update(agent_cfg)
    return merged


def _detect_startup_tool(agent_cfg: dict[str, object]) -> str:
    """Detect whether startup text is being read by Codex or Claude."""
    explicit = os.environ.get("SYNAPT_TOOL") or os.environ.get("AGENT_TOOL")
    if explicit:
        return explicit.strip().lower()

    if os.environ.get("CODEX_THREAD_ID") or os.environ.get("CODEX_CI"):
        return "codex"

    configured = agent_cfg.get("tool")
    if isinstance(configured, str) and configured.strip():
        return configured.strip().lower()

    return "claude"


def _dev_loop_activation_prompt(project: Path) -> str | None:
    """Return a runtime-appropriate session-start prompt."""
    agent_name = os.environ.get("AGENT_NAME", "")
    if not agent_name:
        return None

    agent_cfg = _agent_startup_config(project, agent_name)
    channel = (
        os.environ.get("SYNAPT_CHANNELS", "").split(",", 1)[0].strip()
        or str(agent_cfg.get("channel") or "dev")
    )
    tool = _detect_startup_tool(agent_cfg)

    if tool == "codex":
        return (
            f"SessionStart:startup context loaded: Agent {agent_name} — join #{channel} "
            f"once with recall_channel if channel context is needed. The dev-loop is "
            f"deprecated for Codex because Codex has no CronCreate or async self-wake; "
            f"do not emulate a monitoring loop with sleeps or periodic self-polling. "
            f"Use the startup context to choose the next concrete task."
        )

    # No resume is performed here, so the label does not claim one. The prior
    # text read "SessionStart:resume hook success", which announced a handoff
    # the hook never carried out -- a label is not a mechanism, and this one
    # survived truncation more reliably than the context it mislabelled.
    #
    # The monitoring loop is likewise removed rather than reworded: a
    # cadence-poll spends context re-reading unchanged state, and an agent
    # that waits to be prompted does not need one.
    # Claude CAN self-wake where Codex cannot, which is why this instruction
    # had to be retired deliberately instead of falling away on its own.
    return (
        f"SessionStart:startup context loaded: Agent {agent_name} — join "
        f"#{channel} once with recall_channel if channel context is needed. "
        f"Do NOT create a cron loop or poll on a cadence: the monitoring "
        f"loop is deprecated. Wait to be prompted, and notify your "
        f"coordinator when a task completes. Prefer doing needed work over "
        f"reporting that work exists."
    )


def _print_facts_on_any_terminal() -> None:
    """Print a letter the terminal cannot show as its escape, such as \\u2192 for an arrow, and do not stop on it."""
    reconfigure = getattr(sys.stdout, "reconfigure", None)  # a stream that a caller put there may have none
    if reconfigure is not None:
        reconfigure(errors="backslashreplace")


def _write_stdout_as_utf8() -> None:
    """Make stdout UTF-8, which the context for an agent is written, counted and read in.

    On Windows a pipe takes the code page of the machine, and one sign that is not in it, such as the arrow
    in the head line of a wake, ended the whole command. What UTF-8 cannot hold, half a surrogate pair, is
    replaced.
    """
    reconfigure = getattr(sys.stdout, "reconfigure", None)  # a stream that a caller put there may have none
    if reconfigure is not None:
        reconfigure(encoding="utf-8", errors="replace")


def cmd_startup(args: argparse.Namespace) -> None:
    """Generate startup context for any tool (Codex, Claude, etc.).

    Prints the same context that Claude gets via SessionStart hooks,
    enabling Codex and other tools to achieve startup parity.

    Usage:
        synapt recall startup              # context for cwd
        synapt recall startup --compact    # single-line summary
        synapt recall startup --json       # machine-readable output
    """
    _write_stdout_as_utf8()
    project = working_folder()

    # Optional: compact journal before surfacing (same as SessionStart)
    try:
        from synapt.recall.journal import compact_journal
        compact_journal()
    except Exception:
        pass

    # The runtime that is starting names itself in its env (Claude Code:
    # CLAUDE_CODE_SESSION_ID, Codex: CODEX_THREAD_ID). Without it the wake
    # cannot exclude the live transcript and does not judge an unclean end.
    current_session_id = (
        os.environ.get("CLAUDE_CODE_SESSION_ID")
        or os.environ.get("CODEX_THREAD_ID")
        or os.environ.get("SYNAPT_SESSION_ID")
        or None
    )
    reminders: list = []
    context_lines = generate_startup_context(project, current_session_id=current_session_id,
                                             reminders_to_mark=reminders)

    if not context_lines:
        if getattr(args, "json", False):
            print("{}")
        return

    if getattr(args, "json", False):
        import json
        written = "\n".join(context_lines)  # looked through for the reminders before JSON escapes their letters
        print(json.dumps({"context": written}, indent=2), flush=True)
    elif getattr(args, "compact", False):
        # The compact form is embedded directly into a runtime prompt. Give it
        # a source-aware budget before flattening: its own 24,000, as its
        # runtime never had the limit a Claude Code hook has;
        # flattening an unbounded context merely turns the overflow into one
        # enormous logical line and can bury the current assignment.
        from synapt.recall.session_start import render_wake, WAKE_BUDGET_BYTES

        rendered = render_wake(context_lines, source="startup", budget=WAKE_BUDGET_BYTES)
        parts = [line.strip() for line in rendered.splitlines() if line.strip()]
        compact = " | ".join(parts)
        # ``render_wake`` budgets its newline-delimited bytes. Replacing every
        # newline with a three-byte separator can expand the final transport,
        # and ``print`` adds one more byte. Enforce the promise on the bytes the
        # runtime actually receives.
        if len(compact.encode("utf-8")) + 1 > WAKE_BUDGET_BYTES:
            suffix = " … (compact output clipped)"
            room = WAKE_BUDGET_BYTES - 1 - len(suffix.encode("utf-8"))
            compact = (
                compact.encode("utf-8")[:room]
                .decode("utf-8", errors="ignore")
                .rstrip()
                + suffix
            )
        written = compact
        print(written, flush=True)
    else:
        written = "\n".join(context_lines)
        print(written, flush=True)
    # As the hook: only a reminder in what was written out is shown.
    try:
        from synapt.recall.reminders import mark_written
        mark_written(reminders, written)
    except Exception:
        pass


def cmd_grep_intercept(args: argparse.Namespace) -> None:
    """Emit advisory recall context for a Claude Code PreToolUse event."""
    from synapt.integrations.grep_intercept import (
        GrepInterceptConfig,
        build_pretooluse_output,
    )

    try:
        payload = json.load(sys.stdin)
    except (json.JSONDecodeError, OSError):
        return
    if not isinstance(payload, dict):
        return
    # This command is a JSON hook protocol. Index-load diagnostics belong to
    # interactive commands, not to the hook's stderr channel. Logging handlers
    # may retain the original stderr object, so redirecting stderr is not enough.
    previous_logging_disable = logging.root.manager.disable
    logging.disable(logging.CRITICAL)
    try:
        output = build_pretooluse_output(
            payload,
            config=GrepInterceptConfig(
                enabled=True,
                timeout_ms=max(1, args.timeout_ms),
            ),
        )
    finally:
        logging.disable(previous_logging_disable)
    if output is not None:
        print(json.dumps(output, separators=(",", ":")))


def _session_start_continuity_allowed(source: str) -> bool:
    """Return whether SessionStart should inject recovery context.

    A compaction start is always a no-op because the runtime has already
    carried the live context forward.  The remaining sources are governed by
    the user's continuity policy.  ``automatic`` deliberately respects
    ``/clear`` as an intent boundary.
    """
    source = (source or "startup").strip().lower()
    if source == "compact":
        return False

    from synapt.recall.config import load_config

    mode = load_config().get_session_start_continuity()
    if mode == "off":
        return False
    if mode == "explicit":
        return source == "resume"
    if mode == "automatic":
        return source in {"startup", "resume", "fork"}
    return True


def _compact_matcher_notice() -> str | None:
    """One line when the installed SessionStart hook does not run after a compaction, else None.

    Installs made before the start after a compaction showed anything carry a matcher without
    ``compact``. Re-running setup moves the command to the new matcher; a hook never edits the
    user's settings itself, so it only says so. Read only, and silent on anything it cannot read.
    """
    tail = _hook_tail(str(_GLOBAL_HOOKS["SessionStart"]["command"]))  # setup writes synapt's absolute path
    try:
        settings = json.loads((Path.home() / ".claude" / "settings.json").read_text(encoding="utf-8"))
        groups = settings.get("hooks", {}).get("SessionStart", [])
        ours = [
            str(group.get("matcher") or "")
            for group in groups if isinstance(group, dict)
            for hook in group.get("hooks", []) or []
            if isinstance(hook, dict) and _hook_tail(str(hook.get("command", ""))) == tail
        ]
    except Exception:
        return None
    # An empty matcher runs on every source, compact included.
    if not ours or any(m == "" or "compact" in m.split("|") for m in ours):
        return None
    return ("INFO: after a compaction the session start does not run, so what was said just before it "
            "is not shown; to fix: synapt recall setup --install-hooks")


def _spawn_session_start_catchup(project: Path) -> bool:
    """Start the one detached maintenance worker, if transcripts exist."""
    import subprocess

    if not project_transcript_dirs(project):
        return False
    subprocess.Popen(
        own_python("synapt.recall.cli", "catchup", "--no-build"),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    return True


def cmd_hook(args: argparse.Namespace) -> None:
    """Versioned hook handler — replaces shell scripts.

    Called directly from Claude Code hooks config:
        "command": "synapt recall hook session-start"
    """
    _write_stdout_as_utf8()
    # Read the hook payload (JSON on stdin). SessionStart carries ``source``:
    # "startup" | "resume" | "clear" | "compact" | "fork". It used to be
    # drained and discarded; it is the one field that says WHY we are waking.
    payload: dict = {}
    try:
        raw = sys.stdin.read()
        parsed = json.loads(raw) if raw and raw.strip() else {}
        payload = parsed if isinstance(parsed, dict) else {}
    except Exception:
        payload = {}

    event = args.event

    if event == "session-start":
        source = str(payload.get("source") or "startup").strip().lower()
        if source == "compact":
            _compact_start_hook(payload)
            return

    include_continuity = True
    if event == "session-start":
        include_continuity = _session_start_continuity_allowed(source)

    # Opt-out check: a no-auto-capture from the working folder up to the checkout's top, or in the store in use.
    # Said, not silent: session start prints one line and nothing else, and writes nothing.
    # It is also the first word about the store: a refused one is said where the session sees it.
    try:
        stop = capture_stop()
        if stop is None and event == "precompact":
            # It keeps the chats of the project the session started in, so a no there holds wherever the session
            # stands now.
            stop = capture_stop(_precompact_project(payload))
    except NotAllowed as exc:
        print(f"WARNING: {exc}", file=sys.stdout if event == "session-start" else sys.stderr)
        return
    if stop is not None:
        if stop.unreadable:
            print(stop.line(), file=sys.stderr)
        if event == "session-start":
            print(stop.line())
        return

    if event == "session-start":
        # INVARIANT: this branch does O(1) work in transcript and index size,
        # prints inside a fixed byte budget, and records its own run.
        #
        # Why (2026-08-25, Ref #856, #119): the archive + journal catch-up
        # that used to run here first was O(archive) — 5.5 minutes on one
        # machine — so the hook was killed at the 60s timeout and emitted
        # NOTHING. A timed-out hook's output is discarded, not truncated, and
        # no signal anywhere said so. Every O(n) job now lives in `catchup`,
        # spawned detached; this branch prints from existing state only.
        from synapt.recall.session_start import (
            CLIENT_HOOK_LIMIT_CHARS, WAKE_BUDGET_CHARS, HookRun, chars, client_shown, render_wake,
        )

        source = str(payload.get("source") or "startup").strip().lower()
        run = HookRun("session-start", source)
        warning = run.begin()
        project = working_folder()
        banners: list[str] = []

        # 0. Stale MCP server warning — surface prominently so agent acts (#428)
        with run.phase("version_check"):
            try:
                from synapt.recall.server import _check_version_stale
                stale_warning = _check_version_stale()
                if stale_warning:
                    banners.append(
                        f"WARNING: {stale_warning}\n"
                        "Call recall_reload to restart the MCP server with the latest code."
                    )
            except Exception:
                pass

        # 0b. Provenance line, unconditional: a version match does not
        # prove the same code ran -- an editable
        # install's linked worktree can be silently repointed while the
        # declared version stays put. This has to run every time, not only
        # on a version mismatch, because the mismatch check can't see a
        # repoint that happens to land on the same version.
        with run.phase("provenance"):
            try:
                from synapt.recall.server import _resolved_provenance_line
                banners.append(_resolved_provenance_line())
            except Exception:
                pass

        # 1. ONE detached process for archive, journal catch-up, and journal
        #    compaction. The incremental build and enrich tail is deferred to
        #    explicit maintenance, so a session start cannot launch it.
        with run.phase("spawn_catchup"):
            try:
                if _spawn_session_start_catchup(project):
                    banners.append(
                        "INFO: session-start catchup deferred the incremental build; "
                        "archive and journal maintenance continue."
                    )
            except Exception:
                banners.append("WARNING: could not spawn `synapt recall catchup`; index and journal will not update this session.")

        with run.phase("deferral_notice"):
            try:
                from synapt.recall.build_deferrals import deferral_notice
                _idx = project_index_dir(project)
                notice = _deferral_notice_for_index(_idx, own_store=True)
                if notice:
                    banners.append(f"INFO: {notice}")
            except Exception:
                pass

        with run.phase("root_file_notice"):
            try:
                from synapt.recall.core import unfollowed_root_file
                line = unfollowed_root_file()
                if line:
                    banners.append(f"WARNING: {line}")
            except Exception:
                pass

        with run.phase("sync_refused_notice"):
            try:
                from synapt.recall.archive import SYNC_REFUSED_FILE, load_sync_config
                note = project_data_dir(project) / SYNC_REFUSED_FILE
                if note.exists() and load_sync_config(project).get("sync", {}).get("auto_sync"):
                    # Not its text: the file stands in the project, so its words may be somebody else's.
                    banners.append("WARNING: the last sync of this project was refused and nothing was sent. For the "
                                   "reason, and to make this line go away, run: synapt recall sync push")
            except Exception:
                pass

        with run.phase("compact_matcher_notice"):
            notice = _compact_matcher_notice()
            if notice:
                banners.append(notice)

        with run.phase("earlier_store_notice"):
            try:
                from synapt.recall.core import _import_leftovers, _is_initialized_store
                store = project_data_dir(project)
                earlier = _import_leftovers(store)[0]
                if earlier and not _is_initialized_store(store):
                    banners.append(f"INFO: this store is empty. An earlier one is at {', '.join(map(str, earlier.values()))}")
            except Exception:
                pass
            try:
                from synapt.recall.core import other_store_notices
                banners.extend(other_store_notices(project_data_dir(project)))
            except Exception:
                pass

        # 2. Compact journal (dedup + sort) before surfacing context. Cheap
        #    (tens of ms on a 5 MB journal) and it keeps the read consistent.
        with run.phase("compact_journal"):
            try:
                from synapt.recall.journal import compact_journal
                removed = compact_journal()
                if removed:
                    print(f"  Journal: compacted ({removed} duplicate(s) removed)", file=sys.stderr)
            except Exception:
                pass

        # 3. Surface startup context from EXISTING state (shared with
        #    cmd_startup for Codex parity) ...
        reminders: list = []
        with run.phase("context"):
            lines = generate_startup_context(
                project,
                include_continuity=include_continuity,
                current_session_id=str(payload.get("session_id") or "") or None,
                reminders_to_mark=reminders,
            )

        # 5. Dev-loop activation prompt — deterministic hook replaces
        #    unreliable skill auto-activation (~20%). The agent reads this
        #    system reminder as its startup instruction; it does not start
        #    a monitoring loop. It is printed after the wake on the same
        #    stdout, which the client measures whole, so the wake leaves it room.
        after = ""
        try:
            prompt = _dev_loop_activation_prompt(project)
            if prompt:
                after = f"\n{prompt}\n"
        except Exception:
            pass  # Loop activation is non-critical
        budget = min(WAKE_BUDGET_CHARS, CLIENT_HOOK_LIMIT_CHARS - chars(after))
        if budget < WAKE_BUDGET_CHARS // 2:  # a prompt that long would starve the wake, which matters more
            after, budget = "", WAKE_BUDGET_CHARS

        # 4. ... rendered inside the character budget, head line first, full
        #    text on disk with a pointer.
        with run.phase("render"):
            text = render_wake(lines, source=source, run=run,
                               warning=warning, banners=banners, budget=budget)
        sys.stdout.write(text)
        sys.stdout.flush()
        if after:
            sys.stdout.write(after)
            sys.stdout.flush()
        # Only a reminder in the part the client shows is shown: one the clip withheld, or one past a preview,
        # stays for the next session.
        try:
            from synapt.recall.reminders import mark_written
            mark_written(reminders, client_shown(text + after))
        except Exception:
            pass

        run.finish(output_bytes=len(text.encode("utf-8")) + len(after.encode("utf-8")))

    elif event == "session-end":
        # 1. Archive transcripts locally
        cmd_archive(argparse.Namespace())

        # 2. Write auto-extracted journal entry
        cmd_journal(argparse.Namespace(read=False, write=True, list=False, show=None,
                                       focus=None, done=None, decisions=None, next=None))

        # 3. Leave channel
        try:
            from synapt.recall.channel import channel_leave
            channel_leave("dev", reason="session ended")
        except Exception:
            pass  # Channel is non-critical

    elif event == "precompact":
        # The project is where the session started (CLAUDE_PROJECT_DIR), else the payload's folder; the
        # process folder follows a `cd`, and from a subfolder the hook used to rebuild nothing and leave no row.
        # Everything it prints goes to stderr: the client hands PreCompact stdout to its summarizer as
        # instructions.
        with contextlib.redirect_stdout(sys.stderr):
            _precompact_hook(args, payload)

    elif event == "check-directives":
        # Fast path: check for unread directives targeted at this agent.
        # Output goes to stdout → appears as system reminder in context.
        # Empty output = invisible (no noise when nothing pending).
        try:
            from synapt.recall.channel import check_directives
            output = check_directives()
            if output:
                print(output)
        except Exception:
            pass  # Never block a tool call for channel issues


def _compact_start_hook(payload: dict) -> None:
    """The start after a compaction: what was said before it, and one row in the run log.

    The runtime carried its summary across the compaction, not the words. Show what was said before it,
    read back from the client's own chat file, and nothing else: no recall state, no wake, no
    maintenance. The policy "off" silences it. Each start leaves exactly one row (counts, or the reason
    there was nothing, or that it failed; never the chat's text), because "did it run, and what did it
    give" could not be answered from any file.
    """
    import time

    from synapt.recall.session_start import _append_record, _now_iso, chars, hook_run_log_path

    t0 = time.monotonic()
    codex = _detect_startup_tool({}) == "codex"
    row: dict = {"chat_id": str(payload.get("session_id") or ""), "client": "codex" if codex else "claude"}
    text = ""
    try:
        transcript = str(payload.get("transcript_path") or "")
        from synapt.recall.config import load_config
        if load_config().get_session_start_continuity() == "off":
            row["reason"] = "off"
        elif not transcript:
            row["reason"] = "no_chat_path"
        else:
            from synapt.recall.compact_start import before_compaction
            text, counts = before_compaction(transcript, codex=codex)
            row.update(counts)
    except Exception as exc:
        print(f"[session-start] could not read the chat file: {exc.__class__.__name__}", file=sys.stderr)
        row.update(status="failed", error=exc.__class__.__name__)
    sys.stdout.write(text)
    sys.stdout.flush()
    row.setdefault("status", "nothing" if row.get("reason") else "completed")
    row.update(chars=chars(text), total_s=round(time.monotonic() - t0, 3))
    try:
        _append_record(hook_run_log_path(), {"event": "session-start", "source": "compact",
                                             "status": row.pop("status"), "finished": _now_iso(),
                                             "pid": os.getpid(), **row})
    except Exception as exc:  # the block is out already; a log that refuses is said, and the start ends well
        print(f"[session-start] no run row written: {exc.__class__.__name__}", file=sys.stderr)


def _precompact_project(payload: dict) -> Path:
    """The folder a PreCompact hook works for: where the session started, else the payload's, else this one."""
    for named in (os.environ.get("CLAUDE_PROJECT_DIR"), payload.get("cwd")):
        if named and Path(str(named)).is_dir():
            return _WorkingFolder(Path(str(named))).resolve()
    return working_folder()


def _precompact_hook(args: argparse.Namespace, payload: dict) -> None:
    """The PreCompact rebuild, gated on host memory, then the interim journal write."""
    project = _precompact_project(payload)
    # The run record: one `started` row and one `completed` (or `failed`) row in hook-runs.jsonl, carrying
    # what the memory gate said, the phase timings and the process peak RSS. Before this a precompact that
    # PASSED the gate left no trace at all (only a refusal wrote a row, to build-deferrals.jsonl), so "did the
    # gate run on that hook, and how large did it get" could not be answered. It changes nothing the hook does
    # or prints: a previous run that never finished is recorded on the new row, not printed.
    from synapt.recall.session_start import HookRun
    run = None
    _previous_unfinished = None
    gate_fields: dict = {}
    try:
        if project_transcript_dirs(project):
            # The record sits in the PROJECT's store, beside build-deferrals.jsonl and the index, so the
            # three evidence files of one run stay together. HookRun's default path is the ambient one
            # (SYNAPT_RECALL_ROOT / GRIPSPACE_ROOT first), which can name a different store than the
            # project this hook runs in. A run with nothing to rebuild leaves no row, as before.
            run = HookRun("precompact", "hook", log_path=project_data_dir(project) / "hook-runs.jsonl")
            _previous_unfinished = run.begin()
            precompact_index_dir = project_index_dir(project)
            # recall#1123 hardening: same invariant assertion as cmd_build --
            # index_dir is derived FROM project here, so a live refusal would
            # mean a future change gave this branch its own ambient index
            # resolution.
            _refuse_if_index_disagrees_with_source(args, precompact_index_dir, project)
            _configure_codex_cwd_cache(precompact_index_dir)
            # The rebuild is the memory consumer here (measured at 1.58 GB in 2.5
            # minutes, which took free+inactive to 3.63 GB and held off another
            # build), so it is gated on host memory and limited to one host-wide,
            # the same way cmd_catchup gates its tail. The journal write below is
            # deliberately OUTSIDE both gates: crash-recovery state is why this
            # hook exists, so it must survive a refusal.
            with run.phase("gate"):
                verdict, numbers = _host_memory_verdict()
            gate_fields["gate_verdict"], gate_fields["gate_numbers"] = verdict, numbers
            if verdict == "refuse":
                # The origin travels on the REFUSE line, and only there: a deferred user needs
                # to know WHERE to change the number, and a pass has nothing to change. It is
                # the NOTE when there is one, because a REJECTED setting returns source
                # "default", so printing the source alone would tell the reader the least at
                # exactly the moment they need the most.
                _floor, _source, _note = _resolve_build_min_free_gb()
                print(f"[precompact] rebuild skipped: memory gate REFUSE ({numbers}; "
                      f"{_note or f'floor from {_source}'})",
                      file=sys.stderr)
                from synapt.recall.build_deferrals import record_deferral
                record_deferral(project_data_dir(project), "precompact", numbers)
            else:
                if verdict == "cannot_measure":
                    print(f"[precompact] memory gate could not measure ({numbers}); "
                          "rebuilding, because an unreadable instrument is not a "
                          "memory verdict", file=sys.stderr)
                with run.phase("lock"):
                    host_fd = _acquire_build_lock(
                        _host_synapt_dir(), timeout=0, name=_HOST_BUILD_LOCK
                    )
                if host_fd is None:
                    print(f"[precompact] rebuild skipped: {_HOST_BUILD_LOCK} is held "
                          f"({_build_lock_busy_message(_host_synapt_dir(), name=_HOST_BUILD_LOCK)})",
                          file=sys.stderr)
                else:
                    try:
                        with run.phase("build"):
                            final_index = _archive_and_build(
                                project, use_embeddings=False, incremental=True,
                                copy_budget=(budget := CopyBudget()),
                            )
                            if final_index:
                                stats = final_index.stats()
                                print(f"synapt: rebuilt index ({stats['chunk_count']} chunks)",
                                      file=sys.stderr)
                            _say_what_waits(budget)
                            _sync_after_rebuild(project)
                    finally:
                        _release_build_lock(host_fd)
            # Write an interim journal entry so mid-session state is captured
            # even when SessionEnd never fires (crash, kill, etc.).
            with run.phase("journal"):
                _precompact_journal_write(project)
        else:
            # Nothing to rebuild is an answer, and it is said: a line and a row, never a silent exit.
            print(f"[precompact] no transcripts for {project}; nothing rebuilt", file=sys.stderr)
            try:
                run = HookRun("precompact", "hook", log_path=project_data_dir(project) / "hook-runs.jsonl")
                _previous_unfinished = run.begin()
                gate_fields["skipped"] = "no_transcripts"
            except Exception as exc:  # a store that refuses here is said, and the hook still ends well
                run = None
                print(f"[precompact] no run row written: {sqlite_error_text(exc)}", file=sys.stderr)

        # Heartbeat to keep presence alive
        try:
            from synapt.recall.channel import channel_heartbeat
            channel_heartbeat()
        except Exception:
            pass  # Channel is non-critical
    except BaseException as exc:
        if run is not None:
            run.fail(exc, extra=_precompact_record_fields(gate_fields, _previous_unfinished))
        raise
    if run is not None:
        run.finish(output_bytes=0, extra=_precompact_record_fields(gate_fields, _previous_unfinished))


def _precompact_record_fields(gate_fields: dict, previous_unfinished: "str | None") -> dict:
    """The fields a precompact run adds to its terminal row: what the gate said, the process
    peak RSS (always BYTES, with the unit named in the row so a reader cannot take it for KiB),
    and a previous precompact that never finished, which is recorded here rather than printed."""
    from synapt.recall.session_start import process_peak_rss_bytes

    fields = dict(gate_fields)
    fields["peak_rss_bytes"] = process_peak_rss_bytes()
    fields["peak_rss_unit"] = "bytes"
    if previous_unfinished:
        fields["previous_unfinished"] = previous_unfinished
    return fields


def _precompact_journal_write(project: Path) -> None:
    """Write an auto-extracted journal entry during PreCompact, if not already journaled.

    Unlike the recall_journal MCP tool, this intentionally writes file-list-only
    stubs (entries with only files_modified, no focus/done/decisions) — a file
    list is better than nothing for crash-recovery purposes when context compacts
    mid-session before the user writes a rich entry.

    Reduces the chance of duplicate entries — the dedup check prevents the
    most common case, but concurrent hook invocations (e.g. SessionEnd
    racing with PreCompact) can still produce duplicates that
    compact_journal will clean up on the next build.
    """
    transcript_path = latest_transcript_path(project)
    if not transcript_path:
        return

    session_id = extract_session_id(transcript_path)
    if not session_id:
        return

    # Ambient (None): the PreCompact auto-journal write lands in the same
    # session-consistent store the wake reads (dual-use wake fix; see
    # _journal_unjournaled for the split-store rationale).
    journal_file = _journal_path()
    if session_id in _read_all_session_ids(journal_file):
        logger.debug("PreCompact journal skip — session %s already journaled", session_id[:8])
        return

    try:
        entry = auto_extract_entry(transcript_path=transcript_path, cwd=str(project))
        if entry and entry.has_content():
            # Re-check immediately before writing: auto_extract_entry runs git
            # subprocesses that can take several seconds, creating a wide TOCTOU
            # window where a concurrent SessionEnd hook may have written the entry.
            if session_id in _read_all_session_ids(journal_file):
                logger.debug("PreCompact journal skip (post-extract) — session %s already journaled",
                             session_id[:8])
                return
            append_entry(entry, journal_file)
            print(f"  Journal: interim entry written for session {session_id[:8]}",
                  file=sys.stderr)
    except Exception as exc:
        logger.warning("PreCompact journal write failed: %s", error_trace(exc))


def cmd_install_hook(args: argparse.Namespace) -> None:
    """Install global hooks (SessionStart, SessionEnd, PreCompact)."""
    installed = _install_global_hooks()
    if installed:
        print(f"Installed {installed} hook(s) in ~/.claude/settings.json")
    else:
        print("All hooks already registered in ~/.claude/settings.json")
    print("\nThe synapt index will auto-rebuild on context compaction.")


def _setup_not_done_lines(mcp_done: bool, hooks_done: bool) -> list[str]:
    """What a setup left alone, each with the exact command that does it.

    Setup is local by default: it builds the project index and gitignores .synapt/. The two edits outside the project
    each need their own flag, and this is the one place that says so, for the CLI summary and for recall_setup alike.
    """
    lines = []
    if not mcp_done:
        lines.append(
            "Not done: MCP registration with Claude Code (edits Claude Code's MCP config). "
            "To do it, run in a terminal: synapt recall setup --register-mcp"
        )
    if not hooks_done:
        lines.append(
            "Not done: the three global hooks in ~/.claude/settings.json. "
            "To do it, run in a terminal: synapt recall setup --install-hooks (or call recall_setup(install_hooks=True))"
        )
    return lines


def cmd_setup(args: argparse.Namespace) -> None:
    """Build the project index and gitignore .synapt/. --register-mcp and --install-hooks add the two edits outside it."""
    from synapt.recall.archive import (
        agree_to_upload,
        load_sync_config,
        save_sync_config,
        download_from_hf,
    )

    project = working_folder()
    print(f"[setup] Project: {project}")
    with contextlib.suppress(Exception):
        if (stop := capture_stop()) is not None:
            print(f"[setup] {stop.line()} Setup goes on: a command typed by hand still captures.")
    print()

    register_mcp = bool(getattr(args, "register_mcp", False))
    install_hooks = bool(getattr(args, "install_hooks", False))
    total_steps = 2 + int(register_mcp) + int(install_hooks)

    # First of all: from here on transcripts lie in .synapt/, and a stop in the build must not leave them open to git.
    print(f"[setup] Step 1/{total_steps}: Ensuring .gitignore ...")
    not_ignored = _ensure_gitignore(project, project_data_dir(project))
    if not_ignored:
        print(f"  NOT ignored by git: {not_ignored}.", file=sys.stderr)
    print()

    _configure_codex_cwd_cache(project_index_dir(project))

    # Warn about legacy index
    legacy = _check_legacy_index()
    if legacy:
        print(f"[setup] Note: legacy index found at {legacy}")
        print("[setup] In-project indexes are now used. You can remove the old index with:")
        print(f"  rm -rf {legacy}")
        print()

    step = 2
    mcp_done = False
    hooks_done = False

    # --- 0. Configure sync (if requested) ---
    sync_repo = None
    if args.sync:
        # Parse --sync hf:user/repo or just user/repo
        sync_arg = args.sync
        if sync_arg.startswith("hf:"):
            sync_repo = sync_arg[3:]
        else:
            sync_repo = sync_arg

        config = load_sync_config(project)
        existing_sync = config.get("sync", {})
        config["sync"] = {
            "provider": "hf",
            "repo_id": sync_repo,
            "auto_sync": True,
            "extra_files": existing_sync.get("extra_files", []),
        }
        saved_at = save_sync_config(project, config)
        agree_to_upload(project, sync_repo)
        print(f"[setup] Sync configured: HuggingFace -> {sync_repo}")
        print("  From now on a rebuild uploads new transcripts there by itself. To stop that, set "
              f'"auto_sync" to false in {saved_at}.')

        # Pull from HF first (new machine scenario)
        print(f"[setup] Pulling transcripts from HF ...")
        downloaded = download_from_hf(project, sync_repo)
        if downloaded:
            print(f"  Downloaded {downloaded} transcript(s) from HF")
        else:
            print(f"  No new transcripts from HF")
        print()

    # --- 1. Archive + build index ---
    print(f"[setup] Step {step}/{total_steps}: Archiving transcripts & building index ...")
    step += 1

    transcript_dir = project_transcript_dir(project)
    codex_count = 0
    try:
        from synapt.recall.codex import discover_codex_sessions, list_codex_transcripts
        codex_dir = discover_codex_sessions()
        if codex_dir:
            codex_count = len(list_codex_transcripts(codex_dir, project_dir=project))
            if codex_count:
                print(f"  Found {codex_count} Codex transcript files")
    except Exception:
        codex_count = 0
    if transcript_dir:
        jsonl_count = len(list(transcript_dir.glob("*.jsonl")))
        print(f"  Found {jsonl_count} transcript files at {transcript_dir}")

    # Also count any pre-existing archive transcripts (e.g., from HF pull)
    archive_dir = project_archive_dir(project)
    if archive_dir.exists():
        archive_count = len(list(archive_dir.glob("*.jsonl")))
        if archive_count:
            print(f"  Found {archive_count} archived transcript(s)")

    has_transcripts = bool(transcript_dir) or codex_count > 0 or (archive_dir.exists() and any(archive_dir.glob("*.jsonl")))
    stats = None

    if not has_transcripts:
        for line in chat_folders_left_out(project):
            print(f"  {line}")
        print(f"  No transcripts found yet. Skipping index build.")
        print(f"  Start a Claude Code or Codex session, then run 'synapt init' again to index.")
        # An empty index, so a first search answers "No results found." instead of "no index found".
        from synapt.recall.sharding import is_sharded
        from synapt.recall.storage import RecallDB
        index_dir = project_index_dir(project)
        if not is_sharded(index_dir) and not (index_dir / "recall.db").exists():
            try:
                index_dir.mkdir(parents=True, exist_ok=True)
                RecallDB(index_dir / "recall.db").close()
                print(f"  Created an empty index at {index_dir}; it fills as you save facts and work.")
            except (OSError, sqlite3.Error) as e:
                print(f"  Could not create an empty index at {index_dir} ({sqlite_error_text(e)}); "
                      f"run 'synapt recall build' once there are transcripts.")
        if not args.no_embeddings and not _provider_at_work():
            print(f"  {WORDS_ONLY_SETUP_LINE}")
    else:
        use_emb = not args.no_embeddings
        if use_emb and not _provider_at_work():
            print(f"  {WORDS_ONLY_SETUP_LINE}")
        elif use_emb and not _store_has_embeddings(project):
            print(f"  {_no_embeddings_line()}")
        elif use_emb:
            print("  Computing embeddings ...")

        data_dir = project_data_dir(project)
        if (data_dir / BUILD_RUNNING_FILENAME).exists() and not _build_lock_held(data_dir):
            print("  The last build here did not finish; this one builds on what it left.")
        phases: list[str] = []
        # Incremental, so a second init reads only what changed and keeps what the last build saved.
        final_index = _archive_and_build(
            project,
            use_embeddings=use_emb,
            incremental=True,
            progress=phases.append,
        )

        if final_index:
            _wait_for_embeddings(final_index)
        if final_index and final_index.chunks:
            stats = final_index.stats()
            print(f"  Index saved: {stats['chunk_count']} chunks, {stats['session_count']} sessions")
            if stats.get("date_range"):
                dr = stats["date_range"]
                print(f"  Date range: {dr['earliest'][:10]} to {dr['latest'][:10]}")
        elif phases and phases[-1] in BUILD_NOT_FINISHED:
            print(f"  The build did not finish. {BUILD_NOT_FINISHED[phases[-1]]}")
        else:
            print(f"  No chunks parsed from transcripts. Index not built.")
    print()

    scope = "user" if args.global_scope else "project"

    # --- 2. Register MCP server (only with --register-mcp) ---
    if register_mcp:
        print(f"[setup] Step {step}/{total_steps}: Registering MCP server ...")
        step += 1
        cmd = ["claude", "mcp", "add", "-s", scope, "-t", "stdio", "synapt", "synapt", "server"]
        print(f"  Running: {' '.join(cmd)}  (edits Claude Code's MCP config, scope: {scope})")
        if not shutil.which("claude"):
            print("  Warning: 'claude' CLI not found in PATH. Skipping MCP registration.", file=sys.stderr)
            print("  Register manually: claude mcp add -s user -t stdio synapt synapt server", file=sys.stderr)
        else:
            try:
                result = subprocess.run(
                    [program(cmd[0]), *cmd[1:]], capture_output=True, text=True, timeout=15,
                )
                if result.returncode == 0:
                    mcp_done = True
                    print(f"  Registered MCP server (scope: {scope})")
                else:
                    stderr = result.stderr.strip()
                    if "already exists" in stderr.lower():
                        mcp_done = True
                        print(f"  MCP server already registered (scope: {scope})")
                    else:
                        print(f"  MCP registration returned: {stderr or result.stdout.strip()}")
            except (subprocess.TimeoutExpired, FileNotFoundError) as e:
                print(f"  Warning: MCP registration failed: {e}", file=sys.stderr)
        print()

    # --- 3. Install hooks (only with --install-hooks) ---
    if install_hooks:
        print(f"[setup] Step {step}/{total_steps}: Installing hooks ...")
        step += 1
        exe = _synapt_executable()
        if exe is None:
            print("  Warning: no synapt executable found on PATH, so no hook was written.", file=sys.stderr)
            print("  Hook commands must name an absolute path; install synapt, then run: synapt recall setup --install-hooks",
                  file=sys.stderr)
        else:
            print(f"  Writing 3 hooks to ~/.claude/settings.json; each calls {exe}")
            try:
                installed = _install_global_hooks(exe)
            except HookSettingsError as exc:
                print(f"  Not written: {exc.path} {exc.reason}. Nothing was changed.", file=sys.stderr)
                print("  Fix or move that file, then run: synapt recall setup --install-hooks", file=sys.stderr)
            else:
                hooks_done = True
                if installed:
                    print(f"  Registered {installed} global hook(s) in ~/.claude/settings.json")
                else:
                    print("  Global hooks already registered")
        print()

    # --- 4. Push to HF if sync configured ---
    sync_refused = False
    if sync_repo:
        from synapt.recall.archive import SyncRefused, upload_to_hf
        print("[setup] Pushing to HF ...")
        cfg = load_sync_config(project).get("sync", {})
        extra = cfg.get("extra_files", [])
        try:
            uploaded = upload_to_hf(project, sync_repo, extra_files=extra)
        except SyncRefused as exc:
            sync_refused = True
            print(f"  Sync refused. {exc}", file=sys.stderr)
        else:
            if uploaded:
                print(f"  Uploaded {uploaded} file(s)")
            else:
                print(f"  All files already synced")
        print()

    # --- Summary ---
    print("=" * 50)
    print("  synapt setup complete!")
    index_dir = project_index_dir(project)
    if stats:
        total_size = sum(fp.stat().st_size for fp in index_dir.iterdir() if fp.is_file())
        print(f"  Index:    {index_dir} ({format_size(total_size)})")
        print(f"  Chunks:   {stats['chunk_count']}")
        print(f"  Sessions: {stats['session_count']}")
    elif not has_transcripts and (index_dir / "recall.db").exists():
        print(f"  Index:    {index_dir} (empty; no transcripts yet)")
    else:
        print(f"  Index:    not yet built (no transcripts)")
    print(f"  MCP:      {'registered (scope: ' + scope + ')' if mcp_done else 'not registered'}")
    print(f"  Hooks:    {'installed' if hooks_done else 'not installed'}")
    if sync_repo:
        print(f"  Sync:     {sync_repo}{' (NOT synced, see above)' if sync_refused else ''}")
    print()
    for line in _setup_not_done_lines(mcp_done, hooks_done):
        print(f"  {line}")
    if mcp_done:
        print("  Restart Claude Code to activate MCP tools.")
    print("=" * 50)


def cmd_allow(args: argparse.Namespace) -> None:
    """Keep the person's yes for one project in ~/.synapt/allowed.json, or show what is kept. Opens no store."""
    from synapt.recall.core import _find_gripspace_root, store_used_from

    here = Path(args.path or Path.cwd()).expanduser().resolve()
    if not here.is_dir():
        sys.exit(f"Error: no such folder: {here}")
    # Links and uploads belong to the folder that holds the store; the root is a line of the workspace itself.
    project = here if has_store(here) else store_used_from(here).parent.parent
    if args.root:
        root = Path(args.root).expanduser().resolve()
        if not root.is_dir():
            sys.exit(f"Error: no such folder: {root}")
        allow(_find_gripspace_root(here) or here, root=str(root))
    if args.links:
        allow(project, links=True)
    if args.upload:
        allow(project, upload=args.upload.removeprefix("hf:"))
    for folder in dict.fromkeys((_find_gripspace_root(here) or here, project)):
        lines = allowed(folder)
        links = lines.pop("links", None)
        said = [f"{name} {json.dumps(value)}" for name, value in lines.items()]
        if isinstance(links, dict):
            said += [f"link {json.dumps(link)} to {json.dumps(to)}" for link, to in links.items()]
        print(f"{folder}: " + ("".join(f"\n  {line}" for line in said) or "nothing"))
    print(f"Kept in {allowed_file()}. To take a yes back, remove its line there.")


def cmd_sync(args: argparse.Namespace) -> None:
    """Sync transcripts to/from HuggingFace."""
    from synapt.recall.archive import (
        SyncRefused,
        load_sync_config,
        require_agreed_upload,
        upload_to_hf,
        download_from_hf,
    )

    project = working_folder()
    config = load_sync_config(project)
    sync = config.get("sync", {})

    repo_id = args.repo or sync.get("repo_id")
    if not repo_id:
        print("Error: no sync target configured.", file=sys.stderr)
        print("Run 'synapt recall setup --sync hf:user/repo' first,", file=sys.stderr)
        print("or specify --repo user/repo.", file=sys.stderr)
        sys.exit(1)
    if not args.repo:
        try:
            require_agreed_upload(project, repo_id)
        except SyncRefused as exc:
            print(f"Error: sync refused. {exc}", file=sys.stderr)
            sys.exit(1)

    direction = args.direction or "both"

    if direction in ("pull", "both"):
        print(f"[sync] Pulling from {repo_id} ...")
        downloaded = download_from_hf(project, repo_id)
        print(f"  Downloaded {downloaded} transcript(s)")

    if direction in ("push", "both"):
        print(f"[sync] Pushing to {repo_id} ...")
        extra = sync.get("extra_files", [])
        try:
            uploaded = upload_to_hf(project, repo_id, extra_files=extra)
        except SyncRefused as exc:
            print(f"  Sync refused. {exc}", file=sys.stderr)
            sys.exit(1)
        print(f"  Uploaded {uploaded} file(s)")


# ---------------------------------------------------------------------------
# HuggingFace download (legacy — used by build --hf)
# ---------------------------------------------------------------------------

def _download_hf_transcripts(repo_id: str) -> Path | None:
    """Download transcript files from HuggingFace into the project archive."""
    try:
        from huggingface_hub import HfApi, hf_hub_download
    except ImportError:
        print("Error: huggingface_hub not installed. Install with: uv tool install 'synapt[hf]' "
              "(or pip install it in a virtualenv)", file=sys.stderr)
        return None

    token = os.environ.get("HF_TOKEN")

    # Download into project archive instead of global dir
    archive_dir = project_archive_dir()
    archive_dir.mkdir(parents=True, exist_ok=True)

    print(f"[hf] Listing files in {repo_id} ...")
    api = HfApi(token=token)
    try:
        repo_files = api.list_repo_files(repo_id, repo_type="dataset", token=token)
    except Exception as e:
        print(f"Error listing HF repo: {sqlite_error_text(e)}", file=sys.stderr)
        return None

    jsonl_files = [f for f in repo_files if f.endswith(".jsonl") and "transcripts/" in f]
    print(f"[hf] Found {len(jsonl_files)} transcript files")

    for fname in jsonl_files:
        basename = fname.split("/")[-1]
        local_path = archive_dir / basename
        if local_path.exists():
            print(f"  {basename}: already downloaded")
            continue
        print(f"  Downloading {basename} ...")
        try:
            hf_hub_download(
                repo_id, fname,
                repo_type="dataset",
                local_dir=str(archive_dir.parent),
                token=token,
            )
        except Exception as e:
            print(f"  Error: {sqlite_error_text(e)}")

    return archive_dir


# ---------------------------------------------------------------------------
# migrate-channels helpers (exposed for testing)
# ---------------------------------------------------------------------------

def _resolve_org_id_for_cli(project_dir: "Path | None") -> "str | None":
    """Thin wrapper so tests can patch org resolution independently."""
    from synapt.recall.channel import _resolve_org_id
    return _resolve_org_id(project_dir)


def _resolve_project_id_for_cli(project_dir: "Path | None") -> "str | None":
    """Thin wrapper so tests can patch project resolution independently."""
    from synapt.recall.channel import _resolve_project_id
    return _resolve_project_id(project_dir)


def _get_global_channels_dir(project_dir: "Path | None" = None) -> "Path":
    """Return the global channels root (~/.synapt/channels/).

    Exposed as a standalone function so tests can patch it without touching
    Path.home() or channel internals.
    """
    from pathlib import Path as _Path
    return _Path.home() / ".synapt" / "channels"


def cmd_migrate_channels(args: "argparse.Namespace") -> None:
    """Migrate local .synapt/recall/channels/ to global ~/.synapt/channels/ store."""
    from pathlib import Path as _Path
    from synapt.recall.channel import migrate_channels_to_global, _local_channels_dir

    project_dir = _Path(args.project_dir) if args.project_dir else None

    org_id = args.org or _resolve_org_id_for_cli(project_dir)
    project_id = args.project or _resolve_project_id_for_cli(project_dir)

    if not org_id:
        import sys as _sys
        print(
            "Error: --org is required (or run from a gripspace with a manifest URL)",
            file=_sys.stderr,
        )
        _sys.exit(1)
    if not project_id:
        import sys as _sys
        print(
            "Error: --project is required (or run from a gripspace with a manifest URL)",
            file=_sys.stderr,
        )
        _sys.exit(1)

    local_dir = _local_channels_dir(project_dir)
    global_dir = _get_global_channels_dir(project_dir)

    if not local_dir.exists():
        print(f"No local channels found at {local_dir}")
        return

    n_before = len(list(local_dir.glob("*.jsonl")))
    migrate_channels_to_global(local_dir, global_dir, org_id, project_id)
    target = global_dir / org_id / project_id
    print(f"Migrated {n_before} channel(s) → {target}")


# ---------------------------------------------------------------------------
# Argparse
# ---------------------------------------------------------------------------

def cmd_maintain(args: argparse.Namespace) -> None:
    """Grind LLM cluster summaries on request, bounded, and report the backlog.

    This is the grinder's explicit home. `build` no longer calls it, because an
    unbounded grind inside a build made a routine rebuild unpredictably slow and
    gave the operator no way to decline it.

    The backlog is REPORTED, never silently drained: a queue that is being
    worked and a queue that is stuck look identical from outside unless the
    number left is printed, so it is printed even when it is zero.
    """
    # Import the MODULE, not the name. The grinder is swapped at runtime -- by
    # tests, and by anyone pointing it at a different backend -- and a
    # `from ... import upgrade_large_cluster_summaries` binds at import time, so
    # the swap would be silently ignored while everything still looked correct.
    from synapt.recall import clustering
    from synapt.recall.core import project_data_dir
    from synapt.recall.storage import RecallDB

    min_chunks = 5
    index_dir = project_data_dir(None) / "index"
    if not index_dir.exists():
        print(f"No recall index at {index_dir}; run `synapt recall build` first.")
        return

    from synapt.recall.sharding import is_sharded
    if is_sharded(index_dir):
        from synapt.recall.sharded_db import ShardedRecallDB
        db = ShardedRecallDB.open(index_dir)
    else:
        db = RecallDB(index_dir / "recall.db")

    try:
        upgraded = clustering.upgrade_large_cluster_summaries(
            db, min_chunks=min_chunks, max_upgrades=args.limit
        )
        # Count what is LEFT with the grinder's own eligibility criteria rather
        # than a paraphrase of them: a backlog measured by a slightly different
        # query is a number about a different question.
        remaining = db.index_conn.execute(
            "SELECT COUNT(*) "
            "FROM clusters c "
            "LEFT JOIN cluster_summaries cs "
            "  ON c.cluster_id = cs.cluster_id AND cs.method = 'llm' "
            "WHERE c.status = 'active' "
            "  AND c.chunk_count >= ? "
            "  AND cs.cluster_id IS NULL",
            (min_chunks,),
        ).fetchone()[0]
        recluster_receipt = None
        recluster_refuse_above = None
        if getattr(args, "recluster", False):
            batch_size = args.recluster_batch or clustering.DEFAULT_RECLUSTER_BATCH
            recluster_refuse_above = (
                args.recluster_refuse_above
                if args.recluster_refuse_above is not None
                else clustering.DEFAULT_RECLUSTER_REFUSE_ABOVE
            )
            recluster_receipt = clustering.recluster_stale_chunks(
                db, batch_size=batch_size,
                merge_into_existing=getattr(args, "recluster_merge", False),
                refuse_above=recluster_refuse_above,
            )
    finally:
        db.close()

    print(f"maintain: upgraded {upgraded} cluster summar{'y' if upgraded == 1 else 'ies'}")
    print(f"  {remaining} remaining above the {min_chunks}-chunk threshold")

    if recluster_receipt is not None:
        r = recluster_receipt
        if r["refused"]:
            print(
                f"  Recluster: REFUSED -- {r['total_stale_at_start']} stale chunks "
                f"exceeds the safety ceiling ({recluster_refuse_above}; raise it with "
                f"--recluster-refuse-above N). {r['drain_command']}"
            )
        else:
            print(
                f"  Recluster: {r['batches_run']} batch(es), "
                f"{r['fresh_in_batch']} fresh + {r['fallback_in_batch']} fallback "
                f"in the batch, {r['chunks_clustered']} chunk(s) clustered this run "
                f"({r.get('merged_into_existing', 0)} merged into existing clusters, "
                f"{r.get('floor_refused', 0)} refused below the candidate-overlap floor, "
                f"{r.get('ref_disjoint_refused', 0)} refused on disjoint issue/PR citations, "
                f"{r.get('merge_cluster_vanished', 0)} refused on a cluster a concurrent "
                f"rebuild removed), "
                f"{r['still_stale']} still stale"
                + (f". {r['drain_command']}" if r["drain_command"] else ".")
            )


# --- the pre-build memory gate and the host-wide build lock -------------------

# TWO FLOORS, TWO PURPOSES -- do not merge them. A SUITE runs under 4 GB free+inactive
# (the long-standing floor for heavy local runs generally). A BUILD is gated here at
# 6 GB, because it is measured in gigabytes of RSS and the incident this exists for
# started on a host that still had 4.89 GB free+inactive -- the 4 GB number would have
# allowed it.
#
# SWAP PERCENT IS NOT A THRESHOLD HERE, and that is deliberate. On macOS allocated
# swap is held rather than released, so swap % does not track pressure: measured
# 2026-09-25, a large process quitting raised free+inactive 4.89 -> 6.50 GB while swap
# ROSE 80.1% -> 84.3%. A swap arm would have been a coin flip against the very thing
# it guarded, and it would have deferred builds on busy-but-safe hosts. Swap is
# reported as context on every defer, never thresholded.
BUILD_MIN_FREE_INACTIVE_GB = 6.0

# One build host-wide. The existing locks are all per-project -- `build.lock` and
# `catchup.lock` live in `<root>/.synapt/recall/`, and every seat has its own root --
# so N server starts take N different locks and start N builds. Only a lock under the
# host-level `~/.synapt/` can be the one that is shared.
_HOST_BUILD_LOCK = "recall-build.lock"


def _host_synapt_dir() -> Path:
    """The host-level ``~/.synapt`` directory (host channels already live here)."""
    return Path.home() / ".synapt"


class FakeMeasurements:
    """The seam that forces a memory verdict in tests, named and owned here.

    It replaces the host gate's own override name: that name belonged to another
    tool, and a seam one repository injects through should carry that repository's
    name. Same format -- ``swap_used_mb:swap_total_mb:free_inactive_gb:pane_count`` -- with
    an OPTIONAL fifth field carrying ``kern.memorystatus_vm_pressure_level``. The fifth is
    optional so that the four-field fakes written before the pressure arm existed keep
    meaning what they meant; redefining the fourth would have changed them silently.
    """

    ENV = "SYNAPT_RECALL_MEM_FAKE"


# macOS pressure levels: 1 NORMAL, 2 WARN, 4 CRITICAL. The gate refuses ABOVE NORMAL, so a
# host the kernel has already flagged is refused even when its free+inactive reading looks
# healthy -- that combination is exactly the 2026-09-30 incident.
PRESSURE_REFUSE_ABOVE = 1


# The low end a setting cannot go below. A setting that can turn the safety off is a way to
# hurt a user's laptop, so this one is clamped and the reader says when it clamped. It is a
# POLICY floor rather than a measured one, which is exactly why it announces itself instead
# of reading back as a number the user chose.
BUILD_MIN_FREE_HARD_FLOOR_GB = 0.5


def _resolve_build_min_free_gb() -> "tuple[float, str, str]":
    """``(value, source, note)`` for the build floor, and where the value came from.

    *source* is ``env`` / ``global config`` / ``default``; *note* is empty only when the
    value was used as given, and otherwise says what was asked for and what was used:

        requested 0.1, using 0.5 (hard floor)
        requested True, using 6 (not a number)
        requested nan, using 6 (not a usable number)

    Precedence is env, then the GLOBAL config, then the constant. The project layer is
    deliberately NOT consulted: these guards are host properties, the project file
    is found from the caller's cwd so one host would gate differently by working directory,
    and a project config committed to a repository could lower a safety floor for everyone
    who clones it.

    Every rejection falls back to the constant rather than becoming a verdict. Measured on
    the first version of this -- `0` and `-1` set a floor no host can miss, `inf` never opens
    the gate, and **`nan` compares False against every reading**, so it silently disabled the
    gate while looking like a configured number. `True` is rejected BEFORE the float() cast
    for the same class of reason: `float(True)` is `1.0`, so a boolean typo in the config
    would become a 1 GB build floor and read as configured.

    A numeric STRING is accepted, deliberately: env values are always strings, so rejecting
    strings from the config layer would make the two layers disagree about the same text.
    """
    import math

    from synapt.recall.config import load_config

    requested: object = os.environ.get("SYNAPT_BUILD_MIN_FREE_GB")
    source = "env" if requested else "default"
    asked = bool(requested)
    if not asked:
        # PRESENCE, not truthiness: a key set to JSON `null` hands back None and must still
        # be reported as a setting the user made and the gate rejected. Only a key that is
        # ABSENT is "nothing was asked for".
        try:
            config = load_config()
        except Exception:  # noqa: BLE001 -- a config read must not become a verdict
            config = None
        if config is not None and "build_min_free_gb" in config.memory:
            requested, source = config.memory["build_min_free_gb"]
            asked = True

    if not asked:
        return BUILD_MIN_FREE_INACTIVE_GB, "default", ""

    # A rejected value returns the CONSTANT, so `source` below reads "default" and no longer
    # tells the user which layer to go and fix. The note carries it instead, and it says which
    # layer in words the user can act on: the env var by name, the global config by name.
    where = "env SYNAPT_BUILD_MIN_FREE_GB" if source == "env" else "global config"

    if isinstance(requested, bool):
        return BUILD_MIN_FREE_INACTIVE_GB, "default", (
            f"{where} requested {requested!r}, using {BUILD_MIN_FREE_INACTIVE_GB:g} "
            "(not a number)"
        )
    try:
        value = float(requested)  # type: ignore[arg-type]
    except (TypeError, ValueError, OverflowError):
        # OverflowError belongs with the other two: a JSON integer with 400 digits is a real
        # config value, and float(10**400) raises it rather than returning inf. The old
        # env-only path could not do this, because a digit STRING parses to inf.
        return BUILD_MIN_FREE_INACTIVE_GB, "default", (
            f"{where} requested {requested!r}, using {BUILD_MIN_FREE_INACTIVE_GB:g} "
            "(not a number)"
        )
    if not (math.isfinite(value) and value > 0):
        return BUILD_MIN_FREE_INACTIVE_GB, "default", (
            f"{where} requested {value!r}, using {BUILD_MIN_FREE_INACTIVE_GB:g} "
            "(not a usable number)"
        )
    if value < BUILD_MIN_FREE_HARD_FLOOR_GB:
        return (
            BUILD_MIN_FREE_HARD_FLOOR_GB,
            source,
            f"{where} requested {value:g}, using {BUILD_MIN_FREE_HARD_FLOOR_GB:g} (hard floor)",
        )
    return value, source, ""


def _build_min_free_gb() -> float:
    """The free+inactive floor a build needs: the gate's own entry point.

    Thin by design -- the source and the clamp note live in
    :func:`_resolve_build_min_free_gb`, and this keeps the signature every caller and test
    already uses.
    """
    return _resolve_build_min_free_gb()[0]


def _host_pressure_level() -> "int | None":
    """``kern.memorystatus_vm_pressure_level``, or ``None`` when it cannot be read.

    1 NORMAL, 2 WARN, 4 CRITICAL on macOS. **``None`` is deliberately NOT 1**: a reading that
    was never taken must not be reported as a normal host, because downstream the two are
    indistinguishable -- the same shape as a count that hit its bound in silence.

    Free+inactive is a SNAPSHOT of pages; this is the kernel's own integrated judgement of
    whether the host is coping. The 2026-09-30 incident is the reason it is
    read at all: the build passed the free+inactive gate at 07:09 on a host that still had
    memory, then grew to about 5.6 GB and held the kernel at level 4, and nothing had asked.
    """
    import subprocess as _sp

    try:
        out = _sp.run(
            ["/usr/sbin/sysctl", "-n", "kern.memorystatus_vm_pressure_level"],
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout
        return int(out.strip())
    except Exception:  # noqa: BLE001 -- an unreadable instrument, not a verdict
        return None


def _host_memory_verdict() -> "tuple[str, str]":
    """``("pass"|"refuse"|"cannot_measure", numbers)`` for a heavy local step.

    TWO ARMS, and each refusal names the one that fired.

    * FREE+INACTIVE alone, at ``BUILD_MIN_FREE_INACTIVE_GB`` (6 GB), which is NOT the 4 GB
      used as the floor for heavy local runs generally: the incident this exists for started
      on a host that still read 4.89 GB free+inactive, so 4 GB is not a gate against it. Two
      floors, two purposes -- keep them apart. Swap percent is reported and never
      thresholded, because on this platform allocated swap is held rather than released and
      the percentage does not track pressure.
    * THE KERNEL'S PRESSURE LEVEL, above ``PRESSURE_REFUSE_ABOVE`` (1, NORMAL). Added
      2026-09-30: free+inactive is a snapshot, and a build that passes it
      can still drive the host into CRITICAL. This arm is why a large free+inactive reading
      is not by itself a pass.

    CANNOT MEASURE is NOT a refusal: a gate that cannot read the host is an instrument
    failure, and an earlier misread of one stopped real maintenance work for two nights, so a
    missing instrument must not stop a build here either -- the caller warns and proceeds.
    That doctrine covers the pressure arm too, and it is why an unreadable level is REPORTED
    in *numbers* rather than silently dropped: a gate that did not ask one of its two
    questions has to say so. ``SYNAPT_RECALL_MEM_FAKE``
    (``swap_used_mb:swap_total_mb:free_inactive_gb:pane_count[:pressure_level]``) forces a
    verdict deterministically; the fifth field is OPTIONAL and the fourth is left alone,
    because four-field fakes already exist here and redefining one would change what they
    meant.
    """
    import re
    import subprocess as _sp

    floor = _build_min_free_gb()
    fake = os.environ.get(FakeMeasurements.ENV)
    # ``None`` with ``pressure_src="level"`` never happens; the pair is written this way so a
    # reader can see WHICH kind of absence they are looking at.
    pressure: "int | None" = None
    pressure_src = "unreadable"
    if fake:
        try:
            used, total, free_gb = (float(x) for x in fake.split(":")[:3])
        except (ValueError, IndexError):
            return "cannot_measure", f"SYNAPT_RECALL_MEM_FAKE={fake!r} is not three numbers"
        parts = fake.split(":")
        if len(parts) > 4:
            try:
                pressure = int(float(parts[4]))
            except (ValueError, TypeError):
                return "cannot_measure", (
                    f"SYNAPT_RECALL_MEM_FAKE={fake!r} has a pressure field that is not a number"
                )
            pressure_src = "level"
        else:
            pressure_src = "not_forced"
    elif sys.platform != "darwin":
        # The thresholds mirror a macOS host gate, so elsewhere the gate is inert
        # rather than unreadable: PASS with a reason and no warning, because a line
        # on every session start on every non-darwin desk would be noise about a
        # condition that is not a failure.
        return "pass", f"gate not applicable on {sys.platform!r}"
    else:
        try:
            swap = _sp.run(["/usr/sbin/sysctl", "-n", "vm.swapusage"],
                           capture_output=True, text=True, timeout=10).stdout
            used = float(re.search(r"used\s*=\s*([\d.]+)M", swap).group(1))
            total = float(re.search(r"total\s*=\s*([\d.]+)M", swap).group(1))
            vm = _sp.run(["/usr/bin/vm_stat"], capture_output=True, text=True,
                         timeout=10).stdout
            page = int(re.search(r"page size of (\d+)", vm).group(1))
            free = int(re.search(r"Pages free:\s+(\d+)", vm).group(1))
            inactive = int(re.search(r"Pages inactive:\s+(\d+)", vm).group(1))
            free_gb = (free + inactive) * page / 1024 ** 3
        except Exception as exc:  # noqa: BLE001 -- an unreadable instrument, not a verdict
            return "cannot_measure", f"{type(exc).__name__}: {exc}"
        pressure = _host_pressure_level()
        pressure_src = "level" if pressure is not None else "unreadable"

    pct = (used / total * 100) if total else 0.0
    level_txt = str(pressure) if pressure is not None else pressure_src
    numbers = (f"free_inactive_gb={free_gb:.2f} floor_gb={floor:.1f} "
               f"swap_used_pct={pct:.1f} (context, not a gate) "
               f"pressure_level={level_txt}")
    if pressure is not None and pressure > PRESSURE_REFUSE_ABOVE:
        return "refuse", numbers
    if free_gb < floor:
        return "refuse", numbers
    return "pass", numbers


# Exit codes of ``build --check-floor``. A caller reads the code and the last stdout line and
# nothing else, so "could not measure" gets its OWN code: exit 0 for both "measured and fine"
# and "could not read the host" would let an unread instrument pass as a pass.
CHECK_FLOOR_OK = 0
CHECK_FLOOR_REFUSE = 2
CHECK_FLOOR_CANNOT_MEASURE = 3


def _check_build_floor() -> int:
    """Run only the build's own host-memory verdict and report it as an exit code.

    The one place the build floor lives is :func:`_host_memory_verdict`; a gate in front of a
    heavy run calls this instead of copying the number.
    """
    verdict, numbers = _host_memory_verdict()
    if verdict == "cannot_measure":
        print(f"cannot_measure: {numbers}")
        return CHECK_FLOOR_CANNOT_MEASURE
    print(numbers)
    return CHECK_FLOOR_REFUSE if verdict == "refuse" else CHECK_FLOOR_OK


def _code_record_state(path: "Path | str", recorded: "str | None") -> str:
    """Does the installed file still hash to what its package's RECORD says it was shipped as?

    ``match`` or ``MISMATCH``; ``unknown (...)`` when there is nothing to compare (an editable
    install or a source tree has no RECORD entry for the file, and an unreadable file has no
    hash). ``unknown`` is deliberately not ``match``: a check that could not run must not read
    as one that passed. *recorded* is the RECORD's own ``sha256=<urlsafe base64>`` string.
    """
    if not recorded:
        return "unknown (no RECORD entry: an editable install or a source tree)"
    import base64
    import hashlib

    try:
        digest = hashlib.sha256(Path(path).read_bytes()).digest()
    except OSError as exc:
        return f"unknown ({type(exc).__name__})"
    actual = "sha256=" + base64.urlsafe_b64encode(digest).rstrip(b"=").decode()
    return "match" if actual == recorded else "MISMATCH"


def _installed_record_hash(path: "Path | str") -> "str | None":
    """The RECORD's hash string for *path* in the installed ``synapt`` distribution, or ``None``."""
    try:
        from importlib import metadata

        target = Path(path).resolve()
        for entry in metadata.distribution("synapt").files or []:
            if entry.hash is not None and Path(entry.locate()).resolve() == target:
                return f"{entry.hash.mode}={entry.hash.value}"
    except Exception:  # noqa: BLE001 -- no metadata is "unknown", never a reason to fail a status
        return None
    return None


def cmd_maintenance(args: argparse.Namespace) -> None:
    """``synapt maintenance status`` -- each guard beside its live reading and its source.

    The gate's own words are ``pass`` / ``refuse`` / ``cannot_measure`` and the user-facing
    ones are OK / DEFER / CANNOT MEASURE; the mapping between them is here, in one place, so a
    reader can check it rather than trust it. The live reading is the gate's own numbers
    string rather than a second parse of the same host readings, because two producers of one
    reading is how the two drift apart.
    """
    action = getattr(args, "maintenance_action", None)
    if action != "status":
        print("usage: synapt maintenance status", file=sys.stderr)
        raise SystemExit(2)

    value, source, note = _resolve_build_min_free_gb()
    verdict, numbers = _host_memory_verdict()
    word = {"pass": "OK", "refuse": "DEFER", "cannot_measure": "CANNOT MEASURE"}.get(
        verdict, verdict
    )
    line = f"build_min_free_gb  {value:g}  -> {word}  |  source: {source}  |  live: {numbers}"
    if note:
        line += f"  |  note: {note}"
    print(line)

    # Which code answered. Two installs can carry the same version number and read the same config
    # differently (one had a local edit); without this line the same command prints OK on one and
    # DEFER on the other and nothing says why.
    try:
        from importlib import metadata

        version = metadata.version("synapt")
    except Exception:  # noqa: BLE001 -- a source tree has no distribution
        version = "unknown"
    module_file = Path(__file__).resolve()
    print(f"code  {module_file}  version {version}  record: "
          f"{_code_record_state(module_file, _installed_record_hash(module_file))}")

    # A project config carrying a guard key looks applied and is not (these are host
    # properties). Saying so is the difference between a user fixing their setting and a user
    # wondering why it does nothing.
    try:
        from synapt.recall.config import load_config

        config = load_config()
        ignored, others = config.memory_ignored_project_keys, config.project_keys_ignored
    except Exception:  # noqa: BLE001 -- a config read must not break the report
        ignored, others = [], ""
    if ignored:
        names = ", ".join(f"memory.{name}" for name in ignored)
        print(
            f"note: this project's config carries {names}; memory.* guards are host "
            "properties read from the global config only, so it is IGNORED here"
        )
    if others:
        print(f"note: this project's config carries {others}, IGNORED here; models and backend are read from "
              "~/.synapt/config.json")


def cmd_catchup(args: argparse.Namespace) -> None:
    """Everything the session-start hook defers, in one detached process.

    1. Archive + journal catch-up for every transcript dir (O(archive))
    2. Journal compaction
    3. ``build --incremental`` (O(index))
    4. Oversize-transcript catchup (R3.1, data growth)
    5. ``enrich --max-entries 1``

    Sequenced, not parallel: the old hook spawned build and enrich as two
    separate processes and ran the catch-up inline, so three things could
    contend for the build lock and the hook itself could be killed mid-way.
    Single-flight under ``catchup.lock``: a second catchup while one is
    running (two sessions starting together) steps aside and says so on
    stderr, because two of these at once would double-journal and then
    queue on the build lock for a minute each.

    Step 4 runs AFTER the build subprocess exits, never nested inside it:
    ``index_oversize_source`` acquires ``build.lock`` itself (the default
    lock name, distinct from this function's own ``catchup.lock``), and
    that lock is only free once the build subprocess has released it by
    exiting. Calling it from inside a build's own lock hold would deadlock;
    calling it after the subprocess exits does not.
    """
    from synapt.recall.journal import compact_journal

    project = working_folder()
    data_dir = project_data_dir(project)
    fd = _acquire_build_lock(data_dir, timeout=0, name="catchup.lock")
    if fd is None:
        print(f"[catchup] already running ({_build_lock_busy_message(data_dir, name='catchup.lock')}); yielding",
              file=sys.stderr)
        return
    try:
        dirs = project_transcript_dirs(project)
        # Session start runs this with --no-build. Run by hand without it, everything is done.
        budget = CopyBudget() if getattr(args, "no_build", False) else None
        if dirs:
            _catchup_archive_and_journal(project, *dirs, budget=budget)
        if budget:
            _say_what_waits(budget)
        removed = compact_journal()
        if removed:
            print(f"[catchup] journal: compacted ({removed} duplicate(s) removed)", file=sys.stderr)
        if getattr(args, "no_build", False):
            print("[catchup] build deferred: session-start policy keeps archive and journal catch-up only",
                  file=sys.stderr)
            return
        if not dirs:
            return

        # This explicit-catchup tail is the memory consumer (measured at 1.52 GB in
        # 2.5 minutes, and 5.9 GB after a fleet restart on 2026-09-25). Session
        # start invokes --no-build, so this tail is gated on host memory and limited
        # to one host-wide when an operator runs catchup explicitly.
        # The gate is placed here rather than over the whole of catchup because
        # everything above it is legitimately per-seat work.
        verdict, numbers = _host_memory_verdict()
        if verdict == "cannot_measure":
            print(f"[catchup] memory gate could not measure ({numbers}); proceeding, "
                  "because an unreadable instrument is not a memory verdict",
                  file=sys.stderr)
        elif verdict == "refuse":
            _floor, _source, _note = _resolve_build_min_free_gb()
            print(f"[catchup] build deferred: memory gate REFUSE ({numbers}; "
                  f"{_note or f'floor from {_source}'}); the next explicit catchup or "
                  "precompact rebuild retries", file=sys.stderr)
            from synapt.recall.build_deferrals import record_deferral
            record_deferral(data_dir, "catchup", numbers)
            return

        host_fd = _acquire_build_lock(_host_synapt_dir(), timeout=0, name=_HOST_BUILD_LOCK)
        if host_fd is None:
            print(f"[catchup] build skipped: {_HOST_BUILD_LOCK} is held "
                  f"({_build_lock_busy_message(_host_synapt_dir(), name=_HOST_BUILD_LOCK)})",
                  file=sys.stderr)
            return
        try:
            subprocess.run(
                own_python("synapt.recall.cli", "build", "--incremental"),
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            try:
                from synapt.recall.query_freshness import (
                    catchup_oversize_transcripts,
                    format_query_freshness,
                )

                for result in catchup_oversize_transcripts(project, project_index_dir(project)):
                    print(f"[catchup] oversize: {format_query_freshness(result)}", file=sys.stderr)
            except Exception as exc:
                # Its kind with SQLite's words or one of ours only: an error's text can quote a stored text.
                print(f"[catchup] oversize catchup step failed: {error_reason(exc, ': ')}",
                      file=sys.stderr)
            subprocess.run(
                own_python("synapt.recall.cli", "enrich", "--max-entries", "1"),
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
        finally:
            _release_build_lock(host_fd)
    finally:
        _release_build_lock(fd)


class _FullRebuild(argparse.Action):
    """``--full`` sets BOTH ``full`` and ``incremental`` rather than leaving one
    to be derived from the other.

    A reader of the parsed namespace should not have to compute
    ``incremental = not full``: two fields that must agree are two chances to
    disagree, and this pair has already diverged once across two surfaces.
    """

    def __call__(self, parser, namespace, values, option_string=None):
        namespace.full = True
        namespace.incremental = False


class _AnyOrderParser(argparse.ArgumentParser):
    """A parser whose options may come before, after or between its positionals.

    ``pack`` has two optional positionals, the verb and the remote. Python 3.10 and
    3.11 bind both at the first positional they meet, so in ``pack repair --write
    REMOTE`` the remote was left over as "unrecognized arguments" (3.12 and later take
    it). Intermixed parsing reads the options first and the positionals after, on
    every version; help, usage and the refusal of an unknown argument stay argparse's.
    """

    _intermixed = False

    def parse_known_args(self, args=None, namespace=None):
        # On 3.10 and 3.11, parse_known_intermixed_args calls back in here.
        if self._intermixed:
            return super().parse_known_args(args, namespace)
        self._intermixed = True
        try:
            return self.parse_known_intermixed_args(args, namespace)
        finally:
            self._intermixed = False


def make_parser(prog: str = "synapt recall") -> argparse.ArgumentParser:
    """Build the full `synapt recall` argument parser.

    ``prog`` is the command a user typed to reach this parser, so every usage line
    names a command that exists: "synapt recall" through synapt.cli (the documented
    front door), "synapt-recall" through recall's own console script. The top-level
    ``synapt`` refuses recall's subcommands ("Unknown command: build"), so a usage
    line that said "synapt build" sent a reader to a verb that does not exist.

    Extracted from ``main()`` so DEFAULTS ARE TESTABLE. While the parser was
    built inline, no test could ask what a bare ``synapt build`` actually
    does, which is how the CLI and the MCP surface drifted to opposite
    defaults for the same operation without anything going red.
    """
    parser = argparse.ArgumentParser(
        prog=prog,
        description="Persistent conversational memory for Claude Code sessions (per-project)",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # Setup
    setup_parser = subparsers.add_parser(
        "setup",
        help="Build the project index and gitignore .synapt/; --register-mcp and --install-hooks add the edits outside the project",
    )
    setup_parser.add_argument("--global", dest="global_scope", action="store_true", help="With --register-mcp, register the MCP server globally (default: project-scoped)")
    setup_parser.add_argument("--register-mcp", action="store_true", help="Also register the MCP server with Claude Code (runs `claude mcp add`, which edits Claude Code's MCP config)")
    setup_parser.add_argument("--install-hooks", action="store_true", help="Also write synapt's three hooks into ~/.claude/settings.json, each calling the absolute path of this synapt")
    setup_parser.add_argument("--no-embeddings", action="store_true", help="Skip embeddings (BM25-only, faster build)")
    setup_parser.add_argument("--no-hook", action="store_true", help=argparse.SUPPRESS)  # hooks are off by default; kept so old scripts do not error
    setup_parser.add_argument("--sync", default=None, help="Configure HF sync (e.g., hf:user/repo or user/repo)")

    # Build
    build_parser = subparsers.add_parser("build", help="Build transcript index for current project")
    build_parser.add_argument("--source", action="append", help="Directory with .jsonl transcript files (can specify multiple). Auto-discovers if omitted.")
    build_parser.add_argument("--hf", help="HuggingFace repo ID (e.g., user/dataset-name)")
    build_parser.add_argument("--chatgpt-archive", help="Path to ChatGPT export .zip (or conversations.json)")
    build_parser.add_argument("--out", default=None, help="Output directory for index (default: per-project)")
    build_parser.add_argument("--no-embeddings", action="store_true", help="Skip embeddings (BM25-only, faster build)")
    # DEFAULT: incremental. `--full` is the explicit opt-out.
    #
    # The CLI defaulted to a FULL rebuild while MCP `recall_build` defaulted to
    # incremental: the same operation with opposite defaults depending on which
    # surface you reached through. Nothing went red because the parser was built
    # inline inside main(), so no test could ask what a bare `synapt build` does.
    # test_cli_and_mcp_defaults_agree now pins the two together; changing either
    # default alone fails it.
    build_parser.set_defaults(incremental=True, full=False)
    _build_mode = build_parser.add_mutually_exclusive_group()
    _build_mode.add_argument(
        "--full", action=_FullRebuild, nargs=0,
        help="Rebuild everything from scratch (opt out of the incremental default)",
    )
    _build_mode.add_argument(
        "--incremental", action="store_true",
        help="Skip already-indexed files. Now the default; still accepted so "
             "scripts and hooks that pass it explicitly keep working.",
    )
    build_parser.add_argument("--rescrub", action="store_true", help="Re-scrub archived transcripts with latest patterns before building")
    build_parser.add_argument(
        "--check-floor", action="store_true",
        help="Run only the host-memory check this build would run and exit: 0 met, 2 refused, "
             "3 could not measure. Prints one line of numbers; reads no index and builds nothing.",
    )

    # Split
    split_parser = subparsers.add_parser(
        "split",
        help="Split monolithic recall.db into quarterly shards (experimental)",
    )
    split_parser.add_argument("--dry-run", action="store_true", help="Show split plan without writing")

    # Search
    why_parser = subparsers.add_parser(
        "why", help="Who last wrote FILE:LINE, and which recorded sessions touched the file around then")
    why_parser.add_argument("target", help="FILE:LINE or FILE:START-END")
    why_parser.add_argument("--repo-root", default=None, help="Repository root (default: the git root of the current directory)")
    why_parser.add_argument("--index", default=None, help="Index directory (default: per-project)")
    why_parser.add_argument("--window-hours", type=int, default=48, help="Hours either side of a blame commit (default: 48)")
    why_parser.add_argument("--max-chunks", type=int, default=3, help="Sessions shown per blame commit (default: 3)")

    search_parser = subparsers.add_parser("search", help="Search transcript index")
    search_parser.add_argument("query", help="Search query")
    search_parser.add_argument("--index", default=None, help="Index directory (default: per-project)")
    search_parser.add_argument("--max-chunks", type=int, default=5, help="Max chunks to return")
    search_parser.add_argument("--max-tokens", type=int, default=None, help="Token budget (default: from config, or 500)")
    search_parser.add_argument("--max-sessions", type=int, default=None, help="Progressive: only search N recent sessions")
    search_parser.add_argument("--after", default=None, help="From this day on, the day itself included (2026-12-26 or 2026-12-26T14:00:00Z). Days are UTC.")
    search_parser.add_argument("--before", default=None, help="Up to this day, the day itself not included (2026-12-26 or 2026-12-26T14:00:00Z). Days are UTC.")
    search_parser.add_argument("--profile", action="store_true", help="Show per-phase timing breakdown")
    search_parser.add_argument(
        "--no-detect-contradictions", action="store_true",
        help="Skip co-retrieval contradiction detection (queue no pending contradictions)",
    )

    # Benchmark
    code_parser = subparsers.add_parser(
        "code", help="Where is this defined, and what did the team say about it (code index + memory)"
    )
    code_parser.add_argument("query", help="Plain-language question or a symbol name")
    code_parser.add_argument("--repo-root", default=None, help="Repository to index and search (default: cwd)")
    code_parser.add_argument("--max-symbols", type=int, default=5)
    code_parser.add_argument("--max-chunks", type=int, default=3)

    benchmark_parser = subparsers.add_parser("benchmark", help="Run search pipeline benchmarks")
    benchmark_parser.add_argument("--index", default=None, help="Index directory (default: per-project)")
    benchmark_parser.add_argument("--json", dest="json_output", action="store_true", help="Output results as JSON")
    benchmark_parser.add_argument("--queries", default=None, help="Semicolon-separated queries (default: built-in set)")
    benchmark_parser.add_argument("--iterations", type=int, default=5, help="Iterations per query (default: 5)")

    # Pack
    pack_parser = subparsers.add_parser(
        "pack", help="Seal closed transcript sessions into a content-addressed pack + pack index"
    )
    pack_parser.__class__ = _AnyOrderParser
    pack_parser.add_argument("--index", default=None, help="Index directory (default: per-project)")
    pack_parser.add_argument(
        "--verify", action="store_true", help="Re-verify every existing packed segment instead of sealing"
    )
    pack_parser.add_argument(
        "verb", nargs="?", default=None, choices=["push", "fetch", "repair"],
        help="push to or fetch from a directory remote instead of sealing/verifying; "
        "repair says what a damaged pack index needs (changes nothing without --write)",
    )
    pack_parser.add_argument(
        "remote", nargs="?", default=None,
        help="directory remote path, required with push/fetch; with repair, a remote whose list may hold a session the pack cannot give back",
    )
    pack_parser.add_argument(
        "--write", action="store_true",
        help="with repair: set the pack index aside, then write the mended pack index; never touches the pack, a transcript or a remote",
    )
    pack_parser.add_argument(
        "--drop-damaged", action="store_true",
        help="with repair: drop damaged lines even beside bytes of a session cut short, although they may be its "
             "row; changes nothing without --write, and the pack index as it was is set aside, never deleted",
    )
    pack_parser.add_argument(
        "--show-text", action="store_true",
        help="with repair: show the first words of a packed session that has no name",
    )

    # Stats
    stats_parser = subparsers.add_parser("stats", help="Show index statistics")
    stats_parser.add_argument("--index", default=None, help="Index directory (default: per-project)")

    redact_parser = subparsers.add_parser(
        "redact",
        help="Remove one value from every row of a knowledge node (counts only, value never printed)",
    )
    redact_parser.add_argument("--id", required=True, help="Knowledge node id")
    redact_parser.add_argument(
        "--value-file", required=True,
        help="File holding the value to remove ('-' reads stdin); never pass the value as an argument",
    )
    redact_parser.add_argument("--index", default=None, help="Index directory (default: per-project)")
    redact_parser.add_argument(
        "--clean-file", action="store_true",
        help="Then rewrite the index file, so that old bytes of the value leave it. Stop your agents first; it needs "
             "free space of a little more than twice the file. Exit 3 means that rows still hold the value or that the file is "
             "not clean",
    )

    hidden_parser = subparsers.add_parser(
        "hidden",
        help="List saved facts an earlier build hid although their words differ, and facts put down by someone "
             "not recorded",
        description="List the saved facts an earlier build hid because another fact looked like them, although "
                    "their words differ. Each is shown with its id and the fact that hid it. Then list, by id "
                    "only, the facts a build set aside because a later fact took their id; --show prints the "
                    "words of one. A last part lists superseded or contradicted facts with no record that the "
                    "tool put them down; consolidate will not write these back by itself. Nothing is changed "
                    "unless you give --restore or --drop.",
    )
    hidden_what = hidden_parser.add_mutually_exclusive_group()
    hidden_what.add_argument(
        "--show", metavar="ID", default=None,
        help="Print the words, dates and status of the one set-aside fact with this full id; nothing changes",
    )
    hidden_what.add_argument(
        "--restore", metavar="ID", default=None,
        help="Bring back the one listed fact with this id, from any part; nothing else changes",
    )
    hidden_what.add_argument(
        "--drop", metavar="ID", default=None,
        help="Remove the last saved copy of the one set-aside fact with this full id; nothing else changes. The "
             "session transcript it came from may still hold its words",
    )

    # Sessions
    sessions_parser = subparsers.add_parser("sessions", help="List recent sessions with summaries")
    sessions_parser.add_argument("--index", default=None, help="Index directory (default: per-project)")
    sessions_parser.add_argument("--max-sessions", type=int, default=20, help="Max sessions to list (default: 20)")
    sessions_parser.add_argument("--after", default=None, help="From this day on, the day itself included (2026-12-26 or 2026-12-26T14:00:00Z). Days are UTC.")
    sessions_parser.add_argument("--before", default=None, help="Up to this day, the day itself not included (2026-12-26 or 2026-12-26T14:00:00Z). Days are UTC.")

    # Resume (session tail — pick up after an unclean stop)
    resume_parser = subparsers.add_parser(
        "resume", help="Show the tail of the most recent session (pick up where it stopped)"
    )
    resume_parser.add_argument("session", nargs="?", default=None,
                               help="Session id or unique prefix (default: newest session)")
    resume_parser.add_argument("--index", default=None, help="Index directory (default: per-project)")
    resume_parser.add_argument("--turns", type=int, default=10,
                               help="How many trailing turns to show (default: 10)")
    resume_parser.add_argument("--since", default=None,
                               help="Start of the transcript gap: an ISO time or Nh hours back "
                                    "(default: the newest authored journal, else -6h)")
    resume_parser.add_argument("--live-session", default=None,
                               help="Session id the transcript gap excludes as live "
                                    "(default: $CLAUDE_CODE_SESSION_ID; with neither, none is excluded)")

    # Orient (the wake card: goal, next, carried, decided, constraints, from the user's own record)
    orient_parser = subparsers.add_parser(
        "orient", help="Get oriented: a short wake card from your own journal and feedback memories"
    )
    orient_parser.add_argument("--project", default=None,
                               help="Project directory (default: resolved as `synapt recall journal` does)")
    orient_parser.add_argument("--json", action="store_true", help="Emit the card as JSON")

    # Rebuild (hook-triggered)
    rebuild_parser = subparsers.add_parser("rebuild", help="Incremental rebuild (for hooks)")
    rebuild_parser.add_argument("--out", default=None, help="Output directory (default: per-project)")
    rebuild_parser.add_argument("--sync", action="store_true", help="Push new transcripts to HF after rebuild")
    rebuild_parser.add_argument("--enrich", type=int, nargs="?", const=1, default=0,
                                metavar="N", help="Enrich up to N auto-stubs after rebuild (default: 1)")

    # Sync
    sync_parser = subparsers.add_parser("sync", help="Sync transcripts to/from HuggingFace")
    sync_parser.add_argument("direction", nargs="?", choices=["push", "pull", "both"], default="both", help="Sync direction (default: both)")
    sync_parser.add_argument("--repo", default=None, help="HuggingFace repo ID (overrides config)")

    # Archive (lightweight local copy, no indexing)
    subparsers.add_parser("archive", help="Archive transcripts locally (no indexing)")

    # Export / Import (portable recall snapshot)
    export_parser = subparsers.add_parser("export", help="Export portable recall data to a .synapt-archive file")
    export_parser.add_argument("output", nargs="?", default=None, help="Output .synapt-archive path (default: <project>.synapt-archive)")
    export_parser.add_argument("--exclude-transcripts", action="store_true", help="Skip raw transcript archives")
    export_parser.add_argument("--exclude-channels", action="store_true", help="Skip channel history files")
    export_parser.add_argument("--path", default=None, help="Workspace root to export; refused when recall uses another store from there (default: SYNAPT_RECALL_ROOT, else GRIPSPACE_ROOT, else inferred from git/gripspace, else the current directory; $HOME is refused, not used)")

    import_parser = subparsers.add_parser("import", help="Import portable recall data from a .synapt-archive file")
    import_parser.add_argument("archive", help="Path to a .synapt-archive file")
    import_mode = import_parser.add_mutually_exclusive_group()
    import_mode.add_argument("--merge", action="store_true", help="Merge imported data into existing recall state")
    import_mode.add_argument("--replace", action="store_true", help="Replace existing recall state; the earlier store is kept beside it")
    import_parser.add_argument("--path", default=None, help="Workspace root to import into; refused when recall uses another store from there (default: SYNAPT_RECALL_ROOT, else GRIPSPACE_ROOT, else inferred from git/gripspace, else the current directory; $HOME is refused, not used)")

    # Transcript (display/save a session)
    transcript_parser = subparsers.add_parser("transcript", help="Display or save a session transcript")
    transcript_parser.add_argument("session_id", nargs="?", default=None, help="Session ID (default: most recent)")
    transcript_parser.add_argument("--save", action="store_true", help="Archive transcript locally")
    transcript_parser.add_argument("--list", action="store_true", help="List available sessions")

    # Journal
    journal_parser = subparsers.add_parser("journal", help="Session journal — structured session logging")
    journal_parser.add_argument("--read", action="store_true", help="Print latest entry's next steps (for hooks)")
    journal_parser.add_argument("--write", action="store_true", help="Write a journal entry (auto-extracts context)")
    journal_parser.add_argument("--list", action="store_true", help="List recent journal entries")
    journal_parser.add_argument("--show", type=int, default=None, help="Show Nth most recent entry")
    journal_parser.add_argument("--focus", default=None, help="What this session was about")
    journal_parser.add_argument("--done", default=None, help="What got done (one per line; a single-line value falls back to semicolon-separated)")
    journal_parser.add_argument("--decisions", default=None, help="Key decisions (one per line; a single-line value falls back to semicolon-separated)")
    journal_parser.add_argument("--next", default=None, help="Next steps (one per line; a single-line value falls back to semicolon-separated)")
    journal_parser.add_argument("--repair", action="store_true",
                                help="Recover fields swallowed by an unclosed tool-call parameter (append-only)")
    journal_parser.add_argument("--dry-run", action="store_true",
                                help="With --repair only: report what would change, write nothing "
                                     "(refused with any other mode)")
    journal_parser.add_argument("--all-stores", action="store_true",
                                help="With --repair only: sweep every worktree journal, not just this one "
                                     "(refused with any other mode)")
    journal_parser.add_argument("--path", default=None,
                                help="Journal file to read or write instead of resolving the live one from "
                                     "the working directory (every mode; with --repair --all-stores, the data root)")

    # Enrich
    enrich_parser = subparsers.add_parser("enrich", help="Enrich auto-journal stubs using MLX (local LLM)")
    enrich_parser.add_argument("--model", default="mlx-community/Ministral-3-3B-Instruct-2512-4bit",
                               help="MLX model to use (default: Ministral-3-3B-Instruct-2512-4bit)")
    enrich_parser.add_argument("--adapter-path", default="",
                               help="LoRA adapter path for enrichment")
    enrich_parser.add_argument("--dry-run", action="store_true", help="Show what would be enriched without doing it")
    enrich_parser.add_argument("--max-entries", type=int, default=0, help="Max entries to enrich (0 = unlimited)")
    enrich_parser.add_argument("--init-from", metavar="TRANSCRIPT",
                               help="Bootstrap journal from a large transcript file (segments by time gaps)")
    enrich_parser.add_argument("--gap-minutes", type=int, default=60,
                               help="Minimum gap in minutes between segments (default: 60, used with --init-from)")

    # Consolidate (memory consolidation — "sleep")
    consolidate_parser = subparsers.add_parser(
        "consolidate", aliases=["sleep"],
        help="Extract durable knowledge from journal entries",
    )
    consolidate_parser.add_argument("--model", default=None,
                                     help="Model to use. Default: the configured consolidation "
                                          "model (env SYNAPT_CONSOLIDATION_MODEL, then the config "
                                          "file, then the built-in default)")
    consolidate_parser.add_argument("--dry-run", action="store_true",
                                     help="Show what would be consolidated without doing it")
    consolidate_parser.add_argument("--force", action="store_true",
                                     help="Reprocess all entries, ignoring last consolidation timestamp")
    consolidate_parser.add_argument("--min-entries", type=int, default=MIN_NEW_ENTRIES,
                                     help=f"Minimum new enriched entries to trigger consolidation "
                                          f"(default: {MIN_NEW_ENTRIES})")
    consolidate_parser.add_argument("--show", action="store_true",
                                     help="Show existing knowledge nodes")
    consolidate_parser.add_argument("--list-merges", action="store_true",
                                     help="Write the list of saved facts that say the same words and would be "
                                          "merged, and change nothing")
    consolidate_parser.add_argument("--adapter-path", default="",
                                     help="LoRA adapter path for knowledge extraction")

    # Remind
    remind_parser = subparsers.add_parser("remind", help="Manage session reminders")
    remind_parser.add_argument("text", nargs="?", default=None, help="Reminder text to add")
    remind_parser.add_argument("--sticky", action="store_true", help="Keep reminder across sessions")
    remind_parser.add_argument("--list", action="store_true", help="List all reminders")
    remind_parser.add_argument("--clear", nargs="?", const="", default=None, help="Clear reminder by ID (or all if no ID)")
    remind_parser.add_argument("--pending", action="store_true", help="Show and mark pending reminders (for hooks)")

    # Startup (tool-agnostic startup context — Codex parity with Claude SessionStart)
    startup_parser = subparsers.add_parser(
        "startup",
        help="Generate startup context (journal, reminders, channel) for any tool",
    )
    startup_parser.add_argument("--json", action="store_true", dest="json",
                                help="Output as JSON")
    startup_parser.add_argument("--compact", action="store_true",
                                help="Single-line summary for prompt injection")

    grep_intercept_parser = subparsers.add_parser(
        "grep-intercept",
        help="Add bounded recall context to grep-shaped PreToolUse events",
    )
    grep_intercept_parser.add_argument(
        "--timeout-ms",
        type=int,
        default=500,
        help="Inner recall deadline in milliseconds (default: 500)",
    )

    checkpoint_parser = subparsers.add_parser(
        "checkpoint",
        help="Capture a bounded SessionEnd recovery checkpoint",
    )
    checkpoint_parser.add_argument(
        "--event-json", default="-",
        help="Hook event JSON path, or - for stdin",
    )

    # Hook (versioned hook commands — called directly from Claude Code hooks config)
    hook_parser = subparsers.add_parser("hook", help="Run a Claude Code hook (session-start, session-end, precompact, check-directives)")
    hook_parser.add_argument("event", choices=["session-start", "session-end", "precompact", "check-directives"],
                             help="Hook event to handle")

    # Install hook (legacy — kept for backward compat)
    subparsers.add_parser("install-hook", help="Install global hooks (SessionStart, SessionEnd, PreCompact)")

    allow_parser = subparsers.add_parser(
        "allow", help="Say yes, for one project on this computer, to what a project cannot decide itself")
    allow_parser.add_argument("--links", action="store_true",
                              help="The links now in the project's store may lead out of it. Only for links you made yourself")
    allow_parser.add_argument("--root", metavar="FOLDER", help="Use the store of that workspace from this one")
    allow_parser.add_argument("--upload", metavar="hf:NAME/SET", help="Its transcripts may go to that dataset")
    allow_parser.add_argument("--path", metavar="FOLDER", help="The project (default: the current folder)")

    rescrub_parser = subparsers.add_parser("rescrub", help="Re-scrub archived transcripts with latest secret patterns")
    rescrub_parser.add_argument("--no-rebuild", action="store_true", help="Scrub transcripts but skip index rebuild")
    rescrub_parser.add_argument("--no-embeddings", action="store_true", help="Skip embeddings during rebuild")

    # Channel (cross-worktree communication)
    channel_parser = subparsers.add_parser("channel", help="Cross-worktree agent communication channels")
    channel_parser.add_argument("action",
                                choices=["post", "read", "who", "join", "leave",
                                         "heartbeat", "unread", "pin",
                                         "directive", "mute", "unmute", "kick",
                                         "broadcast", "list", "search", "chat",
                                         "read_message", "watch", "latest"],
                                help="Channel action")
    channel_parser.add_argument("channel", nargs="?", default=None,
                                help="Channel name (default: dev)")
    channel_parser.add_argument("message", nargs="?", default=None,
                                help="Message body (for post/pin/directive/search; "
                                     "broadcast takes it as its only positional); "
                                     "the message id for read_message")
    channel_parser.add_argument("--limit", type=int, default=None,
                                help="Max messages to return (for 'read' action, default: 20)")
    channel_parser.add_argument("--since", default=None,
                                help="Only messages after this ISO timestamp (for 'read' action)")
    channel_parser.add_argument("--pin", action="store_true",
                                help="Also pin the message (for 'post' action)")
    channel_parser.add_argument("--type", default=None,
                                help="Message type, e.g. pr/status/claim/code "
                                     "(for 'post' action; default: message)")
    channel_parser.add_argument("--to", default=None,
                                help="Target agent for 'directive' action")
    channel_parser.add_argument("--target", default=None,
                                help="Agent to mute/unmute/kick (id, display name, or griptree)")
    channel_parser.add_argument("--detail", default=None,
                                choices=["max", "high", "medium", "low", "min"],
                                help="Output detail level for read (default: medium)")
    channel_parser.add_argument("--name", default=None,
                                help="Display name for join and chat (other actions refuse it)")
    channel_parser.add_argument("--offset", type=int, default=None,
                                help="First char to read (for 'read_message'; default: 0)")
    channel_parser.add_argument("--length", type=int, default=None,
                                help="Chars to read from --offset (for 'read_message'; default: 8000)")
    channel_parser.add_argument("rooms", nargs="*", default=None,
                                help="More rooms to follow (for 'watch', after the first two)")
    channel_parser.add_argument("--include-mine", dest="include_mine", action="store_true",
                                help="Also show posts sent under SYNAPT_AGENT_ID (for 'watch')")
    channel_parser.add_argument("--all", dest="all_rooms", action="store_true",
                                help="Watch every room in the store and the room map (for 'watch')")
    channel_parser.add_argument("--n", type=int, default=None,
                                help="Posts to show (for 'latest'; default: 3)")
    channel_parser.add_argument("--catch-up", dest="catch_up", action="store_true",
                                help="Index every room's unindexed lines first (for 'latest')")

    catchup_parser = subparsers.add_parser(
        "catchup",
        help="Run archive, journal catch-up, compaction, incremental build, and enrich. "
             "The session-start hook runs archive and journal work only; run this by hand "
             "to include the build tail.",
    )
    catchup_parser.add_argument(
        "--no-build", action="store_true",
        help="Archive and journal only; skip the incremental build and enrich",
    )

    maintenance_parser = subparsers.add_parser(
        "maintenance",
        help="Show the maintenance guards: value, source, live reading, decision",
    )
    maintenance_sub = maintenance_parser.add_subparsers(dest="maintenance_action")
    maintenance_sub.add_parser(
        "status",
        help="One line per guard: the build free-memory floor",
    )

    maintain_parser = subparsers.add_parser(
        "maintain",
        help="Upgrade cluster summaries with an LLM, bounded, and report the backlog",
    )
    maintain_parser.add_argument(
        "--limit", type=int, default=5,
        help="Maximum summaries to generate this run (default: 5). Bounded by "
             "default on purpose: an unbounded grind is what this command exists "
             "to replace.",
    )
    maintain_parser.add_argument(
        "--recluster", action="store_true",
        help="recall#435 follow-on: cluster the oldest bounded batch of "
             "transcript chunks a skip_clustering build left stale. Default off.",
    )
    maintain_parser.add_argument(
        "--recluster-batch", type=int, default=None,
        help="Stale chunks to cluster this run (default: "
             "clustering.DEFAULT_RECLUSTER_BATCH). Bounded on purpose -- this "
             "is what keeps --recluster from repeating recall#435's OOM.",
    )
    maintain_parser.add_argument(
        "--recluster-merge", action="store_true",
        help="With --recluster, let a stale chunk join an EXISTING cluster "
             "(asymmetric containment of the cluster's persisted top-64 "
             "token signature in the chunk's own tokens, cheap) before "
             "self-batch clustering runs, instead of only ever forming new "
             "clusters from same-batch matches. Default off.",
    )
    maintain_parser.add_argument(
        "--recluster-refuse-above", type=int, default=None,
        help="Raise the runaway-backlog ceiling (default: "
             "clustering.DEFAULT_RECLUSTER_REFUSE_ABOVE). The ceiling is a "
             "first-estimate guard against an unbounded grind, not a measured "
             "memory-safety property -- a total-stale backlog above the "
             "default can be a legitimate one-time event (e.g. a fleet-wide "
             "catchup after an outage) rather than something wrong. Raise it "
             "deliberately per run; the default is unchanged for every other "
             "caller.",
    )

    migrate_parser = subparsers.add_parser(
        "migrate",
        help="Migrate local .synapt/recall/channels/ to global ~/.synapt/channels/ store",
    )
    migrate_parser.add_argument(
        "--project-dir", default=None,
        help="Path to the gripspace root (default: current directory)",
    )
    migrate_parser.add_argument(
        "--org", default=None,
        help="Org ID (auto-detected from gripspace manifest if not set)",
    )
    migrate_parser.add_argument(
        "--project", default=None,
        help="Project ID (auto-detected from gripspace manifest if not set)",
    )

    comms_parser = subparsers.add_parser("comms", help="Agent communications receipts (proof transport)")
    comms_subparsers = comms_parser.add_subparsers(dest="comms_command", required=True)
    comms_send_parser = comms_subparsers.add_parser("send", help="Send a file through the declared pane transport")
    comms_send_parser.add_argument("to", help="Declared recipient address")
    comms_send_parser.add_argument("file", help="UTF-8 message file")
    comms_send_parser.add_argument("--from-agent", required=True, help="Stable sending agent id")
    comms_ledger_parser = comms_subparsers.add_parser("ledger", help="List proof receipt rows")
    comms_ledger_parser.add_argument("--to", default=None, help="Recipient id filter")
    return parser


def _entered_prog() -> str:
    """The command a user typed to reach recall: "synapt-recall" or "synapt recall" (see make_parser)."""
    entered = os.path.basename(sys.argv[0]) if sys.argv else ""
    return "synapt-recall" if entered.split(".")[0] == "synapt-recall" else "synapt recall"


def _hide_no_provider_notes(record: logging.LogRecord) -> bool:
    """A handler filter: drop the setup records that say no embedding provider was found."""
    return not getattr(record, NO_PROVIDER_NOTE, False)


def main():
    parser = make_parser(_entered_prog())

    args = parser.parse_args()

    # Configure logging so build progress is visible on stderr. A search
    # shows warnings and up: its INFO lines are setup, not the answer.
    # Only set up if no handlers exist yet (avoid duplicate output when
    # called from the MCP server, which configures its own logging).
    if not logging.getLogger("synapt").handlers and not logging.getLogger().handlers:
        logging.basicConfig(
            level=logging.WARNING if args.command == "search" else logging.INFO,
            format="%(message)s",
            stream=sys.stderr,
        )
        # Search and setup say the no-provider news in one line of their own.
        if args.command in ("search", "setup"):
            for handler in logging.getLogger().handlers:
                handler.addFilter(_hide_no_provider_notes)

    try:
        _run_command(args)
    except NotAllowed as exc:
        sys.exit(f"Error: {exc}")


def _run_command(args: argparse.Namespace) -> None:
    if args.command == "maintain":
        cmd_maintain(args)
    elif args.command == "catchup":
        cmd_catchup(args)
    elif args.command == "setup":
        cmd_setup(args)
    elif args.command == "build":
        cmd_build(args)
    elif args.command == "split":
        cmd_split(args)
    elif args.command == "code":
        cmd_code(args)
    elif args.command == "why":
        cmd_why(args)
    elif args.command == "search":
        cmd_search(args)
    elif args.command == "benchmark":
        cmd_benchmark(args)
    elif args.command == "pack":
        cmd_pack(args)
    elif args.command == "stats":
        cmd_stats(args)
    elif args.command == "redact":
        cmd_redact(args)
    elif args.command == "hidden":
        cmd_hidden(args)
    elif args.command == "sessions":
        cmd_sessions(args)
    elif args.command == "resume":
        cmd_resume(args)
    elif args.command == "orient":
        from synapt.recall.orient import build_card, format_card, format_json

        card = build_card(Path(args.project) if args.project else None)
        print(format_json(card) if args.json else format_card(card))
    elif args.command == "rebuild":
        cmd_rebuild(args)
    elif args.command == "sync":
        cmd_sync(args)
    elif args.command == "archive":
        cmd_archive(args)
    elif args.command == "export":
        cmd_export(args)
    elif args.command == "import":
        cmd_import(args)
    elif args.command == "transcript":
        cmd_transcript(args)
    elif args.command == "journal":
        cmd_journal(args)
    elif args.command == "enrich":
        cmd_enrich(args)
    elif args.command in ("consolidate", "sleep"):
        cmd_consolidate(args)
    elif args.command == "remind":
        cmd_remind(args)
    elif args.command == "startup":
        cmd_startup(args)
    elif args.command == "grep-intercept":
        cmd_grep_intercept(args)
    elif args.command == "checkpoint":
        from synapt.checkpoint import main as checkpoint_main
        raise SystemExit(checkpoint_main(["--event-json", args.event_json]))
    elif args.command == "hook":
        cmd_hook(args)
    elif args.command == "install-hook":
        cmd_install_hook(args)
    elif args.command == "channel":
        cmd_channel(args)
    elif args.command == "allow":
        cmd_allow(args)
    elif args.command == "rescrub":
        cmd_rescrub(args)
    elif args.command == "migrate":
        cmd_migrate_channels(args)
    elif args.command == "maintenance":
        cmd_maintenance(args)
    elif args.command == "comms":
        from synapt.recall.comms import ledger, read_body, send
        if args.comms_command == "send":
            receipt = send(args.to, read_body(args.file), from_agent=args.from_agent)
            print(f"receipt {receipt.message_id or '-'} state={receipt.state}: {receipt.detail}")
        else:
            for receipt in ledger(args.to):
                print(f"receipt {receipt.message_id or '-'} state={receipt.state}: {receipt.detail}")


if __name__ == "__main__":
    main()

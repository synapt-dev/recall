"""What the person allowed on this computer, project by project, in ``~/.synapt/allowed.json``.

THE RULE: a project folder may hold what recall REMEMBERS. It never decides what recall RUNS, where it SENDS, whose KEY
it uses, or which OTHER folder it reads or writes: a project may have come from somebody else, ``.synapt`` and all.
Whatever needs such a decision asks here, and a yes to one thing is no yes to another::

    {"/full/path/project": {"links": {".synapt/recall/index": "/disk/index"}, "root": "/full/path/workspace", "upload": "name/set"}}

links:  these links in this project's store may lead out of it, each to the place it led to when the person said yes.
root:   recall run in this workspace uses the store of that one (written by itself where GRIPSPACE_ROOT says so).
upload: this project's transcripts go to that Hugging Face dataset.

Stdlib only and light: the session-end checkpoint has three seconds and goes through here.
"""

from __future__ import annotations

import json
import os
import shlex
import tempfile
import time
from pathlib import Path


class NotAllowed(ValueError):
    """Recall needs a yes of the person for this project and has none. The message is one line and says how."""


def allowed_file() -> Path:
    return Path.home() / ".synapt" / "allowed.json"


def _read() -> dict:
    """Every line. ValueError when the file is there and is not what we write, so nothing is written over it."""
    file = allowed_file()
    try:
        try:
            text = file.read_text(encoding="utf-8")
        except PermissionError:  # on Windows also for the moment in which another process swaps the file
            from synapt.recall.generations import _on_windows, _retry_on_windows

            if not _on_windows():
                raise
            text = _retry_on_windows(lambda: file.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    said = json.loads(text)
    if not isinstance(said, dict):
        raise ValueError("not a table")
    return said


def allowed(folder: Path) -> dict:
    """The person's lines for the project in *folder*; a file that cannot be read allows nothing."""
    try:
        lines = _read().get(str(folder.resolve()))
    except (OSError, ValueError, RecursionError):
        return {}
    return lines if isinstance(lines, dict) else {}


def allow(folder: Path, **lines: object) -> None:
    """Keep *lines* for the project in *folder*, beside what is there. NotAllowed when the file is damaged.

    ``links=True`` is kept as the links that are there now, with where they lead. A project can bring another link
    with its next update, and a yes said before it came is no yes to that one.
    """
    from synapt.recall._filelock import lock_exclusive, unlock
    from synapt.recall.generations import _atomic_replace_with_retry

    if lines.get("links") is True:
        lines["links"] = links_leading_out(folder)

    file = allowed_file().resolve()  # a link of the person's own, as a dotfiles folder makes, stays one
    file.parent.mkdir(parents=True, exist_ok=True)
    with open(file.with_name(file.name + ".lock"), "a+") as lock:
        lock_exclusive(lock)
        try:
            try:
                said = _read()
            except (ValueError, RecursionError) as exc:
                raise NotAllowed(f"{file} is damaged, so nothing was added to it. Mend or remove it, then try again.") from exc
            key = str(folder.resolve())
            before = said.get(key)
            said[key] = {**(before if isinstance(before, dict) else {}), **lines}
            fd, new = tempfile.mkstemp(dir=file.parent, prefix=file.name)
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as stream:
                    json.dump(said, stream, indent=2)
                _atomic_replace_with_retry(new, file)  # Windows refuses while another process has the old file open
            except BaseException:
                os.unlink(new)
                raise
        finally:
            unlock(lock)


# ---------------------------------------------------------------------------
# links
# ---------------------------------------------------------------------------

_STORES = (".synapt", ".synapse", ".synapse-recall")  # the last two are older places, moved into the first
_LOOKED: dict[str, float] = {}
_LOOK_AGAIN_SECONDS = 60


def has_store(root: Path) -> bool:
    return any(os.path.lexists(root / name) for name in _STORES)


def links_leading_out(root: Path) -> dict[str, str]:
    """Every link in the store of *root* that leads out of it, or is the store itself, and the place it leads to.

    A link is named by its path from *root*. What lies behind such a link is not looked through.
    """
    out: dict[str, str] = {}
    for name in _STORES:
        store = root / name
        for place in (store, store / "recall"):
            if place.is_symlink():
                out[place.relative_to(root).as_posix()] = os.path.realpath(place)
        inside = os.path.realpath(store) + os.sep
        folders = [str(store)]
        while folders:
            try:
                entries = list(os.scandir(folders.pop()))
            except OSError:
                continue  # not there, or closed to recall as well
            for entry in entries:
                if entry.is_symlink():
                    if not (os.path.realpath(entry.path) + os.sep).startswith(inside):
                        out[Path(entry.path).relative_to(root).as_posix()] = os.path.realpath(entry.path)
                elif entry.is_dir(follow_symlinks=False):
                    folders.append(entry.path)
    return out


def _shown(path: Path) -> str:
    return "".join(c if c.isprintable() else "?" for c in str(path))[:300]


def require_store_stays_inside(root: Path) -> None:
    """Return only when each link in the store of *root* that leads out of it is one the person allowed; else NotAllowed.

    Through such a link recall would show, or write into, a file that is not its own.
    """
    now = time.monotonic()
    if now - _LOOKED.get(str(root), -_LOOK_AGAIN_SECONDS) < _LOOK_AGAIN_SECONDS:
        return
    kept = allowed(root).get("links")
    new = [link for link, to in links_leading_out(root).items() if not isinstance(kept, dict) or kept.get(link) != to]
    if new:
        more = f" So do {len(new) - 1} more." if len(new) > 1 else ""
        raise NotAllowed(
            f"recall left the memory of this project alone: {_shown(root / new[0])} is a link that leads out of it.{more} "
            f"Nothing was read or written. Only if you made {'all of them' if more else 'that link'} yourself, run: "
            "synapt recall allow --links --path " + shlex.quote(_shown(root))
        )
    _LOOKED[str(root)] = now

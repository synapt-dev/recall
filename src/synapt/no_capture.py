"""The no-auto-capture file: where it holds, asked by every road that writes a person's words without being asked.

Stdlib only, as synapt.checkpoint is: the SessionEnd hook asks it inside its three-second ceiling, so it must not
import synapt.recall.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

NO_AUTO_CAPTURE = "no-auto-capture"


@dataclass(frozen=True)
class CaptureStop:
    """Why automatic capture is off: the no-auto-capture file that holds, or, when *unreadable*, the one that could
    not be looked for, in *folder*."""

    path: Path
    folder: Path
    unreadable: str = ""

    def line(self) -> str:
        if self.unreadable:
            return (f"recall: automatic capture is off here: could not look in {self.folder} for "
                    f".synapt/recall/{NO_AUTO_CAPTURE} ({self.unreadable}).")
        return (f"recall: automatic capture is off here: {self.path} says no for {self.folder}. "
                "Delete the file to turn it back on.")


def _no_capture_in(folder: Path, store: Path | None = None) -> CaptureStop | None:
    """The stop that *store* (``folder/.synapt/recall`` when None) holds, or None.

    Whatever stands by the name counts, as ``.exists()`` said before: a file, a folder, a link to either. A dangling
    link by the name counts too, and so does a name that cannot be looked at: capture stays off on the safe side.
    """
    store = store if store is not None else folder / ".synapt" / "recall"
    path = store / NO_AUTO_CAPTURE
    try:
        os.stat(path)
    except OSError as exc:
        if os.path.lexists(path):  # a link to nothing, or a loop of links
            return CaptureStop(path, folder)
        if isinstance(exc, (FileNotFoundError, NotADirectoryError)):
            return None
        return CaptureStop(path, folder, exc.strerror or type(exc).__name__)
    return CaptureStop(path, folder)


def _git_top_holding(folder: Path) -> Path | None:
    """The nearest folder at or above *folder*, short of $HOME, that holds a .git (a folder, or a worktree's or
    submodule's file)."""
    home = Path.home().resolve()
    for candidate in (folder, *folder.parents):
        if candidate == home:
            return None
        if os.path.lexists(candidate / ".git"):  # not Path.exists(): on 3.10 it raises in a folder that cannot be read
            return candidate
    return None


def capture_stop(folder: Path, store_in_use: Callable[[], Path]) -> CaptureStop | None:
    """The no-auto-capture that switches automatic capture off for *folder*, or None.

    One in the folder or in any folder above it, up to the top of the git checkout holding it, holds for everything
    below it. The one in the store in use counts as well, wherever that store lies: *store_in_use* names it, and is
    called only when no folder on the way up says no. Outside a checkout, the folder itself and the store in use.
    Nothing above the top, and never the home folder. The nearest holds; the look starts at the folder, not at the
    store.
    """
    start = folder.resolve()
    top = _git_top_holding(start)
    home = Path.home().resolve()
    for candidate in (start, *start.parents):
        if candidate == home:
            break
        stop = _no_capture_in(candidate)
        if stop is not None:
            return stop
        if candidate == top or top is None:
            break
    store = store_in_use()
    return _no_capture_in(store.parent.parent, store)

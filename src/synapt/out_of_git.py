"""Keep a store that recall makes by itself out of the user's git."""

from __future__ import annotations

import os
from pathlib import Path

from synapt.ask_git import ask_git


def keep_out_of_git(store: Path) -> None:
    """Before *store*, ``<root>/.synapt/recall``, is written to: an ignore file in .synapt/ that leaves out the store
    and what an import keeps beside it, ``recall.<something>``.

    Setup says it too, but a hook or a build also runs in a project where setup never ran. What else is in .synapt/
    stays visible to git. An ignore file that says something stays as it is, and so does a store git has files of.
    Never raises: a folder that cannot be written fails where the store itself is written.
    """
    folder = store.parent
    path = folder / ".gitignore"
    if folder.name != ".synapt":
        return
    try:
        if path.exists() and path.read_bytes().strip():
            return
        if store.exists() and _git_has_files_of(store):
            return
        folder.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"# Written by synapt: recall/ holds your transcripts.\n/.gitignore\n/recall/\n/recall.*/\n")
    except OSError:
        pass


def _git_has_files_of(store: Path) -> bool:
    import subprocess  # not at the top: the session-end checkpoint loads this module and has to stay light

    try:
        asked = ask_git(store, "--literal-pathspecs", "ls-files", "--", os.path.realpath(store), timeout=2)
    except (OSError, subprocess.SubprocessError):
        return False
    return asked is not None and asked.returncode == 0 and bool(asked.stdout.strip())

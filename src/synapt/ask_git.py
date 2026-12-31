"""Every question recall puts to git goes through here, so that git answers for the checkout the folder is in.

Stdlib only and subprocess late: the session-end checkpoint has to stay light.
"""

from __future__ import annotations

import os
from pathlib import Path

# Where the person's own settings and git's own programs are. Every other GIT_ variable can name another repository.
_KEPT = {"GIT_CONFIG_GLOBAL", "GIT_CONFIG_SYSTEM", "GIT_CONFIG_NOSYSTEM", "GIT_EXEC_PATH"}

# Said with every question, beside starting git in the top. The first is known to git 2.38 and later; an older one passes
# over it without a word.
_SETTINGS = ("-c", "safe.bareRepository=explicit", "-c", "core.fsmonitor=false")


def checkout_holding(folder: str | Path) -> Path | None:
    """The top of the checkout *folder* is in: the nearest folder at or above it with a .git that git would take, a
    folder with a HEAD or the file of a worktree or submodule. None outside a checkout."""
    start = Path(os.path.realpath(folder))
    for candidate in (start, *start.parents):
        git = candidate / ".git"
        if os.path.isfile(git) or os.path.lexists(git / "HEAD"):
            return candidate
    return None


def main_checkout(folder: str | Path) -> Path | None:
    """The main checkout of *folder*, a linked worktree or a submodule, when both sides say so. Reads files, asks no git.

    An unpacked archive can bring a .git file that names any repository on this computer. So the entry it names has to
    lie in the git folder of that repository, and has to name *folder* back. None for everything else.
    """
    try:
        git = os.path.join(folder, ".git")
        if not os.path.isfile(git):
            return None
        word, _, named = _words(git).partition("gitdir:")
        if word or not named.strip():
            return None
        # Not tidied by name first: a link before a ".." leads elsewhere than the name says.
        named = Path(folder, named.strip())
        entry = Path(os.path.realpath(named))
        repository = next((above for above in (named, *named.parents) if above.name == ".git"), None)
        if repository is None or not entry.is_relative_to(os.path.realpath(repository)):
            return None
        if entry.parent.name == "worktrees":
            back = [os.path.dirname(os.path.join(entry, _words(entry / "gitdir")))]
        else:
            # A submodule. With a sparse checkout git keeps this setting in the second file.
            back = [os.path.join(entry, line.partition("=")[2].strip().strip('"'))
                    for name in ("config", "config.worktree") if os.path.isfile(entry / name)
                    for line in _words(entry / name).splitlines() if line.partition("=")[0].strip() == "worktree"]
        if any(os.path.isdir(at) and os.path.samefile(at, folder) for at in back):
            return Path(os.path.realpath(repository.parent))
    except (OSError, ValueError):
        pass
    return None


def _words(file: str | Path) -> str:
    with open(file, encoding="utf-8", errors="surrogateescape") as f:
        return f.read().strip()


def ask_git(folder: str | Path, *question: str, timeout: float, **how):
    """What git says to *question* about the checkout *folder* is in; None outside a checkout.

    Git is started in the top of the checkout, whatever *folder* is, so a path in *question* is a full one or counts
    from there. The shell's GIT_ variables that can name another repository are left out. The checkout is not named with
    --git-dir: git would leave out its look at who owns it.
    Raises what subprocess.run raises.
    """
    import subprocess

    from synapt.starting import program

    top = checkout_holding(folder)
    if top is None:
        return None
    env = {name: value for name, value in os.environ.items() if not name.startswith("GIT_") or name in _KEPT}
    env.update(how.pop("env", {}))
    return subprocess.run([program("git"), "-C", str(top), *_SETTINGS, *question],
                          capture_output=True, stdin=subprocess.DEVNULL, timeout=timeout, env=env, **how)

"""How recall starts another program, so that a folder it is working in cannot stand in for one.

Stdlib only and light: a session-start hook goes through here.
"""

from __future__ import annotations

import os
import sys

# Python puts the folder it is started in first among the places it imports from. The child leaves that place out before
# it imports anything. (-P does this from 3.11 on; -I would also leave out what a person installed for themselves.)
WITHOUT_THE_FOLDER = "import sys; sys.path[:1] == [''] and sys.path.pop(0)"
_RUN = f"{WITHOUT_THE_FOLDER}; import runpy; runpy.run_module(sys.argv.pop(1), run_name='__main__', alter_sys=True)"


def own_python(module: str, *args: str) -> list[str]:
    """The command that runs our *module* with *args* in a new Python, as ``python -m`` would from an empty folder."""
    return [sys.executable, "-c", _RUN, module, *args]


def program(name: str) -> str:
    """*name* as it is to be started. Windows looks in the folder it is in before PATH, so there it is the full path."""
    return on_path(name + ".exe", os.environ.get("PATH", "")) if os.name == "nt" else name


def on_path(file: str, path: str) -> str:
    """The first *file* in the folders of *path* that are full paths; FileNotFoundError when there is none."""
    for folder in path.split(os.pathsep):
        folder = folder.strip('"')
        if os.path.isabs(folder) and os.path.isfile(os.path.join(folder, file)):
            return os.path.join(folder, file)
    raise FileNotFoundError(2, "No such program on PATH", file)

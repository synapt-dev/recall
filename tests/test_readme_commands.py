"""Every `synapt ...` line in a README shell block is a command the CLI accepts.

A stranger copies these lines first. On 2026-12-16 a clean install of 0.30.1
ran `synapt recall files` and `synapt recall timeline` from the README and got
rc 2, because both are MCP tools with no CLI verb. This row runs each README
command's subcommand path with --help, so a line naming a verb the CLI does not
have fails here instead of on a stranger's machine.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pytest

README = Path(__file__).resolve().parents[1] / "README.md"
_FENCE_OPEN = re.compile(r"^```(bash|sh|shell|console)\s*$")
_STOP = tuple("\"'-<>|&;$(`")


def readme_commands(text: str) -> list[list[str]]:
    """The subcommand path of each `synapt` line inside a shell fence: `synapt`
    and the words after it, stopping at the first quote, flag, comment or shell
    operator. Any other word is kept, so a misspelt verb (`recall Files`) reaches
    the parser and fails there instead of being dropped."""
    found: list[list[str]] = []
    inside = False
    for line in text.splitlines():
        if not inside:
            inside = bool(_FENCE_OPEN.match(line.strip()))
            continue
        if line.strip().startswith("```"):
            inside = False
            continue
        words = line.split("#", 1)[0].split()
        if not words or words[0] != "synapt":
            continue
        path = []
        for word in words[1:]:
            if word.startswith(_STOP):
                break
            path.append(word)
        if path not in found:
            found.append(path)
    return found


def test_the_readme_names_at_least_one_command():
    assert readme_commands(README.read_text(encoding="utf-8")), "no synapt line found in a README shell block"


def test_the_parser_sees_a_line_naming_a_verb_the_cli_lacks():
    """Control for the row below: the extractor keeps the verb it would test."""
    text = "```bash\nsynapt recall files \"src/auth.py\"\n```\n"
    assert readme_commands(text) == [["recall", "files"]]


def test_a_misspelt_verb_is_kept_so_the_parser_rejects_it():
    text = "```bash\nsynapt recall Files x\nsynapt recall files_x\nsynapt recall search \"q\" | head\n```\n"
    assert readme_commands(text) == [["recall", "Files", "x"], ["recall", "files_x"], ["recall", "search"]]


@pytest.mark.parametrize(
    "path", readme_commands(README.read_text(encoding="utf-8")), ids=lambda p: " ".join(["synapt", *p])
)
def test_each_readme_command_is_accepted_by_the_cli(path):
    proc = subprocess.run(
        [sys.executable, "-c", "import sys; from synapt.cli import main; sys.argv = ['synapt', *sys.argv[1:]]; main()", *path, "--help"],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, f"`synapt {' '.join(path)} --help` exited {proc.returncode}:\n{proc.stderr[-800:]}"

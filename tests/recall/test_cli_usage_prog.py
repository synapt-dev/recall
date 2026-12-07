"""Every usage line recall prints names a command the CLI accepts.

recall's parser once had prog="synapt", so `synapt recall build --help` printed
"usage: synapt build ...", and the top-level `synapt` answers "Unknown command: build".
These rows run each recall subcommand's own usage line back through the real entry
point (synapt.cli:main, the pyproject `synapt` script) and through recall's own
console script name (synapt-recall).
"""

from __future__ import annotations

import argparse
import re
import sys

import pytest

from synapt import cli as top
from synapt.recall import cli as recall_cli


def _subcommands() -> dict[str, str]:
    """{name or alias: the canonical verb its usage line names}."""
    parser = recall_cli.make_parser()
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            return {name: sub.prog.split()[-1] for name, sub in sorted(action.choices.items())}
    raise AssertionError("recall's parser has no subcommands")


def _run(argv: list[str], entry, capsys) -> tuple[int, str]:
    old = sys.argv
    sys.argv = argv
    try:
        with pytest.raises(SystemExit) as exc:
            entry()
    finally:
        sys.argv = old
    out = capsys.readouterr()
    code = exc.value.code if isinstance(exc.value.code, int) else (0 if exc.value.code is None else 1)
    return code, out.out + out.err


def _usage_command(text: str, sub: str) -> list[str]:
    m = re.search(r"usage: (.*?) " + re.escape(sub) + r"\b", text)
    assert m, f"no usage line naming {sub!r} in:\n{text[:400]}"
    return m.group(1).split() + [sub]


SUBS = _subcommands()


def test_recall_has_subcommands_to_check():
    # Control: an empty list would make every row below pass over nothing.
    assert len(SUBS) >= 10, SUBS


@pytest.mark.parametrize("sub", sorted(SUBS))
def test_every_recall_usage_line_names_a_command_synapt_accepts(sub, capsys):
    code, text = _run(["synapt", "recall", sub, "--help"], top.main, capsys)
    assert code == 0, text[:400]
    words = _usage_command(text, SUBS[sub])   # an alias (sleep) prints its canonical verb (consolidate)
    assert words[0] == "synapt", words
    code2, text2 = _run(words + ["--help"], top.main, capsys)
    assert "Unknown command" not in text2, f"usage names {' '.join(words)!r}, and the CLI refuses it:\n{text2[:300]}"
    assert code2 == 0, text2[:400]


def test_the_console_script_names_itself(capsys):
    code, text = _run(["/somewhere/bin/synapt-recall", "build", "--help"], recall_cli.main, capsys)
    assert code == 0, text[:400]
    assert "usage: synapt-recall build" in text, text[:300]


def test_a_neighbouring_console_script_is_not_mistaken_for_recall(capsys):
    # synapt-recall-server shares the prefix; only the exact name selects "synapt-recall".
    code, text = _run(["/somewhere/bin/synapt-recall-server", "build", "--help"], recall_cli.main, capsys)
    assert code == 0, text[:400]
    assert "usage: synapt recall build" in text, text[:300]


def test_the_hand_written_maintenance_usage_names_a_command_synapt_accepts(capsys):
    # maintenance with no action prints its own usage line (not argparse's), so it gets its own row. It names
    # "synapt maintenance status", which the top level forwards to recall, so that line was already right.
    code, text = _run(["synapt", "recall", "maintenance"], top.main, capsys)
    assert code == 2, text[:300]
    words = _usage_command(text, "maintenance")
    code2, text2 = _run(words + ["--help"], top.main, capsys)
    assert "Unknown command" not in text2, text2[:300]
    assert code2 == 0, text2[:300]

"""Every pack verb takes its options before, after or between its words. Python
3.10 and 3.11 bound the verb and the remote at the first word they met, so an
option between them left the remote "unrecognized"; the rows compare the parsed
values, so a wrong value shows as well as a refusal."""
import argparse
import subprocess
import sys

import pytest

from synapt.recall import cli
from synapt.recall import transcript_pack as tp
from synapt.recall import transcript_pack_origin as tpo
from synapt.recall.core import project_index_dir

from tests.recall.test_pack_repair import needs_rename_over_open, world  # noqa: F401

FIELDS = ("verb", "remote", "index", "write", "show_text", "verify")

VERB_OPTIONS = {
    "push": [["--index", "F"]],
    "fetch": [["--index", "F"]],
    "repair": [["--write"], ["--show-text"], ["--index", "F"]],
}


def parsed(argv):
    ns = cli.make_parser("synapt recall").parse_args(argv)
    return {k: getattr(ns, k) for k in FIELDS}


def refused(argv, capsys):
    with pytest.raises(SystemExit) as stop:
        cli.make_parser("synapt recall").parse_args(argv)
    return stop.value.code, capsys.readouterr().err


def orders(verb, groups):
    every = [word for group in groups for word in group]
    first, rest = groups[0], [word for group in groups[1:] for word in group]
    yield [*every, verb, "R"]
    yield [verb, *every, "R"]
    yield [verb, "R", *every]
    yield [*first, verb, *rest, "R"]
    yield [verb, *first, "R", *rest]


@pytest.mark.parametrize("verb", sorted(VERB_OPTIONS))
def test_options_first_last_or_between_give_the_same_values(verb):
    groups = VERB_OPTIONS[verb]
    want = {"verb": verb, "remote": "R", "index": "F", "write": ["--write"] in groups,
            "show_text": ["--show-text"] in groups, "verify": False}
    for order in orders(verb, groups):
        assert parsed(["pack", *order]) == want, order


@pytest.mark.parametrize("argv", [
    ["push", "A", "B"],
    ["push", "--index", "F", "A", "B"],
    ["push", "A", "--index", "F", "B"],
    ["repair", "--write", "A", "B"],
])
def test_two_remotes_are_still_refused(argv, capsys):
    code, err = refused(["pack", *argv], capsys)
    assert code == 2
    assert err.rstrip().endswith("synapt recall: error: unrecognized arguments: B"), err


@pytest.mark.parametrize("argv", [["repair", "--bogus", "R"], ["repair", "R", "--bogus"], ["--bogus"]])
def test_an_unknown_option_is_still_refused(argv, capsys):
    code, err = refused(["pack", *argv], capsys)
    assert code == 2
    assert "synapt recall: error: unrecognized arguments: --bogus" in err, err


def test_a_verb_that_is_not_one_is_still_refused(capsys):
    code, err = refused(["pack", "--index", "F", "nope", "R"], capsys)
    assert code == 2
    assert "synapt recall pack: error: argument verb: invalid choice: 'nope'" in err, err


@pytest.mark.parametrize("argv, want", [
    (["repair"], {"verb": "repair", "write": False}),
    (["repair", "--write"], {"verb": "repair", "write": True}),
    (["--write", "repair"], {"verb": "repair", "write": True}),
    ([], {"verb": None, "write": False}),
    (["--verify"], {"verb": None, "write": False, "verify": True}),
])
def test_no_remote_is_as_before(argv, want):
    got = parsed(["pack", *argv])
    assert got == {"remote": None, "index": None, "show_text": False, "verify": False, **want}


def test_an_older_python_calling_back_into_the_parse_ends(monkeypatch):
    # 3.10 and 3.11 run parse_known_intermixed_args through parse_known_args;
    # this stand-in does the same, so a pack parser that sends every
    # parse_known_args to it again would never end
    calls = []

    def calling_back(self, args=None, namespace=None):
        calls.append(self.prog)
        return self.parse_known_args(args, namespace)

    monkeypatch.setattr(argparse.ArgumentParser, "parse_known_intermixed_args", calling_back)
    parser = cli.make_parser("synapt recall")
    for _ in range(2):
        ns = parser.parse_args(["pack", "repair", "R", "--write"])
        assert (ns.verb, ns.remote, ns.write) == ("repair", "R", True)
    assert calls == ["synapt recall pack", "synapt recall pack"]


@needs_rename_over_open
def test_synapt_recall_pack_repair_write_remote_as_a_person_types_it(world, tmp_path):
    index = project_index_dir(world["project"])
    tp.seal_closed_sessions(world["transcripts"], index)
    remote = tmp_path / "remote"
    tpo.push_to_remote(index, remote)
    pfile = tp.pack_path(index)
    pfile.write_bytes(pfile.read_bytes()[:-8])
    (world["transcripts"] / "cccc3333.jsonl").unlink()
    entry = "import sys; from synapt.cli import main; sys.argv = ['synapt', *sys.argv[1:]]; main()"
    done = subprocess.run([sys.executable, "-c", entry, "recall", "pack", "repair", "--write", str(remote)],
                          cwd=world["project"], env=world["env"], stdin=subprocess.DEVNULL,
                          capture_output=True, text=True, timeout=120)
    assert "unrecognized arguments" not in done.stderr, done.stderr
    assert done.returncode == 1, done.stdout + done.stderr
    seg = remote / f"{tp.session_pack_row(index, 'cccc3333')['sha256']}.gz"
    assert f"a whole copy is at {seg}" in done.stdout, done.stdout

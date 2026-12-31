"""Recall puts its questions to git in the checkout a folder is in, and to that one only."""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

import pytest

from synapt.ask_git import ask_git, checkout_holding
from synapt.out_of_git import keep_out_of_git
from synapt.recall import cli, code_git, core, journal

ENV = {"GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1", "GIT_AUTHOR_NAME": "a", "GIT_AUTHOR_EMAIL": "a@b.test",
       "GIT_COMMITTER_NAME": "a", "GIT_COMMITTER_EMAIL": "a@b.test"}


def _git(*args, cwd, stdin=""):
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")} | ENV
    done = subprocess.run(["git", *map(str, args)], cwd=cwd, env=env, input=stdin, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    return done.stdout.strip()


@pytest.fixture
def clone(tmp_path, monkeypatch):
    for name in [n for n in os.environ if n.startswith("GIT_")]:
        monkeypatch.delenv(name)
    for name, value in ENV.items():
        monkeypatch.setenv(name, value)
    src = tmp_path / "src"
    (src / "deep").mkdir(parents=True)
    _git("init", "-q", "-b", "main", ".", cwd=src)
    (src / "deep" / "f.txt").write_text("one\n")
    _git("add", "-A", ".", cwd=src)
    _git("commit", "-q", "-m", "outer", cwd=src)
    _git("clone", "-q", src, "clone", cwd=tmp_path)
    return tmp_path / "clone"


def test_from_a_folder_below_the_answers_are_the_checkouts(clone):
    deep = clone / "deep"
    assert journal._get_branch(str(deep)) == "main"
    assert [line.split(" ", 1)[1] for line in journal._get_recent_commits(str(deep))] == ["outer"]
    assert [span.line_end for span in code_git.blame_range(deep, "f.txt", 1, 1)] == [1]
    assert [commit.subject for commit in code_git.file_history(deep, "f.txt")] == ["outer"]
    assert Path(code_git.top_of(deep)) == clone.resolve()


@pytest.mark.parametrize("tracked", (True, False))
def test_a_store_git_has_files_of_gets_no_ignore_file(clone, tracked):
    store = clone / ".synapt" / "recall"
    store.mkdir(parents=True)
    (store / "x").write_text("x")
    if tracked:
        _git("add", "-f", store / "x", cwd=clone)
    keep_out_of_git(store)
    assert (clone / ".synapt" / ".gitignore").exists() is not tracked


def test_the_shells_git_variables_name_no_other_repository(clone, tmp_path, monkeypatch):
    other = tmp_path / "other"
    other.mkdir()
    _git("init", "-q", "-b", "elsewhere", ".", cwd=other)
    monkeypatch.setenv("GIT_DIR", str(other / ".git"))
    monkeypatch.setenv("GIT_WORK_TREE", str(other))
    monkeypatch.setenv("GIT_INDEX_FILE", str(tmp_path / "none"))
    assert journal._get_branch(str(clone)) == "main"
    assert ask_git(clone, "ls-files", timeout=30).stdout


def test_the_persons_own_settings_still_count(clone, tmp_path, monkeypatch):
    mine = tmp_path / "mine"
    mine.write_text("[my]\n\tword = kept\n")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(mine))
    assert ask_git(clone, "config", "my.word", timeout=30, text=True).stdout == "kept\n"


def test_a_worktree_and_a_submodule_answer_for_themselves(clone, tmp_path):
    _git("worktree", "add", "-q", "-b", "side", tmp_path / "side", cwd=clone)
    (tmp_path / "side" / "sub").mkdir()
    assert journal._get_branch(str(tmp_path / "side" / "sub")) == "side"
    _git("-c", "protocol.file.allow=always", "submodule", "add", "-q", "-b", "main", tmp_path / "src", "part", cwd=clone)
    _git("checkout", "-q", "-b", "inside", cwd=clone / "part")
    assert checkout_holding(clone / "part" / "deep") == (clone / "part").resolve()
    assert journal._get_branch(str(clone / "part")) == "inside"


def test_a_checkout_reached_through_a_link(clone, tmp_path):
    link = tmp_path / "link"
    try:
        link.symlink_to(clone, target_is_directory=True)
    except OSError:
        pytest.skip("no links here")
    assert checkout_holding(link / "deep") == clone.resolve()
    assert [commit.subject for commit in code_git.file_history(link / "deep", "f.txt")] == ["outer"]
    (link / ".synapt" / "recall").mkdir(parents=True)
    (link / ".synapt" / "recall" / "x").write_text("x")
    _git("add", "-f", ".synapt/recall/x", cwd=clone)
    keep_out_of_git(link / ".synapt" / "recall")
    assert not (clone / ".synapt" / ".gitignore").exists()


def test_a_git_folder_with_nothing_in_it_is_passed_over(clone):
    (clone / "deep" / ".git").mkdir()
    assert checkout_holding(clone / "deep") == clone.resolve()


def test_outside_a_checkout(tmp_path):
    if checkout_holding(tmp_path) is not None:
        pytest.skip("the temporary folder is itself in a checkout")
    assert ask_git(tmp_path, "ls-files", timeout=30) is None
    assert journal._get_branch(str(tmp_path)) == "" and journal._get_recent_commits(str(tmp_path)) == []
    with pytest.raises(ValueError, match="not a git repository"):
        code_git.file_history(tmp_path, "f.txt")


def test_the_main_checkout_of_a_worktree_is_not_the_shells(clone, tmp_path, monkeypatch):
    _git("worktree", "add", "-q", tmp_path / "linked", cwd=clone)
    assert core._git_main_worktree_root(tmp_path / "linked").resolve() == clone.resolve()
    monkeypatch.setenv("GIT_DIR", str(tmp_path / "src" / ".git"))
    assert core._git_main_worktree_root(tmp_path / "linked").resolve() == clone.resolve()


def test_no_module_starts_git_by_itself():
    source = Path(cli.__file__).resolve().parents[1]
    starts = [f"{path.relative_to(source).as_posix()}:{number}" for path in sorted(source.rglob("*.py"))
              for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
              if re.search(r"\[(program\()?[\"']git[\"']", line)]
    assert [start.rsplit(":", 1)[0] for start in starts] == ["ask_git.py"], starts

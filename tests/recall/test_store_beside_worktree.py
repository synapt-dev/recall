"""Which store recall uses from a git worktree that sits beside its main folder.

A linked worktree beside its main folder never passes the main folder on the way up, so the
walk that looks for a nearer store ran on to $HOME or / and took any store it met: a shared
projects folder above both, or debris left at the temp folder's root. A store is used because
the worktree belongs to it, never because a path upward happens to reach it.

Every row builds its folders under its own tmp_path, sets no root, and prints the store it
resolved.
"""

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

WHO = ["-c", "user.name=t", "-c", "user.email=t@t"]


def _git(*args, cwd):
    subprocess.run(["git", *WHO, *args], cwd=cwd, check=True, capture_output=True, stdin=subprocess.DEVNULL)


def _repo(path):
    path.mkdir(parents=True)
    _git("init", "-q", cwd=path)
    _git("commit", "-q", "--allow-empty", "-m", "init", cwd=path)
    return path


def _linked(main, path, branch=None):
    _git("worktree", "add", "-q", str(path), "-b", branch or path.name, cwd=main)
    return path


def _store(root):
    store = root / ".synapt" / "recall"
    store.mkdir(parents=True, exist_ok=True)
    (store / "knowledge.jsonl").write_text("")  # recall counts a store as begun from this file on
    return root


def _of(root):
    return (root / ".synapt" / "recall").resolve()


def _files(root):
    return {p.relative_to(root): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


@pytest.fixture
def ambient(tmp_path, monkeypatch):
    from synapt.recall.core import _gripspace_cache

    for var in ("SYNAPT_RECALL_ROOT", "GRIPSPACE_ROOT", "SYNAPT_RECALL_WORKTREE", "HF_TOKEN"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    _gripspace_cache.clear()
    return tmp_path


def _used(start, monkeypatch):
    from synapt.recall.core import _gripspace_cache, project_data_dir

    monkeypatch.chdir(start)
    _gripspace_cache.clear()
    used = project_data_dir().resolve()
    print(f"store={used}")
    return used


@pytest.mark.parametrize("main_holds", ["nothing yet", "a store"])
def test_beside_its_main_a_worktree_uses_main_and_not_the_folder_above(ambient, monkeypatch, main_holds):
    shared = _store(ambient / "projects")
    main = _repo(shared / "repo")
    if main_holds == "a store":
        _store(main)
    assert _used(_linked(main, shared / "repo-feat"), monkeypatch) == _of(main)


def test_a_store_two_folders_up_is_not_taken_either(ambient, monkeypatch):
    # The shape of a store left at the temp folder's root, outside HOME, where the walk would reach /.
    top = _store(ambient / "tmp")
    main = _repo(top / "t" / "repo")
    assert _used(_linked(main, top / "t" / "repo-feat"), monkeypatch) == _of(main)


def test_inside_its_main_a_worktree_still_uses_main(ambient, monkeypatch):
    main = _repo(_store(ambient / "projects") / "repo")
    assert _used(_linked(main, main / "wt" / "feat"), monkeypatch) == _of(main)


def test_inside_its_main_a_store_between_the_worktree_and_main_still_wins(ambient, monkeypatch):
    main = _repo(ambient / "repo")
    between = _store(main / "wt")
    assert _used(_linked(main, between / "feat"), monkeypatch) == _of(between)


def test_a_worktree_in_a_workspace_without_a_store_uses_main_outside_it(ambient, monkeypatch):
    top = _store(ambient / "top")
    space = top / "space"
    (space / ".grip").mkdir(parents=True)
    main = _repo(top / "elsewhere" / "repo")
    assert _used(_linked(main, space / "repo-feat"), monkeypatch) == _of(main)


def test_a_worktree_in_a_workspace_that_holds_a_store_uses_it(ambient, monkeypatch):
    top = _store(ambient / "top")
    space = _store(top / "space")
    (space / ".grip").mkdir()
    main = _repo(top / "elsewhere" / "repo")
    assert _used(_linked(main, space / "repo-feat"), monkeypatch) == _of(space)


def test_a_worktree_with_its_own_store_uses_it(ambient, monkeypatch):
    shared = _store(ambient / "projects")
    worktree = _store(_linked(_repo(shared / "repo"), shared / "repo-feat"))
    assert _used(worktree, monkeypatch) == _of(worktree)


def test_a_workspace_around_both_is_used_and_not_the_store_above_it(ambient, monkeypatch):
    space = _store(ambient / "projects") / "space"
    (space / ".grip").mkdir(parents=True)
    main = _repo(space / "repo")
    assert _used(_linked(main, space / "repo-feat"), monkeypatch) == _of(space)


@pytest.mark.parametrize("start", ["a repo in the griptree", "the griptree itself"])
def test_a_linked_griptree_beside_its_gripspace_uses_the_gripspace(ambient, monkeypatch, start):
    # An older (gr1) linked griptree: its own folder is the workspace where it stands, so the walk ends there.
    top = _store(ambient / "top")
    space = top / "space"
    (space / ".gitgrip").mkdir(parents=True)
    (space / ".gitgrip" / "griptrees.json").write_text("{}")
    main = _repo(space / "app")
    tree = top / "space-feat"
    (tree / ".gitgrip").mkdir(parents=True)
    (tree / ".gitgrip" / "griptree.json").write_text("{}")
    _linked(main, tree / "app", branch="feat")
    assert _used(tree / "app" if start == "a repo in the griptree" else tree, monkeypatch) == _of(space)


def test_a_start_reached_through_a_link_gives_the_same_store(ambient, monkeypatch):
    shared = _store(ambient / "projects")
    main = _repo(shared / "repo")
    _linked(main, shared / "repo-feat")
    link = ambient / "link"
    try:
        link.symlink_to(shared, target_is_directory=True)
    except OSError:
        pytest.skip("this system does not let the test make a link")
    assert _used(link / "repo-feat", monkeypatch) == _of(main)


# A submodule, a repository with its git folder elsewhere and a worktree of a bare repository have a .git
# FILE too, but no main folder that is a checkout: they walk as before.

def _submodule(project, name="lib"):
    lib = _repo(project.parent / "sources" / name)
    _git("-c", "protocol.file.allow=always", "submodule", "add", "-q", str(lib), name, cwd=project)
    return project / name


def test_a_submodule_uses_the_store_of_the_project_holding_it(ambient, monkeypatch):
    project = _store(_repo(ambient / "projects" / "proj"))
    assert _used(_submodule(project), monkeypatch) == _of(project)


def test_a_submodule_uses_a_store_above_its_project(ambient, monkeypatch):
    shared = _store(ambient / "projects")
    assert _used(_submodule(_repo(shared / "proj")), monkeypatch) == _of(shared)


def test_a_repository_with_its_git_folder_elsewhere_uses_a_store_above_it(ambient, monkeypatch):
    shared = _store(ambient / "projects")
    repo = shared / "repo"
    (ambient / "gitdirs").mkdir()
    _git("init", "-q", "--separate-git-dir", str(ambient / "gitdirs" / "repo.git"), str(repo), cwd=ambient)
    _git("commit", "-q", "--allow-empty", "-m", "init", cwd=repo)
    assert _used(repo, monkeypatch) == _of(shared)


@pytest.mark.parametrize("where", ["inside the bare repository's folder", "beside it"])
def test_a_worktree_of_a_bare_repository_walks_as_before(ambient, monkeypatch, where):
    top = _store(ambient / "top")
    bare = top / "proj" / ".bare"
    _git("clone", "-q", "--bare", str(_repo(ambient / "sources" / "proj")), str(bare), cwd=ambient)
    worktree = (top / "proj" / "main") if where == "inside the bare repository's folder" else (top / "wt" / "main")
    _git("worktree", "add", "-q", str(worktree), "-b", "feat", cwd=bare)
    expected = _of(top / "proj") if where == "inside the bare repository's folder" else _of(top)
    assert _used(worktree, monkeypatch) == expected


def _export(out, path=None):
    from synapt.recall.cli import cmd_export

    cmd_export(SimpleNamespace(output=str(out), path=str(path) if path else None,
                               exclude_transcripts=False, exclude_channels=False))


def test_export_from_a_beside_worktree_names_main_store(ambient, monkeypatch, capsys):
    shared = _store(ambient / "projects")
    main = _store(_repo(shared / "repo"))
    (main / ".synapt" / "recall" / "reminders.json").write_text("[]")
    worktree = _linked(main, shared / "repo-feat")
    monkeypatch.chdir(worktree)
    _export(ambient / "out.synapt-archive")
    assert f"store={_of(main)}" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        _export(ambient / "new" / "out.synapt-archive", worktree)
    said = capsys.readouterr().err
    print(said)
    assert f"uses the store at {_of(main)}," in said and str(_of(shared)) not in said


def _run(args, cwd, env):
    return subprocess.run([sys.executable, "-m", "synapt.recall.cli", *args], cwd=cwd, env=env, capture_output=True,
                          text=True, encoding="utf-8", errors="replace", stdin=subprocess.DEVNULL, timeout=120)


def _env(**extra):
    env = {k: v for k, v in os.environ.items()
           if k not in ("SYNAPT_RECALL_ROOT", "GRIPSPACE_ROOT", "SYNAPT_RECALL_WORKTREE", "HF_TOKEN")}
    import synapt.recall

    src = str(Path(synapt.recall.__file__).resolve().parents[2])  # the code under test, not an installed copy
    env.update(HF_HUB_OFFLINE="1", PYTHONPATH=os.pathsep.join(filter(None, [src, env.get("PYTHONPATH")])), **extra)
    return env


def _journal_write(worktree, env):
    done = _run(["journal", "--write", "--focus", "made-up focus", "--next", "made-up next"], worktree, env)
    print(done.stdout, done.stderr)
    assert done.returncode == 0, done.stderr


def test_the_real_command_writes_into_main_store(ambient):
    shared = _store(ambient / "projects")
    main = _repo(shared / "repo")
    worktree = _linked(main, shared / "repo-feat")
    home, tmp = ambient / "home", ambient / "tmpdir"
    home.mkdir()
    tmp.mkdir()
    was = _files(shared / ".synapt")
    _journal_write(worktree, _env(HOME=str(home), TMPDIR=str(tmp), USERPROFILE=str(home)))
    print(f"store={_of(main)}")
    assert (_of(main) / "worktrees" / "repo-feat" / "journal.jsonl").is_file()
    assert _files(shared / ".synapt") == was


def _tree_of(folder):
    """Every file under *folder* with its size and time, to see whether a run touched it."""
    if not folder.is_dir():
        return None
    return {str(p): (p.stat().st_size, p.stat().st_mtime_ns) for p in folder.rglob("*") if p.is_file()}


def test_the_real_command_with_this_process_home_and_temp_folder(ambient):
    # No HOME or TMPDIR of its own: the defaults a person has. A store in the folder above the worktree
    # (the temp folder holds this test's folders) is what the walk used to reach.
    shared = _store(ambient / "projects")
    main = _repo(shared / "repo")
    worktree = _linked(main, shared / "repo-feat")
    home = Path.home()
    was_home, was_shared = _tree_of(home / ".synapt"), _files(shared / ".synapt")
    _journal_write(worktree, _env())
    print(f"store={_of(main)}")
    assert (_of(main) / "worktrees" / "repo-feat" / "journal.jsonl").is_file()
    assert _files(shared / ".synapt") == was_shared
    assert _tree_of(home / ".synapt") == was_home


def test_the_real_command_in_a_submodule_writes_into_the_project_store(ambient):
    project = _store(_repo(ambient / "projects" / "proj"))
    submodule = _submodule(project)
    home = Path.home()
    was_home = _tree_of(home / ".synapt")
    _journal_write(submodule, _env())
    print(f"store={_of(project)}")
    assert (_of(project) / "worktrees" / "lib" / "journal.jsonl").is_file()
    assert not (project / ".git" / "modules" / ".synapt").exists()
    assert _tree_of(home / ".synapt") == was_home


# ---------------------------------------------------------------------------
# One line on stderr says where a beside worktree's earlier entries lie
# ---------------------------------------------------------------------------

NOTE = "[recall] a store above this worktree, "


def _beside(top, left_above):
    shared = _store(top / "projects")
    if left_above:
        (shared / ".synapt" / "recall" / "worktrees" / "repo-feat").mkdir(parents=True)
        (shared / ".synapt" / "recall" / "worktrees" / "repo-feat" / "journal.jsonl").write_text("")
    return shared, _linked(_repo(shared / "repo"), shared / "repo-feat")


def test_the_line_names_the_folder_once_and_stdout_is_unchanged(ambient):
    shared, worktree = _beside(ambient / "left", left_above=True)
    _, twin = _beside(ambient / "clean", left_above=False)
    home, tmp = ambient / "home", ambient / "tmpdir"
    home.mkdir()
    tmp.mkdir()
    env = _env(HOME=str(home), TMPDIR=str(tmp), USERPROFILE=str(home))
    was = _files(shared / ".synapt")
    listed, listed_twin = _run(["journal", "--list"], worktree, env), _run(["journal", "--list"], twin, env)
    assert NOTE in listed.stderr and NOTE not in listed_twin.stderr
    assert listed.stdout == listed_twin.stdout
    wrote = _run(["journal", "--write", "--focus", "made-up focus"], worktree, env)
    print(wrote.stderr)
    left = shared.resolve() / ".synapt" / "recall" / "worktrees" / "repo-feat"
    assert wrote.returncode == 0 and wrote.stderr.count(NOTE) == 1
    assert f"{NOTE}{left}, holds entries filed under this worktree's name (repo-feat). " in wrote.stderr
    assert _files(shared / ".synapt") == was


def test_the_line_does_not_claim_a_same_named_folder_of_another_project(ambient):
    shared = _store(ambient / "projects")
    other = _linked(_repo(shared / "other"), shared / "other-wt" / "feat", branch="other-feat")
    ours = _linked(_repo(shared / "repo"), shared / "repo-wt" / "feat", branch="repo-feat")
    home, tmp = ambient / "home", ambient / "tmpdir"
    home.mkdir()
    tmp.mkdir()
    env = _env(HOME=str(home), TMPDIR=str(tmp), USERPROFILE=str(home))
    theirs = _run(["journal", "--write", "--focus", "made-up focus of the other project"], other,
                  {**env, "SYNAPT_RECALL_ROOT": str(shared)})
    assert theirs.returncode == 0, theirs.stderr
    left = shared.resolve() / ".synapt" / "recall" / "worktrees" / "feat"
    assert (left / "journal.jsonl").is_file()
    listed = _run(["journal", "--list"], ours, env)
    print(listed.stderr)
    assert listed.returncode == 0, listed.stderr
    assert f"{NOTE}{left}, holds entries filed under this worktree's name (feat). " in listed.stderr
    assert "If recall was run here before, they are its earlier entries;" in listed.stderr
    assert "entries for this worktree are in" not in listed.stderr
    assert "other project" not in listed.stdout


def test_the_look_above_runs_once_per_worktree_found_or_not(ambient, monkeypatch, capsys):
    from synapt.recall import core

    _, missing = _beside(ambient / "miss", left_above=False)
    _, found = _beside(ambient / "hit", left_above=True)
    looks = []
    walk = core._folder_filed_above
    monkeypatch.setattr(core, "_folder_filed_above", lambda *a: looks.append(a) or walk(*a))
    monkeypatch.setattr(core, "_ENTRIES_LEFT_ABOVE_LOOKED", set())
    monkeypatch.setattr(core, "_ENTRIES_LEFT_ABOVE_NOTED", set())
    for start in (missing, missing, found, found):
        _used(start, monkeypatch)
    err = capsys.readouterr().err
    with capsys.disabled():
        print(f"looks={len(looks)} notes={err.count(NOTE)}")
    assert len(looks) == 2
    assert err.count(NOTE) == 1


def test_the_line_is_quiet_for_a_store_above_without_this_worktree(ambient, monkeypatch, capsys):
    _, worktree = _beside(ambient, left_above=False)
    _used(worktree, monkeypatch)
    assert NOTE not in capsys.readouterr().err


def test_the_line_is_quiet_inside_the_main_folder(ambient, monkeypatch, capsys):
    shared = _store(ambient / "projects")
    (shared / ".synapt" / "recall" / "worktrees" / "feat").mkdir(parents=True)
    main = _repo(shared / "repo")
    _used(_linked(main, main / "wt" / "feat"), monkeypatch)
    assert NOTE not in capsys.readouterr().err


def test_the_line_is_quiet_in_a_submodule(ambient, monkeypatch, capsys):
    project = _store(_repo(ambient / "projects" / "proj"))
    (project / ".synapt" / "recall" / "worktrees" / "lib").mkdir(parents=True)
    _used(_submodule(project), monkeypatch)
    assert NOTE not in capsys.readouterr().err

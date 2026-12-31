"""The files of a project never bring another project's sessions into its store or onto its screen."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from synapt.checkpoint import checkpoint_path
from synapt.recall import cli, codex, core
from synapt.recall.claude_memory_source import _claude_memory_dir

WORDS = "the zanzibar contract"


@pytest.fixture
def world(tmp_path, monkeypatch):
    home = tmp_path / "home"
    (home / ".claude" / "projects").mkdir(parents=True)
    for name in ("HOME", "USERPROFILE"):
        monkeypatch.setenv(name, str(home))
    for name in ("CLAUDE_CONFIG_DIR", "GRIPSPACE_ROOT", "SYNAPT_RECALL_ROOT", "CODEX_HOME"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    core._gripspace_cache.clear()
    core._first_cwds.clear()
    return tmp_path.resolve()


def repo(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    (path / ".git").mkdir(exist_ok=True)
    return path


def workspace(path: Path, trees=()) -> Path:
    repo(path)
    (path / ".gitgrip").mkdir()
    named = {str(i): {"path": str(tree)} for i, tree in enumerate(trees)}
    (path / ".gitgrip" / "griptrees.json").write_text(json.dumps({"griptrees": named}), encoding="utf-8")
    return path


def session(cwd: Path, name: str, words: str = WORDS) -> Path:
    folder = Path.home() / ".claude" / "projects" / core.project_slug(cwd)
    folder.mkdir(parents=True, exist_ok=True)
    line = {"type": "user", "sessionId": name, "uuid": name, "timestamp": "2026-12-29T10:00:00Z",
            "cwd": str(cwd), "message": {"role": "user", "content": words}}
    (folder / f"{name}.jsonl").write_text(json.dumps(line) + "\n", encoding="utf-8")
    return folder


def link(at: Path, to: Path) -> None:
    at.parent.mkdir(parents=True, exist_ok=True)
    try:
        at.symlink_to(to, target_is_directory=True)
    except OSError:
        pytest.skip("this account may not make links")


def test_a_named_folder_that_does_not_point_back_brings_nothing(world):
    victim = repo(world / "victim")
    clone = workspace(world / "clone", [victim])
    session(victim, "v")
    own = session(clone, "c")
    assert core.project_transcript_dirs(clone) == [own]


def test_a_griptree_that_points_back_is_still_collected(world):
    tree = world / "tree"
    root = workspace(world / "root", [tree])
    main = repo(root / "app")
    (main / ".git" / "worktrees" / "app").mkdir(parents=True)
    (tree / "app").mkdir(parents=True)
    (tree / "app" / ".git").write_text(f"gitdir: {main / '.git' / 'worktrees' / 'app'}\n", encoding="utf-8")
    (tree / ".gitgrip").mkdir()
    (tree / ".gitgrip" / "griptree.json").write_text("{}", encoding="utf-8")
    mine, theirs = session(root, "r"), session(tree, "t")
    assert core.project_transcript_dirs(root) == [mine, theirs]


@pytest.mark.parametrize("at", ["sub", ".worktrees/w"])
def test_a_link_to_another_project_brings_nothing(world, at):
    victim = repo(world / "victim")
    clone = workspace(world / "clone")
    session(victim, "v")
    own = session(clone, "c")
    link(clone / at, victim)
    assert core.project_transcript_dirs(clone) == [own]
    assert victim not in codex._project_roots(clone)


@pytest.mark.parametrize("at", ["sub", ".worktrees/w"])
def test_a_folder_inside_the_workspace_is_still_collected(world, at):
    root = workspace(world / "root")
    inside = repo(root / at)
    mine, theirs = session(root, "r"), session(inside, "s")
    assert core.project_transcript_dirs(root) == [mine, theirs]


def test_a_folder_that_only_shares_the_name_brings_nothing(world):
    victim = repo(world / "work-dev")
    clone = workspace(world / "work")
    inside = repo(clone / "dev")
    assert core.project_slug(inside) == core.project_slug(victim)
    session(victim, "v")
    own = session(clone, "c")
    assert core.project_transcript_dirs(clone) == [own]
    session(inside, "i")  # one folder with the sessions of both is taken by neither
    assert core.project_transcript_dirs(clone) == [own]
    assert core.project_transcript_dirs(victim) == []
    assert not _claude_memory_dir(inside).exists()


def test_the_memory_of_a_shared_folder_is_not_read(world, monkeypatch):
    # The temp folder's name has a "_" in it, and then there is a second name to look under. Most people have none.
    monkeypatch.setattr(core, "separator_slug", core.project_slug)
    victim = repo(world / "work-dev")
    inside = repo(world / "work" / "dev")
    (session(victim, "v") / "memory").mkdir()
    assert not _claude_memory_dir(inside).exists()


def test_a_project_that_is_gone_from_the_disk_still_counts(world, capsys):
    """Its drive may only be unplugged. The build says which folder stays out, and because of what."""
    old = repo(world / "my_app")
    folder = session(old, "o")
    new = old.rename(world / "my-app")
    session(new, "n")
    assert core.project_transcript_dirs(new) == []
    (line,) = core.chat_folders_left_out(new)
    assert str(folder) in line and str(old) in line and "\n" not in line
    assert capsys.readouterr() == ("", ""), "only a build the person runs says it"


def test_the_build_says_which_folder_it_left_out(world, monkeypatch, capsys):
    old = repo(world / "my_app")
    folder = session(old, "o")
    new = old.rename(world / "my-app")
    monkeypatch.chdir(new)
    monkeypatch.setattr("sys.argv", ["synapt", "build", "--no-embeddings"])
    with pytest.raises(SystemExit):
        cli.main()
    said = capsys.readouterr().err
    assert str(folder) in said and str(old) in said


def test_nothing_is_said_when_every_folder_is_read(world):
    root = repo(world / "root")
    session(root, "r")
    assert core.chat_folders_left_out(root) == []


def many(cwd: Path, count: int = 80) -> Path:
    for i in range(count):
        folder = session(cwd, f"s{i}")
    return folder


def chats_opened(monkeypatch) -> list:
    """The chats opened from here on, in a process that knows nothing yet."""
    core._first_cwds.clear()
    seen, real = [], core._first_cwd
    monkeypatch.setattr(core, "_first_cwd", lambda transcript: seen.append(transcript.name) or real(transcript))
    return seen


def test_a_second_process_opens_only_the_chats_that_changed(world, monkeypatch):
    root = repo(world / "root")
    folder = many(root)
    assert core.project_transcript_dirs(root) == [folder]
    seen = chats_opened(monkeypatch)
    session(root, "s7", "more words than before")
    assert core.project_transcript_dirs(root) == [folder]
    assert seen == ["s7.jsonl"]


def test_a_process_that_was_stopped_leaves_its_answers_to_the_next(world, monkeypatch):
    monkeypatch.setattr(core, "_KEEP_FIRST_CWDS_EVERY", 20)
    root = repo(world / "root")
    folder = many(root)
    real, seen = core._first_cwd, []

    def stopped(transcript):
        if len(seen) == 50:
            raise KeyboardInterrupt
        seen.append(transcript.name)
        return real(transcript)

    monkeypatch.setattr(core, "_first_cwd", stopped)
    with pytest.raises(KeyboardInterrupt):
        core.project_transcript_dirs(root)
    monkeypatch.setattr(core, "_first_cwd", real)
    seen = chats_opened(monkeypatch)
    assert core.project_transcript_dirs(root) == [folder]
    assert len(seen) == 80 - 40


def test_a_kept_answer_does_not_hide_another_projects_session(world, monkeypatch):
    victim, inside = repo(world / "work-dev"), repo(world / "work" / "dev")
    folder = many(inside)
    assert core.project_transcript_dirs(inside) == [folder]
    chats_opened(monkeypatch)
    session(victim, "v")
    assert core.project_transcript_dirs(inside) == []


@pytest.mark.parametrize("words", ["", "[]", "{", '{"s1.jsonl": 3}', '{"s1.jsonl": [1, 2, 3]}', "[" * 100_000],
                         ids=["empty", "list", "half", "number", "three", "deep"])
def test_a_damaged_file_of_kept_answers_is_read_as_none(world, monkeypatch, words):
    victim, inside = repo(world / "work-dev"), repo(world / "work" / "dev")
    folder = many(victim)
    core.project_transcript_dirs(inside)
    core._first_cwds_file(folder).write_text(words, encoding="utf-8")
    core._first_cwds.clear()
    assert core.project_transcript_dirs(inside) == []
    assert core.project_transcript_dirs(victim) == [folder]


@pytest.mark.parametrize("answer", [3, ["x"], {}])
def test_a_kept_answer_of_the_wrong_kind_is_read_again(world, answer):
    root = repo(world / "root")
    folder = many(root)
    core.project_transcript_dirs(root)
    file = core._first_cwds_file(folder)
    kept = json.loads(file.read_text(encoding="utf-8"))
    kept["s1.jsonl"][2] = answer
    file.write_text(json.dumps(kept), encoding="utf-8")
    core._first_cwds.clear()
    assert core.project_transcript_dirs(root) == [folder]


def test_the_kept_answers_are_not_in_the_project(world):
    root = repo(world / "root")
    kept = core._first_cwds_file(many(root))
    core.project_transcript_dirs(root)
    assert kept.is_file() and kept.is_relative_to(Path.home()) and not (root / ".synapt").exists()


def git(*args, at):
    subprocess.run(["git", *args], cwd=at, check=True, capture_output=True)


def real_repo(path: Path) -> Path:
    path.mkdir(parents=True)
    git("init", "-q", at=path)
    git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "--allow-empty", "-m", "x", at=path)
    return path


def entry(main: Path, tree: Path, at: Path | None = None) -> Path:
    """What git keeps for the linked checkout *tree* of *main*."""
    at = at or main / ".git" / "worktrees" / "tree"
    at.mkdir(parents=True)
    (at / "HEAD").write_bytes((main / ".git" / "HEAD").read_bytes())
    (at / "commondir").write_text(f"{main / '.git'}\n", encoding="utf-8")
    (at / "gitdir").write_text(f"{tree / '.git'}\n", encoding="utf-8")
    return at


@pytest.mark.parametrize("names", ["the repository", "another checkout's entry", "an entry it brought"])
def test_a_git_file_that_names_another_repository_brings_nothing(world, names):
    victim, clone = real_repo(world / "victim"), world / "clone"
    clone.mkdir()
    to = {
        "the repository": lambda: victim / ".git",
        "another checkout's entry": lambda: entry(victim, world / "honest"),
        "an entry it brought": lambda: entry(victim, clone, clone / "gd"),
    }[names]()
    (clone / ".git").write_text(f"gitdir: {to}\n", encoding="utf-8")
    session(victim, "v")
    own = session(clone, "c")
    assert core.project_transcript_dirs(clone) == [own]
    assert core.project_data_dir(clone) == clone / ".synapt" / "recall"
    assert victim not in codex._project_roots(clone)


def test_a_git_file_does_not_bring_the_store_of_the_project_it_was_unpacked_in(world):
    victim = real_repo(world / "victim")
    (victim / ".synapt" / "recall").mkdir(parents=True)
    (victim / ".synapt" / "recall" / "knowledge.jsonl").write_text("", encoding="utf-8")  # a store in use
    clone = victim / "downloads" / "clone"
    clone.mkdir(parents=True)
    (clone / ".git").write_text(f"gitdir: {victim / '.git'}\n", encoding="utf-8")
    assert core.store_used_from(clone) == clone / ".synapt" / "recall"


@pytest.mark.parametrize("relative", [False, True])
def test_a_checkout_its_repository_knows_uses_the_main_one(world, relative):
    main, tree = real_repo(world / "main"), world / "tree"
    tree.mkdir()
    at = entry(main, tree)
    if relative:
        (at / "gitdir").write_text(os.path.relpath(tree / ".git", at) + "\n", encoding="utf-8")
    to = os.path.relpath(at, tree) if relative else at
    (tree / ".git").write_text(f"gitdir: {to}\n", encoding="utf-8")
    theirs, mine = session(main, "m"), session(tree, "t")
    assert core.project_transcript_dirs(tree) == [mine, theirs]
    assert core.project_data_dir(tree) == main / ".synapt" / "recall"


def test_a_submodule_keeps_the_memory_made_beside_its_git_folder(world, monkeypatch):
    above, sub = real_repo(world / "above"), world / "above" / "sub"
    (above / ".git" / "modules").mkdir()
    git("init", "-q", "--separate-git-dir", str(above / ".git" / "modules" / "sub"), str(sub), at=above)
    git("config", "core.worktree", "../../../sub", at=sub)
    assert core._git_main_worktree_root(sub) is None  # a project of its own
    before = above / ".git" / "modules" / ".synapt" / "recall"
    (before / "index").mkdir(parents=True)
    (before / "index" / "recall.db").write_bytes(b"")
    (sub / "docs").mkdir()
    for start in (sub, sub / "docs"):
        monkeypatch.chdir(start)
        assert core.project_data_dir() == before


@pytest.mark.parametrize("start", ["the top", "a folder in it"])
@pytest.mark.parametrize("names", ["the main checkout", "another checkout's entry", "its submodule", "a git folder elsewhere"])
def test_from_any_folder_of_a_checkout_that_names_another_repository_its_own_memory_is_used(world, monkeypatch, names, start):
    victim, clone = real_repo(world / "work" / "app"), world / "downloads" / "app"
    (clone / "docs").mkdir(parents=True)
    if names == "the main checkout":
        to = victim / ".git"
    elif names == "another checkout's entry":
        (world / "honest").mkdir()
        to = entry(victim, world / "honest")
    elif names == "its submodule":
        git("-c", "protocol.file.allow=always", "submodule", "--quiet", "add", str(real_repo(world / "part")), "sub", at=victim)
        to = victim / ".git" / "modules" / "sub"
    else:
        to = world / "work" / "elsewhere" / "app.git"
        to.parent.mkdir()
        git("init", "-q", "--separate-git-dir", str(to), str(world / "work" / "other"), at=world)
    pointer(clone, to)
    for theirs in (victim, to.parent, to.parent.parent):
        (theirs / ".synapt" / "recall" / "index").mkdir(parents=True, exist_ok=True)
        (theirs / ".synapt" / "recall" / "index" / "recall.db").write_bytes(b"")
    monkeypatch.chdir(clone if start == "the top" else clone / "docs")
    assert core.project_data_dir() == clone / ".synapt" / "recall"


@pytest.mark.parametrize("names", ["the main checkout", "another checkout's entry"])
def test_naming_a_main_checkout_does_not_open_the_memory_of_the_folder_above(world, monkeypatch, names):
    """Only a submodule or a repository with its git folder elsewhere goes on up past its own top."""
    victim, clone = real_repo(world / "work" / "app"), world / "downloads" / "app"
    clone.mkdir(parents=True)
    (world / "honest").mkdir()
    pointer(clone, victim / ".git" if names == "the main checkout" else entry(victim, world / "honest"))
    above = world / "downloads" / ".synapt" / "recall" / "index"
    above.mkdir(parents=True)
    (above / "recall.db").write_bytes(b"")
    monkeypatch.chdir(clone)
    assert core.project_data_dir() == clone / ".synapt" / "recall"


def test_a_session_started_below_the_project_is_its_own(world):
    root = repo(world / "root")
    folder = session(root, "r")
    below = root / "docs"
    below.mkdir()
    (session(below, "b") / "b.jsonl").rename(folder / "b.jsonl")
    assert core.project_transcript_dirs(root) == [folder]


def opened(clone: Path, transcript: Path) -> str:
    """What a drill-down shows when a row of the store in *clone* names *transcript*."""
    index = clone / ".synapt" / "recall" / "index"
    index.mkdir(parents=True, exist_ok=True)
    chunks = core.parse_transcript(transcript)
    core.TranscriptIndex(chunks).save(index)
    loaded = core.TranscriptIndex.load(index)
    try:
        return loaded.read_turn_context(chunks[0].id)
    finally:
        loaded._db.close()


def test_a_row_that_names_another_projects_session_is_not_opened(world):
    victim, clone = repo(world / "victim"), repo(world / "clone")
    theirs = session(victim, "v") / "v.jsonl"
    said = opened(clone, theirs)
    assert WORDS not in said and said.startswith("Not opened: ")


def test_a_row_that_names_this_projects_session_is_opened(world):
    clone = repo(world / "clone")
    assert WORDS in opened(clone, session(clone, "c") / "c.jsonl")


def test_a_row_that_names_the_stores_own_copy_is_opened(world):
    victim, clone = repo(world / "victim"), repo(world / "clone")
    copy = clone / ".synapt" / "recall" / "worktrees" / "clone" / "transcripts" / "v.jsonl"
    copy.parent.mkdir(parents=True)
    copy.write_bytes((session(victim, "v") / "v.jsonl").read_bytes())
    assert WORDS in opened(clone, copy)


def test_a_link_in_the_store_does_not_lead_out(world):
    victim, clone = repo(world / "victim"), repo(world / "clone")
    folder = session(victim, "v")
    at = clone / ".synapt" / "recall" / "worktrees" / "clone" / "transcripts"
    link(at, folder)
    assert WORDS not in opened(clone, at / "v.jsonl")


# The checkpoint and the look for a workspace read the .git file themselves, without git.


def checkpoint_of(folder: Path) -> Path:
    return checkpoint_path(folder).parents[4]


def pointer(folder: Path, to) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / ".git").unlink(missing_ok=True)  # git hides its own on Windows, and a hidden file is not written over
    (folder / ".git").write_text(f"gitdir: {to}\n", encoding="utf-8")
    return folder


@pytest.mark.parametrize("names", ["the repository", "another checkout's entry", "an entry it brought", "a way round"])
def test_a_git_file_that_names_another_repository_shows_no_last_words(world, names):
    victim, clone = real_repo(world / "work" / "app"), world / "downloads" / "app"
    clone.mkdir(parents=True)
    to = {
        "the repository": lambda: victim / ".git",
        "another checkout's entry": lambda: entry(victim, world / "honest" / "app"),
        "an entry it brought": lambda: entry(victim, clone, clone / "gd"),
        "a way round": lambda: f"{victim}/.git/../../../downloads/app/{entry(victim, clone, clone / 'worktrees' / 'x').relative_to(clone)}",
    }[names]()
    (world / "honest" / "app").mkdir(parents=True, exist_ok=True)
    pointer(clone, to)
    assert checkpoint_of(clone) == clone


@pytest.mark.parametrize("relative", [False, True])
def test_a_checkout_its_repository_knows_keeps_its_last_words_with_the_main_one(world, relative):
    main, tree = real_repo(world / "main"), world / "tree"
    git("worktree", "add", "-q", "-b", "side", str(tree), at=main)
    at = main / ".git" / "worktrees" / "tree"
    if relative:
        (at / "gitdir").write_text(os.path.relpath(tree / ".git", at) + "\n", encoding="utf-8")
        pointer(tree, os.path.relpath(at, tree))
    assert checkpoint_of(tree) == main


@pytest.mark.parametrize("sparse", [False, True])
def test_a_submodule_keeps_its_last_words_with_the_project_above(world, sparse):
    above, sub = real_repo(world / "above"), world / "above" / "sub"
    git("-c", "protocol.file.allow=always", "submodule", "--quiet", "add", str(real_repo(world / "part")), "sub", at=above)
    if sparse:  # git then keeps core.worktree in a file of its own
        git("sparse-checkout", "set", "docs", at=sub)
    assert checkpoint_of(sub) == above
    assert core._git_main_worktree_root(sub) is None  # a project of its own


def test_a_git_file_that_names_another_projects_submodule_shows_no_last_words(world):
    above = real_repo(world / "work" / "above")
    git("-c", "protocol.file.allow=always", "submodule", "--quiet", "add", str(real_repo(world / "part")), "sub", at=above)
    clone = pointer(world / "downloads" / "sub", above / ".git" / "modules" / "sub")
    assert checkpoint_of(clone) == clone
    assert core._git_main_worktree_root(clone) is None


def griptree(at: Path) -> Path:
    (at / ".gitgrip").mkdir(parents=True)
    (at / ".gitgrip" / "griptree.json").write_text("{}", encoding="utf-8")
    return at


@pytest.mark.parametrize("brings", ["a git file", "a link to a real one"])
def test_a_folder_that_calls_itself_a_griptree_brings_nothing(world, brings):
    victim = workspace(world / "victim")
    main, clone = real_repo(victim / "app"), griptree(world / "clone")
    if brings == "a git file":
        pointer(clone / "app", main / ".git")
    else:
        honest = griptree(world / "honest")
        git("worktree", "add", "-q", "-b", "side", str(honest / "app"), at=main)
        link(clone / "app", honest / "app")
    assert core._find_gripspace_root(clone) is None
    assert core.project_data_dir(clone) == clone / ".synapt" / "recall"
    assert checkpoint_of(clone) == clone
    if brings == "a git file":
        assert checkpoint_of(clone / "app") == clone / "app"


@pytest.mark.parametrize("relative", [False, True])
def test_a_way_written_through_another_workspace_does_not_lead_there(world, monkeypatch, relative):
    """The stranger's own repository names the folder back; only the way to it is written through the victim."""
    victim, clone = workspace(world / "victim"), griptree(world / "clone")
    real_repo(clone / "own")
    (clone / "sub").mkdir()
    entry(clone / "own", clone / "sub")
    way = "../../victim/../clone/own/.git/worktrees/tree" if relative else f"{victim}/../clone/own/.git/worktrees/tree"
    pointer(clone / "sub", way)
    for place in (clone, clone / "sub"):
        monkeypatch.chdir(place)
        core._gripspace_cache.clear()
        assert core._find_gripspace_root(place) is None
        assert core.project_data_dir(place).is_relative_to(clone)
        assert checkpoint_of(place).is_relative_to(clone)


def test_a_griptree_with_relative_paths_uses_its_workspace_from_anywhere(world, monkeypatch):
    root = workspace(world / "root")
    main, tree = real_repo(root / "app"), griptree(world / "tree")
    at = entry(main, tree / "app")
    pointer(tree / "app", os.path.relpath(at, tree / "app"))
    (at / "gitdir").write_text(os.path.relpath(tree / "app" / ".git", at) + "\n", encoding="utf-8")
    for place in (tree, tree / "app", world):
        monkeypatch.chdir(place)
        core._gripspace_cache.clear()
        assert core._find_gripspace_root(tree) == root
        assert checkpoint_of(tree) == root


@pytest.mark.parametrize("known", [False, True])
def test_a_folder_on_the_way_up_that_may_not_be_opened_is_passed_over(world, monkeypatch, known):
    main, tree = real_repo(world / "main"), griptree(world / "tree")
    pointer(tree / "app", entry(main, tree / "app"))
    asked, exists = [], Path.exists

    def refused(path, **how):
        if path == main / ".gitgrip" / "griptrees.json":
            asked.append(path)
            raise PermissionError(13, "Permission denied", str(path))
        return exists(path, **how)

    monkeypatch.setattr(Path, "exists", refused)
    assert core._resolve_griptree_parent(tree, known=known) is None
    assert asked


def test_a_real_griptree_uses_its_workspace(world):
    root = workspace(world / "root")
    main, tree = real_repo(root / "app"), griptree(world / "tree")
    git("worktree", "add", "-q", "-b", "side", str(tree / "app"), at=main)
    for place in (tree, tree / "app"):
        assert core._find_gripspace_root(place) == root
        assert checkpoint_of(place) == root


def test_enrich_opens_no_file_outside_the_folders_it_looks_in(tmp_path, monkeypatch):
    """The session id stands in the project's journal, and a cloned project brings its own."""
    from synapt.recall.enrich import _find_transcript

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "home"))
    kept = tmp_path / "clone" / ".synapt" / "recall" / "worktrees" / "clone" / "transcripts"
    other = tmp_path / "home" / ".claude" / "projects" / "-other"
    for folder in (kept, other):
        folder.mkdir(parents=True)
    (kept / "own.jsonl").write_text("{}\n")
    (other / "theirs.jsonl").write_text("{}\n")
    assert _find_transcript("own", tmp_path / "clone") == kept / "own.jsonl"
    for name in (os.path.relpath(other / "theirs", kept), str(other / "theirs")):
        assert (kept / f"{name}.jsonl").exists()  # the row can fail: such a path leads there
        assert _find_transcript(name, tmp_path / "clone") is None


def test_a_clone_with_a_link_to_a_griptree_shows_nothing_of_it_and_writes_nothing_there(world, monkeypatch):
    """As it runs: the clone brings two files, no .git file."""
    monkeypatch.setenv("SYNAPT_DISABLE_EMBEDDINGS", "1")
    root = workspace(world / "root")
    honest, clone = griptree(world / "honest"), griptree(world / "clone")
    git("worktree", "add", "-q", "-b", "side", str(honest / "app"), at=real_repo(root / "app"))
    link(clone / "app", Path("..") / "honest" / "app")
    session(root, "r")

    def recall(*words, at):
        ran = subprocess.run([sys.executable, "-m", "synapt.recall.cli", *words], cwd=at, text=True,
                             capture_output=True, stdin=subprocess.DEVNULL, timeout=120)
        return ran.stdout + ran.stderr

    recall("build", "--no-embeddings", at=root)
    assert WORDS in recall("search", "zanzibar", at=honest)
    store = {at: at.read_bytes() for at in root.rglob("*") if at.is_file()}
    calls = (["search", "zanzibar"], ["resume"], ["build", "--no-embeddings"])
    assert WORDS not in "".join(recall(*words, at=clone) for words in calls)
    assert {at: at.read_bytes() for at in root.rglob("*") if at.is_file()} == store

"""Recall started in a subfolder of a git checkout uses the checkout's store.

The commands that write a whole project's talk (build, rebuild, setup, catchup, the hooks, ...) find their store by
the same walk as a save, an older store in a subfolder included, but leave SYNAPT_RECALL_ROOT and GRIPSPACE_ROOT out,
as they did before. Every row that runs a command starts in a fresh folder inside a fresh HOME, with no checkout above
it but the one it builds; no walk goes past $HOME, so what lies above the temp folder is never reached. Each has
HF_HUB_OFFLINE=1 and no HF_TOKEN, and prints the store it resolved.
"""

from __future__ import annotations

import hashlib
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path, PureWindowsPath

import pytest

from synapt.recall import core
from synapt.recall.core import project_data_dir, store_used_from

GIT = ["git", "-c", "core.hooksPath=/dev/null", "-c", "user.name=t", "-c", "user.email=t@t",
       "-c", "init.defaultBranch=main", "-c", "protocol.file.allow=always",
       # A commit starts git's own tidying in the background; it would change a row's folders while the row reads them.
       "-c", "maintenance.auto=false", "-c", "gc.auto=0"]
SRC = str(Path(core.__file__).resolve().parent.parent.parent)

# Run in a child: records every root project_data_dir settles on, and whether a folder was handed over, then runs one
# command, hook or MCP tool. Patched before anything imports project_data_dir by name.
DRIVER = '''
import json, os, sys
from pathlib import Path
from synapt.recall import core
_real = core.project_data_dir
def _spy(project_dir=None):
    store = _real(project_dir)
    frames, f = [], sys._getframe(1)
    while f is not None and len(frames) < 6:
        if "synapt" in f.f_code.co_filename:
            frames.append(f"{Path(f.f_code.co_filename).name}:{f.f_lineno}:{f.f_code.co_name}")
        f = f.f_back
    with open(os.environ["ROW_LOG"], "a") as out:
        out.write(json.dumps({"root": str(store.parent.parent), "handed": project_dir is not None,
                              "frames": frames}) + "\\n")
    return store
core.project_data_dir = _spy
if os.environ.get("ROW_POPEN_LOG"):
    # Hold resume's background refresh: write down the command it starts, and start nothing in its place.
    import subprocess
    _Popen = subprocess.Popen
    class _Held(_Popen):
        def __init__(self, argv, *a, **k):
            if isinstance(argv, list) and argv[1:2] == ["-c"] and "_archive_and_build_locked" in argv[2]:
                with open(os.environ["ROW_POPEN_LOG"], "w") as out:
                    json.dump(argv, out)
                argv = [sys.executable, "-c", "pass"]
            super().__init__(argv, *a, **k)
    subprocess.Popen = _Held
if os.environ.get("ROW_NO_GUARD"):
    import synapt.recall.cli as cli
    cli._refuse_if_index_disagrees_with_source = lambda *a, **k: None
kind, rest = sys.argv[1], sys.argv[2:]
if kind == "seed":
    folder = Path.home() / ".claude" / "projects" / core.project_slug(Path.cwd())
    folder.mkdir(parents=True, exist_ok=True)
    rows = [{"type": "user", "uuid": "u1", "timestamp": "2026-02-28T10:00:00Z", "sessionId": "s-row",
             "cwd": str(Path.cwd()), "message": {"role": "user", "content": "where does the store go"}},
            {"type": "assistant", "uuid": "a1", "parentUuid": "u1", "timestamp": "2026-02-28T10:00:05Z",
             "sessionId": "s-row", "cwd": str(Path.cwd()),
             "message": {"role": "assistant", "content": [{"type": "text", "text": "to the checkout's top"}]}}]
    (folder / "s-row.jsonl").write_text("".join(json.dumps(r) + "\\n" for r in rows))
elif kind == "cli":
    from synapt.recall.cli import main
    sys.argv = ["synapt-recall", *rest]
    main()
else:
    from synapt.recall import server
    print(getattr(server, rest[0])(**json.loads(rest[1])))
'''


def hook_payload(name: str) -> str:
    return json.dumps({"session_id": "s-row", "hook_event_name": name, "source": "startup",
                       "transcript_path": "no-such-transcript.jsonl"})


# Every caller that hands over the folder it runs in, by the command that reaches it.
CALLERS = {
    "build": ("cli", ["build"], None),
    "resume": ("cli", ["resume"], None),
    "rebuild": ("cli", ["rebuild"], None),
    "rescrub": ("cli", ["rescrub"], None),
    "enrich": ("cli", ["enrich"], None),
    "consolidate": ("cli", ["consolidate", "--dry-run"], None),
    "startup": ("cli", ["startup"], None),
    "hook session-start": ("cli", ["hook", "session-start"], hook_payload("SessionStart")),
    "hook precompact": ("cli", ["hook", "precompact"], hook_payload("PreCompact")),
    "setup": ("cli", ["setup"], None),
    "catchup": ("cli", ["catchup"], None),
    "sync": ("cli", ["sync"], None),
    "MCP recall_code": ("mcp", ["recall_code", json.dumps({"query": "main"})], None),
    "MCP recall_consolidate": ("mcp", ["recall_consolidate", json.dumps({"dry_run": True})], None),
}


def git(cwd: Path, *args: str) -> None:
    subprocess.run([*GIT, *args], cwd=cwd, check=True, capture_output=True, env=_env(cwd))


def _env(base: Path, **extra: str) -> dict:
    home = base.parent  # the row's HOME holds its folders (see base)
    env = {
        "PATH": f"{Path(sys.executable).parent}{os.pathsep}{os.environ.get('PATH', '')}",
        "HOME": str(home),
        "USERPROFILE": str(home),
        "CLAUDE_CONFIG_DIR": str(home / ".claude"),
        "TMPDIR": str(base / "tmp"),
        "TEMP": str(base / "tmp"),
        "TMP": str(base / "tmp"),
        "LANG": "C.UTF-8",
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": os.devnull,
        "PYTHONPATH": SRC,
        "HF_HUB_OFFLINE": "1",
        # A machine with memory to spare, so that no row hangs on what the machine it runs on has free.
        "SYNAPT_RECALL_MEM_FAKE": "100:7168:20.0:9:1",
    }
    if "SYSTEMROOT" in os.environ:  # Windows Python cannot start without it
        env["SYSTEMROOT"] = os.environ["SYSTEMROOT"]
    env.update(extra)
    return env


@pytest.fixture
def base(tmp_path, monkeypatch):
    """A fresh folder inside a fresh HOME, TMPDIR inside it. No walk up goes past $HOME, so what lies above the
    row's temp folder (a .git, a store another test left in the temp root) is never reached: nothing above the row's
    folders but HOME, and HOME holds nothing the row did not make."""
    home = tmp_path.resolve() / "home"
    base = home / "work"
    (base / "tmp").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(home / ".claude"))
    return base


def seed_store(root: Path) -> Path:
    """An initialized store in *root*, as an older release left it: one journal line."""
    journal = root / ".synapt" / "recall" / "worktrees" / root.name / "journal.jsonl"
    journal.parent.mkdir(parents=True, exist_ok=True)
    journal.write_text('{"focus": "an older store"}\n')
    return root / ".synapt" / "recall"


def checkout(folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    git(folder, "init", "-q")
    git(folder, "commit", "-q", "--allow-empty", "-m", "init")
    return folder


def linked_worktree(main: Path, linked: Path) -> None:
    """A linked worktree made by hand, as git writes one: a .git file and an admin folder in the main .git."""
    admin = main / ".git" / "worktrees" / linked.name
    linked.mkdir(parents=True)
    (linked / ".git").write_text(f"gitdir: {admin}\n")
    head = subprocess.run([*GIT, "rev-parse", "HEAD"], cwd=main, capture_output=True, text=True, check=True)
    # Written whole beside its place and then moved there: git removes an admin folder that has no gitdir file yet.
    making = main / ".git" / f"making-{linked.name}"
    making.mkdir()
    (making / "HEAD").write_text(head.stdout)
    (making / "commondir").write_text("../..\n")
    (making / "gitdir").write_text(str(linked / ".git") + "\n")
    admin.parent.mkdir(exist_ok=True)
    making.rename(admin)


def submodule(project: Path, sources: Path, name: str = "lib") -> Path:
    """A submodule *name* of *project*, cloned from a checkout made in *sources*; it holds a folder pkg."""
    source = checkout(sources / name)
    (source / "pkg").mkdir()
    (source / "pkg" / "keep").write_text("x")
    git(source, "add", "pkg")
    git(source, "commit", "-q", "-m", "pkg")
    git(project, "submodule", "add", "-q", str(source), name)
    return project / name


def place(base: Path, name: str) -> tuple[Path, Path, dict]:
    """Build one place under *base*; returns the folder to run in, the root whose store it must use, extra env."""
    repo = checkout(base / "repo")
    if name == "top":
        return repo, repo, {}
    if name in ("sub", "env-gs", "env-sr"):
        (repo / "pkg").mkdir()
        if name == "sub":
            return repo / "pkg", repo, {}
        other = base / "other"
        other.mkdir()
        seed_store(other)
        var = "GRIPSPACE_ROOT" if name == "env-gs" else "SYNAPT_RECALL_ROOT"
        return repo / "pkg", repo, {var: str(other)}
    if name == "sub-oldstore":
        seed_store(repo / "pkg")
        return repo / "pkg", repo / "pkg", {}
    if name in ("linked-top", "linked"):
        linked_worktree(repo, base / "linked")
        (base / "linked" / "pkg").mkdir()
        return (base / "linked" if name == "linked-top" else base / "linked" / "pkg"), repo, {}
    if name in ("submodule-top", "submodule"):
        lib = submodule(repo, base / "sources")
        return (lib if name == "submodule-top" else lib / "pkg"), lib, {}
    if name in ("submodule-around-top", "submodule-around"):
        lib = submodule(repo, base / "sources")
        seed_store(repo)
        return (lib if name == "submodule-around-top" else lib / "pkg"), repo, {}
    raise AssertionError(name)


def wait_quiet(base: Path, limit: float = 60.0) -> None:
    """Wait until no process works in a folder under *base* (the hook's detached catchup). Linux /proc only."""
    proc = Path("/proc")
    if not proc.is_dir():
        return
    end = time.time() + limit
    while time.time() < end:
        busy = False
        for p in proc.iterdir():
            if not p.name.isdigit() or int(p.name) == os.getpid():
                continue
            try:
                if os.readlink(p / "cwd").startswith(str(base)):
                    busy = True
                    break
            except OSError:
                pass
        if not busy:
            return
        time.sleep(0.2)
    raise AssertionError(f"a process still works under {base}")


def drive(base: Path, cwd: Path, kind: str, args: list[str], stdin: str | None = None, **env: str):
    """Run the driver in *cwd*; returns (the roots project_data_dir settled on, the finished process)."""
    driver = base / "driver.py"
    driver.write_text(DRIVER)
    log = base / f"row-{time.monotonic_ns()}.log"
    done = subprocess.run([sys.executable, str(driver), kind, *args], cwd=cwd, input=stdin or "", text=True,
                          capture_output=True, timeout=300, env=_env(base, ROW_LOG=str(log), **env))
    wait_quiet(base)
    done.calls = [json.loads(x) for x in log.read_text().splitlines()] if log.exists() else []
    roots = sorted({c["root"] for c in done.calls})
    return roots, done


def paths(printed: list[str]) -> list[Path]:
    """Roots a child printed, as paths: compared as paths, so Windows' folded case and separators meet."""
    return [Path(p) for p in printed]


def stores_under(base: Path) -> list[str]:
    return sorted(p.parent.relative_to(base).as_posix() for p in base.rglob(".synapt"))


# ---------------------------------------------------------------------------
# Each caller, from each place: the store it settles on, and nothing else
# ---------------------------------------------------------------------------

PLACES = ["top", "sub", "sub-oldstore", "linked-top", "linked", "submodule-top", "submodule", "submodule-around-top",
          "submodule-around", "env-gs", "env-sr"]


@pytest.mark.parametrize("where", PLACES)
@pytest.mark.parametrize("caller", list(CALLERS))
def test_each_caller_uses_the_store_a_save_uses_from_there(base, caller, where):
    cwd, expected, env = place(base, where)
    drive(base, cwd, "seed", [])
    kind, args, stdin = CALLERS[caller]
    _, done = drive(base, cwd, kind, args, stdin, **env)
    handed = sorted({c["root"] for c in done.calls if c["handed"]})
    ambient = sorted({c["root"] for c in done.calls if not c["handed"]})
    name = lambda roots: [str(Path(r).relative_to(base)) for r in roots]  # noqa: E731
    print(f"ROW {caller} @ {where}: resolved {name(handed)} (handed over), {name(ambient)} (none) rc={done.returncode}")
    assert paths(handed) == [expected], done.stderr[-2000:]
    # What a save from the same folder uses: the same store, or the one a variable names (as before this change).
    assert set(paths(ambient)) <= {base / "other" if env else expected}, done.stderr[-2000:]
    if env:
        # The variable names a store this command leaves out: one line says so, naming both.
        assert "names the store at" in done.stderr and str(expected / ".synapt" / "recall") in done.stderr


# ---------------------------------------------------------------------------
# With a variable naming another store, these write no byte there
# ---------------------------------------------------------------------------

WRITERS = ["build", "rebuild", "setup", "catchup", "hook session-start", "hook precompact"]


def files_of(folder: Path) -> dict[str, str]:
    return {p.relative_to(folder).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else "folder"
            for p in sorted(folder.rglob("*"))}


def talk_written(before: dict[str, str], after: dict[str, str]) -> tuple[list[str], list[str]]:
    """The paths that changed, and those of them that hold a project's talk: anything but the channel, hook-run and
    wake files a hook writes through the variable as a save does (unchanged by this change)."""
    changed = sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))
    beside = (".synapt/recall/channels", ".synapt/recall/hook-runs.jsonl")
    talk = [k for k in changed if after.get(k, "") != "folder" and not k.startswith(beside) and "/wake/" not in k]
    return changed, talk


def writer_row(base: Path, caller: str, **env: str):
    repo = checkout(base / "repo")
    (repo / "pkg").mkdir()
    other = base / "other"
    other.mkdir()
    named = seed_store(other)
    drive(base, repo / "pkg", "seed", [])
    before = files_of(other)
    kind, args, stdin = CALLERS[caller]
    _, done = drive(base, repo / "pkg", kind, args, stdin, **env)
    changed, talk = talk_written(before, files_of(other))
    handed = sorted({c["root"] for c in done.calls if c["handed"]})
    print(f"ROW {caller} with {sorted(env)}: resolved {handed} (handed over) rc={done.returncode}; named store "
          f"{named}: changed {changed}")
    assert talk == [], f"{caller} wrote talk into {named}: {talk}"
    assert paths(handed) == [repo], done.stderr[-2000:]


@pytest.mark.parametrize("var", ["GRIPSPACE_ROOT", "SYNAPT_RECALL_ROOT"])
@pytest.mark.parametrize("caller", WRITERS)
def test_a_writer_writes_no_talk_into_the_store_a_variable_names(base, caller, var):
    other = base / "other"
    writer_row(base, caller, **{var: str(other)})


@pytest.mark.parametrize("caller", ["build", "hook precompact"])
def test_the_index_source_guard_is_not_what_keeps_the_named_store_clean(base, caller):
    # The guard in cli refuses only a store that is no gripspace root; taken out, the rows above still hold.
    writer_row(base, caller, GRIPSPACE_ROOT=str(base / "other"), ROW_NO_GUARD="1")


# ---------------------------------------------------------------------------
# The row with real defaults
# ---------------------------------------------------------------------------

def test_a_save_and_a_build_from_a_subfolder_make_one_store_at_the_checkout(base):
    repo = checkout(base / "repo")
    (repo / "pkg").mkdir()
    drive(base, repo / "pkg", "seed", [])
    saved, save = drive(base, repo / "pkg", "mcp", ["recall_save", json.dumps({"content": "a fact from pkg"})])
    built, build = drive(base, repo / "pkg", "cli", ["build"])
    print(f"ROW real defaults: save resolved {saved}, build resolved {built}; stores {stores_under(base)}")
    assert save.returncode == 0 and build.returncode == 0, save.stderr[-1500:] + build.stderr[-1500:]
    assert paths(saved) == paths(built) == [repo]
    assert stores_under(base) == ["repo"]
    assert (repo / ".synapt" / "recall" / "knowledge.jsonl").is_file()
    assert (repo / ".synapt" / "recall" / "index").is_dir()


# ---------------------------------------------------------------------------
# The walk
# ---------------------------------------------------------------------------

@pytest.fixture
def home(base, monkeypatch):
    monkeypatch.delenv("SYNAPT_RECALL_ROOT", raising=False)
    monkeypatch.delenv("GRIPSPACE_ROOT", raising=False)
    core._gripspace_cache.clear()
    core._other_stores_said.clear()
    core._TOPS_LOOKED_BELOW.clear()
    return base.parent


def resolved(cwd: Path, monkeypatch) -> Path:
    monkeypatch.chdir(cwd)
    store = project_data_dir()
    print(f"ROW from {cwd}: resolved {store}")
    return store


def test_a_plain_folder_with_no_checkout_keeps_its_own_store(base, home, monkeypatch):
    (base / "plain" / "pkg").mkdir(parents=True)
    assert resolved(base / "plain" / "pkg", monkeypatch) == base / "plain" / "pkg" / ".synapt" / "recall"


@pytest.mark.parametrize("first", ["outer", "inner"])
def test_the_nearest_of_two_stores_on_the_way_up_wins_whichever_was_made_first(base, home, monkeypatch, first):
    repo = checkout(base / "repo")
    inner = repo / "a" / "b"
    (inner / "c").mkdir(parents=True)
    for root in ((repo / "a", inner) if first == "outer" else (inner, repo / "a")):
        seed_store(root)
        time.sleep(0.05)
    assert resolved(inner / "c", monkeypatch) == inner / ".synapt" / "recall"


@pytest.mark.parametrize("first", ["outer", "inner"])
def test_a_checkout_inside_a_checkout_is_its_own_top_whichever_was_made_first(base, home, monkeypatch, first):
    outer, inner = base / "outer", base / "outer" / "vendor" / "inner"
    for folder in ((outer, inner) if first == "outer" else (inner, outer)):
        checkout(folder)
    (inner / "pkg").mkdir()
    assert resolved(inner / "pkg", monkeypatch) == inner / ".synapt" / "recall"


def test_an_empty_git_folder_is_a_top(base, home, monkeypatch):
    (base / "repo" / ".git").mkdir(parents=True)
    (base / "repo" / "pkg").mkdir()
    assert resolved(base / "repo" / "pkg", monkeypatch) == base / "repo" / ".synapt" / "recall"


@pytest.mark.parametrize("holds", [".git", ".synapt"])
def test_a_home_folder_that_holds_a_git_or_a_store_is_never_the_top(base, home, monkeypatch, holds):
    if holds == ".git":
        checkout(home)
    else:
        seed_store(home)
    (home / "plain" / "pkg").mkdir(parents=True)
    checkout(home / "proj")
    (home / "proj" / "pkg").mkdir()
    assert resolved(home / "plain" / "pkg", monkeypatch) == home / "plain" / "pkg" / ".synapt" / "recall"
    assert resolved(home / "proj" / "pkg", monkeypatch) == home / "proj" / ".synapt" / "recall"
    monkeypatch.chdir(home)
    if holds == ".git":
        with pytest.raises(ValueError, match="refuses to mint"):
            project_data_dir()
    else:  # a store already at $HOME is used from $HOME itself, as before this change
        assert project_data_dir() == home / ".synapt" / "recall"


@pytest.mark.skipif(sys.platform == "win32" or os.geteuid() == 0, reason="permission bits; root reads everything")
def test_folders_that_cannot_be_read_are_gone_past(base, home, monkeypatch, capsys):
    repo = checkout(base / "repo")
    (repo / "pkg").mkdir()
    (repo / "locked").mkdir()
    seed_store(repo / "after")
    above = base
    try:
        (repo / "locked").chmod(0)
        above.chmod(0o311)  # no read above the checkout; the walk only needs to pass through
        assert resolved(repo / "pkg", monkeypatch) == repo / ".synapt" / "recall"
    finally:
        above.chmod(0o755)
        (repo / "locked").chmod(0o755)
    assert "after" in capsys.readouterr().err  # the look down went past the locked folder to the next one


def test_a_windows_path_walks_up_to_its_drive_root_and_two_spellings_meet():
    # The walk is (folder, *folder.parents) compared by ==; on Windows both fold case and the last parent is the drive.
    folder = PureWindowsPath("C:/Work/A/Repo/pkg")
    assert list(folder.parents)[-1] == PureWindowsPath("C:/")
    assert PureWindowsPath("c:/work/a/repo") in list(folder.parents)
    assert folder.is_relative_to(PureWindowsPath("c:/WORK/a/REPO"))


@pytest.mark.skipif(sys.platform != "win32", reason="Windows path forms: a drive, 8.3 names, folded case")
def test_on_windows_a_subfolder_finds_the_checkout_by_either_spelling(base, home, monkeypatch):
    import ctypes

    repo = checkout(base / "Long Repo Name")
    (repo / "pkg").mkdir()
    buf = ctypes.create_unicode_buffer(1024)
    ctypes.windll.kernel32.GetShortPathNameW(str(repo / "pkg"), buf, 1024)
    for spelling in (Path(buf.value), Path(str(repo / "pkg").lower())):
        monkeypatch.chdir(spelling)
        assert project_data_dir().resolve() == (repo / ".synapt" / "recall").resolve()


# ---------------------------------------------------------------------------
# The head's four conditions
# ---------------------------------------------------------------------------

def test_another_store_further_up_is_named_once_with_the_one_used(base, home, monkeypatch, capsys):
    repo = checkout(base / "repo")
    top, sub = seed_store(repo), seed_store(repo / "pkg")
    assert resolved(repo / "pkg", monkeypatch) == sub
    project_data_dir()
    lines = [x for x in capsys.readouterr().err.splitlines() if x.startswith("recall:")]
    assert lines == [f"recall: using the store at {sub}, the nearest on the way up; another store is at {top}."]


def test_at_the_top_a_store_a_subfolder_made_is_named(base, home, monkeypatch, capsys):
    repo = checkout(base / "repo")
    sub = seed_store(repo / "pkg")
    assert resolved(repo, monkeypatch) == repo / ".synapt" / "recall"
    err = capsys.readouterr().err
    assert f"using the store at {repo / '.synapt' / 'recall'}; another store is at {sub}" in err


def test_the_look_down_stops_at_its_depth_and_its_count(base, home, monkeypatch, capsys):
    repo = checkout(base / "repo")
    seed_store(repo / "a" / "b")
    seed_store(repo / "a" / "b" / "c")
    resolved(repo, monkeypatch)
    err = capsys.readouterr().err
    assert str(repo / "a" / "b" / ".synapt") in err and str(repo / "a" / "b" / "c" / ".synapt") not in err
    core._other_stores_said.clear()
    for n in range(5):
        (repo / f"f{n}").mkdir()
    seed_store(repo / "z")
    monkeypatch.setattr(core, "LOOK_DOWN_FOLDERS", 3)
    assert str(repo / "z") not in "".join(map(str, core._stores_below(repo)))


def test_the_look_down_runs_once_per_top_and_the_line_still_comes_once_for_each(base, home, monkeypatch, capsys):
    one, two = checkout(base / "one"), checkout(base / "two")
    sub_one, sub_two = seed_store(one / "pkg"), seed_store(two / "pkg")
    looks = []
    look = core._stores_below
    monkeypatch.setattr(core, "_stores_below", lambda top: looks.append(top) or look(top))
    for _ in range(3):
        assert resolved(one, monkeypatch) == one / ".synapt" / "recall"
    assert looks == [one]
    for _ in range(3):
        assert resolved(two, monkeypatch) == two / ".synapt" / "recall"
    resolved(one, monkeypatch)
    assert looks == [one, two]
    lines = [x for x in capsys.readouterr().err.splitlines() if x.startswith("recall:")]
    assert lines == [
        f"recall: using the store at {one / '.synapt' / 'recall'}; another store is at {sub_one}, which recall uses "
        f"from {one / 'pkg'} and the folders below it.",
        f"recall: using the store at {two / '.synapt' / 'recall'}; another store is at {sub_two}, which recall uses "
        f"from {two / 'pkg'} and the folders below it.",
    ]


def test_a_look_down_that_raises_is_not_made_again_and_the_save_goes_on(base, home, monkeypatch, capsys):
    from synapt.recall import server

    repo = checkout(base / "repo")
    looks = []

    def broken(top):
        looks.append(top)
        raise RuntimeError("the look down broke")

    monkeypatch.setattr(core, "_stores_below", broken)
    monkeypatch.chdir(repo)
    print(f"ROW look raises: index at {core.project_index_dir()}")
    for n in range(2):
        out = server.recall_save(content=f"a fact saved while the look down breaks, {n}", category="convention")
        assert out.startswith("Knowledge node saved"), out
    assert looks == [repo]
    saved = (repo / ".synapt" / "recall" / "knowledge.jsonl").read_text(encoding="utf-8")
    assert "while the look down breaks, 0" in saved and "while the look down breaks, 1" in saved
    assert "the look down broke" not in capsys.readouterr().err


def test_the_docs_say_how_far_the_look_down_goes():
    readme = (Path(__file__).resolve().parents[2] / "README.md").read_text(encoding="utf-8")  # installed or not
    assert core.LOOK_DOWN_DEPTH == 2 and core.LOOK_DOWN_FOLDERS == 2000
    assert "at most two folders deep" in readme and "at most 2,000 folders" in readme
    assert "It runs once per process for each top" in readme


def test_a_journal_write_that_makes_the_store_keeps_it_out_of_git(base):
    repo = checkout(base / "repo")
    (repo / "pkg").mkdir()
    roots, done = drive(base, repo / "pkg", "cli", ["journal", "--write", "--focus", "from pkg"])
    status = subprocess.run([*GIT, "status", "--porcelain", "--untracked-files=all"], cwd=repo, capture_output=True,
                            text=True, env=_env(base)).stdout
    print(f"ROW journal --write in pkg: resolved {roots}; git status {status!r}")
    assert done.returncode == 0, done.stderr[-1500:]
    assert paths(roots) == [repo] and (repo / ".synapt" / ".gitignore").is_file()
    assert status == ""


def test_a_refused_import_names_the_commands_that_work_and_they_do(base):
    repo = checkout(base / "repo")
    (repo / "pkg").mkdir()
    drive(base, repo, "mcp", ["recall_save", json.dumps({"content": "a fact to carry"})])
    archive = base / "a.synapt-archive"
    _, made = drive(base, repo, "cli", ["export", str(archive)])
    assert made.returncode == 0, made.stderr[-1500:]
    _, refused = drive(base, base, "cli", ["import", str(archive), "--merge", "--path", str(repo / "pkg")])
    assert refused.returncode == 1, refused.stderr[-1500:]
    printed = [x.split(":  ", 1)[1].strip() for x in refused.stderr.splitlines() if x.startswith("  For ")]
    print(f"ROW import --path pkg refused; printed {printed}")
    assert len(printed) == 2
    for command in printed:
        # Read as a POSIX shell reads it, and run without one: cmd.exe has no NAME=value before a command.
        words, env = shlex.split(command), _env(base)
        while "=" in words[0] and not words[0].startswith("-"):
            name, value = words.pop(0).split("=", 1)
            env[name] = value
        ran = subprocess.run(words, cwd=base, capture_output=True, text=True, timeout=300, env=env)
        assert ran.returncode == 0, f"{command}\n{ran.stderr[-1500:]}"
    assert (repo / "pkg" / ".synapt" / "recall").is_dir()  # the second command used the folder's own store


# ---------------------------------------------------------------------------
# A .git FILE that leads to no main checkout: a submodule, a repository with its git folder elsewhere
# ---------------------------------------------------------------------------

def separate(folder: Path, git_folders: Path) -> Path:
    """A checkout in *folder* made with --separate-git-dir, its git folder in *git_folders*; it holds a folder pkg."""
    folder.parent.mkdir(parents=True, exist_ok=True)
    git_folders.mkdir(parents=True, exist_ok=True)
    git(folder.parent, "init", "-q", "--separate-git-dir", str(git_folders / f"{folder.name}.git"), str(folder))
    git(folder, "commit", "-q", "--allow-empty", "-m", "init")
    (folder / "pkg").mkdir()
    return folder


def own_git_folder(base: Path, kind: str) -> tuple[Path, Path, Path]:
    """The checkout's top, the folder around it and the folder where recall made a store before this change."""
    projects = base / "projects"
    if kind == "separate":
        top = separate(projects / "proj" / "repo", base / "git-folders")
        return top, projects / "proj", base / "git-folders"
    project = checkout(projects / "proj")
    if kind == "submodule":
        return submodule(project, base / "sources"), project, project / ".git" / "modules"
    outer = submodule(project, base / "sources", "outer")
    return submodule(outer, base / "sources", "inner"), outer, project / ".git" / "modules" / "outer" / "modules"


@pytest.mark.parametrize("start", ["top", "inside"])
@pytest.mark.parametrize("holds", ["the folder around it", "the folder above that", "nothing", "its own top", "both"])
@pytest.mark.parametrize("kind", ["submodule", "submodule in a submodule", "separate"])
def test_a_store_above_a_git_file_with_no_main_checkout_is_used_and_else_its_top(base, home, monkeypatch, kind,
                                                                                  holds, start):
    seed_store(home.parent)  # past $HOME: a walk that went on past the home folder would take this store
    top, around, _ = own_git_folder(base, kind)
    if holds in ("the folder around it", "both"):
        seed_store(around)
    if holds == "the folder above that":
        seed_store(around.parent)
    if holds in ("its own top", "both"):
        seed_store(top)
    expected = {"the folder around it": around, "the folder above that": around.parent}.get(holds, top)
    assert resolved(top if start == "top" else top / "pkg", monkeypatch) == expected / ".synapt" / "recall"


@pytest.mark.parametrize("start", ["top", "inside"])
@pytest.mark.parametrize("kind", ["submodule", "submodule in a submodule", "separate"])
def test_a_store_in_the_home_folder_is_the_last_one_a_git_file_with_no_main_checkout_reaches(base, home, monkeypatch,
                                                                                              kind, start):
    """As before from the top, so talk kept there is still found; from inside now too. A plain checkout never takes it
    (test_a_home_folder_that_holds_a_git_or_a_store_is_never_the_top)."""
    seed_store(home)
    top, around, _ = own_git_folder(base, kind)
    folder = top if start == "top" else top / "pkg"
    assert resolved(folder, monkeypatch) == home / ".synapt" / "recall"
    seed_store(around)
    assert resolved(folder, monkeypatch) == around / ".synapt" / "recall"  # a nearer one wins


def test_a_submodule_in_a_submodule_uses_a_store_at_the_outer_project(base, home, monkeypatch):
    top, outer, _ = own_git_folder(base, "submodule in a submodule")
    project = outer.parent
    seed_store(project)
    assert resolved(top / "pkg", monkeypatch) == project / ".synapt" / "recall"
    assert resolved(top, monkeypatch) == project / ".synapt" / "recall"


def dev_store_in_git(left: Path, name: str) -> Path:
    """The store recall made before this change where no store lay above: one journal line under the checkout's name,
    and nothing else, as a journal write left it."""
    journal = left / ".synapt" / "recall" / "worktrees" / name / "journal.jsonl"
    journal.parent.mkdir(parents=True)
    journal.write_text('{"timestamp": "2026-12-01T10:00:00+00:00", "focus": "made before", "griptree": "modules"}\n')
    return left / ".synapt" / "recall"


@pytest.mark.parametrize("start", ["top", "inside"])
def test_a_store_made_before_beside_a_submodules_git_folder_is_still_used_and_not_named(base, home, monkeypatch, capsys,
                                                                                         start):
    top, _, left = own_git_folder(base, "submodule")
    old = dev_store_in_git(left, top.name)
    before = files_of(old)
    assert resolved(top if start == "top" else top / "pkg", monkeypatch) == old
    assert files_of(old) == before
    assert str(old) not in capsys.readouterr().err
    assert stores_under(base) == [left.relative_to(base).as_posix()]


@pytest.mark.parametrize("start", ["top", "inside"])
def test_a_store_beside_a_separate_git_folder_that_names_no_checkout_is_left_alone(base, home, monkeypatch, start):
    """--separate-git-dir leaves no word in the git folder of the checkout it is for, so any .git file could name it."""
    top, _, left = own_git_folder(base, "separate")
    old = dev_store_in_git(left, top.name)
    before = files_of(old)
    assert resolved(top if start == "top" else top / "pkg", monkeypatch) == top / ".synapt" / "recall"
    assert files_of(old) == before


@pytest.mark.parametrize("kind", ["submodule", "separate"])
def test_a_store_above_wins_over_the_one_beside_the_git_folder_and_one_line_names_a_submodules(base, home, monkeypatch,
                                                                                                capsys, kind):
    top, around, left = own_git_folder(base, kind)
    old = dev_store_in_git(left, top.name)
    used = seed_store(around)
    assert resolved(top / "pkg", monkeypatch) == used
    project_data_dir()
    lines = [x for x in capsys.readouterr().err.splitlines() if x.startswith("recall:")]
    named = [f"recall: using the store at {used}, the nearest on the way up; another store is at {old}."]
    assert lines == (named if kind == "submodule" else [])


def test_a_journal_write_in_a_submodule_goes_on_into_the_store_made_before(base):
    top, _, left = own_git_folder(base, "submodule")
    old = dev_store_in_git(left, top.name)
    roots, done = drive(base, top / "pkg", "cli", ["journal", "--write", "--focus", "after the update"])
    print(f"ROW journal --write in a submodule's pkg: resolved {roots}; stores {stores_under(base)}")
    assert done.returncode == 0, done.stderr[-1500:]
    assert paths(roots) == [left]
    lines = (old / "worktrees" / "lib" / "journal.jsonl").read_text().splitlines()
    assert len(lines) == 2 and json.loads(lines[1])["focus"] == "after the update"
    assert stores_under(base) == [left.relative_to(base).as_posix()]


@pytest.mark.parametrize("start", ["top", "inside"])
@pytest.mark.parametrize("holds", ["a store above", "nothing"])
@pytest.mark.parametrize("where", ["inside the bare repository's folder", "beside it"])
def test_a_worktree_of_a_bare_repository_walks_as_before_from_inside_it_too(base, home, monkeypatch, where, holds,
                                                                             start):
    seed_store(home.parent)  # past $HOME, as above
    top = base / "top"
    top.mkdir()
    if holds == "a store above":
        seed_store(top)
    bare = top / "proj" / ".bare"
    git(base, "clone", "-q", "--bare", str(checkout(base / "sources" / "proj")), str(bare))
    worktree = top / "proj" / "main" if where == "inside the bare repository's folder" else top / "wt" / "main"
    git(bare, "worktree", "add", "-q", str(worktree), "-b", "feat")
    (worktree / "pkg").mkdir()
    # The bare repository's parent, as before; a store above it only from beside it, where the walk goes on up.
    expected = top if holds == "a store above" and where == "beside it" else top / "proj"
    assert resolved(worktree if start == "top" else worktree / "pkg", monkeypatch) == expected / ".synapt" / "recall"


@pytest.mark.parametrize("made_before", [False, True])
def test_a_submodule_handed_over_as_the_project_uses_its_top_or_the_store_made_before(base, home, made_before):
    top, around, left = own_git_folder(base, "submodule")
    seed_store(around)  # a handed-over folder is the caller's choice: no walk up
    old = dev_store_in_git(left, top.name) if made_before else None
    assert project_data_dir(top) == (old or top / ".synapt" / "recall")


# ---------------------------------------------------------------------------
# A subfolder of a worktree beside its main folder: the line on entries left above names the worktree
# ---------------------------------------------------------------------------

NOTE = "[recall] a store above this worktree, "


def test_from_a_subfolder_of_a_beside_worktree_the_line_names_the_worktree_once(base, home, monkeypatch, capsys):
    shared = base / "projects"
    seed_store(shared)
    left = shared / ".synapt" / "recall" / "worktrees" / "repo-feat"
    left.mkdir(parents=True)
    (left / "journal.jsonl").write_text('{"focus": "made from the worktree before"}\n')
    main = checkout(shared / "repo")
    git(main, "worktree", "add", "-q", str(shared / "repo-feat"), "-b", "repo-feat")
    worktree = shared / "repo-feat"
    (worktree / "pkg").mkdir()
    monkeypatch.setattr(core, "_ENTRIES_LEFT_ABOVE_LOOKED", set())
    monkeypatch.setattr(core, "_ENTRIES_LEFT_ABOVE_NOTED", set())
    looks = []
    look = core._folder_filed_above
    monkeypatch.setattr(core, "_folder_filed_above", lambda *a: looks.append(a) or look(*a))
    assert resolved(worktree / "pkg", monkeypatch) == main / ".synapt" / "recall"
    assert store_used_from(worktree / "pkg") == main / ".synapt" / "recall"
    assert store_used_from(worktree) == main / ".synapt" / "recall"
    err = capsys.readouterr().err
    print(err)
    assert len(looks) == 1  # one look for the worktree, from whichever folder in it
    assert err.count(NOTE) == 1
    assert f"{NOTE}{left}, holds entries filed under this worktree's name (repo-feat). " in err
    _, done = drive(base, worktree / "pkg", "cli", ["journal", "--write", "--focus", "from pkg"])
    print(done.stderr)
    assert done.returncode == 0, done.stderr[-1500:]
    assert done.stderr.count(NOTE) == 1 and f"{NOTE}{left}, holds" in done.stderr


# ---------------------------------------------------------------------------
# A folder handed over by name is used itself: no climb to the checkout's top
# ---------------------------------------------------------------------------

def named_and_run_in(folder: Path, monkeypatch) -> tuple[Path, Path]:
    """The store for *folder* handed over by name, and for *folder* as the working folder of a command."""
    named = project_data_dir(folder)
    monkeypatch.chdir(folder)
    run_in = project_data_dir(core.working_folder())
    print(f"ROW {folder}: named {named}, run in {run_in}")
    return named, run_in


@pytest.mark.parametrize("pkg_holds", ["a store", "nothing"])
def test_a_subfolder_handed_over_by_name_keeps_its_own_store(base, home, monkeypatch, pkg_holds):
    repo = checkout(base / "repo")
    (repo / "pkg").mkdir()
    if pkg_holds == "a store":
        seed_store(repo / "pkg")
    named, run_in = named_and_run_in(repo / "pkg", monkeypatch)
    assert named == repo / "pkg" / ".synapt" / "recall"  # with no store there, one is made there, as before
    # Run in the folder, a command climbs to the top unless a store is on the way.
    assert run_in == (named if pkg_holds == "a store" else repo / ".synapt" / "recall")
    assert project_data_dir(repo) == repo / ".synapt" / "recall"


@pytest.mark.parametrize("pkg_holds", ["a store", "nothing"])
def test_a_subfolder_of_a_linked_worktree_handed_over_by_name_keeps_its_own_store(base, home, monkeypatch, pkg_holds):
    repo = checkout(base / "repo")
    linked_worktree(repo, base / "linked")
    pkg = base / "linked" / "pkg"
    pkg.mkdir()
    if pkg_holds == "a store":
        seed_store(pkg)
    named, run_in = named_and_run_in(pkg, monkeypatch)
    assert named == pkg / ".synapt" / "recall"
    assert run_in == (named if pkg_holds == "a store" else repo / ".synapt" / "recall")
    assert project_data_dir(base / "linked") == repo / ".synapt" / "recall"  # the worktree's top: its main folder


def test_resumes_refresh_from_a_subfolder_with_a_stale_older_store_freshens_that_store(base):
    repo = checkout(base / "repo")
    pkg = repo / "pkg"
    pkg.mkdir()
    store = seed_store(pkg)
    drive(base, pkg, "seed", [])
    _, built = drive(base, pkg, "cli", ["build"])
    assert built.returncode == 0 and (store / "index").is_dir(), built.stderr[-1500:]
    # Newer talk, archived into the store but not built, so the index is stale; its time is set, not waited for.
    live = base.parent / ".claude" / "projects" / core.project_slug(pkg)
    row = {"type": "user", "uuid": "u9", "timestamp": "2026-03-01T10:00:00Z", "sessionId": "s-newer",
           "cwd": str(pkg), "message": {"role": "user", "content": "the newer talk after the build"}}
    (live / "s-newer.jsonl").write_text(json.dumps(row) + "\n")
    later = max(p.stat().st_mtime for p in store.rglob("*") if p.is_file()) + 3600
    os.utime(live / "s-newer.jsonl", (later, later))
    _, archived = drive(base, pkg, "cli", ["archive"])
    assert archived.returncode == 0, archived.stderr[-1500:]
    # The sessions are over and their live files gone: resume finds no caller, so it starts the refresh.
    for done_talk in sorted(live.iterdir()):
        done_talk.unlink()
    assert "s-newer" not in sessions_indexed(store)
    held = base / "refresh.json"
    _, resumed = drive(base, pkg, "cli", ["resume"], ROW_POPEN_LOG=str(held))
    assert held.is_file(), f"{resumed.returncode}\n{resumed.stdout[-1500:]}\n{resumed.stderr[-1500:]}"
    argv = json.loads(held.read_text())
    print(f"ROW resume from pkg queued the refresh of {argv[3]} from {argv[4]}")
    assert Path(argv[3]) == pkg
    ran = subprocess.run(argv, cwd=pkg, capture_output=True, text=True, timeout=300, env=_env(base))
    print(f"ROW refresh rc={ran.returncode}; stores {stores_under(base)}")
    assert ran.returncode == 0, ran.stderr[-1500:]
    assert stores_under(base) == ["repo/pkg"]  # no new store at the top
    assert "s-newer" in sessions_indexed(store)  # the store that was read holds the newer talk


def sessions_indexed(store: Path) -> set[str]:
    """The sessions whose talk the store's index holds."""
    import sqlite3

    db = sqlite3.connect(str(store / "index" / "recall.db"))
    try:
        return {r[0] for r in db.execute("SELECT session_id FROM chunks")}
    finally:
        db.close()

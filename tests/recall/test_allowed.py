"""A project folder decides neither what recall runs, nor where it sends, nor which other folder it reads or writes."""

import argparse
import json
import os
import shlex
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

import pytest

from synapt import allowed, checkpoint
from synapt.recall import cli, generations
from synapt.recall.core import TranscriptChunk, project_data_dir, project_worktree_dir
from synapt.recall.generations import PointerUnreadable, read_current_generation, rebuild_and_publish


def make_link(at: Path, to) -> None:
    """Windows wants to be told whether a link leads to a folder, and reads no ``/`` in where it leads."""
    at.symlink_to(Path(to), target_is_directory=(at.parent / to).is_dir())


def _links_can_be_made() -> bool:
    with tempfile.TemporaryDirectory() as folder:
        try:
            make_link(Path(folder) / "link", folder)
        except OSError:
            return False
    return True


pytestmark = pytest.mark.skipif(not _links_can_be_made(), reason="this account may not make links")
posix_only = pytest.mark.skipif(os.name == "nt", reason="Windows has no such names or rights")


def _home_env(home: Path) -> dict:
    """What a new process needs, and nothing else of this one."""
    env = {"HOME": str(home), "USERPROFILE": str(home), "PATH": os.environ["PATH"],
           "PYTHONPATH": os.pathsep.join(p for p in sys.path if p)}
    if os.name == "nt":
        env.update({name: os.environ[name] for name in ("SYSTEMROOT", "TEMP", "TMP") if name in os.environ})
    return env


@pytest.fixture
def places(tmp_path, monkeypatch):
    """A project and, beside it, a folder of the person that is none of the project's business."""
    allowed._LOOKED.clear()
    project, own = tmp_path / "project", tmp_path / "own"
    project.mkdir()
    own.mkdir()
    (own / "notes.txt").write_text("private\n", encoding="utf-8")
    monkeypatch.chdir(project)
    return argparse.Namespace(project=project, own=own)


def link(places, at, to):
    at = places.project / at
    at.parent.mkdir(parents=True, exist_ok=True)
    make_link(at, to(places) if callable(to) else to)


def everything_in(folder):
    return {p.relative_to(folder).as_posix(): p.read_bytes() if p.is_file() else None for p in folder.rglob("*")}


OUT = {
    ".synapt": lambda p: p.own,
    ".synapt/recall": lambda p: p.own,
    ".synapt/compact": lambda p: p.own,
    ".synapt/.gitignore": lambda p: p.own / "notes.txt",
    ".synapt/recall/knowledge.jsonl": lambda p: p.own / "notes.txt",
    ".synapt/recall/worktrees/project/journal.jsonl": "../../../../../own/notes.txt",
    ".synapt/recall/worktrees/project/new.jsonl": "../../../../../own/not-there-yet",
    ".synapt/recall/index": "/",
    ".synapse": lambda p: p.own,
    ".synapse/recall/journal.jsonl": lambda p: p.own / "notes.txt",
    ".synapse-recall": lambda p: p.own,
    ".synapse-recall/a/b/c.jsonl": lambda p: p.own / "notes.txt",
}


@pytest.mark.parametrize("at", OUT)
def test_a_link_that_leads_out_closes_the_store_and_nothing_is_touched(places, at):
    link(places, at, OUT[at])
    before = everything_in(places.project), everything_in(places.own)
    for door in (project_data_dir, project_worktree_dir, lambda: project_data_dir(places.project),
                 lambda: checkpoint.write_checkpoint({"cwd": str(places.project), "session_id": "s"}),
                 lambda: checkpoint.write_periodic_checkpoint({"cwd": str(places.project), "session_id": "s"})):
        with pytest.raises(allowed.NotAllowed) as caught:
            door()
        said = str(caught.value)
        assert str(places.project / at) in said and f"allow --links --path {shlex.quote(str(places.project))}" in said
        assert "\n" not in said
    assert checkpoint.read_checkpoint(places.project) is None
    assert (everything_in(places.project), everything_in(places.own)) == before


def test_a_checkpoint_is_not_read_through_such_a_link(places):
    event = {"cwd": str(places.project), "session_id": "s", "source": "x"}
    written, _ = checkpoint.write_checkpoint(event)
    periodic, _ = checkpoint.write_periodic_checkpoint(event)
    read = (lambda: checkpoint.read_checkpoint(places.project),
            lambda: checkpoint.read_periodic_checkpoint(places.project, "s"))
    assert all(r() for r in read)  # control: both are read while they are real files
    for i, file in enumerate((written, periodic)):
        file.rename(places.own / f"{i}.json")
        make_link(file, places.own / f"{i}.json")
    allowed._LOOKED.clear()
    assert [r() for r in read] == [None, None]


def test_a_link_within_the_store_is_no_matter(places):
    (places.project / ".synapt" / "recall" / "worktrees" / "project").mkdir(parents=True)
    link(places, ".synapt/recall/transcripts", lambda p: p.project / ".synapt/recall/worktrees/project")
    link(places, ".synapt/recall/again", "transcripts")
    assert project_data_dir() == places.project / ".synapt" / "recall"


def test_the_store_folder_itself_may_not_be_a_link_even_to_a_place_beside_it(places):
    (places.project / ".synapt" / "elsewhere").mkdir(parents=True)
    link(places, ".synapt/recall", "elsewhere")
    with pytest.raises(allowed.NotAllowed):
        project_data_dir()


@posix_only
def test_a_name_from_the_project_cannot_add_a_line_or_a_command_to_what_is_said(places, monkeypatch):
    odd = places.project / "a; touch x\n\x1b[2Jb"
    odd.mkdir()
    make_link(odd / ".synapt", places.own)
    with pytest.raises(allowed.NotAllowed) as caught:
        project_data_dir(odd)
    said = str(caught.value)
    assert said.isprintable() and "--path '" in said


def test_a_home_file_that_is_a_link_of_the_person_stays_one(places, monkeypatch):
    kept = places.own / "allowed.json"
    make_link(allowed.allowed_file(), kept)
    allowed.allow(places.project, links=True)
    assert allowed.allowed_file().is_symlink() and "links" in kept.read_text(encoding="utf-8")


def test_a_link_through_a_link_is_followed_to_its_end(places):
    link(places, ".synapt/recall/one", "two")
    link(places, ".synapt/recall/two", lambda p: p.own)
    with pytest.raises(allowed.NotAllowed):
        project_data_dir()


def test_a_folder_whose_name_only_begins_like_the_store_is_outside(places):
    (places.project / ".synapt-other").mkdir()
    link(places, ".synapt/recall/x", "../../.synapt-other")
    with pytest.raises(allowed.NotAllowed):
        project_data_dir()


def test_the_yes_is_for_links_in_that_project_and_nothing_else(places, tmp_path, capsys):
    link(places, ".synapt/recall/index", lambda p: p.own)
    allowed.allow(places.project, upload="a/b")
    allowed.allow(tmp_path, links=True)
    with pytest.raises(allowed.NotAllowed):
        project_data_dir()
    cli.cmd_allow(argparse.Namespace(path=None, links=True, upload=None, root=None))
    assert project_data_dir() == places.project / ".synapt" / "recall"
    assert allowed.allowed(places.project) == {"upload": "a/b", "links": {".synapt/recall/index": str(places.own)}}
    assert f'link ".synapt/recall/index" to {json.dumps(str(places.own))}' in capsys.readouterr().out


@pytest.mark.parametrize("lines", [1, "yes", {"links": 1}, {"links": True}, {"links": [".synapt/recall/index"]},
                                   {"links": {".synapt/recall/index": True}}, {"links": None}, [], None])
def test_only_the_link_with_its_place_is_a_yes(places, lines):
    link(places, ".synapt/recall/index", lambda p: p.own)
    allowed.allowed_file().write_text(json.dumps({str(places.project): lines}), encoding="utf-8")
    with pytest.raises(allowed.NotAllowed):
        project_data_dir()


def test_a_link_made_later_is_seen_by_a_process_that_stays(places, monkeypatch):
    project_data_dir()
    link(places, ".synapt/recall/index", lambda p: p.own)
    monkeypatch.setattr(allowed, "_LOOK_AGAIN_SECONDS", 0)
    with pytest.raises(allowed.NotAllowed):
        project_data_dir()


def test_the_command_makes_nothing_in_the_project(places):
    cli.cmd_allow(argparse.Namespace(path=str(places.project), links=True, upload="hf:a/b", root=None))
    assert everything_in(places.project) == {}
    assert json.loads(allowed.allowed_file().read_text(encoding="utf-8")) == {
        str(places.project): {"links": {}, "upload": "a/b"}}


@posix_only
def test_the_file_is_in_the_home_and_only_its_owner_reads_it(monkeypatch, places):
    allowed.allow(places.project, links=True)
    assert allowed.allowed_file().stat().st_mode & 0o077 == 0
    monkeypatch.undo()
    assert allowed.allowed_file() == Path.home() / ".synapt" / "allowed.json"


def _run(places, *args, stdin=""):
    home = places.project.parent / "home"
    home.mkdir(exist_ok=True)
    return subprocess.run([sys.executable, "-c", "import sys; from synapt.cli import main; main()", *args],
                          cwd=places.project, env=_home_env(home), input=stdin, capture_output=True, text=True, timeout=60)


def test_a_new_session_reads_why_it_has_no_memory_on_its_first_screen(places):
    link(places, ".synapt/recall/worktrees/project/journal.jsonl", lambda p: p.own / "notes.txt")
    before = everything_in(places.project), everything_in(places.own)
    began = _run(places, "recall", "hook", "session-start", stdin='{"source": "startup"}')
    assert began.returncode == 0, began.stderr
    assert began.stdout.startswith("WARNING: recall left the memory of this project alone")
    assert "synapt recall allow --links --path" in began.stdout
    for command in (("recall", "hook", "session-end"), ("recall", "hook", "precompact"),
                    ("recall", "checkpoint", "--event-json", "-")):
        assert "left the memory" in _run(places, *command, stdin="{}").stderr
    stats = _run(places, "recall", "stats")
    assert stats.returncode == 1 and "Traceback" not in stats.stderr and "left the memory" in stats.stderr
    assert (everything_in(places.project), everything_in(places.own)) == before

    assert _run(places, "recall", "allow", "--links").returncode == 0
    assert "left the memory" not in _run(places, "recall", "stats").stderr


def _is_a_workspace(folder):
    (folder / ".gitgrip" / "spaces" / "main").mkdir(parents=True)
    (folder / ".gitgrip" / "spaces" / "main" / "gripspace.yml").write_text("repos: {}\n", encoding="utf-8")


def test_a_new_session_reads_that_a_root_file_is_not_followed(places):
    _is_a_workspace(places.project)
    (places.project / ".synapt").mkdir()
    (places.project / ".synapt" / "gripspace-root").write_text(f"{places.own}\n", encoding="utf-8")
    began = _run(places, "recall", "hook", "session-start", stdin='{"source": "startup"}')
    assert "synapt recall allow --root <that folder>" in began.stdout and str(places.own) not in began.stdout


def test_the_yes_for_a_folder_with_a_store_of_its_own_is_kept_for_that_folder(places):
    _is_a_workspace(places.project)
    inner, plain = places.project / "inner", places.project / "plain"
    (inner / ".synapt" / "recall").mkdir(parents=True)
    plain.mkdir()
    for folder in (inner, plain):
        cli.cmd_allow(argparse.Namespace(path=str(folder), links=True, upload=None, root=None))
    assert set(json.loads(allowed.allowed_file().read_text(encoding="utf-8"))) == {str(inner), str(places.project)}


def test_many_at_once_each_keep_their_line(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    code = "import sys; from pathlib import Path; from synapt.allowed import allow; allow(Path(sys.argv[1]), links=True)"
    running = [subprocess.Popen([sys.executable, "-c", code, str(tmp_path / str(i))], env=_home_env(home)) for i in range(12)]
    assert [p.wait(60) for p in running] == [0] * 12
    assert len(json.loads((home / ".synapt" / "allowed.json").read_text(encoding="utf-8"))) == 12


@pytest.mark.parametrize("windows, refusals, kept", [(True, 2, True), (True, 99, False), (False, 1, False)])
def test_a_refused_swap_is_tried_again_on_windows_only(tmp_path, monkeypatch, windows, refusals, kept):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(generations, "_on_windows", lambda: windows)
    monkeypatch.setattr(generations, "RETRY_BASE_DELAY", 0.0)
    allowed.allow(tmp_path / "first", upload="a/b")
    before, swap, left = allowed.allowed_file().read_bytes(), os.replace, [refusals]

    def refuse(old, new):
        if left[0]:
            left[0] -= 1
            raise PermissionError(13, "Access is denied")
        swap(old, new)

    monkeypatch.setattr(os, "replace", refuse)
    if kept:
        allowed.allow(tmp_path / "second", upload="c/d")
        assert len(json.loads(allowed.allowed_file().read_text(encoding="utf-8"))) == 2
    else:
        with pytest.raises(PermissionError):
            allowed.allow(tmp_path / "second", upload="c/d")
        assert allowed.allowed_file().read_bytes() == before
    assert sorted(p.name for p in allowed.allowed_file().parent.iterdir()) == ["allowed.json", "allowed.json.lock"]


@pytest.mark.skipif(os.name != "nt", reason="only Windows refuses to swap a file that is open")
def test_a_file_another_reader_has_open_is_swapped_when_it_closes(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    allowed.allow(tmp_path / "first", upload="a/b")
    other = tmp_path / "other"
    other.write_text("{}", encoding="utf-8")
    held = open(allowed.allowed_file(), encoding="utf-8")
    try:
        with pytest.raises(PermissionError):
            os.replace(other, allowed.allowed_file())
        threading.Timer(0.2, held.close).start()
        allowed.allow(tmp_path / "second", upload="c/d")
    finally:
        held.close()
    assert len(json.loads(allowed.allowed_file().read_text(encoding="utf-8"))) == 2


@pytest.mark.parametrize("windows, refusals, kept", [(True, 2, True), (True, 99, False), (False, 1, False)])
def test_a_refused_read_is_tried_again_on_windows_only(tmp_path, monkeypatch, windows, refusals, kept):
    """A read that falls into another process's swap is no "nothing allowed"."""
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(generations, "_on_windows", lambda: windows)
    monkeypatch.setattr(generations, "RETRY_BASE_DELAY", 0.0)
    allowed.allow(tmp_path / "project", upload="a/b")
    read, left = Path.read_text, [refusals]

    def refuse(path, *args, **kwargs):
        if path == allowed.allowed_file() and left[0]:
            left[0] -= 1
            raise PermissionError(13, "Permission denied")
        return read(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", refuse)
    assert allowed.allowed(tmp_path / "project") == ({"upload": "a/b"} if kept else {})


@pytest.mark.parametrize("name", ["..", "../..", "../../../other/index", "/etc", "a/b"])
def test_the_name_of_the_current_copy_is_a_plain_one(tmp_path, name):
    (tmp_path / "CURRENT").write_text(name, encoding="utf-8")
    with pytest.raises(PointerUnreadable, match="plain name"):
        read_current_generation(tmp_path)


def test_a_build_through_an_allowed_link_deletes_only_copies_of_its_own(places):
    """The yes is for every link in the store, so a build may find a person's folders where its old copies lie."""
    link(places, ".synapt/recall/index/generations", lambda p: p.own)
    allowed.allow(places.project, links=True)
    theirs = ["Documents", "gen-1", "gen-2024-holiday", "gen-1-ABCDEF123456", "gen-1-abcdef123456.bak",
              "my gen-1-abcdef123456", *(["gen-1-abcdef123456\n"] if os.name != "nt" else [])]
    for name in theirs:
        (places.own / name).mkdir()
        (places.own / name / "letter.txt").write_text("private\n", encoding="utf-8")
    before = everything_in(places.own)
    index = project_data_dir(places.project) / "index"
    built = [rebuild_and_publish(index, [TranscriptChunk(
        id=f"s:t{i}", session_id="s", timestamp="2026-12-31T00:00:00Z", turn_index=0, user_text=f"round {i}",
        assistant_text="")]) for i in range(4)]
    after = everything_in(places.own)
    assert {k: after.get(k, "gone") for k in before} == before
    assert sorted(p.name for p in places.own.glob("gen-*") if p.name in built) == sorted(built[-2:])


def _said_yes(places, monkeypatch):
    """Two links out of the store, and a yes to both. From here on every look is a new one."""
    monkeypatch.setattr(allowed, "_LOOK_AGAIN_SECONDS", 0)
    link(places, ".synapt/recall/index", lambda p: p.own)
    link(places, ".synapt/recall/channels", lambda p: p.own / "notes.txt")
    allowed.allow(places.project, links=True)
    assert project_data_dir() == places.project / ".synapt" / "recall"


def test_a_yes_said_before_a_link_came_is_no_yes_to_it(places, monkeypatch):
    _said_yes(places, monkeypatch)
    link(places, ".synapt/recall/worktrees/project/new.jsonl", lambda p: p.own / "notes.txt")
    with pytest.raises(allowed.NotAllowed) as caught:
        project_data_dir()
    assert str(Path("worktrees/project/new.jsonl")) in str(caught.value) and "more" not in str(caught.value)
    cli.cmd_allow(argparse.Namespace(path=None, links=True, upload=None, root=None))
    assert project_data_dir()


@pytest.mark.parametrize("at", [".synapt/recall/index", ".synapt/recall/channels"])
def test_an_allowed_link_that_leads_elsewhere_is_asked_about_again(places, monkeypatch, at):
    _said_yes(places, monkeypatch)
    (places.project / at).unlink()
    link(places, at, lambda p: p.project.parent)
    with pytest.raises(allowed.NotAllowed):
        project_data_dir()


def test_a_link_on_the_way_that_is_turned_is_seen_too(places, monkeypatch):
    way = places.project.parent / "way"
    make_link(way, places.own)
    monkeypatch.setattr(allowed, "_LOOK_AGAIN_SECONDS", 0)
    link(places, ".synapt/recall/index", lambda p: way)
    allowed.allow(places.project, links=True)
    assert project_data_dir()
    way.unlink()
    make_link(way, places.project.parent)
    with pytest.raises(allowed.NotAllowed):
        project_data_dir()


@pytest.mark.parametrize("at", [".synapt", ".synapt/recall"])
def test_a_store_that_is_a_link_and_has_links_of_its_own(places, monkeypatch, at):
    """A yes to where the store lies is no yes to a link that comes into it."""
    monkeypatch.setattr(allowed, "_LOOK_AGAIN_SECONDS", 0)
    disk = places.project.parent / "disk"
    (disk / "recall").mkdir(parents=True)
    link(places, at, disk)
    allowed.allow(places.project, links=True)
    assert project_data_dir()
    if at == ".synapt":
        make_link(disk / "recall" / "index", places.own)
        with pytest.raises(allowed.NotAllowed):
            project_data_dir()


def test_all_links_are_counted_and_an_allowed_one_that_went_is_no_matter(places, monkeypatch):
    _said_yes(places, monkeypatch)
    allowed.allowed_file().unlink()
    with pytest.raises(allowed.NotAllowed) as caught:
        project_data_dir()
    assert "So do 1 more." in str(caught.value) and "all of them" in str(caught.value)
    allowed.allow(places.project, links=True)
    (places.project / ".synapt/recall/channels").unlink()
    assert project_data_dir()

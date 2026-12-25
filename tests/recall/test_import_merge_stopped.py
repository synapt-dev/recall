"""A merge that stops halfway keeps the store's own facts, and the same import again finishes it."""

import errno
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from synapt.recall import archive
from synapt.recall.archive import _load_index_state, export_recall_archive, import_notes, import_recall_archive
from synapt.recall.core import project_archive_dir, project_data_dir, project_index_dir
from synapt.recall.knowledge import KnowledgeNode, append_node, read_nodes, update_node
from synapt.recall.storage import RecallDB
from tests.recall.test_archive import _seed_recall_project

# Runs one merge in a process of its own and ends that process, without any clean-up, at the moment named by argv[3].
CHILD = """
import os, pathlib, shutil, sys
from synapt.recall import archive, core
root, packed, moment = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), sys.argv[3]
store = root / ".synapt" / "recall"
index = store / "index"

def inside(path):
    return str(path).startswith(str(store))

def ends(*args, **kwargs):
    os._exit(9)

if moment == "the store has no database":
    def look(event, args):
        if event in ("open", "os.mkdir", "os.rename", "os.rmdir", "shutil.copytree") and not (index / "recall.db").exists():
            os._exit(9)
    sys.addaudithook(look)
elif moment == "half of the database is copied":
    def half(src, dst, **kwargs):
        if inside(dst):
            os.makedirs(dst, exist_ok=True)
            data = (pathlib.Path(src) / "recall.db").read_bytes()
            (pathlib.Path(dst) / "recall.db").write_bytes(data[:len(data) // 2])
            os._exit(9)
        return whole(src, dst, **kwargs)
    whole, shutil.copytree = shutil.copytree, half
elif moment == "half of the reminders are written":
    def half(event, args):
        if event == "open" and inside(args[0]) and "reminders" in str(args[0]) and args[2] & (os.O_WRONLY | os.O_RDWR):
            if not begun:
                begun.append(1)
                with open(args[0], "w") as f:
                    f.write('[{"id": "rem-')
                os._exit(9)
    begun = []
    sys.addaudithook(half)
elif moment == "the new index is built":
    core.TranscriptIndex.save = ends
elif moment == "the index is in place":
    archive._merge_transcript_archives = ends
elif moment == "the first transcript is half taken in":
    # Ends right after the transcript is put in place, before its folder beside it is cleaned up; tempfile may
    # hold a copy of shutil.rmtree of its own, so the stop is at the os.replace that transcript_copy makes.
    def placed(src, dst, *args, **kwargs):
        moved(src, dst, *args, **kwargs)
        if inside(dst) and pathlib.Path(src).parent.name.startswith(".take-in-") and pathlib.Path(src).parent != pathlib.Path(dst).parent:
            os._exit(9)
    moved, os.replace = os.replace, placed
archive.import_recall_archive(root, packed, mode="merge")
"""


def seeded(root, side):
    root.mkdir()
    _seed_recall_project(root, session_id=f"sess-{side}", chunk_id=f"sess-{side}:t0", knowledge_id=f"know-{side}",
                         journal_focus=f"{side} focus", channel_id=f"msg-{side}", reminder_id=f"rem-{side}")
    return root


@pytest.fixture
def two(tmp_path, monkeypatch):
    """A store with facts of its own, and the archive of another one."""
    for name in ("SYNAPT_RECALL_ROOT", "GRIPSPACE_ROOT"):
        monkeypatch.delenv(name, raising=False)
    packed, _ = export_recall_archive(seeded(tmp_path / "other", "other"), tmp_path / "other.synapt-archive")
    return seeded(tmp_path / "local", "local"), packed


def stopped(root, packed, moment):
    done = subprocess.run([sys.executable, "-c", CHILD, str(root), str(packed), moment],
                          capture_output=True, text=True, timeout=120)
    assert done.returncode == 9, f"the merge was not stopped: {done.returncode} {done.stderr[-800:]}"


def built(root, home):
    """Run a real `synapt recall build` in *root*, in a process of its own."""
    home.mkdir()
    clean = {k: v for k, v in os.environ.items() if not k.startswith(("SYNAPT_", "GRIPSPACE_", "CLAUDE_", "HF_"))}
    done = subprocess.run([sys.executable, "-c", "from synapt.cli import main; main()", "recall", "build", "--no-embeddings"],
                          cwd=root, capture_output=True, text=True, timeout=120,
                          env={**clean, "HOME": str(home), "USERPROFILE": str(home), "HF_HUB_OFFLINE": "1"})
    assert done.returncode == 0, done.stdout[-800:] + done.stderr[-800:]
    return done


def facts(root):
    return sorted(n["id"] for n in _load_index_state(project_index_dir(root), with_text=False)[2])


def turns(root):
    return sorted(c.user_text for c in _load_index_state(project_index_dir(root), with_text=True)[0])


def reminders(root):
    return sorted(r["id"] for r in json.loads((project_data_dir(root) / "reminders.json").read_text(encoding="utf-8")))


def both(root):
    assert facts(root) == ["know-local", "know-other"]
    assert turns(root) == ["user-sess-local", "user-sess-other"]
    assert reminders(root) == ["rem-local", "rem-other"]


MOMENTS = ("the store has no database", "half of the database is copied", "half of the reminders are written",
           "the new index is built", "the index is in place", "the first transcript is half taken in")


@pytest.mark.parametrize("moment", MOMENTS)
def test_the_same_import_again_finishes_a_stopped_one(two, moment):
    root, packed = two
    stopped(root, packed, moment)
    import_recall_archive(root, packed, mode="merge")
    both(root)
    folders = sorted(p.name for p in project_data_dir(root).iterdir() if p.name.startswith("index"))
    assert folders[0] == "index" and len(folders) > 1
    assert all(name.startswith("index.before-import-") for name in folders[1:]), "no half copy is left"


def test_a_half_copy_beside_no_index_is_gone_after_the_next_import(two):
    root, packed = two
    shutil.rmtree(project_index_dir(root))
    stopped(root, packed, "half of the database is copied")
    folders = lambda: sorted(p.name.split("-")[0] for p in project_data_dir(root).iterdir() if p.name.startswith("index"))
    assert folders() == ["index.incoming"], "the case: a half copy, and no index"
    import_recall_archive(root, packed, mode="merge")
    assert folders() == ["index"] and "user-sess-other" in turns(root)


@pytest.mark.parametrize("moment", MOMENTS)
def test_a_stopped_merge_leaves_a_store_that_opens_with_its_own(two, moment):
    root, packed = two
    stopped(root, packed, moment)
    assert "know-local" in facts(root)
    assert "user-sess-local" in turns(root)
    assert "rem-local" in reminders(root)


@pytest.mark.parametrize("moment", MOMENTS[:2])
def test_a_program_that_opens_the_index_after_a_stop_does_not_hide_the_old_one(two, moment):
    root, packed = two
    stopped(root, packed, moment)
    folder = root / ".synapt" / "recall" / "index"  # a program that runs since before the stop has worked the path out already
    folder.mkdir(parents=True, exist_ok=True)
    try:
        RecallDB(folder / "recall.db").close()
    except Exception:  # a database cut in half does not open; the import below is what counts
        pass
    import_recall_archive(root, packed, mode="merge")
    both(root)


def test_a_full_disk_leaves_the_index_as_it_was(two, monkeypatch):
    root, packed = two
    whole = shutil.copytree

    def full(src, dst, **kwargs):
        if Path(dst).is_relative_to(project_data_dir(root)):
            Path(dst).mkdir(parents=True, exist_ok=True)
            (Path(dst) / "recall.db").write_bytes(b"SQLite format 3\0")
            raise OSError(errno.ENOSPC, "No space left on device")
        return whole(src, dst, **kwargs)

    monkeypatch.setattr(shutil, "copytree", full)
    with pytest.raises(OSError, match="No space left"):
        import_recall_archive(root, packed, mode="merge")
    monkeypatch.undo()
    assert facts(root) == ["know-local"]
    assert turns(root) == ["user-sess-local"]
    assert sorted(p.name for p in project_data_dir(root).iterdir() if p.name.startswith("index")) == ["index"]


def saved_fact(root, name):
    append_node(KnowledgeNode(id=name, content="mine", category="fact", confidence=1.0),
                project_data_dir(root) / "knowledge.jsonl")


@pytest.mark.parametrize("index", ("gone", "cut in half"))
def test_saved_facts_outlive_an_index_that_an_earlier_stop_broke(two, index):
    root, packed = two
    saved_fact(root, "know-local")
    folder = project_index_dir(root)
    data = (folder / "recall.db").read_bytes()
    shutil.rmtree(folder)
    if index == "cut in half":
        folder.mkdir()
        (folder / "recall.db").write_bytes(data[:len(data) // 2])
    import_recall_archive(root, packed, mode="merge")
    assert facts(root) == ["know-local", "know-other"]
    assert sorted(n.id for n in read_nodes(project_data_dir(root) / "knowledge.jsonl")) == ["know-local", "know-other"]


def test_a_saved_fact_that_is_not_in_the_index_yet_is_kept(two):
    root, packed = two
    saved_fact(root, "know-new")
    import_recall_archive(root, packed, mode="merge")
    assert facts(root) == ["know-local", "know-new", "know-other"]


def test_after_a_missing_index_the_import_names_the_build_that_brings_the_turns_back(two, tmp_path):
    root, packed = two
    said = [{"type": who, "sessionId": "sess-local", "uuid": who, "timestamp": "2026-03-20T09:00:00Z", "cwd": str(root),
             "message": {"role": who, "content": [{"type": "text", "text": f"{who} words that stood in the lost index"}]}}
            for who in ("user", "assistant")]
    (project_archive_dir(root) / "sess-local.jsonl").write_text("".join(json.dumps(s) + "\n" for s in said), encoding="utf-8")
    shutil.rmtree(project_index_dir(root))
    notes = import_notes(import_recall_archive(root, packed, mode="merge"))
    assert [n for n in notes if "`synapt recall build`" in n], notes
    assert "words that stood" not in " ".join(turns(root))

    done = built(root, tmp_path / "home")
    assert "words that stood" in " ".join(turns(root)), done.stdout[-800:]
    assert "user-sess-other" in " ".join(turns(root))


def test_a_merge_with_an_index_asks_for_no_build(two, tmp_path):
    root, packed = two
    assert "build" not in " ".join(import_notes(import_recall_archive(root, packed, mode="merge")))
    fresh = tmp_path / "fresh"
    fresh.mkdir()
    assert import_notes(import_recall_archive(fresh, packed, mode="merge")) == []


def test_a_fact_retracted_in_the_file_does_not_come_back_from_an_index_that_is_behind(two):
    root, packed = two
    saved_fact(root, "know-local")
    file = project_data_dir(root) / "knowledge.jsonl"
    assert update_node("know-local", {"status": "retracted"}, file)
    import_recall_archive(root, packed, mode="merge")
    assert {n.id: n.status for n in read_nodes(file)} == {"know-local": "retracted", "know-other": "active"}
    nodes = _load_index_state(project_index_dir(root), with_text=False)[2]
    assert {n["id"]: n["status"] for n in nodes} == {"know-local": "retracted", "know-other": "active"}


def test_a_running_merge_is_not_repaired(two):
    root, _ = two
    from synapt.recall.cli import _acquire_build_lock, _release_build_lock

    store = project_data_dir(root)
    lock = _acquire_build_lock(store, timeout=0)
    try:
        (store / "index").rename(store / "index.before-merge-1")
        (store / "index.incoming-1").mkdir()
        project_index_dir(root)
        assert not (store / "index").exists()
    finally:
        _release_build_lock(lock)
    assert facts(root) == ["know-local"]


def test_a_fact_saved_or_changed_by_another_program_during_the_merge_is_kept(two, monkeypatch):
    root, packed = two
    path = project_data_dir(root) / "knowledge.jsonl"
    saved_fact(root, "know-before")
    merged = archive._merge_transcript_archives

    def meanwhile(*args, **kwargs):
        if "know-during" not in {n.id for n in read_nodes(path)}:
            saved_fact(root, "know-during")
            update_node("know-before", {"status": "contradicted"}, path)
        return merged(*args, **kwargs)

    monkeypatch.setattr(archive, "_merge_transcript_archives", meanwhile)
    import_recall_archive(root, packed, mode="merge")
    status = {n.id: n.status for n in read_nodes(path)}
    assert status["know-during"] == "active"
    assert status["know-before"] == "contradicted"
    assert {"know-local", "know-other"} <= set(status)


@pytest.mark.skipif(sys.platform == "win32", reason="modes are POSIX here")
def test_what_was_closed_to_others_stays_closed(two, monkeypatch):
    root, packed = two
    store = project_data_dir(root)
    saved_fact(root, "know-mine")
    closed = [store / "knowledge.jsonl", store / "reminders.json", store / "index" / "recall.db"]
    for path in closed:
        path.chmod(0o600)
    (store / "index").chmod(0o700)
    first, filled = [], []

    def opened(fd, *args, **kwargs):
        first.append(os.fstat(fd).st_mode & 0o777)
        return fdopen(fd, *args, **kwargs)

    def copied(src, dst, **kwargs):
        if str(dst).startswith(str(store)):
            filled.append(os.stat(dst).st_mode & 0o777)
        return copytree(src, dst, **kwargs)

    fdopen, copytree = os.fdopen, shutil.copytree
    monkeypatch.setattr(os, "fdopen", opened)
    monkeypatch.setattr(shutil, "copytree", copied)
    import_recall_archive(root, packed, mode="merge")
    assert [path.stat().st_mode & 0o777 for path in closed] == [0o600] * 3
    assert (store / "index").stat().st_mode & 0o777 == 0o700
    assert first == [0o600, 0o600]  # before a word is in them
    assert filled == [0o700]  # while it is filled


@pytest.mark.skipif(sys.platform == "win32", reason="modes are POSIX here")
def test_a_file_that_is_open_to_a_group_stays_open_whatever_the_umask(two):
    root, packed = two
    saved_fact(root, "know-mine")
    path = project_data_dir(root) / "knowledge.jsonl"
    path.chmod(0o664)
    before = os.umask(0o077)
    try:
        import_recall_archive(root, packed, mode="merge")
    finally:
        os.umask(before)
    assert path.stat().st_mode & 0o777 == 0o664


def test_a_merge_into_an_empty_store_works(two, tmp_path):
    _, packed = two
    empty = tmp_path / "empty"
    empty.mkdir()
    import_recall_archive(empty, packed, mode="merge")
    assert facts(empty) == ["know-other"]
    assert turns(empty) == ["user-sess-other"]


@pytest.mark.skipif(os.name == "nt", reason="a link needs a right that Windows does not give by default")
def test_a_linked_index_is_never_turned_into_a_private_one(two, tmp_path):
    root, packed = two
    shared, link = tmp_path / "shared", project_index_dir(root)
    link.rename(shared)
    link.symlink_to(shared, target_is_directory=True)
    with pytest.raises(ValueError, match="Nothing was changed"):
        import_recall_archive(root, packed, mode="merge")
    assert facts(root) == ["know-local"]
    assert reminders(root) == ["rem-local"]
    assert link.is_symlink() and link.resolve() == shared.resolve()

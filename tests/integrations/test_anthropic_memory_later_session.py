"""Memory tool edits made in a LATER session must reach the store.

A later session lists a saved text under a name built from its content and
record id, not under the name it was written with. An edit, delete or rename of
the listed name must change that record. Each step below runs in its own
process, and each test has its own store.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("anthropic", reason="requires the optional anthropic integration")

NOTE = "the kettle note: blue kettle on shelf three"
MARK = "kettle"

_SESSION = r'''
import asyncio, json, sys
from pathlib import Path
from anthropic.types.beta import (
    BetaMemoryTool20250818CreateCommand as Create,
    BetaMemoryTool20250818DeleteCommand as Delete,
    BetaMemoryTool20250818InsertCommand as Insert,
    BetaMemoryTool20250818RenameCommand as Rename,
    BetaMemoryTool20250818StrReplaceCommand as StrReplace,
    BetaMemoryTool20250818ViewCommand as View,
)
from synapt.integrations.anthropic import SynaptAsyncMemoryTool, SynaptMemoryTool

# These rows are about records, not vectors; loading the model in each process
# is most of the running time.
import synapt.recall.embeddings as embeddings
embeddings.get_embedding_provider = lambda *a, **k: None

kind, project, steps = sys.argv[1], Path(sys.argv[2]), json.loads(sys.argv[3])
root = None if sys.argv[2] == "-" else project
tool = (SynaptAsyncMemoryTool if kind == "async" else SynaptMemoryTool)(project_root=root)


def call(name, *args):
    out = getattr(tool, name)(*args)
    return asyncio.run(out) if asyncio.iscoroutine(out) else out


def listed():
    text = call("view", View(command="view", path="/memories"))
    return [ln.strip() for ln in text.splitlines() if ln.strip().endswith(".md")]


def _stored():
    from synapt.recall.core import project_index_dir
    from synapt.recall.sharding import live_store_path
    from synapt.recall.storage import RecallDB
    db = RecallDB(live_store_path(project_index_dir(project.resolve())))
    try:
        nodes = db.load_knowledge_nodes()
    finally:
        db.close()
    for n in nodes:
        if isinstance(n.get("tags"), str):
            n["tags"] = json.loads(n["tags"])
    return nodes


def find(mark):
    return [p for p in listed() if mark in tool._core._cache.get(p)]


out = []
for step in steps:
    op = step["op"]
    if op == "create":
        try:
            out.append(call("create", Create(command="create", path=step["path"], file_text=step["text"])))
        except Exception as e:
            out.append({"raised": str(e)})
    elif op == "view":
        try:
            out.append(call("view", View(command="view", path=step["path"])))
        except Exception as e:
            out.append({"raised": str(e)})
    elif op == "fact":
        from synapt.recall.server import recall_save
        out.append(recall_save(content=step["text"], category=step["category"], confidence=step["confidence"], tags=step["tags"]))
    elif op == "store":
        out.append([
            {k: n.get(k) for k in ("content", "category", "confidence", "tags")}
            for n in _stored()
            if n.get("status") != "retracted" and step["mark"] in n.get("content", "")
        ])
    elif op == "retag":
        from synapt.recall.server import recall_save
        (node,) = [n for n in _stored() if step["mark"] in n.get("content", "")]
        out.append(recall_save(content=step["text"], node_id=node["id"], tags=step["tags"]))
    elif op == "stub":
        import synapt.recall.server as server
        real = server.recall_save
        def stub(*a, step=step, real=real, **kw):
            if step["retract_only"] and not kw.get("retract"):
                return real(*a, **kw)
            return step["says"]
        server.recall_save = stub
        out.append(None)
    elif op == "list_at_most":
        import synapt.integrations.anthropic as module
        assert module._MAX_LISTED == 200
        module._MAX_LISTED = step["n"]
        out.append(None)
    elif op == "rmdir":
        out.append(call("delete", Delete(command="delete", path=step["path"])))
    elif op == "rename_path":
        out.append(call("rename", Rename(command="rename", old_path=step["path"], new_path=step["to"])))
    elif op in ("forget", "correct", "mark"):
        from synapt.recall.server import recall_contradict
        (node,) = [n for n in _stored() if step["mark"] in n.get("content", "") and n.get("status") == "active"]
        if op == "forget":
            out.append(recall_contradict(action="forget", old_node_id=node["id"]))
        elif op == "correct":
            out.append(recall_contradict(action="correct", old_node_id=node["id"], new_content=step["text"]))
        else:
            # No command sets these by hand; both stores get the status, as forget does.
            from synapt.recall.core import project_index_dir
            from synapt.recall.knowledge import _knowledge_path, update_node
            from synapt.recall.sharding import live_store_path
            from synapt.recall.storage import RecallDB
            assert update_node(node["id"], {"status": step["status"]}, _knowledge_path())
            db = RecallDB(live_store_path(project_index_dir(project.resolve())))
            try:
                db.upsert_knowledge_node({**db.get_knowledge_node(node["id"]), "status": step["status"]})
            finally:
                db.close()
            out.append(None)
    elif op == "status":
        out.append(sorted(n.get("status") for n in _stored() if step["mark"] in n.get("content", "")))
    elif op == "look":
        out.append({p: tool._core._cache.get(p) for p in find(step["mark"])})
    else:
        (path,) = find(step["mark"])  # the name THIS session was shown
        if op == "delete":
            out.append(call("delete", Delete(command="delete", path=path)))
        elif op == "str_replace":
            out.append(call("str_replace", StrReplace(command="str_replace", path=path, old_str=step["old"], new_str=step["new"])))
        elif op == "insert":
            out.append(call("insert", Insert(command="insert", path=path, insert_line=step["line"], insert_text=step["text"])))
        elif op == "rename":
            out.append(call("rename", Rename(command="rename", old_path=path, new_path=step["to"])))
        elif op == "clear_all":
            out.append(call("clear_all_memory"))
print(json.dumps(out))
'''


def _session(kind: str, project: Path, *steps: dict, cwd=None, env=None) -> list:
    """One process; with cwd given the tool gets no project_root."""
    proc = subprocess.run(
        [sys.executable, "-c", _SESSION, kind, "-" if cwd else str(project), json.dumps(list(steps))],
        cwd=cwd or project,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout.strip().splitlines()[-1])


@pytest.fixture
def project(tmp_path):
    root = tmp_path / "proj"
    root.mkdir()
    return root


def _write_in_session_one(kind, project):
    _session(kind, project, {"op": "create", "path": "/memories/notes/kettle.md", "text": NOTE})
    (seen,) = _session(kind, project, {"op": "look", "mark": MARK})
    assert list(seen.values()) == [NOTE], "session one's note did not reach the store"


def _look(kind, project) -> dict:
    (seen,) = _session(kind, project, {"op": "look", "mark": MARK})
    return seen


@pytest.mark.parametrize("kind", ["sync", "async"])
class TestLaterSessionEdits:
    def test_delete_stays_gone(self, kind, project):
        _write_in_session_one(kind, project)
        (said,) = _session(kind, project, {"op": "delete", "mark": MARK})
        assert said.startswith("Successfully deleted")
        seen = _look(kind, project)
        assert seen == {}, f"deleted note is back in session three: {seen}"

    def test_str_replace_leaves_one_text_the_new_one(self, kind, project):
        _write_in_session_one(kind, project)
        _session(kind, project, {"op": "str_replace", "mark": MARK, "old": "blue", "new": "red"})
        seen = _look(kind, project)
        assert sorted(seen.values()) == [NOTE.replace("blue", "red")], (
            f"session three holds {sorted(seen.values())}"
        )

    def test_insert_leaves_one_text_the_new_one(self, kind, project):
        _write_in_session_one(kind, project)
        _session(kind, project, {"op": "insert", "mark": MARK, "line": 1, "text": "second line"})
        seen = _look(kind, project)
        assert sorted(seen.values()) == [NOTE + "\nsecond line"], (
            f"session three holds {sorted(seen.values())}"
        )

    def test_rename_leaves_one_record(self, kind, project):
        _write_in_session_one(kind, project)
        _session(kind, project, {"op": "rename", "mark": MARK, "to": "/memories/notes/renamed.md"})
        seen = _look(kind, project)
        assert len(seen) == 1, f"session three holds {len(seen)} records: {seen}"

    def test_write_and_delete_in_one_session_control(self, kind, project):
        _session(
            kind,
            project,
            {"op": "create", "path": "/memories/notes/kettle.md", "text": NOTE},
            {"op": "delete", "mark": MARK},
        )
        assert _look(kind, project) == {}

    def test_clear_all_memory_reaches_the_store(self, kind, project):
        _write_in_session_one(kind, project)
        (said,) = _session(kind, project, {"op": "clear_all", "mark": MARK})
        assert said.startswith("All memory cleared")
        seen = _look(kind, project)
        assert seen == {}, f"after 'All memory cleared.' session three holds {seen}"

    def test_deleted_files_do_not_crowd_out_a_live_one(self, kind, project):
        _write_in_session_one(kind, project)
        _session(
            kind,
            project,
            {"op": "create", "path": "/memories/notes/lamp.md", "text": "the lamp note"},
            {"op": "delete", "mark": "lamp"},
        )
        _, seen = _session(kind, project, {"op": "list_at_most", "n": 1}, {"op": "look", "mark": MARK})
        assert list(seen.values()) == [NOTE], f"a deleted file took the place of a live one: {seen}"

    def test_the_file_written_last_is_listed(self, kind, project):
        fact = {"op": "fact", "text": "the kettle fact, saved earlier", "category": "workflow", "confidence": 1.0, "tags": []}
        _session(kind, project, fact)
        _session(kind, project, {"op": "create", "path": "/memories/notes/new.md", "text": NOTE})
        _, seen = _session(kind, project, {"op": "list_at_most", "n": 1}, {"op": "look", "mark": MARK})
        assert list(seen.values()) == [NOTE], f"the new file is not listed: {seen}"


OTHER = "the lamp fact: brass lamp by the door"


def _texts(kind, project, mark=MARK) -> list:
    (stored,) = _session(kind, project, {"op": "store", "mark": mark})
    return sorted(n["content"] for n in stored)


PATH = "/memories/notes/kettle.md"


def _fact(kind, project):
    _session(kind, project, {"op": "fact", "text": OTHER, "category": "decision",
                             "confidence": 0.6, "tags": ["lamp-tag"]})


@pytest.mark.parametrize("kind", ["sync", "async"])
class TestStoreReadAndOtherFacts:
    def test_create_after_delete_at_same_path_is_saved(self, kind, project):
        _session(kind, project,
                 {"op": "create", "path": PATH, "text": NOTE},
                 {"op": "delete", "mark": MARK})
        (said,) = _session(kind, project, {"op": "create", "path": PATH, "text": NOTE + " again"})
        assert said == f"File created successfully at: {PATH}"
        assert _texts(kind, project) == [NOTE + " again"]

    def test_create_after_rename_away_is_saved(self, kind, project):
        _session(kind, project,
                 {"op": "create", "path": PATH, "text": NOTE},
                 {"op": "rename_path", "path": PATH, "to": "/memories/notes/moved.md"})
        _session(kind, project, {"op": "create", "path": PATH, "text": NOTE + " again"})
        assert _texts(kind, project) == [NOTE, NOTE + " again"]

    def test_same_path_in_two_sessions_keeps_both(self, kind, project):
        _session(kind, project, {"op": "create", "path": PATH, "text": NOTE})
        _session(kind, project, {"op": "create", "path": PATH, "text": NOTE + " two"})
        assert _texts(kind, project) == [NOTE, NOTE + " two"]
        _session(kind, project, {"op": "delete", "mark": " two"})
        assert _texts(kind, project) == [NOTE]

    def test_refused_write_is_not_said_saved(self, kind, project):
        said, view = _session(kind, project,
                              {"op": "create", "path": PATH, "text": MARK + "x" * 5000},
                              {"op": "view", "path": PATH})
        assert said != f"File created successfully at: {PATH}", said
        assert "not saved" in said["raised"]
        assert "raised" in view, f"the refused note is shown as saved: {view[:80]}"

    def test_edit_keeps_category_tags_confidence(self, kind, project):
        _fact(kind, project)
        _session(kind, project, {"op": "str_replace", "mark": "lamp", "old": "brass", "new": "tin"})
        (stored,) = _session(kind, project, {"op": "store", "mark": "lamp"})
        assert stored == [{"content": OTHER.replace("brass", "tin"), "category": "decision",
                           "confidence": 0.6, "tags": ["lamp-tag"]}], stored

    def test_clear_all_keeps_other_facts(self, kind, project):
        _fact(kind, project)
        _write_in_session_one(kind, project)
        (said,) = _session(kind, project, {"op": "clear_all", "mark": MARK})
        assert _texts(kind, project) == []
        assert _texts(kind, project, "lamp") == [OTHER]
        assert "1 note(s) removed" in said and "1 other fact(s) kept" in said, said

    def test_directory_delete_keeps_other_facts(self, kind, project):
        _fact(kind, project)
        _write_in_session_one(kind, project)
        (said,) = _session(kind, project, {"op": "rmdir", "path": "/memories/knowledge"})
        assert _texts(kind, project) == []
        assert _texts(kind, project, "lamp") == [OTHER]
        assert "1 file(s) deleted, 1 kept" in said, said


def _env(**extra) -> dict:
    env = {k: v for k, v in os.environ.items() if k not in ("SYNAPT_RECALL_ROOT", "GRIPSPACE_ROOT")}
    env.update(extra)
    return env


def _round_trip(kind, project, cwd, env):
    """Create in session one, listed in session two, clear_all takes it."""
    _session(kind, project, {"op": "create", "path": PATH, "text": NOTE}, cwd=cwd, env=env)
    (seen,) = _session(kind, project, {"op": "look", "mark": MARK}, cwd=cwd, env=env)
    assert list(seen.values()) == [NOTE], f"session two lists {seen}"
    (said,) = _session(kind, project, {"op": "clear_all", "mark": MARK}, cwd=cwd, env=env)
    assert said.startswith("All memory cleared: 1 note(s) removed"), said
    (seen,) = _session(kind, project, {"op": "look", "mark": MARK}, cwd=cwd, env=env)
    assert seen == {}, f"after clear_all session three lists {seen}"


@pytest.mark.parametrize("kind", ["sync", "async"])
class TestStoreItSavesTo:
    def test_started_in_a_subfolder_of_the_project(self, kind, project):
        subprocess.run(["git", "init", "-q", str(project)], check=True)
        subprocess.run(["git", "-C", str(project), "-c", "user.name=t", "-c", "user.email=t@example.com",
                        "commit", "-q", "--allow-empty", "-m", "start"], check=True)
        sub = project / "src" / "deep"
        sub.mkdir(parents=True)
        _round_trip(kind, project, sub, _env())

    def test_recall_root_set_to_another_folder(self, kind, project, tmp_path):
        elsewhere = tmp_path / "elsewhere"
        elsewhere.mkdir()
        _round_trip(kind, project, project, _env(SYNAPT_RECALL_ROOT=str(elsewhere)))
        assert (elsewhere / ".synapt").is_dir() and not (project / ".synapt").exists()


@pytest.mark.parametrize("kind", ["sync", "async"])
class TestStoreAnswers:
    def test_save_failed_text_is_not_said_saved(self, kind, project):
        _, said, view = _session(
            kind, project,
            {"op": "stub", "says": "Knowledge save failed: disk is full", "retract_only": False},
            {"op": "create", "path": PATH, "text": NOTE},
            {"op": "view", "path": PATH},
        )
        assert isinstance(said, dict) and "disk is full" in said["raised"], said
        assert "raised" in view, f"the failed note is shown as saved: {view[:80]}"

    def test_clear_all_refused_is_not_all_cleared(self, kind, project):
        _write_in_session_one(kind, project)
        _, said = _session(
            kind, project,
            {"op": "stub", "says": "Knowledge save failed: store is locked", "retract_only": True},
            {"op": "clear_all", "mark": MARK},
        )
        assert not said.startswith("All memory cleared"), said
        assert "0 note(s) removed" in said and "1 not removed" in said and "store is locked" in said, said
        assert _texts(kind, project) == [NOTE]

    def test_clear_all_keeps_a_note_whose_tags_were_replaced(self, kind, project):
        # Whoever saves the record again with other tags has made it theirs.
        _write_in_session_one(kind, project)
        _session(kind, project, {"op": "retag", "mark": MARK, "text": NOTE + " fixed", "tags": ["hand-fixed"]})
        (said,) = _session(kind, project, {"op": "clear_all", "mark": MARK})
        assert "0 note(s) removed, 1 other fact(s) kept" in said, said
        assert _texts(kind, project) == [NOTE + " fixed"]


SHED = "the shed note: green ladder behind the shed"


def _saved_and_listed(kind, project) -> str:
    """Save through the memory tool; the name a later session lists it under."""
    _session(kind, project, {"op": "create", "path": "/memories/notes/shed.md", "text": SHED})
    (seen,) = _session(kind, project, {"op": "look", "mark": "shed"})
    assert list(seen.values()) == [SHED], seen
    (path,) = seen
    return path


def _root_and_open(kind, project, path) -> tuple:
    """A new process: what the root lists with "shed" in it, and opening the old name."""
    seen, opened = _session(kind, project, {"op": "look", "mark": "shed"}, {"op": "view", "path": path})
    return seen, opened


def _gone(kind, project, path):
    seen, opened = _root_and_open(kind, project, path)
    assert seen == {}, f"a fact put down is still listed: {seen}"
    assert isinstance(opened, dict) and "does not exist" in opened["raised"], (
        f"a fact put down opens whole: {opened}"
    )


@pytest.mark.parametrize("kind", ["sync", "async"])
class TestFactsPutDownAreNotListed:
    def test_forgotten_fact(self, kind, project):
        path = _saved_and_listed(kind, project)
        (said,) = _session(kind, project, {"op": "forget", "mark": "shed"})
        assert said.startswith("Forgotten:"), said
        _gone(kind, project, path)
        assert _session(kind, project, {"op": "status", "mark": "shed"}) == [["archived"]]

    def test_corrected_fact(self, kind, project):
        path = _saved_and_listed(kind, project)
        new = SHED.replace("green", "red")
        (said,) = _session(kind, project, {"op": "correct", "mark": "shed", "text": new})
        assert said.startswith("Corrected:"), said
        seen, opened = _root_and_open(kind, project, path)
        assert list(seen.values()) == [new], f"listed: {seen}"
        assert isinstance(opened, dict) and "does not exist" in opened["raised"], opened
        assert _session(kind, project, {"op": "status", "mark": "shed"}) == [["active", "contradicted"]]

    def test_superseded_fact(self, kind, project):
        path = _saved_and_listed(kind, project)
        _session(kind, project, {"op": "mark", "mark": "shed", "status": "superseded"})
        _gone(kind, project, path)

    def test_contradicted_fact(self, kind, project):
        path = _saved_and_listed(kind, project)
        _session(kind, project, {"op": "mark", "mark": "shed", "status": "contradicted"})
        _gone(kind, project, path)

    def test_status_the_code_does_not_know(self, kind, project):
        path = _saved_and_listed(kind, project)
        _session(kind, project, {"op": "mark", "mark": "shed", "status": "someday"})
        _gone(kind, project, path)

    def test_contested_fact_is_still_listed(self, kind, project):
        path = _saved_and_listed(kind, project)
        _session(kind, project, {"op": "mark", "mark": "shed", "status": "contested"})
        seen, opened = _root_and_open(kind, project, path)
        assert seen == {path: SHED}, f"a fact in question is not listed: {seen}"
        assert SHED in opened, opened

    def test_create_on_the_name_of_a_forgotten_fact(self, kind, project):
        path = _saved_and_listed(kind, project)
        _session(kind, project, {"op": "forget", "mark": "shed"})
        (said,) = _session(kind, project, {"op": "create", "path": path, "text": "a new shed note"})
        assert said == f"File created successfully at: {path}", said
        assert _session(kind, project, {"op": "status", "mark": "shed"}) == [["active", "archived"]]
        assert _texts(kind, project, "shed") == sorted([SHED, "a new shed note"])

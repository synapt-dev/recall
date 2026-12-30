"""Confirming a queued contradiction whose old fact the index does not hold.

consolidate queues a contradiction against a fact it read from knowledge.jsonl,
and copies the file into the index only at its end, so the old fact can be in
the file and not yet in the index when a person confirms. The confirm must not
close the queue entry while the words the person approved stand nowhere: the
change is made in the file, or, where no store holds the old fact, the entry
stays pending and the reply says nothing changed.
"""

import json
import os
import subprocess
import sys
import time
from unittest.mock import patch

import pytest

from synapt.recall import consolidate, knowledge, server
from synapt.recall.consolidate import _apply_consolidation_result
from synapt.recall.core import project_index_dir
from synapt.recall.journal import JournalEntry, _journal_path, append_entry
from synapt.recall.sharding import live_store_path
from synapt.recall.storage import RecallDB

OLD = (
    "The release build in ci/release.yml runs on Python 3.11 with pytest 7.4.2, and the "
    "wheel job uploads to the staging bucket after the smoke tests pass"
)
NEW = OLD.replace("3.11", "3.12").replace("7.4.2", "8.2.1")
OTHER = "The docs site builds from docs/ with mkdocs 1.6 and publishes on every tag"
# Any of these in a reply is words of a fact, not an id or a state.
WORDS = ("release.yml", "3.11", "3.12", "7.4.2", "8.2.1", "staging bucket", "mkdocs")


@pytest.fixture(params=["root set", "nothing set"])
def project(request, tmp_path, monkeypatch):
    home = tmp_path / "h"
    work = tmp_path / "w" / "proj"
    home.mkdir()
    work.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(home / "cfg"))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("GRIPSPACE_ROOT", raising=False)
    monkeypatch.delenv("SYNAPT_RECALL_ROOT", raising=False)
    monkeypatch.delenv("SYNAPT_USE_EXTRACT", raising=False)
    if request.param == "root set":
        monkeypatch.setenv("SYNAPT_RECALL_ROOT", str(work))
    monkeypatch.chdir(work)
    # Each row loads its own index through the real door, not a cached one.
    monkeypatch.setattr(server, "_cached_index", None)
    monkeypatch.setattr(server, "_cached_dir", None)
    print("project_index_dir:", project_index_dir(None))
    assert str(project_index_dir(None)).startswith(str(work))
    yield work
    cached = server._cached_index
    if cached is not None and getattr(cached, "_db", None) is not None:
        cached._db.close()  # Windows cannot remove an open database


def _db():
    return RecallDB(live_store_path(project_index_dir(None)))


def _file_bytes():
    with open(knowledge._knowledge_path(), "rb") as f:
        return f.read()


def _write_file(data: bytes):
    with open(knowledge._knowledge_path(), "wb") as f:
        f.write(data)


def _queue(where="file", old_state=None):
    """The old fact in *where* ("file", "index", "both" or "neither"), and the
    contradiction queued by the function consolidate applies its result with.

    *old_state* is "retracted" or "replaced": the old fact's newest record says so
    in the file, and in the index too where the index holds it.
    """
    kn_path = knowledge._knowledge_path()
    kn_path.parent.mkdir(parents=True, exist_ok=True)
    old = knowledge.KnowledgeNode(id="old1", content=OLD, category="fact", confidence=0.8)
    knowledge.append_node(old, kn_path)
    with _db() as db:
        parsed = {"nodes": [{
            "action": "contradict", "existing_id": "old1", "content": NEW,
            "category": "fact", "contradiction_note": "the build moved",
        }]}
        result = _apply_consolidation_result(
            parsed, knowledge.read_nodes(kn_path), [], kn_path, db=db,
        )
        assert result.nodes_contradicted == 1
        rows = db.index_conn.execute(
            "SELECT id, old_node_id, status FROM pending_contradictions"
        ).fetchall()
        assert [(r[1], r[2]) for r in rows] == [("old1", "pending")]
        if old_state == "retracted":
            knowledge.update_node("old1", {"status": "retracted"}, kn_path)
        elif old_state == "replaced":
            knowledge.append_node(
                knowledge.KnowledgeNode(id="x9", content=OTHER, category="fact", confidence=0.8), kn_path)
            knowledge.update_node("old1", {"status": "contradicted", "superseded_by": "x9"}, kn_path)
        if where in ("index", "both"):
            for node in knowledge.read_nodes(kn_path):
                db.upsert_knowledge_node(node.to_dict())
        held = db.get_knowledge_node("old1") is not None
    if where in ("index", "neither"):
        _write_file(b"")
    assert held == (where in ("index", "both"))
    return rows[0][0]


class _Stop(BaseException):
    """A stop between two writes, as by Ctrl-C."""


def _resolve(cid, resolution="confirmed", stop_after=0, events=None):
    """Resolve entry *cid*; with *stop_after*, stop right after that many writes.

    Each write to the facts file, to the index's facts, or to the queue is noted
    in *events* as "file", "index" or "queue". The reply is None after a stop.
    """
    events = [] if events is None else events

    def noted(name, real):
        def run(*args, **kwargs):
            out = real(*args, **kwargs)
            events.append(name)
            if len(events) == stop_after:
                raise _Stop
            return out
        return run

    with patch.object(server, "get_embedding_provider", return_value=None), \
            patch.object(knowledge, "append_node", noted("file", knowledge.append_node)), \
            patch.object(RecallDB, "upsert_knowledge_node", noted("index", RecallDB.upsert_knowledge_node)), \
            patch.object(RecallDB, "resolve_contradiction", noted("queue", RecallDB.resolve_contradiction)):
        try:
            return server.recall_contradict(
                action="resolve", contradiction_id=cid, resolution=resolution,
            )
        except _Stop:
            return None


def _read(cid):
    with patch.object(server, "get_embedding_provider", return_value=None):
        found = server.recall_search("Python 3.12 pytest 8.2.1")
    kn_path = knowledge._knowledge_path()
    with open(kn_path, encoding="utf-8", newline="") as f:
        lines = f.read().splitlines()
    nodes = knowledge.read_nodes(kn_path)
    with _db() as db:
        queue = db.index_conn.execute(
            "SELECT status FROM pending_contradictions WHERE id = ?", (cid,)
        ).fetchone()[0]
        index_rows = db._conn.execute(
            "SELECT id, content, status, superseded_by FROM knowledge ORDER BY id"
        ).fetchall()
    return {
        "queue": queue,
        "file_new_lines": sum(NEW in line for line in lines),
        "file_new_active": [n.id for n in nodes if n.content == NEW and n.status == "active"],
        "file_old": [(n.status, n.superseded_by) for n in nodes if n.content == OLD],
        "index_new_active": [r[0] for r in index_rows if r[1] == NEW and r[2] == "active"],
        "index_old": [(r[2], r[3]) for r in index_rows if r[1] == OLD],
        "search_finds_new": NEW in found,
    }


def _no_words(reply):
    assert reply is not None
    assert not [w for w in WORDS if w in reply], reply


def _changed(state, index_old_too=True):
    """The change made: one new fact active in both stores, the old one marked by it."""
    new = state["file_new_active"]
    assert state["queue"] == "confirmed", state
    assert len(new) == 1 and state["file_new_lines"] == 1, state
    assert state["file_old"] == [("contradicted", new[0])], state
    assert state["index_new_active"] == new and state["search_finds_new"], state
    if index_old_too:
        assert state["index_old"] == [("contradicted", new[0])], state


@pytest.mark.parametrize("where", ["file", "index", "both"])
def test_confirm_makes_the_change_wherever_the_old_fact_stands(project, where):
    cid = _queue(where)
    reply = _resolve(cid)
    assert reply == f"Contradiction #{cid} confirmed — old node superseded."
    _no_words(reply)
    _changed(_read(cid))


def test_confirm_when_no_store_holds_the_old_fact_changes_nothing(project):
    cid = _queue("neither")
    before = _file_bytes()
    reply = _resolve(cid)
    _no_words(reply)
    assert reply.startswith("Nothing was changed.") and "NOT confirmed" in reply, reply
    assert "stays pending" in reply and "superseded" not in reply, reply
    assert _file_bytes() == before
    state = _read(cid)
    assert state["queue"] == "pending" and state["index_new_active"] == [], state


def _not_written(cid, old_state, reply, before):
    """A retracted or replaced old fact is not superseded again: nothing written, the entry pending."""
    assert reply.startswith("Nothing was changed.") and "stays pending" in reply, reply
    if old_state == "retracted":
        _no_words(reply)
        assert "taken back (retracted)" in reply and "recall_save(content=<queued words>)" in reply, reply
    else:
        # The fact that stands may be quoted; neither the old words nor the queued ones.
        assert not [w for w in WORDS if w in reply and w != "mkdocs"], reply
        assert (
            f"old_node_id='x9'" in reply and "the fact that stands now is x9" in reply
        ), reply
    assert _file_bytes() == before
    state = _read(cid)
    assert state["queue"] == "pending" and state["file_new_active"] == [], state
    assert state["file_old"] == [(old_state.replace("replaced", "contradicted"), "x9" if old_state == "replaced" else "")], state


@pytest.mark.parametrize("old_state", ["retracted", "replaced"])
def test_old_fact_already_retracted_or_replaced_in_the_file(project, old_state):
    """A fact in the file alone goes the way the same fact goes when the index holds it too."""
    cid = _queue("file", old_state)
    before = _file_bytes()
    _not_written(cid, old_state, _resolve(cid), before)


@pytest.mark.parametrize("old_state", ["retracted", "replaced"])
def test_old_fact_already_retracted_or_replaced_with_the_index_holding_it(project, old_state):
    cid = _queue("both", old_state)
    before = _file_bytes()
    _not_written(cid, old_state, _resolve(cid), before)
    assert _read(cid)["index_new_active"] == []


def test_a_line_that_cannot_be_read_stays_and_the_change_is_made(project):
    cid = _queue("file")
    _write_file(_file_bytes() + b"not a fact {\n")
    reply = _resolve(cid)
    _no_words(reply)
    _changed(_read(cid))
    assert b"not a fact {\n" in _file_bytes()


def test_a_damaged_line_hiding_the_old_fact_changes_nothing(project):
    """The file's newest line of the fact cannot be read, so the file does not
    tell what the fact is now: nothing is written on it."""
    cid = _queue("file")
    _write_file(_file_bytes() + b'{"id": "old1", "revision": 9, "confidence": "high"}\n')
    before = _file_bytes()
    reply = _resolve(cid)
    _no_words(reply)
    assert reply.startswith("Nothing was changed."), reply
    assert _file_bytes() == before
    assert _read(cid)["queue"] == "pending"


@pytest.mark.parametrize("where", ["file", "both"])
def test_dismiss_as_before(project, where):
    cid = _queue(where)
    before = _file_bytes()
    reply = _resolve(cid, resolution="dismissed")
    assert reply == f"Contradiction #{cid} dismissed — old node retained."
    _no_words(reply)
    assert _file_bytes() == before
    state = _read(cid)
    assert state["queue"] == "dismissed" and state["file_old"] == [("active", "")], state


def test_the_writes_go_file_first_and_the_queue_last(project):
    events = []
    _resolve(_queue("file"), events=events)
    assert events == ["file", "index", "file", "index", "queue"]


@pytest.mark.parametrize("stop_after", [1, 2, 3, 4])
def test_a_second_confirm_after_a_stop_finishes_the_change(project, stop_after):
    """1: new fact in the file. 2: and in the index. 3: old fact marked in the
    file. 4: and in the index. The queue entry is written last, so after every
    stop it is pending, and the file already holds what was written."""
    cid = _queue("file")
    assert _resolve(cid, stop_after=stop_after) is None
    state = _read(cid)
    assert state["queue"] == "pending", state
    assert state["file_new_lines"] == 1, state
    if stop_after >= 3:
        assert state["file_old"] == [("contradicted", state["file_new_active"][0])], state
    else:
        assert state["file_old"] == [("active", "")], state
    reply = _resolve(cid)
    assert reply == f"Contradiction #{cid} confirmed — old node superseded."
    _no_words(reply)
    _changed(_read(cid))


def test_words_a_closed_entry_lost_stay_in_the_queue_and_no_command_shows_them(project):
    """The state the confirm left before this change: the entry closed, the new
    words in no store. They stay in the closed queue entry; no command of recall
    lists a closed entry or confirms it again. Read from there and given to
    correct, once a sync has brought the old fact into the index, they make the
    change."""
    cid = _queue("file")
    with _db() as db:
        assert db.resolve_contradiction(cid, "confirmed")
        held = db.index_conn.execute(
            "SELECT status, new_content FROM pending_contradictions WHERE id = ?", (cid,)
        ).fetchone()
    assert tuple(held) == ("confirmed", NEW)
    with patch.object(server, "get_embedding_provider", return_value=None):
        listed = server.recall_contradict(action="list")
    assert NEW not in listed and listed == "No pending contradictions."
    assert _resolve(cid) == f"Contradiction #{cid} not found or already resolved."
    state = _read(cid)
    assert state["file_new_lines"] == 0 and state["index_new_active"] == [], state
    consolidate._sync_knowledge_to_db(None, knowledge._knowledge_path())
    with patch.object(server, "get_embedding_provider", return_value=None):
        reply = server.recall_contradict(action="correct", old_node_id="old1", new_content=held[1])
    assert reply.startswith("Corrected: 'old1' superseded with:"), reply
    _changed({**_read(cid), "queue": "confirmed"})


class _StandInModel:
    """Answers consolidate's groups by what the store holds: the old fact first,
    then a contradiction of it, then the run is stopped as by Ctrl-C."""

    def chat(self, **kwargs):
        kn_path = knowledge._knowledge_path()
        old = [n for n in knowledge.read_nodes(kn_path) if n.content == OLD] if kn_path.exists() else []
        if not old:
            return json.dumps({"nodes": [{"action": "create", "content": OLD, "category": "fact"}]})
        with _db() as db:
            queued = db.list_pending_contradictions()
        if not queued:
            return json.dumps({"nodes": [{
                "action": "contradict", "existing_id": old[0].id, "content": NEW,
                "category": "fact", "contradiction_note": "the build moved",
            }]})
        raise KeyboardInterrupt


def _journal():
    journal_path = _journal_path(None)
    journal_path.parent.mkdir(parents=True, exist_ok=True)
    groups = [("alpha", "a.py", "tokamak plasma"), ("bravo", "b.py", "violin rosin"),
              ("charlie", "c.py", "glacier moraine")]
    for g, (word, name, words) in enumerate(groups):
        for i in range(2):
            append_entry(JournalEntry(
                timestamp=f"2026-01-0{2 * g + i + 1}T10:00:00+00:00",
                session_id=f"s{2 * g + i + 1}", focus=f"{word} {words} work {i}",
                done=[f"{word} {words} step {i}"], files_modified=[f"src/{name}"],
            ), journal_path)


def test_confirm_after_consolidate_stopped_before_it_copied_the_file(project):
    """The state reached by recall's own commands: consolidate writes the old
    fact to the file, queues the contradiction, and is stopped before its last step."""
    _db().close()
    _journal()
    with patch.object(consolidate, "_get_consolidation_client", return_value=_StandInModel()):
        with pytest.raises(KeyboardInterrupt):
            consolidate.consolidate(project_dir=project, model="stand-in", force=True, min_entries=2)
    with _db() as db:
        rows = db.list_pending_contradictions()
        assert len(rows) == 1
        assert db.get_knowledge_node(rows[0]["old_node_id"]) is None
    reply = _resolve(rows[0]["id"])
    _no_words(reply)
    _changed(_read(rows[0]["id"]))


# The consolidate of the next row, run as a second process. At its third group it
# makes the file "ready" and waits for the file "go" before it goes on.
_RUN_CONSOLIDATE = '''
import json, sys, time
from pathlib import Path
from unittest.mock import patch
from synapt.recall import consolidate, knowledge
from synapt.recall.core import project_index_dir
from synapt.recall.sharding import live_store_path
from synapt.recall.storage import RecallDB

OLD, NEW, ready, go = json.loads(sys.argv[1])


class StandIn:
    def chat(self, **kwargs):
        kn_path = knowledge._knowledge_path()
        old = [n for n in knowledge.read_nodes(kn_path) if n.content == OLD] if kn_path.exists() else []
        if not old:
            return json.dumps({"nodes": [{"action": "create", "content": OLD, "category": "fact"}]})
        with RecallDB(live_store_path(project_index_dir(None))) as db:
            queued = db.list_pending_contradictions()
        if not queued:
            return json.dumps({"nodes": [{"action": "contradict", "existing_id": old[0].id,
                                          "content": NEW, "category": "fact",
                                          "contradiction_note": "the build moved"}]})
        with open(ready, "w", encoding="utf-8", newline="") as f:
            f.write("ready")
        for _ in range(6000):
            if Path(go).exists():
                return json.dumps({"nodes": []})
            time.sleep(0.01)
        raise SystemExit("no go")


with patch.object(consolidate, "_get_consolidation_client", return_value=StandIn()):
    consolidate.consolidate(project_dir=Path.cwd(), model="stand-in", force=True, min_entries=2)
'''


def _wait_for(path, proc):
    """Wait for *path*; a bound against a hung run, not an order."""
    for _ in range(6000):
        if path.exists() or proc.poll() is not None:
            return path.exists()
        time.sleep(0.01)
    return False


def test_a_consolidate_still_running_does_not_bring_the_old_fact_back(project, tmp_path):
    """A second process runs consolidate; the person confirms while it waits at
    its last group, for a file this process makes only after the confirm. After
    both have ended the old fact is active in neither store."""
    _db().close()
    _journal()
    script = tmp_path / "run_consolidate.py"
    with open(script, "w", encoding="utf-8", newline="") as f:
        f.write(_RUN_CONSOLIDATE)
    ready, go = tmp_path / "ready", tmp_path / "go"
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(p for p in sys.path if p)
    proc = subprocess.Popen(
        [sys.executable, str(script), json.dumps([OLD, NEW, str(ready), str(go)])],
        cwd=str(project), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
    )
    try:
        assert _wait_for(ready, proc), proc.communicate()[0]
        with _db() as db:
            rows = db.list_pending_contradictions()
            assert len(rows) == 1 and db.get_knowledge_node(rows[0]["old_node_id"]) is None
        reply = _resolve(rows[0]["id"])
        _no_words(reply)
        with open(go, "w", encoding="utf-8", newline="") as f:
            f.write("go")
        out = proc.communicate(timeout=120)[0]
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.communicate()
    assert proc.returncode == 0, out
    state = _read(rows[0]["id"])
    assert ("active", "") not in state["index_old"] + state["file_old"], state
    _changed(state)


# The sync of the next rows, run as a second process: it reads the file, makes
# "ready", and waits for "go" before it writes what it read into the index.
_RUN_SYNC = '''
import json, sys, time
from pathlib import Path
from unittest.mock import patch
from synapt.recall import consolidate, knowledge

ready, go = json.loads(sys.argv[1])
real_read = consolidate.read_nodes


def paused_read(*args, **kwargs):
    nodes = real_read(*args, **kwargs)
    with open(ready, "w", encoding="utf-8", newline="") as f:
        f.write("ready")
    for _ in range(6000):
        if Path(go).exists():
            return nodes
        time.sleep(0.01)
    raise SystemExit("no go")


with patch.object(consolidate, "read_nodes", paused_read):
    consolidate._sync_knowledge_to_db(None, knowledge._knowledge_path())
'''

# The confirm, run as a third process. It makes "started" once the confirm has
# either ended or will wait for the file's lock, which some other process holds.
_RUN_CONFIRM = '''
import json, sys
from unittest.mock import patch
from synapt.recall import knowledge, server
from synapt.recall._filelock import lock_exclusive_nb, unlock

cid, started = json.loads(sys.argv[1])


def mark():
    with open(started, "w", encoding="utf-8", newline="") as f:
        f.write("started")


def confirm():
    with patch.object(server, "get_embedding_provider", return_value=None):
        return server.recall_contradict(action="resolve", contradiction_id=cid, resolution="confirmed")


with open(knowledge._knowledge_path(), "r+b") as f:
    try:
        lock_exclusive_nb(f.fileno())
    except OSError:
        held = True
    else:
        held = False
        unlock(f)
if held:
    mark()
    print(confirm())
else:
    print(confirm())
    mark()
'''


def _run(tmp_path, name, text, args, project):
    script = tmp_path / name
    with open(script, "w", encoding="utf-8", newline="") as f:
        f.write(text)
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(p for p in sys.path if p)
    return subprocess.Popen(
        [sys.executable, str(script), json.dumps(args)],
        cwd=str(project), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
    )


def test_a_save_while_the_sync_is_between_its_read_and_its_write_stands_in_both_stores(project, tmp_path):
    """The sync reads the file with the old fact active and waits; a confirm is
    started as its own process and the sync goes on once it was. However the two
    meet, after both have ended the new fact is active in both stores and the old
    one in neither."""
    cid = _queue("file")
    ready, go, started = tmp_path / "ready", tmp_path / "go", tmp_path / "started"
    sync = _run(tmp_path, "run_sync.py", _RUN_SYNC, [str(ready), str(go)], project)
    procs = [sync]
    try:
        assert _wait_for(ready, sync), sync.communicate()[0]
        confirm = _run(tmp_path, "run_confirm.py", _RUN_CONFIRM, [cid, str(started)], project)
        procs.append(confirm)
        assert _wait_for(started, confirm), confirm.communicate()[0]
        with open(go, "w", encoding="utf-8", newline="") as f:
            f.write("go")
        outs = [p.communicate(timeout=120)[0] for p in procs]
    finally:
        for p in procs:
            if p.poll() is None:
                p.kill()
                p.communicate()
    assert [p.returncode for p in procs] == [0, 0], outs
    assert f"Contradiction #{cid} confirmed".encode() in outs[1], outs
    state = _read(cid)
    assert ("active", "") not in state["index_old"] + state["file_old"], state
    _changed(state)


def test_the_sync_holds_the_file_lock_from_its_read_to_its_write(project):
    """While the sync is between its read and its write, the lock a save takes is
    refused; after it, the lock is free."""
    from synapt.recall._filelock import lock_exclusive_nb, unlock

    _queue("file")
    kn_path = knowledge._knowledge_path()

    def free():
        with open(kn_path, "r+b") as f:
            try:
                lock_exclusive_nb(f.fileno())
            except OSError:
                return False
            unlock(f)
            return True

    seen = []
    real_read = consolidate.read_nodes

    def read_then_try(*args, **kwargs):
        nodes = real_read(*args, **kwargs)
        seen.append(free())
        return nodes

    with patch.object(consolidate, "read_nodes", read_then_try):
        consolidate._sync_knowledge_to_db(None, kn_path)
    assert seen == [False]
    assert free()
    with _db() as db:
        assert db.get_knowledge_node("old1")["status"] == "active"


def test_a_store_already_left_with_the_old_fact_active_in_the_index_is_put_right_by_the_next_sync(project):
    """The state the gap left: the change made in the file, the old fact active in
    the index. The next sync makes the index say what the file says."""
    _queue("both")
    kn_path = knowledge._knowledge_path()
    knowledge.append_node(knowledge.KnowledgeNode(id="new1", content=NEW, category="fact", confidence=0.8), kn_path)
    knowledge.update_node("old1", {"status": "contradicted", "superseded_by": "new1"}, kn_path)
    with _db() as db:
        assert db.get_knowledge_node("old1")["status"] == "active"
        assert db.get_knowledge_node("new1") is None
    consolidate._sync_knowledge_to_db(None, kn_path)
    with _db() as db:
        old, new = db.get_knowledge_node("old1"), db.get_knowledge_node("new1")
    assert (old["status"], old["superseded_by"]) == ("contradicted", "new1")
    assert (new["status"], new["content"]) == ("active", NEW)

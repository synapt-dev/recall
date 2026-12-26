"""Correcting a fact that is no longer active is refused, on both correct paths.

The path that writes new words and the path that names an existing successor
ask one check, of knowledge.jsonl as well as the index. A refusal writes
nothing, says what the fact is and what to do, and every call it prints runs as
printed; a restore call leaves the words of the fact to the person, and the reply does not
repeat them. Finishing a correction that stopped part way is not refused.
"""

import json
import os
import re
import sqlite3
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from synapt.recall import knowledge, server
from synapt.recall.core import project_data_dir, project_index_dir
from synapt.recall.sharding import live_store_path
from synapt.recall.storage import RecallDB

OLD = "The old fact"
NEW = "The new fact"
OTHER = "The other fact"
SPARE = "A spare fact that already exists"
HEAD = "old node {} is {}; correct an active node."
PATHS = {"words": {"new_content": OTHER}, "successor": {"successor_node_id": "spare1"}}

CHILD = """
import os, sys
from types import SimpleNamespace
from unittest.mock import patch
from synapt.recall import knowledge, server
from synapt.recall.storage import RecallDB
from synapt.recall.core import project_index_dir
from synapt.recall.sharding import live_store_path

action, stop_at = sys.argv[1], int(sys.argv[2])
writes = []

def counted(fn, store):
    def write(*args, **kwargs):
        done = fn(*args, **kwargs)
        writes.append(store)
        if len(writes) == stop_at:
            os._exit(9)
        return done
    return write

with patch.object(server, "get_embedding_provider", return_value=None), \\
     patch.object(server, "_invalidate_cache"):
    server.recall_save(content="The old fact", category="fact", node_id="old1")
    server.recall_save(content="The successor fact", category="fact", node_id="succ1")
    server.recall_save(content="A spare fact that already exists", category="fact", node_id="spare1")
    db = RecallDB(live_store_path(project_index_dir(None)))
    RecallDB.upsert_knowledge_node = counted(RecallDB.upsert_knowledge_node, "index")
    # update_node writes through append_node, so append_node alone counts each file write once.
    knowledge.append_node = counted(knowledge.append_node, "file")
    with patch.object(server, "_get_index", return_value=SimpleNamespace(_db=db)):
        if action == "words":
            out = server.recall_contradict(action="correct", old_node_id="old1", new_content="The new fact")
        else:
            out = server.recall_contradict(action="correct", old_node_id="old1", successor_node_id="succ1")
print(out)
print("WRITES", writes)
"""


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setenv("SYNAPT_RECALL_ROOT", str(tmp_path))
    monkeypatch.delenv("GRIPSPACE_ROOT", raising=False)
    return tmp_path


def _quiet():
    return patch.object(server, "get_embedding_provider", return_value=None), patch.object(server, "_invalidate_cache")


def _save(**kw):
    a, b = _quiet()
    with a, b:
        return server.recall_save(**kw)


def _db():
    return RecallDB(live_store_path(project_index_dir(None)))


def _call(**kw):
    db = _db()
    a, b = _quiet()
    try:
        with a, b, patch.object(server, "_get_index", return_value=SimpleNamespace(_db=db)):
            return server.recall_contradict(**kw)
    finally:
        db.close()


def _correct(node_id="old1", **kw):
    return _call(action="correct", old_node_id=node_id, **kw)


def _stores():
    """The bytes of knowledge.jsonl and of the index (its database and its write-ahead log)."""
    paths = [knowledge._knowledge_path(), live_store_path(project_index_dir(None))]
    paths.append(paths[1].with_name(paths[1].name + "-wal"))
    # Opening the index makes an empty log, the same as none.
    return [p.read_bytes() if p.exists() else b"" for p in paths]


def _refused(node_id="old1", **kw):
    before = _stores()
    out = _correct(node_id, **kw)
    assert _stores() == before, f"a refusal wrote: {out}"
    return out


def _file():
    latest = {}
    for line in knowledge._knowledge_path().read_text(encoding="utf-8").splitlines():
        if line.strip():
            record = json.loads(line)
            latest[record["id"]] = record
    return latest


def _index():
    db = _db()
    try:
        ids = [row[0] for row in db._conn.execute("SELECT id FROM knowledge")]
        return {i: db.get_knowledge_node(i) for i in ids}
    finally:
        db.close()


def _with(content):
    """The ids that hold *content*, the same in both stores."""
    in_file = sorted(i for i, n in _file().items() if n.get("content") == content)
    assert sorted(i for i, n in _index().items() if n.get("content") == content) == in_file
    return in_file


def _status(node_id):
    return [_file()[node_id]["status"], _index()[node_id]["status"]]


def _run_printed(out, marker):
    """Run the call a reply prints, as a person would type it, with the words put in where it leaves them out."""
    assert marker in out, out
    call = out.split(marker, 1)[1].replace("<the fact>", repr(OLD))
    return eval(call, {"recall_contradict": _call, "recall_save": _save})


def _mark(node_id, **fields):
    """Set fields on a fact in both stores, for states no call can make."""
    knowledge.update_node(node_id, fields, knowledge._knowledge_path())
    db = _db()
    try:
        db.upsert_knowledge_node({**db.get_knowledge_node(node_id), **fields})
    finally:
        db.close()


def _base():
    _save(content=OLD, category="fact", node_id="old1")
    _save(content=SPARE, category="fact", node_id="spare1")


def _replaced():
    _base()
    assert _correct(new_content=NEW).startswith("Corrected:")
    return _with(NEW)[0]


def _call_for(path, node_id):
    if path == "words":
        return f"recall_contradict(action='correct', old_node_id='{node_id}', new_content='{OTHER}')"
    return f"recall_contradict(action='correct', old_node_id='{node_id}', successor_node_id='spare1')"


# The fact was replaced: the reply names the fact that stands now and the call to correct it.

@pytest.mark.parametrize("path", PATHS)
def test_replaced_names_the_fact_that_stands(root, path):
    new = _replaced()
    out = _refused(**PATHS[path])
    assert out == (
        HEAD.format("old1", "contradicted")
        + f" It was replaced, and the fact that stands now is {new}: \"{NEW}\". Correct that one: "
        + _call_for(path, new)
    )
    assert _run_printed(out, "Correct that one: ").startswith("Corrected:")
    assert _status(new) == ["contradicted", "contradicted"]
    assert _status("old1") == ["contradicted", "contradicted"]
    assert _file()["old1"]["superseded_by"] == new


@pytest.mark.parametrize("path", PATHS)
def test_chain_of_three_names_the_end(root, path):
    first = _replaced()
    assert _correct(first, new_content="The newest fact").startswith("Corrected:")
    end = _with("The newest fact")[0]
    out = _refused(**PATHS[path])
    assert out == (
        HEAD.format("old1", "contradicted")
        + f" It was replaced, and the fact that stands now is {end}: \"The newest fact\". Correct that one: "
        + _call_for(path, end)
    )
    assert _run_printed(out, "Correct that one: ").startswith("Corrected:")
    assert _status(end) == ["contradicted", "contradicted"]
    assert _file()["old1"]["superseded_by"] == first


def test_chain_end_named_as_successor_has_nothing_to_do(root):
    first = _replaced()
    assert _correct(first, new_content="The newest fact").startswith("Corrected:")
    end = _with("The newest fact")[0]
    assert _refused(successor_node_id=end) == (
        HEAD.format("old1", "contradicted")
        + f" It was replaced, and the fact that stands now is {end}, the successor you named; nothing is left to do."
    )


@pytest.mark.parametrize("path", PATHS)
def test_replaced_by_a_retracted_fact_says_nothing_stands(root, path):
    new = _replaced()
    assert _save(node_id=new, retract=True).startswith("Knowledge node retracted")
    out = _refused(**PATHS[path])
    assert out == (
        HEAD.format("old1", "contradicted")
        + f" It was replaced by {new}, which is retracted, so no fact stands in its place. "
        + f"To bring this one back, call recall_save(node_id='old1', content=<the fact>, restore=True)"
    )
    assert OLD not in out  # the words a person took back are not said again
    _run_printed(out, "call ")
    assert _status("old1") == ["active", "active"]


@pytest.mark.parametrize("path", PATHS)
def test_chain_ending_retracted_says_nothing_stands(root, path):
    first = _replaced()
    assert _correct(first, new_content="The newest fact").startswith("Corrected:")
    end = _with("The newest fact")[0]
    assert _save(node_id=end, retract=True).startswith("Knowledge node retracted")
    out = _refused(**PATHS[path])
    assert out == (
        HEAD.format("old1", "contradicted")
        + f" It was replaced and the last fact of its line is {end}, which is retracted, so no fact stands "
        + f"in its place. To bring this one back, call recall_save(node_id='old1', content=<the fact>, restore=True)"
    )


@pytest.mark.parametrize("path", PATHS)
def test_replaced_by_a_missing_fact_says_nothing_stands(root, path):
    _base()
    _mark("old1", status="contradicted", superseded_by="gone00000000")
    out = _refused(**PATHS[path])
    assert out == (
        HEAD.format("old1", "contradicted")
        + " It was replaced by gone00000000, which no store holds, so no fact stands in its place. "
        + f"To bring this one back, call recall_save(node_id='old1', content=<the fact>, restore=True)"
    )
    assert OLD not in out  # the words a person took back are not said again
    _run_printed(out, "call ")
    assert _status("old1") == ["active", "active"]


@pytest.mark.parametrize("path", PATHS)
def test_line_in_a_circle_ends(root, path):
    _base()
    _save(content="A fact in a loop", category="fact", node_id="loop1")
    _mark("old1", status="contradicted", superseded_by="loop1")
    _mark("loop1", status="contradicted", superseded_by="old1")
    out = _refused(**PATHS[path])
    assert out.startswith(
        HEAD.format("old1", "contradicted")
        + " It was replaced by loop1, and the line runs in a circle, so no fact stands in its place."
    ), out


@pytest.mark.parametrize("path", PATHS)
def test_retracted_gives_the_restore_call(root, path):
    _base()
    assert _save(node_id="old1", retract=True).startswith("Knowledge node retracted")
    out = _refused(**PATHS[path])
    assert out == (
        HEAD.format("old1", "retracted")
        + f" It was retracted. To bring it back, call recall_save(node_id='old1', content=<the fact>, "
        + "restore_retracted=True)"
    )
    assert OLD not in out  # the words a person took back are not said again
    _run_printed(out, "call ")
    assert _status("old1") == ["active", "active"]


def _contested_pair():
    _base()
    _save(content=NEW, category="fact", node_id="new1")
    for node_id in ("old1", "new1"):
        _mark(node_id, status="contested")
    db = _db()
    try:
        cid = db.add_pending_contradiction(
            "old1", NEW, category="fact", reason="judge flagged a conflict",
            detected_by="consolidation", new_node_id="new1",
        )
    finally:
        db.close()
    assert cid == 1


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("node_id,other,said", [("old1", "new1", NEW), ("new1", "old1", OLD)])
def test_contested_names_the_other_fact_and_the_queue_call(root, path, node_id, other, said):
    _contested_pair()
    out = _refused(node_id, **PATHS[path])
    assert out == (
        HEAD.format(node_id, "contested")
        + f" It is contested with {other}: \"{said}\". Settle the pair in the review queue first; "
        + "resolution 'existing_wins' keeps old1, 'candidate_wins' keeps new1, 'false_positive' keeps both: "
        + "recall_contradict(action='resolve', contradiction_id=1, resolution='existing_wins')"
    )
    assert _status("old1") == ["contested", "contested"]
    assert _run_printed(out, "keeps both: ").startswith("Contradiction #1 resolved: existing node wins")
    assert _status("old1") == ["active", "active"]


@pytest.mark.parametrize("path", PATHS)
def test_chain_ending_contested_names_the_pair(root, path):
    _contested_pair()
    _save(content="The first fact", category="fact", node_id="first1")
    _mark("first1", status="contradicted", superseded_by="old1")
    out = _refused("first1", **PATHS[path])
    assert out == (
        HEAD.format("first1", "contradicted")
        + f" It was replaced, and the fact at the end of its line, old1, is contested with new1: \"{NEW}\". "
        + "Settle the pair in the review queue first; resolution 'existing_wins' keeps old1, 'candidate_wins' "
        + "keeps new1, 'false_positive' keeps both: "
        + "recall_contradict(action='resolve', contradiction_id=1, resolution='existing_wins')"
    )


@pytest.mark.parametrize("path", PATHS)
def test_retired_candidate_is_refused(root, path):
    _contested_pair()
    assert _call(action="resolve", contradiction_id=1, resolution="existing_wins").startswith("Contradiction #1 resolved")
    assert _refused("new1", **PATHS[path]) == HEAD.format("new1", "stale")


@pytest.mark.parametrize("path", PATHS)
def test_archived_says_so(root, path):
    _base()
    assert _call(action="forget", old_node_id="old1").startswith("Forgotten:")
    assert _refused(**PATHS[path]) == HEAD.format("old1", "archived") + " It was archived by forget and is out of search."


# The file ahead of the index: a correction whose index write was refused.

def _index_refuses(refuse=lambda node: True, **kw):
    """Correct old1 while the index refuses the writes *refuse* picks."""
    upsert = RecallDB.upsert_knowledge_node

    def write(self, node):
        if refuse(node):
            raise sqlite3.OperationalError("disk I/O error")
        return upsert(self, node)

    with patch.object(RecallDB, "upsert_knowledge_node", write):
        out = _correct(**kw)
    assert out.startswith("Corrected in knowledge.jsonl"), out


@pytest.mark.parametrize("path", PATHS)
def test_file_ahead_of_the_index_is_asked(root, path):
    _base()
    _index_refuses(new_content=NEW)
    file = _file()
    new = file["old1"]["superseded_by"]
    assert file["old1"]["status"] == "contradicted" and file[new]["content"] == NEW
    assert _index()["old1"]["status"] == "active" and new not in _index()
    out = _refused(**PATHS[path])
    call = f"recall_contradict(action='correct', old_node_id='old1', new_content='{NEW}')"
    assert out == (
        HEAD.format("old1", "contradicted")
        + f" A correction of it to {new} stopped before it was finished. Finish that one first, then correct {new}: "
        + call
    )
    assert _run_printed(out, f"then correct {new}: ").startswith("Corrected:")
    assert _with(NEW) == [new]
    assert _status("old1") == ["contradicted", "contradicted"]
    assert _index()["old1"]["superseded_by"] == new


# Finishing a stopped correction: every place a stop can fall, on both paths.

def _stop(root, action, stop_at):
    env = dict(os.environ, SYNAPT_RECALL_ROOT=str(root), PYTHONIOENCODING="utf-8")
    env.pop("GRIPSPACE_ROOT", None)
    done = subprocess.run(
        [sys.executable, "-c", CHILD, action, str(stop_at)],
        capture_output=True, text=True, encoding="utf-8", timeout=120, env=env,
    )
    want = 9 if stop_at else 0
    assert done.returncode == want, f"stop {stop_at}: {done.returncode} {done.stdout} {done.stderr[-800:]}"
    return done.stdout


WORDS_STOPS = {"new fact, file": 1, "new fact, index": 2, "old mark, file": 3, "finished": 0}


@pytest.mark.parametrize("stop", WORDS_STOPS)
def test_same_words_finish_a_stopped_correction(root, stop):
    _stop(root, "words", WORDS_STOPS[stop])
    before = _stores()
    assert _correct(new_content=NEW).startswith("Corrected:")
    if stop == "finished":
        assert _stores() == before, "a finished correction was written again"
    new = _with(NEW)
    assert len(new) == 1, f"stop {stop}: {len(new)} new facts"
    assert _status(new[0]) == ["active", "active"]
    assert _status("old1") == ["contradicted", "contradicted"]
    assert _file()["old1"]["superseded_by"] == _index()["old1"]["superseded_by"] == new[0]


@pytest.mark.parametrize("refuse", ["every write", "the new fact only"])
def test_same_words_finish_after_the_index_refused(root, refuse):
    _base()
    _index_refuses((lambda node: True) if refuse == "every write" else (lambda node: node["id"] != "old1"), new_content=NEW)
    assert _correct(new_content=NEW).startswith("Corrected:")
    new = _with(NEW)
    assert len(new) == 1
    assert _status("old1") == ["contradicted", "contradicted"]
    assert _index()["old1"]["superseded_by"] == new[0]


@pytest.mark.parametrize("stop", ["new fact, file", "new fact, index"])
@pytest.mark.parametrize("path", PATHS)
def test_old_fact_still_active_in_both_is_not_refused(root, stop, path):
    """A stop before the old fact is marked leaves it active: other words, or a successor, go through."""
    _stop(root, "words", WORDS_STOPS[stop])
    assert _correct(**PATHS[path]).startswith("Corrected:")


def test_successor_stopped_after_the_file_is_finished_by_the_same_successor(root):
    _stop(root, "successor", 1)
    assert _file()["old1"]["superseded_by"] == "succ1"
    assert _index()["old1"]["status"] == "active"
    assert _correct(successor_node_id="succ1") == "Corrected: 'old1' superseded by existing node 'succ1'."
    assert _status("old1") == ["contradicted", "contradicted"]
    assert _index()["old1"]["superseded_by"] == "succ1"


@pytest.mark.parametrize("path", PATHS)
def test_successor_stopped_after_the_file_refuses_another_change(root, path):
    _stop(root, "successor", 1)
    out = _refused(**PATHS[path])
    call = "recall_contradict(action='correct', old_node_id='old1', successor_node_id='succ1')"
    assert out == (
        HEAD.format("old1", "contradicted")
        + f" A correction of it to succ1 stopped before it was finished. Finish that one first, then correct succ1: "
        + call
    )
    assert _run_printed(out, "then correct succ1: ").startswith("Corrected:")
    assert _status("old1") == ["contradicted", "contradicted"]


def test_successor_finished_has_nothing_to_do(root):
    _stop(root, "successor", 0)
    assert _refused(successor_node_id="succ1") == (
        HEAD.format("old1", "contradicted") + " It was replaced by succ1, the successor you named; nothing is left to do."
    )


# The other fact of a contested pair was taken back since; the review is still pending.

@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("node_id,other,said,keeps", [
    ("old1", "new1", NEW, "existing_wins"), ("new1", "old1", OLD, "candidate_wins"),
])
@pytest.mark.parametrize("state", ["retracted", "archived"])
def test_contested_with_a_fact_taken_back_keeps_its_words_unsaid(root, path, node_id, other, said, keeps, state):
    _contested_pair()
    if state == "retracted":
        _save(node_id=other, retract=True)
    else:
        _call(action="forget", old_node_id=other)
    assert _status(other) == [state, state]
    out = _refused(node_id, **PATHS[path])
    assert said not in out
    assert out == (
        HEAD.format(node_id, "contested")
        + f" It is contested with {other}, which is {state} by now. Settle the review first; this keeps {node_id}: "
        + f"recall_contradict(action='resolve', contradiction_id=1, resolution='{keeps}')"
    )
    assert _run_printed(out, f"this keeps {node_id}: ").startswith("Contradiction #1 resolved")
    assert _status(node_id) == ["active", "active"]
    assert "active" not in _status(other)


def test_contested_with_a_fact_only_the_file_says_is_retracted(root):
    _contested_pair()
    knowledge.update_node("new1", {"status": "retracted"}, knowledge._knowledge_path())
    assert _status("new1") == ["retracted", "contested"]
    out = _refused(new_content=OTHER)
    assert NEW not in out and "new1, which is retracted by now" in out


def test_contested_with_a_fact_only_the_index_says_is_retracted(root):
    _contested_pair()
    db = _db()
    try:
        db.upsert_knowledge_node({**db.get_knowledge_node("new1"), "status": "retracted"})
    finally:
        db.close()
    assert _status("new1") == ["contested", "retracted"]
    out = _refused(new_content=OTHER)
    assert NEW not in out and "new1, which is retracted by now" in out


def test_contested_with_a_missing_fact_prints_no_call(root):
    _base()
    _mark("old1", status="contested")
    db = _db()
    try:
        db.add_pending_contradiction(
            "old1", NEW, category="fact", reason="judge flagged a conflict",
            detected_by="consolidation", new_node_id="gone1",
        )
    finally:
        db.close()
    assert _refused(new_content=OTHER) == (
        HEAD.format("old1", "contested")
        + " It is contested with gone1, which the index does not hold, so review #1 cannot be settled now."
    )


def _drop_from_index(node_id):
    db = _db()
    try:
        db._conn.execute("DELETE FROM knowledge WHERE id = ?", (node_id,))
        db._conn.commit()
    finally:
        db.close()
    assert node_id not in _index() and node_id in _file()


def test_contested_with_a_retracted_fact_the_index_lacks_prints_no_call(root):
    _contested_pair()
    knowledge.update_node("new1", {"status": "retracted"}, knowledge._knowledge_path())
    _drop_from_index("new1")
    assert _refused(new_content=OTHER) == (
        HEAD.format("old1", "contested")
        + " It is contested with new1, which is retracted by now and which the index does not hold, "
        + "so review #1 cannot be settled now."
    )


def test_line_ending_contested_in_a_fact_the_index_lacks_prints_no_call(root):
    _contested_pair()
    _save(content="The first fact", category="fact", node_id="first1")
    _mark("first1", status="contradicted", superseded_by="old1")
    _drop_from_index("old1")
    assert _refused("first1", new_content=OTHER) == (
        HEAD.format("first1", "contradicted")
        + " It was replaced, and the fact at the end of its line, old1, is contested with new1. "
        + "The index does not hold old1, so review #1 cannot be settled now."
    )


# The end of the line, where the two stores do not say the same.

@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("line", ["direct", "of three"])
@pytest.mark.parametrize("store", ["file", "index"])
@pytest.mark.parametrize("state", ["retracted", "archived"])
def test_an_end_only_one_store_says_was_taken_back_does_not_stand(root, path, line, store, state):
    end, words = _replaced(), NEW
    if line == "of three":
        words = "The newest fact"
        assert _correct(end, new_content=words).startswith("Corrected:")
        end = _with(words)[0]
    if store == "file":
        knowledge.update_node(end, {"status": state}, knowledge._knowledge_path())
    else:
        db = _db()
        try:
            db.upsert_knowledge_node({**db.get_knowledge_node(end), "status": state})
        finally:
            db.close()
    assert sorted(_status(end)) == sorted(["active", state])
    out = _refused(**PATHS[path])
    assert words not in out
    assert f"{end}, which is {state}, so no fact stands in its place." in out
    assert "Correct that one" not in out


def _set(store, node_id, **fields):
    """Set fields on a fact in one store alone."""
    if store == "file":
        knowledge.update_node(node_id, fields, knowledge._knowledge_path())
        return
    db = _db()
    try:
        db.upsert_knowledge_node({**db.get_knowledge_node(node_id), **fields})
    finally:
        db.close()


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("stores", [("file",), ("index",), ("file", "index")], ids="+".join)
def test_a_fact_replaced_and_then_retracted_names_the_fact_that_stands(root, path, stores):
    new = _replaced()
    for store in stores:
        _set(store, "old1", status="retracted")
    out = _refused(**PATHS[path])
    assert out == (
        HEAD.format("old1", "retracted")
        + f" It was replaced, and the fact that stands now is {new}: \"{NEW}\". Correct that one: "
        + _call_for(path, new)
    )
    before = _status("old1")
    assert _run_printed(out, "Correct that one: ").startswith("Corrected:")
    assert _status("old1") == before


def test_the_words_of_the_replacement_do_not_finish_a_correction_of_a_retracted_fact(root):
    new = _replaced()
    assert _save(node_id="old1", retract=True).startswith("Knowledge node retracted")
    assert "nothing is left to do" in _refused(new_content=NEW)
    assert "nothing is left to do" in _refused(successor_node_id=new)
    assert _status("old1") == ["retracted", "retracted"]


@pytest.mark.parametrize("stores", [("file",), ("index",), ("file", "index")], ids="+".join)
def test_replaced_and_both_retracted_gives_a_restore_call_that_runs(root, stores):
    new = _replaced()
    assert _save(node_id=new, retract=True).startswith("Knowledge node retracted")
    for store in stores:
        _set(store, "old1", status="retracted")
    out = _refused(new_content=OTHER)
    assert out == (
        HEAD.format("old1", "retracted")
        + f" It was replaced by {new}, which is retracted, so no fact stands in its place. To bring this one back, "
        + "call recall_save(node_id='old1', content=<the fact>, restore=True, restore_retracted=True)"
    )
    _run_printed(out, "call ")
    assert _status("old1") == ["active", "active"]


# Every pair of states the two stores can hold: each call a reply prints is taken when it is run.

STATES = ["active", "contested", "contradicted", "archived", "retracted"]
TAKEN = ("Corrected: ", "Knowledge node re-activated: ", "Knowledge node updated: ")


def _printed_call_is_taken(out):
    call = re.search(r"recall_(?:contradict|save)\(.*\)$", out)
    if call:
        assert _run_printed(out, out[: call.start()]).startswith(TAKEN), out


def _replaced_by_another_line():
    """old1 replaced by succ1, a fact that existed before and keeps a line of its own."""
    _base()
    _save(content=NEW, category="fact", node_id="succ1")
    assert _correct(successor_node_id="succ1").startswith("Corrected:")
    return "succ1"


LINES = {"its own line": _replaced, "another line": _replaced_by_another_line}


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("line", LINES)
@pytest.mark.parametrize("which", ["the old fact", "the replacement"])
@pytest.mark.parametrize("in_index", STATES)
@pytest.mark.parametrize("in_file", STATES)
def test_every_printed_call_is_taken(root, path, line, which, in_file, in_index):
    new = LINES[line]()
    node_id, words = ("old1", OLD) if which == "the old fact" else (new, NEW)
    _set("file", node_id, status=in_file)
    _set("index", node_id, status=in_index)
    before = _stores()
    out = _correct(**PATHS[path])
    if out.startswith("Corrected: "):
        assert which == "the old fact" and in_file == in_index == "active"
        return
    assert _stores() == before
    if "retracted" in (in_file, in_index):
        assert words not in out
    _printed_call_is_taken(out)


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("in_index", STATES)
@pytest.mark.parametrize("in_file", STATES)
def test_every_printed_call_is_taken_for_a_fact_never_replaced(root, path, in_file, in_index):
    _base()
    _set("file", "old1", status=in_file)
    _set("index", "old1", status=in_index)
    before = _stores()
    out = _correct(**PATHS[path])
    if out.startswith("Corrected: "):
        assert in_file == in_index == "active"
        return
    assert _stores() == before
    if "retracted" in (in_file, in_index):
        assert OLD not in out
    _printed_call_is_taken(out)


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("line", LINES)
@pytest.mark.parametrize("in_index", STATES)
@pytest.mark.parametrize("in_file", STATES)
def test_every_printed_call_is_taken_when_the_index_lacks_the_replacement(root, path, line, in_file, in_index):
    new = LINES[line]()
    _set("file", "old1", status=in_file)
    _set("index", "old1", status=in_index)
    _drop_from_index(new)
    before = _stores()
    out = _correct(**PATHS[path])
    if out.startswith("Corrected: "):
        assert in_file == in_index == "active"
        return
    assert _stores() == before
    if "retracted" in (in_file, in_index):
        assert OLD not in out
    _printed_call_is_taken(out)


@pytest.mark.parametrize("path", PATHS)
def test_a_stopped_correction_to_another_line_the_index_lacks_prints_no_call(root, path):
    new = _replaced_by_another_line()
    _set("index", "old1", status="active")
    _drop_from_index(new)
    assert _refused(**PATHS[path]) == (
        HEAD.format("old1", "contradicted")
        + f" A correction of it to {new} stopped before it was finished. "
        "The index does not hold that one yet, so it cannot be finished until the next sync."
    )


@pytest.mark.parametrize("path", PATHS)
def test_an_end_the_index_does_not_hold_yet_prints_no_call(root, path):
    first = _replaced()
    assert _correct(first, new_content="The newest fact").startswith("Corrected:")
    end = _with("The newest fact")[0]
    _drop_from_index(end)
    assert _refused(**PATHS[path]) == (
        HEAD.format("old1", "contradicted")
        + f" It was replaced, and the fact that stands now is {end}: \"The newest fact\". "
        + "The index does not hold that one yet, so it cannot be corrected until the next sync."
    )
    assert "not found" in _correct(end, **PATHS[path])  # the call that would have been printed


# The words given are those of the fact that stands already.

def test_words_the_end_of_the_line_already_says_have_nothing_to_do(root):
    first = _replaced()
    assert _correct(first, new_content="The newest fact").startswith("Corrected:")
    end = _with("The newest fact")[0]
    assert _refused(new_content="The newest fact") == (
        HEAD.format("old1", "contradicted")
        + f" It was replaced, and the fact that stands now, {end}, already says that; nothing is left to do."
    )
    assert _with("The newest fact") == [end]


def test_words_the_successor_already_says_have_nothing_to_do(root):
    _stop(root, "successor", 0)
    words = _file()["succ1"]["content"]
    assert _refused(new_content=words) == (
        HEAD.format("old1", "contradicted")
        + " It was replaced, and the fact that stands now, succ1, already says that; nothing is left to do."
    )
    assert _with(words) == ["succ1"]


# Real defaults: a child process, a fresh store, nothing patched.

DEFAULTS = """
from synapt.recall import server
from synapt.recall.core import project_data_dir
print("STORE", project_data_dir())
server.recall_save(content="Deploys go out on Tuesday at noon", category="fact", node_id="old1")
print(server.recall_contradict(action="correct", old_node_id="old1", new_content="Releases ship Thursday morning from main"))
print(server.recall_contradict(action="correct", old_node_id="old1", new_content="Friday evening is the only safe slot for rollouts"))
print("SEARCH", server.recall_search("Tuesday Thursday Friday deploys releases rollouts"))
"""


def test_real_defaults_correcting_the_old_fact_again_is_refused(root):
    env = dict(os.environ, SYNAPT_RECALL_ROOT=str(root), PYTHONIOENCODING="utf-8")
    env.pop("GRIPSPACE_ROOT", None)
    done = subprocess.run(
        [sys.executable, "-c", DEFAULTS], capture_output=True, text=True, encoding="utf-8",
        timeout=300, env=env,
    )
    assert done.returncode == 0, done.stderr[-800:]
    out = done.stdout
    assert f"STORE {project_data_dir()}" in out
    assert "Corrected: 'old1' superseded with: Releases ship Thursday morning from main" in out
    assert HEAD.format("old1", "contradicted") + " It was replaced" in out
    search = out.split("SEARCH", 1)[1]
    assert "Releases ship Thursday morning from main" in search
    assert "Friday evening" not in search
    assert "Tuesday at noon" not in search

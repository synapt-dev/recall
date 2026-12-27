"""Confirming a queued contradiction after its old fact changed.

A fact can be corrected, retracted, archived or contested while a contradiction
against it waits in the queue. Superseding it again then left two current
facts, or brought a taken-back fact back. A confirm now writes only while the
old fact stands, or against the fact that stands at the end of its line when a
person names it with old_node_id; otherwise it writes nothing, leaves the entry
pending and says what stands. No reply says the queued words or those of a
fact taken back. Every row reads both stores after the call.
"""

import asyncio
import functools
import json
import os
import re
import subprocess
import sys
import uuid
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from synapt.recall import knowledge, server
from synapt.recall.server import _contradiction_node_id
from synapt.recall.core import project_index_dir
from synapt.recall.sharding import live_store_path
from synapt.recall.storage import RecallDB

OLD = "The blue bin goes out on the north side of the lane"
QUEUED = "The blue bin goes out by the garage door"
NEW = "The blue bin goes out on the south side of the lane"
NEWER = "The blue bin goes out at the corner of the lane"
SECOND = "The blue bin goes out behind the shed"
SPARE = "The green bin is collected every other Monday"
# Words of the queued fact, the old fact and a fact taken back; none is said in a refusal.
QUEUED_WORDS = ("garage door", "behind the shed")
OLD_WORDS = ("north side",)


@pytest.fixture
def root(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("SYNAPT_RECALL_ROOT", str(tmp_path / "proj"))
    monkeypatch.delenv("GRIPSPACE_ROOT", raising=False)
    (tmp_path / "proj").mkdir()
    return tmp_path / "proj"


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
        db.close()  # Windows cannot remove an open database


def _flag(words=QUEUED):
    out = _call(action="flag", claim=words, old_node_id="old1", reason="seen at the kerb")
    return int(re.search(r"contradiction_id=(\d+)", out).group(1))


def _confirm(cid, **kw):
    return _call(action="resolve", contradiction_id=cid, resolution="confirmed", **kw)


def _dismiss(cid):
    return _call(action="resolve", contradiction_id=cid, resolution="dismissed")


def _correct(node_id, words):
    out = _call(action="correct", old_node_id=node_id, new_content=words)
    assert out.startswith("Corrected:"), out
    return _with(words)[0]


def _file():
    latest = {}
    with open(knowledge._knowledge_path(), encoding="utf-8") as f:
        for line in f.read().splitlines():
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


def _queue():
    db = _db()
    try:
        return {r[0]: r[1] for r in db.index_conn.execute("SELECT id, status FROM pending_contradictions")}
    finally:
        db.close()


def _with(content):
    """The ids that hold *content*, the same in both stores."""
    in_file = sorted(i for i, n in _file().items() if n.get("content") == content)
    assert sorted(i for i, n in _index().items() if n.get("content") == content) == in_file
    return in_file


def _current():
    """The active facts, the same in both stores."""
    in_file = sorted(i for i, n in _file().items() if n.get("status", "active") == "active")
    assert sorted(i for i, n in _index().items() if n.get("status", "active") == "active") == in_file
    return in_file


def _facts():
    """What a refusal must leave alone: the bytes of knowledge.jsonl and the index's facts."""
    with open(knowledge._knowledge_path(), "rb") as f:
        data = f.read()
    return data, _index()


def _status(node_id):
    return [_file()[node_id].get("status"), _index()[node_id].get("status")]


def _after(node_id):
    return [_file()[node_id].get("superseded_by"), _index()[node_id].get("superseded_by")]


def _own(cid):
    db = _db()
    try:
        row = db.index_conn.execute("SELECT * FROM pending_contradictions WHERE id = ?", (cid,)).fetchone()
        return _contradiction_node_id(row)
    finally:
        db.close()


def _refused(cid, **kw):
    before = _facts()
    out = _confirm(cid, **kw)
    assert out.startswith(f"Nothing was changed. Contradiction #{cid} is NOT confirmed and stays pending: "), out
    assert _facts() == before, f"a refusal wrote: {out}"
    assert _queue()[cid] == "pending"
    return out


def _unsaid(out, *words):
    assert not [w for w in QUEUED_WORDS + OLD_WORDS + words if w in out], out


def _run_printed(out):
    marker = "To put the queued words in its place: "
    assert marker in out, out
    call = out.split(marker, 1)[1].split(". To keep ", 1)[0]
    return eval(call, {"recall_contradict": _call})


def _printed(out):
    """The one call a reply prints, as printed."""
    calls = re.findall(r"recall_contradict\([^)]*\)", out)
    assert len(calls) == 1, out
    return calls[0]


def _search(words):
    with patch.object(server, "get_embedding_provider", return_value=None):
        try:
            return server.recall_search(words)
        finally:
            server._invalidate_cache()  # Windows cannot remove an open database


def _list():
    return _call(action="list", limit=0)


def _base():
    _save(content=OLD, category="fact", node_id="old1")
    _save(content=SPARE, category="fact", node_id="spare1")


# The seen case: corrected, then the queued entry confirmed.

def test_corrected_then_confirmed_writes_nothing_and_names_what_stands(root):
    _base()
    cid = _flag()
    new = _correct("old1", NEW)
    out = _refused(cid)
    assert out == (
        f"Nothing was changed. Contradiction #{cid} is NOT confirmed and stays pending: its old fact "
        f"'old1' was replaced meanwhile, and the fact that stands now is {new}: \"{NEW}\". To put the "
        f"queued words in its place: recall_contradict(action='resolve', contradiction_id={cid}, "
        f"resolution='confirmed', old_node_id='{new}'). To keep {new}, dismiss #{cid}."
    )
    _unsaid(out)
    assert _current() == sorted([new, "spare1"])
    listed = _list()
    assert f"Old: (old1 was replaced meanwhile, and the fact that stands now is {new}; not shown)" in listed
    assert "north side" not in listed
    # The reply's other way: keep the fact that stands.
    assert _dismiss(cid) == (
        f"Contradiction #{cid} dismissed — no fact changed; its old fact 'old1' was replaced meanwhile, "
        f"and the fact that stands now is {new}."
    )
    assert _queue()[cid] == "dismissed" and _current() == sorted([new, "spare1"])


def test_the_printed_call_replaces_the_fact_that_stands(root):
    _base()
    cid = _flag()
    new = _correct("old1", NEW)
    out = _run_printed(_refused(cid))
    own = _own(cid)
    assert out == f"Contradiction #{cid} confirmed — {new}, the fact that stood in its old fact's place, superseded."
    assert _current() == sorted([own, "spare1"])
    assert _with(QUEUED) == [own]
    assert _status(new) == ["contradicted", "contradicted"] and _after(new) == [own, own]
    assert _after("old1") == [new, new]  # the first correction keeps its place in the line
    assert _queue()[cid] == "confirmed"


@pytest.mark.parametrize("wrong", ["old1", "spare1"])
def test_an_id_that_is_not_the_end_of_the_line_writes_nothing(root, wrong):
    """An older fact of the same line, and a fact of another line."""
    _base()
    cid = _flag()
    new = _correct("old1", NEW)
    out = _refused(cid, old_node_id=wrong)
    assert f"old_node_id '{wrong}' is not the fact that stands in the line of 'old1' ('{new}'). " in out
    assert f"the fact that stands now is {new}" in out and f"old_node_id='{new}'" in out
    _unsaid(out)
    assert _current() == sorted([new, "spare1"])


@pytest.mark.parametrize("then", [{}, {"old_node_id": "old1"}])
def test_an_id_while_the_old_fact_still_stands_must_be_the_old_fact(root, then):
    """The reply's way, a confirm without old_node_id, and the old fact's own id."""
    _base()
    cid = _flag()
    out = _refused(cid, old_node_id="spare1")
    assert "'old1' still stands; confirm without old_node_id." in out
    _unsaid(out)
    own = _own(cid)
    assert _confirm(cid, **then) == f"Contradiction #{cid} confirmed — old node superseded."
    assert _current() == sorted([own, "spare1"])


def test_old_node_id_is_not_taken_by_a_dismiss(root):
    _base()
    cid = _flag()
    new = _correct("old1", NEW)
    before = _facts()
    out = _call(action="resolve", contradiction_id=cid, resolution="dismissed", old_node_id=new)
    assert out.startswith("Error: old_node_id is taken by resolve only to confirm"), out
    assert _facts() == before and _queue()[cid] == "pending"


def test_a_chain_of_corrections_names_its_end(root):
    _base()
    cid = _flag()
    first = _correct("old1", NEW)
    end = _correct(first, NEWER)
    out = _refused(cid)
    assert f"the fact that stands now is {end}: \"{NEWER}\"" in out
    assert "south side" not in out
    _unsaid(out)
    out = _refused(cid, old_node_id=first)
    assert f"old_node_id '{first}' is not the fact that stands" in out
    own = _own(cid)
    _run_printed(out)
    assert _current() == sorted([own, "spare1"])
    assert _after(end) == [own, own] and _after(first) == [end, end] and _after("old1") == [first, first]


@pytest.mark.parametrize("named", ["none", "the end", "empty"])
@pytest.mark.parametrize("variant", [QUEUED, QUEUED + ".", "'" + QUEUED + "'"])
def test_the_fact_that_stands_already_says_the_queued_words(root, variant, named):
    _base()
    cid = _flag()
    new = _correct("old1", variant)
    before = _facts()
    out = _confirm(cid, **{"none": {}, "the end": {"old_node_id": new}, "empty": {"old_node_id": ""}}[named])
    assert out == f"Contradiction #{cid} confirmed — nothing written: the fact that stands now, {new}, already says it."
    assert _facts() == before
    assert _queue()[cid] == "confirmed"
    assert _current() == sorted([new, "spare1"])


def _store_bytes():
    """Every file of the store, knowledge.jsonl and the index, byte for byte."""
    top = knowledge._knowledge_path().parent
    return {p: p.read_bytes() for p in sorted(top.rglob("*")) if p.is_file()}


@pytest.mark.parametrize("wrong", ["old1", "spare1", "nowhere9"])
def test_a_wrong_id_settles_nothing_when_the_fact_that_stands_already_says_it(root, wrong):
    """An older fact of the line, a fact of another line, an id in no store."""
    _base()
    cid = _flag()
    new = _correct("old1", QUEUED)
    before = _store_bytes()
    out = _refused(cid, old_node_id=wrong)
    call = f"recall_contradict(action='resolve', contradiction_id={cid}, resolution='confirmed')"
    assert out == (
        f"Nothing was changed. Contradiction #{cid} is NOT confirmed and stays pending: old_node_id "
        f"'{wrong}' is not the fact that stands in the line of 'old1' ('{new}'). the fact that stands "
        f"now, {new}, already says the queued words. A confirm without old_node_id settles the entry: "
        f"{call}."
    )
    assert _store_bytes() == before, "a wrong id wrote to a store"
    _unsaid(out)
    # The call the reply names settles it, and writes no fact.
    printed = out.split("settles the entry: ", 1)[1][:-1]
    assert printed == call
    settled = eval(printed, {"recall_contradict": _call})
    assert settled == f"Contradiction #{cid} confirmed — nothing written: the fact that stands now, {new}, already says it."
    assert _queue()[cid] == "confirmed"
    assert _current() == sorted([new, "spare1"])
    assert _with(QUEUED) == [new]


# Taken back: retracted or archived.

def _take_back(how):
    if how == "retracted":
        out = _save(node_id="old1", retract=True)
    else:
        out = _call(action="forget", old_node_id="old1")
    assert _status("old1") == [how, how], out


@pytest.mark.parametrize("how", ["retracted", "archived"])
def test_a_taken_back_fact_is_not_brought_back(root, how):
    _base()
    cid = _flag()
    _take_back(how)
    out = _refused(cid)
    assert out == (
        f"Nothing was changed. Contradiction #{cid} is NOT confirmed and stays pending: its old fact "
        f"'old1' was taken back ({how}). Dismiss #{cid} to close it; to keep the queued words as a fact "
        "of their own: recall_save(content=<queued words>)"
    )
    _unsaid(out)
    assert _status("old1") == [how, how]
    assert _current() == ["spare1"]
    listed = _list()
    assert f"Old: (old1 was taken back ({how}); not shown)" in listed and "north side" not in listed
    # Both ways the reply names: the queued words saved as a fact of their own, then the dismiss.
    assert _save(content=QUEUED, category="fact").startswith("Knowledge node saved: ")
    kept = _with(QUEUED)
    assert len(kept) == 1
    assert _dismiss(cid) == f"Contradiction #{cid} dismissed — no fact changed; its old fact 'old1' was taken back ({how})."
    assert _queue()[cid] == "dismissed"
    assert _current() == sorted(kept + ["spare1"]) and _status("old1") == [how, how]


@pytest.mark.parametrize("where", ["both", "file only"])
def test_neither_printer_of_the_queue_says_a_taken_back_fact(root, where):
    """list and the pending-review prompt ask both stores; a retract stopped after the file counts."""
    _base()
    cid = _flag()
    if where == "both":
        _take_back("retracted")
    else:
        knowledge.update_node("old1", {"status": "retracted"}, knowledge._knowledge_path())
        assert _index()["old1"]["status"] == "active"
    prompt = server.format_contradictions_for_session_start()
    for out in (_list(), prompt):
        assert "(old1 was taken back (retracted); not shown)" in out, out
        assert "north side" not in out
    assert f"#{cid}" in prompt


@pytest.mark.parametrize("spelling", ["spaced", "upper"])
def test_another_spelling_of_the_standing_id_settles_nothing(root, monkeypatch, spelling):
    """The id is compared as given, as the replace path compares it; only "" is no id."""
    _base()
    cid = _flag()
    # A drawn id can be all digits, and then upper() gives the same spelling back.
    with monkeypatch.context() as patched:
        patched.setattr(server.uuid, "uuid4", lambda: uuid.UUID("abcdef000000400080000000000000aa"))
        new = _correct("old1", QUEUED)
    assert new != new.upper()
    given = {"spaced": f" {new} ", "upper": new.upper()}[spelling]
    before = _store_bytes()
    out = _refused(cid, old_node_id=given)
    assert out.endswith(
        f"the fact that stands now, {new}, already says the queued words. A confirm without old_node_id "
        f"settles the entry: recall_contradict(action='resolve', contradiction_id={cid}, resolution='confirmed')."
    ), out
    assert _store_bytes() == before


@pytest.mark.parametrize("where", ["the old fact stands", "another fact stands"])
def test_an_empty_id_is_no_id(root, where):
    """A client may fill a left-out field with "": it does what a confirm without the id does."""
    _base()
    cid = _flag()
    own = _own(cid)
    if where == "the old fact stands":
        assert _confirm(cid, old_node_id="") == f"Contradiction #{cid} confirmed — old node superseded."
        assert _current() == sorted([own, "spare1"])
        return
    new = _correct("old1", NEW)
    out = _refused(cid, old_node_id="")
    assert out == _refused(cid)
    assert f"old_node_id='{new}'" in _printed(out)
    eval(_printed(out), {"recall_contradict": _call})
    assert _current() == sorted([own, "spare1"])


def _mcp(**kw):
    """The reply as the model reads it: through the registered MCP tool."""
    opened = []
    real = server.recall_contradict

    def _index_here():
        # On the tool's own thread: SQLite refuses a connection from another one.
        opened.append(_db())
        return SimpleNamespace(_db=opened[-1])

    @functools.wraps(real)
    def _closing(*a, **kw):
        try:
            return real(*a, **kw)
        finally:
            for db in opened:
                db.close()  # on that thread; Windows cannot remove an open database

    a, b = _quiet()
    with a, b, patch.object(server, "_get_index", side_effect=_index_here), \
            patch.object(server, "recall_contradict", _closing):
        mcp = server.ValidatingFastMCP("test-confirm-after-correction")
        server.register_tools(mcp)
        blocks, _structured = asyncio.run(mcp.call_tool("recall_contradict", kw))
    assert opened, "the tool did not reach the index"
    return blocks[0].text


def test_a_wrong_id_refusal_reaches_the_model_whole_and_its_call_settles(root):
    """The last reader is a person, through the model that reads the tool's reply."""
    _base()
    cid = _flag()
    new = _correct("old1", QUEUED)
    before = _store_bytes()
    out = _mcp(action="resolve", contradiction_id=cid, resolution="confirmed", old_node_id="old1")
    call = f"recall_contradict(action='resolve', contradiction_id={cid}, resolution='confirmed')"
    assert out.startswith(f"Nothing was changed. Contradiction #{cid} is NOT confirmed and stays pending: "), out
    assert f"A confirm without old_node_id settles the entry: {call}." in out
    assert _store_bytes() == before and _queue()[cid] == "pending"
    _unsaid(out)
    kw = eval(call.replace("recall_contradict", "dict"))
    settled = _mcp(**kw)
    assert settled.startswith(f"Contradiction #{cid} confirmed — nothing written: the fact that stands now, {new}"), settled
    assert _queue()[cid] == "confirmed"
    assert _current() == sorted([new, "spare1"])


def test_the_pending_review_prompt_closes_its_database_when_a_read_raises(root):
    _base()
    _flag()
    _take_back("retracted")
    opened = []
    real = RecallDB.open_readonly

    def _open(*a, **kw):
        opened.append(real(*a, **kw))  # held here, so only an explicit close closes it
        return opened[-1]

    with patch.object(RecallDB, "open_readonly", side_effect=_open), \
            patch.object(server, "_queued_old_gone", side_effect=RuntimeError("read failed")):
        assert server.format_contradictions_for_session_start() == ""
    assert len(opened) == 1
    with pytest.raises(Exception, match="closed"):
        opened[0]._conn.execute("SELECT 1")


def test_a_line_that_ends_taken_back_has_no_fact_standing(root):
    _base()
    cid = _flag()
    new = _correct("old1", NEW)
    _save(node_id=new, retract=True)
    out = _refused(cid)
    assert "'old1' was replaced, and no fact stands in its place." in out
    assert "recall_save(content=<queued words>)" in out
    _unsaid(out, "south side")
    assert _current() == ["spare1"]


def test_a_fact_replaced_then_retracted_names_what_stands(root):
    """The reading a correction uses: a retracted fact with a line walks it."""
    _base()
    cid = _flag()
    new = _correct("old1", NEW)
    knowledge.update_node("old1", {"status": "retracted"}, knowledge._knowledge_path())
    out = _refused(cid)
    assert f"the fact that stands now is {new}" in out
    _unsaid(out)


def test_an_old_fact_in_no_store_says_so_without_words(root):
    _base()
    cid = _flag()
    with open(knowledge._knowledge_path(), "rb") as f:
        kept = [line for line in f.read().splitlines(keepends=True) if b'"old1"' not in line]
    with open(knowledge._knowledge_path(), "wb") as f:
        f.write(b"".join(kept))
    db = _db()
    try:
        db._conn.execute("DELETE FROM knowledge WHERE id = 'old1'")
        db._conn.commit()
    finally:
        db.close()
    out = _refused(cid)
    assert "'old1' is in neither knowledge.jsonl nor the index. Dismiss it to close it." in out
    _unsaid(out)
    assert _current() == ["spare1"]
    out = _dismiss(cid)
    assert out == (
        f"Contradiction #{cid} dismissed — no fact changed; its old fact 'old1' is in neither "
        "knowledge.jsonl nor the index."
    )
    assert _queue()[cid] == "dismissed" and _current() == ["spare1"]


# Contested.

def _contested():
    """old1 contested with new1 in a pending pair; returns the pair's entry id."""
    _save(content=NEW, category="fact", node_id="new1")
    for node_id in ("old1", "new1"):
        knowledge.update_node(node_id, {"status": "contested"}, knowledge._knowledge_path())
        db = _db()
        try:
            db.upsert_knowledge_node({**db.get_knowledge_node(node_id), "status": "contested"})
            pair = db.add_pending_contradiction(
                "old1", NEW, category="fact", reason="judge flagged a conflict",
                detected_by="consolidation", new_node_id="new1",
            ) if node_id == "new1" else None
        finally:
            db.close()
    return pair


def test_a_contested_fact_names_the_pair_and_the_call_that_settles_it(root):
    _base()
    cid = _flag()
    pair = _contested()
    out = _refused(cid)
    assert f"its old fact 'old1' is contested with new1: \"{NEW}\". Settle the pair" in out
    assert f"contradiction_id={pair}, resolution='existing_wins'" in out
    _unsaid(out)
    assert _status("old1") == ["contested", "contested"]
    # The pair settled as printed, the old fact stands and the entry confirms.
    settled = eval(_printed(out), {"recall_contradict": _call})
    assert settled.startswith(f"Contradiction #{pair} resolved: existing node wins"), settled
    assert _status("old1") == ["active", "active"]
    own = _own(cid)
    assert _confirm(cid) == f"Contradiction #{cid} confirmed — old node superseded."
    assert own in _current() and "old1" not in _current()


# Two entries against one fact.

@pytest.mark.parametrize("order", [(0, 1), (1, 0)])
def test_two_entries_one_confirmed_the_other_names_its_fact(root, order):
    _base()
    cids = [_flag(QUEUED), _flag(SECOND)]
    first, second = cids[order[0]], cids[order[1]]
    assert _confirm(first) == f"Contradiction #{first} confirmed — old node superseded."
    own = _own(first)
    out = _refused(second)
    assert f"the fact that stands now is {own}" in out and f"old_node_id='{own}'" in out
    if second == cids[0]:
        assert "behind the shed" in out  # the fact that stands may be quoted
        assert "garage door" not in out and "north side" not in out
    else:
        assert "garage door" in out
        assert "behind the shed" not in out and "north side" not in out
    _run_printed(out)
    assert _current() == sorted([_own(second), "spare1"])
    assert _queue() == {first: "confirmed", second: "confirmed"}


# Dismiss: true in every state, and nothing written.

@pytest.mark.parametrize("state", ["corrected", "retracted", "archived", "line taken back", "contested"])
def test_dismiss_says_what_became_of_the_old_fact(root, state):
    _base()
    cid = _flag()
    if state == "contested":
        _contested()
        said = "is contested"
    elif state == "corrected":
        new = _correct("old1", NEW)
        said = f"was replaced meanwhile, and the fact that stands now is {new}"
    elif state == "line taken back":
        new = _correct("old1", NEW)
        _save(node_id=new, retract=True)
        said = "was replaced, and no fact stands in its place"
    else:
        _take_back(state)
        said = f"was taken back ({state})"
    current = _current()
    before = _facts()
    out = _dismiss(cid)
    assert out == f"Contradiction #{cid} dismissed — no fact changed; its old fact 'old1' {said}."
    _unsaid(out, "south side")
    assert _facts() == before and _queue()[cid] == "dismissed"
    assert _current() == current


def test_dismiss_while_the_old_fact_stands_as_before(root):
    _base()
    cid = _flag()
    assert _dismiss(cid) == f"Contradiction #{cid} dismissed — old node retained."
    assert _status("old1") == ["active", "active"]


# A stop between two writes, then the same call again.

class _Stop(BaseException):
    """A stop between two writes, as by Ctrl-C."""


def _stopped(cid, stop_after, **kw):
    """Confirm, stopping after write *stop_after*. 1: the entry's fact in the file.
    2: and in the index. 3: the end marked in the file. 4: and in the index.
    The queue entry is written last."""
    writes = []

    def noted(real):
        def run(*args, **kwargs):
            out = real(*args, **kwargs)
            writes.append(1)
            if len(writes) == stop_after:
                raise _Stop
            return out
        return run

    with patch.object(knowledge, "append_node", noted(knowledge.append_node)), \
            patch.object(RecallDB, "upsert_knowledge_node", noted(RecallDB.upsert_knowledge_node)):
        with pytest.raises(_Stop):
            _confirm(cid, **kw)
    assert _queue()[cid] == "pending"


def _finish_reply(cid, end, said):
    return (
        f"Nothing was changed. Contradiction #{cid} is NOT confirmed and stays pending: its old fact "
        f"'old1' was replaced meanwhile, and the fact that stands now is {end}: \"{said}\". A confirm "
        f"stopped after it wrote the queued words, before it marked the fact they replace. To finish "
        f"it, putting the queued words in place of {end}: recall_contradict(action='resolve', "
        f"contradiction_id={cid}, resolution='confirmed', old_node_id='{end}')."
    )


@pytest.mark.parametrize("stop_after", [1, 2, 3, 4])
def test_a_stop_between_two_writes_then_the_same_call_finishes(root, stop_after):
    _base()
    cid = _flag()
    new = _correct("old1", NEW)
    _stopped(cid, stop_after, old_node_id=new)
    own = _own(cid)
    out = _confirm(cid, old_node_id=new)
    assert out == f"Contradiction #{cid} confirmed — {new}, the fact that stood in its old fact's place, superseded."
    assert _current() == sorted([own, "spare1"])
    assert _after(new) == [own, own] and _after("old1") == [new, new]
    with open(knowledge._knowledge_path(), encoding="utf-8") as f:
        assert sum(QUEUED in line for line in f.read().splitlines()) == 1
    assert _queue()[cid] == "confirmed"


@pytest.mark.parametrize("stop_after", [1, 2, 3, 4])
def test_a_stopped_confirm_finishes_without_the_id_or_prints_the_call_that_does(root, stop_after):
    """Before the fact that stood is marked (1, 2) a confirm without the id writes
    nothing and prints the call with it; no dismiss is offered, since a dismiss is
    refused once the queued words are written. After it is marked (3, 4) it finishes."""
    _base()
    cid = _flag()
    new = _correct("old1", NEW)
    _stopped(cid, stop_after, old_node_id=new)
    own = _own(cid)
    if stop_after <= 2:
        # The dismiss reply sends the person to a confirm; that one prints the call.
        assert _dismiss(cid) == (
            f"Contradiction #{cid} was not dismissed: its change is already written. Confirm it again "
            "to finish, then use correct or retract to undo it. Nothing changed."
        )
        out = _refused(cid)
        assert out == _finish_reply(cid, new, NEW)
        assert "dismiss" not in out.lower()
        _unsaid(out)
        done = eval(_printed(out), {"recall_contradict": _call})
    else:
        out = _refused(cid, old_node_id="spare1")
        assert f"is replaced by this entry's own fact, by a confirm that stopped (after {new})" in out
        done = _confirm(cid)
    assert done == f"Contradiction #{cid} confirmed — {new}, the fact that stood in its old fact's place, superseded."
    assert _current() == sorted([own, "spare1"])
    assert _with(QUEUED) == [own]
    assert _after(new) == [own, own] and _after("old1") == [new, new]
    assert _queue()[cid] == "confirmed"
    found = _search("blue bin goes out lane garage door south north")
    assert "garage door" in found and "south side" not in found and "north side" not in found, found


@pytest.mark.parametrize("stop_after", [1, 2])
@pytest.mark.parametrize("named", ["none", "the older end"])
def test_a_stopped_confirm_then_the_fact_that_stood_corrected_again(root, stop_after, named):
    """The stop left the queued words written; then the fact that stood is corrected
    again. Nothing finishes by itself: the reply names the fact that stands now and
    the call that replaces it, with or without the older id."""
    _base()
    cid = _flag()
    new = _correct("old1", NEW)
    _stopped(cid, stop_after, old_node_id=new)
    own = _own(cid)
    newer = _correct(new, NEWER)
    out = _refused(cid, **({"old_node_id": new} if named == "the older end" else {}))
    reply = _finish_reply(cid, newer, NEWER)
    if named == "the older end":
        reply = reply.replace(
            "pending: ", f"pending: old_node_id '{new}' is not the fact that stands in the line of 'old1' ('{newer}'). ", 1
        )
    assert out == reply
    assert "dismiss" not in out.lower()
    _unsaid(out, "south side")
    done = eval(_printed(out), {"recall_contradict": _call})
    assert done == f"Contradiction #{cid} confirmed — {newer}, the fact that stood in its old fact's place, superseded."
    assert _current() == sorted([own, "spare1"])
    assert _after(newer) == [own, own] and _after(new) == [newer, newer] and _after("old1") == [new, new]
    found = _search("blue bin goes out lane garage door corner south north")
    assert "garage door" in found and "corner" not in found and "south side" not in found, found


def test_a_stopped_confirm_reply_reaches_the_model_whole_and_its_call_finishes(root):
    """The last reader is a person, through the model that reads the tool's reply."""
    _base()
    cid = _flag()
    new = _correct("old1", NEW)
    _stopped(cid, 2, old_node_id=new)
    own = _own(cid)
    before = _store_bytes()
    out = _mcp(action="resolve", contradiction_id=cid, resolution="confirmed")
    assert out == _finish_reply(cid, new, NEW)
    assert _store_bytes() == before and _queue()[cid] == "pending"
    done = _mcp(**eval(_printed(out).replace("recall_contradict", "dict")))
    assert done == f"Contradiction #{cid} confirmed — {new}, the fact that stood in its old fact's place, superseded."
    assert _current() == sorted([own, "spare1"])


# The table: every state of the old fact, x the entry's own fact, x old_node_id.
# A confirm, then exactly the call each reply names, at most three calls. It
# ends settled, or at a call on another entry that only the person can decide;
# two replies never send to each other.

OTHER = "The blue bin goes out next to the gate"
OLD_STATES = [
    "active", "written", "retracted", "archived", "contested", "contested, retracted",
    "contested, archived", "replaced", "end contested", "no fact",
]
OWN_STATES = ["absent", "file only", "both", "retracted", "archived", "corrected", "contested"]
IDS = ["none", "empty", "right", "wrong"]
# Cells the tools cannot reach. "missing" (no store holds the old fact) is not a
# state any tool makes; a row below makes it by hand.
UNREACHED = {
    ("written", "absent"): "the old fact is on the entry's line only after a confirm wrote the entry's fact",
    ("written", "file only"): "a confirm marks the old fact only after the entry's fact is in both stores",
}


def _contest_pair(node_id, other, words):
    """*node_id* contested with a new fact *other* in a pending pair; returns the pair's entry id."""
    _save(content=words, category="fact", node_id=other)
    for each in (node_id, other):
        knowledge.update_node(each, {"status": "contested"}, knowledge._knowledge_path())
        db = _db()
        try:
            db.upsert_knowledge_node({**db.get_knowledge_node(each), "status": "contested"})
        finally:
            db.close()
    db = _db()
    try:
        return db.add_pending_contradiction(
            node_id, words, category="fact", reason="judge flagged a conflict",
            detected_by="consolidation", new_node_id=other,
        )
    finally:
        db.close()


def _cell(old, own):
    """The cell's store: a confirm stopped (unless *own* is "absent"), then the old
    fact changed, then the entry's own fact. Returns (cid, own id, right id, taken back)."""
    _base()
    cid = _flag()
    own_id = _own(cid)
    if own != "absent":
        _stopped(cid, 3 if old == "written" else 1 if own == "file only" else 2)
    right, taken = "old1", []
    if old in ("retracted", "archived"):
        _take_back(old)
        taken.append("old1")
    elif old.startswith("contested"):
        _contest_pair("old1", "new1", NEW)
        if "," in old:
            _take_back(old.split(", ")[1])
            taken.append("old1")
    elif old in ("replaced", "end contested", "no fact"):
        right = _correct("old1", NEW)
        if old == "end contested":
            _contest_pair(right, "newer1", NEWER)
        elif old == "no fact":
            _save(node_id=right, retract=True)
            taken.append(right)
    if own == "retracted":
        _save(node_id=own_id, retract=True)
        taken.append(own_id)
    elif own == "archived":
        _call(action="forget", old_node_id=own_id)
        taken.append(own_id)
    elif own == "corrected":
        _correct(own_id, OTHER)
    elif own == "contested":
        _contest_pair(own_id, "other1", OTHER)
    return cid, own_id, right, taken


def _next_call(out, cid):
    """The one call a reply sends the person to, as keyword arguments; None when it names none."""
    calls = re.findall(r"recall_contradict\([^)]*\)", out)
    if calls:
        assert len(calls) == 1, out
        return eval(calls[0].replace("recall_contradict", "dict"))
    if re.search(rf"[Dd]ismiss (#{cid}|it)\b", out):
        return dict(action="resolve", contradiction_id=cid, resolution="dismissed")
    if "onfirm it again" in out or "confirm without old_node_id" in out:
        return dict(action="resolve", contradiction_id=cid, resolution="confirmed")
    return None


def _walk(cid, call):
    """Make *call*, then exactly the call each reply names, at most three calls: (how it ended, last reply)."""
    trail = [(call, (_facts(), _queue()))]
    for _ in range(3):
        out = _call(**call)
        _unsaid(out)
        if _queue()[cid] != "pending":
            return "settled", out
        call = _next_call(out, cid)
        assert call is not None, f"the reply names no way out: {out}"
        if call["contradiction_id"] != cid:
            return "the person decides", out
        # A reply that names a call already made, with nothing changed since.
        stores = (_facts(), _queue())
        if (call, stores) in trail:
            pytest.fail(f"two replies send to each other, nothing changed between: {[c for c, _ in trail]} then {call}")
        trail.append((call, stores))
    pytest.fail(f"not settled in three calls: {[c for c, _ in trail]}")


@pytest.mark.parametrize("named", IDS)
@pytest.mark.parametrize(
    "old,own", [(o, w) for o in OLD_STATES for w in OWN_STATES if (o, w) not in UNREACHED]
)
def test_every_state_ends_settled_or_at_the_person(root, old, own, named):
    cid, own_id, right, taken = _cell(old, own)
    given = {"none": {}, "empty": {"old_node_id": ""}, "right": {"old_node_id": right},
             "wrong": {"old_node_id": "spare1"}}[named]
    first = dict(action="resolve", contradiction_id=cid, resolution="confirmed", **given)
    ended, out = _walk(cid, first)
    if ended == "the person decides":
        # The pair settled as printed, then the same confirm again.
        assert "contested" in out, out
        _call(**_next_call(out, cid))
        ended, out = _walk(cid, first)
        assert ended == "settled", out
    current = _current()  # the file and the index agree
    assert not set(taken) & set(current), out
    assert len(_with(QUEUED)) <= 1
    in_file = _file()
    line = [i for i in current if i == "old1" or in_file[i].get("lineage_id") == "old1"]
    assert len(line) <= 1, (line, out)  # one current fact on the old fact's line
    if own in ("retracted", "archived") and old == "active":
        assert "old1" in current, out  # the entry keeps the old fact


def _settled_reply(cid, own, said):
    return (
        f"Contradiction #{cid} confirmed — its fact {own} was already written by a confirm that "
        f"stopped, and nothing stood for it to replace: its old fact 'old1' {said}. The entry is settled."
    )


@pytest.mark.parametrize("stop_after", [1, 2])
@pytest.mark.parametrize("how", ["retracted", "archived"])
@pytest.mark.parametrize("corrected", [False, True])
def test_a_stopped_confirm_then_its_fact_to_replace_taken_back_settles(root, stop_after, how, corrected):
    """A confirm stops after it wrote the queued words; then the fact it was to
    replace is taken back. The dismiss is refused, since the words are written;
    the same confirm then settles the entry, and the index gets the fact too."""
    _base()
    cid = _flag()
    to_replace = _correct("old1", NEW) if corrected else "old1"
    _stopped(cid, stop_after, **({"old_node_id": to_replace} if corrected else {}))
    own = _own(cid)
    if how == "retracted":
        _save(node_id=to_replace, retract=True)
    else:
        _call(action="forget", old_node_id=to_replace)
    assert _dismiss(cid).startswith(f"Contradiction #{cid} was not dismissed: its change is already written.")
    out = _confirm(cid)
    said = "was replaced, and no fact stands in its place" if corrected else f"was taken back ({how})"
    assert out == _settled_reply(cid, own, said)
    _unsaid(out, "south side")
    assert _queue()[cid] == "confirmed"
    assert _current() == sorted([own, "spare1"])  # in the file and the index
    assert _status(to_replace) == [how, how]
    with open(knowledge._knowledge_path(), encoding="utf-8") as f:
        assert sum(QUEUED in line for line in f.read().splitlines()) == 1


@pytest.mark.parametrize("old", ["retracted", "archived", "no fact"])
def test_a_wrong_id_after_a_stop_names_the_confirm_without_it(root, old):
    cid, own, right, _ = _cell(old, "both")
    said = {"no fact": "was replaced, and no fact stands in its place"}.get(old, f"was taken back ({old})")
    out = _refused(cid, old_node_id="spare1")
    assert out.endswith(
        f"its old fact 'old1' {said}, and a confirm that stopped already wrote the queued words; "
        "confirm without old_node_id to finish."
    ), out
    assert "dismiss" not in out.lower()
    assert _confirm(cid) == _settled_reply(cid, own, said)


@pytest.mark.parametrize("how", ["retracted", "archived"])
def test_a_stopped_confirm_whose_fact_was_taken_back_keeps_the_old_fact(root, how):
    cid, own, _, _ = _cell("active", how)
    before = _facts()
    assert _confirm(cid) == (
        f"Contradiction #{cid} was not confirmed: its new fact was {how} after a confirm stopped. "
        "Dismiss it to keep the old fact. Nothing changed."
    )
    assert _facts() == before
    assert _dismiss(cid) == f"Contradiction #{cid} dismissed — old node retained."
    assert _current() == ["old1", "spare1"] and _status(own) == [how, how]


@pytest.mark.parametrize("stop_after", [1, 2])
@pytest.mark.parametrize("old", ["contested", "end contested"])
@pytest.mark.parametrize("resolution", ["existing_wins", "candidate_wins", "false_positive"])
def test_a_stopped_confirm_after_the_pair_is_settled(root, stop_after, old, resolution):
    _base()
    cid = _flag()
    _stopped(cid, stop_after)
    own = _own(cid)
    if old == "contested":
        pair = _contest_pair("old1", "new1", NEW)
    else:
        pair = _contest_pair(_correct("old1", NEW), "newer1", NEWER)
    out = _refused(cid)
    assert f"Settle the pair in the review queue first" in out and f"contradiction_id={pair}," in out
    settled = _call(action="resolve", contradiction_id=pair, resolution=resolution)
    assert settled.startswith(f"Contradiction #{pair} resolved"), settled
    ended, out = _walk(cid, dict(action="resolve", contradiction_id=cid, resolution="confirmed"))
    assert ended == "settled" and _queue()[cid] == "confirmed", out
    assert own in _current()  # in the file and the index


def test_a_stopped_confirm_then_the_old_fact_in_no_store_settles(root):
    """No tool takes a fact out of both stores; made by hand, as after a lost file."""
    _base()
    cid = _flag()
    _stopped(cid, 1)
    own = _own(cid)
    with open(knowledge._knowledge_path(), "rb") as f:
        # By id: the entry's own fact carries old1 as its lineage.
        kept = [line for line in f.read().splitlines(keepends=True) if json.loads(line)["id"] != "old1"]
    with open(knowledge._knowledge_path(), "wb") as f:
        f.write(b"".join(kept))
    db = _db()
    try:
        db._conn.execute("DELETE FROM knowledge WHERE id = 'old1'")
        db._conn.commit()
    finally:
        db.close()
    said = "is in neither knowledge.jsonl nor the index"
    out = _refused(cid, old_node_id="spare1")
    assert out.endswith(f"confirm without old_node_id to finish."), out
    assert _confirm(cid) == _settled_reply(cid, own, said)
    assert _current() == sorted([own, "spare1"])


def test_a_settled_reply_reaches_the_model_whole(root):
    """The last reader is a person, through the model that reads the tool's reply."""
    cid, own, _, _ = _cell("archived", "file only")
    out = _mcp(action="resolve", contradiction_id=cid, resolution="confirmed")
    assert out == _settled_reply(cid, own, "was taken back (archived)")
    assert _queue()[cid] == "confirmed" and _current() == sorted([own, "spare1"])


# A store that already has two current facts from a confirm before this change.

def test_a_store_with_two_current_facts_is_settled_by_correct_with_a_successor(root):
    _base()
    cid = _flag()
    new = _correct("old1", NEW)
    own = _own(cid)
    # What the confirm wrote before: the entry's fact, and the old fact repointed to it.
    _save(content=QUEUED, category="fact", node_id=own)
    for node_id in ("old1",):
        knowledge.update_node(node_id, {"superseded_by": own}, knowledge._knowledge_path())
        db = _db()
        try:
            db.upsert_knowledge_node({**db.get_knowledge_node(node_id), "superseded_by": own})
            db.resolve_contradiction(cid, "confirmed")
        finally:
            db.close()
    assert _current() == sorted([new, own, "spare1"])
    out = _call(action="correct", old_node_id=new, successor_node_id=own)
    assert out == f"Corrected: '{new}' superseded by existing node '{own}'."
    assert _current() == sorted([own, "spare1"])


# Real defaults: the seen case as a session calls the tool, nothing set, nothing stubbed.

DEFAULTS = """
import re
from synapt.recall import server
from synapt.recall.core import project_data_dir
print("STORE", project_data_dir())
print(server.recall_save(content="The blue bin goes out on the north side of the lane", category="fact", node_id="old1"))
flag = server.recall_contradict(action="flag", claim="The blue bin goes out by the garage door", old_node_id="old1")
cid = int(re.search(r"contradiction_id=(\\d+)", flag).group(1))
print(server.recall_contradict(action="correct", old_node_id="old1", new_content="The blue bin goes out on the south side of the lane"))
out = server.recall_contradict(action="resolve", contradiction_id=cid, resolution="confirmed")
print("CONFIRM", out)
print("SEARCH1", server.recall_search("blue bin goes out lane garage door south north"))
call = out.split("To put the queued words in its place: ", 1)[1].split(". To keep ", 1)[0]
print("CALL", eval(call, {"recall_contradict": server.recall_contradict}))
print("SEARCH2", server.recall_search("blue bin goes out lane garage door south north"))
"""


def test_real_defaults_confirm_after_a_correction_leaves_one_current_fact(tmp_path):
    work = tmp_path / "proj"
    home = tmp_path / "home"
    work.mkdir()
    home.mkdir()
    env = {
        "PATH": os.environ.get("PATH", ""),
        "HOME": str(home),
        "USERPROFILE": str(home),
        "HF_HUB_OFFLINE": "1",
        "PYTHONIOENCODING": "utf-8",
        "PYTHONPATH": os.pathsep.join(sys.path),
    }
    if "SYSTEMROOT" in os.environ:
        env["SYSTEMROOT"] = os.environ["SYSTEMROOT"]
    done = subprocess.run(
        [sys.executable, "-c", DEFAULTS], capture_output=True, text=True, encoding="utf-8",
        timeout=300, env=env, cwd=work,
    )
    assert done.returncode == 0, done.stderr[-800:]
    out = done.stdout
    store = out.split("STORE ", 1)[1].splitlines()[0]
    assert store.startswith(str(work)), out
    confirm = out.split("CONFIRM ", 1)[1].split("SEARCH1", 1)[0]
    assert "is NOT confirmed and stays pending" in confirm and "garage door" not in confirm, confirm
    first = out.split("SEARCH1", 1)[1].split("CALL", 1)[0]
    assert "south side" in first and "garage door" not in first, first
    assert "the fact that stood in its old fact's place, superseded." in out.split("CALL ", 1)[1]
    second = out.split("SEARCH2", 1)[1]
    assert "garage door" in second and "south side" not in second and "north side" not in second, second

"""consolidate leaves alone what a person put down.

A fact a person retracted, forgot, corrected or turned down in a review is not written
active again because the notes say its words once more. The tool's own marks (the
contradict consolidate makes when it has no index, the containment mark of older code)
may come back: a decision-log line names the record such a mark wrote. Every row drives
the real consolidate command with the parser's defaults and a stand-in for the model
only, and checks that the line it prints holds the fact's id and none of its words.
"""

import json
import os
import re
from datetime import datetime, timedelta, timezone

import pytest

from synapt.recall import cli, consolidate, knowledge, server
from synapt.recall.core import project_index_dir
from synapt.recall.journal import _journal_path
from synapt.recall.sharding import live_store_path
from synapt.recall.storage import RecallDB

F = "deploy to staging in web-api v2.1"
G = "never deploy to staging in web-api v2.1"
Y = "deploy to production in web-api v2.1"
Y2 = "deploy to canary in web-api v2.1"
Q = "don't run \"make deploy\" from C:\\ci\\web-api on fridays"
# Turned away by the content filters at a create: no name, path or version in it.
V = "always check twice before you deploy anything on fridays"
OTHERS = [
    "the docs site builds from docs/ with mkdocs 1.6",
    "the api gateway in infra/gw uses envoy 1.29",
    "release notes for web-api live in CHANGES.md since v2.0",
    "the lint job in ci/lint.yml runs ruff 0.4.4",
    "the worker queue in svc/worker uses redis 7.2",
]
# Any of these in what a run says is words of a fact, not an id or a state.
WORDS = ("staging", "production", "canary", "make deploy", "fridays", "check twice")
FAR = "2999-01-01T00:00:00+00:00"  # a clock far ahead


@pytest.fixture(params=["root set", "nothing set"])
def project(request, tmp_path, monkeypatch):
    home = tmp_path / "h"
    work = tmp_path / "w" / "proj"
    home.mkdir()
    work.mkdir(parents=True)
    for name in ("HOME", "USERPROFILE"):
        monkeypatch.setenv(name, str(home))
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(home / "cfg"))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    for name in ("HF_TOKEN", "GRIPSPACE_ROOT", "SYNAPT_RECALL_ROOT", "SYNAPT_USE_EXTRACT",
                 "SYNAPT_DISABLE_ENTITY_COLLECTION", "SYNAPT_CONSOLIDATION_MODEL"):
        monkeypatch.delenv(name, raising=False)
    if request.param == "root set":
        monkeypatch.setenv("SYNAPT_RECALL_ROOT", str(work))
    monkeypatch.chdir(work)
    monkeypatch.setattr(server, "_cached_index", None)
    monkeypatch.setattr(server, "_cached_dir", None)
    monkeypatch.setattr(server, "get_embedding_provider", lambda *a, **k: None)
    # The stand-in for the model: the main pass and the collection pass answer what a row sets.
    monkeypatch.setattr(consolidate, "_get_consolidation_client", lambda *a, **k: MODEL[0])
    monkeypatch.setattr("synapt.recall._model_router.get_client", lambda *a, **k: COLLECT[0])
    MODEL[0], COLLECT[0] = Says([]), Says([])
    print("project_index_dir:", project_index_dir(None))
    assert str(project_index_dir(None)).startswith(str(work))
    yield work
    cached = server._cached_index
    if cached is not None and getattr(cached, "_db", None) is not None:
        cached._db.close()  # Windows cannot remove an open database


class Says:
    """A model that answers each call with *nodes*."""

    def __init__(self, nodes):
        self.nodes = nodes

    def chat(self, messages, **_):
        return json.dumps({"nodes": self.nodes})


MODEL, COLLECT = [None], [None]


def create(words):
    return {"action": "create", "content": words, "category": "convention", "confidence": 0.7}


def contradict(fid, words):
    return {"action": "contradict", "existing_id": fid, "content": words, "category": "convention",
            "contradiction_note": "not that one"}


def kn():
    return knowledge._knowledge_path()


def log():
    return consolidate._dedup_decisions_path()


def save(words):
    server._invalidate_cache()
    reply = server.recall_save(content=words, category="convention")
    return re.search(r"saved: ([0-9a-f]{12})", reply).group(1)


def tool(**kw):
    server._invalidate_cache()
    return server.recall_save(**kw)


def contra(**kw):
    server._invalidate_cache()
    return server.recall_contradict(**kw)


def tool_contradicts(fid, words):
    """The tool's own mark: consolidate's contradict with no index, then its sync, as a run ends."""
    consolidate._apply_consolidation_result(
        {"nodes": [contradict(fid, words)]}, knowledge.read_nodes(kn(), status="active"), [], kn(),
        decision_log_path=log(), db=None,
    )
    consolidate._sync_knowledge_to_db(None, kn())


def say(words):
    """Three notes of one session focus whose decision is *words*."""
    path = _journal_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    t0 = datetime.now(timezone.utc)
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        for i in range(3):
            f.write(json.dumps({
                "timestamp": (t0 - timedelta(milliseconds=3 - i)).isoformat(), "session_id": "s%d" % i,
                "branch": "main", "focus": "deploy rules for web-api", "done": ["talked about deploys"],
                "decisions": [words], "next_steps": [], "files_modified": [], "git_log": [], "auto": False,
                "enriched": True,
            }) + "\n")


def run_again(words, capsys, caplog):
    """The notes say *words*; the real command runs with the parser's defaults. Returns all it said."""
    say(words)
    MODEL[0] = Says([create(words)])
    caplog.set_level("INFO")
    caplog.clear()
    args = cli.make_parser().parse_args(["consolidate"])
    cli.cmd_consolidate(args)
    out, err = capsys.readouterr()
    return out + err + caplog.text


def state(fid):
    """(status in the file, status in the index)."""
    node = {n.id: n for n in knowledge.read_nodes(kn())}[fid]
    db = RecallDB(live_store_path(project_index_dir(None)))
    try:
        row = db.get_knowledge_node(fid)
    finally:
        db.close()
    return node.status, row and row["status"]


def no_words(said):
    assert not [w for w in WORDS if w in said], said


def log_lines():
    with open(log(), encoding="utf-8", newline="") as f:
        return [json.loads(x) for x in f.read().split("\n") if x]


def write_log(lines):
    with open(log(), "w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(x) + "\n" for x in lines)


def restore_call(said, words):
    """The call the line names, the person's words put in where it says <the fact>."""
    call = re.search(r"To bring it back: (recall_save\(.*?=true\))", said).group(1)
    return call.replace("content=<the fact>", "content=" + json.dumps(words))


def do_call(call):
    server._invalidate_cache()
    return eval(call, {"recall_save": server.recall_save, "true": True})  # the printed call, as a person sends it


# --- a person put it down -------------------------------------------------------------------


def test_a_retracted_fact_said_again_stays_retracted(project, capsys, caplog):
    qid = save(Q)
    tool(node_id=qid, retract=True)
    said = run_again(Q, capsys, caplog)
    assert state(qid) == ("retracted", "retracted")
    assert f"Left alone, retracted: {qid}." in said
    no_words(said)
    assert log_lines()[-1]["action"] == "left-alone"
    no_words(json.dumps(log_lines()[-1]))
    assert "re-activated" in do_call(restore_call(said, Q))
    assert state(qid) == ("active", "active")


def test_a_corroborate_of_an_id_nobody_holds_does_not_bring_a_retracted_fact_back(project, capsys, caplog):
    qid = save(Q)
    tool(node_id=qid, retract=True)
    say(Q)
    MODEL[0] = Says([{"action": "corroborate", "existing_id": "0" * 12, "content": Q, "category": "convention"}])
    caplog.set_level("INFO")
    cli.cmd_consolidate(cli.make_parser().parse_args(["consolidate"]))
    out, err = capsys.readouterr()
    said = out + err + caplog.text
    assert state(qid) == ("retracted", "retracted")
    assert f"Left alone, retracted: {qid}." in said
    no_words(said)


# --- the old notes that gave the fact are read again ------------------------------------------


class Reader:
    """A model that says Q only when its words stand in the prompt; it fails while *down*."""

    def __init__(self, down=False):
        self.down = down
        self.saw = 0

    def chat(self, messages, **_):
        if self.down:
            raise ConnectionError("no backend")
        text = json.dumps([getattr(m, "content", "") for m in messages])
        hit = "fridays" in text and "make deploy" in text
        self.saw += hit
        return json.dumps({"nodes": [create(Q)] if hit else []})


def run_with(reader, *argv):
    MODEL[0] = reader
    cli.cmd_consolidate(cli.make_parser().parse_args(["consolidate", *argv]))


def later_note(words):
    """One note of the same focus, on something else."""
    with open(_journal_path(), "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps({
            "timestamp": datetime.now(timezone.utc).isoformat(), "session_id": "s9", "branch": "main",
            "focus": "deploy rules for web-api", "done": ["talked about deploys"], "decisions": [words],
            "next_steps": [], "files_modified": [], "git_log": [], "auto": False, "enriched": True,
        }) + "\n")


def fact_from_notes_then_retracted():
    """Three notes give Q, a run writes it, the person retracts it; nobody says it again."""
    save(OTHERS[0])
    say(Q)
    run_with(Reader())
    qid = [n.id for n in knowledge.read_nodes(kn()) if n.content == Q][0]
    assert state(qid) == ("active", "active")
    tool(node_id=qid, retract=True)
    assert state(qid) == ("retracted", "retracted")
    return qid


def after_old_notes(qid, reader, capsys, caplog):
    out, err = capsys.readouterr()
    said = out + err + caplog.text
    assert reader.saw  # the model was given the old notes and said the fact from them
    assert state(qid) == ("retracted", "retracted")
    assert f"Left alone, retracted: {qid}." in said
    no_words(said)


@pytest.mark.parametrize("way", ["a later note on something else", "the cache file gone"])
def test_old_notes_read_again_by_force_do_not_bring_a_retracted_fact_back(project, capsys, caplog, way):
    qid = fact_from_notes_then_retracted()
    if way == "the cache file gone":
        (kn().parent / "consolidation_cache.jsonl").unlink()
    else:
        later_note(OTHERS[1])
    capsys.readouterr()
    caplog.set_level("INFO")
    caplog.clear()
    reader = Reader()
    run_with(reader, "--force")
    after_old_notes(qid, reader, capsys, caplog)


def test_a_failed_group_tried_again_after_a_retract_does_not_bring_the_fact_back(project, capsys, caplog):
    qid = save(Q)
    say(Q)
    with pytest.raises(SystemExit):  # every model call failed; the group is kept for the next run
        run_with(Reader(down=True))
    assert "the next run tries them again" in capsys.readouterr().err
    assert state(qid) == ("active", "active")
    tool(node_id=qid, retract=True)
    capsys.readouterr()
    caplog.set_level("INFO")
    caplog.clear()
    reader = Reader()
    run_with(reader)
    after_old_notes(qid, reader, capsys, caplog)


def test_a_forgotten_fact_said_again_stays_forgotten(project, capsys, caplog):
    fid = save(F)
    contra(action="forget", old_node_id=fid)
    said = run_again(F, capsys, caplog)
    assert state(fid) == ("archived", "archived")
    assert f"Left alone, forgotten: {fid}." in said
    no_words(said)
    assert "re-activated" in do_call(restore_call(said, F))
    assert state(fid) == ("active", "active")


def put_down_twice(how):
    """A fact a person corrected first and retracted or forgot later: it keeps the id of its successor."""
    fid = save(F)
    contra(action="correct", old_node_id=fid, new_content=Y2)
    if how == "retracted":
        tool(node_id=fid, retract=True)
    else:
        contra(action="forget", old_node_id=fid)
    status = {"retracted": "retracted", "forgotten": "archived"}[how]
    assert state(fid) == (status, status)
    assert {n.id: n for n in knowledge.read_nodes(kn())}[fid].superseded_by
    return fid, status


@pytest.mark.parametrize("how", ["retracted", "forgotten"])
def test_the_printed_call_brings_back_a_fact_corrected_first_and_put_down_later(project, capsys, caplog, how):
    fid, status = put_down_twice(how)
    said = run_again(F, capsys, caplog)
    assert state(fid) == (status, status)
    assert f"Left alone, {how}: {fid}." in said
    no_words(said)
    assert "re-activated" in do_call(restore_call(said, F))
    assert state(fid) == ("active", "active")


@pytest.mark.parametrize("flags", [{}, {"restore": True}, {"restore_retracted": True}])
@pytest.mark.parametrize("how", ["retracted", "forgotten"])
def test_the_save_tool_s_own_refusal_names_a_call_that_works(project, how, flags):
    fid, _ = put_down_twice(how)
    refused = tool(node_id=fid, content=F, **flags)
    call = re.search(r"recall_save\(.*?=true\)", refused).group(0)
    call = call.replace("<the fact>", json.dumps(F)).replace("<its category>", '"convention"')
    assert "re-activated" in do_call(call)
    assert state(fid) == ("active", "active")


def test_a_review_that_turned_a_fact_down_holds_after_the_winner_is_retracted(project, capsys, caplog):
    fid, gid = save(F), save(G)
    db = RecallDB(live_store_path(project_index_dir(None)))
    try:
        cid = db.add_pending_contradiction(old_node_id=fid, new_content=G, category="convention",
                                           detected_by="consolidation", new_node_id=gid)
    finally:
        db.close()
    assert "candidate wins" in contra(action="resolve", contradiction_id=cid, resolution="candidate_wins")
    tool(node_id=gid, retract=True)
    said = run_again(F, capsys, caplog)
    assert state(fid) == ("superseded", "superseded")
    assert f"Left alone, superseded, by whom is not recorded: {fid}." in said
    no_words(said)
    assert fid in {n.id for n, _ in knowledge.put_down_unrecorded()}
    assert fid not in {h.id for h, _, _ in knowledge.hidden_by_merge()}


def test_the_tool_s_contradict_then_a_person_s_correction(project, capsys, caplog):
    fid = save(F)
    tool_contradicts(fid, Y)
    assert "re-activated" in tool(node_id=fid, content=F, restore=True)
    contra(action="correct", old_node_id=fid, new_content=Y2)
    said = run_again(F, capsys, caplog)
    assert state(fid) == ("contradicted", "contradicted")
    assert f"Left alone, contradicted, by whom is not recorded: {fid}." in said
    no_words(said)


def test_a_clock_that_stepped_back_between_the_tool_s_mark_and_the_person_s_act(project, capsys, caplog):
    fid = save(F)
    tool_contradicts(fid, Y)
    # The tool's line was written while the clock was far ahead; the person acts after it stepped back.
    write_log([dict(x, timestamp=FAR) for x in log_lines()])
    tool(node_id=fid, content=F, restore=True)
    contra(action="correct", old_node_id=fid, new_content=Y2)
    said = run_again(F, capsys, caplog)
    assert state(fid) == ("contradicted", "contradicted")
    assert f"Left alone, contradicted, by whom is not recorded: {fid}." in said


def test_a_line_from_another_store_whose_revision_equals_this_one_s(project, capsys, caplog):
    fid = save(F)
    contra(action="correct", old_node_id=fid, new_content=Y2)
    mine = {n.id: n for n in knowledge.read_nodes(kn())}[fid]
    # What import --merge appends from a store where the tool marked the same words at the same revision.
    write_log(log_lines() if log().exists() else [])
    with open(log(), "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps({"timestamp": FAR, "action": "contradict", "candidate_content": "", "source": "llm",
                            "candidate_category": "convention", "session_ids": [], "existing_id": fid,
                            "existing_revision": mine.revision,
                            "existing_updated_at": "2026-01-02T03:04:05.000006+00:00"}) + "\n")
    said = run_again(F, capsys, caplog)
    assert state(fid) == ("contradicted", "contradicted")
    assert f"Left alone, contradicted, by whom is not recorded: {fid}." in said


def test_a_line_brought_in_by_import_merge_from_a_store_whose_clock_is_ahead(project, tmp_path, monkeypatch,
                                                                             capsys, caplog):
    from synapt.recall.archive import export_recall_archive, import_recall_archive

    here = project
    there = tmp_path / "w" / "other"
    there.mkdir()
    monkeypatch.chdir(there)
    if os.environ.get("SYNAPT_RECALL_ROOT"):
        monkeypatch.setenv("SYNAPT_RECALL_ROOT", str(there))
    monkeypatch.setattr(server, "_cached_index", None)
    fid = save(F)
    tool_contradicts(fid, Y)
    write_log([dict(x, timestamp=FAR) for x in log_lines()])
    archive = tmp_path / "other.tar.gz"
    export_recall_archive(there, archive)
    cached = server._cached_index
    if cached is not None and getattr(cached, "_db", None) is not None:
        cached._db.close()
    monkeypatch.chdir(here)
    if os.environ.get("SYNAPT_RECALL_ROOT"):
        monkeypatch.setenv("SYNAPT_RECALL_ROOT", str(here))
    monkeypatch.setattr(server, "_cached_index", None)
    assert save(F) == fid
    contra(action="correct", old_node_id=fid, new_content=Y2)
    import_recall_archive(here, archive, mode="merge")
    assert any(x.get("existing_id") == fid and x["action"] == "contradict" for x in log_lines())
    said = run_again(F, capsys, caplog)
    assert state(fid)[0] != "active"
    assert f"Left alone, contradicted, by whom is not recorded: {fid}." in said


# --- the tool put it down -------------------------------------------------------------------


def test_the_tool_s_contradict_with_its_line_may_come_back(project, capsys, caplog):
    fid = save(F)
    tool_contradicts(fid, Y)
    assert log_lines()[-1]["existing_id"] == fid
    said = run_again(F, capsys, caplog)
    assert state(fid) == ("active", "active")
    assert "Left alone" not in said


def test_the_containment_mark_of_older_code_may_come_back(project, capsys, caplog):
    # The fact, its mark and its log line exactly as public commit 8fb6515b wrote them (made once with that
    # code: F superseded by G through containment, then G retracted by a person).
    k = {"category": "convention", "source_turns": [], "source_offsets": [], "tags": [], "valid_until": None,
         "version": 1, "lineage_id": "", "source_unit_id": None, "contradiction_note": ""}
    f0 = dict(k, id="19549c33bcdc", content=F, confidence=0.8, source_sessions=[], valid_from=None,
              created_at="2026-12-26T10:47:34.545714+00:00")
    g0 = dict(k, id="47677d63206d", content=G, confidence=0.9, source_sessions=["s02055", "s02056"],
              valid_from="2026-12-26T10:47:34.536295+00:00", created_at="2026-12-26T10:47:34.567688+00:00")
    lines = [
        dict(f0, updated_at="2026-12-26T10:47:34.545714+00:00", status="active", superseded_by="", revision=0),
        dict(f0, updated_at="2026-12-26T10:47:34.567874+00:00", status="superseded",
             superseded_by="47677d63206d", revision=1),
        dict(g0, updated_at="2026-12-26T10:47:34.567688+00:00", status="active", superseded_by="", revision=0),
        dict(g0, updated_at="2026-12-26T10:47:34.581033+00:00", status="retracted", superseded_by="", revision=1,
             valid_until="2026-12-26T10:47:34.580212+00:00"),
    ]
    kn().parent.mkdir(parents=True, exist_ok=True)
    with open(kn(), "w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(x) + "\n" for x in lines)
    write_log([{"timestamp": "2026-12-26T10:47:34.568097+00:00", "action": "auto-supersede",
                "candidate_content": G, "candidate_category": "convention", "session_ids": ["s02055"],
                "source": "auto-jaccard", "existing_id": "19549c33bcdc", "existing_content": F,
                "similarity_score": 0.8, "reason": "containment"}])
    RecallDB(live_store_path(project_index_dir(None))).close()
    consolidate._sync_knowledge_to_db(None, kn())
    said = run_again(F, capsys, caplog)
    assert state("19549c33bcdc") == ("active", "active")
    assert "Left alone" not in said


def test_the_collection_pass_writes_its_line_so_its_mark_may_come_back(project, capsys, caplog):
    for words in OTHERS:
        save(words)
    fid = save(F)
    COLLECT[0] = Says([contradict(fid, Y)])
    consolidate.extract_collections()
    COLLECT[0] = Says([])
    assert knowledge.read_nodes(kn())[0] is not None and state(fid)[0] == "contradicted"
    said = run_again(F, capsys, caplog)
    assert state(fid) == ("active", "active")
    assert "Left alone" not in said


def test_a_collection_pass_mark_with_no_line_stays_down_and_is_listed(project, capsys, caplog):
    # As the pass marked before it was given the log: the same mark, no line.
    for words in OTHERS:
        save(words)
    fid = save(F)
    COLLECT[0] = Says([contradict(fid, Y)])
    consolidate.extract_collections()
    COLLECT[0] = Says([])
    if log().exists():
        write_log([x for x in log_lines() if x.get("existing_id") != fid])
    said = run_again(F, capsys, caplog)
    assert state(fid) == ("contradicted", "contradicted")
    assert f"Left alone, contradicted, by whom is not recorded: {fid}." in said
    assert fid in {n.id for n, _ in knowledge.put_down_unrecorded()}
    assert fid not in {h.id for h, _, _ in knowledge.hidden_by_merge()}


def test_a_lost_log_keeps_the_tool_s_marks_down_and_lists_them(project, capsys, caplog):
    fid = save(F)
    tool_contradicts(fid, Y)
    os.replace(log(), log().with_name("moved-aside.jsonl"))
    said = run_again(F, capsys, caplog)
    assert state(fid) == ("contradicted", "contradicted")
    assert f"Left alone, contradicted, by whom is not recorded: {fid}." in said
    assert fid in {n.id for n, _ in knowledge.put_down_unrecorded()}
    assert fid not in {h.id for h, _, _ in knowledge.hidden_by_merge()}
    assert knowledge.restore_hidden(fid)
    assert state(fid) == ("active", "active")


# --- what is said ---------------------------------------------------------------------------


def test_words_the_filter_turns_away_are_not_printed_when_a_person_put_them_down(project, capsys, caplog):
    assert not consolidate._create_content_passes_filters(V)
    vid = save(V)
    tool(node_id=vid, retract=True)
    said = run_again(V, capsys, caplog)
    # Asked before the filters, which print and log the words they turn away.
    no_words(said)
    assert f"Left alone, retracted: {vid}." in said
    assert state(vid) == ("retracted", "retracted")


def test_the_tool_reply_names_the_id_and_no_words(project, capsys, caplog):
    fid = save(F)
    tool(node_id=fid, retract=True)
    say(F)
    MODEL[0] = Says([create(F)])
    server._invalidate_cache()
    reply = server.recall_consolidate()
    assert state(fid) == ("retracted", "retracted")
    assert f"Left alone, retracted: {fid}." in reply
    no_words(reply + "".join(capsys.readouterr()))


# --- damaged lines in the decision log ------------------------------------------------------


def test_lines_of_the_wrong_kind_in_the_log_are_skipped_and_the_run_goes_on(project, capsys, caplog):
    fid = save(F)
    tool_contradicts(fid, Y)
    good = log_lines()[-1]
    wrong = ([1, 2], {"a": 1}, 7, None, True)
    damaged = [[good], "a line", 3]
    for field in ("existing_id", "action", "timestamp", "existing_revision", "existing_updated_at"):
        damaged += [dict(good, **{field: value}) for value in wrong]
    write_log(damaged + [good])
    said = run_again(F, capsys, caplog)
    assert state(fid) == ("active", "active")  # the good line was still read
    assert "Left alone" not in said
    assert knowledge.put_down_unrecorded() == []


# --- what the build and `synapt recall hidden` say ------------------------------------------


TURNS = [
    {"type": "user", "sessionId": "aaaaaaaa-0000-0000-0000-000000000001", "uuid": "u1",
     "timestamp": "2026-12-01T10:00:00Z", "cwd": "/srv/demo",
     "message": {"role": "user", "content": "Please check the billing setup for the demo shop."}},
    {"type": "assistant", "sessionId": "aaaaaaaa-0000-0000-0000-000000000001", "uuid": "u2",
     "parentUuid": "u1", "timestamp": "2026-12-01T10:00:05Z", "cwd": "/srv/demo",
     "message": {"role": "assistant", "content": [{"type": "text", "text": "The billing setup looks fine."}]}},
]


def main(argv, monkeypatch, capsys):
    """The real command line with *argv*; returns (exit code, all it said)."""
    capsys.readouterr()
    monkeypatch.setattr("sys.argv", ["synapt", *argv])
    server._invalidate_cache()
    try:
        cli.main()
        code = 0
    except SystemExit as exc:
        code = exc.code or 0
    out, err = capsys.readouterr()
    return code, out + err


def build(project, monkeypatch, capsys):
    """A build that indexes a transcript, so it reaches the knowledge steps."""
    src = project.parent / "src"
    src.mkdir()
    with open(src / "s1.jsonl", "w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(t) + "\n" for t in TURNS)
    code, said = main(["build", "--no-embeddings", "--source", str(src)], monkeypatch, capsys)
    assert code == 0, said
    assert "Chunks:" in said  # it indexed something
    return said


def merged_away(words, hider_words):
    """A fact an older dedup hid under another whose words differ, as that code wrote it."""
    hider = knowledge.KnowledgeNode.create(content=hider_words, category="convention")
    hidden = knowledge.KnowledgeNode.create(content=words, category="convention")
    hidden.status, hidden.superseded_by = "contradicted", hider.id
    hidden.contradiction_note = "Merged (jaccard=0.80, jac=0.80, cos=0.00)"
    knowledge.append_node(hider, kn())
    knowledge.append_node(hidden, kn())
    consolidate._sync_knowledge_to_db(None, kn())
    return hidden.id


def corrected(words, new_words):
    fid = save(words)
    contra(action="correct", old_node_id=fid, new_content=new_words)
    return fid


A_TEAM, B_TEAM = "deploys of web-api v2.1 are approved by team a", "deploys of web-api v2.1 are approved by team b"


def test_a_build_counts_only_the_older_merge_while_a_corrected_fact_lies_beside_it(project, monkeypatch, capsys):
    corrected(F, Y2)
    merged_away(A_TEAM, B_TEAM)
    said = build(project, monkeypatch, capsys)
    assert "Knowledge: 1 fact(s) hidden by an older merge although the words differ" in said
    assert "put down" not in said.lower()


def test_hidden_lists_both_parts_each_under_its_own_heading(project, monkeypatch, capsys):
    fid = corrected(F, Y2)
    mid = merged_away(A_TEAM, B_TEAM)
    code, said = main(["hidden"], monkeypatch, capsys)
    assert code == 0
    merge_at = said.index("Hidden by an older merge although the words differ:")
    down_at = said.index("Put down, by whom is not recorded:")
    assert merge_at < said.index(mid) < down_at < said.index(fid)
    assert "consolidate will not write these back by itself" in said[down_at:]
    assert "2 fact(s). Bring one back: synapt recall hidden --restore <id>" in said


def test_hidden_with_only_a_corrected_fact_shows_only_the_second_part(project, monkeypatch, capsys):
    fid = corrected(F, Y2)
    code, said = main(["hidden"], monkeypatch, capsys)
    assert code == 0
    assert "Hidden by an older merge" not in said
    assert "Put down, by whom is not recorded:" in said
    assert f"{fid}  contradicted  {F}" in said  # the words, on purpose: a person asked for the list by name
    assert "1 fact(s)." in said


def test_hidden_with_only_an_older_merge_shows_only_the_first_part(project, monkeypatch, capsys):
    mid = merged_away(A_TEAM, B_TEAM)
    code, said = main(["hidden"], monkeypatch, capsys)
    assert code == 0
    assert "Hidden by an older merge although the words differ:" in said
    assert "Put down" not in said
    assert f"{mid}  {A_TEAM}" in said
    assert "1 fact(s)." in said


def test_hidden_with_neither_says_so_and_lists_no_retracted_or_forgotten_fact(project, monkeypatch, capsys):
    tool(node_id=save(Q), retract=True)
    contra(action="forget", old_node_id=save(G))
    code, said = main(["hidden"], monkeypatch, capsys)
    assert code == 0
    assert "No facts hidden by a merge whose words differ, and none put down by someone not recorded." in said
    no_words(said)


def test_restore_brings_back_one_from_each_part_and_refuses_an_id_of_neither(project, monkeypatch, capsys):
    fid = corrected(F, Y2)
    mid = merged_away(A_TEAM, B_TEAM)
    qid = save(Q)
    tool(node_id=qid, retract=True)
    assert main(["hidden", "--restore", fid], monkeypatch, capsys)[0] == 0
    assert state(fid) == ("active", "active")
    assert main(["hidden", "--restore", mid], monkeypatch, capsys)[0] == 0
    assert state(mid) == ("active", "active")
    code, said = main(["hidden", "--restore", qid], monkeypatch, capsys)
    assert code == 4
    assert f"Not in the list of hidden facts: {qid}" in said
    assert state(qid) == ("retracted", "retracted")
    assert "No facts hidden" in main(["hidden"], monkeypatch, capsys)[1]

"""A saved fact holding a wrong kind of value stops nothing: the listing, compact, import and search go on.

Such a line is kept byte for byte by every rewrite, left out of every answer, and said once. When it is the newest
line of its fact, the fact is left out whole: an older line may show a state the fact no longer has.
"""

import contextlib
import io
import json
import logging
import math
import sys

import pytest

from synapt.recall import knowledge as K
from synapt.recall.archive import export_recall_archive, import_recall_archive
from synapt.recall.core import project_index_dir

TID = "target00fact"


def good(i, **kw):
    d = {
        "id": f"good{i:03d}fact", "content": f"saved fact number {i} holds good{i:03d}word", "category": "workflow",
        "confidence": 0.7, "source_sessions": ["s1"], "source_turns": ["s1:1"], "source_offsets": [],
        "created_at": f"2026-12-01T10:00:{i:02d}+00:00", "updated_at": f"2026-12-01T10:00:{i:02d}+00:00",
        "status": "active", "superseded_by": "", "contradiction_note": "", "tags": ["kept"], "valid_from": None,
        "valid_until": None, "version": 1, "revision": 0, "lineage_id": "", "source_unit_id": None,
    }
    d.update(kw)
    return d


def target(**kw):
    d = good(50, id=TID, content="the target fact holds plumquartz")
    d.update(kw)
    return d


def line(d):
    return json.dumps(d).encode()


def without(d, name):
    d = dict(d)
    del d[name]
    return d


GOOD_IDS = [f"good{i:03d}fact" for i in range(6)]


def write(path, lines):
    """Bytes in and out, so a row that compares bytes compares what it wrote on every platform."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"".join(x + b"\n" for x in lines))
    return path


def lines_of(path):
    return path.read_bytes().split(b"\n")


@pytest.fixture
def root(owned_recall_root):
    """The store of this row. Its facts file must lie in the row's own folder before anything is saved."""
    kn = K._knowledge_path()
    assert owned_recall_root in kn.parents
    assert owned_recall_root in project_index_dir().parents
    return owned_recall_root


def cli(*args):
    from synapt.recall import cli as c

    out, old, rc = io.StringIO(), sys.argv, 0
    sys.argv = ["synapt-recall", *args]
    try:
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            c.main()
    except SystemExit as e:
        rc = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
    finally:
        sys.argv = old
    return rc, out.getvalue()


# --- the doors that stopped -----------------------------------------------------------------------------------------

LISTING = {
    "confidence-a-word": target(confidence="high"),
    "confidence-null": target(confidence=None),
    "confidence-a-list": target(confidence=["a"]),
    "confidence-an-object": target(confidence={"a": 1}),
}


@pytest.mark.parametrize("bad", LISTING.values(), ids=LISTING.keys())
def test_listing_shows_the_good_facts_beside_a_wrong_kind(root, bad):
    kn = write(K._knowledge_path(), [line(good(i)) for i in range(6)] + [line(bad)])
    rc, out = cli("consolidate", "--show")
    assert rc == 0, out
    assert all(f"good{i:03d}word" in out for i in range(6)), out
    assert "plumquartz" not in out
    assert line(bad) in lines_of(kn)


COMPACT = {
    "created-a-boolean": target(created_at=True),
    "created-a-number": target(created_at=7),
    "created-a-list": target(created_at=["a"]),
    "created-an-object": target(created_at={"a": 1}),
}


@pytest.mark.parametrize("bad", COMPACT.values(), ids=COMPACT.keys())
def test_compact_keeps_the_line_and_the_good_facts(root, bad):
    kn = write(K._knowledge_path(), [line(good(i)) for i in range(6)] + [line(bad), line(good(3))])
    assert K.compact_knowledge(kn) == 1
    assert lines_of(kn).count(line(bad)) == 1
    assert sorted(n.id for n in K.read_nodes(kn)) == GOOD_IDS


MERGE = {
    "content-null": target(content=None),
    "status-a-list": target(status=["a"]),
    "confidence-a-word": target(confidence="high"),
    "created-a-list": target(created_at=["a"]),
}


def _two_stores(tmp_path, bad, bad_in):
    a, b = tmp_path / "a", tmp_path / "b"
    for store, ids in ((a, range(0, 3)), (b, range(3, 6))):
        store.mkdir()
        assert tmp_path in K._knowledge_path(store).parents
        for i in ids:
            K.save_knowledge_node(K.KnowledgeNode.from_dict(good(i)), K._knowledge_path(store), project_index_dir(store))
    with open(K._knowledge_path(bad_in(a, b)), "ab") as f:
        f.write(line(bad) + b"\n")
    return a, b


@pytest.mark.parametrize("bad", MERGE.values(), ids=MERGE.keys())
def test_merge_import_from_a_store_holding_the_line(root, tmp_path, bad):
    a, b = _two_stores(tmp_path, bad, lambda a, b: a)
    out, _ = export_recall_archive(a, tmp_path / "a.synapt-archive")
    import_recall_archive(b, out, mode="merge")
    assert sorted(n.id for n in K.read_nodes(K._knowledge_path(b))) == GOOD_IDS
    assert lines_of(K._knowledge_path(b)).count(line(bad)) == 1


@pytest.mark.parametrize("bad", MERGE.values(), ids=MERGE.keys())
def test_merge_import_into_a_store_holding_the_line(root, tmp_path, bad):
    a, b = _two_stores(tmp_path, bad, lambda a, b: b)
    out, _ = export_recall_archive(a, tmp_path / "a.synapt-archive")
    import_recall_archive(b, out, mode="merge")
    assert sorted(n.id for n in K.read_nodes(K._knowledge_path(b))) == GOOD_IDS
    assert lines_of(K._knowledge_path(b)).count(line(bad)) == 1


SEARCH = {
    "sessions-hold-objects": target(source_sessions=[{"x": 1}]),
    "offsets-hold-words": target(source_offsets=["a"]),
}


@pytest.mark.parametrize("bad", SEARCH.values(), ids=SEARCH.keys())
def test_search_finds_the_good_facts_beside_a_wrong_kind_of_item(root, monkeypatch, bad):
    from synapt.recall import server
    from synapt.recall.sharding import live_store_path
    from synapt.recall.storage import RecallDB

    monkeypatch.setenv("SYNAPT_NO_EMBED", "1")
    kn = write(K._knowledge_path(), [line(good(i)) for i in range(6)] + [line(bad)])
    db = RecallDB(live_store_path(project_index_dir()))
    try:
        K.index_saved_facts(db, kn)
    finally:
        db.close()
    server._invalidate_cache()
    # "holds" is in every fact, the bad one too. Search folds facts that read alike, so one good fact is enough.
    found = server.recall_search("holds")
    assert "good00" in found and "plumquartz" not in found, found
    assert "good003word" in server.recall_search("good003word")


def test_session_start_shows_the_good_facts_beside_a_confidence_that_is_a_word(root):
    from synapt.recall.cli import generate_startup_context

    write(K._knowledge_path(), [line(good(i, confidence=0.9 - i / 10)) for i in range(6)]
          + [line(target(confidence="high"))])
    text = "\n".join(generate_startup_context(root))
    assert "Knowledge:" in text
    assert all(f"good{i:03d}word" in text for i in range(3)), text


def test_said_once_across_two_reads(root, caplog):
    kn = write(K._knowledge_path(), [line(good(0)), line(target(confidence="high"))])
    with caplog.at_level(logging.WARNING, logger=K.__name__):
        K.read_nodes(kn)
        K.read_nodes(kn)
    said = [r.getMessage() for r in caplog.records if r.name == K.__name__]
    assert len(said) == 1 and "1 line(s)" in said[0] and "line 2" in said[0] and "1 fact(s)" in said[0], said


# --- null is "nothing", as a field that is missing ------------------------------------------------------------------

DEFAULTED = ["source_sessions", "source_turns", "source_offsets", "created_at", "updated_at", "status", "superseded_by",
             "contradiction_note", "tags", "valid_from", "valid_until", "version", "revision", "lineage_id",
             "source_unit_id"]


@pytest.mark.parametrize("name", DEFAULTED)
def test_a_null_reads_as_a_missing_field(root, tmp_path, name):
    """Listed, compacted and imported just as the same line without the field."""
    null, missing = target(**{name: None}), without(target(), name)
    kn = write(K._knowledge_path(), [line(good(0)), line(good(0)), line(null)])
    [read] = [n for n in K.read_nodes(kn) if n.id == TID]
    other = write(tmp_path / "other.jsonl", [line(missing)])
    assert read == K.read_nodes(other)[0]
    rc, out = cli("consolidate", "--show")
    assert rc == 0 and "plumquartz" in out, out
    archive, _ = export_recall_archive(None, tmp_path / "null.synapt-archive")
    clean = tmp_path / "clean"
    clean.mkdir()
    import_recall_archive(clean, archive, mode="merge")
    assert TID in {n.id for n in K.read_nodes(K._knowledge_path(clean))}
    assert K.compact_knowledge(kn) == 1
    assert [n for n in K.read_nodes(kn) if n.id == TID] == [read]


def test_every_field_with_a_default_is_in_the_rows_above():
    import dataclasses

    required = {"id", "content", "category", "confidence"}
    assert {f.name for f in dataclasses.fields(K.KnowledgeNode)} == required | set(DEFAULTED)


def test_a_bad_line_whose_revision_is_null_hides_its_fact_as_one_without_a_revision(root, monkeypatch):
    """Up to revision 0, not for ever: a later save shows the fact again."""
    from synapt.recall import server

    monkeypatch.setenv("SYNAPT_NO_EMBED", "1")
    kn = write(K._knowledge_path(), [line(good(0)), line(target(confidence="high", revision=None))])
    assert [n.id for n in K.read_nodes(kn)] == ["good000fact"]
    assert not server.recall_save(content="the target fact holds newwords", node_id=TID).startswith("Error")
    assert {n.id: n.content for n in K.read_nodes(kn)}[TID] == "the target fact holds newwords"


# --- the newest line of a fact is the bad one ----------------------------------------------------------------------

OLD = target(content="the target fact holds oldwords", revision=0)
NEWEST_BAD = {
    # A retract another program wrote, whose confidence is a word.
    "confidence-a-word": target(content="the target fact holds oldwords", status="retracted", confidence="high",
                                revision=1),
    # The same, written without its words: such a line was already kept, and the older line answered.
    "no-content": without(target(status="retracted", revision=1), "content"),
}


@pytest.mark.parametrize("bad", NEWEST_BAD.values(), ids=NEWEST_BAD.keys())
def test_newest_line_bad_lets_no_older_line_answer(root, tmp_path, bad):
    kn = write(K._knowledge_path(), [line(good(0)), line(OLD), line(bad)])
    before = kn.read_bytes()
    assert [n.id for n in K.read_nodes(kn)] == ["good000fact"]
    assert K.update_node(TID, {"tags": ["x"]}, kn) is False
    assert K.batch_update_nodes({TID: {"tags": ["x"]}}, kn) == 0
    assert kn.read_bytes() == before
    assert [n.id for n in K._newest_records(kn)[0]] == ["good000fact"]
    clean = tmp_path / "clean"
    clean.mkdir()
    out, _ = export_recall_archive(None, tmp_path / "bad.synapt-archive")
    import_recall_archive(clean, out, mode="merge")
    assert [n.id for n in K.read_nodes(K._knowledge_path(clean))] == ["good000fact"]


def test_after_a_compact_the_revision_decides_not_the_place(root):
    """A compact puts the kept lines last. One fact was saved again after its bad line, one was not."""
    other = target(id="other00fact", content="the other fact holds oldwords", revision=0)
    other_bad = dict(other, status="retracted", confidence="high", revision=1)
    saved_again = target(content="the target fact holds newwords", revision=2)
    kn = write(K._knowledge_path(), [line(OLD), line(NEWEST_BAD["confidence-a-word"]), line(saved_again),
                                     line(other), line(other_bad), line(good(0)), line(good(0))])
    assert K.compact_knowledge(kn) == 1
    after = lines_of(kn)
    assert after.index(line(saved_again)) < after.index(line(NEWEST_BAD["confidence-a-word"]))
    assert all(line(d) in after for d in (OLD, other, other_bad))  # the lines a bad line hides are kept as they are
    shown = {n.id: n.content for n in K.read_nodes(kn)}
    assert shown == {"good000fact": good(0)["content"], TID: "the target fact holds newwords"}


MID = target(content="the target fact holds midwords", revision=1)
TOP_BAD = target(content="the target fact holds newwords", confidence="high", status="retracted", revision=2)
SAME = [good(1, content="the deploy pipeline runs every friday afternoon after the review meeting"),
        good(2, content="the deploy pipeline runs every friday afternoon after the review meeting.")]


@pytest.mark.parametrize("rewrite", ["compact", "look-alike pass"])
def test_a_rewrite_keeps_every_older_line_of_a_fact_left_out(root, rewrite):
    kn = write(K._knowledge_path(), [line(good(0)), line(good(0))] + [line(d) for d in SAME + [OLD, MID, TOP_BAD]])
    def run():
        return K.compact_knowledge(kn) if rewrite == "compact" else K.dedup_knowledge_nodes(project_dir=root)

    assert run() == 1
    once = kn.read_bytes()
    run()
    assert kn.read_bytes() == once
    assert [x for x in lines_of(kn) if b"target00fact" in x] == [line(OLD), line(MID), line(TOP_BAD)]
    assert TID not in {n.id for n in K.read_nodes(kn)}


def test_a_new_save_shows_the_fact_again(root, monkeypatch):
    from synapt.recall import server

    monkeypatch.setenv("SYNAPT_NO_EMBED", "1")
    kn = write(K._knowledge_path(), [line(good(0)), line(OLD), line(NEWEST_BAD["confidence-a-word"])])
    assert [n.id for n in K.read_nodes(kn)] == ["good000fact"]
    said = server.recall_save(content="the target fact holds newwords", node_id=TID)
    assert not said.startswith("Error"), said
    shown = {n.id: (n.content, n.revision) for n in K.read_nodes(kn)}
    assert shown[TID] == ("the target fact holds newwords", 2)
    assert lines_of(kn).count(line(NEWEST_BAD["confidence-a-word"])) == 1


def test_a_revision_of_the_wrong_kind_hides_the_fact_until_the_line_is_mended(root, monkeypatch):
    from synapt.recall import server

    monkeypatch.setenv("SYNAPT_NO_EMBED", "1")
    bad = target(content="the target fact holds oldwords", status="retracted", revision="high")
    kn = write(K._knowledge_path(), [line(good(0)), line(OLD), line(bad)])
    assert not server.recall_save(content="the target fact holds newwords", node_id=TID).startswith("Error")
    assert [n.id for n in K.read_nodes(kn)] == ["good000fact"]
    kn.write_bytes(kn.read_bytes().replace(line(bad), line(dict(bad, revision=1))))
    shown = {n.id: n.content for n in K.read_nodes(kn)}
    assert shown[TID] == "the target fact holds newwords"


# --- a merge import keeps the older lines of a fact that is left out ------------------------------------------------

HIDING = {
    "no-content": without(target(status="retracted", revision=1), "content"),
    "confidence-a-word": target(content="the target fact holds newwords", confidence="high", revision=1),
}


def _store_with_hidden_fact(store, bad, indexed):
    """good000fact and the old line of the target fact; with *indexed* both are saved through the index too."""
    kn = K._knowledge_path(store)
    if indexed:
        for d in (good(0), OLD):
            K.save_knowledge_node(K.KnowledgeNode.from_dict(d), kn, project_index_dir(store))
    else:
        write(kn, [line(good(0)), line(OLD)])
    with open(kn, "ab") as f:
        f.write(line(bad) + b"\n")
    return kn


def _lines_of_target(kn):
    return [x for x in lines_of(kn) if x.strip() and json.loads(x).get("id") == TID]


def _shown_by_search(monkeypatch, store, word):
    from synapt.recall import server

    monkeypatch.setenv("SYNAPT_NO_EMBED", "1")
    monkeypatch.setenv("SYNAPT_RECALL_ROOT", str(store))
    server._invalidate_cache()
    return word in server.recall_search(word)


def _merge_twice_keeps_the_lines(monkeypatch, into, out, kn, bad):
    before = [x for x in _lines_of_target(kn) if x != line(bad)]
    import_recall_archive(into, out, mode="merge")
    once = K._knowledge_path(into).read_bytes()
    import_recall_archive(into, out, mode="merge")
    after = _lines_of_target(K._knowledge_path(into))
    assert K._knowledge_path(into).read_bytes() == once
    words = [json.loads(x).get("content") for x in after]
    for x in before:
        assert x in after or json.loads(x)["content"] in words, (x, after)
    assert after.count(line(bad)) == 1
    assert TID not in {n.id for n in K.read_nodes(K._knowledge_path(into))}
    assert not _shown_by_search(monkeypatch, into, "oldwords")


@pytest.mark.parametrize("indexed", [False, True], ids=["no-index-row", "index-row"])
@pytest.mark.parametrize("bad", HIDING.values(), ids=HIDING.keys())
def test_merge_into_a_store_keeps_the_older_lines_of_a_fact_left_out(root, tmp_path, monkeypatch, bad, indexed):
    kn = _store_with_hidden_fact(root, bad, indexed)
    other = tmp_path / "other"
    other.mkdir()
    K.save_knowledge_node(K.KnowledgeNode.from_dict(good(3)), K._knowledge_path(other), project_index_dir(other))
    out, _ = export_recall_archive(other, tmp_path / "other.synapt-archive")
    _merge_twice_keeps_the_lines(monkeypatch, root, out, kn, bad)
    assert {n.id for n in K.read_nodes(kn)} == {"good000fact", "good003fact"}


@pytest.mark.parametrize("indexed", [False, True], ids=["no-index-row", "index-row"])
@pytest.mark.parametrize("bad", HIDING.values(), ids=HIDING.keys())
def test_merge_from_a_store_keeps_the_older_lines_of_a_fact_left_out(root, tmp_path, monkeypatch, bad, indexed):
    kn = _store_with_hidden_fact(root, bad, indexed)
    out, _ = export_recall_archive(root, tmp_path / "root.synapt-archive")
    clean = tmp_path / "clean"
    clean.mkdir()
    _merge_twice_keeps_the_lines(monkeypatch, clean, out, kn, bad)
    assert [n.id for n in K.read_nodes(K._knowledge_path(clean))] == ["good000fact"]


def _merge_a_later_save(root, tmp_path):
    kn = _store_with_hidden_fact(root, HIDING["confidence-a-word"], indexed=False)
    other = tmp_path / "other"
    other.mkdir()
    later = target(content="the target fact holds laterwords", revision=2, updated_at="2026-12-02T10:00:00+00:00")
    write(K._knowledge_path(other), [line(OLD), line(later)])  # a save stamps the revision from its own file
    out, _ = export_recall_archive(other, tmp_path / "other.synapt-archive")
    import_recall_archive(root, out, mode="merge")
    return kn


def test_merge_takes_a_save_the_other_store_made_after_the_bad_line(root, tmp_path, monkeypatch):
    kn = _merge_a_later_save(root, tmp_path)
    assert line(OLD) in lines_of(kn)
    assert "laterwords" in kn.read_text()
    assert _shown_by_search(monkeypatch, root, "laterwords")


def test_merge_keeps_the_revision_of_a_later_save(root, tmp_path):
    kn = _merge_a_later_save(root, tmp_path)
    assert {n.id: n.content for n in K.read_nodes(kn)}.get(TID) == "the target fact holds laterwords"


# --- a merge import of a fact saved again after its bad line --------------------------------------------------------

LATER = target(content="the target fact holds laterwords", updated_at="2026-12-02T10:00:00+00:00")


def _saved_after_the_bad_line(store, indexed, bad=HIDING["confidence-a-word"], later=LATER):
    """Line 1 the old words, line 2 *bad*, line 3 a save of *later*; with *indexed* the save writes the index too.

    Returns the file and the bytes of line 3.
    """
    kn = write(K._knowledge_path(store), [line(OLD), line(bad)])
    if indexed:
        K.save_knowledge_node(K.KnowledgeNode.from_dict(later), kn, project_index_dir(store))
    else:
        K.append_node(K.KnowledgeNode.from_dict(later), kn)  # the file half of a save
    return kn, lines_of(kn)[2]


def _index_rows(store):
    from synapt.recall.archive import _load_index_state

    return {n["id"]: n for n in _load_index_state(project_index_dir(store), with_text=False)[2]}


def _import_twice(into, out):
    """Merge the archive *out* into the store *into* twice.

    The second import leaves the file byte for byte, and the target fact's index row, as the first did: the second
    reads the file the first wrote, so a row only the second gets right would pass unseen.
    """
    import_recall_archive(into, out, mode="merge")
    once, row = K._knowledge_path(into).read_bytes(), _index_rows(into).get(TID)
    import_recall_archive(into, out, mode="merge")
    assert K._knowledge_path(into).read_bytes() == once
    assert _index_rows(into).get(TID) == row


def _merge(root, tmp_path, way):
    """Merge another store into the row's store ("into"), or the row's store into a clean one ("from"), twice.

    Returns the store merged into.
    """
    if way == "into":
        other = tmp_path / "other"
        other.mkdir()
        K.save_knowledge_node(K.KnowledgeNode.from_dict(good(3)), K._knowledge_path(other), project_index_dir(other))
        out, _ = export_recall_archive(other, tmp_path / "other.synapt-archive")
        into = root
    else:
        out, _ = export_recall_archive(root, tmp_path / "root.synapt-archive")
        into = tmp_path / "clean"
        into.mkdir()
    _import_twice(into, out)
    return into


@pytest.mark.parametrize("way", ["into", "from"])
@pytest.mark.parametrize("indexed", [False, True], ids=["no-index-row", "index-row"])
def test_merge_keeps_a_save_made_after_the_bad_line(root, tmp_path, monkeypatch, way, indexed):
    kn, saved = _saved_after_the_bad_line(root, indexed)
    assert {n.id: n.content for n in K.read_nodes(kn)}[TID] == LATER["content"]
    store = _merge(root, tmp_path, way)
    assert _lines_of_target(K._knowledge_path(store)) == [line(OLD), line(HIDING["confidence-a-word"]), saved]
    shown = {n.id: (n.content, n.revision) for n in K.read_nodes(K._knowledge_path(store))}
    assert shown[TID] == (LATER["content"], 2)
    assert _index_rows(store)[TID]["content"] == LATER["content"]
    assert _shown_by_search(monkeypatch, store, "laterwords")
    assert not _shown_by_search(monkeypatch, store, "oldwords")


@pytest.mark.parametrize("way", ["into", "from"])
@pytest.mark.parametrize("status", ["retracted", "contradicted"])
def test_merge_keeps_a_later_state_that_is_not_active(root, tmp_path, way, status):
    kn, saved = _saved_after_the_bad_line(root, True, later=dict(LATER, status=status))
    store = _merge(root, tmp_path, way)
    assert _lines_of_target(K._knowledge_path(store)) == [line(OLD), line(HIDING["confidence-a-word"]), saved]
    assert {n.id: n.status for n in K.read_nodes(K._knowledge_path(store))}[TID] == status
    assert TID not in {n.id for n in K.read_nodes(K._knowledge_path(store), status="active")}
    assert _index_rows(store)[TID]["status"] == status


def test_two_saves_of_one_revision_keep_both_lines_and_the_archive_s_shows(root, tmp_path, monkeypatch):
    """Both stores saved the fact again after the same bad line, each with its own words, so both lines are revision
    2. Both are kept; the archive's comes later in the file, so it is the one shown, by the file and the index alike.
    """
    kn, mine = _saved_after_the_bad_line(root, True, later=dict(LATER, content="the target fact holds alphawords"))
    other = tmp_path / "other"
    other.mkdir()
    _, theirs = _saved_after_the_bad_line(other, True, later=dict(LATER, content="the target fact holds betawords"))
    out, _ = export_recall_archive(other, tmp_path / "other.synapt-archive")
    _import_twice(root, out)
    after = _lines_of_target(kn)
    assert sorted(after) == sorted([line(OLD), line(HIDING["confidence-a-word"]), mine, theirs])
    assert after.index(mine) < after.index(theirs)
    assert {n.id: n.content for n in K.read_nodes(kn)}[TID] == "the target fact holds betawords"
    assert _index_rows(root)[TID]["content"] == "the target fact holds betawords"
    assert _shown_by_search(monkeypatch, root, "betawords")
    assert not _shown_by_search(monkeypatch, root, "alphawords")


@pytest.mark.parametrize("own, archived, shown", [
    (["ownwords"], ["archwords", "ownwords"], "ownwords"),
    (["ownwords"], ["ownwords", "archwords"], "archwords"),
    (["ownwords", "archwords"], ["archwords", "ownwords"], "ownwords"),
    (["ownwords"], ["ownwords", "archwords", "ownwords"], "ownwords"),
], ids=["shared-line-last", "shared-line-first", "both-shared", "shared-line-twice"])
def test_a_line_both_stores_hold_shows_the_same_in_the_file_and_the_index(root, tmp_path, own, archived, shown):
    """Two saves of one revision, one of them in both files, beside a bad line: file and index show the same words."""
    def saved(word):
        return line(target(content=f"the target fact holds {word}", revision=2))

    kn = write(K._knowledge_path(), [saved(w) for w in own])
    other = tmp_path / "other"
    other.mkdir()
    write(K._knowledge_path(other), [line(NEWEST_BAD["confidence-a-word"])] + [saved(w) for w in archived])
    out, _ = export_recall_archive(other, tmp_path / "other.synapt-archive")
    _import_twice(root, out)
    words = f"the target fact holds {shown}"
    assert {n.id: n.content for n in K.read_nodes(kn)}.get(TID) == words
    assert _index_rows(root)[TID]["content"] == words
    assert all(saved(w) in lines_of(kn) for w in own + archived)


@pytest.mark.parametrize("number", [10**400, -10**400, 10**30, 2**63], ids=["huge", "minus-huge", "e30", "2-to-63"])
def test_a_whole_number_too_big_for_the_index_stops_nothing(root, tmp_path, number):
    """No float holds the first two, and the index holds none of them: each is a bad line like any other."""
    bad = target(confidence=number, revision=1)
    kn = write(K._knowledge_path(), [line(good(0)), line(target()), line(bad)])
    assert [n.id for n in K.read_nodes(kn)] == ["good000fact"]
    K.compact_knowledge(kn)
    assert line(bad) in lines_of(kn)
    out, _ = export_recall_archive(root, tmp_path / "root.synapt-archive")
    clean = tmp_path / "clean"
    clean.mkdir()
    _import_twice(clean, out)
    assert line(bad) in lines_of(K._knowledge_path(clean))
    assert set(_index_rows(clean)) == {"good000fact"}


@pytest.mark.parametrize("way", ["into", "from"])
def test_a_bad_line_with_no_number_for_its_revision_hides_the_fact_through_a_merge(root, tmp_path, monkeypatch, way):
    bad = target(content="the target fact holds oldwords", status="retracted", revision="high")
    kn, saved = _saved_after_the_bad_line(root, True, bad=bad)
    assert TID not in {n.id for n in K.read_nodes(kn)}
    store = _merge(root, tmp_path, way)
    assert _lines_of_target(K._knowledge_path(store)) == [line(OLD), line(bad), saved]
    assert TID not in {n.id for n in K.read_nodes(K._knowledge_path(store))}
    assert TID not in _index_rows(store)
    assert not _shown_by_search(monkeypatch, store, "laterwords")


# --- a fact taken back while a bad line leaves it out ---------------------------------------------------------------

def _take_back(verb):
    from synapt.recall import server

    if verb == "retract":
        return server.recall_save(node_id=TID, retract=True), "retracted"
    return server.recall_contradict(action="forget", old_node_id=TID), "archived"


def _bad_after_a_save(bad, first=None):
    """The fact saved to file and index, then *bad* written after it by another program."""
    kn = K._knowledge_path()
    K.save_knowledge_node(K.KnowledgeNode.from_dict(first or target()), kn, project_index_dir())
    with open(kn, "ab") as f:
        f.write(line(bad) + b"\n")
    return kn


def _status(kn):
    return {n.id: n.status for n in K.read_nodes(kn)}.get(TID)


TAKEN_BACK = {
    "confidence-a-word": target(confidence="high", revision=5),
    "sources-hold-a-number": target(source_sessions=["s1", 7], revision=5),
    "content-null": target(content=None, revision=5),
    "status-a-list": target(status=["a"], revision=5),
}


@pytest.mark.parametrize("bad", TAKEN_BACK.values(), ids=TAKEN_BACK.keys())
@pytest.mark.parametrize("verb", ["retract", "forget"])
def test_a_fact_taken_back_stays_so_when_the_bad_line_is_put_right(root, monkeypatch, verb, bad):
    """The answer said it is gone. In the index alone, that would last until the line is mended and read again."""
    from synapt.recall.consolidate import _sync_knowledge_to_db

    monkeypatch.setenv("SYNAPT_NO_EMBED", "1")
    kn = _bad_after_a_save(bad)
    before = lines_of(kn)[:2]
    said, status = _take_back(verb)
    assert not said.startswith("Error") and "no number" not in said, said
    assert _status(kn) == status
    assert lines_of(kn)[:2] == before
    kn.write_bytes(kn.read_bytes().replace(line(bad), line(target(revision=5))))
    assert _status(kn) == status
    _sync_knowledge_to_db(None, kn)
    assert _index_rows(root)[TID]["status"] == status


@pytest.mark.parametrize("way", ["into", "from"])
@pytest.mark.parametrize("verb", ["retract", "forget"])
def test_a_merge_carries_a_fact_taken_back_after_the_bad_line(root, tmp_path, monkeypatch, verb, way):
    monkeypatch.setenv("SYNAPT_NO_EMBED", "1")
    _bad_after_a_save(TAKEN_BACK["confidence-a-word"])
    _, status = _take_back(verb)
    store = _merge(root, tmp_path, way)
    assert _status(K._knowledge_path(store)) == status
    assert _index_rows(store)[TID]["status"] == status


@pytest.mark.parametrize("verb", ["retract", "forget"])
def test_a_fact_whose_own_save_wrote_the_bad_line_is_taken_back_with_its_words(root, monkeypatch, verb):
    """An older release saved a number among the sources, so the index row holds it too. It is not written again."""
    monkeypatch.setenv("SYNAPT_NO_EMBED", "1")
    kn = K._knowledge_path()
    K.save_knowledge_node(
        K.KnowledgeNode.from_dict(target(source_sessions=["s1", 7])), kn, project_index_dir())
    assert _status(kn) is None
    _, status = _take_back(verb)
    [node] = [n for n in K.read_nodes(kn) if n.id == TID]
    assert (node.status, node.source_sessions, node.content) == (status, ["s1"], target()["content"])


@pytest.mark.parametrize("verb", ["retract", "forget"])
def test_a_line_with_no_number_for_its_revision_is_named_in_the_answer(root, monkeypatch, verb):
    """Such a line hides whatever is written after it, so the answer says what to do when it is put right."""
    monkeypatch.setenv("SYNAPT_NO_EMBED", "1")
    kn = _bad_after_a_save(target(revision="high"))
    said, status = _take_back(verb)
    assert "no number" in said and f"status to {status}" in said, said
    assert _status(kn) is None
    assert json.loads(lines_of(kn)[2])["status"] == status


@pytest.mark.parametrize("verb", ["retract", "forget"])
def test_control_a_fact_no_bad_line_names_is_taken_back_as_before(root, monkeypatch, verb):
    """With a good line: one line more. With no line in the file at all: the index alone, and no file is made."""
    monkeypatch.setenv("SYNAPT_NO_EMBED", "1")
    kn = _bad_after_a_save(target(revision=5))
    said, status = _take_back(verb)
    assert "no number" not in said, said
    assert [json.loads(x)["revision"] for x in lines_of(kn) if x] == [0, 5, 6]
    assert _status(kn) == status
    kn.unlink()
    _take_back(verb)
    assert not kn.exists()
    assert _index_rows(root)[TID]["status"] == status


def test_the_answer_says_so_when_the_index_cannot_be_written(root, monkeypatch):
    import sqlite3

    from synapt.recall.storage import RecallDB

    monkeypatch.setenv("SYNAPT_NO_EMBED", "1")
    kn = _bad_after_a_save(TAKEN_BACK["confidence-a-word"])

    def fails(self, node):
        raise sqlite3.OperationalError("disk is full")

    monkeypatch.setattr(RecallDB, "upsert_knowledge_node", fails)
    said, status = _take_back("retract")
    assert "retracted in knowledge.jsonl" in said and "disk is full" in said, said
    assert _status(kn) == status


# --- the caller's own settings, and a file with no bad line ---------------------------------------------------------

def test_with_the_callers_default_settings(root):
    """No setting changed beyond the store's root: the save and the listing as a person runs them."""
    from synapt.recall import server

    write(K._knowledge_path(), [line(good(i)) for i in range(3)] + [line(target(confidence="high"))])
    said = server.recall_save(content="a new fact holds sapphirewren")
    assert not said.startswith("Error"), said
    rc, out = cli("consolidate", "--show")
    assert rc == 0, out
    assert "sapphirewren" in out and all(f"good{i:03d}word" in out for i in range(3)), out


def test_control_a_file_of_good_lines_reads_and_compacts_as_before(root):
    """One line comes from an older release: the fields it lacks read as their defaults, and a rewrite fills them."""
    old_release = {k: v for k, v in good(5).items() if k not in ("revision", "tags", "source_unit_id", "status")}
    nodes = [good(i) for i in range(5)] + [old_release, good(2, revision=1, content="saved fact number 2 holds againword")]
    kn = write(K._knowledge_path(), [line(d) for d in nodes])
    assert [(n.id, n.content) for n in K.read_nodes(kn)] == [
        (d["id"], d["content"]) for d in nodes[:2] + nodes[6:] + nodes[3:6]]
    assert K.compact_knowledge(kn) == 1
    expected = sorted(nodes[:2] + nodes[3:], key=lambda d: d["created_at"])
    assert kn.read_bytes() == b"".join(line(K.KnowledgeNode.from_dict(d).to_dict()) + b"\n" for d in expected)
    assert line(good(5, tags=[])) in lines_of(kn)


# --- the save's own door --------------------------------------------------------------------------------------------

@pytest.mark.parametrize("given", [math.nan, math.inf, -math.inf], ids=["nan", "inf", "minus-inf"])
def test_save_refuses_a_confidence_that_is_no_number(root, given):
    from synapt.recall import server

    said = server.recall_save(content="a fact holds nanword", confidence=given)
    assert said.startswith("Error") and "confidence" in said, said
    assert not K._knowledge_path().exists()


@pytest.mark.parametrize("name", ["tags", "source_sessions", "source_turns"])
def test_save_refuses_one_word_where_a_list_is_asked(root, name):
    from synapt.recall import server

    said = server.recall_save(content="a fact holds listword", **{name: "ab"})
    assert said.startswith("Error") and name in said, said
    assert not K._knowledge_path().exists()


@pytest.mark.parametrize("name", ["tags", "source_sessions", "source_turns"])
def test_save_refuses_a_list_holding_an_item_that_is_no_word(root, name):
    """The reader leaves such a fact out, so a save that took it said "saved" of a fact no listing shows."""
    from synapt.recall import server

    said = server.recall_save(content="a fact holds listword", **{name: ["ab", 7]})
    assert said.startswith("Error") and name in said and "7" in said, said
    assert not K._knowledge_path().exists()


@pytest.mark.parametrize("name", ["tags", "source_sessions", "source_turns"])
def test_a_refused_update_leaves_the_earlier_fact_listed(root, monkeypatch, name):
    from synapt.recall import server

    monkeypatch.setenv("SYNAPT_NO_EMBED", "1")
    assert not server.recall_save(content="the target fact holds oldwords", node_id=TID).startswith("Error")
    was = K._knowledge_path().read_bytes()
    said = server.recall_save(content="the target fact holds newwords", node_id=TID, **{name: [7]})
    assert said.startswith("Error") and name in said, said
    assert K._knowledge_path().read_bytes() == was
    assert [n.content for n in K.read_nodes(K._knowledge_path())] == ["the target fact holds oldwords"]


def test_save_refuses_whatever_the_reader_would_leave_out(root):
    """An id that is no word passes every check of the arguments; the reader's own rule, asked last, refuses it."""
    from synapt.recall import server

    said = server.recall_save(content="a fact holds idword", node_id=7)
    assert said.startswith("Error: id "), said
    assert not K._knowledge_path().exists()


@pytest.mark.parametrize("stored, kept", [(["kept", 7], ["kept"]), (7, []), ("word", [])],
                         ids=["an-item-no-word", "a-number", "one-word"])
@pytest.mark.parametrize("name", ["tags", "source_sessions", "source_turns"])
def test_a_save_that_leaves_the_list_out_mends_a_stored_value_of_the_wrong_kind(root, monkeypatch, name, stored, kept):
    """A store that already holds such a value, in the file and in the index: the first is what earlier releases wrote."""
    from synapt.recall import server
    from synapt.recall.sharding import live_store_path
    from synapt.recall.storage import RecallDB

    monkeypatch.setenv("SYNAPT_NO_EMBED", "1")
    held = target(**{name: stored})
    kn = write(K._knowledge_path(), [line(held)])
    project_index_dir().mkdir(parents=True, exist_ok=True)
    db = RecallDB(live_store_path(project_index_dir()))
    try:
        db.upsert_knowledge_node(held)
        assert db.get_knowledge_node(TID)[name] == stored
    finally:
        db.close()
    assert K.read_nodes(kn) == []

    said = server.recall_save(content="the target fact holds newwords", node_id=TID)
    assert not said.startswith("Error"), said
    [shown] = K.read_nodes(kn)
    assert (shown.id, shown.content, getattr(shown, name)) == (TID, "the target fact holds newwords", kept)


def test_control_the_words_of_a_list_are_saved_as_given_and_empty_items_dropped(root):
    from synapt.recall import server

    said = server.recall_save(content="a fact holds listword", tags=["ab", "", None], source_sessions=("s1",),
                              source_turns=["s1:2"])
    assert not said.startswith("Error"), said
    [shown] = K.read_nodes(K._knowledge_path())
    assert (shown.tags, shown.source_sessions, shown.source_turns) == (["ab"], ["s1"], ["s1:2"])

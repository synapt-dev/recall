"""after= and before= bound saved knowledge the way they bound transcript chunks.

recall_search documents `after` as "Only include results from after this date". Chunks were cut by it, but a saved
knowledge node was kept unless the query classified as temporal, and then only through its valid_from/valid_until window,
which never drops a node on `after` unless valid_until is set; a node with neither passed any bound. So a search for last
week's decision returned an October node and no December chunk.

A node's date is the date of the sessions it came from (the chunk rule's own meaning: newest chunk against `after`, oldest
chunk against `before`), never created_at/updated_at, which are consolidation run-time.
"""

from __future__ import annotations

from unittest.mock import patch

from synapt.recall.core import TranscriptChunk, TranscriptIndex
from synapt.recall.server import recall_search
from synapt.recall.storage import RecallDB

WORDS = "settings focus digest orbit"
OCT = "2026-10-27T10:00:00+00:00"
DEC13 = "2026-12-13T09:00:00+00:00"
DEC15 = "2026-12-15T12:39:00+00:00"
CONSOLIDATED = "2026-12-15T23:00:00+00:00"


def _chunk(cid: str, session: str, ts: str, turn: int, text: str = "") -> TranscriptChunk:
    return TranscriptChunk(
        id=cid, session_id=session, timestamp=ts, turn_index=turn,
        user_text="What do the settings do for focus and digest?",
        assistant_text=text or "Per team. orbit reads them. Nothing else matters here.",
    )


CHUNKS = [
    _chunk("o:t0", "sess-oct", OCT, 0),
    _chunk("o:t1", "sess-oct", OCT, 1),
    _chunk("d:t0", "sess-dec", DEC15, 0, "The pilot now covers two teams, ours and orbit; settings focus digest are read per team."),
    _chunk("s:t0", "sess-str", DEC13, 0),   # one session that STRADDLES a bound of 2026-12-14:
    _chunk("s:t1", "sess-str", DEC15, 1),   # its first chunk is before it and its last chunk is after it
]


def _node(node_id: str, tag: str, sessions: list[str], created: str = OCT, updated: str = OCT, **extra) -> dict:
    node = {
        "id": node_id, "content": f"orbit settings focus digest fact {tag}.", "category": "decision",
        "confidence": 0.9, "status": "active", "created_at": created, "updated_at": updated,
        "source_sessions": sessions, "tags": [],
    }
    node.update(extra)
    return node


NODES = [
    _node("k-old", "from October", ["sess-oct"]),
    _node("k-new", "from December", ["sess-dec"], DEC15, DEC15),
    # consolidation re-touched an October fact on 12-15: updated_at is inside any December window, its evidence is not
    _node("k-retouched", "re-touched", ["sess-oct"], OCT, CONSOLIDATED),
    _node("k-straddle", "straddling session", ["sess-str"]),
    _node("k-mixed", "October and December sessions", ["sess-oct", "sess-dec"]),
    _node("k-undated", "no sources at all", [], "", ""),
    _node("k-unresolved", "source session pruned", ["sess-gone"]),
]


def _index(tmp_path, nodes=NODES) -> TranscriptIndex:
    db = RecallDB(tmp_path / "recall.db")
    db.save_chunks(CHUNKS)
    db.save_knowledge_nodes(nodes)
    return TranscriptIndex(list(CHUNKS), use_embeddings=False, cache_dir=tmp_path, db=db)


def _ids(index, **kw) -> set[str]:
    return {n["id"] for n in index._search_knowledge(WORDS, max_results=20, **kw)}


# Row 1 (red on dev): after= drops a node whose newest evidence is before it, keeps one inside the window.
def test_after_drops_nodes_whose_evidence_is_older_than_the_bound(tmp_path) -> None:
    ids = _ids(_index(tmp_path), after="2026-12-14")

    assert "k-old" not in ids
    assert "k-new" in ids


# Row 2 (red on dev): An October fact consolidation re-touched on 12-15 has updated_at inside the window and
# evidence outside it: it must NOT come back. (Dating a node by updated_at fails here.)
def test_a_retouched_old_fact_is_judged_by_its_sessions_not_its_updated_at(tmp_path) -> None:
    ids = _ids(_index(tmp_path), after="2026-12-14")

    assert "k-retouched" not in ids


# Row 3 (a pin, green on dev too; it is what the min/max-swap mutant turns red): the straddle row.
def test_a_session_that_straddles_the_bound_keeps_the_node(tmp_path) -> None:
    ids = _ids(_index(tmp_path), after="2026-12-14")

    assert "k-straddle" in ids   # one chunk before after=, one after it: the newest is inside, so it stays
    assert "k-mixed" in ids      # one October session, one December session: the newest is inside


# Row 4 (red on dev): before= drops a node whose OLDEST evidence is at or after it.
def test_before_drops_nodes_whose_oldest_evidence_is_at_or_after_the_bound(tmp_path) -> None:
    ids = _ids(_index(tmp_path), before="2026-11-15")

    assert "k-new" not in ids
    assert "k-straddle" not in ids   # oldest chunk 12-13 is after 11-15
    assert "k-old" in ids
    assert "k-mixed" in ids          # its October session is before the bound


# Row 5 (red on dev): both bounds together.
def test_after_and_before_together(tmp_path) -> None:
    ids = _ids(_index(tmp_path), after="2026-10-20", before="2026-11-15")

    assert {"k-old", "k-retouched", "k-mixed"} <= ids
    assert "k-new" not in ids
    assert "k-straddle" not in ids


# Row 6 (pin): a node with no source session is kept, and so is one whose session resolves to no chunk (chronology
# unknown is not excluded). The second is ids present, no chunk.
def test_unknown_chronology_is_kept_not_dropped(tmp_path) -> None:
    ids = _ids(_index(tmp_path), after="2026-12-14")

    assert "k-undated" in ids
    assert "k-unresolved" in ids


# Row 7 (pin): no bound, every node comes back.
def test_no_bound_returns_every_node(tmp_path) -> None:
    ids = _ids(_index(tmp_path))

    assert ids == {n["id"] for n in NODES}


# Row 8 (red on dev): a control, a bound later than everything saved.
def test_a_future_bound_returns_no_node_with_dated_evidence(tmp_path) -> None:
    ids = _ids(_index(tmp_path), after="2026-12-20")

    assert ids <= {"k-undated", "k-unresolved"}


# Row 9 (red on dev): the validity window now bounds nodes for every intent, not only temporal ones. The node has no
# valid_until (so the existing expiry skip cannot drop it) and no sources (so only the validity window can).
def test_a_validity_window_that_misses_the_bound_drops_the_node_for_any_intent(tmp_path) -> None:
    later = _node("k-later", "valid from December", [], "", "", valid_from="2026-12-01")
    ids = _ids(_index(tmp_path, NODES + [later]), before="2026-11-15")

    assert "k-later" not in ids


# Row 10 (behaviour change, named): a temporal query with a bound now also drops by sources.
def test_a_temporal_query_with_a_bound_also_drops_by_sources(tmp_path) -> None:
    index = _index(tmp_path)
    ids = {n["id"] for n in index._search_knowledge(WORDS, max_results=20, intent="temporal", after="2026-12-14")}

    assert "k-old" not in ids
    assert "k-new" in ids


# Row 11 (red on dev): the user-reported shape end to end through the tool.
def test_recall_search_after_returns_the_december_turn_and_no_older_node(tmp_path) -> None:
    index = _index(tmp_path)

    with (
        patch("synapt.recall.server._get_index", return_value=index),
        patch("synapt.recall.server.project_index_dir", return_value=None),
        patch("synapt.recall.server._query_freshness_line", return_value="Freshness: NOT_BOUND test"),
    ):
        result = recall_search(WORDS, after="2026-12-14")

    assert "The pilot now covers two teams" in result   # the December chunk
    assert "fact from October." not in result
    assert "fact re-touched." not in result
    assert "fact from December." in result


# Row 12 (red before the widening): older nodes that outrank the in-window one must not fill the cut. Six October nodes
# repeat the query words (higher bm25); one December node mentions them once. max_results=2 makes the plain top-2x cut
# four hits, all October, so the December node never reaches the date rule.
def test_old_nodes_that_outrank_a_new_one_do_not_crowd_it_out_of_the_cut(tmp_path) -> None:
    crowd = [
        _node(f"k-crowd{i}", "x", ["sess-oct"], content=f"settings focus digest orbit settings focus digest orbit settings focus digest orbit {i}")
        for i in range(6)
    ]
    new = _node("k-late", "late", ["sess-dec"], DEC15, DEC15, content="settings focus digest orbit once, in December and a long tail of other words to lower its score")
    index = _index(tmp_path, crowd + [new])

    ids = {n["id"] for n in index._search_knowledge(WORDS, max_results=2, after="2026-12-14")}

    assert ids == {"k-late"}

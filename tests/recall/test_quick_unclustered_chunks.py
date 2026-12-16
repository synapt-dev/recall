"""recall_quick finds a transcript chunk that belongs to no cluster, and its miss line is only printed after chunks were searched.

A fresh index has chunks and no clusters and no saved knowledge. recall_quick runs at depth "concise", which searches clusters
and saved knowledge; its chunk fallback maps a matching chunk UP to a parent cluster, so a chunk with no cluster is invisible.
The call returned empty and printed "No prior keyword match found ... Proceeding fresh is reasonable", while a plain keyword
search of the same chunks found the turn.
"""

from __future__ import annotations

from unittest.mock import patch

from synapt.recall.core import TranscriptChunk, TranscriptIndex
from synapt.recall.server import _recall_quick_impl, recall_quick
from synapt.recall.storage import RecallDB

PHRASE = "zebrafish quarantine protocol"
ABSENT = "xylophone marsupial zzzznonexistent"
TS = "2026-12-10T10:00:00+00:00"


def _chunks() -> list[TranscriptChunk]:
    return [
        TranscriptChunk(
            id="sess1:t0", session_id="sess1", timestamp=TS, turn_index=0,
            user_text="We need a protocol for the zebrafish quarantine tanks before the lab move.",
            assistant_text="The zebrafish quarantine protocol: isolate new fish for fourteen days, test water daily.",
        ),
        TranscriptChunk(
            id="sess1:t1", session_id="sess1", timestamp=TS, turn_index=1,
            user_text="What about the feeding schedule for the tanks?",
            assistant_text="Feed twice a day with brine shrimp.",
        ),
        TranscriptChunk(
            id="sess1:t2", session_id="sess1", timestamp=TS, turn_index=2,
            user_text="Write the checklist for moving the tanks to the new lab.",
            assistant_text="Checklist: drain a third of each tank, transfer fish in labeled bags.",
        ),
    ]


def _index(tmp_path, *, knowledge=None, clusters=None) -> TranscriptIndex:
    """A real index over a real RecallDB: chunks saved (so keyword search sees them), no clusters and no knowledge unless given."""
    chunks = _chunks()
    db = RecallDB(tmp_path / "recall.db")
    db.save_chunks(chunks)
    if knowledge:
        db.save_knowledge_nodes(knowledge)
    if clusters:
        db.save_clusters(*clusters)
    return TranscriptIndex(chunks, use_embeddings=False, cache_dir=tmp_path, db=db)


def _quick(index, query, fn=recall_quick):
    with (
        patch("synapt.recall.server._get_index", return_value=index),
        patch("synapt.recall.server.project_index_dir", return_value=None),
        patch("synapt.recall.server._query_freshness_line", return_value="Freshness: NOT_BOUND test"),
    ):
        return fn(query)


def _chunk_keyword_search_spy(index):
    """Wrap the one call that keyword-searches raw chunks, so a row can say whether it ran."""
    return patch.object(index._db, "fts_search", wraps=index._db.fts_search)


# Row 1 (red on dev): the bug itself.
def test_a_chunk_with_no_cluster_is_found_by_quick(tmp_path) -> None:
    index = _index(tmp_path)

    result = _quick(index, PHRASE)

    assert "No prior keyword match found" not in result
    assert "Proceeding fresh" not in result
    assert "isolate new fish for fourteen days" in result  # words only the chunk holds, never the query


# Row 2 (red on dev): the miss line is true when it is printed.
def test_the_miss_line_is_printed_only_after_chunks_were_keyword_searched(tmp_path) -> None:
    index = _index(tmp_path)

    with _chunk_keyword_search_spy(index) as spy:
        result = _quick(index, ABSENT)

    assert spy.called, "the miss said a keyword check ran over the chunks, but no chunk search ran"
    assert f"No prior keyword match found for '{ABSENT}'" in result
    assert "searched 1 session across 3 indexed chunks" in result
    assert "Proceeding fresh is reasonable after this keyword check." in result


# Row 2b (red on dev): the hook's path does not retry, so its miss must not claim a keyword check of chunks.
def test_the_no_retry_path_does_not_claim_it_searched_chunks(tmp_path) -> None:
    index = _index(tmp_path)

    result = _quick(index, ABSENT, fn=lambda q: _recall_quick_impl(q, semantic_fallback=False))

    assert "Proceeding fresh is reasonable after this keyword check." not in result
    assert "raw transcript chunks were not searched" in result
    assert "keyword check searched" not in result
    assert "the index holds 1 session across 3 indexed chunks" in result  # the size of the index stays; only the claim changes


# Row 2c (red on dev): the retry is a chunk search and must queue no second round of contradictions.
def test_the_retry_is_a_full_lookup_that_detects_no_contradictions(tmp_path) -> None:
    index = _index(tmp_path)

    with patch.object(index, "lookup", wraps=index.lookup) as spy:
        _quick(index, ABSENT)

    depths = [c.kwargs.get("depth") for c in spy.call_args_list]
    assert depths == ["concise", "full"], depths
    assert spy.call_args_list[0].kwargs.get("detect_contradictions") is True
    assert spy.call_args_list[1].kwargs.get("detect_contradictions") is False


# Row 3 (pin): a saved-knowledge hit answers as before and the chunk retry does not run.
def test_a_knowledge_hit_answers_without_the_chunk_retry(tmp_path) -> None:
    node = {
        "id": "k1", "content": "Quarantine rule: new zebrafish stay isolated for fourteen days.",
        "category": "fact", "confidence": 0.9, "status": "active",
        "created_at": TS, "updated_at": TS, "source_sessions": ["sess1"],
    }
    index = _index(tmp_path, knowledge=[node])

    with _chunk_keyword_search_spy(index) as spy:
        result = _quick(index, PHRASE)

    assert "isolated for fourteen days" in result
    assert "No prior keyword match found" not in result
    assert not spy.called, "a concise answer must not be followed by a second, chunk-level search"


# Row 4 (pin): a cluster hit answers as before and the chunk retry does not run.
def test_a_cluster_hit_answers_without_the_chunk_retry(tmp_path) -> None:
    clusters = (
        [{
            "cluster_id": "clust-zebra001", "topic": "zebrafish quarantine protocol", "cluster_type": "topic",
            "session_ids": ["sess1"], "branch": None, "date_start": TS, "date_end": TS, "chunk_count": 1,
            "status": "active", "created_at": TS, "updated_at": TS,
        }],
        [("clust-zebra001", "sess1:t0", TS)],
    )
    index = _index(tmp_path, clusters=clusters)

    with _chunk_keyword_search_spy(index) as spy:
        result = _quick(index, PHRASE)

    assert "zebrafish quarantine protocol" in result
    assert "No prior keyword match found" not in result
    assert not spy.called, "a concise answer must not be followed by a second, chunk-level search"


# Row 5: in production _get_index returns two DIFFERENT objects, a keyword one and an
# embeddings-enabled one. The retry must land on the keyword one, so the query is never embedded a second time.
def test_the_retry_lands_on_the_keyword_index_not_the_semantic_one(tmp_path) -> None:
    (tmp_path / "kw").mkdir()
    (tmp_path / "sem").mkdir()
    kw = _index(tmp_path / "kw")
    sem = _index(tmp_path / "sem")

    def get_index(use_embeddings=False):
        return sem if use_embeddings else kw

    def depths(spy):
        return [c.kwargs.get("depth") for c in spy.call_args_list]

    with (
        patch.object(kw, "lookup", wraps=kw.lookup) as kw_spy,
        patch.object(sem, "lookup", wraps=sem.lookup) as sem_spy,
        patch("synapt.recall.server._get_index", side_effect=get_index),
        patch("synapt.recall.server.project_index_dir", return_value=None),
        patch("synapt.recall.server._query_freshness_line", return_value="Freshness: NOT_BOUND test"),
    ):
        recall_quick(ABSENT)

    assert depths(kw_spy) == ["concise", "full"], depths(kw_spy)
    assert depths(sem_spy) == ["concise"], depths(sem_spy)

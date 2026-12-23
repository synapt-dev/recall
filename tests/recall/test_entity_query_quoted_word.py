"""A question that names someone and holds a word with a full stop runs the entity step of the search."""
import pytest

from synapt.recall.core import TranscriptChunk
from synapt.recall.storage import RecallDB, _build_entity_anchored_query, _escape_fts_tokens


@pytest.mark.parametrize("question", ["notes.md", "plan notes.md", "a_b", "C++", "near"])
def test_the_entity_query_takes_words_that_are_quoted_already(tmp_path, question):
    db = RecallDB(tmp_path / "recall.db")
    try:
        db.save_chunks([TranscriptChunk(
            id="s1:t0", session_id="s1", timestamp="2026-03-01T10:00:00Z", turn_index=0,
            user_text="Caroline wrote notes.md and a_b in C++ near noon", assistant_text="",
        )])
        words = _escape_fts_tokens(question)
        assert any(word.startswith('"') for word in words)
        assert len(db.fts_search_raw(_build_entity_anchored_query(["caroline"], words))) == 1
    finally:
        db.close()

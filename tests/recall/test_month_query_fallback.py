"""A query that names a month must not come back empty, and must not point at a month in the future.

Found by a LongMemEval run: every chunk of a store was stamped 2023-04-26 and the question "How many fun
runs did I miss in March due to work commitments?" returned an empty string, because lookup turned the
month into a hard date filter on the chunk timestamp and no chunk was stamped March. A second question
asked on 2024-01-10 about "in December" got a range in December 2024, a month that had not happened.

Rows: Y1..Y2 pin how a bare month resolves against `now`; E1..E4 pin what lookup does when the range that
the QUERY produced matches nothing (the range is dropped, and the answer says so); an explicit range from
the caller is never dropped.
"""

from datetime import datetime, timezone

from synapt.recall.core import TranscriptChunk, TranscriptIndex
from synapt.recall.hybrid import extract_temporal_range


def _now(y, m, d):
    return datetime(y, m, d, 12, 0, 0, tzinfo=timezone.utc)


# --- the year a bare month resolves to --------------------------------------------------------------

def test_Y1_a_bare_month_later_than_now_means_the_most_recent_past_one():
    after, before = extract_temporal_range("faith-related activities in December", now=_now(2024, 1, 10))
    assert (after, before) == ("2023-12-01", "2024-01-01"), (after, before)
    # controls: the current month, an earlier month, and an explicit year are not moved
    assert extract_temporal_range("in December", now=_now(2026, 12, 15)) == ("2026-12-01", "2027-01-01")
    assert extract_temporal_range("in March", now=_now(2026, 12, 15)) == ("2026-03-01", "2026-04-01")
    assert extract_temporal_range("in December 2025", now=_now(2024, 1, 10)) == ("2025-12-01", "2026-01-01")
    # since and before follow the same resolution
    assert extract_temporal_range("since November", now=_now(2024, 1, 10)) == ("2023-11-01", None)
    assert extract_temporal_range("before November", now=_now(2024, 1, 10)) == (None, "2023-11-01")


def test_Y2_between_months_shifts_by_its_start_month_and_keeps_the_wrap():
    # start month later than now: the whole span moves back one year
    assert extract_temporal_range("between November and February", now=_now(2024, 1, 10)) == (
        "2023-11-01", "2024-03-01")
    # start month not later than now: unchanged (the existing March-to-June case at now = 2026-03-10)
    assert extract_temporal_range("between March and June", now=_now(2026, 3, 10)) == ("2026-03-01", "2026-07-01")


# --- lookup, a range the query produced that matches nothing -----------------------------------------

_STAMP = "2023-04-26T12:00:00Z"


def _index():
    chunks = [
        TranscriptChunk(
            id=f"s{i}:t0", session_id=f"session-{i:03d}", timestamp=_STAMP, turn_index=0,
            user_text=text, assistant_text="noted",
        )
        for i, text in enumerate([
            "I had to skip the Saturday fun run because of a work deadline",
            "I missed another fun run when work ran late",
            "the weather was fine and I cooked pasta",
        ])
    ]
    return TranscriptIndex(chunks)


QUERY = "How many fun runs did I miss in March due to work commitments?"


def test_E1_a_month_that_matches_no_chunk_returns_the_best_matches_and_says_so():
    ctx = _index().lookup(QUERY, max_chunks=5, max_tokens=2000, now=_now(2023, 4, 26))
    assert ctx, "the answer must not be empty"
    assert "fun run" in ctx
    assert "No memories dated March" in ctx.splitlines()[0], ctx[:200]


def test_E1b_the_diagnostics_carry_the_dropped_range():
    index = _index()
    index.lookup(QUERY, max_chunks=5, max_tokens=2000, now=_now(2023, 4, 26))
    diag = index._last_diagnostics
    assert diag is not None and getattr(diag, "date_filter_dropped", None) == ("2023-03-01", "2023-04-01"), diag


def test_E2_a_range_the_caller_gave_that_matches_nothing_stays_empty():
    ctx = _index().lookup(QUERY, max_chunks=5, max_tokens=2000, after="2023-03-01", before="2023-04-01",
                          now=_now(2023, 4, 26))
    assert ctx == "", ctx[:200]


def test_E3_a_month_that_matches_some_chunks_still_filters():
    index = _index()
    ctx = index.lookup(QUERY, max_chunks=5, max_tokens=2000, now=_now(2023, 5, 3))  # "March" -> 2023-03, none
    assert "No memories dated March" in ctx  # control that the row 1 case is the empty one here
    ctx2 = index.lookup("How many fun runs did I miss in April?", max_chunks=5, max_tokens=2000,
                        now=_now(2023, 5, 3))
    assert "fun run" in ctx2 and "No memories dated" not in ctx2, ctx2[:200]


def test_E4_the_fallback_answer_is_the_same_on_a_second_call():
    index = _index()
    first = index.lookup(QUERY, max_chunks=5, max_tokens=2000, now=_now(2023, 4, 26))
    second = index.lookup(QUERY, max_chunks=5, max_tokens=2000, now=_now(2023, 4, 26))
    assert first == second and "No memories dated March" in second
    assert getattr(index._last_diagnostics, "date_filter_dropped", None) == ("2023-03-01", "2023-04-01")

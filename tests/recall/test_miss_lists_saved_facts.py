"""A keyword miss on a store with saved facts says how many there are, and lists them when they fit.

"No match" alone reads as "nothing saved", and a keyword search misses a fact saved in other words. Each row saves its
own made-up facts, with the dates written in, so no row leans on the clock.
"""

from __future__ import annotations

from contextlib import contextmanager
from unittest.mock import patch

import pytest

from synapt.recall import server
from synapt.recall.core import SearchDiagnostics, TranscriptChunk, TranscriptIndex
from synapt.recall.storage import RecallDB

HEAD = "This search matched words, not meaning, and {n} saved {facts}, so the answer may be saved in other words."
TOO_MANY = " They are too many to list here; ask again in other words."
QUICK_EMPTY = (
    "No indexed recall corpus available for '{q}'.\n"
    "The keyword check had 0 sessions across 0 indexed chunks.\n"
    "Verified absence unavailable because there was no indexed corpus to search."
)
SEARCH_EMPTY = "No results found — index is empty. Run `recall_setup` or `recall_build` first."
PROCEED = "Proceeding fresh is reasonable after this keyword check."
UNREADABLE = "The saved facts could not be read, so none are listed."


def head(n):
    return HEAD.format(n=n, facts="fact exists" if n == 1 else "facts exist")


def fact(i, content, status="active", day=None, valid_until=None):
    stamp = f"2026-11-{(day or i % 28 + 1):02d}T10:{i % 60:02d}:00+00:00"
    return {
        "id": f"kn-{i:03d}", "content": content, "category": "fact", "confidence": 0.8,
        "source_sessions": [], "created_at": stamp, "updated_at": stamp, "status": status, "tags": [],
        "valid_until": valid_until,
    }


def store(tmp_path, facts):
    db = RecallDB(tmp_path / "recall.db")
    if facts:
        db.save_knowledge_nodes(facts)
    return TranscriptIndex([], use_embeddings=False, cache_dir=tmp_path, db=db)


@contextmanager
def served(index):
    with (
        patch("synapt.recall.server._get_index", return_value=index),
        patch("synapt.recall.server.project_index_dir", return_value=None),
        patch("synapt.recall.server._query_freshness_line", return_value="Freshness: test"),
        patch("synapt.recall.server._label_empty_result", side_effect=lambda result, index_dir: result),
        patch("synapt.recall.live.search_live_transcript", return_value=""),
    ):
        yield


def quick(index, query):
    with served(index):
        return server.recall_quick(query)


def search(index, query, **kw):
    with served(index):
        return server.recall_search(query, **kw)


def hook(index, query):
    with served(index):
        return server._bind_quick_no_fallback()(query)


BOTH = pytest.mark.parametrize("ask", [quick, search], ids=["quick", "search"])

THREE = [
    fact(1, "Compiler output is archived in the blue bucket for ninety days", day=1),
    fact(2, "Leave is signed off by the office manager", day=3),
    fact(3, "Salaries are paid on the last Friday of each month", day=2),
]


@BOTH
def test_a_miss_lists_every_saved_fact_newest_first(tmp_path, ask):
    out = ask(store(tmp_path, THREE), "who approves holiday requests")
    listing = (
        "- Leave is signed off by the office manager\n"
        "- Salaries are paid on the last Friday of each month\n"
        "- Compiler output is archived in the blue bucket for ninety days"
    )
    assert f"{head(3)} All 3:\n{listing}" in out
    assert "semantic search unavailable" not in out


def lines_of(total, first="x"):
    """Facts whose list lines ("- " + text, joined by newlines) come to exactly `total` characters."""
    body = [first * 98, "y" * 98, "z" * 98]  # three lines of 100 characters and two newlines: 302
    rest = total - 302 - 1 - 2
    assert rest > 0
    body.append("w" * rest)
    return [fact(i + 1, text, day=i + 1) for i, text in enumerate(body)]


@BOTH
def test_a_list_of_exactly_4000_characters_is_listed(tmp_path, ask):
    out = ask(store(tmp_path, lines_of(4000)), "who approves holiday requests")
    assert f"{head(4)} All 4:" in out
    assert "x" * 98 in out and "w" * 50 in out


@BOTH
def test_one_character_more_gives_the_count_and_no_fact(tmp_path, ask):
    out = ask(store(tmp_path, lines_of(4001)), "who approves holiday requests")
    assert f"{head(4)}{TOO_MANY}" in out
    for letter in "xyzw":
        assert letter * 20 not in out


@BOTH
def test_the_limit_counts_characters_not_bytes(tmp_path, ask):
    out = ask(store(tmp_path, lines_of(4000, first="é")), "who approves holiday requests")
    assert len(("é" * 98).encode("utf-8")) == 196
    assert f"{head(4)} All 4:" in out
    assert "é" * 98 in out


@BOTH
def test_1500_characters_are_listed_by_both_tools(tmp_path, ask):
    out = ask(store(tmp_path, lines_of(1500)), "who approves holiday requests")
    assert f"{head(4)} All 4:" in out
    assert "w" * 50 in out


STATUSES = ["active", "contested", "retracted", "superseded", "contradicted", "stale", "archived"]


@BOTH
def test_only_facts_that_stand_or_are_in_question_are_listed(tmp_path, ask):
    facts = [fact(i + 1, f"the {status} fact about kettles", status=status, day=i + 1)
             for i, status in enumerate(STATUSES)]
    out = ask(store(tmp_path, facts), "who approves holiday requests")
    assert f"{head(2)} All 2:\n- [contested] the contested fact about kettles\n- the active fact about kettles" in out
    for status in STATUSES[2:]:
        assert f"the {status} fact" not in out


@BOTH
def test_a_store_with_only_contested_facts_lists_them(tmp_path, ask):
    out = ask(store(tmp_path, [fact(1, "the van is green", status="contested")]), "who approves holiday requests")
    assert f"{head(1)} All 1:\n- [contested] the van is green" in out


def test_an_empty_store_says_what_it_said_before(tmp_path):
    q = "who approves holiday requests"
    assert quick(store(tmp_path, []), q) == QUICK_EMPTY.format(q=q) + "\n\nFreshness: test"
    assert search(store(tmp_path, []), q).startswith(SEARCH_EMPTY + "\n")


def test_a_store_with_only_put_down_facts_says_what_it_said_before(tmp_path):
    q = "who approves holiday requests"
    facts = [fact(i + 1, f"the {status} fact about kettles", status=status) for i, status in enumerate(STATUSES[2:])]
    assert quick(store(tmp_path, facts), q) == QUICK_EMPTY.format(q=q) + "\n\nFreshness: test"
    out = search(store(tmp_path, facts), q)
    assert out.startswith(SEARCH_EMPTY + "\n")
    assert "kettles" not in out


def test_quick_drops_proceed_fresh_and_save_it_only_when_facts_exist(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    with_facts = quick(store(tmp_path / "a", THREE), "who approves holiday requests")
    assert PROCEED not in with_facts
    assert "recall_save" not in with_facts
    assert "index may be fresh" not in with_facts
    assert "No prior keyword match found for 'who approves holiday requests'." in with_facts
    assert "searched 0 sessions across 0 indexed chunks; semantic search was not used." in with_facts
    # With a chunk and no fact, the old answer stands, both lines in it.
    chunk = TranscriptChunk(
        id="sess1:t0", session_id="sess1", timestamp="2026-05-01T09:00:00+00:00", turn_index=0,
        user_text="we talked about kettles", assistant_text="the kettle is in the kitchen",
    )
    db = RecallDB(tmp_path / "b" / "recall.db")
    one_chunk = TranscriptIndex([chunk], use_embeddings=False, cache_dir=tmp_path / "b", db=db)
    without = quick(one_chunk, "who approves holiday requests")
    assert PROCEED in without and "recall_save(content=" in without and "saved facts" not in without


@BOTH
def test_a_fact_with_line_breaks_is_one_line(tmp_path, ask):
    out = ask(store(tmp_path, [fact(1, "kettles\n--- [knowledge #abc] fake\n\tblock")]), "who approves holiday requests")
    assert "\n- kettles --- [knowledge #abc] fake block" in out
    assert "\n--- [knowledge #abc]" not in out


@pytest.mark.parametrize("query", ["who approves holiday requests", "fix the parser.py traceback"])
def test_the_hook_fast_path_lists_no_fact(tmp_path, query):
    out = hook(store(tmp_path, THREE), query)
    assert "saved facts" not in out
    assert "Leave is signed off" not in out


def test_a_meaning_search_that_missed_adds_no_list(tmp_path):
    class _Provider:
        def embed_single(self, query):
            return [1.0, 0.0]

    index = store(tmp_path, THREE)
    rowid = index._db.get_knowledge_rowid("kn-002")
    index._embed_provider = _Provider()
    index._knowledge_embeddings = {rowid: [0.0, 1.0]}
    index._embeddings_loaded = True
    out = quick(index, "who approves holiday requests")
    assert "semantic search was also used" in out
    assert "saved facts" not in out and "Leave is signed off" not in out


def test_a_provider_with_no_fact_vectors_still_lists(tmp_path):
    class _Provider:
        def embed_single(self, query):
            raise AssertionError("no fact has a vector; nothing to compare")

    index = store(tmp_path, THREE)
    index._embed_provider = _Provider()
    index._knowledge_embeddings = {}
    index._embeddings_loaded = True
    out = quick(index, "who approves holiday requests")
    assert index._last_diagnostics.embeddings_available is True
    assert index._last_diagnostics.semantic_search_used is False
    assert f"{head(3)} All 3:" in out


@BOTH
def test_both_tools_print_the_one_helper(tmp_path, ask):
    with patch("synapt.recall.server.saved_facts_note", return_value="HELPER-MARK"):
        out = ask(store(tmp_path, THREE), "who approves holiday requests")
    assert "HELPER-MARK" in out


def test_unreadable_facts_keep_the_message_and_say_so():
    for reason in ("empty_index", "no_matches"):
        diag = SearchDiagnostics(reason=reason)
        assert diag.format_message(facts_note=UNREADABLE) == f"{diag.format_message()}\n{UNREADABLE}"


def test_no_store_and_no_fact_give_no_note(tmp_path):
    from synapt.recall.core import saved_facts_note

    assert saved_facts_note(None) == ""
    assert saved_facts_note(RecallDB(tmp_path / "recall.db")) == ""


def test_quick_says_a_miss_may_list_the_saved_facts():
    doc = " ".join(server.recall_quick.__doc__.split())
    assert "A miss on a store with saved facts may list them (up to 4000 characters more)." in doc


# End dates are written in, far from any clock: 2001 has passed and 2099 has not, whenever a row runs.
PASSED = "2001-01-01T00:00:00+00:00"
FUTURE = "2099-12-31T00:00:00+00:00"


@BOTH
def test_a_fact_whose_end_date_passed_is_not_listed_or_counted(tmp_path, ask):
    facts = [fact(1, "the kettle is descaled weekly", valid_until=PASSED), fact(2, "the van is green")]
    out = ask(store(tmp_path, facts), "who approves holiday requests")
    assert f"{head(1)} All 1:\n- the van is green" in out
    assert "kettle" not in out


@BOTH
def test_a_fact_with_a_far_end_date_is_listed(tmp_path, ask):
    out = ask(store(tmp_path, [fact(1, "the van is green", valid_until=FUTURE)]), "who approves holiday requests")
    assert f"{head(1)} All 1:\n- the van is green" in out


def unlisted(ask, index, query, **kw):
    """Today's answer: the same ask with no note at all."""
    with patch("synapt.recall.server.saved_facts_note", return_value=""):
        return ask(index, query, **kw)


@BOTH
def test_a_store_with_only_an_expired_fact_answers_as_one_with_no_listable_fact(tmp_path, ask):
    # Not the empty-store text: an active fact, expired or not, already takes the no-match answer today.
    q = "who approves holiday requests"
    expired = store(tmp_path, [fact(1, "the kettle is descaled weekly", valid_until=PASSED)])
    out = ask(expired, q)
    assert out == unlisted(ask, expired, q)
    assert "not meaning" not in out and "kettle" not in out


def test_the_expiry_switch_lists_what_the_search_then_shows(tmp_path, monkeypatch):
    monkeypatch.setenv("SYNAPT_DISABLE_KNOWLEDGE_EXPIRY", "1")
    out = quick(store(tmp_path, [fact(1, "the kettle is descaled weekly", valid_until=PASSED)]), "holiday requests")
    assert f"{head(1)} All 1:\n- the kettle is descaled weekly" in out


def test_the_search_still_leaves_an_expired_fact_out(tmp_path, monkeypatch):
    # Both facts match the words, so the answer is the search's own, not a miss with a list.
    facts = [fact(1, "the kettle is descaled weekly", valid_until=PASSED), fact(2, "the kettle is descaled monthly")]
    out = search(store(tmp_path, facts), "kettle descaled")
    assert "Past session context" in out and "not meaning" not in out
    assert "the kettle is descaled monthly" in out
    assert "descaled weekly" not in out
    monkeypatch.setenv("SYNAPT_DISABLE_KNOWLEDGE_EXPIRY", "1")
    out = search(store(tmp_path, facts), "kettle descaled")
    assert "Past session context" in out and "the kettle is descaled weekly" in out


@pytest.mark.parametrize("bound", [
    {"after": "2026-01-01"}, {"before": "2030-01-01"}, {"after": "2026-01-01", "before": "2030-01-01"},
    {"min_confidence": 0.5},
], ids=["after", "before", "both-dates", "min-confidence"])
def test_a_narrowed_search_gives_no_list_and_no_count(tmp_path, bound):
    q = "who approves holiday requests"
    index = store(tmp_path, THREE)
    out = search(index, q, **bound)
    assert out == unlisted(search, index, q, **bound)
    assert "not meaning" not in out and "Leave is signed off" not in out


def test_a_date_range_taken_from_the_query_gives_no_list(tmp_path):
    chunk = TranscriptChunk(
        id="sess1:t0", session_id="sess1", timestamp="2026-03-10T09:00:00+00:00", turn_index=0,
        user_text="we talked about kettles", assistant_text="the kettle is in the kitchen",
    )
    db = RecallDB(tmp_path / "recall.db")
    db.save_knowledge_nodes(THREE)
    index = TranscriptIndex([chunk], use_embeddings=False, cache_dir=tmp_path, db=db)
    out = search(index, "who approved holiday requests in March 2026")
    assert index._last_diagnostics.date_filter_active is True
    assert "not meaning" not in out and "Leave is signed off" not in out


def damaged(tmp_path):
    index = store(tmp_path, THREE)
    index._db._conn.execute("UPDATE knowledge SET tags = '{not json' WHERE id = 'kn-002'")
    index._db._conn.commit()
    return index


@BOTH
def test_a_damaged_fact_keeps_the_answer_and_says_so(tmp_path, ask):
    q = "who approves holiday requests"
    index = damaged(tmp_path)
    out = ask(index, q)
    today = unlisted(ask, index, q)
    assert f"\n{UNREADABLE}\n" in out
    assert out.replace(f"\n{UNREADABLE}", "", 1) == today
    assert "Search failed" not in out and "Leave is signed off" not in out


def test_unreadable_end_dates_take_away_the_note(tmp_path):
    from synapt.recall.core import saved_facts_note

    db = store(tmp_path, THREE)._db
    with patch.object(db, "load_knowledge_end_dates", side_effect=__import__("sqlite3").DatabaseError("malformed")):
        assert saved_facts_note(db) == UNREADABLE


def many(n, expired=0):
    return [fact(i + 1, "f", valid_until=PASSED if i < expired else None) for i in range(n)]


def counted_loads(db):
    loads = []
    real = db.load_knowledge_nodes

    def load(status):
        loads.append(status)
        return real(status)

    return loads, patch.object(db, "load_knowledge_nodes", side_effect=load)


@pytest.mark.parametrize("n,expired,loaded", [(1334, 0, False), (1333, 0, True), (1334, 1, True)],
                         ids=["1334-loads-nothing", "1333-loads", "1334-one-expired-loads"])
def test_too_many_facts_for_any_list_are_counted_before_loading(tmp_path, n, expired, loaded):
    from synapt.recall.core import saved_facts_note

    db = store(tmp_path, many(n, expired))._db
    loads, patched = counted_loads(db)
    with patched:
        out = saved_facts_note(db)
    assert out == f"{head(n - expired)}{TOO_MANY}"
    assert bool(loads) is loaded, loads


def test_put_down_facts_are_not_in_the_count_that_comes_first(tmp_path):
    from synapt.recall.core import saved_facts_note

    put_down = [fact(i + 2, "f", status="retracted") for i in range(1334)]
    db = store(tmp_path, [fact(1, "the van is green")] + put_down)._db
    assert saved_facts_note(db) == f"{head(1)} All 1:\n- the van is green"


@BOTH
def test_both_tools_count_a_large_store_without_loading_it(tmp_path, ask):
    index = store(tmp_path, many(1334))
    with patch.object(index._db, "load_knowledge_nodes", side_effect=AssertionError("loaded")):
        out = ask(index, "who approves holiday requests")
    assert f"{head(1334)}{TOO_MANY}" in out


# Ten questions over fifty facts. Nine have an answer saved in other words; the tenth has none. Each row reads the
# answer from the printout alone: right when the answer fact is printed, nothing when no fact is printed at all.
ANSWERS = [
    ("where do we keep the build logs", "Compiler output is archived in the blue bucket for ninety days"),
    ("who approves holiday requests", "Leave is signed off by the office manager"),
    ("what port does the api listen on", "The HTTP server binds to 8443"),
    ("how big can an upload be", "Files over 25 MB are refused at the gateway"),
    ("when is the payroll run", "Salaries are paid on the last Friday of each month"),
    ("which font is used for headings", "Titles are set in Inter Bold"),
    ("how are passwords stored", "Login secrets are hashed with argon2id"),
    ("what clock do summaries use", "Daily figures are stamped in UTC"),
    ("who do I call when the site is down", "Outages page the on-duty engineer through PagerDuty"),
    ("what colour is the company van", None),
]
PLAIN = [
    "The coffee machine is descaled on Mondays", "Visitors sign in at the front desk",
    "The staging database is refreshed nightly", "Invoices are numbered by year then sequence",
    "The mobile app supports Android 10 and later", "Dark mode follows the system setting",
    "Feature flags live in a YAML file", "The search box trims trailing spaces",
    "Translations are reviewed by a native speaker", "The printer on floor two jams on thick paper",
    "Customer emails are answered within one working day", "The roadmap is revised every quarter",
    "Bike racks are behind the north entrance", "Unit tests must finish under two minutes",
    "The style guide prefers short sentences", "Old branches are pruned after merge",
    "The kitchen fridge is emptied on Fridays", "Docs are written in Markdown",
    "The cache warms up after each deploy", "Error pages show a support link",
    "Image thumbnails are 200 pixels wide", "The intern program starts in June",
    "The VPN drops idle links after an hour", "Receipts are kept for seven years",
    "The office plants are watered on Wednesdays", "Meeting rooms are booked through the calendar",
    "Screenshots in tickets must hide customer names", "The logo is never stretched",
    "The queue worker retries three times", "New hires get a laptop on day one",
    "The weekly demo is on Thursday afternoon", "Search results are ranked by recency first",
    "The changelog is updated with each release", "Dependencies are bumped monthly",
    "The guest wifi password changes weekly", "Code review needs one approval",
    "The parking lot closes at nine", "Backups are tested every spring",
    "The newsletter goes out on the first Tuesday", "Charts use the brand palette",
    "Lunch orders close at eleven",
]
assert len(ANSWERS) == 10 and len(PLAIN) == 41


def fifty(short=False):
    """The nine answers and 41 plain facts in one fixed shuffle; short keeps the first four words of each plain fact."""
    plain = [" ".join(t.split()[:4]) for t in PLAIN] if short else PLAIN
    texts = [a for _, a in ANSWERS if a] + plain
    order = sorted(range(len(texts)), key=lambda i: (i * 37) % len(texts))
    return [fact(n + 1, texts[i], day=n % 28 + 1) for n, i in enumerate(order)]


def grade(out, answer):
    if answer and answer in out:
        return "right"
    if "Past session context" in out:
        return "wrong"
    return "nothing"


# Both stores fit the 4000-character limit (as written, 2051 characters; four words, 1426), so each miss lists every
# fact. A question that shares a word with a plain fact (password, use) gets that stray fact, as before the change,
# and no list; the question with no saved answer gets the list and no answer in it.
GRADES = {
    "where do we keep the build logs": "right",
    "who approves holiday requests": "right",
    "what port does the api listen on": "right",
    "how big can an upload be": "right",
    "when is the payroll run": "right",
    "which font is used for headings": "right",
    "how are passwords stored": "wrong",
    "what clock do summaries use": "wrong",
    "who do I call when the site is down": "right",
    "what colour is the company van": "nothing",
}


@BOTH
@pytest.mark.parametrize("short", [False, True], ids=["as-written", "four-words"])
def test_ten_questions_over_fifty_facts(tmp_path, short, ask):
    facts = fifty(short)
    listing = len("\n".join("- " + f["content"] for f in facts))
    assert len(facts) == 50 and listing == (1426 if short else 2051), listing
    index = store(tmp_path, facts)
    grades = {q: grade(ask(index, q), a) for q, a in ANSWERS}
    assert grades == GRADES

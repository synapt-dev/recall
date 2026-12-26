"""Search prints every saved fact that differs from another, however alike they look.

The near-duplicate step compares whole printed blocks, heading and date line
included, and hid a saved fact that differed from one already printed in a
single word ("two cups"/"three cups"). A saved fact is now folded only under a
printed fact in the same words and the same standing (status and valid_until),
with a line naming it; pieces of talk are folded as before. Each row saves
through recall_save and searches in a child.
"""

import os
import re
import subprocess
import sys
from unittest.mock import patch

import pytest

from synapt.recall import server
from synapt.recall.core import TranscriptChunk, TranscriptIndex

SEARCH = """
import sys
from synapt.recall import server
query, depth = sys.argv[1], sys.argv[2]
if depth == "quick":
    print(server.recall_quick(query))
else:
    print(server.recall_search(query, depth=depth, include_historical=sys.argv[3:] == ["history"]))
"""

TWO = "Jonah feeds the cat two cups of dry food each evening."
THREE = "Jonah feeds the cat three cups of dry food each evening."
FOLD = "[Also saved as #{} in the same words; not shown]"


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setenv("SYNAPT_RECALL_ROOT", str(tmp_path))
    monkeypatch.delenv("GRIPSPACE_ROOT", raising=False)
    return tmp_path


def _save(**kw):
    with patch.object(server, "get_embedding_provider", return_value=None), \
         patch.object(server, "_invalidate_cache"):
        out = server.recall_save(**kw)
    assert out.startswith("Knowledge node saved"), out
    return out


def _correct(node_id, text):
    with patch.object(server, "get_embedding_provider", return_value=None), \
         patch.object(server, "_invalidate_cache"):
        out = server.recall_contradict(action="correct", old_node_id=node_id, new_content=text)
    assert out.startswith("Corrected:"), out


def _search(root, query, depth="full", history=False):
    env = dict(os.environ, SYNAPT_RECALL_ROOT=str(root), PYTHONIOENCODING="utf-8")
    env.pop("GRIPSPACE_ROOT", None)
    env.pop("SYNAPT_DISABLE_DEDUP", None)
    done = subprocess.run(
        [sys.executable, "-c", SEARCH, query, depth] + (["history"] if history else []),
        capture_output=True, text=True, encoding="utf-8", timeout=120, env=env,
    )
    assert done.returncode == 0, done.stderr[-800:]
    return done.stdout


def _both_print(root, first, second, query, depth="full"):
    out = _search(root, query, depth)
    assert first in out and second in out, out
    assert "in the same words" not in out, out
    return out


def test_facts_differing_in_a_number_both_print(root):
    _save(content=TWO, category="fact")
    _save(content=THREE, category="fact")
    _both_print(root, TWO, THREE, "cat dry food")


def test_facts_differing_in_one_word_both_print(root):
    _save(content="The blue flowerpot sits on the kitchen windowsill.", category="fact")
    _save(content="The green flowerpot sits on the kitchen windowsill.", category="fact")
    _both_print(root, "The blue flowerpot", "The green flowerpot", "flowerpot kitchen windowsill")


def test_facts_differing_by_not_both_print(root):
    _save(content="The garage door is locked every night.", category="fact")
    _save(content="The garage door is not locked every night.", category="fact")
    _both_print(root, "door is locked", "door is not locked", "garage door locked night")


def test_newer_value_saved_second_prints(root):
    """With equal confidence the fact saved first ranks first; the newer value must print too."""
    _save(content="The school bus leaves the corner at 7:10 each weekday.", category="fact")
    _save(content="The school bus leaves the corner at 7:20 each weekday.", category="fact")
    out = _both_print(root, "at 7:10", "at 7:20", "school bus corner weekday")
    assert out.index("at 7:10") < out.index("at 7:20")


def test_facts_with_correction_date_line_both_print(root):
    """Both blocks carry "[Current since <date>]", which made them alike in two more words."""
    _save(content="Placeholder for the fern note one.", category="fact", node_id="fern1")
    _save(content="Placeholder for the fern note two.", category="fact", node_id="fern2")
    _correct("fern1", "Mia waters the fern two times a week.")
    _correct("fern2", "Mia waters the fern three times a week.")
    out = _both_print(root, "fern two times", "fern three times", "Mia waters fern week")
    assert out.count("[Current since ") == 2, out


def test_differing_facts_under_two_categories_both_print(root):
    _save(content=TWO, category="fact")
    _save(content=THREE, category="preference")
    out = _both_print(root, TWO, THREE, "cat dry food")
    assert "] fact (" in out and "] preference (" in out, out


def _shown_id(out, content):
    """The id in the heading just above *content*."""
    before = out[: out.index(content)]
    return re.findall(r"\[knowledge #([^\]]+)\]", before)[-1]


@pytest.mark.parametrize("second", ["The cat eats at six", "\"The cat eats at six!\""])
def test_same_words_fold_with_line_naming_folded_id(root, second):
    _save(content="The cat eats at six.", category="fact", node_id="six1")
    _save(content=second, category="fact", node_id="six2")
    out = _search(root, "cat eats six")
    assert out.count("cat eats at six") == 1, out
    shown = _shown_id(out, "cat eats at six")
    folded = ({"six1", "six2"} - {shown}).pop()
    assert FOLD.format(folded) in out, out
    assert FOLD.format(shown) not in out


def test_same_words_under_two_categories_fold(root):
    """The same words say the same thing however filed; the build merges them too, and the line keeps the other in sight."""
    _save(content="The cat eats at six.", category="fact", node_id="six1")
    _save(content="The cat eats at six.", category="preference", node_id="six2")
    out = _search(root, "cat eats six")
    assert out.count("The cat eats at six.") == 1, out
    folded = ({"six1", "six2"} - {_shown_id(out, "The cat eats at six.")}).pop()
    assert FOLD.format(folded) in out, out


DRY = "Jonah feeds the cat two cups of dry food each evening."
DRY_AGAIN = "Jonah feeds the cat two cups of dry food each evening!"  # the same words, a new id


def _retract(node_id):
    with patch.object(server, "get_embedding_provider", return_value=None), \
         patch.object(server, "_invalidate_cache"):
        out = server.recall_save(node_id=node_id, retract=True)
    assert out.startswith("Knowledge node retracted"), out


def _heading_over(out, content):
    return out[: out.index(content)].splitlines()[-1]


@pytest.mark.parametrize("retracted_first", [True, False], ids=["retracted-ranks-first", "live-ranks-first"])
def test_retracted_then_saved_again_both_print_with_history(root, retracted_first):
    """A fact retracted by mistake and saved again: with history, today's fact keeps its own heading.

    Confidence sets which of the two the fold meets first; the answer prints them by date.
    """
    old_conf, new_conf = (0.9, 0.7) if retracted_first else (0.7, 0.9)
    _save(content=DRY, category="fact", confidence=old_conf, node_id="dry1")
    _retract("dry1")
    _save(content=DRY_AGAIN, category="fact", confidence=new_conf, node_id="dry2")
    out = _search(root, "Jonah cat dry food", history=True)
    assert DRY in out and DRY_AGAIN in out, out
    assert "in the same words" not in out, out
    assert _heading_over(out, DRY) == "--- [knowledge #dry1, RETRACTED] fact ---", out
    assert _heading_over(out, DRY_AGAIN).startswith("--- [knowledge #dry2] fact ("), out


def test_two_live_facts_in_same_words_fold_with_history(root):
    _save(content=DRY, category="fact", node_id="dry1")
    _save(content=DRY_AGAIN, category="fact", node_id="dry2")
    out = _search(root, "Jonah cat dry food", history=True)
    assert (DRY in out) != (DRY_AGAIN in out), out
    folded = ({"dry1", "dry2"} - {_shown_id(out, DRY if DRY in out else DRY_AGAIN)}).pop()
    assert FOLD.format(folded) in out, out


@pytest.mark.parametrize("depth", ["full", "summary"])
def test_full_and_summary_print_both(root, depth):
    _save(content=TWO, category="fact")
    _save(content=THREE, category="fact")
    _both_print(root, TWO, THREE, "cat dry food", depth)


@pytest.mark.parametrize("depth", ["concise", "quick"])
def test_concise_and_quick_unchanged(root, depth):
    """Neither goes through the step: both facts printed before and print now."""
    _save(content=TWO, category="fact")
    _save(content=THREE, category="fact")
    _both_print(root, "two cups", "three cups", "cat dry food", depth)


def _chunk(i, text):
    return TranscriptChunk(
        id=f"abc:t{i}", session_id="abcdef12-0000-0000-0000-000000000000",
        timestamp=f"2026-03-05T14:0{i}:00Z", turn_index=i,
        user_text="How do I deploy the app?", assistant_text=text,
    )


def _fact(node_id, content, score, **kw):
    return {"id": node_id, "content": content, "category": "workflow", "confidence": 0.8,
            "status": "active", "score": score, "source_sessions": [], **kw}


LONG = ("To deploy the billing service run deploy.sh with the production flag, wait for the health check "
        "on port 8080, then tag the release and post the change log in the team channel before lunch.")


def test_fact_after_like_chunk_prints():
    """A saved fact in the words of a piece of talk printed above it still prints."""
    index = TranscriptIndex([_chunk(0, LONG)])
    out = index._format_results([(0, 10.0)], max_tokens=5000, knowledge_results=[_fact("k1", LONG, 1.0)])
    assert out.count(LONG) == 2, out
    assert "[knowledge #k1]" in out


def test_chunk_after_like_fact_still_skipped():
    """Pieces of talk keep the step: one like a fact printed above it is skipped, as before."""
    index = TranscriptIndex([_chunk(0, LONG)])
    out = index._format_results([(0, 1.0)], max_tokens=5000, knowledge_results=[_fact("k1", LONG, 10.0)])
    assert out.count(LONG) == 1 and "[knowledge #k1]" in out, out


def _two_facts(first, second):
    index = TranscriptIndex([_chunk(0, "Nothing about the tank here.")])
    return index._format_results([], max_tokens=5000, knowledge_results=[first, second])


@pytest.mark.parametrize("status", ["superseded", "contested"])
@pytest.mark.parametrize("old_first", [True, False], ids=["old-ranks-first", "live-ranks-first"])
def test_same_words_other_status_no_end_date_both_print(status, old_first):
    """A fact superseded or contested writes no valid_until; the status alone tells it from today's fact."""
    old = _fact("k1", "Refill the fish tank filter every Sunday.", 2.0 if old_first else 1.0, status=status)
    live = _fact("k2", "Refill the fish tank filter every Sunday", 1.0 if old_first else 2.0)
    out = _two_facts(*((old, live) if old_first else (live, old)))
    assert f"[knowledge #k1, {status.upper()}] workflow ---" in out, out
    assert "[knowledge #k2] workflow (" in out, out
    assert "in the same words" not in out, out


@pytest.mark.parametrize("first", ["k1", "k2"])
def test_same_words_two_valid_until_both_print(first):
    """Two ends say two things: a search over a span of dates can meet both, history or not."""
    facts = {
        "k1": _fact("k1", "The pool is open until nine.", 2.0 if first == "k1" else 1.0,
                    valid_from="2027-01-01", valid_until="2027-03-01"),
        "k2": _fact("k2", "The pool is open until nine", 2.0 if first == "k2" else 1.0,
                    valid_from="2027-01-01", valid_until="2027-06-01"),
    }
    out = _two_facts(*sorted(facts.values(), key=lambda n: -n["score"]))
    assert "Valid 2027-01-01 to 2027-03-01" in out and "Valid 2027-01-01 to 2027-06-01" in out, out
    assert "in the same words" not in out, out


def test_same_words_same_standing_fold_with_end_date():
    out = _two_facts(_fact("k1", "The pool is open until nine.", 2.0, valid_until="2027-03-01"),
                     _fact("k2", "The pool is open until nine", 1.0, valid_until="2027-03-01"))
    assert out.count("The pool is open until nine") == 1 and FOLD.format("k2") in out, out


def test_like_chunks_still_skipped():
    index = TranscriptIndex([_chunk(i, f"To deploy, run deploy.sh then verify. Variant {i}.") for i in range(3)])
    out = index._format_results([(0, 3.0), (1, 2.0), (2, 1.0)], max_tokens=5000)
    assert out.count("To deploy, run deploy.sh") == 1, out
    assert "in the same words" not in out


SHIP = ("To ship the billing service run deploy.sh with the {} flag, wait for the health check on port "
        "8080, then tag the release and post the change log in the team channel")
OTHER = ["Water the ferns in the hall every Tuesday morning.",
         "The spare key hangs inside the garden shed door.",
         "Recycling goes out to the curb on Thursday night."]


def _facts_under_cap(*contents, cap=2):
    index = TranscriptIndex([_chunk(0, "Nothing about any of this here.")])
    facts = [_fact(f"k{i}", text, 10.0 - i) for i, text in enumerate(contents)]
    return index._format_results([], max_tokens=5000, knowledge_results=facts, max_knowledge=cap)


def test_cap_of_two_holds_two_different_facts():
    out = _facts_under_cap(*OTHER)
    assert OTHER[0] in out and OTHER[1] in out and OTHER[2] not in out, out


def test_like_fact_prints_beside_the_cap_without_a_place():
    """The step calls the second fact alike the first: it prints, the next different fact still has a place, the one after none."""
    out = _facts_under_cap(SHIP.format("production"), SHIP.format("staging"), OTHER[0], OTHER[1])
    assert SHIP.format("production") in out and SHIP.format("staging") in out, out
    assert OTHER[0] in out and OTHER[1] not in out, out


def test_talk_like_a_like_fact_but_not_the_first_still_prints(monkeypatch):
    """A like fact joins no list the step compares against: talk alike it, and not alike the fact before, prints as before.

    The threshold is set between the two (talk vs staging fact 0.659, vs production fact 0.619).
    """
    monkeypatch.setenv("SYNAPT_DEDUP_JACCARD", "0.64")
    talk = TranscriptChunk(id="abc:t0", session_id="abcdef12-0000-0000-0000-000000000000",
                           timestamp="2026-03-05T14:00:00Z", turn_index=0,
                           user_text="staging", assistant_text=SHIP.format("staging"))
    index = TranscriptIndex([talk])
    facts = [_fact("k1", SHIP.format("production"), 3.0), _fact("k2", SHIP.format("staging"), 2.0)]
    out = index._format_results([(0, 1.0)], max_tokens=5000, knowledge_results=facts)
    assert "[knowledge #k2]" in out, out
    assert "session abcdef12] turn 0" in out and out.count(SHIP.format("staging")) == 2, out


REAL = """
import sys
from synapt.recall.server import recall_save
print(recall_save(content=sys.argv[1], category="fact"))
"""


def test_real_defaults_two_saves_then_the_search_command(tmp_path):
    """Real saves in a fresh root, then the real search command; nothing patched."""
    env = {k: v for k, v in os.environ.items() if k not in ("GRIPSPACE_ROOT", "SYNAPT_DISABLE_DEDUP")}
    env.update(SYNAPT_RECALL_ROOT=str(tmp_path), PYTHONIOENCODING="utf-8")
    for text in (TWO, THREE):
        done = subprocess.run([sys.executable, "-c", REAL, text], capture_output=True, text=True,
                              encoding="utf-8", timeout=300, env=env)
        assert "Knowledge node saved" in done.stdout, done.stdout + done.stderr[-800:]
    done = subprocess.run([sys.executable, "-m", "synapt.recall.cli", "search", "cat dry food"],
                          capture_output=True, text=True, encoding="utf-8", timeout=300, env=env)
    assert done.returncode == 0, done.stderr[-800:]
    assert TWO in done.stdout and THREE in done.stdout, done.stdout


REAL_RETRACT = """
import sys
from unittest.mock import patch
from synapt.recall import server
with patch.object(server, "get_embedding_provider", return_value=None):
    print(server.recall_save(content=sys.argv[1], category="fact", confidence=0.9, node_id="dry1"))
    print(server.recall_save(node_id="dry1", retract=True))
    print(server.recall_save(content=sys.argv[2], category="fact", node_id="dry2"))
    print(server.recall_save(content=sys.argv[3], category="fact", confidence=0.7, node_id="dry3"))
    print(server.recall_contradict(action="correct", old_node_id="dry2", successor_node_id="dry3"))
    print("=== search")
    print(server.recall_search("Jonah cat dry food", include_historical=True))
"""

DRY_THIRD = "“Jonah feeds the cat two cups of dry food each evening”"


def test_real_defaults_retract_and_correct_then_search_with_history(tmp_path):
    """Real recall_save, retract and recall_contradict calls and a real search; only the vector provider is patched.

    Three facts in the same words, retracted, corrected and live: none shares a lineage, so
    all three reach the fold, and each prints under its own heading.
    """
    env = {k: v for k, v in os.environ.items() if k not in ("GRIPSPACE_ROOT", "SYNAPT_DISABLE_DEDUP")}
    env.update(SYNAPT_RECALL_ROOT=str(tmp_path), PYTHONIOENCODING="utf-8")
    done = subprocess.run([sys.executable, "-c", REAL_RETRACT, DRY, DRY_AGAIN, DRY_THIRD],
                          capture_output=True, text=True, encoding="utf-8", timeout=300, env=env)
    assert done.returncode == 0, done.stderr[-800:]
    saved, out = done.stdout.split("=== search\n")
    assert "retracted: dry1" in saved and "superseded by existing node 'dry3'" in saved, saved
    assert "in the same words" not in out, out
    assert _heading_over(out, DRY) == "--- [knowledge #dry1, RETRACTED] fact ---", out
    assert _heading_over(out, DRY_AGAIN) == "--- [knowledge #dry2, CONTRADICTED] fact ---", out
    assert _heading_over(out, DRY_THIRD).startswith("--- [knowledge #dry3] fact ("), out


REAL_PORCH = """
import sys
from unittest.mock import patch
from synapt.recall import server
with patch.object(server, "get_embedding_provider", return_value=None):
    for text, confidence in zip(sys.argv[1:4], (0.9, 0.9, 0.5)):
        print(server.recall_save(content=text, category="fact", confidence=confidence))
    print("=== search")
    print(server.recall_search(sys.argv[4]))
"""

POST = ("Porch job still pending: painting the left post with {} coats of the white outdoor paint, "
        "after sanding the old flaking layer and taping the railing edge, next step before the rain")
PLUMBER = "Porch job still pending: call the plumber about the drain, next step"


def test_real_defaults_code_store_status_question_prints_all_three(tmp_path):
    """A store of code keeps the status cap of 2. A like fact prints beside it and leaves the plumber a place.

    Real recall_save and recall_search; only the vector provider is patched, and the profile is forced.
    """
    env = {k: v for k, v in os.environ.items() if k not in ("GRIPSPACE_ROOT", "SYNAPT_DISABLE_DEDUP")}
    env.update(SYNAPT_RECALL_ROOT=str(tmp_path), PYTHONIOENCODING="utf-8", SYNAPT_FORCE_PROFILE="code")
    done = subprocess.run([sys.executable, "-c", REAL_PORCH, POST.format("two"), POST.format("three"), PLUMBER,
                           "what is still pending on the porch, next step?"],
                          capture_output=True, text=True, encoding="utf-8", timeout=300, env=env)
    assert done.returncode == 0, done.stderr[-800:]
    saved, out = done.stdout.split("=== search\n")
    assert saved.count("Knowledge node saved") == 3, saved
    assert POST.format("two") in out and POST.format("three") in out and PLUMBER in out, out

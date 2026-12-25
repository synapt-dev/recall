"""The look for evidence goes by the words of a turn, whatever layout they come in."""

import json
import shutil
import sys
from types import SimpleNamespace

import pytest

from evaluation.codememo import competitor_eval, eval as codememo
from evaluation.codememo.evidence_look import LEAST, RUN, look, shared_runs
from synapt.recall.core import TranscriptChunk, TranscriptIndex, parse_transcript


def _w(name, count):
    return " ".join(f"{name}{i}" for i in range(count))


HEADER = "--- [2026-03-10 12:00 session session_001] turn 4 ---\n"
TURN = "We moved the job queue from Redis to Postgres because the locks were lost at every failover of the main node."
OTHER = "The build of the docs page failed on Monday since the theme package had dropped the old colour names for good."
QUESTION = "Is it right that we moved the job queue from Redis to Postgres because the locks were lost"
LONG = f"User: {_w('q', 30)}\nAssistant: {_w('a', 300)} the answer is forty two and it stands at the very end"


@pytest.mark.parametrize("turn, returned, seen", [
    (TURN, HEADER + TURN, "whole"),
    (TURN, TURN, "whole"),
    (TURN, TURN.replace(" ", "\n  ").upper(), "whole"),
    (TURN, HEADER, "none"),
    (TURN, HEADER + OTHER, "none"),
    (TURN, "User moved the queue to Postgres since Redis lost locks at failover", "none"),
    (LONG, "..." + _w("a", 260)[-300:] + "...", "part"),
    (LONG, f"{HEADER}User: {_w('q', 30)}\nAssistant: {_w('a', 150)}...", "part"),
    (LONG, f"{HEADER}  (context: User previously asked: {_w('q', 25)}...)\nUser: {OTHER}", "part"),
    ("yes please", "yes please", "short"),
    (_w("k", LEAST - 1), _w("k", LEAST - 1), "short"),
    (_w("k", LEAST), f"x {_w('k', LEAST)} y", "whole"),
    (_w("k", RUN - 1), f"x {_w('k', RUN - 2)} y", "none"),
    (_w("k", LEAST), _w("k", LEAST) + "9", "none"),
], ids=["our header", "no header", "other spaces and case", "header alone", "other words under the header", "a paraphrase",
        "a window from the end", "cut before the answer", "its question under the next turn", "two words", "one word too few",
        "just enough words", "a short turn cut", "a longer word"])
def test_how_much_of_a_turn_was_seen(turn, returned, seen):
    assert look(turn, returned) == seen


def test_the_labels_of_a_transcript_view_are_no_words_of_the_turn():
    assert look(f"{TURN}\n{OTHER}", f"{HEADER}User: {TURN}\nAssistant: {OTHER}\n[Files: a.py]") == "whole"


def test_the_question_repeated_is_no_evidence():
    assert look(TURN, QUESTION) == "part", "the case: without the question the words would count"
    assert look(TURN, QUESTION, question=QUESTION) == "none"


def test_a_turn_with_no_words_of_its_own_is_not_called_short():
    assert look(TURN, TURN, shared=shared_runs([TURN, TURN])) == "same_words_elsewhere"
    assert look(TURN, TURN, question=TURN) == "same_words_elsewhere"


def test_words_that_two_turns_share_do_not_tell_which_was_returned():
    one, two = f"{_w('same', 20)} {_w('one', 20)}", f"{_w('same', 20)} {_w('two', 20)}"
    assert look(one, two) == "part", "the case: the shared words would count"
    assert look(one, two, shared=shared_runs([one, two])) == "none"
    assert look(one, one, shared=shared_runs([one, two])) == "whole"


def _seen(returned, *, stored=TURN, raw=TURN, evidence=None, chunks=None, shared=None):
    lines = {"session_001": [""] * 9 + [raw]}
    chunks = {"session_001": chunks or {4: stored}}
    ev = evidence or [{"session_id": "session_001", "turn_index": 9, "description": ""}]
    return codememo.look_for_evidence(returned, ev, lines, {"session_001": {9: 4}}, chunks, shared=shared)


def test_the_same_words_count_with_and_without_our_header():
    """Called as a run calls it, with the line map: a header used to be needed there."""
    assert _seen(TURN) == _seen(HEADER + TURN) == [{"look": "whole", "raw_only": False}]
    assert _seen(HEADER) == [{"look": "none", "raw_only": False}]


def test_words_that_the_build_cut_are_counted_apart():
    assert _seen(TURN, stored=OTHER) == [{"look": "whole", "raw_only": True}]


@pytest.mark.parametrize("stored, told", [(TURN, "same_words_elsewhere"), ("Yes, do that.", "short")])
def test_the_cut_words_of_a_turn_that_cannot_be_told_do_not_make_it_unseen(stored, told):
    looks = _seen(stored, stored=stored, raw=f"{stored} {_w('cut', 40)}", shared=shared_runs([TURN, TURN]))
    assert looks == [{"look": told, "raw_only": False}] and codememo.recall_of(looks) is None


def test_a_turn_that_was_not_stored_is_looked_for_by_its_raw_line():
    assert _seen(OTHER, chunks={5: OTHER}) == [{"look": "none", "raw_only": False}]
    assert _seen(TURN, chunks={5: OTHER}) == [{"look": "whole", "raw_only": True}]


def test_evidence_that_points_at_a_summary_is_seen_in_the_better_turn():
    ev = [{"session_id": "session_001", "turn_index": 9, "description": TURN}]
    assert _seen(TURN, raw=OTHER, evidence=ev, chunks={4: OTHER, 7: TURN}) == [{"look": "whole", "raw_only": False}]


@pytest.mark.parametrize("looks, share", [([], 0.0), (["short"], None), (["whole", "none"], 0.5), (["part"], 1.0), (["none", "short"], 0.0),
                                           (["same_words_elsewhere"], None), (["whole", "same_words_elsewhere"], 1.0)])
def test_the_share_leaves_out_what_is_too_short_to_say(looks, share):
    assert codememo.recall_of([{"look": one} for one in looks]) == share


@pytest.mark.parametrize("adapter, told", [
    (codememo.SynaptSUT, True), (competitor_eval.MemobaseSUT, False),
    (competitor_eval.Mem0SUT(), False), (competitor_eval.Mem0SUT(infer=False), True),
], ids=["synapt", "memobase", "mem0", "mem0 --no-infer"])
def test_only_a_system_that_rewrites_is_not_measured(adapter, told):
    assert getattr(adapter, "returns_transcript", True) is told


class _System:
    mode, enrich_model = "x", ""

    def __init__(self, returned, transcript):
        self.returned = returned
        if not transcript:
            self.returns_transcript = False

    def ingest(self, paths):
        pass

    def query(self, question, max_chunks=20):
        return self.returned


@pytest.fixture(autouse=True)
def audit_file(tmp_path, monkeypatch):
    """Every run is logged to a file beside the benchmark; the made-up scores of a test go to the test's own folder."""
    monkeypatch.setattr(codememo, "_AUDIT_FILE", tmp_path / "audit.jsonl")
    return tmp_path / "audit.jsonl"


def _run(tmp_path, monkeypatch, returned, transcript=True, question="Why did the queue move?", sessions=("session_001",),
         turn=TURN, files=()):
    """Each session is one turn, said a day after the last one; *files* are read in its answer."""
    project = tmp_path / "project"
    (project / "sessions").mkdir(parents=True)
    for day, name in enumerate(sessions, 20):
        about = {"sessionId": name, "timestamp": f"2026-03-{day}T10:00:00Z"}
        said = [{**about, "type": "user", "uuid": f"u-{name}", "message": {"role": "user", "content": turn}}]
        if files:
            said.append({**about, "type": "assistant", "uuid": f"a-{name}", "message": {"role": "assistant", "content": [
                {"type": "tool_use", "id": f"t{i}", "name": "Read", "input": {"file_path": f}} for i, f in enumerate(files)]}})
        (project / "sessions" / f"{name}.jsonl").write_text(
            "".join(json.dumps(line) + "\n" for line in said), encoding="utf-8")
    (project / "manifest.json").write_text("{}", encoding="utf-8")
    (project / "questions.json").write_text(json.dumps([{
        "id": "q1", "question": question, "answer": "locks lost at failover", "category": 1,
        "evidence": [{"session_id": "session_001", "turn_index": 0}]}]), encoding="utf-8")
    monkeypatch.setattr(codememo, "generate_answer", lambda *a, **k: "locks")
    monkeypatch.setattr(codememo, "judge_reply", lambda *a, **k: ("CORRECT", "CORRECT"))
    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=lambda: object()))
    out = tmp_path / "out"
    summary = codememo.run_evaluation(project_dirs=[project], sut=_System(returned, transcript), output_path=out)
    return summary, json.loads((out / "codememo_detailed.json").read_text(encoding="utf-8"))[0]


@pytest.mark.parametrize("returned, score, block", [
    (TURN, 100.0, {"whole": 1}),
    (HEADER.replace("turn 4", "turn 0"), 0.0, {"none": 1, "right_but_not_seen": 1}),
    ("--- [knowledge, 2d ago] infra ---\nThe queue runs on Postgres.", 0.0, {"none": 1, "right_but_not_seen": 1, "not_seen_notes_present": 1}),
], ids=["the words", "a header alone", "a note that rewrites it"])
def test_a_run_counts_what_was_seen(tmp_path, monkeypatch, returned, score, block):
    summary, row = _run(tmp_path, monkeypatch, returned)
    counts = dict.fromkeys(("whole", "part", "none", "short", "same_words_elsewhere", "raw_only", "right_but_not_seen", "not_seen_notes_present"), 0)
    assert summary["evidence"] == {"measured": True, **counts, **block}
    assert summary["j_score_overall"] == score and row["raw_j_score"] == 1


def test_a_run_in_a_test_is_logged_in_the_folder_of_the_test(tmp_path, monkeypatch, audit_file):
    _run(tmp_path, monkeypatch, TURN)
    assert [json.loads(line)["outcome"] for line in audit_file.read_text(encoding="utf-8").splitlines()] == ["RUNNING", "SUCCESS"]


def test_a_run_leaves_out_the_words_of_the_question(tmp_path, monkeypatch):
    summary, _ = _run(tmp_path, monkeypatch, QUESTION, question=QUESTION)
    assert summary["evidence"]["none"] == 1 and summary["j_score_overall"] == 0.0


@pytest.mark.parametrize("turn", [TURN, "Move the job queue to Postgres before the release."], ids=["long", "under twelve words"])
def test_a_run_leaves_out_words_that_two_sessions_share(tmp_path, monkeypatch, turn):
    summary, row = _run(tmp_path, monkeypatch, turn, sessions=("session_001", "session_002"), turn=turn)
    assert (summary["evidence"]["same_words_elsewhere"], summary["evidence"]["short"]) == (1, 0) and row["retrieval_recall"] is None


def test_a_short_turn_is_left_out_of_a_run_and_costs_no_point(tmp_path, monkeypatch):
    """Its stored text ends in date words that recall never returns: they used to make it long, and unseen."""
    summary, row = _run(tmp_path, monkeypatch, HEADER + "User: Yes, do that.", turn="Yes, do that.")
    assert (summary["evidence"]["short"], summary["evidence"]["none"]) == (1, 0)
    assert row["retrieval_recall"] is None and summary["j_score_overall"] == 100.0


def test_the_names_of_tools_and_files_are_no_words_of_the_turn():
    chunk = TranscriptChunk(id="s:t4", session_id="session_001", timestamp="2026-03-20T10:00:00Z", turn_index=4,
                            user_text="Yes, do that.", assistant_text="Done.", tool_content="lost 3 rows", tools_used=["Read", "Edit"],
                            files_touched=["src/queue/locks.py", "src/queue/worker.py"])
    assert "locks" in chunk.text and "March" in chunk.text, "the case: the search text holds them"
    assert codememo._said(chunk) == "Yes, do that.\nDone.\nlost 3 rows"


def test_a_turn_with_files_finds_its_own_words_in_our_layout(tmp_path, monkeypatch):
    """Through the loader: what a tool read is part of the turn, the list of files is not."""
    files = [f"/repo/src/queue/part{i}.py" for i in range(8)]
    _run(tmp_path, monkeypatch, TURN, files=files)
    _, stored, said = codememo._build_chunk_maps(tmp_path / "project" / "sessions")
    (turn,) = said["session_001"]
    assert "March" in stored["session_001"][turn] and "March" not in said["session_001"][turn]
    assert said["session_001"][turn].startswith(TURN)


def test_a_later_part_of_a_long_turn_is_seen_without_what_its_tools_returned(tmp_path):
    """Recall stores a long turn in parts, and prints what the tools gave only with the first one."""
    sessions = tmp_path / "sessions"
    sessions.mkdir()
    about = {"sessionId": "session_001", "timestamp": "2026-03-20T10:00:00Z"}
    lines = [{**about, "type": "user", "uuid": "u", "message": {"role": "user", "content": "Mend it"}}]
    for i, words in enumerate(["Running make now.", "Locks expired overnight.", "All green again."]):
        use = {"type": "tool_use", "id": f"t{i}", "name": "Bash", "input": {"command": "make"}}
        lines.append({**about, "type": "assistant", "uuid": f"a{i}",
                      "message": {"role": "assistant", "content": [{"type": "text", "text": words}, use]}})
        lines.append({**about, "type": "user", "uuid": f"r{i}", "message": {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": f"t{i}", "content": _w(f"out{i}x", 150)}]}})
    path = sessions / "session_001.jsonl"
    path.write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")

    _, stored, said = codememo._build_chunk_maps(sessions)
    (turn,) = [t for t, text in said["session_001"].items() if "Locks expired" in text]
    returned = TranscriptIndex(parse_transcript(path)).lookup("Locks expired overnight", max_chunks=1)
    assert turn > 0 and "out1x0" in stored["session_001"][turn], "the case: a later part, stored with what its tool gave"
    assert "Locks expired overnight." in returned and "out1x0" not in returned, "the case: recall gives the part without it"
    assert look(said["session_001"][turn], returned) == "whole"


def test_the_file_names_still_help_to_find_the_better_turn():
    ev = [{"session_id": "session_001", "turn_index": 9, "description": "locks.py worker.py"}]
    looks = codememo.look_for_evidence(
        TURN, ev, {"session_001": [""] * 9 + [OTHER]}, {"session_001": {9: 4}},
        {"session_001": {4: OTHER, 7: f"{TURN}\nlocks.py worker.py"}}, said_map={"session_001": {4: OTHER, 7: TURN}})
    assert looks == [{"look": "whole", "raw_only": False}]


def test_direct_turn_same_words_elsewhere_and_aligned_turn_none_gives_none():
    """The aligned turn is taken only when it fits the evidence clearly better, so its absence counts."""
    ev = [{"session_id": "session_001", "turn_index": 9, "description": OTHER}]
    looks = _seen(TURN, evidence=ev, chunks={4: TURN, 7: OTHER}, shared=shared_runs([TURN, TURN]))
    assert looks == [{"look": "none", "raw_only": False}]


def test_a_system_that_rewrites_gets_no_zero(tmp_path, monkeypatch):
    summary, row = _run(tmp_path, monkeypatch, "The queue runs on Postgres.", transcript=False)
    assert summary["evidence"]["measured"] is False and row["retrieval_recall"] is None
    assert not [key for key in summary if key.startswith("recall@")] and summary["j_score_overall"] == 100.0
    assert [summary[key] for key in summary if key.startswith("n_")] == [1]


def _two_questions(tmp_path, monkeypatch):
    """A finished run of two questions, one right and one wrong; gives a function that runs it again."""
    _run(tmp_path, monkeypatch, TURN)
    project, out = tmp_path / "project", tmp_path / "two"
    first = json.loads((project / "questions.json").read_text(encoding="utf-8"))[0]
    (project / "questions.json").write_text(
        json.dumps([first, {**first, "id": "q2", "question": "What broke?"}]), encoding="utf-8")
    monkeypatch.setattr(codememo, "judge_reply", lambda q, *a, **k: ("WRONG", "WRONG") if q == "What broke?" else ("CORRECT", "CORRECT"))

    def again(system=None, **options):
        return codememo.run_evaluation(project_dirs=[project], sut=system or _System(TURN, True), output_path=out, **options)
    return again, out / "codememo_checkpoint.json"


def _figures(summary):
    return {key: summary[key] for key in summary if key.startswith(("j_score", "f1_", "recall@", "n_", "evidence", "questions_"))}


def test_a_run_taken_up_again_gives_the_figures_of_a_whole_one(tmp_path, monkeypatch):
    again, checkpoint = _two_questions(tmp_path, monkeypatch)
    whole = _figures(again())
    assert whole["j_score_overall"] == 50.0 and whole["questions_evaluated"] == 2
    rows = json.loads(checkpoint.read_text(encoding="utf-8"))
    for kept in ([rows[0]], [rows[1]], rows):
        checkpoint.write_text(json.dumps(kept), encoding="utf-8")
        assert _figures(again()) == whole


def test_a_run_counts_only_the_questions_of_its_own_projects(tmp_path, monkeypatch):
    again, checkpoint = _two_questions(tmp_path, monkeypatch)
    other = tmp_path / "other"
    shutil.copytree(tmp_path / "project", other)
    monkeypatch.setattr(codememo, "judge_reply", lambda *a, **k: (None, "no label"))
    again()
    monkeypatch.setattr(codememo, "judge_reply", lambda *a, **k: ("CORRECT", "CORRECT"))
    system = _System(TURN, True)
    system.query = lambda *a, **k: "nothing of the kind"
    for _ in range(2):  # answered, then taken up again
        summary = codememo.run_evaluation(project_dirs=[other], sut=system, output_path=checkpoint.parent)
        assert (summary["evidence"]["none"], summary["evidence"]["whole"]) == (2, 0)
        assert summary["evidence"]["right_but_not_seen"] == summary["questions_evaluated"] == 2
        assert summary["judge_replies_unread"] == 0
    assert len(json.loads(checkpoint.read_text(encoding="utf-8"))) == 4


def test_a_row_keeps_the_whole_f1(tmp_path, monkeypatch):
    again, checkpoint = _two_questions(tmp_path, monkeypatch)
    monkeypatch.setattr(codememo, "generate_answer", lambda *a, **k: "locks lost")
    again()
    assert [row["f1"] for row in json.loads(checkpoint.read_text(encoding="utf-8"))] == [codememo.token_f1("locks lost", "locks lost at failover")] * 2
    assert codememo.token_f1("locks lost", "locks lost at failover") == pytest.approx(2 / 3, abs=1e-9)


def test_rows_from_before_the_settings_were_kept_are_not_mixed_in(tmp_path, monkeypatch):
    again, checkpoint = _two_questions(tmp_path, monkeypatch)
    again()
    rows = json.loads(checkpoint.read_text(encoding="utf-8"))
    del rows[1]["made_with"]
    before = json.dumps(rows)
    checkpoint.write_text(before, encoding="utf-8")
    with pytest.raises(SystemExit, match="Move it away"):
        again()
    assert checkpoint.read_text(encoding="utf-8") == before


class _Other(_System):
    pass


def _with(**settings):
    system = _System(TURN, True)
    vars(system).update(settings)
    return system


@pytest.mark.parametrize("other", [
    {"max_chunks": 5}, {"model": "gpt-4o"}, {"retrieval_only": True},
    {"system": _with(infer=False)}, {"system": _with(mode="y")}, {"system": _Other(TURN, True)},
], ids=["chunks", "model", "retrieval-only", "new-setting", "mode", "system"])
def test_rows_made_with_other_settings_are_not_mixed_in(tmp_path, monkeypatch, other):
    again, checkpoint = _two_questions(tmp_path, monkeypatch)
    again()
    before = checkpoint.read_text(encoding="utf-8")
    with pytest.raises(SystemExit, match="Move it away"):
        again(**other)
    assert checkpoint.read_text(encoding="utf-8") == before


def test_the_working_state_of_a_system_is_no_setting(tmp_path, monkeypatch):
    again, _ = _two_questions(tmp_path, monkeypatch)
    whole = _figures(again())
    assert _figures(again(system=_with(_memory="opened", _count=7))) == whole

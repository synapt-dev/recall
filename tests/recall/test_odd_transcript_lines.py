"""A transcript line of an odd shape costs that line, not the session."""

import argparse
import builtins
import json
import sys

import pytest

from synapt.recall import cli, codex, compaction, core, journal, query_freshness, resume, tail
from synapt.recall.codex import is_codex_transcript, list_codex_transcripts, parse_codex_transcript
from synapt.recall.core import parse_transcript


def _claude(i, role, content):
    return {"type": role, "uuid": f"id{i}", "sessionId": "s1", "timestamp": f"2026-12-01T10:00:0{i}Z",
            "message": {"role": role, "content": content}}


def _codex(i, role, content):
    return {"timestamp": f"2026-12-01T10:00:0{i}Z", "type": "response_item",
            "payload": {"type": "message", "role": role, "content": content}}


def _call(**payload):
    return {"type": "response_item", "payload": {"type": "function_call", "name": "shell", **payload}}


def _codex_text(role, text):
    return [{"type": "input_text" if role == "user" else "output_text", "text": text}]


def _write(path, lines, end="\n"):
    path.write_bytes(b"".join((line if isinstance(line, bytes) else json.dumps(line, separators=(",", ":")).encode())
                              + end.encode() for line in lines))
    return path


ANY_READER = {"nested too deep": b'{"type":"user","more":' + b"[" * 400_000 + b"]" * 400_000 + b"}",
              "null": None, "a number": 5, "a list": [1], "a string": "x", "no json": b"{", "not utf-8": b'{"type":"\xff"}',
              "null as type": {"type": None}, "a list as type": {"type": []}, "a list as id": {"type": "user", "uuid": [1]}}
CLAUDE = {**ANY_READER, "message null": {"type": "user", "message": None}, "message a string": {"type": "assistant", "message": "x"},
          "user text null": _claude(3, "user", [{"type": "text", "text": None}]),
          "answer text null": _claude(3, "assistant", [{"type": "text", "text": None}]),
          "names no names": _claude(3, "assistant", [{"type": "tool_use", "id": [], "name": 5, "input": "x"}]),
          "input a string": _claude(3, "assistant", [{"type": "tool_use", "id": "t1", "name": "Write", "input": "x"}]),
          **{f"{field} {kind}": _claude(3, "assistant", [{"type": "tool_use", "id": "t1", "name": "Edit", "input": {
              "file_path": "a.py", "old_string": "x", "new_string": "y", field: value}}])
             for field in ("file_path", "old_string", "new_string")
             for kind, value in (("null", None), ("a number", 5), ("a list", ["x"]), ("an object", {"a": 1}))},
          "result text null": _claude(3, "user", [{"type": "tool_result", "tool_use_id": "t1", "content": [
              {"type": "text", "text": None}, {"type": [], "text": 5}, "x"]}]),
          "result for a list": _claude(3, "user", [{"type": "tool_result", "tool_use_id": [], "content": 5}]),
          "answer a number": _claude(3, "assistant", 5), "answer null": _claude(3, "assistant", None), "answer of strings": _claude(3, "assistant", ["x"])}
CODEX = {**ANY_READER, "payload null": {"type": "response_item", "payload": None}, "payload a list": {"type": "event_msg", "payload": [1]},
         "answer a number": _codex(3, "assistant", 5), "answer null": _codex(3, "assistant", None), "answer of strings": _codex(3, "assistant", ["x"]),
         "text null": _codex(3, "assistant", [{"type": "output_text", "text": None}]),
         "picture with an object as text": _codex(3, "user", [{"type": "input_image", "text": {"a": 1}}]),
         "arguments a list": _call(arguments="[1,2]"), "arguments null": _call(arguments="null"), "name null": _call(name=None),
         "input a number": _call(type="custom_tool_call", input="5"),
         "message a dict": {"type": "event_msg", "payload": {"type": "agent_message", "message": {"a": 1}}},
         "second start null": {"type": "session_meta", "payload": None},
         "start twice": {"type": "session_meta", "payload": {"id": "s1"}}}


def _claude_file(path, odd):
    return _write(path, [_claude(1, "user", "one"), _claude(2, "assistant", [{"type": "text", "text": "first"}]), odd,
                         _claude(4, "user", "two"), _claude(5, "assistant", [{"type": "text", "text": "second"}])])


def _codex_file(path, odd=b"", end="\n", cwd="/work"):
    return _write(path, [{"type": "session_meta", "payload": {"id": "s1", "cwd": cwd}},
                         _codex(1, "user", _codex_text("user", "one")), _codex(2, "assistant", _codex_text("assistant", "first")),
                         odd, _codex(4, "user", _codex_text("user", "two")),
                         _codex(5, "assistant", _codex_text("assistant", "second"))], end)


@pytest.fixture
def project(tmp_path, monkeypatch, capsys):
    root, source = tmp_path / "project", tmp_path / "source"
    root.mkdir()
    source.mkdir()
    monkeypatch.chdir(root)
    monkeypatch.delenv("GRIPSPACE_ROOT", raising=False)
    monkeypatch.delenv("SYNAPT_RECALL_ROOT", raising=False)
    monkeypatch.setattr(cli, "project_transcript_dirs", lambda *a, **k: [source])
    monkeypatch.setattr(codex, "list_codex_transcripts", lambda *a, **k: [])

    def build():
        index = cli._archive_and_build(root, use_embeddings=False, incremental=True)
        return index, capsys.readouterr().out

    return root, source, build


def _turns(chunks):
    return [(chunk.user_text, chunk.assistant_text) for chunk in chunks]


@pytest.mark.parametrize("odd", CLAUDE.values(), ids=CLAUDE)
def test_a_claude_session_keeps_its_other_turns(tmp_path, odd):
    assert _turns(parse_transcript(_claude_file(tmp_path / "s1.jsonl", odd))) == [("one", "first"), ("two", "second")]


@pytest.mark.parametrize("odd", CODEX.values(), ids=CODEX)
def test_a_codex_session_keeps_its_other_turns(tmp_path, odd):
    assert _turns(parse_codex_transcript(_codex_file(tmp_path / "s1.jsonl", odd))) == [("one", "first"), ("two", "second")]


@pytest.mark.parametrize("kind", ["function_call", "custom_tool_call"])
def test_a_codex_call_without_a_name_is_kept_as_unknown(tmp_path, kind):
    turn = parse_codex_transcript(_codex_file(tmp_path / "s1.jsonl", _call(type=kind, name=None)))[0]
    assert turn.tools_used == ["unknown"]


def test_a_codex_text_that_is_no_list_is_read(tmp_path):
    path = _write(tmp_path / "s1.jsonl", [_codex(1, "user", "plain question"), _codex(2, "assistant", "plain answer"),
                                          _codex(3, "user", None)])
    assert _turns(parse_codex_transcript(path)) == [("plain question", "plain answer")]


def test_a_broken_byte_costs_one_sign(tmp_path):
    path = tmp_path / "s1.jsonl"
    path.write_bytes(_claude_file(path, b"").read_bytes().replace(b"two", b"t\xffo"))
    assert _turns(parse_transcript(path)) == [("one", "first"), ("t\ufffdo", "second")]


@pytest.mark.parametrize("end", ["\n", "\r\n"])
@pytest.mark.parametrize("make, parse", [(_claude_file, parse_transcript), (_codex_file, parse_codex_transcript)])
def test_a_turn_can_be_found_by_its_place(tmp_path, make, parse, end):
    path = make(tmp_path / "s1.jsonl", "größer 😀 \udcff".encode("utf-8", "surrogateescape"))
    path.write_bytes(path.read_bytes().replace(b"\n", end.encode()))
    whole = path.read_bytes()
    first, second = parse(path)
    place = whole[second.byte_offset:second.byte_offset + second.byte_length]
    assert place.startswith(b'{"') and b'"two"' in place and place.endswith(b"}" + end.encode())
    assert second.byte_offset + second.byte_length == len(whole)
    assert _turns(parse(path, start_offset=second.byte_offset)) == [("two", "second")]
    assert _turns(parse(path, stop_offset=second.byte_offset)) == [("one", "first")]


@pytest.mark.parametrize("escaped", ["\\ud83d", "\\uDE00", "\\ud83d x"])
def test_half_an_emoji_stops_no_build(project, escaped):
    root, source, build = project
    whole = json.dumps(_claude(1, "user", "smile 😀 cut HERE"), separators=(",", ":"))
    assert "\\ud83d\\ude00" in whole, "the case: whole signs are written the same way"
    if escaped.startswith("\\uD"):
        whole = whole.replace("\\ud83d\\ude00", "\\uD83D\\uDE00")  # large letters alone in the line
    _write(source / "s1.jsonl", [whole.replace("HERE", escaped).encode(), _claude(2, "assistant", [{"type": "text", "text": "answer"}])])
    index, _ = build()
    [turn] = [chunk for chunk in index.chunks if chunk.turn_index == 0]
    assert turn.user_text == "smile 😀 cut \ufffd" + escaped[6:] and turn.assistant_text == "answer"


def test_an_odd_first_line_hides_no_session_of_the_project(tmp_path):
    for name, odd in (("null", b"null"), ("byte", b"\xff"), ("list", b"[1]"), ("start", b'{"type":"session_meta","payload":null}'),
                      ("folder", b'{"type":"session_meta","payload":{"cwd":5}}')):
        _write(tmp_path / f"rollout-{name}.jsonl", [odd])
    good = _codex_file(tmp_path / "rollout-good.jsonl", cwd=str(tmp_path))
    after = tmp_path / "rollout-later.jsonl"
    after.write_bytes(b"null\n\xff\n" + good.read_bytes())
    assert list_codex_transcripts(tmp_path, tmp_path) == [good, after]
    assert is_codex_transcript(after)


@pytest.mark.parametrize("first", [b"null", b"5", b"[1]", b'"x"', b"{", b"\xff", b""])
@pytest.mark.parametrize("named", ["s1", None, 5], ids=["named", "null", "a number"])
def test_a_build_and_its_first_look_give_a_file_the_same_session(tmp_path, first, named):
    """The first look finds the sessions that share a short id; under another name it would miss one."""
    path = _write(tmp_path / "rollout-1.jsonl", [first, {"type": "session_meta", "payload": {"id": named, "cwd": "/work"}},
                                                 _codex(1, "user", _codex_text("user", "one"))])
    [turn] = parse_codex_transcript(path)
    assert codex.transcript_session_id(path) == turn.session_id == ("s1" if named == "s1" else "rollout-1")


@pytest.mark.parametrize("odd", CLAUDE.values(), ids=CLAUDE)
def test_the_other_readers_of_a_claude_session_go_on_too(tmp_path, monkeypatch, capsys, odd):
    monkeypatch.chdir(tmp_path)
    path = _claude_file(tmp_path / "s1.jsonl", odd)
    shown = [(turn.speaker, turn.text) for turn in tail.tail_turns(path, window_bytes=path.stat().st_size).turns]
    assert shown == [("user", "one"), ("assistant", "first"), ("user", "two"), ("assistant", "second")]

    gap = resume._read_gap_session(resume.CallerTranscript("s1", path, 0.0, path.stat().st_size), 0.0, None)
    assert [text for _, text in gap.messages] == ["one", "two"]

    first = parse_transcript(path)[0]
    first.transcript_path = str(path)
    turn = core.TranscriptIndex._read_raw_turn(first)
    assert "one" in turn and "first" in turn

    monkeypatch.setattr(cli, "_find_live_transcript", lambda project, session: path)
    cli.cmd_transcript(argparse.Namespace(session_id="s1", save=False, list=False))
    assert "second" in capsys.readouterr().out


@pytest.mark.parametrize("odd", ANY_READER.values(), ids=ANY_READER)
def test_a_session_names_itself_and_its_files_after_an_odd_line(tmp_path, monkeypatch, odd):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(journal, "_filter_project_files", lambda files, project_root: sorted(files))
    write = _claude(1, "assistant", [{"type": "tool_use", "id": "t", "name": "Write", "input": {"file_path": "a.py"}}])
    path = _write(tmp_path / "x.jsonl", [odd, write])
    assert journal.extract_session_id(path) == "s1"
    entry = journal.auto_extract_entry(path, cwd=str(tmp_path))
    assert (entry.session_id, entry.files_modified) == ("s1", ["a.py"])


@pytest.mark.parametrize("path", [5, ["b.py"], {"a": "b.py"}], ids=["number", "list", "object"])
def test_the_journal_goes_on_after_a_call_with_an_odd_path(project, monkeypatch, path):
    root, source, _ = project
    monkeypatch.setattr(journal, "_filter_project_files", lambda files, project_root: sorted(files))
    for name in "abc":
        calls = [{"type": "tool_use", "id": f"t{i}", "name": "Write", "input": {"file_path": value}}
                 for i, value in enumerate([path, "a.py"] if name == "b" else ["a.py"])]
        _write(source / f"{name}.jsonl", [{**_claude(1, "assistant", calls), "sessionId": name}])
    cli._catchup_archive_and_journal(root, source)
    written = [json.loads(line) for line in journal._journal_path().read_text(encoding="utf-8").splitlines()]
    assert [(entry["session_id"], entry["files_modified"]) for entry in written] == [(name, ["a.py"]) for name in "abc"]


@pytest.mark.parametrize("odd", CLAUDE.values(), ids=CLAUDE)
def test_a_compaction_summary_is_found_after_an_odd_line(tmp_path, odd):
    summary = compaction._CLAUDE_PREFIX + " ...\n\nSummary:\nthe summary"
    path = _write(tmp_path / "s1.jsonl", [odd, {"type": "system", "subtype": "compact_boundary"}, _claude(2, "user", summary)])
    assert [found["summary"] for found in compaction.extract_compaction_summaries(path)] == ["the summary"]


def test_a_file_that_failed_is_read_again_by_the_next_build(project, monkeypatch):
    root, source, build = project
    real = core.parse_transcript

    def fails(path, **kwargs):
        if path.name == "bad.jsonl":
            raise RuntimeError("cannot be read")
        return real(path, **kwargs)

    _write(source / "good.jsonl", [{**_claude(1, "user", "good words"), "sessionId": "good"}])
    _write(source / "bad.jsonl", [{**_claude(2, "user", "bad words"), "sessionId": "bad"}])
    with monkeypatch.context() as broken:
        broken.setattr(core, "parse_transcript", fails)
        for _ in range(2):
            index, said = build()
            assert {chunk.session_id for chunk in index.chunks} == {"good"} and "bad.jsonl: ERROR - cannot be read" in said, "it is said each time"
            assert "1 transcript(s) could not be read; next run will try again" in said
    index, said = build()
    assert {chunk.session_id for chunk in index.chunks} == {"bad", "good"} and "Skipped 1 already-indexed files" in said


class _Stops:
    """An open file whose reading fails after *good* lines, as on a drive that gives an input/output error."""

    def __init__(self, file, good):
        self.file, self.good = file, good

    def __getattr__(self, name):
        return getattr(self.file, name)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.file.close()

    def __iter__(self):
        for n, line in enumerate(self.file):
            if n == self.good:
                raise OSError(5, "Input/output error")
            yield line


def _stop_reading(monkeypatch, module, name, good, opened=1):
    """From its *opened*-th opening in *module* on, the file *name* stops after *good* lines."""
    seen = []

    def stops(path, *args, **kwargs):
        file = builtins.open(path, *args, **kwargs)
        if str(path).endswith(name):
            seen.append(path)
            if len(seen) >= opened:
                return _Stops(file, good)
        return file

    monkeypatch.setattr(module, "open", stops, raising=False)
    return seen


@pytest.mark.parametrize("good, opened", [(3, 2), (0, 1)], ids=["halfway", "at its first line"])
def test_a_codex_file_that_stops_halfway_is_read_again_by_the_next_build(project, monkeypatch, good, opened):
    root, source, build = project
    _codex_file(source / "rollout-bad.jsonl", cwd=str(root))
    _write(source / "good.jsonl", [{**_claude(1, "user", "good words"), "sessionId": "good"}])
    with monkeypatch.context() as broken:
        seen = _stop_reading(broken, codex, "rollout-bad.jsonl", good, opened)
        index, said = build()
        assert len(seen) >= opened and "rollout-bad.jsonl: ERROR - " in said and "next run will try again" in said
        assert {chunk.session_id for chunk in index.chunks} == {"good"}
    index, said = build()
    assert "Up to date" not in said
    assert _turns(index.session_tail("s1")) == [("one", "first"), ("two", "second")]


def test_a_file_that_fails_in_the_second_reading_is_read_again_too(project, monkeypatch):
    root, source, build = project
    real, calls = core.parse_transcript, []
    monkeypatch.setenv("SYNAPT_FORCE_PROFILE", "personal")
    steps = [_claude(2, "user", "a long talk")]
    for i in (3, 5, 7):
        steps += [_claude(i, "assistant", [{"type": "text", "text": f"part {i} " + "word " * 200}, {"type": "tool_use", "id": f"t{i}", "name": "Read", "input": {}}]),
                  _claude(i + 1, "user", [{"type": "tool_result", "tool_use_id": f"t{i}", "content": "done"}])]
    _write(source / "s1.jsonl", steps)
    _write(source / "good.jsonl", [{**_claude(1, "user", "good words"), "sessionId": "good"}])

    def fails(path, **kwargs):
        if path.name == "s1.jsonl":
            calls.append(kwargs.get("subchunk_min_text"))
            if len(calls) == 2:
                raise OSError(5, "Input/output error")
        return real(path, **kwargs)

    with monkeypatch.context() as broken:
        broken.setattr(core, "parse_transcript", fails)
        said = build()[1]
    assert calls == [None, 0], "the case: the build read it twice"
    assert "s1.jsonl: ERROR - " in said and "next run will try again" in said
    index, said = build()
    assert "Up to date" not in said and {chunk.session_id for chunk in index.chunks} == {"good", "s1"}


@pytest.mark.parametrize("make, module, good, opened", [(_claude_file, journal, 3, 2), (_codex_file, codex, 3, 2), (_codex_file, codex, 0, 1)],
                         ids=["claude", "codex halfway", "codex at its first line"])
def test_the_journal_goes_on_after_a_file_that_stops_halfway(project, monkeypatch, make, module, good, opened):
    root, source, _ = project
    monkeypatch.setattr(journal, "_filter_project_files", lambda files, project_root: sorted(files))
    write = _claude(1, "assistant", [{"type": "tool_use", "id": "t", "name": "Write", "input": {"file_path": "a.py"}}])
    make(source / "a-bad.jsonl", write)  # a file name is read before it stops: half a list is not kept
    _write(source / "b.jsonl", [{**write, "sessionId": "b"}])
    seen = _stop_reading(monkeypatch, module, "a-bad.jsonl", good, opened)
    cli._catchup_archive_and_journal(root, source)
    written = [json.loads(line) for line in journal._journal_path().read_text(encoding="utf-8").splitlines()]
    assert len(seen) >= opened and [(entry["session_id"], entry["files_modified"]) for entry in written] == [("b", ["a.py"])]


def test_a_refresh_does_not_pass_over_turns_it_could_not_read(tmp_path, monkeypatch):
    path = _codex_file(tmp_path / "rollout-1.jsonl")
    source = resume.CallerTranscript("s1", path, 0.0, path.stat().st_size)
    _stop_reading(monkeypatch, codex, path.name, 3)
    with pytest.raises(OSError):
        query_freshness._parse_slice(source, start=0, end=path.stat().st_size, turn_index=0)


def test_the_printed_command_reads_a_file_that_an_older_build_passed_over(project, monkeypatch, capsys):
    root, source, build = project
    build_index = cli.build_index

    def older(*args, **kwargs):
        index = build_index(*args, **kwargs)
        index.failed_files = []  # an older build did not keep them apart, and recorded the file as read
        return index

    def fails(path, **kwargs):
        raise AttributeError("'int' object has no attribute 'get'")

    _claude_file(source / "s1.jsonl", 5)
    _write(source / "good.jsonl", [{**_claude(1, "user", "good words"), "sessionId": "good"}])
    real = core.parse_transcript
    with monkeypatch.context() as old:
        old.setattr(cli, "build_index", older)
        old.setattr(core, "parse_transcript", lambda path, **kw: (fails if path.name == "s1.jsonl" else real)(path, **kw))
        assert "s1.jsonl: ERROR" in build()[1]
    index, said = build()
    assert "Up to date" in said and {chunk.session_id for chunk in index.chunks} == {"good"}, "the case: it stays missing"
    monkeypatch.setattr(sys, "argv", ["synapt recall", "build", "--full", "--no-embeddings"])
    cli.main()
    assert "ERROR" not in capsys.readouterr().out
    index, _ = build()
    assert {chunk.session_id for chunk in index.chunks} == {"good", "s1"}
    assert _turns(index.session_tail("s1")) == [("one", "first"), ("two", "second")]

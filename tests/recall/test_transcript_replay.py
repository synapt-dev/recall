"""`recall transcript <id>` prints a real session (assistant turns and tool calls included) and replays an
archived session after its live file is gone: the command unpacked 3 of the 4 values
_extract_assistant_content returns, so every session with an assistant turn crashed, and it exited on a missing
live directory before it ever looked at the archive.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pytest

from synapt.recall import cli, core
from synapt.recall.archive import archive_transcripts

SID = "bbbbbbbb-1111-2222-3333-444444444444"


def _entries():
    def tool(i, name):
        return {"type": "tool_use", "id": f"toolu_{i}", "name": name, "input": {"file_path": f"/x/{name}{i}.py"}}

    return [
        {"type": "user", "sessionId": SID, "timestamp": "2026-12-17T10:00:00Z",
         "message": {"role": "user", "content": "please read two files"}},
        {"type": "assistant", "sessionId": SID, "timestamp": "2026-12-17T10:00:05Z",
         "message": {"role": "assistant", "content": [
             {"type": "text", "text": "reading both"}, tool(1, "Read"), tool(2, "Read")]}},
        {"type": "user", "sessionId": SID, "timestamp": "2026-12-17T10:01:00Z",
         "message": {"role": "user", "content": "now edit one"}},
        {"type": "assistant", "sessionId": SID, "timestamp": "2026-12-17T10:01:05Z",
         "message": {"role": "assistant", "content": [
             {"type": "text", "text": "editing"}, tool(3, "Edit")]}},
    ]


@pytest.fixture
def live(tmp_path, monkeypatch):
    home = tmp_path / "home"
    project = tmp_path / "work" / "proj"
    project.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    monkeypatch.delenv("CLAUDE_CONFIG_DIR", raising=False)
    monkeypatch.delenv("SYNAPT_RECALL_ROOT", raising=False)
    monkeypatch.delenv("GRIPSPACE_ROOT", raising=False)
    live_dir = home / ".claude" / "projects" / core.project_slug(project)
    live_dir.mkdir(parents=True)
    raw = live_dir / f"{SID}.jsonl"
    raw.write_text("".join(json.dumps(e) + "\n" for e in _entries()))
    monkeypatch.chdir(project)
    return project, live_dir, raw


def _transcript(sid=SID):
    cli.cmd_transcript(argparse.Namespace(session_id=sid, save=False, list=False))


def _tool_names(out: str) -> list[str]:
    names = []
    for line in out.splitlines():
        line = line.strip()
        if line.startswith("[Tools:"):
            names += [n.strip() for n in line[len("[Tools:"):].rstrip("]").split(",")]
    return names


def test_a_session_with_assistant_turns_prints_and_names_every_tool(live, capsys):
    _transcript()
    out = capsys.readouterr().out
    assert "Assistant: reading both" in out and "Assistant: editing" in out
    assert len(_tool_names(out)) == 3  # the raw file holds 3 tool_use blocks


def test_an_archived_session_replays_after_its_live_directory_is_gone(live, capsys):
    project, live_dir, raw = live
    raw_tools = sum(1 for e in _entries() for b in e["message"]["content"]
                    if isinstance(b, dict) and b.get("type") == "tool_use")
    archive_transcripts(project, live_dir)
    raw.unlink()
    live_dir.rmdir()
    assert not live_dir.exists()
    _transcript()
    out = capsys.readouterr().out
    assert "Assistant: reading both" in out
    assert len(_tool_names(out)) == raw_tools == 3


def test_an_id_that_is_in_neither_place_is_still_not_found(live, capsys):
    project, live_dir, raw = live
    archive_transcripts(project, live_dir)
    raw.unlink()
    live_dir.rmdir()
    with pytest.raises(SystemExit) as exc:
        _transcript("cccccccc-0000-0000-0000-000000000000")
    assert exc.value.code == 1
    assert "not found" in capsys.readouterr().err.lower()


def test_archive_writes_under_the_recall_root_the_other_verbs_use(live, tmp_path, monkeypatch):
    """pack and every project_archive_dir(None) caller honour SYNAPT_RECALL_ROOT; `archive` took the cwd as an explicit
    root, which suppresses that override, and wrote its copy where nothing else looks."""
    project, live_dir, raw = live
    root = tmp_path / "recall-root"
    root.mkdir()
    monkeypatch.setenv("SYNAPT_RECALL_ROOT", str(root))
    cli.cmd_archive(argparse.Namespace())
    assert [p.name for p in core.project_archive_dir(None).glob("*.jsonl")] == [raw.name]
    assert not (project / ".synapt").exists()


def test_a_session_archived_under_the_recall_root_replays_after_the_live_file_moves(live, tmp_path, monkeypatch, capsys):
    project, live_dir, raw = live
    root = tmp_path / "recall-root"
    root.mkdir()
    monkeypatch.setenv("SYNAPT_RECALL_ROOT", str(root))
    cli.cmd_archive(argparse.Namespace())
    raw.unlink()
    live_dir.rmdir()
    _transcript()
    assert "Assistant: reading both" in capsys.readouterr().out

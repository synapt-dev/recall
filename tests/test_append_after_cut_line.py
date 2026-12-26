"""An append after a last line cut short must not join it.

A full disk or a killed writer can leave a store's last line without its
newline. The next append must still be read, and so must every line before.
"""

from __future__ import annotations

import json
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

from synapt.recall import transcript_pack
from synapt.recall._filelock import lock_exclusive, write_line
from synapt.recall.archive import _merge_jsonl_lines
from synapt.recall.build_deferrals import DEFERRALS_FILENAME, record_deferral
from synapt.recall.channel import migrate_channels_to_global
from synapt.recall.corrections import log_correction
from synapt.recall.direct import _cross_org_inbox_path, _inbox_path, send_message
from synapt.recall.journal import JournalEntry, append_entry, _read_all_entries
from synapt.recall.knowledge import KnowledgeNode, append_node, read_nodes
from synapt.recall.transcript_pack_origin import fetch_from_remote, push_to_remote


def _cut_last_line(path, how):
    data = path.read_bytes()
    assert data.endswith(b"\n")
    start = data.rstrip(b"\n").rfind(b"\n") + 1
    if how == "mid":
        end = start + (len(data) - start) // 2
    elif how == "whole-no-newline":
        end = len(data.rstrip(b"\r\n"))  # Windows ends a line in two bytes
    path.write_bytes(data[:end])


# Knowledge and journal lines are written ASCII-escaped, so no cut can fall
# inside a letter there.
CUTS = ["mid", "whole-no-newline"]


@pytest.mark.parametrize("how", CUTS)
def test_knowledge_append_after_cut_line(tmp_path, how):
    path = tmp_path / "knowledge.jsonl"
    first = KnowledgeNode.create(content="first fact", category="workflow")
    cut = KnowledgeNode.create(content="cut fact, schön", category="workflow")
    append_node(first, path)
    append_node(cut, path)
    _cut_last_line(path, how)
    new = KnowledgeNode.create(content="new fact", category="workflow")
    append_node(new, path)

    ids = {n.id for n in read_nodes(path)}
    assert first.id in ids
    assert new.id in ids
    if how == "whole-no-newline":
        assert cut.id in ids


@pytest.mark.parametrize("how", CUTS)
def test_journal_append_after_cut_line(tmp_path, how):
    path = tmp_path / "journal.jsonl"
    append_entry(JournalEntry(timestamp="2026-01-01T00:00:00Z", focus="first"), path)
    append_entry(JournalEntry(timestamp="2026-01-02T00:00:00Z", focus="cut schön"), path)
    _cut_last_line(path, how)
    append_entry(JournalEntry(timestamp="2026-01-03T00:00:00Z", focus="new"), path)

    focuses = {e.focus for e in _read_all_entries(path)}
    assert "first" in focuses
    assert "new" in focuses
    if how == "whole-no-newline":
        assert "cut schön" in focuses


def _parsed_lines(path):
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return out


def test_correction_after_cut_line(tmp_path):
    path = log_correction("q1", "w1", "right one", project=tmp_path)
    log_correction("q2", "w2", "cut", project=tmp_path)
    _cut_last_line(path, "whole-no-newline")
    log_correction("q3", "w3", "right three", project=tmp_path)

    questions = [e["question"] for e in _parsed_lines(path)]
    assert questions == ["q1", "q2", "q3"]


def test_build_deferral_after_cut_line(tmp_path):
    record_deferral(tmp_path, "first-site", "1")
    record_deferral(tmp_path, "cut-site", "2")
    path = tmp_path / DEFERRALS_FILENAME
    _cut_last_line(path, "whole-no-newline")
    record_deferral(tmp_path, "new-site", "3")

    text = path.read_text(encoding="utf-8")
    assert "cut-site" in text and "new-site" in text
    assert all(json.loads(line) for line in text.splitlines())


def test_merged_lines_after_cut_line(tmp_path):
    dst = tmp_path / "dst.jsonl"
    dst.write_text('{"body": "kept"}\n{"body": "cut"}', encoding="utf-8")
    src = tmp_path / "src.jsonl"
    src.write_text('{"body": "imported"}\n', encoding="utf-8")

    assert _merge_jsonl_lines(src, dst) == 1
    bodies = [m["body"] for m in _parsed_lines(dst)]
    assert bodies == ["kept", "cut", "imported"]


def test_write_line_on_empty_file_adds_no_blank_line(tmp_path):
    path = tmp_path / "empty.jsonl"
    path.write_bytes(b"")
    with open(path, "a+", encoding="utf-8") as f:
        lock_exclusive(f)
        write_line(f, "{}")
    assert path.read_bytes().replace(b"\r\n", b"\n") == b"{}\n"


def test_write_line_after_whole_line_adds_no_blank_line(tmp_path):
    path = tmp_path / "whole.jsonl"
    path.write_bytes(b"{}\n")
    with open(path, "a+", encoding="utf-8") as f:
        lock_exclusive(f)
        write_line(f, "[]")
    assert path.read_bytes().replace(b"\r\n", b"\n") == b"{}\n[]\n"


def test_last_byte_is_read_under_the_lock(tmp_path):
    """A second process holds the lock mid-line; the append waits for it.

    Looked at before the lock, the last byte would be the middle of the
    other writer's line, and the append would split that line in two.
    """
    path = tmp_path / "knowledge.jsonl"
    path.write_bytes(b"")
    ready = tmp_path / "ready"
    src = Path(__file__).resolve().parents[1] / "src"
    child = textwrap.dedent(
        """
        import sys, time
        from pathlib import Path
        sys.path.insert(0, sys.argv[3])
        from synapt.recall._filelock import lock_exclusive
        with open(sys.argv[1], "a+", encoding="utf-8") as f:
            lock_exclusive(f)
            f.write('{"other": ')
            f.flush()
            Path(sys.argv[2]).write_text("x")
            time.sleep(1.5)
            f.write('"writer"}\\n')
        """
    )
    proc = subprocess.Popen([sys.executable, "-c", child, str(path), str(ready), str(src)])
    try:
        deadline = time.monotonic() + 30
        while not ready.exists():
            assert proc.poll() is None, "the other writer stopped early"
            assert time.monotonic() < deadline, "the other writer never took the lock"
            time.sleep(0.02)
        node = KnowledgeNode.create(content="waited", category="workflow")
        append_node(node, path)
    finally:
        assert proc.wait(timeout=30) == 0

    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines[0] == '{"other": "writer"}'
    assert [json.loads(line)["id"] for line in lines[1:]] == [node.id]


def test_damaged_pack_index_line_is_named(tmp_path):
    idx = transcript_pack.idx_path(tmp_path)
    idx.parent.mkdir(parents=True)
    good = json.dumps({"session_id": "s1", "sha256": "a", "pack_offset": 0, "compressed_length": 0, "raw_length": 0})
    idx.write_text(good + '\n{"session_id": "s2", "sha\n', encoding="utf-8")

    with pytest.raises(transcript_pack.PackIndexDamaged) as err:
        transcript_pack.read_idx(tmp_path)
    assert "line 2 of" in str(err.value)
    assert str(idx) in str(err.value)
    # A seal must stop too: skipping the row would pack that session again.
    with pytest.raises(transcript_pack.PackIndexDamaged):
        transcript_pack.seal_closed_sessions(tmp_path / "project", tmp_path)


@pytest.mark.parametrize("which", ["local", "cross-org"])
def test_direct_message_after_cut_line(tmp_path, monkeypatch, which):
    monkeypatch.setenv("SYNAPT_SHARED_CHANNELS_DIR", str(tmp_path / "shared"))
    project = tmp_path / "project"
    project.mkdir()
    for body in ["one", "cut"]:
        send_message(from_agent="a", to_agent="b", body=body, project_dir=project)
    if which == "local":
        path = _inbox_path("b", project)
    else:
        path = _cross_org_inbox_path("b", project)
    _cut_last_line(path, "whole-no-newline")
    send_message(from_agent="a", to_agent="b", body="three", project_dir=project)

    assert [m["body"] for m in _parsed_lines(path)] == ["one", "cut", "three"]


def test_channel_migration_after_cut_line(tmp_path):
    local = tmp_path / "local"
    local.mkdir()
    (local / "dev.jsonl").write_text(
        '{"timestamp": "3", "from_agent": "a", "body": "migrated"}\n', encoding="utf-8"
    )
    target = tmp_path / "global" / "org" / "proj" / "dev.jsonl"
    target.parent.mkdir(parents=True)
    target.write_text(
        '{"timestamp": "1", "from_agent": "a", "body": "kept"}\n'
        '{"timestamp": "2", "from_agent": "a", "body": "cut"}',
        encoding="utf-8",
    )

    migrate_channels_to_global(local, tmp_path / "global", "org", "proj")

    assert [m["body"] for m in _parsed_lines(target)] == ["kept", "cut", "migrated"]


def _sessions(project, *names):
    project.mkdir(parents=True, exist_ok=True)
    for name in names:
        (project / f"{name}.jsonl").write_text(json.dumps({"turn": name}) + "\n", encoding="utf-8")


def test_pack_seal_after_cut_index_line(tmp_path):
    project = tmp_path / "project"
    _sessions(project, "s1", "s2")
    transcript_pack.seal_closed_sessions(project, tmp_path)
    _cut_last_line(transcript_pack.idx_path(tmp_path), "whole-no-newline")
    _sessions(project, "s3")
    transcript_pack.seal_closed_sessions(project, tmp_path)

    rows = transcript_pack.read_idx(tmp_path)
    assert [r["session_id"] for r in rows] == ["s1", "s2", "s3"]


def test_pack_fetch_after_cut_index_line(tmp_path):
    there, here, remote = tmp_path / "there", tmp_path / "here", tmp_path / "remote"
    _sessions(there / "project", "r1")
    transcript_pack.seal_closed_sessions(there / "project", there)
    push_to_remote(there, remote)
    _sessions(here / "project", "h1", "h2")
    transcript_pack.seal_closed_sessions(here / "project", here)
    _cut_last_line(transcript_pack.idx_path(here), "whole-no-newline")

    assert len(fetch_from_remote(remote, here).transferred) == 1
    rows = transcript_pack.read_idx(here)
    assert [r["session_id"] for r in rows] == ["h1", "h2", "r1"]


_LOCK_HOLDER = r"""
import sys, time
from synapt.recall._filelock import lock_exclusive
f = open(sys.argv[1], "a+", encoding="utf-8")
lock_exclusive(f)
open(sys.argv[2], "w").close()
time.sleep(1.0)
f.write(sys.argv[3] + "\n")
f.flush()
f.close()
"""


def test_merge_reads_what_is_there_under_the_lock(tmp_path):
    dst = tmp_path / "channel.jsonl"
    src = tmp_path / "archive.jsonl"
    ready = tmp_path / "ready"
    line = '{"id": "shared", "body": "hello"}'
    dst.write_text('{"id": "old"}\n', encoding="utf-8")
    src.write_text(line + "\n", encoding="utf-8")
    holder = subprocess.Popen([sys.executable, "-c", _LOCK_HOLDER, str(dst), str(ready), line])
    try:
        for _ in range(200):
            if ready.exists():
                break
            time.sleep(0.02)
        assert ready.exists()
        _merge_jsonl_lines(src, dst)
    finally:
        holder.wait(timeout=10)
    lines = dst.read_text(encoding="utf-8").splitlines()
    assert lines.count(line) == 1, lines
    assert lines == ['{"id": "old"}', line]

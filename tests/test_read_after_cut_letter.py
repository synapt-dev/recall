"""A line cut inside a letter of more than one byte must not hide the rest of the file.

Corrections and the cross-org inbox are written with the letters as they are
(not escaped), so a write cut short can end in the first byte of a letter.
"""

from __future__ import annotations

import sqlite3

import pytest

from synapt.recall.corrections import log_correction, read_corrections
from synapt.recall.direct import _cross_org_inbox_path, _read_cross_org_candidates, send_message


def _cut_inside_last_letter(path, eol):
    """Cut the last line just after the first byte of its last non-ASCII letter."""
    data = path.read_bytes().replace(b"\n", eol.encode())
    end = data.rstrip(b"\r\n").rindex("é".encode()) + 1
    path.write_bytes(data[:end])
    assert data[end - 1] == 0xC3


@pytest.mark.parametrize("eol", ["\n", "\r\n"])
def test_corrections_read_after_cut_letter(tmp_path, eol):
    path = log_correction("q1", "w1", "café one", project=tmp_path)
    log_correction("q2", "w2", "café cut", project=tmp_path)
    _cut_inside_last_letter(path, eol)
    log_correction("q3", "w3", "café three", project=tmp_path)
    assert [e["question"] for e in read_corrections(tmp_path)] == ["q1", "q3"]
    assert path.read_bytes().count(b"\xc3") == 3


@pytest.mark.parametrize("eol", ["\n", "\r\n"])
def test_cross_org_inbox_read_after_cut_letter(tmp_path, monkeypatch, eol):
    monkeypatch.setenv("SYNAPT_SHARED_CHANNELS_DIR", str(tmp_path / "shared"))
    project = tmp_path / "p"
    project.mkdir()
    for body in ("café one", "café cut"):
        send_message(from_agent="a", to_agent="b", body=body, project_dir=project)
    path = _cross_org_inbox_path("b", project)
    _cut_inside_last_letter(path, eol)
    send_message(from_agent="a", to_agent="b", body="café three", project_dir=project)
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE messages (message_id TEXT)")  # read nothing earlier
    got = _read_cross_org_candidates("b", conn, set(), project, None)
    assert [m.body for m in got] == ["café one", "café three"]

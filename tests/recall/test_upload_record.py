"""An upload writes its time and its list after each file, and leaves no copy behind for good."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
import time
from unittest.mock import MagicMock, patch

import pytest

from synapt.recall.archive import UPLOAD_COPIES_DIR, upload_to_hf
from synapt.recall.core import project_archive_dir, project_data_dir


def _project(tmp_path, *names):
    project = tmp_path / "project"
    folder = project_archive_dir(project)
    folder.mkdir(parents=True)
    for name in names:
        (folder / name).write_text('{"type": "progress"}\n')
    return project


def _upload(project, send=None, extra=None):
    """One upload to a pretend remote; gives back the names it was asked to store."""
    sent = []

    def upload_file(*, path_or_fileobj, path_in_repo, **_kwargs):
        if send is not None:
            send(path_in_repo, path_or_fileobj)
        sent.append(path_in_repo.rsplit("/", 1)[-1])

    api = MagicMock()
    api.repo_info.return_value.private = True
    api.upload_file.side_effect = upload_file
    with patch.dict("sys.modules", {"huggingface_hub": MagicMock(HfApi=MagicMock(return_value=api))}):
        try:
            upload_to_hf(project, "user/repo", token="fake-token", extra_files=extra)
        except KeyboardInterrupt:
            pass
    return sent


def _recorded(project):
    path = project_data_dir(project) / "upload_manifest.json"
    return sorted(key.rsplit("/", 1)[-1] for key in json.loads(path.read_text())) if path.exists() else []


def _copies(project):
    folder = project_data_dir(project) / UPLOAD_COPIES_DIR
    return sorted(folder.iterdir()) if folder.exists() else []


def _stop_at(name):
    def send(path_in_repo, _copy):
        if path_in_repo.endswith(name):
            raise KeyboardInterrupt
    return send


def test_a_stopped_upload_has_recorded_what_it_sent(tmp_path):
    project = _project(tmp_path, "a.jsonl", "b.jsonl")
    assert _upload(project, _stop_at("b.jsonl")) == ["a.jsonl"]
    assert _recorded(project) == ["a.jsonl"]
    assert (project_data_dir(project) / "last_sync_time").exists()
    assert _copies(project) == []
    assert _upload(project) == ["b.jsonl"]
    assert _recorded(project) == ["a.jsonl", "b.jsonl"]


def test_a_file_that_fails_is_not_recorded_and_the_next_one_is(tmp_path):
    project = _project(tmp_path, "a.jsonl", "b.jsonl")

    def send(path_in_repo, _copy):
        if path_in_repo.endswith("a.jsonl"):
            raise RuntimeError("no network")

    assert _upload(project, send) == ["b.jsonl"]
    assert _recorded(project) == ["b.jsonl"]
    assert _copies(project) == []


def test_nothing_sent_writes_no_time_and_no_list(tmp_path):
    project = _project(tmp_path, "a.jsonl")
    assert _upload(project, _stop_at("a.jsonl")) == []
    assert not (project_data_dir(project) / "last_sync_time").exists() and _recorded(project) == []


def test_an_extra_file_writes_the_time(tmp_path):
    project = _project(tmp_path)
    (project / "notes.txt").write_text("plain words\n")
    assert _upload(project, extra=["notes.txt"]) == ["notes.txt"]
    assert (project_data_dir(project) / "last_sync_time").exists()
    assert _copies(project) == []


@pytest.mark.parametrize("extra", [False, True])
def test_the_copy_lies_in_the_store_and_only_its_owner_reads_it(tmp_path, extra):
    project = _project(tmp_path, *([] if extra else ["a.jsonl"]))
    (project / "notes.txt").write_text("plain words\n")
    seen = []
    _upload(project, lambda _name, copy: seen.append((os.path.dirname(copy), os.stat(copy).st_mode & 0o077)),
            extra=["notes.txt"] if extra else None)
    (folder, others), = seen
    assert os.path.samefile(folder, project_data_dir(project) / UPLOAD_COPIES_DIR)
    if os.name != "nt":
        assert others == 0


def test_a_record_that_cannot_be_written_does_not_stop_the_upload(tmp_path):
    project = _project(tmp_path, "a.jsonl", "b.jsonl")
    with patch("synapt.recall.core.atomic_json_write", side_effect=OSError("full")):
        assert _upload(project) == ["a.jsonl", "b.jsonl"]


def test_the_list_is_there_even_when_the_time_cannot_be_written(tmp_path):
    project = _project(tmp_path, "a.jsonl")
    (project_data_dir(project) / "last_sync_time").mkdir()
    _upload(project)
    assert _recorded(project) == ["a.jsonl"]


def test_one_left_copy_that_cannot_be_removed_does_not_keep_the_others(tmp_path):
    project = _project(tmp_path, "a.jsonl")
    folder = project_data_dir(project) / UPLOAD_COPIES_DIR
    old = time.time() - 7200
    for name in ("a", "b", "c"):
        (folder / name).mkdir(parents=True) if name != "b" else (folder / name).write_text("left")
        os.utime(folder / name, (old, old))
    _upload(project)
    assert [path.name for path in _copies(project)] == ["a", "c"]


def test_a_killed_upload_leaves_a_true_record_and_a_later_one_removes_its_copy(tmp_path):
    project = _project(tmp_path, "a.jsonl", "b.jsonl")
    script = textwrap.dedent("""
        import os, sys, types
        from pathlib import Path
        class Api:
            def __init__(self, token): pass
            def repo_info(self, *a, **k): return types.SimpleNamespace(private=True)
            def upload_file(self, *, path_in_repo, **k):
                if path_in_repo.endswith("b.jsonl"): os._exit(7)
        sys.modules["huggingface_hub"] = types.SimpleNamespace(HfApi=Api)
        from synapt.recall.archive import upload_to_hf
        upload_to_hf(Path(sys.argv[1]), "user/repo", token="fake-token")
    """)
    done = subprocess.run([sys.executable, "-c", script, str(project)], cwd=tmp_path, timeout=60)
    assert done.returncode == 7  # control: it was killed inside the second file
    assert _recorded(project) == ["a.jsonl"]
    left, = _copies(project)
    assert _upload(project, _stop_at("b.jsonl")) == []
    assert _copies(project) == [left]  # young: it may belong to an upload that still runs
    old = time.time() - 7200
    os.utime(left, (old, old))
    assert _upload(project) == ["b.jsonl"]
    assert _copies(project) == []

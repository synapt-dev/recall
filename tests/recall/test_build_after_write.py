"""A build whose index was saved is not reported failed because a receipt write was refused afterwards.

Progress receipts are advice: a refused one is kept as a warning. An ordinary error once a new reader
searches the new index gives state completed with a warning naming the step. An error before that, a stop
for memory, a cancel or an interrupt keep the state and words they always had. A refused last receipt
write reads as "outcome not recorded", never as a failed build or an ended process.
"""

from __future__ import annotations

import errno
import inspect
import json
import os
import re
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

import pytest

import test_recluster_maintenance as topic

class _FakeIndex:
    chunks = [object()]
    skipped_oversize: list = []
    config_warnings: list = []
    skipped_lines: list = []

    @staticmethod
    def stats() -> dict:
        return {"chunk_count": 7, "session_count": 3}


@pytest.fixture
def store(tmp_path, monkeypatch):
    """A made-up project in this row's own folder; HOME and the store live inside it.

    An empty .git folder is set at the top of the made-up project, so recall's climb for a store stops
    there; the store must still lie inside the row's folder before anything is written.
    """
    from synapt.recall import server
    from synapt.recall.core import project_data_dir

    home = tmp_path / "people" / "sample-user"
    project = tmp_path / "work" / "sample-project"
    home.mkdir(parents=True)
    (project / ".git").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(home / ".claude"))
    monkeypatch.setenv("SYNAPT_RECALL_ROOT", str(project))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setenv("SYNAPT_RECALL_MEM_FAKE", "100:7168:20.0:9:1")
    monkeypatch.chdir(project)
    monkeypatch.setattr(server, "_invalidate_cache", lambda: None)
    data = project_data_dir(None).resolve()
    assert tmp_path.resolve() in data.parents, data
    yield project
    server._release_build_server_markers()
    getattr(server, "_BUILD_UNRECORDED", {}).clear()


def _run(server) -> str:
    """The receipt recall_build writes, then the build job on its own thread, joined: no clock, no race."""
    build_id = f"build_{uuid.uuid4().hex[:12]}"
    now = datetime.now(timezone.utc).isoformat()
    receipt = {
        "build_id": build_id,
        "state": "queued",
        "phase": "queued",
        "pid": os.getpid(),
        "server_instance": server._BUILD_SERVER_INSTANCE,
        "server_marker": server._ensure_build_server_marker(None),
        "incremental": True,
        "created_at": now,
        "updated_at": now,
    }
    server._write_build_receipt(None, receipt)
    thread = threading.Thread(target=server._run_build_job, args=(None, receipt, True), daemon=True)
    server._BUILD_THREADS[build_id] = thread
    thread.start()
    thread.join()
    return build_id


def _on_disk(server, build_id: str) -> dict:
    return server._read_build_receipt(server._build_receipt_path(None, build_id))


def _refuse_receipt_writes(monkeypatch, server, when):
    """atomic_json_write refuses a receipt (and only a receipt) whenever when(data) is true."""
    real = server.atomic_json_write

    def guarded(data, path, *args, **kwargs):
        if Path(path).parent.name == "builds" and when(data):
            raise OSError(errno.ENOSPC, "No space left on device")
        return real(data, path, *args, **kwargs)

    monkeypatch.setattr(server, "atomic_json_write", guarded)


def test_build_progress_receipt_refused_after_save_still_completed(store, monkeypatch):
    from synapt.recall import cli, server

    def build(project, *, use_embeddings, incremental, progress, on_saved=None):
        progress("indexing")
        if on_saved:
            on_saved()
        progress("clustering")
        progress("finalizing")
        return _FakeIndex()

    monkeypatch.setattr(cli, "_archive_and_build", build)
    _refuse_receipt_writes(monkeypatch, server, lambda data: data.get("phase") == "clustering")

    receipt = _on_disk(server, _run(server))

    assert receipt["state"] == "completed", receipt.get("error")
    assert receipt["index_saved"] is True
    assert receipt["result"] == "index built"
    assert len(receipt["warnings"]) == 1
    warning = receipt["warnings"][0]
    assert warning.startswith("Not saved: progress receipt at phase clustering (OSError:")
    assert warning.endswith("Progress is advice; the build went on.")


def test_build_receipt_rename_refused_by_a_reader_windows_permission_error(store, monkeypatch):
    """On Windows a reader holding the receipt makes the rename over it raise PermissionError: the usual case."""
    from synapt.recall import cli, core, server

    refuse = {"on": False}
    real_replace = os.replace

    def replace(src, dst, *args, **kwargs):
        if refuse["on"] and Path(dst).parent.name == "builds":
            raise PermissionError(13, "Access is denied", str(dst))
        return real_replace(src, dst, *args, **kwargs)

    def build(project, *, use_embeddings, incremental, progress, on_saved=None):
        progress("indexing")
        if on_saved:
            on_saved()
        refuse["on"] = True
        progress("clustering")
        refuse["on"] = False
        return _FakeIndex()

    monkeypatch.setattr(cli, "_archive_and_build", build)
    monkeypatch.setattr(core.os, "replace", replace)

    receipt = _on_disk(server, _run(server))

    assert receipt["state"] == "completed", receipt.get("error")
    assert receipt["index_saved"] is True
    assert [w.split(" (")[0] for w in receipt["warnings"]] == ["Not saved: progress receipt at phase clustering"]
    assert "PermissionError" in receipt["warnings"][0]


def test_build_error_after_save_completed_with_warning_naming_step(store, monkeypatch):
    from synapt.recall import cli, server

    def build(project, *, use_embeddings, incremental, progress, on_saved=None):
        progress("indexing")
        if on_saved:
            on_saved()
        progress("clustering")
        raise RuntimeError("fixture after save")

    monkeypatch.setattr(cli, "_archive_and_build", build)

    receipt = _on_disk(server, _run(server))

    assert receipt["state"] == "completed", receipt.get("error")
    assert receipt["index_saved"] is True
    assert receipt["warnings"] == [
        "Saved: the index (a new search reads it). "
        f"Not saved: step clustering (RuntimeError: {server.BUILD_HINT}). "
        "Running recall_build again is safe."
    ]
    assert receipt["stats"] == {}
    assert "index saved" in receipt["result"]


def test_build_error_before_save_stays_failed(store, monkeypatch):
    from synapt.recall import cli, server

    def build(project, *, use_embeddings, incremental, progress, on_saved=None):
        progress("indexing")
        raise RuntimeError("fixture before save")

    monkeypatch.setattr(cli, "_archive_and_build", build)

    receipt = _on_disk(server, _run(server))

    assert receipt["state"] == "failed"
    assert receipt["error"] == f"RuntimeError: {server.BUILD_HINT}"
    assert "index_saved" not in receipt
    assert "warnings" not in receipt


@pytest.mark.parametrize("stop", ["memory_after_save", "memory_raised", "interrupt", "exit"])
def test_build_stop_cancel_interrupt_keep_their_words(store, monkeypatch, stop):
    from synapt.recall import cli, server

    def build(project, *, use_embeddings, incremental, progress, on_saved=None):
        progress("indexing")
        if on_saved:
            on_saved()
        if stop == "memory_after_save":
            progress("stopped_after_save")
            return None
        if stop == "memory_raised":
            raise cli.BuildStoppedByPressure("fixture pressure")
        if stop == "interrupt":
            raise KeyboardInterrupt()
        raise SystemExit("fixture exit")

    monkeypatch.setattr(cli, "_archive_and_build", build)

    receipt = _on_disk(server, _run(server))

    assert receipt["state"] == "failed"
    assert receipt["phase"] == "failed"
    assert "warnings" not in receipt
    expected = {
        "memory_after_save": "ShownRuntimeError: the build was stopped because the computer ran short of memory. "
        + cli.BUILD_NOT_FINISHED["stopped_after_save"],
        "memory_raised": f"BuildStoppedByPressure: {server.BUILD_HINT}",
        "interrupt": f"KeyboardInterrupt: {server.BUILD_HINT}",
        "exit": f"SystemExit: {server.BUILD_HINT}",
    }[stop]
    assert receipt["error"] == expected


@pytest.mark.parametrize("still_refused", [True, False], ids=["status_write_refused", "status_write_holds"])
def test_build_status_when_terminal_receipt_refused_says_outcome_unrecorded(store, monkeypatch, still_refused):
    from synapt.recall import cli, server

    refuse = {"on": False}

    def build(project, *, use_embeddings, incremental, progress, on_saved=None):
        progress("indexing")
        if on_saved:
            on_saved()
        refuse["on"] = True
        progress("clustering")
        return _FakeIndex()

    monkeypatch.setattr(cli, "_archive_and_build", build)
    _refuse_receipt_writes(monkeypatch, server, lambda data: refuse["on"])

    build_id = _run(server)
    refuse["on"] = still_refused
    text = server.recall_build_status(build_id)
    status = json.loads(text)

    assert status["state"] != "failed"
    assert "exited" not in text
    assert "build failed" not in text.lower()
    assert status["error"].startswith(
        "outcome not recorded: the last receipt write failed after phase clustering (OSError:"
    )
    assert status["error"].endswith(
        "recall_stats shows whether the index has it. Running recall_build again is safe."
        " This server saw the build end as completed."
    )
    assert "end as failed" not in text
    assert status["index_saved"] is True
    if still_refused:
        assert status["warnings"][-1].startswith("Not saved: this status in the receipt file (OSError:")
        assert _on_disk(server, build_id)["state"] == "running"
    else:
        assert _on_disk(server, build_id)["error"] == status["error"]


def test_build_status_unrecorded_failed_build_keeps_its_reason(store, monkeypatch, caplog):
    from synapt.recall import cli, server

    refuse = {"on": False}

    def build(project, *, use_embeddings, incremental, progress, on_saved=None):
        progress("indexing")
        refuse["on"] = True
        raise ValueError("the real reason")

    monkeypatch.setattr(cli, "_archive_and_build", build)
    _refuse_receipt_writes(monkeypatch, server, lambda data: refuse["on"])

    with caplog.at_level("WARNING", logger="synapt.recall"):
        build_id = _run(server)
    refuse["on"] = False
    status = json.loads(server.recall_build_status(build_id))

    assert status["state"] == "interrupted"
    assert status["error"].startswith("outcome not recorded: the last receipt write failed after phase indexing")
    assert status["error"].endswith(f" This server saw the build end as failed: ValueError: {server.BUILD_HINT}.")
    assert "index_saved" not in status
    assert f"This server saw the build end as failed: ValueError: {server.BUILD_HINT}." in caplog.text
    assert "the real reason" not in caplog.text


def _after_save_build(index):
    def build(project, *, use_embeddings, incremental, progress, on_saved=None):
        progress("indexing")
        if on_saved:
            on_saved()
        progress("finalizing")
        return index

    return build


def test_build_snapshot_error_after_save_completed_with_warning(store, monkeypatch):
    from synapt.recall import cli, server

    real = server._index_file_snapshot
    calls = []

    def snapshot(project):
        calls.append(project)
        if len(calls) == 2:
            raise FileNotFoundError("fixture wal went away")
        return real(project)

    monkeypatch.setattr(cli, "_archive_and_build", _after_save_build(_FakeIndex()))
    monkeypatch.setattr(server, "_index_file_snapshot", snapshot)

    receipt = _on_disk(server, _run(server))

    assert receipt["state"] == "completed", receipt.get("error")
    assert receipt["index_saved"] is True
    assert receipt["updated_shards"] == []
    assert receipt["stats"] == {"chunk_count": 7, "session_count": 3}
    assert receipt["warnings"] == [
        "Saved: the index (a new search reads it). "
        f"Not saved: step index snapshot (FileNotFoundError: {server.BUILD_HINT}). "
        "Running recall_build again is safe."
    ]
    assert receipt["result"] == "index saved; a later step did not finish (see warnings)"


def test_build_stats_error_after_save_completed_keeps_shards(store, monkeypatch):
    from synapt.recall import cli, server

    class _StatsRefused(_FakeIndex):
        @staticmethod
        def stats() -> dict:
            raise RuntimeError("fixture stats")

    monkeypatch.setattr(cli, "_archive_and_build", _after_save_build(_StatsRefused()))
    monkeypatch.setattr(
        server, "_index_file_snapshot", _snapshots([{"index.db": (1, 1, -1, -1)}, {"index.db": (2, 2, -1, -1)}]),
    )

    receipt = _on_disk(server, _run(server))

    assert receipt["state"] == "completed", receipt.get("error")
    assert receipt["index_saved"] is True
    assert receipt["updated_shards"] == ["index.db"]
    assert receipt["stats"] == {}
    assert receipt["warnings"] == [
        "Saved: the index (a new search reads it). "
        f"Not saved: step index stats (RuntimeError: {server.BUILD_HINT}). "
        "Running recall_build again is safe."
    ]
    assert receipt["result"] == "index saved; a later step did not finish (see warnings)"


def _snapshots(answers):
    answers = list(answers)
    return lambda project: answers.pop(0)


def test_build_memory_stop_after_save_stays_failed_with_index_saved(store, monkeypatch):
    from synapt.recall import cli, server

    def build(project, *, use_embeddings, incremental, progress, on_saved=None):
        progress("indexing")
        if on_saved:
            on_saved()
        progress("stopped_after_save")
        return None

    monkeypatch.setattr(cli, "_archive_and_build", build)

    receipt = _on_disk(server, _run(server))

    assert receipt["state"] == "failed"
    assert receipt["index_saved"] is True
    assert receipt["error"] == (
        "ShownRuntimeError: the build was stopped because the computer ran short of memory. "
        + cli.BUILD_NOT_FINISHED["stopped_after_save"]
    )
    assert "warnings" not in receipt


def _completed_receipt(server, **extra) -> dict:
    now = datetime.now(timezone.utc).isoformat()
    instance = "e" * 32
    receipt = {
        "build_id": f"build_{'c' * 12}",
        "state": "completed",
        "phase": "completed",
        "pid": 4242,
        "server_instance": instance,
        "server_marker": f"build-server-{instance}.lock",
        "incremental": True,
        "created_at": now,
        "finished_at": now,
        "updated_shards": [],
        "stats": {},
        "result": "index built",
    }
    receipt.update(extra)
    server._write_build_receipt(None, receipt)
    return receipt


@pytest.mark.parametrize("extra", [{}, {"warnings": [], "index_saved": False}, {"warnings": ["a"], "index_saved": True}])
def test_receipt_check_accepts_warnings_and_index_saved_and_reads_old_receipt(store, extra):
    from synapt.recall import server

    receipt = _completed_receipt(server, **extra)
    assert _on_disk(server, receipt["build_id"])["state"] == "completed"


@pytest.mark.parametrize(
    "extra,field",
    [
        ({"warnings": "one"}, "warnings"),
        ({"warnings": [1]}, "warnings"),
        ({"index_saved": "yes"}, "index_saved"),
        ({"index_saved": 1}, "index_saved"),
    ],
)
def test_receipt_check_refuses_wrong_warnings_or_index_saved(store, extra, field):
    from synapt.recall import server

    receipt = _completed_receipt(server, **extra)
    with pytest.raises(ValueError, match=f"receipt {field} is invalid"):
        _on_disk(server, receipt["build_id"])


def _chunk_count(index_dir: Path) -> int:
    conn = sqlite3.connect(str(index_dir / "recall.db"))
    try:
        return conn.execute("SELECT count(*) FROM chunks").fetchone()[0]
    finally:
        conn.close()


@pytest.mark.parametrize("layout", ["one_file", "split", "nothing_set"])
def test_build_real_defaults_receipt_refused_after_save(store, monkeypatch, layout):
    """The real _archive_and_build and the real report; only progress writes to the receipt folder are refused,
    and only after a new reader searches the saved index. Embedding is off: no model is fetched in a row."""
    from synapt.recall import cli, core, server
    from synapt.recall.core import project_data_dir, project_index_dir
    from synapt.recall.generations import read_current_generation
    from synapt.recall.storage import RecallDB

    if layout == "nothing_set":
        monkeypatch.delenv("SYNAPT_RECALL_ROOT", raising=False)
    data = project_data_dir(None).resolve()
    assert store.resolve() in data.parents, data
    index_dir = project_index_dir(None)
    if layout == "split":
        index_dir.mkdir(parents=True, exist_ok=True)
        RecallDB(index_dir / "index.db").close()
    source = store.parent / "transcripts"
    source.mkdir()
    topic._topic_transcript(source / "topic.jsonl", turns=8)

    real_build = cli._archive_and_build
    monkeypatch.setattr(
        cli, "_archive_and_build",
        lambda project, **kw: real_build(project, source_dirs=[source], **{**kw, "use_embeddings": False}),
    )
    saved = {"on": False}
    real_save = core.TranscriptIndex.save

    def save(self, directory):
        real_save(self, directory)
        saved["on"] = True

    monkeypatch.setattr(core.TranscriptIndex, "save", save)
    _refuse_receipt_writes(monkeypatch, server, lambda data: saved["on"] and data.get("state") == "running")

    receipt = _on_disk(server, _run(server))

    assert receipt["state"] == "completed", receipt.get("error")
    assert receipt["index_saved"] is True
    assert receipt["warnings"], receipt
    assert all(w.startswith("Not saved: progress receipt at phase ") for w in receipt["warnings"])
    assert receipt["stats"]["chunk_count"] > 0
    if layout == "split":
        assert read_current_generation(index_dir) is not None
    else:
        assert _chunk_count(index_dir) > 0


@pytest.mark.parametrize("last_write", ["holds", "refused"])
def test_a_build_with_nothing_new_does_not_say_the_index_was_not_saved(store, monkeypatch, last_write):
    """Two real builds and nothing between them, what most builds of a day are: the second saves nothing, and its
    receipt must not read as a loss, in the file or in what status says when the last write was refused."""
    from synapt.recall import cli, server

    source = store.parent / "transcripts"
    source.mkdir()
    topic._topic_transcript(source / "topic.jsonl", turns=8)
    real_build = cli._archive_and_build
    monkeypatch.setattr(
        cli, "_archive_and_build",
        lambda project, **kw: real_build(project, source_dirs=[source], **{**kw, "use_embeddings": False}),
    )
    first = _on_disk(server, _run(server))
    assert (first["state"], first.get("index_saved")) == ("completed", True)  # control: this one had something to save

    written = []
    refuse = {"on": last_write == "refused"}

    def when(data):
        written.append(dict(data))
        return refuse["on"] and data.get("state") == "completed"

    _refuse_receipt_writes(monkeypatch, server, when)
    build_id = _run(server)
    refuse["on"] = False
    status = json.loads(server.recall_build_status(build_id))
    assert status["state"] == ("completed" if last_write == "holds" else "interrupted"), status
    if last_write == "holds":
        assert status["result"] == "index built"
    else:
        assert status["error"].endswith("This server saw the build end as completed.")
    assert "index_saved" not in status
    assert len(written) > 1 and not any("index_saved" in data for data in written)  # nor while it ran


def test_build_split_store_error_before_publish_stays_failed(store, monkeypatch):
    """On a split store a new reader sees the index at the pointer switch; an error before it is a failed build."""
    from synapt.recall import cli, generations, server
    from synapt.recall.core import project_index_dir
    from synapt.recall.storage import RecallDB

    index_dir = project_index_dir(None)
    index_dir.mkdir(parents=True, exist_ok=True)
    RecallDB(index_dir / "index.db").close()
    source = store.parent / "transcripts"
    source.mkdir()
    topic._topic_transcript(source / "topic.jsonl", turns=8)

    real_build = cli._archive_and_build
    monkeypatch.setattr(
        cli, "_archive_and_build",
        lambda project, **kw: real_build(project, source_dirs=[source], **{**kw, "use_embeddings": False}),
    )

    def refuse_publish(*args, **kwargs):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(generations, "publish_generation", refuse_publish)

    receipt = _on_disk(server, _run(server))

    assert receipt["state"] == "failed"
    assert receipt["error"] == f"OSError: {server.BUILD_HINT}"
    assert "index_saved" not in receipt
    assert generations.read_current_generation(index_dir) is None


def test_after_write_says_saved_before_not_saved():
    from synapt.recall import server

    text = server._after_write(["the index"], [("step clustering", "OSError: full")], "Running it again is safe.")
    assert text == "Saved: the index. Not saved: step clustering (OSError: full). Running it again is safe."
    assert not text.lower().startswith("failed")


# Every tool that writes to the store has a row for an error after its write held, or a reason it has one write
# only. A new write tool is red here until it is in one of these tables.
AFTER_WRITE_ROWS = {
    "recall_build": "test_build_progress_receipt_refused_after_save_still_completed",
}
ONE_WRITE_ONLY = {
    "recall_journal": "the entry append is its last write; only formatting follows",
    "recall_remind": "one write per action",
}
KNOWN_OPEN = {
    "recall_setup": "an error in the build steps after the index save still says setup failed",
    "recall_import": "not yet read for an error after a write that held",
    "recall_save": "an index error after the file write says the save failed",
    "recall_sync_memory": "a memory saved again is counted as a failure",
    "recall_enrich": "an error part way says failed and hides how many entries were written",
    "recall_consolidate": "an error after the facts are written says consolidation failed",
    "recall_contradict": "forget says failed when only the index write after the file write is refused",
    "recall_correct": "the synced line can be false when the index write is refused",
    "recall_channel": "broadcast says failed after earlier rooms took the post",
}
# They write but are not wrapped as writers at registration.
UNWRAPPED_WRITERS = ("recall_channel", "recall_remind")


def _write_tools() -> list[str]:
    from synapt.recall import server

    source = inspect.getsource(server.register_tools)
    wrapped = re.findall(r"_marks_write\((?:_with_directive_check\()?(\w+)", source)
    return sorted(set(wrapped) | set(UNWRAPPED_WRITERS))


def test_write_tool_list_is_found():
    tools = _write_tools()
    assert "recall_build" in tools and "recall_save" in tools, tools
    assert len(tools) >= 12, tools


@pytest.mark.parametrize(
    "tool",
    [
        pytest.param(name, marks=pytest.mark.xfail(strict=True, reason=KNOWN_OPEN[name]))
        if name in KNOWN_OPEN else name
        for name in _write_tools()
    ],
)
def test_every_write_tool_has_an_after_write_row(tool):
    if tool in AFTER_WRITE_ROWS:
        assert callable(globals().get(AFTER_WRITE_ROWS[tool])), AFTER_WRITE_ROWS[tool]
    else:
        assert tool in ONE_WRITE_ONLY, f"{tool} writes; give it an after-write row or a one-write reason"

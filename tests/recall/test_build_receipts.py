"""Durable MCP build receipts: #1018's demonstrated timeout path."""

from __future__ import annotations

import json
import os
import re
import sqlite3
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def _release_server_markers():
    yield
    from synapt.recall import server

    server._release_build_server_markers()


class _FakeIndex:
    chunks = [object()]
    skipped_oversize: list = []
    config_warnings: list = []
    skipped_lines: list = []

    @staticmethod
    def stats() -> dict:
        return {"chunk_count": 7, "session_count": 3}


def _build_id(text: str) -> str:
    match = re.search(r"build_[0-9a-f]{12}", text)
    assert match, text
    return match.group(0)


def _wait_status(server, build_id: str, state: str) -> dict:
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        receipt = json.loads(server.recall_build_status(build_id))
        if receipt["state"] == state:
            return receipt
        time.sleep(0.01)
    raise AssertionError(server.recall_build_status(build_id))


def _running_receipt(build_id: str, pid: int) -> dict:
    timestamp = "2026-08-29T00:00:00+00:00"
    instance = "f" * 32
    return {
        "build_id": build_id,
        "state": "running",
        "phase": "indexing",
        "pid": pid,
        "server_instance": instance,
        "server_marker": f"build-server-{instance}.lock",
        "incremental": True,
        "created_at": timestamp,
        "started_at": timestamp,
        "updated_at": timestamp,
    }


def test_returns_receipt_before_completion_and_reuses_active_job(monkeypatch, tmp_path):
    from synapt.recall import cli, server

    entered = threading.Event()
    release = threading.Event()

    def blocked_build(project, *, use_embeddings, incremental, progress, on_saved=None):
        progress("parsing")
        entered.set()
        assert release.wait(2)
        index_dir = server.project_index_dir(project)
        index_dir.mkdir(parents=True, exist_ok=True)
        (index_dir / "data_002.db").write_bytes(b"new shard")
        return _FakeIndex()

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "_archive_and_build", blocked_build)
    monkeypatch.setattr(server, "_invalidate_cache", lambda: None)

    response = server.recall_build(incremental=False)
    build_id = _build_id(response)
    assert entered.wait(1), "worker did not start"
    running = json.loads(server.recall_build_status(build_id))
    assert running["state"] == "running"
    assert running["phase"] == "parsing"

    duplicate = server.recall_build(incremental=False)
    assert "already running" in duplicate.lower()
    assert _build_id(duplicate) == build_id

    release.set()
    completed = _wait_status(server, build_id, "completed")
    assert completed["stats"] == {"chunk_count": 7, "session_count": 3}
    assert completed["updated_shards"] == ["data_002.db"]


def test_receipt_surfaces_skipped_lines_alongside_config_warnings(monkeypatch, tmp_path):
    """A line-level skip must reach the build receipt the same way
    skipped_oversize and config_warnings already do -- the
    prior version left skipped_lines as a print-only local on build_index(),
    invisible to the in-process MCP build path that writes this receipt."""
    from synapt.recall import cli, server

    class _FakeIndexWithSkippedLines(_FakeIndex):
        skipped_lines = [{"session_id": "huge", "byte_offset": 0, "size": 6_000_000}]

    def fake_build(project, *, use_embeddings, incremental, progress, on_saved=None):
        progress("parsing")
        return _FakeIndexWithSkippedLines()

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "_archive_and_build", fake_build)
    monkeypatch.setattr(server, "_invalidate_cache", lambda: None)

    response = server.recall_build(incremental=False)
    build_id = _build_id(response)
    completed = _wait_status(server, build_id, "completed")

    assert completed["skipped_lines"] == [
        {"session_id": "huge", "byte_offset": 0, "size": 6_000_000}
    ]


def test_receipt_accepts_index_without_optional_build_metadata(monkeypatch, tmp_path):
    """Older index objects must not make the build receipt fail."""
    from synapt.recall import cli, server

    class _IndexWithoutBuildMetadata:
        chunks = [object()]

        @staticmethod
        def stats() -> dict:
            return {"chunk_count": 1, "session_count": 1}

    def fake_build(project, *, use_embeddings, incremental, progress, on_saved=None):
        progress("parsing")
        return _IndexWithoutBuildMetadata()

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "_archive_and_build", fake_build)
    monkeypatch.setattr(server, "_invalidate_cache", lambda: None)

    response = server.recall_build(incremental=False)
    build_id = _build_id(response)
    completed = _wait_status(server, build_id, "completed")

    assert completed["skipped_oversize"] == []
    assert completed["config_warnings"] == []
    assert completed["skipped_lines"] == []


def test_same_process_status_does_not_reprobe_its_own_marker(monkeypatch, tmp_path):
    from synapt.recall import cli, server

    entered = threading.Event()
    release = threading.Event()

    def blocked_build(project, *, use_embeddings, incremental, progress, on_saved=None):
        progress("parsing")
        entered.set()
        assert release.wait(2)
        return _FakeIndex()

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "_archive_and_build", blocked_build)
    monkeypatch.setattr(server, "_invalidate_cache", lambda: None)

    build_id = _build_id(server.recall_build())
    assert entered.wait(1), "worker did not start"
    monkeypatch.setattr(
        server,
        "_build_server_marker_alive",
        lambda *_args: pytest.fail("same-process marker was re-probed"),
    )

    running = json.loads(server.recall_build_status(build_id))
    assert running["state"] == "running"

    release.set()
    assert _wait_status(server, build_id, "completed")["result"] == "index built"


def test_receipt_status_uses_query_only_windows_pid_primitive(monkeypatch, tmp_path):
    from synapt.recall import server, session_start

    pid_calls = []
    marker_calls = []

    def forbidden_kill(*args):
        pytest.fail(f"os.kill{args} would terminate the process on Windows")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(session_start.sys, "platform", "win32")
    monkeypatch.setattr(session_start.os, "kill", forbidden_kill)
    monkeypatch.setattr(
        session_start,
        "_pid_alive_win32",
        lambda pid: pid_calls.append(pid) or True,
    )
    monkeypatch.setattr(
        server,
        "_build_server_marker_alive",
        lambda project, marker: marker_calls.append((project, marker)) or True,
    )

    receipt = _running_receipt("build_abcdef012345", 424242)
    server._write_build_receipt(tmp_path.resolve(), receipt)

    assert server._pid_alive is session_start._pid_alive
    observed = json.loads(server.recall_build_status(receipt["build_id"]))
    assert observed["state"] == "running"
    assert pid_calls == [424242]
    # recall_build_status now forwards None (not a pre-resolved cwd) so
    # project_data_dir's own env-var-first resolution applies; the
    # call argument recorded here is therefore None, not tmp_path.resolve().
    # What must still hold -- and is the actual invariant this test checks
    # -- is that it resolves to the SAME store the receipt was written
    # under, whichever raw argument reached it.
    assert len(marker_calls) == 1
    called_project, called_marker = marker_calls[0]
    assert called_marker == receipt["server_marker"]
    assert server.project_data_dir(called_project) == server.project_data_dir(
        tmp_path.resolve()
    )


def test_status_cannot_overwrite_a_terminal_receipt_with_interrupted(monkeypatch, tmp_path):
    from synapt.recall import cli, server

    entered = threading.Event()
    release = threading.Event()
    original_owner_alive = server._receipt_owner_alive

    def blocked_build(project, *, use_embeddings, incremental, progress, on_saved=None):
        progress("parsing")
        entered.set()
        assert release.wait(2)
        return None

    def delayed_owner_check(project, receipt):
        release.set()
        time.sleep(0.1)
        return original_owner_alive(project, receipt)

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "_archive_and_build", blocked_build)
    monkeypatch.setattr(server, "_invalidate_cache", lambda: None)

    build_id = _build_id(server.recall_build())
    assert entered.wait(1), "worker did not start"
    monkeypatch.setattr(server, "_receipt_owner_alive", delayed_owner_check)

    observed = json.loads(server.recall_build_status(build_id))
    assert observed["state"] == "running"
    completed = _wait_status(server, build_id, "completed")
    assert completed["result"] == "no transcripts found"


def test_failure_is_a_terminal_durable_receipt(monkeypatch, tmp_path):
    from synapt.recall import cli, server

    def failed_build(project, *, use_embeddings, incremental, progress, on_saved=None):
        progress("indexing")
        raise RuntimeError("fixture boom")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "_archive_and_build", failed_build)
    monkeypatch.setattr(server, "_invalidate_cache", lambda: None)

    build_id = _build_id(server.recall_build())
    failed = _wait_status(server, build_id, "failed")
    assert failed["phase"] == "failed"
    assert failed["error"] == f"RuntimeError: {server.BUILD_HINT}"


# A made-up text where a library's or a stored text would be. Rows say whether it is there, never print a reply
# that holds it.
FOREIGN = "QZFOREIGN made-up text"


def _decode_error_in_the_middle() -> sqlite3.OperationalError:
    """The real decode error SQLite raises on a stored text that is not UTF-8, quoted in the middle of a wrapper's."""
    conn = sqlite3.connect(":memory:")
    try:
        conn.execute("CREATE TABLE chunks (session_id TEXT)")
        conn.execute("INSERT INTO chunks VALUES (CAST(? AS TEXT))", (f"{FOREIGN} then a bad byte ".encode() + b"\xff",))
        conn.execute("SELECT session_id FROM chunks").fetchall()
    except sqlite3.OperationalError as exc:
        return sqlite3.OperationalError(f"while reading a made-up shard: {exc}")
    finally:
        conn.close()
    raise AssertionError("SQLite read a text that is not UTF-8")


def _missing_module() -> ModuleNotFoundError:
    try:
        import qz_made_up_module  # noqa: F401
    except ModuleNotFoundError as exc:
        return exc
    raise AssertionError("a made-up module was found")


@pytest.mark.parametrize("error, said", [
    (RuntimeError(FOREIGN), "RuntimeError: {hint}"),
    (_decode_error_in_the_middle(),
     "OperationalError: while reading a made-up shard: Could not decode to UTF-8 column 'session_id'"),
    (_missing_module(), "ModuleNotFoundError: No module named 'qz_made_up_module'"),
])
def test_a_failed_build_writes_and_reads_out_its_errors_kind_and_words_of_ours_or_sqlites(
        monkeypatch, tmp_path, error, said):
    """The receipt stays on disk and recall_build_status reads it out to any later session, so it holds no text the
    error quoted: a stored text SQLite quotes, also in the middle of a wrapper's text, or a proxy address."""
    from synapt.recall import cli, server

    def failed_build(project, *, use_embeddings, incremental, progress, on_saved=None):
        progress("indexing")
        raise error

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "_archive_and_build", failed_build)
    monkeypatch.setattr(server, "_invalidate_cache", lambda: None)

    build_id = _build_id(server.recall_build())
    failed = _wait_status(server, build_id, "failed")
    status = server.recall_build_status(build_id)
    on_disk = server._build_receipt_path(tmp_path.resolve(), build_id).read_text(encoding="utf-8")
    leaked = FOREIGN in status or FOREIGN in on_disk  # a bool, so a red row does not print the text
    assert not leaked, "the error's text is in the receipt"
    assert failed["error"] == said.format(hint=server.BUILD_HINT), failed["error"]


def test_a_build_stopped_for_memory_keeps_recalls_own_words_on_the_receipt(monkeypatch, tmp_path):
    from synapt.recall import cli, server

    def stopped_build(project, *, use_embeddings, incremental, progress, on_saved=None):
        progress("stopped_before_save")
        return None

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "_archive_and_build", stopped_build)
    monkeypatch.setattr(server, "_invalidate_cache", lambda: None)

    build_id = _build_id(server.recall_build())
    failed = _wait_status(server, build_id, "failed")
    assert "ran short of memory" in failed["error"], failed["error"]
    assert cli.BUILD_NOT_FINISHED["stopped_before_save"] in failed["error"], failed["error"]


def test_worker_start_failure_rewrites_prewritten_receipt_as_failed(monkeypatch, tmp_path):
    from synapt.recall import server

    def fail_to_start(self):
        raise RuntimeError("thread fixture")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(threading.Thread, "start", fail_to_start)

    response = server.recall_build()
    build_id = _build_id(response)
    receipt = json.loads(server.recall_build_status(build_id))
    assert response.startswith("Build not started:")
    assert receipt["state"] == "failed"
    assert receipt["error"] == f"worker did not start: RuntimeError: {server.BUILD_HINT}"


def test_lock_timeout_is_failed_not_reported_as_empty(monkeypatch, tmp_path):
    from synapt.recall import cli, server

    def lock_timeout(project, *, use_embeddings, incremental, progress, on_saved=None):
        progress("lock_timeout")
        return None

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "_archive_and_build", lock_timeout)
    monkeypatch.setattr(server, "_invalidate_cache", lambda: None)

    build_id = _build_id(server.recall_build())
    result = _wait_status(server, build_id, "failed")
    assert "timed out waiting for the build lock" in result["error"]


def test_no_transcripts_is_a_completed_empty_build(monkeypatch, tmp_path):
    from synapt.recall import cli, server

    def empty_build(project, *, use_embeddings, incremental, progress, on_saved=None):
        progress("parsing")
        return None

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "_archive_and_build", empty_build)
    monkeypatch.setattr(server, "_invalidate_cache", lambda: None)

    build_id = _build_id(server.recall_build())
    result = _wait_status(server, build_id, "completed")
    assert result["result"] == "no transcripts found"
    assert result["stats"] == {"chunk_count": 0, "session_count": 0}


def test_cache_invalidation_warning_preserves_terminal_receipt(monkeypatch, tmp_path):
    from synapt.recall import cli, server

    def build(project, *, use_embeddings, incremental, progress, on_saved=None):
        progress("finalizing")
        return _FakeIndex()

    def invalidation_failure():
        raise RuntimeError("cache fixture")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "_archive_and_build", build)
    monkeypatch.setattr(server, "_invalidate_cache", invalidation_failure)

    build_id = _build_id(server.recall_build())
    result = _wait_status(server, build_id, "completed")
    assert result["cache_warning"] == "RuntimeError: cache fixture"


def test_dead_process_receipt_becomes_interrupted(monkeypatch, tmp_path):
    from synapt.recall import server

    monkeypatch.chdir(tmp_path)
    receipt = _running_receipt("build_0123456789ab", 999_999_999)
    receipt["phase"] = "clustering"
    server._write_build_receipt(tmp_path.resolve(), receipt)

    result = json.loads(server.recall_build_status(receipt["build_id"]))
    assert result["state"] == "interrupted"
    assert result["phase"] == "interrupted"
    assert "exited before writing a terminal receipt" in result["error"]


def test_same_pid_from_previous_server_instance_is_interrupted(monkeypatch, tmp_path):
    from synapt.recall import server

    monkeypatch.chdir(tmp_path)
    receipt = _running_receipt("build_123456789abc", os.getpid())
    receipt["phase"] = "clustering"
    receipt["server_instance"] = "e" * 32
    receipt["server_marker"] = f"build-server-{'e' * 32}.lock"
    server._write_build_receipt(tmp_path.resolve(), receipt)

    result = json.loads(server.recall_build_status(receipt["build_id"]))
    assert result["state"] == "interrupted"


def test_corrupt_existing_receipt_refuses_a_new_build(monkeypatch, tmp_path):
    from synapt.recall import server

    monkeypatch.chdir(tmp_path)
    directory = server._build_receipts_dir(tmp_path.resolve())
    directory.mkdir(parents=True)
    (directory / "build_deadbeefcafe.json").write_text("{not json", encoding="utf-8")

    response = server.recall_build()
    assert response.startswith("Build not started:")
    assert "receipt is unreadable" in response
    assert "Remove that file to allow new builds" in response


@pytest.mark.parametrize(
    ("filename", "build_id", "server_marker"),
    [
        (
            "build_deadbeefcafe.json",
            "../../../escaped",
            "build-server-0123456789abcdef0123456789abcdef.lock",
        ),
        (
            "build_deadbeefcafe.json",
            "build_0123456789ab",
            "build-server-0123456789abcdef0123456789abcdef.lock",
        ),
        (
            "build_deadbeefcafe.json",
            "build_deadbeefcafe",
            "../../marker-target.lock",
        ),
        ("build_deadbeefcafe.json", "build_deadbeefcafe", None),
    ],
)
def test_invalid_active_receipt_envelope_refuses_without_side_effects(
    monkeypatch, tmp_path, filename, build_id, server_marker,
):
    from synapt.recall import server

    monkeypatch.chdir(tmp_path)
    directory = server._build_receipts_dir(tmp_path.resolve())
    directory.mkdir(parents=True)
    receipt = _running_receipt(build_id, os.getpid())
    if server_marker is None:
        receipt.pop("server_marker")
    else:
        receipt["server_marker"] = server_marker
    original = json.dumps(receipt)
    (directory / filename).write_text(original, encoding="utf-8")

    response = server.recall_build()

    assert response.startswith("Build not started:")
    assert "receipt is unreadable" in response
    assert (directory / filename).read_text(encoding="utf-8") == original
    assert not (tmp_path / "escaped.json").exists()
    assert not (tmp_path / "marker-target.lock").exists()


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("state", "runnning"),
        ("state", ["running"]),
        ("phase", "completed"),
        ("phase", "banana"),
        ("pid", "12345"),
        ("server_instance", None),
        ("server_instance", "not-a-server-instance"),
        ("created_at", "not-a-time"),
        ("updated_at", "2026-08-29T00:00:00"),
        ("started_at", "not-a-time"),
    ],
)
def test_invalid_receipt_core_refuses_without_rewrite_or_duplicate(
    monkeypatch, tmp_path, field, value,
):
    from synapt.recall import server

    monkeypatch.chdir(tmp_path)
    directory = server._build_receipts_dir(tmp_path.resolve())
    directory.mkdir(parents=True)
    path = directory / "build_deadbeefcafe.json"
    receipt = _running_receipt("build_deadbeefcafe", os.getpid())
    if value is None:
        receipt.pop(field)
    else:
        receipt[field] = value
    original = json.dumps(receipt)
    path.write_text(original, encoding="utf-8")

    response = server.recall_build()

    assert response.startswith("Build not started:")
    assert "receipt is unreadable" in response
    assert path.read_text(encoding="utf-8") == original
    assert list(directory.glob("build_*.json")) == [path]


@pytest.mark.parametrize(
    ("field", "value", "error_field"),
    [
        ("updated_shards", None, "updated_shards"),
        ("finished_at", "not-a-time", "finished_at"),
    ],
)
def test_status_refuses_incomplete_terminal_receipt(
    monkeypatch, tmp_path, field, value, error_field,
):
    from synapt.recall import server

    monkeypatch.chdir(tmp_path)
    directory = server._build_receipts_dir(tmp_path.resolve())
    directory.mkdir(parents=True)
    path = directory / "build_deadbeefcafe.json"
    receipt = _running_receipt("build_deadbeefcafe", os.getpid())
    receipt.update({
        "state": "completed",
        "phase": "completed",
        "finished_at": "2026-08-29T00:01:00+00:00",
        "updated_shards": [],
        "stats": {"chunk_count": 0, "session_count": 0},
        "result": "no transcripts found",
    })
    receipt.pop("started_at")
    if value is None:
        receipt.pop(field)
    else:
        receipt[field] = value
    original = json.dumps(receipt)
    path.write_text(original, encoding="utf-8")

    response = server.recall_build_status("build_deadbeefcafe")

    assert response.startswith("Build receipt unreadable:")
    assert error_field in response
    assert path.read_text(encoding="utf-8") == original


def test_live_sibling_process_receipt_is_reused(monkeypatch, tmp_path):
    from synapt.recall import server

    monkeypatch.chdir(tmp_path)
    marker = "build-server-abcdef0123456789abcdef0123456789.lock"
    source_root = str(Path(server.__file__).resolve().parents[2])
    script = (
        "import time; from pathlib import Path; "
        "from synapt.recall.cli import _acquire_build_lock; "
        "fd = _acquire_build_lock(Path.cwd() / '.synapt' / 'recall', timeout=0, "
        f"name={marker!r}); assert fd is not None; print('ready', flush=True); time.sleep(10)"
    )
    environment = dict(os.environ)
    environment["PYTHONPATH"] = source_root
    child = subprocess.Popen(
        [sys.executable, "-c", script], cwd=tmp_path, env=environment,
        stdout=subprocess.PIPE, text=True,
    )
    try:
        assert child.stdout is not None
        assert child.stdout.readline().strip() == "ready"
        receipt = _running_receipt("build_abcdef012345", child.pid)
        receipt["server_instance"] = marker.removeprefix("build-server-").removesuffix(".lock")
        receipt["server_marker"] = marker
        server._write_build_receipt(tmp_path.resolve(), receipt)
        response = server.recall_build()
        assert "already running" in response.lower()
        assert _build_id(response) == receipt["build_id"]
    finally:
        child.terminate()
        child.wait(timeout=3)

    # Simulate PID reuse by an unrelated live process. Its numeric liveness
    # cannot replace the original server-marker lock as provenance.
    replacement = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(10)"])
    try:
        receipt["pid"] = replacement.pid
        server._write_build_receipt(tmp_path.resolve(), receipt)
        result = json.loads(server.recall_build_status(receipt["build_id"]))
        assert result["state"] == "interrupted"
    finally:
        replacement.terminate()
        replacement.wait(timeout=3)


def test_live_mismatched_marker_pair_refuses_without_duplicate(monkeypatch, tmp_path):
    from synapt.recall import server

    monkeypatch.chdir(tmp_path)
    held_instance = "a" * 32
    marker = f"build-server-{held_instance}.lock"
    source_root = str(Path(server.__file__).resolve().parents[2])
    script = (
        "import time; from pathlib import Path; "
        "from synapt.recall.cli import _acquire_build_lock; "
        "fd = _acquire_build_lock(Path.cwd() / '.synapt' / 'recall', timeout=0, "
        f"name={marker!r}); assert fd is not None; print('ready', flush=True); time.sleep(10)"
    )
    environment = dict(os.environ)
    environment["PYTHONPATH"] = source_root
    child = subprocess.Popen(
        [sys.executable, "-c", script], cwd=tmp_path, env=environment,
        stdout=subprocess.PIPE, text=True,
    )
    try:
        assert child.stdout is not None
        assert child.stdout.readline().strip() == "ready"
        directory = server._build_receipts_dir(tmp_path.resolve())
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / "build_deadbeefcafe.json"
        receipt = _running_receipt("build_deadbeefcafe", child.pid)
        receipt["server_instance"] = "b" * 32
        receipt["server_marker"] = marker
        original = json.dumps(receipt)
        path.write_text(original, encoding="utf-8")

        response = server.recall_build()

        assert response.startswith("Build not started:")
        assert "server_marker does not match server_instance" in response
        assert path.read_text(encoding="utf-8") == original
        assert list(directory.glob("build_*.json")) == [path]
    finally:
        child.terminate()
        child.wait(timeout=3)


def test_changed_shards_excludes_unchanged_existing_store(monkeypatch, tmp_path):
    from synapt.recall import cli, server

    index_dir = server.project_index_dir(tmp_path.resolve())
    index_dir.mkdir(parents=True)
    (index_dir / "data_001.db").write_bytes(b"unchanged")

    def build(project, *, use_embeddings, incremental, progress, on_saved=None):
        progress("indexing")
        (index_dir / "data_002.db").write_bytes(b"changed")
        return _FakeIndex()

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "_archive_and_build", build)
    monkeypatch.setattr(server, "_invalidate_cache", lambda: None)

    build_id = _build_id(server.recall_build())
    result = _wait_status(server, build_id, "completed")
    assert result["updated_shards"] == ["data_002.db"]


def test_changed_shards_detects_wal_only_change(monkeypatch, tmp_path):
    from synapt.recall import cli, server

    index_dir = server.project_index_dir(tmp_path.resolve())
    index_dir.mkdir(parents=True)
    base = index_dir / "data_001.db"
    changed_wal = index_dir / "data_001.db-wal"
    unchanged = index_dir / "data_002.db"
    unchanged_wal = index_dir / "data_002.db-wal"
    base.write_bytes(b"unchanged base")
    changed_wal.write_bytes(b"before")
    unchanged.write_bytes(b"unchanged base")
    unchanged_wal.write_bytes(b"unchanged wal")

    def build(project, *, use_embeddings, incremental, progress, on_saved=None):
        progress("indexing")
        changed_wal.write_bytes(b"after with a different size")
        return _FakeIndex()

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "_archive_and_build", build)
    monkeypatch.setattr(server, "_invalidate_cache", lambda: None)

    build_id = _build_id(server.recall_build())
    result = _wait_status(server, build_id, "completed")
    assert result["updated_shards"] == ["data_001.db"]


def test_progress_write_contends_for_the_receipt_lock_like_every_other_writer(
    monkeypatch, tmp_path,
):
    """Found in review (Sentinel, 2026-09-09, from a Windows CI PermissionError on
    test_changed_shards_detects_wal_only_change's own recall_build_status poll
    loop): _run_build_job's report() callback wrote the build receipt WITHOUT
    holding _BUILD_RECEIPT_LOCK, unlike recall_build's initial write, the
    terminal write in _run_build_job's own finally block, and the reader
    recall_build_status -- all three of which correctly acquire it. On Windows
    an unguarded writer racing a locked reader through atomic_json_write's
    rename can raise PermissionError; POSIX tends to tolerate the identical
    race silently, so the defect needs a platform-independent witness.

    The witness needs no Windows and no real file-locking quirk: it holds
    _BUILD_RECEIPT_LOCK in this thread for a measured interval while a real
    build's progress callback fires, and asserts the callback's write only
    completes AFTER the lock is released -- i.e. it contended for the lock
    the same way every other writer in this module does. Unguarded, the write
    proceeds immediately regardless of who holds the lock, and reds; guarded,
    it blocks until release, and greens."""
    from synapt.recall import cli, server

    proceed = threading.Event()
    write_events: list[tuple[str, float]] = []
    events_lock = threading.Lock()
    original_write = server._write_build_receipt

    def recording_write(project, receipt):
        original_write(project, receipt)
        with events_lock:
            write_events.append((receipt.get("phase"), time.monotonic()))

    def fake_build(project, *, use_embeddings, incremental, progress, on_saved=None):
        assert proceed.wait(2), "main thread never signaled proceed"
        progress("parsing")  # the write under test, timed against the held lock
        return _FakeIndex()

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "_archive_and_build", fake_build)
    monkeypatch.setattr(server, "_invalidate_cache", lambda: None)
    monkeypatch.setattr(server, "_write_build_receipt", recording_write)

    build_id = _build_id(server.recall_build(incremental=False))
    # recall_build() has already acquired-and-released _BUILD_RECEIPT_LOCK by
    # the time it returns (it only holds it to spawn the worker thread), so
    # acquiring it here cannot deadlock against that call.
    server._BUILD_RECEIPT_LOCK.acquire()
    try:
        proceed.set()
        time.sleep(0.4)
        released_at = time.monotonic()
    finally:
        server._BUILD_RECEIPT_LOCK.release()

    _wait_status(server, build_id, "completed")

    parsing_events = [t for phase, t in write_events if phase == "parsing"]
    assert parsing_events, write_events
    assert parsing_events[0] >= released_at, (
        f"progress('parsing') wrote the receipt at {parsing_events[0]:.6f}, "
        f"{released_at - parsing_events[0]:.6f}s BEFORE the lock was released "
        f"at {released_at:.6f} -- report()'s write did not contend for "
        f"_BUILD_RECEIPT_LOCK"
    )


def test_cli_build_forwards_phase_callback_without_changing_sync_result(monkeypatch, tmp_path):
    from synapt.recall import cli

    phases = []
    expected = object()
    monkeypatch.setattr(cli, "_acquire_build_lock", lambda data_dir: 42)
    monkeypatch.setattr(cli, "_release_build_lock", lambda fd: None)

    def inner(*args, **kwargs):
        args[-1]("parsing")
        return expected

    monkeypatch.setattr(cli, "_archive_and_build_locked", inner)
    result = cli._archive_and_build(tmp_path, progress=phases.append)
    assert result is expected
    assert phases == ["waiting_for_lock", "parsing"]


def test_status_tool_is_registered():
    from synapt.recall import server

    registered = []

    class FakeMCP:
        def tool(self):
            def decorate(fn):
                registered.append(getattr(fn, "__name__", repr(fn)))
                return fn
            return decorate

    server.register_tools(FakeMCP())
    assert "recall_build" in registered
    assert "recall_build_status" in registered


@pytest.mark.parametrize(
    "phase", ["stopped_before_save", "stopped_first_build", "stopped_after_save", "stopped_unsure_save"]
)
def test_a_running_receipt_may_hold_every_phase_a_stopped_build_reports(tmp_path, phase):
    from synapt.recall import server
    from synapt.recall.cli import BUILD_NOT_FINISHED

    assert phase in BUILD_NOT_FINISHED
    receipt = _running_receipt("build_0123456789ab", os.getpid())
    receipt["phase"] = phase
    server._write_build_receipt(tmp_path.resolve(), receipt)
    path = server._build_receipt_path(tmp_path.resolve(), receipt["build_id"])
    assert server._read_build_receipt(path)["phase"] == phase

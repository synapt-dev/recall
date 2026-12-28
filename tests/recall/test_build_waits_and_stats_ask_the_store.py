"""`synapt build` waits for the chunk-embedding build it starts; `recall_stats` asks the store, not its own flag.

R10 a build that started a background build does not return before the vectors are written.
R11 recall_stats reports the vectors ON DISK: "Embeddings: N of M chunks", or "not built" plus the command,
    whatever embeddings flag its own load used (it loads without embeddings, so that flag said "not requested").
R12 a claim whose process is gone holds nobody up, and a build that waited for another finishes what that one left.
"""

import json
import os
import subprocess
import sys
import threading
import time
from unittest.mock import patch

from synapt.recall import cli
from synapt.recall.core import TranscriptChunk, TranscriptIndex
from synapt.recall.storage import RecallDB

_DIM = 384
_PROVIDER = "synapt.recall.embeddings.get_embedding_provider"


class _Slow:
    def __init__(self, gate):
        self.gate = gate

    def embed(self, texts):
        if len(texts) > 1:
            assert self.gate.wait(15)
        return [[0.2] * _DIM for _ in texts]

    def embed_single(self, text):
        return self.embed([text])[0]


def _chunks(n=3):
    return [
        TranscriptChunk(id=f"c{i}", session_id=f"s{i}", timestamp=f"2026-01-0{i + 1}T10:00:00Z", turn_index=0,
                        user_text=f"question {i} about deployment", assistant_text=f"answer {i}")
        for i in range(n)
    ]


def test_R10_wait_for_embeddings_does_not_return_before_the_vectors_are_written(tmp_path):
    gate = threading.Event()
    db = RecallDB(tmp_path / "recall.db")
    chunks = _chunks()
    db.save_chunks(chunks)
    with patch(_PROVIDER, return_value=_Slow(gate)):
        index = TranscriptIndex(chunks, use_embeddings=True, cache_dir=tmp_path, db=db)
    lines = []
    threading.Timer(0.5, gate.set).start()
    cli._wait_for_embeddings(index, poll=0.1, say=lines.append)
    assert db.embedded_chunk_count() == 3, (db.embedded_chunk_count(), lines)
    assert lines and lines[-1].startswith("[build] Embeddings: 3 of 3"), lines


def test_R10b_a_store_with_no_build_started_returns_at_once(tmp_path):
    db = RecallDB(tmp_path / "recall.db")
    chunks = _chunks()
    db.save_chunks(chunks)
    index = TranscriptIndex(chunks, use_embeddings=False, cache_dir=tmp_path, db=db)
    lines = []
    cli._wait_for_embeddings(index, say=lines.append)
    assert lines == []


def _stats_for(tmp_path, monkeypatch, index):
    from synapt.recall import server
    monkeypatch.setattr(server, "project_index_dir", lambda *a, **k: tmp_path)
    monkeypatch.setattr(server, "_get_index", lambda *a, **k: index)
    return server.recall_stats()


def _embeddings_line(text):
    return next(line for line in text.splitlines() if line.startswith("Embeddings:"))


def test_R11_stats_say_not_built_and_name_the_command_on_a_keyword_only_store(tmp_path, monkeypatch):
    db = RecallDB(tmp_path / "recall.db")
    chunks = _chunks()
    db.save_chunks(chunks)
    # loaded WITHOUT embeddings, the way recall_stats loads it: its own flag says "not requested"
    index = TranscriptIndex(chunks, use_embeddings=False, cache_dir=tmp_path, db=db)
    line = _embeddings_line(_stats_for(tmp_path, monkeypatch, index))
    assert "not built" in line and "0 of 3" in line and "synapt recall build" in line, line


def test_R11b_stats_count_the_vectors_on_disk(tmp_path, monkeypatch):
    db = RecallDB(tmp_path / "recall.db")
    chunks = _chunks()
    db.save_chunks(chunks)
    rowids = [r[0] for r in db._conn.execute("SELECT rowid FROM chunks").fetchall()]
    db.save_embeddings({r: [0.1] * _DIM for r in rowids[:2]})
    index = TranscriptIndex(chunks, use_embeddings=False, cache_dir=tmp_path, db=db)
    line = _embeddings_line(_stats_for(tmp_path, monkeypatch, index))
    assert line.startswith("Embeddings: 2 of 3 chunks"), line


def test_R11c_stats_through_the_servers_own_load_report_a_running_build_then_the_count(tmp_path, monkeypatch):
    """The server's own load starts the first build; recall_stats reads the build's claim in the store and prints
    "building" while it runs, and the vector count once it ends."""
    from synapt.recall import server

    db = RecallDB(tmp_path / "recall.db")
    chunks = _chunks()
    TranscriptIndex(chunks, use_embeddings=False, cache_dir=tmp_path, db=db).save(tmp_path)
    assert db.embedded_chunk_count() == 0
    monkeypatch.setattr(server, "project_index_dir", lambda *a, **k: tmp_path)
    for name in ("_cached_has_embeddings", "_cached_mtime", "_cached_dir", "_cached_token"):
        monkeypatch.setattr(server, name, getattr(server, name))  # restored at teardown
    monkeypatch.setattr(server, "_cached_index", None)
    gate = threading.Event()
    try:
        with patch(_PROVIDER, return_value=_Slow(gate)):
            server._get_index()
            during = _embeddings_line(server.recall_stats())
            assert during == "Embeddings: building, 0 of 3 chunks", during
            gate.set()
            server._cached_index._embedding_build_thread.join(15)
        after = _embeddings_line(server.recall_stats())
        assert after.startswith("Embeddings: 3 of 3 chunks"), after
    finally:
        gate.set()


def test_R10c_wait_for_embeddings_also_waits_for_another_process_building_the_store(tmp_path):
    from synapt.recall.core import EMBED_CLAIM_STALE_S
    db = RecallDB(tmp_path / "recall.db")
    chunks = _chunks()
    db.save_chunks(chunks)
    assert db.claim_embedding_build("other:1", EMBED_CLAIM_STALE_S)  # another server holds the build
    with patch(_PROVIDER, return_value=_Slow(threading.Event())):
        index = TranscriptIndex(chunks, use_embeddings=True, cache_dir=tmp_path, db=db)
    assert getattr(index, "_embedding_build_thread", None) is None
    lines = []

    def other_server_finishes():
        # another server is another connection, made in its own thread (a sqlite handle is per thread)
        other = RecallDB(tmp_path / "recall.db")
        rowids = [r[0] for r in other._conn.execute("SELECT rowid FROM chunks").fetchall()]
        other.save_embeddings({r: [0.3] * _DIM for r in rowids})
        other.release_embedding_build("other:1")
        other.close()

    threading.Timer(0.4, other_server_finishes).start()
    cli._wait_for_embeddings(index, poll=0.1, say=lines.append)
    assert db.embedded_chunk_count() == 3, (db.embedded_chunk_count(), lines)
    assert lines[-1] == "[build] Embeddings: 3 of 3 chunks", lines


def _a_process_that_is_gone():
    gone = subprocess.Popen([sys.executable, "-c", ""])
    gone.wait()
    return gone.pid


def _ready():
    gate = threading.Event()
    gate.set()
    return _Slow(gate)


def test_R12_a_build_after_a_search_that_left_its_claim_builds_at_once(tmp_path):
    """A one-shot search starts the first build in a thread, takes the claim and exits. The build after it waited out
    the claim, five minutes, and then ended with no vector made."""
    db = RecallDB(tmp_path / "recall.db")
    chunks = _chunks()
    db.save_chunks(chunks)
    assert db.claim_embedding_build(f"{_a_process_that_is_gone()}:1", 300.0)
    lines = []
    with patch(_PROVIDER, return_value=_ready()):
        index = TranscriptIndex(chunks, use_embeddings=True, cache_dir=tmp_path, db=db)
        assert getattr(index, "_embedding_build_thread", None) is not None, "the dead search still holds the build"
        cli._wait_for_embeddings(index, poll=0.05, say=lines.append)
    assert db.embedded_chunk_count() == 3, lines


def test_R12b_a_builder_that_ends_half_way_leaves_the_rest_to_the_one_waiting(tmp_path):
    db = RecallDB(tmp_path / "recall.db")
    chunks = _chunks()
    db.save_chunks(chunks)
    assert db.claim_embedding_build("other:1", 300.0)
    lines = []

    def other_ends_after_one():
        other = RecallDB(tmp_path / "recall.db")
        rowid = other._conn.execute("SELECT rowid FROM chunks").fetchone()[0]
        other.save_embeddings({rowid: [0.3] * _DIM})
        other.release_embedding_build("other:1")
        other.close()

    with patch(_PROVIDER, return_value=_ready()):
        index = TranscriptIndex(chunks, use_embeddings=True, cache_dir=tmp_path, db=db)
        assert getattr(index, "_embedding_build_thread", None) is None
        threading.Timer(0.3, other_ends_after_one).start()
        cli._wait_for_embeddings(index, poll=0.05, say=lines.append)
    assert db.embedded_chunk_count() == 3, lines
    assert lines[-1].startswith("[build] Embeddings: 3 of 3"), lines


def test_R12c_only_a_process_of_this_computer_is_asked_for(tmp_path):
    """A number from another computer that shares the store says nothing here; neither does a claim an older version
    wrote, with no computer named; nor an owner that is no process. A process that runs keeps its claim."""
    db = RecallDB(tmp_path / "recall.db")
    gone = f"{_a_process_that_is_gone()}:1"
    assert db.claim_embedding_build(gone, 300.0) and db.embedding_build_claim(300.0) is None
    assert db.claim_embedding_build(f"{os.getpid()}:1", 300.0) and db.embedding_build_claim(300.0) is not None
    db.release_embedding_build(f"{os.getpid()}:1")
    assert db.claim_embedding_build("other:1", 300.0) and db.embedding_build_claim(300.0) is not None
    db.release_embedding_build("other:1")
    db.set_metadata(db.EMBED_CLAIM_KEY, json.dumps({"owner": gone, "ts": time.time()}))
    assert db.embedding_build_claim(300.0) is not None, "a claim with no computer named waits for its time"
    db.set_metadata(db.EMBED_CLAIM_KEY, json.dumps({"owner": gone, "ts": time.time(), "host": "another"}))
    assert db.embedding_build_claim(300.0) is not None


def test_R12d_a_sandbox_that_cannot_see_the_builder_leaves_its_claim(tmp_path, monkeypatch):
    """A sandboxed shell on Linux has the host's name and process numbers of its own. A search in it took the claim of
    a build that ran outside, and that build stopped half way."""
    db = RecallDB(tmp_path / "recall.db")
    gone = f"{_a_process_that_is_gone()}:1"
    # Said here and not asked for: with the platform called linux, a Windows run would send this number a Ctrl-C.
    monkeypatch.setattr("synapt.recall.session_start._pid_alive", lambda pid: False)
    links = {"now": "pid:[4026531836]"}

    def readlink(path, *a, **k):
        assert path == "/proc/self/ns/pid"
        if links["now"] is None:
            raise OSError("not here")
        return links["now"]

    monkeypatch.setattr("synapt.recall.storage.sys.platform", "linux")
    monkeypatch.setattr("synapt.recall.storage.os.readlink", readlink)
    assert db.claim_embedding_build(gone, 300.0)
    assert db.embedding_build_claim(300.0) is None, "control: where the process can be seen, its end frees the claim"
    links["now"] = "pid:[4026532999]"
    assert db.embedding_build_claim(300.0) is not None
    assert not db.claim_embedding_build("2:1", 300.0)
    links["now"] = None
    assert db.embedding_build_claim(300.0) is not None, "a place that cannot be named asks nobody"
    db.release_embedding_build(gone)
    assert db.claim_embedding_build(gone, 300.0) and db.embedding_build_claim(300.0) is not None

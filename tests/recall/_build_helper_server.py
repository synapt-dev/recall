"""Worker for test_build_helper_memory.py: one server process, run as a subprocess (never imported).

argv[1] is the case as JSON, argv[2] a folder for its records. It makes a store where the server resolves one
(``SYNAPT_RECALL_ROOT``), puts a ``ChildEmbeddings`` on the fake child in the provider cache (what
``use_child_embedder`` resolves to in a server), replaces the memory reader with the case's reading, and searches
through ``server.recall_search``. Every child it starts is written to ``starts.jsonl`` the moment it starts, so the
test can find and stop it even when this process fails. The last line printed is ``RESULT <json>``.

Case keys: ``n_vec`` and ``n_new`` (chunks with and without a vector; with vectors, the stored hash is wrong, so
the store is stale), ``reading_mb`` (null: cannot read), ``flip`` (``{"after_batch": k, "to_mb": m}``: after the
build's k-th batch in its own child the reading becomes m and the held clock moves past the recheck interval),
``holds`` (batch counts at which the build waits; the first search, whose load starts the build, comes before
them) with ``at_hold`` (searches at each hold), ``after`` (searches after the build), ``meet`` (a tag: after the
first search write ``searched-<tag>`` and wait for a ``go`` file before letting the build go on), ``claim_with``
(the other server's record folder: write ``at-claim`` in the own folder and ask for the store's build only when the
other has written it too, so both have opened the store with nobody building), ``store_made`` (use the store already
there), ``make_only`` (make the store and stop).
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from pathlib import Path


def _running(provider) -> bool:
    proc = provider._proc
    return proc is not None and proc.poll() is None


def main() -> None:
    case = json.loads(sys.argv[1])
    out = Path(sys.argv[2])

    from synapt.recall import embeddings, server
    from synapt.recall.core import TranscriptChunk, TranscriptIndex, project_index_dir
    from synapt.recall.sharded_db import ShardedRecallDB
    from synapt.recall.storage import RecallDB

    index_dir = project_index_dir()
    print("store:", index_dir, flush=True)
    n_vec, n_new = case["n_vec"], case["n_new"]
    if not case.get("store_made"):
        index_dir.mkdir(parents=True, exist_ok=True)
        words = "deploy pipeline cache build index vector search save lock child memory nice batch store".split()
        chunks = [
            TranscriptChunk(
                id=f"c{i}", session_id=f"session-{i // 20:05d}", timestamp=f"2026-11-{1 + i % 28:02d}T10:00:00Z",
                turn_index=i % 20,
                user_text=f"question {i} about the {words[i % len(words)]} and the {words[(i * 7) % len(words)]}",
                assistant_text=f"answer {i}: {words[(i * 3) % len(words)]} " * 5,
            )
            for i in range(n_vec + n_new)
        ]
        db = ShardedRecallDB.open(index_dir)
        db.save_chunks(chunks)
        db.close()
        index = TranscriptIndex.load(index_dir, use_embeddings=False)
        if n_vec:
            index._db.save_embeddings({index._idx_to_rowid[i]: [0.01 * (i % 50)] * 384 for i in range(n_vec)})
            index._db.set_metadata("embedding_hash", "0" * 16)
        index._db.close()
    if case.get("make_only"):
        return

    reading = [case["reading_mb"]]
    reads = [0]
    clock = [0.0]

    def reader():
        reads[0] += 1
        return None if reading[0] is None else int(reading[0] * 1024 * 1024)

    embeddings.available_memory_bytes = reader
    embeddings._clock = lambda: clock[0]

    made = []
    start = embeddings.ChildEmbeddings._start

    def logged_start(self):
        start(self)
        made.append(self)
        with open(out / "starts.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"pid": self._proc.pid, "nice": self._nice,
                                "thread": threading.current_thread().name}) + "\n")

    embeddings.ChildEmbeddings._start = logged_start

    if case.get("claim_with"):
        claim = RecallDB.claim_embedding_build  # the sharded store hands the call to this class

        def met_claim(self, *args, **kwargs):
            (out / "at-claim").write_text("1", encoding="utf-8")
            for _ in range(2400):
                if (Path(case["claim_with"]) / "at-claim").exists():
                    return claim(self, *args, **kwargs)
                time.sleep(0.05)
            raise AssertionError("the other server never came to the claim")

        RecallDB.claim_embedding_build = met_claim

    holds = case.get("holds", [])
    reached = [threading.Event() for _ in holds]
    released = [threading.Event() for _ in holds]
    batches = []
    embed = embeddings.ChildEmbeddings.embed

    def held_embed(self, texts):
        build = threading.current_thread().name == "synapt-embedding-build"
        if build:
            for i, at in enumerate(holds):
                if at == len(batches) and not released[i].is_set():
                    reached[i].set()
                    assert released[i].wait(120), "the row never let the build go on"
        vectors = embed(self, texts)
        if build:
            batches.append({"nice": self._nice, "pid": self._proc.pid})
            flip = case.get("flip")
            if flip and self._nice > 0 and len(batches) == flip["after_batch"]:
                reading[0] = flip["to_mb"]
                clock[0] += getattr(embeddings, "MEMORY_RECHECK_S", 15.0) + 1
        return vectors

    embeddings.ChildEmbeddings.embed = held_embed

    shared = embeddings.ChildEmbeddings(cmd=[sys.executable, "-m", "synapt.recall.embed_child"])
    embeddings._singleton_cache[True] = (True, shared)

    replies = [server.recall_search("deploy pipeline cache")]  # its load starts the build
    if case.get("meet"):
        (out / f"searched-{case['meet']}").write_text("1", encoding="utf-8")
        for _ in range(2400):
            if (out / "go").exists():
                break
            time.sleep(0.05)
    not_reached = []
    building = getattr(server._cached_index, "_embedding_build_thread", None) is not None
    for i, at in enumerate(holds):
        if not building:  # the store's claim gave the build to another server
            released[i].set()
            continue
        if not reached[i].wait(120):
            not_reached.append(at)
        for _ in range(case.get("at_hold", [0] * len(holds))[i]):
            replies.append(server.recall_search("deploy pipeline cache"))
        released[i].set()
    index = server._cached_index
    thread = getattr(index, "_embedding_build_thread", None)
    if thread is not None:
        thread.join(120)
    shared_pid = shared._proc.pid if _running(shared) else None
    own_left = [p._proc.pid for p in made if p is not shared and _running(p)]
    for _ in range(case.get("after", 0)):
        replies.append(server.recall_search("deploy pipeline cache"))
    result = {
        "store": str(index_dir),
        "replies": replies,
        "reads": reads[0],
        "batches": batches,
        "holds_not_reached": not_reached,
        "build_alive": thread is not None and thread.is_alive(),
        "built_here": thread is not None,
        "embedded": index._db.embedded_chunk_count(),
        "total": n_vec + n_new,
        "status": index._embedding_status,
        "own_left_running": own_left,
        "shared_pid_after_build": shared_pid,
        "shared_pid_at_end": shared._proc.pid if _running(shared) else None,
    }
    server._invalidate_cache()
    for provider in made:
        provider.close()
    print("RESULT " + json.dumps(result), flush=True)


if __name__ == "__main__":
    main()

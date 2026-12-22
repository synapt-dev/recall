"""A reload lets go of the old index before it loads the new one, then hands the freed heap back.

Measured 2026-12-21: a recall MCP server grew from about 1.5 GB to 3 GB within minutes while a
sleeping seat's tools wrote to the store and searched it. `_get_index` kept the old index referenced
until `TranscriptIndex.load` returned, so every reload held two whole indexes, and only the idle
release ran gc and the allocator trim, so the freed one stayed resident.
"""

from __future__ import annotations

import gc
import weakref

import pytest

from synapt.recall import server


class _Index:
    """A stand-in index that a weakref can follow (SimpleNamespace cannot be weakly referenced)."""

    def __init__(self, label: str) -> None:
        self.label = label
        self.chunks: list = []
        self._db = None


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setenv("RECALL_RELOAD_MIN_AGE_S", "0")
    index_dir = tmp_path / "index"
    index_dir.mkdir()
    db = index_dir / "recall.db"
    db.write_bytes(b"first")
    monkeypatch.setattr(server, "_cached_index", None)
    monkeypatch.setattr(server, "_cached_mtime", 0.0)
    monkeypatch.setattr(server, "_cached_dir", None)
    monkeypatch.setattr(server, "_cached_has_embeddings", False)
    monkeypatch.setattr(server, "_cached_loaded_at", None)
    monkeypatch.setattr(server, "_reload_requested", False)
    monkeypatch.setattr(server, "project_index_dir", lambda: index_dir)
    trims: list[int] = []
    monkeypatch.setattr(server, "_trim_allocator", lambda: trims.append(1))
    return {"db": db, "trims": trims}


def _change(db) -> None:
    """Move the store stamp the way another writer would."""
    db.write_bytes(db.read_bytes() + b"x")
    stat = db.stat()
    import os

    os.utime(db, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10_000_000))


def test_r1_a_reload_drops_the_old_index_before_it_loads_the_new_one(store, monkeypatch):
    seen: dict[str, object] = {}
    loads: list[str] = []

    def fake_load(directory, use_embeddings=False):
        if loads:
            gc.collect()
            seen["old_alive_during_load"] = seen["old_ref"]() is not None
        loads.append("load")
        return _Index(f"index-{len(loads)}")

    monkeypatch.setattr(server.TranscriptIndex, "load", fake_load)
    first = server._get_index()
    seen["old_ref"] = weakref.ref(first)
    del first
    _change(store["db"])
    second = server._get_index()

    assert loads == ["load", "load"], "fixture check: the changed store forced a reload"
    assert second.label == "index-2"
    assert seen["old_alive_during_load"] is False


def test_r2_a_reload_hands_the_freed_heap_back_before_loading(store, monkeypatch):
    order: list[str] = []

    def fake_load(directory, use_embeddings=False):
        order.append("load")
        return _Index("x")

    monkeypatch.setattr(server.TranscriptIndex, "load", fake_load)
    monkeypatch.setattr(server, "_trim_allocator", lambda: order.append("trim"))
    server._get_index()
    assert order == ["load"], "control: a first load has nothing to free, so no trim"
    _change(store["db"])
    server._get_index()
    assert order == ["load", "trim", "load"]


def test_r7_an_index_in_a_reference_cycle_is_collected_before_the_trim(store, monkeypatch):
    """Dropping the last name does not free an index that is part of a cycle; the trim needs gc first."""
    alive_at_trim: list[bool] = []
    refs: list[weakref.ref] = []

    def fake_load(directory, use_embeddings=False):
        index = _Index("x")
        index.me = index
        refs.append(weakref.ref(index))
        return index

    monkeypatch.setattr(server.TranscriptIndex, "load", fake_load)
    monkeypatch.setattr(server, "_trim_allocator", lambda: alive_at_trim.append(refs[0]() is not None))
    gc.disable()  # an automatic collection must not do the work this row checks
    try:
        server._get_index()
        assert refs[0]() is not None, "control: the first index is alive before the reload"
        _change(store["db"])
        server._get_index()
    finally:
        gc.enable()
    assert alive_at_trim == [False]


def test_r3_a_reload_that_fails_leaves_no_index_and_the_next_call_loads(store, monkeypatch):
    calls: list[str] = []

    def fake_load(directory, use_embeddings=False):
        calls.append("load")
        if len(calls) == 2:
            raise OSError("disk went away")
        return _Index(f"index-{len(calls)}")

    monkeypatch.setattr(server.TranscriptIndex, "load", fake_load)
    server._get_index()
    _change(store["db"])
    with pytest.raises(Exception):
        server._get_index()
    assert server._cached_index is None
    third = server._get_index()
    assert third.label == "index-3"


def test_r4_control_an_unchanged_store_reuses_the_index_without_a_trim(store, monkeypatch):
    calls: list[str] = []
    monkeypatch.setattr(
        server.TranscriptIndex, "load", lambda d, use_embeddings=False: calls.append("load") or _Index("x")
    )
    first = server._get_index()
    second = server._get_index()
    assert first is second
    assert calls == ["load"]
    assert store["trims"] == []


class _Diag:
    total_chunks = 1


class _MissIndex(_Index):
    """An index whose lookup finds nothing, so recall_quick takes its semantic fallback."""

    def __init__(self, label: str) -> None:
        super().__init__(label)
        self._last_diagnostics = _Diag()

    def lookup(self, *args, **kwargs):
        return ""


def test_r5_the_quick_fallback_lets_go_of_the_keyword_index_before_the_reload(store, monkeypatch):
    seen: dict[str, object] = {}

    def fake_load(directory, use_embeddings=False):
        if use_embeddings:
            gc.collect()
            seen["keyword_alive_during_load"] = seen["keyword_ref"]() is not None
            return _MissIndex("semantic")
        index = _MissIndex("keyword")
        seen["keyword_ref"] = weakref.ref(index)
        return index

    monkeypatch.setattr(server.TranscriptIndex, "load", fake_load)
    monkeypatch.setattr(server, "_query_freshness_line", lambda index_dir: "")
    server._recall_quick_impl("a question nobody saved", semantic_fallback=True)

    assert "keyword_alive_during_load" in seen, "fixture check: the fallback reloaded with embeddings"
    assert seen["keyword_alive_during_load"] is False


def test_r6_control_without_the_fallback_no_second_load(store, monkeypatch):
    loads: list[bool] = []
    monkeypatch.setattr(
        server.TranscriptIndex, "load",
        lambda d, use_embeddings=False: loads.append(use_embeddings) or _MissIndex("keyword"),
    )
    monkeypatch.setattr(server, "_query_freshness_line", lambda index_dir: "")
    server._recall_quick_impl("a question nobody saved", semantic_fallback=False)
    assert loads == [False]

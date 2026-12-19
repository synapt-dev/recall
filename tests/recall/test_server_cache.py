from __future__ import annotations

from types import SimpleNamespace

from synapt.recall import server


import pytest as _pytest


@_pytest.fixture(autouse=True)
def _reload_on_every_outside_write(monkeypatch):
    """These rows test the store stamp itself, so they turn off the 300 s reuse rule (RECALL_RELOAD_MIN_AGE_S=0);
    the rule has its own rows in test_quick_budget.py."""
    monkeypatch.setenv("RECALL_RELOAD_MIN_AGE_S", "0")


def test_get_index_reuses_embedding_cache_without_false_missing_index(tmp_path, monkeypatch):
    index_dir = tmp_path / "index"
    index_dir.mkdir()
    (index_dir / "recall.db").write_bytes(b"placeholder")

    fake_index = SimpleNamespace(chunks=[], _db=None)
    calls: list[tuple[object, bool]] = []

    def fake_load(directory, use_embeddings=False):
        calls.append((directory, use_embeddings))
        return fake_index

    monkeypatch.setattr(server, "_cached_index", None)
    monkeypatch.setattr(server, "_cached_mtime", 0.0)
    monkeypatch.setattr(server, "_cached_dir", None)
    monkeypatch.setattr(server, "_cached_has_embeddings", False)
    monkeypatch.setattr(server, "project_index_dir", lambda: index_dir)
    monkeypatch.setattr(server.TranscriptIndex, "load", fake_load)

    first = server._get_index(use_embeddings=True)
    second = server._get_index(use_embeddings=True)

    assert first is fake_index
    assert second is fake_index
    assert calls == [(index_dir, True)]
    assert server._cached_has_embeddings is True


def test_get_index_reloads_when_another_writer_changes_the_wal(
    tmp_path, monkeypatch
):
    index_dir = tmp_path / "index"
    index_dir.mkdir()
    (index_dir / "recall.db").write_bytes(b"base")
    wal = index_dir / "recall.db-wal"
    wal.write_bytes(b"first")
    loaded = [SimpleNamespace(chunks=[], _db=None) for _ in range(2)]
    calls = 0

    def fake_load(directory, use_embeddings=False):
        nonlocal calls
        value = loaded[calls]
        calls += 1
        return value

    monkeypatch.setattr(server, "_cached_index", None)
    monkeypatch.setattr(server, "_cached_mtime", ())
    monkeypatch.setattr(server, "_cached_dir", None)
    monkeypatch.setattr(server, "_cached_has_embeddings", False)
    monkeypatch.setattr(server, "project_index_dir", lambda: index_dir)
    monkeypatch.setattr(server.TranscriptIndex, "load", fake_load)

    first = server._get_index(use_embeddings=False)
    wal.write_bytes(b"second-write")
    second = server._get_index(use_embeddings=False)

    assert first is loaded[0]
    assert second is loaded[1]
    assert calls == 2


def test_get_index_recognizes_a_sharded_index_without_legacy_files(
    tmp_path, monkeypatch
):
    index_dir = tmp_path / "index"
    index_dir.mkdir()
    (index_dir / "index.db").write_bytes(b"sharded-index")
    fake_index = SimpleNamespace(chunks=[], _db=None)
    monkeypatch.setattr(server, "_cached_index", None)
    monkeypatch.setattr(server, "_cached_mtime", ())
    monkeypatch.setattr(server, "_cached_dir", None)
    monkeypatch.setattr(server, "_cached_has_embeddings", False)
    monkeypatch.setattr(server, "project_index_dir", lambda: index_dir)
    monkeypatch.setattr(
        server.TranscriptIndex,
        "load",
        lambda directory, use_embeddings=False: fake_index,
    )

    assert server._get_index(use_embeddings=False) is fake_index


def test_label_empty_result_surfaces_skipped_lines(tmp_path, monkeypatch):
    """A line-level skip must reach the MCP-facing freshness banner the same
    way a skipped-oversize FILE already does -- the prior
    version never wired skipped_lines past a local variable in build_index(),
    so this banner path (and the freshness manifest key it reads from) never
    existed for it."""
    from synapt.recall import freshness as freshness_module
    from synapt.recall.freshness import IndexFreshness

    verdict = IndexFreshness(
        stale=False,
        build_timestamp="2026-08-06T11:00:00",
        scanned="archive",
        skipped_lines=[{"session_id": "huge-session", "byte_offset": 42, "size": 6_000_000}],
    )
    monkeypatch.setattr(freshness_module, "check_index_freshness", lambda **kw: verdict)

    out = server._label_empty_result("No results found.", tmp_path)

    assert "huge-session" in out
    assert "6,000,000" in out
    assert "SYNAPT_MAX_TRANSCRIPT_LINE_BYTES" in out


def _two_loads(tmp_path, monkeypatch):
    index_dir = tmp_path / "index"
    index_dir.mkdir()
    (index_dir / "index.db").write_bytes(b"base")
    wal = index_dir / "index.db-wal"
    wal.write_bytes(b"first")
    loaded = [SimpleNamespace(chunks=[], _db=None) for _ in range(2)]
    calls = []

    def fake_load(directory, use_embeddings=False):
        calls.append(directory)
        return loaded[len(calls) - 1]

    monkeypatch.setattr(server, "_cached_index", None)
    monkeypatch.setattr(server, "_cached_mtime", ())
    monkeypatch.setattr(server, "_cached_dir", None)
    monkeypatch.setattr(server, "_cached_has_embeddings", False)
    monkeypatch.setattr(server, "project_index_dir", lambda: index_dir)
    monkeypatch.setattr(server.TranscriptIndex, "load", fake_load)
    return wal, loaded, calls


def test_the_servers_own_write_does_not_reload_the_index(tmp_path, monkeypatch):
    """Access tracking writes the WAL at the end of every search; read as another writer,
    it reloaded the whole index (275k chunks, 10-50 s) on the next call."""
    wal, loaded, calls = _two_loads(tmp_path, monkeypatch)

    first = server._get_index(use_embeddings=False)
    with first._own_write():
        wal.write_bytes(b"first+access-rows")
    second = server._get_index(use_embeddings=False)

    assert second is first is loaded[0]
    assert len(calls) == 1


def test_another_writer_before_our_own_write_still_reloads(tmp_path, monkeypatch):
    wal, loaded, calls = _two_loads(tmp_path, monkeypatch)

    first = server._get_index(use_embeddings=False)
    wal.write_bytes(b"another-writer")
    with first._own_write():
        wal.write_bytes(b"another-writer+access-rows")
    second = server._get_index(use_embeddings=False)

    assert first is loaded[0]
    assert second is loaded[1]
    assert len(calls) == 2

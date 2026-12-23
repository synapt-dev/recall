"""An open server loads its index again once a full build is published, and not for the small writes of others.

A full build writes a new generation and then deletes the side-table turns it took in. A server that kept its
index of the older generation for the usual five minutes would find those turns in neither place. In a store in
one file, the kind a new store is, a build writes every chunk again under a new row number, with the same effect.
"""

from __future__ import annotations

import shutil

import pytest

from synapt.recall import server
from synapt.recall.core import TranscriptChunk
from synapt.recall.generations import rebuild_and_publish
from synapt.recall.storage import RecallDB


def _chunk(sid: str, turn: int, text: str) -> TranscriptChunk:
    return TranscriptChunk(
        id=f"{sid}:t{turn}", session_id=sid, timestamp=f"2026-08-30T00:00:{turn:02d}Z", turn_index=turn,
        user_text=text, assistant_text="", files_touched=["src/graph/repair.py"],
    )


BASE = [_chunk("base", 0, "the quarry question")]
TAIL = [_chunk("tail", 0, "the lantern question"), _chunk("tail", 1, "the harbour question")]


def _main(index_dir):
    return next(p for p in (index_dir / "recall.db", index_dir / "index.db") if p.exists())


def _save_all(index_dir, chunks) -> None:
    if _main(index_dir).name == "index.db":
        rebuild_and_publish(index_dir, chunks)
        return
    db = RecallDB(index_dir / "recall.db")
    db.save_chunks(chunks)
    db.close()


def _write_tail(index_dir) -> None:
    """What another server's refresh of one session writes."""
    db = RecallDB(_main(index_dir))
    db.replace_query_tail(
        source_key="k", session_id="tail", rewind_offset=0, chunks=TAIL,
        cursor={
            "transcript_path": "/none/source.jsonl", "observed_complete_offset": 1, "rewind_offset": 0,
            "rewind_turn_index": 0, "source_size": 1, "source_mtime_ns": 1, "observed_prefix_sha256": "digest",
            "latest_projected_timestamp": "", "last_attempt_at": "2026-08-30T00:00:00+00:00",
            "last_success_at": "2026-08-30T00:00:00+00:00", "suppresses_base": False,
        },
    )
    db.close()


@pytest.fixture(params=["one file", "split"])
def index_dir(request, tmp_path, monkeypatch):
    path = tmp_path / "index"
    path.mkdir()
    RecallDB(path / ("recall.db" if request.param == "one file" else "index.db")).close()
    _save_all(path, BASE)
    _write_tail(path)
    monkeypatch.delenv("RECALL_RELOAD_MIN_AGE_S", raising=False)
    monkeypatch.setattr(server, "project_index_dir", lambda: path)
    for name in ("_cached_index", "_cached_token", "_cached_dir", "_cached_loaded_at"):
        monkeypatch.setattr(server, name, None)
    monkeypatch.setattr(server, "_cached_mtime", ())
    monkeypatch.setattr(server, "_cached_has_embeddings", False)
    monkeypatch.setattr(server, "_reload_requested", False)
    yield path
    server._invalidate_cache()


def _said(index, session: str = "tail") -> list[str]:
    return [c.user_text for c in index.session_tail(session)]


def _full_build(index_dir) -> None:
    """What another server's full build does to the store: save the turns, then delete the side-table rows."""
    _save_all(index_dir, BASE + TAIL)
    db = RecallDB(_main(index_dir))
    db.clear_query_tail("k")
    db.close()


def test_a_published_build_is_loaded_at_the_next_call(index_dir):
    held = server._get_index(use_embeddings=False)
    _full_build(index_dir)

    index = server._get_index(use_embeddings=False)
    assert index is not held
    assert _said(index) == ["the lantern question", "the harbour question"]
    assert _said(index, "base") == ["the quarry question"], "a turn from before the build lost its text"
    assert "the harbour question" in index.lookup_files("repair.py")
    assert "the harbour question" in index.lookup("harbour", max_chunks=3)
    assert server._get_index(use_embeddings=False) is index, "one build is one load"


def test_a_small_write_of_another_server_does_not_load_again(index_dir):
    held = server._get_index(use_embeddings=False)
    _write_tail(index_dir)
    assert server._get_index(use_embeddings=False) is held
    assert _said(held) == ["the lantern question", "the harbour question"]
    assert _said(held, "base") == ["the quarry question"]


@pytest.mark.parametrize("build", [_full_build, lambda path: _save_all(path, BASE + TAIL)], ids=["whole", "only-publishes"])
def test_a_build_that_ends_during_a_load_is_loaded_at_the_next_call(index_dir, monkeypatch, build):
    """On a large store a load takes about a minute, so a build can publish inside one. A build that has published
    and not yet cleared the side table has written nothing to the file that the index has open."""
    load = server.TranscriptIndex.load

    def slow_load(*args, **kwargs):
        index = load(*args, **kwargs)
        monkeypatch.setattr(server.TranscriptIndex, "load", load)
        build(index_dir)
        return index

    monkeypatch.setattr(server.TranscriptIndex, "load", slow_load)
    held = server._get_index(use_embeddings=False)
    index = server._get_index(use_embeddings=False)
    assert index is not held
    assert _said(index) == ["the lantern question", "the harbour question"]
    assert server._get_index(use_embeddings=False) is index, "one build is one load"


@pytest.fixture
def only_side_table(index_dir):
    """The first day of a new user: turns in the side table, and no full build yet."""
    for path in [*index_dir.iterdir()]:
        shutil.rmtree(path) if path.is_dir() else path.unlink()
    yield index_dir


@pytest.mark.parametrize("main", ["recall.db", "index.db"])
def test_the_first_build_of_a_store_is_loaded_at_the_next_call(only_side_table, main):
    RecallDB(only_side_table / main).close()
    _write_tail(only_side_table)
    held = server._get_index(use_embeddings=False)
    assert _said(held) == ["the lantern question", "the harbour question"]
    assert server._get_index(use_embeddings=False) is held, "no build yet, no second load"
    _full_build(only_side_table)

    index = server._get_index(use_embeddings=False)
    assert index is not held
    assert "the quarry question" in index.lookup("quarry", max_chunks=3)
    assert "the harbour question" in index.lookup("harbour", max_chunks=3)
    assert server._get_index(use_embeddings=False) is index, "one build is one load"


def test_a_store_whose_base_turns_are_all_in_the_side_table_does_not_load_again(index_dir):
    """A user's only session goes on after a build: the side table hides every base row, so the index holds none."""
    _save_all(index_dir, TAIL)
    held = server._get_index(use_embeddings=False)
    assert held is not None and {c.id for c in held.chunks} == {"tail:t0", "tail:t1"}
    assert server._get_index(use_embeddings=False) is held

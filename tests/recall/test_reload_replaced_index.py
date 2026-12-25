"""A store file replaced under its name reloads at once; one that grew, or is only gone, keeps the wait.

An import moves the store aside and puts another in its place. The server held the old files open and searched
them until RELOAD_MIN_AGE_S ran out, and a long load that the import overtook could hold them past it.
"""

from __future__ import annotations

import contextlib
import os
import sqlite3
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from synapt.recall import server
from synapt.recall.storage import RecallDB

holds_open = pytest.mark.skipif(sys.platform == "win32", reason="Windows does not let an open store file be replaced")


def _fresh_db(path: Path) -> None:
    """A store file made elsewhere, then put under the name, as an import does."""
    RecallDB(path).close()


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setenv("RECALL_RELOAD_MIN_AGE_S", "300")
    index_dir = tmp_path / "index"
    index_dir.mkdir()
    (index_dir / "chunks.jsonl").write_text("{}\n")
    _fresh_db(index_dir / "recall.db")
    for name, value in {
        "_cached_index": None, "_cached_mtime": 0.0, "_cached_dir": None, "_cached_token": None,
        "_cached_has_embeddings": False, "_cached_loaded_at": None, "_reload_requested": False,
        "_own_refresh_in_flight": False,
    }.items():
        monkeypatch.setattr(server, name, value)
    monkeypatch.setattr(server, "project_index_dir", lambda: index_dir)
    monkeypatch.setattr(server, "_trim_allocator", lambda: None)
    state = SimpleNamespace(dir=index_dir, loads=0, during_load=None, names=("recall.db",))

    def fake_load(directory, use_embeddings=False):
        state.loads += 1
        # As the real load: with no store file there, opening one makes an empty one.
        names = [n for n in state.names if (directory / n).exists()] or ["recall.db"]
        dbs = [RecallDB(directory / n) for n in names]
        if state.during_load:
            state.during_load()
            state.during_load = None
        db = dbs[0] if len(dbs) == 1 else SimpleNamespace(_index=dbs[0], _data_dbs=dbs[1:], close=lambda: None)
        return SimpleNamespace(chunks=[], _db=db)

    monkeypatch.setattr(server.TranscriptIndex, "load", staticmethod(fake_load))
    monkeypatch.setattr(server, "_new_build_published", lambda index_dir: False)
    return state


def _swap(path: Path) -> None:
    aside = path.parent.parent / ("new-" + path.name)
    _fresh_db(aside)
    os.replace(aside, path)


@holds_open
def test_a_file_replaced_during_a_load_reloads_on_the_next_call(store):
    store.during_load = lambda: _swap(store.dir / "recall.db")
    server._get_index(use_embeddings=False)
    server._get_index(use_embeddings=False)
    assert store.loads == 2


@holds_open
def test_a_replaced_file_reloads_before_the_wait(store):
    server._get_index(use_embeddings=False)
    _swap(store.dir / "recall.db")
    server._get_index(use_embeddings=False)
    assert store.loads == 2


def test_another_connection_committing_keeps_the_wait(store):
    server._get_index(use_embeddings=False)
    conn = sqlite3.connect(store.dir / "recall.db")
    conn.execute("CREATE TABLE IF NOT EXISTS other_writer (x)")
    conn.commit()
    conn.close()
    server._get_index(use_embeddings=False)
    assert store.loads == 1


def test_a_new_inode_at_every_stat_keeps_the_wait(store, monkeypatch):
    server._get_index(use_embeddings=False)
    real_stat = os.stat
    count = iter(range(10**6, 10**7))

    def flapping(path, *a, **k):
        st = real_stat(path, *a, **k)
        if str(path).endswith("recall.db"):
            return os.stat_result((st.st_mode, next(count), *tuple(st)[2:10]))
        return st

    monkeypatch.setattr(server.os, "stat", flapping)
    server._get_index(use_embeddings=False)
    assert store.loads == 1


@holds_open
def test_a_file_only_gone_keeps_the_old_index_and_writes_nothing(store):
    index = server._get_index(use_embeddings=False)
    os.rename(store.dir / "recall.db", store.dir.parent / "aside.db")
    before = sorted(os.listdir(store.dir))
    assert server._get_index(use_embeddings=False) is index
    assert sorted(os.listdir(store.dir)) == before
    assert store.loads == 1


@holds_open
def test_one_file_split_into_shards_reloads_at_once(store):
    store.names = ("index.db", "data_000.db", "recall.db")
    server._get_index(use_embeddings=False)
    _fresh_db(store.dir / "index.db")
    _fresh_db(store.dir / "data_000.db")
    os.remove(store.dir / "recall.db")
    server._get_index(use_embeddings=False)
    assert store.loads == 2


@holds_open
def test_shards_merged_into_one_file_reloads_at_once(store):
    os.remove(store.dir / "recall.db")
    _fresh_db(store.dir / "index.db")
    _fresh_db(store.dir / "data_000.db")
    store.names = ("index.db", "data_000.db", "recall.db")
    server._get_index(use_embeddings=False)
    os.remove(store.dir / "index.db")
    os.remove(store.dir / "data_000.db")
    _fresh_db(store.dir / "recall.db")
    server._get_index(use_embeddings=False)
    assert store.loads == 2


@holds_open
def test_a_file_replaced_just_after_the_connect_reloads_on_the_next_call(store, monkeypatch):
    from synapt.recall import storage

    real_connect = storage.RecallDB._connect
    swaps = [store.dir / "recall.db"]

    def connect_then_swap(self):
        conn = real_connect(self)
        if swaps and self._path == swaps[0]:
            _swap(swaps.pop())
        return conn

    monkeypatch.setattr(storage.RecallDB, "_connect", connect_then_swap)
    server._get_index(use_embeddings=False)
    server._get_index(use_embeddings=False)
    assert store.loads == 2


@holds_open
def test_a_file_replaced_inside_the_servers_own_write_reloads_on_the_next_call(store):
    index = server._get_index(use_embeddings=False)
    with index._own_write():
        _swap(store.dir / "recall.db")
    server._get_index(use_embeddings=False)
    assert store.loads == 2


@holds_open
def test_a_file_gone_when_the_own_write_ends_reloads_once_the_new_one_is_there(store):
    index = server._get_index(use_embeddings=False)
    with index._own_write():
        os.rename(store.dir / "recall.db", store.dir.parent / "aside.db")
    assert server._get_index(use_embeddings=False) is index
    _fresh_db(store.dir / "recall.db")
    server._get_index(use_embeddings=False)
    assert store.loads == 2


def test_an_own_write_on_an_index_with_no_connection_does_not_reload(store, monkeypatch):
    monkeypatch.setenv("RECALL_RELOAD_MIN_AGE_S", "0")

    def load_without_db(directory, use_embeddings=False):
        store.loads += 1
        return SimpleNamespace(chunks=[], _db=None)

    monkeypatch.setattr(server.TranscriptIndex, "load", staticmethod(load_without_db))
    index = server._get_index(use_embeddings=False)
    with index._own_write():
        (store.dir / "chunks.jsonl").write_text("{}\n{}\n")
    assert server._get_index(use_embeddings=False) is index
    assert store.loads == 1


def _rows_with(folder: Path, needle: str) -> list[str]:
    """Each .db under folder (not below it) holding needle in some row, read by a fresh connection."""
    hits = []
    for db in sorted(folder.glob("*.db")):
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        for (table,) in con.execute("select name from sqlite_master where type='table'"):
            try:
                rows = con.execute(f'select * from "{table}"').fetchall()
            except sqlite3.Error:
                continue
            if any(needle in repr(row) for row in rows):
                hits.append(db.name)
        con.close()
    return sorted(set(hits))


@holds_open
@pytest.mark.parametrize("inside", [False, True], ids=["between-searches", "inside-the-own-write"])
@pytest.mark.parametrize("mode", ["--merge", "--replace"])
def test_a_real_import_from_another_process_is_searched_at_once(tmp_path, monkeypatch, mode, inside):
    home, first, other = tmp_path / "home", tmp_path / "first", tmp_path / "other"
    for folder in (home, first, other):
        folder.mkdir()
    src = str(Path(server.__file__).resolve().parents[2])

    def synapt_in(root: Path, code: str) -> None:
        env = dict(os.environ, PYTHONPATH=src, HOME=str(home), SYNAPT_RECALL_ROOT=str(root))
        subprocess.run([sys.executable, "-c", code], env=env, cwd=root, check=True, capture_output=True, timeout=120)

    save = "from synapt.recall import server; server.recall_save(content=%r, category='fact')"
    synapt_in(other, save % "The zebrafinch ledger lives in drawer nine.")
    archive = tmp_path / "other.synapt-archive"
    cli = "import sys; sys.argv = %r; from synapt.recall.cli import main; main()"
    synapt_in(other, cli % ["synapt", "export", str(archive), "--path", str(other)])
    synapt_in(first, save % "The applewood kiln fires on Tuesdays.")

    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("SYNAPT_RECALL_ROOT", str(first))
    monkeypatch.setenv("RECALL_RELOAD_MIN_AGE_S", "300")
    monkeypatch.chdir(first)
    for name, value in {
        "_cached_index": None, "_cached_mtime": 0.0, "_cached_dir": None, "_cached_token": None,
        "_cached_has_embeddings": False, "_cached_loaded_at": None, "_reload_requested": False,
        "_own_refresh_in_flight": False,
    }.items():
        monkeypatch.setattr(server, name, value)

    assert "applewood" in server.recall_search(query="applewood kiln")
    import_it = cli % ["synapt", "import", str(archive), mode, "--path", str(first)]
    if inside:
        # A search that finds something records it in the store; the import lands while that write is open.
        index, pending = server._cached_index, [import_it]
        real_own_write = index._own_write

        @contextlib.contextmanager
        def own_write_with_an_import():
            with real_own_write():
                yield
                if pending:
                    synapt_in(first, pending.pop())

        monkeypatch.setattr(index, "_own_write", own_write_with_an_import)
        assert "applewood" in server.recall_search(query="applewood kiln tuesdays")
        assert not pending, "the search made no write of its own"
    else:
        synapt_in(first, import_it)
    assert "zebrafinch" in server.recall_search(query="zebrafinch ledger drawer")

    server.recall_save(content="The quokka badge opens gate four.", category="fact")
    assert _rows_with(server.project_index_dir(), "quokka")

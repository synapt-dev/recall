"""The code index's parsers come from installed packages, never from the network.

Each language's parser ships in its own package (tree-sitter-python and so
on). A missing or broken one is named with its reason and what to install,
and its files stay unindexed so a later run picks them up.
"""

from __future__ import annotations

import socket
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

import pytest

import synapt.recall.server as recall_server
from synapt.recall import code_index
from synapt.recall.code_index import index_repo

pytestmark = pytest.mark.skipif(
    not code_index._parser_stack_available(),
    reason="tree-sitter not installed",
)

ONE_EACH = {
    "a.py": "def py_fn():\n    return 1\n",
    "b.js": "function js_fn() { return 1; }\n",
    "c.ts": "function ts_fn(): number { return 1; }\n",
    "d.tsx": "function tsx_fn() { return <div />; }\n",
    "e.rs": "fn rs_fn() -> i32 { 1 }\n",
    "f.go": "package f\n\nfunc go_fn() int { return 1 }\n",
}


@pytest.fixture
def repo(tmp_path: Path, monkeypatch) -> Path:
    monkeypatch.delenv("SYNAPT_RECALL_ROOT", raising=False)
    monkeypatch.delenv("GRIPSPACE_ROOT", raising=False)
    root = tmp_path / "six"
    root.mkdir()
    for name, text in ONE_EACH.items():
        (root / name).write_text(text)
    monkeypatch.setattr(
        "synapt.recall.code_search.recall_server.recall_search",
        lambda query, **kwargs: "No results found.",
    )
    # Load every parser afresh in each test, so a row sees its own packages.
    monkeypatch.setattr(code_index, "_LANGUAGES", {})
    return root


@pytest.fixture
def no_network(monkeypatch):
    """Every socket refuses, as behind a firewall that lets nothing out."""

    def refuse(*args, **kwargs):
        raise OSError("network is shut in this test")

    monkeypatch.setattr(socket, "socket", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)


def _names(db: Path) -> set[str]:
    with closing(sqlite3.connect(str(db))) as conn:
        return {row[0] for row in conn.execute("SELECT name FROM code_symbols")}


def test_all_six_kinds_of_file_are_found_with_the_network_shut(repo, tmp_path, no_network):
    db = tmp_path / "code.db"
    stats = index_repo(repo, db, repo="six")

    assert stats.errors == []
    assert stats.missing_parsers == {}
    assert stats.files_indexed == 6
    assert _names(db) >= {"py_fn", "js_fn", "ts_fn", "tsx_fn", "rs_fn", "go_fn"}


def test_a_missing_package_is_named_with_its_reason_and_the_others_answer(
    repo, tmp_path, monkeypatch, no_network
):
    monkeypatch.setitem(sys.modules, "tree_sitter_go", None)
    db = tmp_path / "code.db"
    stats = index_repo(repo, db, repo="six")

    assert list(stats.missing_parsers) == ["go"]
    reason = stats.missing_parsers["go"]
    assert "no parser for go" in reason
    assert "tree-sitter-go is not installed" in reason
    assert "ModuleNotFoundError" in reason
    assert "synapt[code-index]" in reason
    assert stats.files_indexed == 5
    assert _names(db) >= {"py_fn", "js_fn", "ts_fn", "rs_fn"}
    assert "go_fn" not in _names(db)

    out = recall_server.recall_code("go fn", repo_root=str(repo))
    assert "no parser for go: tree-sitter-go is not installed (ModuleNotFoundError)" in out
    assert "its files are not indexed" in out
    assert "tree-sitter-language-pack" not in out


def test_a_package_put_back_is_found_by_the_next_run(repo, tmp_path, monkeypatch, no_network):
    db = tmp_path / "code.db"
    with monkeypatch.context() as m:
        m.setitem(sys.modules, "tree_sitter_go", None)
        first = index_repo(repo, db, repo="six")
    assert "go" in first.missing_parsers
    assert "go_fn" not in _names(db)

    again = index_repo(repo, db, repo="six")

    assert again.missing_parsers == {}
    assert again.files_indexed == 1
    assert again.files_skipped == 5
    assert "go_fn" in _names(db)


def test_a_broken_package_is_said_as_its_kind_not_as_not_installed(
    repo, tmp_path, monkeypatch, no_network
):
    broken = tmp_path / "broken"
    (broken / "tree_sitter_rust").mkdir(parents=True)
    (broken / "tree_sitter_rust" / "__init__.py").write_text(
        "raise ImportError('_binding.so: cannot open shared object file')\n"
    )
    monkeypatch.syspath_prepend(str(broken))
    monkeypatch.delitem(sys.modules, "tree_sitter_rust", raising=False)
    db = tmp_path / "code.db"
    stats = index_repo(repo, db, repo="six")

    reason = stats.missing_parsers["rust"]
    assert "tree-sitter-rust failed to load (ImportError: _binding.so: cannot open shared object file)" in reason
    assert "not installed" not in reason
    assert stats.files_indexed == 5


EXPORTED = (
    'import { Widget } from "./widget";\n'
    "export function shown(): number { return 1; }\n"
    "export class Panel {}\n"
)


def _names_in(db: Path, path: str) -> set[str]:
    with closing(sqlite3.connect(str(db))) as conn:
        return {
            row[0]
            for row in conn.execute(
                "SELECT s.name FROM code_symbols s JOIN code_files f ON f.id = s.file_id WHERE f.path = ?",
                (path,),
            )
        }


def test_an_import_in_a_tsx_file_is_recorded(repo, tmp_path, no_network):
    (repo / "g.tsx").write_text(EXPORTED)
    db = tmp_path / "code.db"
    index_repo(repo, db, repo="six")

    with closing(sqlite3.connect(str(db))) as conn:
        modules = {
            row[0]
            for row in conn.execute(
                "SELECT i.module FROM code_imports i JOIN code_files f ON f.id = i.file_id WHERE f.path = ?",
                ("g.tsx",),
            )
        }
    assert modules == {"./widget"}


def test_the_exported_form_in_tsx_is_found_as_in_ts(repo, tmp_path, no_network):
    (repo / "g.ts").write_text(EXPORTED)
    (repo / "g.tsx").write_text(EXPORTED)
    db = tmp_path / "code.db"
    index_repo(repo, db, repo="six")

    assert _names_in(db, "g.ts") == {"shown", "Panel"}
    assert _names_in(db, "g.tsx") == {"shown", "Panel"}

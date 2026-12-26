"""A memory file keeps being found after one of its sections is edited.

unit_id is made from the document, the heading and the text, and it is
UNIQUE. A section that comes back with words it had before (the unchanged
section of an edited file, a file put back, a text changed back) gets the id
it had before. When a replaced unit was only marked deleted, that insert
failed, the whole sync rolled back, and every later start failed the same way:
nothing in any memory file was found, and the one sign was
"[claude_memory] iterator_failed: 0 file(s), generation None" on stderr.

Each start below is a fresh open of the store, as each server start is.
"""

from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from synapt.recall.source_index import (
    SOURCE_INDEX_SUPPORTED,
    DescriptorSourceAdapter,
    SourceAdmission,
    search_source,
    sync_source,
)

pytestmark = pytest.mark.skipif(
    not SOURCE_INDEX_SUPPORTED,
    reason="descriptor adapter is POSIX-only: os.O_DIRECTORY unavailable",
)

CAP = b"section-edit-capability"

# No search word ends a section: the last word of a unit carries its full
# stop into the index and a bare query for it does not match.
TWO = "# Alpha\n\nThe heron nests early in reeds.\n\n# Beta\n\nThe badger digs {} in clay.\n"


def _admission(source_id: str, root_fd: int) -> SourceAdmission:
    return SourceAdmission(
        source_id=source_id,
        scope_capability=CAP,
        root_handle=root_fd,
        root_handle_id=f"root-{source_id}",
        admission_epoch=1,
        policy_epoch=1,
        path_disclosure="relative",
    )


def _opener(path: Path):
    def open_store() -> sqlite3.Connection:
        return sqlite3.connect(path)

    return open_store


def _authorize(candidate: SourceAdmission) -> bool:
    return candidate.scope_capability == CAP


def _start(root: Path, db: Path, source_id: str = "memory", embed_provider=None):
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        return sync_source(
            _admission(source_id, fd),
            DescriptorSourceAdapter(),
            _opener(db),
            _authorize,
            embed_provider=embed_provider,
        )
    finally:
        os.close(fd)


def _found(root: Path, db: Path, word: str, source_id: str = "memory") -> list[str]:
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        results = search_source(_admission(source_id, fd), _opener(db), _authorize, word)
    finally:
        os.close(fd)
    return [result.content for result in results]


def _units(db: Path, source_id: str) -> list[tuple]:
    connection = sqlite3.connect(db)
    try:
        return connection.execute(
            "SELECT * FROM source_units WHERE source_id = ? ORDER BY rowid", (source_id,)
        ).fetchall()
    finally:
        connection.close()


def _assert_store_holds_only_current_units(db: Path, source_id: str) -> None:
    connection = sqlite3.connect(db)
    try:
        marked = connection.execute(
            "SELECT COUNT(*) FROM source_units WHERE source_id = ? AND lifecycle != 'current'",
            (source_id,),
        ).fetchone()[0]
        fts_without_unit = connection.execute(
            "SELECT COUNT(*) FROM source_units_fts "
            "WHERE unit_id NOT IN (SELECT unit_id FROM source_units)"
        ).fetchone()[0]
        vectors_without_unit = connection.execute(
            "SELECT COUNT(*) FROM source_units_embeddings "
            "WHERE unit_id NOT IN (SELECT unit_id FROM source_units)"
        ).fetchone()[0]
    finally:
        connection.close()
    assert (marked, fts_without_unit, vectors_without_unit) == (0, 0, 0)


def _check(receipt, root: Path, db: Path, found: list[str], gone: list[str], source_id: str = "memory") -> None:
    assert receipt.state == "complete", receipt
    for word in found:
        assert _found(root, db, word, source_id), f"{word!r} not found"
    for word in gone:
        assert not _found(root, db, word, source_id), f"{word!r} still found"
    _assert_store_holds_only_current_units(db, source_id)


def _mark_as_older_versions_did(db: Path, source_id: str, relative_path: str, reason: str) -> None:
    """What a sync of an older version wrote and committed when it replaced or
    removed a file: the units only marked deleted, their FTS and embedding rows
    taken out, the document marked, the generation moved on."""
    connection = sqlite3.connect(db)
    try:
        generation = connection.execute(
            "SELECT generation FROM source_state WHERE source_id = ?", (source_id,)
        ).fetchone()[0] + 1
        document_id = connection.execute(
            "SELECT document_id FROM source_documents WHERE source_id = ? AND relative_path = ?",
            (source_id, relative_path),
        ).fetchone()[0]
        unit_ids = [
            row[0]
            for row in connection.execute(
                "SELECT unit_id FROM source_units WHERE document_id = ? AND lifecycle = 'current'",
                (document_id,),
            )
        ]
        for unit_id in unit_ids:
            connection.execute("DELETE FROM source_units_fts WHERE unit_id = ?", (unit_id,))
            connection.execute("DELETE FROM source_units_embeddings WHERE unit_id = ?", (unit_id,))
        connection.execute(
            "UPDATE source_units SET lifecycle = 'deleted', generation = ? "
            "WHERE document_id = ? AND lifecycle = 'current'",
            (generation, document_id),
        )
        connection.execute(
            "UPDATE source_documents SET lifecycle = 'deleted', stale_reason = ?, "
            "generation = ? WHERE document_id = ?",
            (reason, generation, document_id),
        )
        connection.execute(
            "UPDATE source_state SET generation = ? WHERE source_id = ?", (generation, source_id)
        )
        connection.commit()
    finally:
        connection.close()


def test_one_section_edited_then_two_more_starts(tmp_path: Path) -> None:
    root, db = tmp_path / "memory", tmp_path / "store.db"
    root.mkdir()
    (root / "a.md").write_text(TWO.format("slowly"), encoding="utf-8")
    _check(_start(root, db), root, db, ["heron", "slowly"], ["deeper"])

    (root / "a.md").write_text(TWO.format("deeper"), encoding="utf-8")
    _check(_start(root, db), root, db, ["heron", "deeper"], ["slowly"])

    _check(_start(root, db), root, db, ["heron", "deeper"], ["slowly"])

    (root / "b.md").write_text("# Gamma\n\nA walrus sleeps on ice.\n", encoding="utf-8")
    receipt = _start(root, db)
    _check(receipt, root, db, ["heron", "deeper", "walrus"], ["slowly"])
    assert receipt.documents_seen == 2


def test_a_file_removed_and_put_back_unchanged(tmp_path: Path) -> None:
    root, db = tmp_path / "memory", tmp_path / "store.db"
    root.mkdir()
    (root / "a.md").write_text("# Beta\n\nThe badger digs slowly in clay.\n", encoding="utf-8")
    (root / "c.md").write_text("# Delta\n\nThe heron nests early in reeds.\n", encoding="utf-8")
    _check(_start(root, db), root, db, ["badger", "heron"], [])

    (root / "a.md").unlink()
    _check(_start(root, db), root, db, ["heron"], ["badger"])

    (root / "a.md").write_text("# Beta\n\nThe badger digs slowly in clay.\n", encoding="utf-8")
    _check(_start(root, db), root, db, ["badger", "heron"], [])


def test_a_text_changed_and_changed_back(tmp_path: Path) -> None:
    root, db = tmp_path / "memory", tmp_path / "store.db"
    root.mkdir()
    (root / "a.md").write_text("# Beta\n\nThe badger digs slowly in clay.\n", encoding="utf-8")
    _check(_start(root, db), root, db, ["slowly"], ["deeper"])

    (root / "a.md").write_text("# Beta\n\nThe badger digs deeper in clay.\n", encoding="utf-8")
    _check(_start(root, db), root, db, ["deeper"], ["slowly"])

    (root / "a.md").write_text("# Beta\n\nThe badger digs slowly in clay.\n", encoding="utf-8")
    _check(_start(root, db), root, db, ["slowly"], ["deeper"])


@pytest.mark.parametrize("how", ["removed and put back", "changed back"])
def test_a_store_stuck_by_the_older_marking_heals_at_the_next_start(tmp_path: Path, how: str) -> None:
    root, db = tmp_path / "memory", tmp_path / "store.db"
    root.mkdir()
    (root / "a.md").write_text(TWO.format("slowly"), encoding="utf-8")
    (root / "c.md").write_text("# Delta\n\nA walrus sleeps on ice.\n", encoding="utf-8")
    assert _start(root, db).state == "complete"
    # The older version committed this mark; the same words are on disk again.
    reason = "source_deleted" if how == "removed and put back" else "replaced"
    _mark_as_older_versions_did(db, "memory", "a.md", reason)
    assert {row[11] for row in _units(db, "memory")} == {"current", "deleted"}

    receipt = _start(root, db)
    _check(receipt, root, db, ["heron", "slowly", "walrus"], [])
    assert receipt.documents_seen == 2


def test_a_second_source_in_the_same_store_keeps_its_own_units(tmp_path: Path) -> None:
    root, other, db = tmp_path / "memory", tmp_path / "other", tmp_path / "store.db"
    root.mkdir()
    other.mkdir()
    (root / "a.md").write_text(TWO.format("slowly"), encoding="utf-8")
    (other / "o.md").write_text("# Omega\n\nThe otter floats calmly downstream.\n", encoding="utf-8")
    assert _start(other, db, "other").state == "complete"
    # The other source is stuck by the older marking: its units are its own.
    _mark_as_older_versions_did(db, "other", "o.md", "replaced")
    kept = _units(db, "other")

    _check(_start(root, db), root, db, ["heron", "slowly"], ["deeper"])
    assert _units(db, "other") == kept
    (root / "a.md").write_text(TWO.format("deeper"), encoding="utf-8")
    _check(_start(root, db), root, db, ["heron", "deeper"], ["slowly"])
    assert _units(db, "other") == kept
    (root / "a.md").unlink()
    _check(_start(root, db), root, db, [], ["heron", "deeper"])
    assert _units(db, "other") == kept
    assert not _found(root, db, "otter")

    _check(_start(other, db, "other"), other, db, ["otter"], ["heron"], "other")
    (root / "a.md").write_text(TWO.format("deeper"), encoding="utf-8")
    _check(_start(root, db), root, db, ["heron", "deeper"], ["otter"])
    assert _found(other, db, "otter", "other")


class _StubProvider:
    dim = 2

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, float(len(text) % 7)] for text in texts]

    def embed_single(self, text: str) -> list[float]:
        return [1.0, 0.0]


def test_with_embeddings_no_vector_is_left_without_a_unit(tmp_path: Path) -> None:
    root, db = tmp_path / "memory", tmp_path / "store.db"
    root.mkdir()
    provider = _StubProvider()
    steps = [
        ({"a.md": TWO.format("slowly")}, ["heron", "slowly"], ["deeper"]),
        ({"a.md": TWO.format("deeper")}, ["heron", "deeper"], ["slowly"]),
        ({"a.md": None}, [], ["heron", "deeper"]),
        ({"a.md": TWO.format("deeper")}, ["heron", "deeper"], ["slowly"]),
        ({"a.md": TWO.format("slowly")}, ["heron", "slowly"], ["deeper"]),
    ]
    for files, found, gone in steps:
        for name, text in files.items():
            if text is None:
                (root / name).unlink()
            else:
                (root / name).write_text(text, encoding="utf-8")
        _check(_start(root, db, embed_provider=provider), root, db, found, gone)
        connection = sqlite3.connect(db)
        try:
            units = connection.execute("SELECT COUNT(*) FROM source_units").fetchone()[0]
            vectors = connection.execute("SELECT COUNT(*) FROM source_units_embeddings").fetchone()[0]
        finally:
            connection.close()
        assert vectors == units


# One start as the server makes it: its own start step, then the registered
# search, in a new process with nothing set but HOME and the working folder.
_SERVER_START = r"""
import json, sys
from synapt.recall import server
from synapt.recall.source_index import SourceSearchRequest, search_registered_sources
server._sync_claude_memory_source_on_startup()
print(json.dumps({
    word: [r.content for r in search_registered_sources(SourceSearchRequest(query=word, limit=5))]
    for word in sys.argv[1:]
}))
"""


def test_four_server_starts_in_a_row_with_the_real_defaults(tmp_path: Path) -> None:
    """REAL DEFAULTS ROW: _sync_claude_memory_source_on_startup and
    search_registered_sources, no setting changed, nothing stubbed."""
    from synapt.recall.core import project_slug

    home, grip = tmp_path / "home", tmp_path / "gripspace"
    (grip / ".gitgrip").mkdir(parents=True)
    (grip / ".gitgrip" / "griptrees.json").write_text('{"griptrees": {}}')
    memory = home / ".claude" / "projects" / project_slug(grip) / "memory"
    memory.mkdir(parents=True)
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("SYNAPT", "CLAUDE", "GRIPSPACE", "RECALL"))
    }
    env.update(HOME=str(home), TMPDIR=str(tmp_path))
    words = ["heron", "slowly", "deeper", "walrus"]

    def start(found: list[str], gone: list[str], files: int) -> None:
        run = subprocess.run(
            [sys.executable, "-c", _SERVER_START, *words],
            cwd=grip, env=env, capture_output=True, text=True, timeout=120,
        )
        assert run.returncode == 0, run.stderr
        said = [line for line in run.stderr.splitlines() if line.startswith("[claude_memory]")]
        assert len(said) == 1 and said[0].startswith(f"[claude_memory] complete: {files} file(s)"), said
        results = json.loads(run.stdout.splitlines()[-1])
        for word in found:
            assert results[word], f"{word!r} not found"
        for word in gone:
            assert not results[word], f"{word!r} still found"

    (memory / "a.md").write_text(TWO.format("slowly"), encoding="utf-8")
    start(["heron", "slowly"], ["deeper"], 1)
    (memory / "a.md").write_text(TWO.format("deeper"), encoding="utf-8")
    start(["heron", "deeper"], ["slowly"], 1)
    start(["heron", "deeper"], ["slowly"], 1)
    (memory / "b.md").write_text("# Gamma\n\nA walrus sleeps on ice.\n", encoding="utf-8")
    start(["heron", "deeper", "walrus"], ["slowly"], 2)

"""A build brings into the index every saved fact that only knowledge.jsonl has, and changes nothing else.

Facts are kept twice, in knowledge.jsonl and in the index. Before this, a fact missing from the index stayed
missing: no build put it back. Each row uses a store of its own under tmp_path.
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import threading
from datetime import timedelta
from pathlib import Path

import pytest

from conftest import assistant_entry, user_text_entry, write_jsonl
from synapt.recall import cli, knowledge
from synapt.recall import redact as redact_module
from synapt.recall.core import TranscriptIndex, project_data_dir, project_index_dir
from synapt.recall.journal import JournalEntry, _journal_path, append_entry
from synapt.recall.knowledge import KnowledgeNode, append_node, save_knowledge_node, update_node
from synapt.recall.redact import MARKER, redact_node_value
from synapt.recall.sharding import live_store_path
from synapt.recall.storage import RecallDB

LINE = "Saved facts: "
OLD, NEW = "2026-03-01T10:00:00+00:00", "2026-03-02T10:00:00+00:00"


class Store:
    def __init__(self, root: Path, split: bool = False):
        self.project, self.source = root / "proj", root / "source"
        self.project.mkdir()
        self.source.mkdir()
        self.index = project_index_dir(self.project)
        self.file = project_data_dir(self.project) / "knowledge.jsonl"
        assert self.index.resolve().is_relative_to(root.resolve()), f"the store is outside the test: {self.index}"
        self.index.mkdir(parents=True)
        self.split = split
        self.empty_index()
        write_jsonl(self.source / "one.jsonl", [
            user_text_entry("where do owls nest", uuid="u1", ts="2026-03-01T10:00:00Z"),
            assistant_entry(text="in the old barn", uuid="a1", ts="2026-03-01T10:00:30Z"),
        ])

    def empty_index(self) -> None:
        if self.split:
            RecallDB(self.index / "index.db").close()

    def lose_index(self) -> None:
        self.index.rename(self.index.with_name("index.aside"))
        self.index.mkdir()
        self.empty_index()

    def build(self) -> None:
        cli._archive_and_build(self.project, source_dirs=[self.source], use_embeddings=False, incremental=True)

    def db(self) -> RecallDB:
        return RecallDB(live_store_path(self.index))

    def facts(self) -> dict[str, dict]:
        db = self.db()
        try:
            return {n["id"]: n for n in db.load_knowledge_nodes(status=None)}
        finally:
            db.close()

    def journal(self, worktree: str | None = None) -> Path:
        """The journal of the project folder, or of the worktree named *worktree* in the same store."""
        if worktree is None:
            return _journal_path(self.project)
        return project_data_dir(self.project) / "worktrees" / worktree / "journal.jsonl"

    def said(self, words: str) -> str:
        """What a search of the index for *words* shows."""
        index = TranscriptIndex.load(self.index, use_embeddings=False)
        try:
            return index.lookup(words)
        finally:
            index._db.close()

    def found(self, words: str) -> set[str]:
        """The ids a search for *words* shows."""
        db = self.db()
        try:
            rows = db.knowledge_by_rowid([rowid for rowid, _ in db.knowledge_fts_search(words)])
            return {n["id"] for n in rows.values()}
        finally:
            db.close()


def fact(node_id: str, text: str, **fields) -> KnowledgeNode:
    node = KnowledgeNode.create(text, "fact", node_id=node_id)
    node.created_at = node.updated_at = OLD
    for name, value in fields.items():
        setattr(node, name, value)
    return node


@pytest.fixture(params=[False, True], ids=["one-file", "split"])
def store(tmp_path, monkeypatch, request):
    for name in ("GRIPSPACE_ROOT", "SYNAPT_RECALL_ROOT"):
        monkeypatch.delenv(name, raising=False)
    return Store(tmp_path, split=request.param)


def test_1_a_lost_index_gets_its_facts_back(store, capsys):
    for node in (fact("f1", "the harbour lamp is green"), fact("f2", "the ferry leaves at seven"),
                 fact("f3", "the bridge opens on monday")):
        save_knowledge_node(node, store.file, store.index)
    store.build()
    db = store.db()
    db.upsert_knowledge_node({**store.facts()["f3"], "status": "retracted"})
    db.close()
    update_node("f3", {"status": "retracted"}, store.file)
    store.lose_index()
    capsys.readouterr()

    store.build()

    assert {k: v["status"] for k, v in store.facts().items()} == {"f1": "active", "f2": "active", "f3": "retracted"}
    assert store.found("harbour lamp") == {"f1"}
    assert store.found("ferry leaves") == {"f2"}
    assert store.found("bridge monday") == set()
    assert LINE + "3 brought into the index" in capsys.readouterr().out


def test_2_a_build_with_nothing_new_still_looks(store, capsys):
    """Also the case of a fact that another program saved while an import ran: it is in the file only."""
    store.build()
    store.build()
    assert "Up to date" in capsys.readouterr().out
    append_node(fact("f1", "the harbour lamp is green"), store.file)

    store.build()

    out = capsys.readouterr().out
    assert "Up to date" in out
    assert store.found("harbour lamp") == {"f1"}
    assert LINE + "1 brought into the index" in out


def test_3_a_later_version_in_the_file_is_taken(store):
    save_knowledge_node(fact("f1", "the harbour lamp is green"), store.file, store.index)
    store.build()
    append_node(fact("f1", "the harbour beacon is amber", updated_at=NEW), store.file)

    store.build()

    assert store.found("beacon amber") == {"f1"}
    assert store.found("lamp green") == set()


def test_4_a_retract_that_stopped_after_the_index_is_not_undone(store):
    save_knowledge_node(fact("f1", "the harbour lamp is green"), store.file, store.index)
    store.build()
    db = store.db()
    db.upsert_knowledge_node({**store.facts()["f1"], "status": "retracted", "updated_at": NEW})
    db.close()

    store.build()

    assert store.facts()["f1"]["status"] == "retracted"
    assert store.found("harbour lamp") == set()


def test_5_a_forgotten_fact_stays_hidden(store):
    save_knowledge_node(fact("f1", "the harbour lamp is green"), store.file, store.index)
    store.build()
    update_node("f1", {"status": "archived"}, store.file)
    db = store.db()
    db.upsert_knowledge_node({**store.facts()["f1"], "status": "archived"})
    db.close()

    store.build()
    assert store.found("harbour lamp") == set()
    store.lose_index()
    store.build()
    assert store.facts()["f1"]["status"] == "archived"
    assert store.found("harbour lamp") == set()


def test_6_nothing_is_written_when_nothing_differs(store, capsys, monkeypatch):
    save_knowledge_node(fact("f1", "the harbour lamp is green"), store.file, store.index)
    save_knowledge_node(fact("f2", "the ferry leaves at seven"), store.file, store.index)
    store.build()
    # As a retract leaves it: the same state on both sides, the file's time a moment later. No build comes between
    # this and the one that is watched, since a needless write would make the two times equal and hide itself.
    db = store.db()
    db.upsert_knowledge_node({**store.facts()["f2"], "status": "retracted"})
    db.close()
    update_node("f2", {"status": "retracted"}, store.file)
    capsys.readouterr()
    writes = []
    monkeypatch.setattr(RecallDB, "save_knowledge_nodes", lambda self, nodes: writes.append(nodes))

    store.build()

    out = capsys.readouterr().out
    assert "Up to date" in out
    assert writes == []
    assert LINE not in out


def test_7_a_failure_is_said_and_the_build_ends_well(store, capsys, monkeypatch):
    append_node(fact("f1", "the harbour lamp is green"), store.file)

    def locked(self, nodes):
        raise sqlite3.OperationalError("database is locked")

    with monkeypatch.context() as m:
        m.setattr(RecallDB, "save_knowledge_nodes", locked)
        store.build()
    assert LINE + "could not be compared with the index (database is locked)" in capsys.readouterr().out
    store.build()
    assert store.found("harbour lamp") == {"f1"}


@pytest.mark.parametrize("case", ["same-date", "file-later", "index-later", "index-lost"])
def test_8_a_redacted_value_comes_back_nowhere(store, case):
    """Redact masks the words on both sides and leaves the dates, so each order of the two dates is a case."""
    save_knowledge_node(fact("f1", "the harbour code is heron-4417"), store.file, store.index)
    store.build()
    if case == "file-later":
        append_node(fact("f1", "the harbour code was heron-4417", updated_at=NEW), store.file)
    if case == "index-later":
        db = store.db()
        newer = {"content": "the harbour code was heron-4417", "updated_at": NEW}
        db.upsert_knowledge_node({**store.facts()["f1"], **newer})
        db.close()
    assert redact_node_value("f1", "heron-4417", store.file, live_store_path(store.index)).clean
    if case == "index-lost":
        store.lose_index()

    store.build()

    assert MARKER in store.facts()["f1"]["content"]
    assert "heron-4417" not in json.dumps(store.facts())
    assert store.found("heron-4417") == set()
    assert "heron-4417" not in store.file.read_text(encoding="utf-8")


def test_9_a_text_is_cleaned_on_its_way_in(store):
    """A line written by hand or by an older version can hold a secret that a save would have taken out."""
    secret = "ghp_" + "a1B2c3D4e5" * 4
    store.file.parent.mkdir(parents=True, exist_ok=True)
    store.file.write_text(json.dumps(fact("f1", f"the harbour token is {secret}").to_dict()) + "\n", encoding="utf-8")

    store.build()

    held = store.facts()["f1"]["content"]
    assert held.startswith("the harbour token is") and secret not in held


@pytest.mark.parametrize("a, b, later", [
    (NEW, OLD, True), (OLD, NEW, False), (OLD, OLD, False),
    ("2026-03-01T10:00:00Z", OLD, False), ("2026-03-01T12:00:00+01:00", "2026-03-01T10:30:00Z", True),
    ("2026-03-01T10:00:01", OLD, True), ("", OLD, False), (NEW, "", False), (NEW, None, False), ("soon", OLD, False),
])
def test_10_which_of_two_times_is_later(a, b, later):
    assert knowledge._is_later(a, b) is later


def _answer_a_question(server, node_id: str, words: str) -> str:
    server.recall_contradict(action="flag", old_node_id=node_id, new_content=words, reason="it changed")
    from synapt.recall.core import project_index_dir

    db = RecallDB(live_store_path(project_index_dir()))
    try:
        asked = [row["id"] for row in db.list_pending_contradictions()]
    finally:
        db.close()
    assert len(asked) == 1
    return server.recall_contradict(action="resolve", contradiction_id=asked[0], resolution="confirmed")


NEW_WORDS = "the harbour lamp is amber"
TOOLS = {
    "retract": lambda s: s.recall_save(node_id="f1", retract=True),
    "forget": lambda s: s.recall_contradict(action="forget", old_node_id="f1"),
    "correct": lambda s: s.recall_contradict(action="correct", old_node_id="f1", new_content=NEW_WORDS),
    "recall_correct": lambda s: s.recall_correct("which lamp", "the harbour lamp is green", NEW_WORDS),
    "confirm": lambda s: _answer_a_question(s, "f1", NEW_WORDS),
}


@pytest.mark.parametrize("tool", TOOLS)
def test_11_a_finished_change_is_not_written_again(store, tool, capsys, monkeypatch):
    """All but recall_correct stamp the file a moment after the index: the times alone would have each written again."""
    from synapt.recall import server

    class ASecondLater(knowledge.datetime):
        """The clock of the file's stamps. Two readings of the real clock can be equal, as on Windows."""

        @classmethod
        def now(cls, tz=None):
            return super().now(tz) + timedelta(seconds=1)

    monkeypatch.setattr(knowledge, "datetime", ASecondLater)
    monkeypatch.setenv("SYNAPT_RECALL_ROOT", str(store.project))
    monkeypatch.setattr(server, "get_embedding_provider", lambda *a, **k: None)
    save_knowledge_node(fact("f1", "the harbour lamp is green"), store.file, store.index)
    store.build()
    server._invalidate_cache()
    said = TOOLS[tool](server)
    server._invalidate_cache()
    in_file = {n.id: n for n in knowledge.read_nodes(store.file)}
    held = store.facts()
    assert in_file["f1"].status == held["f1"]["status"] != "active", said
    assert knowledge._is_later(in_file["f1"].updated_at, held["f1"]["updated_at"]) is (tool != "recall_correct")
    capsys.readouterr()
    writes = []
    monkeypatch.setattr(RecallDB, "save_knowledge_nodes", lambda self, nodes: writes.append(nodes))

    store.build()

    out = capsys.readouterr().out
    assert "Up to date" in out
    assert writes == []
    assert LINE not in out


def _command(monkeypatch, store, home: Path) -> None:
    """`synapt recall build` as a person runs it, in the project and with a home that holds no session."""
    home.mkdir()
    for name in ("HOME", "USERPROFILE", "CODEX_HOME"):
        monkeypatch.setenv(name, str(home))
    monkeypatch.chdir(store.project)
    cli.cmd_build(argparse.Namespace(source=None, hf=None, chatgpt_archive=None, no_embeddings=True, incremental=True))


@pytest.mark.parametrize("way", ["build", "command"])
def test_12_a_store_with_facts_and_nothing_else_gets_them_back(store, way, tmp_path, capsys, monkeypatch):
    (store.source / "one.jsonl").unlink()
    save_knowledge_node(fact("f1", "the harbour lamp is green"), store.file, store.index)
    store.lose_index()

    store.build() if way == "build" else _command(monkeypatch, store, tmp_path / "home")

    assert store.found("harbour lamp") == {"f1"}
    out = capsys.readouterr().out
    assert LINE + "1 brought into the index" in out
    assert way == "build" or "[build] Done! No transcripts to read" in out


@pytest.mark.parametrize("case", ["no-facts", "empty-journal", "index-locked"])
def test_13_the_command_still_fails_when_it_did_nothing(store, case, tmp_path, capsys, monkeypatch):
    (store.source / "one.jsonl").unlink()
    if case == "empty-journal":
        store.journal().parent.mkdir(parents=True)
        store.journal().write_bytes(b"")
    if case == "index-locked":
        append_node(fact("f1", "the harbour lamp is green"), store.file)

        def locked(self, nodes):
            raise sqlite3.OperationalError("database is locked")

        monkeypatch.setattr(RecallDB, "save_knowledge_nodes", locked)
    with pytest.raises(SystemExit) as stopped:
        _command(monkeypatch, store, tmp_path / "home")
    assert stopped.value.code == 1
    said = capsys.readouterr()
    assert "Done!" not in said.out
    assert ("no transcripts found" in said.err) is (case != "index-locked")


@pytest.mark.parametrize("worktree", [None, "side"], ids=["here", "other-worktree"])
def test_18_a_journal_written_by_hand_with_no_chats_is_found(store, worktree, tmp_path, capsys, monkeypatch):
    (store.source / "one.jsonl").unlink()
    append_entry(JournalEntry(timestamp=OLD, focus="the zephyr quartz is in the drawer"), store.journal(worktree))

    _command(monkeypatch, store, tmp_path / "home")

    assert "Session focus: the zephyr quartz is in the drawer" in store.said("zephyr quartz")
    assert f"Journal: 1 entries from {worktree or 'proj'}" in capsys.readouterr().out


def test_19_an_entry_written_after_a_build_is_found_by_the_next(store, tmp_path, capsys, monkeypatch):
    (store.source / "one.jsonl").unlink()
    append_entry(JournalEntry(timestamp=OLD, focus="the zephyr quartz is in the drawer"), store.journal())
    _command(monkeypatch, store, tmp_path / "home")
    append_entry(JournalEntry(timestamp=NEW, focus="the obsidian wren sings at dusk"), store.journal())

    _command(monkeypatch, store, tmp_path / "home-again")

    assert "Session focus: the obsidian wren sings at dusk" in store.said("obsidian wren")
    assert "Session focus: the zephyr quartz is in the drawer" in store.said("zephyr quartz")


def test_20_a_journal_line_that_cannot_be_read_is_named_and_the_rest_is_built(store, tmp_path, capsys, monkeypatch):
    (store.source / "one.jsonl").unlink()
    append_entry(JournalEntry(timestamp=OLD, focus="the zephyr quartz is in the drawer"), store.journal())
    with open(store.journal(), "ab") as f:
        f.write(b'{"timestamp": "2026-03-02T10:00:00+00:00", "focus": "cut sho\n')

    _command(monkeypatch, store, tmp_path / "home")

    assert "Session focus: the zephyr quartz is in the drawer" in store.said("zephyr quartz")
    out = capsys.readouterr().out
    assert "[build] Done!" in out
    assert "journal.jsonl: 1 line can't be read (line 2); it is skipped, not deleted" in out


@pytest.mark.parametrize("held", ["index-older", "index-lacks-it"])
@pytest.mark.parametrize("look", [1, 2], ids=["after-the-first-look", "after-the-second-look"])
def test_14_a_redaction_during_the_build_wins(store, held, look, monkeypatch):
    """Redact runs right after the build has read the file, so the build holds the old text."""
    if held == "index-older":
        save_knowledge_node(fact("f1", "the harbour code is secret"), store.file, store.index)
    store.build()
    append_node(fact("f1", "the harbour code is heron-4417", updated_at=NEW, revision=1), store.file)
    read, looks, done, file_clean = knowledge._newest_records, [], [], threading.Event()
    clean_file = redact_module.redact_jsonl

    def clean_and_tell(*args):
        rows = clean_file(*args)
        file_clean.set()
        return rows

    # The row waits for this signal and does not read the file: Windows refuses to open a file that is being replaced.
    monkeypatch.setattr(redact_module, "redact_jsonl", clean_and_tell)

    def redact():
        done.append(redact_node_value("f1", "heron-4417", store.file, live_store_path(store.index)))

    thread = threading.Thread(target=redact)

    def read_then_redact(path):
        records = read(path)
        looks.append(path)
        if len(looks) == look:
            thread.start()
            file_clean.wait(timeout=20)
            # After the second look the build has the write lock, so redact waits here and ends after the build.
            thread.join(timeout=20 if look == 1 else 1.5)
        return records

    monkeypatch.setattr(knowledge, "_newest_records", read_then_redact)

    store.build()
    thread.join(timeout=40)

    assert file_clean.is_set() and len(looks) == 2 and len(done) == 1
    assert "heron-4417" not in store.file.read_text(encoding="utf-8")
    assert "heron-4417" not in json.dumps(store.facts())
    assert store.found("heron-4417") == set()
    assert done[0].clean


DAMAGED = {
    "date-is-a-number": {"updated_at": 5},
    "id-of-the-next-is-a-number": {"superseded_by": 5},
    "text-is-a-number": {"content": 5},
    "tags-are-text": {"tags": "lamp"},
    "revision-is-text": {"revision": "2"},
    "confidence-is-nan": {"confidence": float("nan")},
    "half-a-character": {"content": "lamp \ud800"},
    "id-is-a-list": {"id": ["f2"]},
    "not-a-record": b"[1]",
    "cut-short": b'{"id": "f2", "content": "the fer',
    "not-utf-8": b'{"id": "f2", "content": "\xff\xfe"}',
}


@pytest.mark.parametrize("shape", DAMAGED)
def test_15_a_damaged_line_keeps_no_other_fact_out(store, shape, capsys):
    store.build()
    append_node(fact("f1", "the harbour lamp is green"), store.file)
    line = DAMAGED[shape]
    if isinstance(line, dict):
        line = json.dumps({**fact("f2", "the ferry leaves at seven").to_dict(), **line}).encode("ascii")
    with open(store.file, "ab") as f:
        f.write(line + b"\n" + json.dumps(fact("f3", "the bridge opens on monday").to_dict()).encode("ascii") + b"\n")
    before = store.file.read_bytes()
    capsys.readouterr()

    store.build()

    out = capsys.readouterr().out
    assert set(store.facts()) == {"f1", "f3"}
    assert LINE + "2 brought into the index" in out
    assert LINE + "1 left out" in out and str(store.file) in out
    assert "Run the build again" not in out
    assert store.file.read_bytes() == before


def test_15b_a_null_is_a_missing_field_so_the_fact_is_brought_in(store, capsys):
    store.build()
    append_node(fact("f1", "the harbour lamp is green"), store.file)
    null = {**fact("f2", "the ferry leaves at seven").to_dict(), "superseded_by": None, "valid_from": None}
    with open(store.file, "a", encoding="utf-8") as f:
        f.write(json.dumps(null) + "\n")
    capsys.readouterr()

    store.build()

    out = capsys.readouterr().out
    assert set(store.facts()) == {"f1", "f2"}
    assert LINE + "2 brought into the index" in out and "left out" not in out


@pytest.mark.parametrize("newest", [{"updated_at": 5}, {"revision": "2"}], ids=["date", "revision"])
def test_16_a_fact_with_a_damaged_newest_line_does_not_go_back_to_an_older_one(store, newest):
    store.build()
    append_node(fact("f1", "the harbour lamp is green"), store.file)
    retracted = {**fact("f1", "the harbour lamp is green", status="retracted", revision=1).to_dict(), **newest}
    with open(store.file, "a", encoding="utf-8") as f:
        f.write(json.dumps(retracted) + "\n")

    store.build()

    assert store.facts() == {}


def test_17_the_write_lock_is_given_back_after_a_failure(store):
    db, other = store.db(), store.db()
    try:
        with pytest.raises(RuntimeError), db.write_lock():
            db._conn.execute("INSERT INTO metadata (key, value) VALUES ('probe', 'x')")
            raise RuntimeError("stop")
        other._conn.execute("PRAGMA busy_timeout=0")
        with other.write_lock():
            assert other.get_metadata("probe") is None
    finally:
        db.close()
        other.close()

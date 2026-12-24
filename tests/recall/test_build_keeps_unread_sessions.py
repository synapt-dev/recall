"""A build that starts from nothing keeps the stored turns of every session it did not read, and scrubs them."""

import json
import shutil
import sqlite3
import sys

import pytest

from conftest import assistant_entry, chatgpt_message, user_text_entry, write_jsonl
from synapt.recall import cli, server
from synapt.recall.archive import export_recall_archive, import_recall_archive
from synapt.recall.core import project_data_dir, project_index_dir
from synapt.recall.sharded_db import ShardedRecallDB
from synapt.recall.sharding import list_shards
from synapt.recall.storage import RecallDB

TOKEN = "ghp_" + "a1B2c3D4e5" * 4  # made up
TALKS = {"talk-one-0001": ["heron", "ibis"], "talk-two-0002": ["osprey"]}
FILE_SESSION = "11111111-aaaa-bbbb-cccc-000000000001"
GONE = "22222222-aaaa-bbbb-cccc-000000000002"


def _export(path, talks):
    out = []
    for at, (talk, words) in enumerate(talks.items()):
        said = [m for w in words for m in (("user", f"{w} question"), ("assistant", f"{w} answer"))]
        out.append({
            "id": talk, "current_node": f"n{len(said) - 1}", "create_time": 1769000000.0 + at,
            "mapping": {
                f"n{i}": {"parent": f"n{i - 1}" if i else None, "message": chatgpt_message(role, text)}
                for i, (role, text) in enumerate(said)
            },
        })
    path.write_text(json.dumps(out), encoding="utf-8")
    return path


class Store:
    """A project with one Claude Code session of two turns and a ChatGPT export of two talks, three turns."""

    def __init__(self, root, sharded):
        self.project, self.source = root / "proj", root / "source"
        self.project.mkdir()
        self.source.mkdir()
        self.index = project_index_dir(self.project)
        self.export = _export(root / "conversations.json", TALKS)
        self.add_transcript(FILE_SESSION, "plover")
        if sharded:
            self.index.mkdir(parents=True)
            RecallDB(self.index / "index.db").close()
        self.build(chatgpt_archive=str(self.export))
        assert len(self.files()) == 1 and (self.files()[0].name != "recall.db") is sharded

    def add_transcript(self, session, word):
        entries = []
        for i in range(2):
            entries += [user_text_entry(f"{word} question {i}", uuid=f"u{i}"), assistant_entry(text="yes", uuid=f"a{i}")]
        write_jsonl(self.source / f"{session}.jsonl", [{**e, "sessionId": session} for e in entries])

    def copies(self, session):
        """The transcript and its archived copy."""
        return [self.source / f"{session}.jsonl", *project_data_dir(self.project).glob(f"worktrees/*/transcripts/{session}.jsonl")]

    def build(self, **how):
        how = {"source_dirs": [self.source], "use_embeddings": False, "incremental": False, **how}
        return cli._archive_and_build(self.project, **how)

    def files(self):
        return list_shards(ShardedRecallDB._data_shard_dir(self.index)) or [self.index / "recall.db"]

    def sql(self, statement, *args):
        for path in self.files():
            conn = sqlite3.connect(path)
            conn.execute(statement, args)
            conn.commit()
            conn.close()

    def turns(self):
        db = ShardedRecallDB.open(self.index)
        try:
            return sorted((c.session_id, c.turn_index, c.user_text, c.assistant_text)
                          for c in db.load_chunks() if c.turn_index >= 0)
        finally:
            db.close()

    def talks(self):
        return [t for t in self.turns() if t[0] in TALKS]

    def everything(self):
        """Every row of every table of the live store, and the journal files, as one text."""
        said = [p.read_text(encoding="utf-8") for p in project_data_dir(self.project).rglob("journal*.jsonl")]
        for path in {*self.files(), *(p for p in [self.index / "index.db"] if p.exists())}:
            conn = sqlite3.connect(path)
            for (name,) in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall():
                said += [repr(row) for row in conn.execute(f"SELECT * FROM [{name}]")]
            conn.close()
        return "\n".join(said)


@pytest.fixture(params=[False, True], ids=["one-file", "shards"])
def store(request, tmp_path, monkeypatch):
    made = Store(tmp_path, request.param)
    monkeypatch.chdir(made.project)
    return made


def _command(*words):
    def run(store, monkeypatch):
        monkeypatch.setattr(sys, "argv", ["synapt recall", *words, "--no-embeddings"])
        cli.main()
    return run


def _mcp(store, monkeypatch):
    receipt = {"build_id": "build_" + "0" * 12}
    server._run_build_job(store.project, receipt, False)
    assert receipt["state"] == "completed", receipt


WAYS = pytest.mark.parametrize(
    "way", [_command("build", "--full"), _command("build", "--rescrub"), _command("rescrub"), _mcp],
    ids=["build-full", "build-rescrub", "rescrub", "mcp"],
)


@WAYS
def test_the_talks_stay_and_it_is_said(store, monkeypatch, capsys, way):
    before = store.turns()
    assert len(before) == 5 and len(store.talks()) == 3
    for _ in range(2):  # two in a row
        capsys.readouterr()
        way(store, monkeypatch)
        assert store.turns() == before
        assert "Kept 3 turn(s) of 2 session(s)" in capsys.readouterr().out


@WAYS
def test_a_token_stored_before_the_export_was_scrubbed_goes(store, monkeypatch, way):
    store.sql(
        "UPDATE chunks SET user_text = ? || user_text, assistant_text = ?, tool_content = ?, tools_used = ?, "
        "files_touched = ? WHERE session_id LIKE 'talk-%' AND turn_index >= 0",
        f"{TOKEN} ", f"answer {TOKEN}", TOKEN, json.dumps([TOKEN]), json.dumps([f"a/{TOKEN}"]),
    )
    for journal in project_data_dir(store.project).rglob("journal*.jsonl"):
        journal.unlink()  # so that the build writes the stub of each talk from the kept turns
    assert TOKEN in store.everything()
    way(store, monkeypatch)
    said = store.everything()
    assert TOKEN not in said
    assert len(store.talks()) == 3 and all("[REDACTED:" in t[2] and "[REDACTED:" in t[3] for t in store.talks())
    stubs = [json.loads(line) for p in project_data_dir(store.project).rglob("journal*.jsonl")
             for line in p.read_text(encoding="utf-8").splitlines()]
    assert {s["session_id"] for s in stubs} >= set(TALKS)


def test_a_search_finds_a_kept_turn_and_not_the_token(store):
    store.sql("UPDATE chunks SET assistant_text = ? WHERE user_text = 'ibis question'", f"ibis nests {TOKEN}")
    index = store.build()
    found = index.lookup("ibis nests", max_chunks=5)
    assert "ibis nests" in found and "[REDACTED:" in found and TOKEN not in found
    assert not [c.id for c in index.chunks if TOKEN in c.text]


def test_a_session_that_was_read_wins_whole(store, tmp_path, capsys):
    """A very old index names no file for a turn; its transcript is still there, and shorter than what was stored."""
    before = store.turns()
    store.sql("UPDATE chunks SET transcript_path = '', user_text = 'old ' || user_text WHERE session_id = ?", FILE_SESSION)
    store.sql("UPDATE chunks SET id = 'old:t7', turn_index = 7 WHERE session_id = ? AND turn_index = 1", FILE_SESSION)
    capsys.readouterr()
    store.build()
    assert store.turns() == before
    assert "Kept 3 turn(s)" in capsys.readouterr().out


def test_an_export_given_again_wins_and_the_talk_it_lacks_stays(store, tmp_path, capsys):
    store.build(chatgpt_archive=str(_export(tmp_path / "newer.json", {"talk-one-0001": ["curlew"]})))
    assert [(t[0], t[2]) for t in store.talks()] == [
        ("talk-one-0001", "curlew question"), ("talk-two-0002", "osprey question")]
    assert "Kept 1 turn(s)" in capsys.readouterr().out


def test_an_export_with_other_talks_leaves_the_stored_ones(store, tmp_path):
    before = store.talks()
    store.build(chatgpt_archive=str(_export(tmp_path / "other.json", {"talk-three-0003": ["dunlin"]})))
    assert len(before) == 3 and store.talks() == before
    assert [t[2] for t in store.turns() if t[0] == "talk-three-0003"] == ["dunlin question"]


def test_a_talk_stored_under_its_files_name_is_there_once(store, capsys):
    """A Codex file whose head could not be read is stored under its name; read well later, it has its real id."""
    before = store.turns()
    store.sql("UPDATE chunks SET session_id = 'rollout-of-that-day', id = 'rollout-:t' || turn_index "
              "WHERE session_id = ? AND turn_index >= 0", FILE_SESSION)
    assert store.turns() != before
    for _ in range(2):
        capsys.readouterr()
        store.build()
        assert store.turns() == before
        assert "Kept 3 turn(s) of 2 session(s)" in capsys.readouterr().out


def test_a_plain_build_of_a_store_without_its_list_of_files_keeps_them_too(store):
    """What a first build leaves when it is stopped after the save: the turns are there and the list is not."""
    before = store.turns()
    path = store.index / "index.db"
    conn = sqlite3.connect(path if path.exists() else store.index / "recall.db")
    conn.execute("DELETE FROM metadata")
    conn.commit()
    conn.close()
    store.build(incremental=True)
    assert store.turns() == before


@WAYS
def test_a_session_whose_transcript_and_copy_are_gone_stays(store, monkeypatch, capsys, way):
    store.add_transcript(GONE, "godwit")
    store.build(incremental=True)
    before = store.turns()
    assert len(before) == 7
    copies = store.copies(GONE)
    assert len(copies) == 2
    for copy in copies:
        copy.unlink()
    for _ in range(2):
        capsys.readouterr()
        way(store, monkeypatch)
        assert store.turns() == before
        said = capsys.readouterr().out
        assert "Kept 5 turn(s) of 3 session(s)" in said and "5 of them have no transcript here" in said
    shutil.move(store.index, store.project / "moved-away")  # without the old index nothing brings them back
    store.build()
    assert {t[0] for t in store.turns()} == {FILE_SESSION}


def test_a_session_whose_file_gives_no_turn_any_more_stays(store, capsys):
    store.add_transcript(GONE, "godwit")
    store.build(incremental=True)
    before = store.turns()
    for copy in store.copies(GONE):
        copy.write_text("not json\n", encoding="utf-8")
    capsys.readouterr()
    store.build()
    assert store.turns() == before
    said = capsys.readouterr().out
    assert "Kept 5 turn(s) of 3 session(s)" in said and "3 of them have no transcript here" in said


@WAYS
def test_a_merged_index_with_a_session_that_brought_no_transcript(store, tmp_path, monkeypatch, way):
    (tmp_path / "other").mkdir()
    other = Store(tmp_path / "other", False)
    other.add_transcript(GONE, "godwit")
    other.build(incremental=True)
    for copy in other.copies(GONE):
        copy.unlink()
    other.sql("UPDATE chunks SET assistant_text = ? WHERE session_id = ?", f"key {TOKEN}", GONE)
    archive = tmp_path / "other.synapt-archive"
    export_recall_archive(other.project, archive)
    import_recall_archive(store.project, archive, mode="merge")
    before = [t[:3] for t in store.turns()]
    assert len(before) == 7 and TOKEN in repr(store.turns())
    for _ in range(2):
        way(store, monkeypatch)
        assert [t[:3] for t in store.turns()] == before and TOKEN not in repr(store.turns())


def test_a_kept_session_and_a_new_one_with_the_same_first_8_characters(store):
    twin = f"{GONE[:8]}-dddd-eeee-ffff-000000000009"
    store.sql("UPDATE chunks SET session_id = ?, id = ? || ':t' || turn_index "
              "WHERE session_id = 'talk-one-0001' AND turn_index >= 0", GONE, GONE[:8])
    store.add_transcript(twin, "avocet")
    for _ in range(2):
        store.build()
        assert [t[2] for t in store.turns() if t[0] == twin] == ["avocet question 0", "avocet question 1"]
        assert [t[2] for t in store.turns() if t[0] == GONE] == ["heron question", "ibis question"]


def test_a_journal_entry_and_a_channel_message_stay_once(store):
    channels = project_data_dir(store.project) / "channels"
    channels.mkdir(exist_ok=True)
    message = {"timestamp": "2026-01-02T03:04:05Z", "from": "someone", "channel": "dev", "type": "message", "body": "knot"}
    (channels / "dev.jsonl").write_text(json.dumps(message) + "\n", encoding="utf-8")
    store.build(incremental=True)

    def rows():
        db = ShardedRecallDB.open(store.index)
        try:
            return sorted((c.session_id, c.turn_index) for c in db.load_chunks())
        finally:
            db.close()

    before = rows()
    assert before.count(("channel_dev", 0)) == 1 and before.count(("talk-one-0001", -1)) == 1
    for _ in range(2):
        store.build()
        assert rows() == before
    (channels / "dev.jsonl").unlink()  # a channel is read from its file alone
    for journal in project_data_dir(store.project).rglob("journal*.jsonl"):
        journal.write_text("", encoding="utf-8")  # and so is the journal: the build writes each stub once more
    store.build()
    assert rows() == [r for r in before if r[0] != "channel_dev"]


def test_a_store_without_such_turns_says_nothing(store, capsys):
    store.sql("DELETE FROM chunks WHERE session_id LIKE 'talk-%'")
    capsys.readouterr()
    store.build()
    assert "Kept" not in capsys.readouterr().out


@pytest.mark.parametrize("damage", ["read", "row"])
@pytest.mark.parametrize("words", [("build", "--full"), ("rescrub",)], ids=["build", "rescrub"])
def test_an_index_that_cannot_be_read_is_not_replaced(store, monkeypatch, capsys, words, damage):
    if damage == "row":
        store.sql("UPDATE chunks SET tools_used = '[' WHERE user_text = 'osprey question'")
    else:
        def fails(self, read_now):
            raise sqlite3.DatabaseError("database disk image is malformed")
        monkeypatch.setattr(RecallDB, "load_turns_not_read", fails)
    files = {p: p.read_bytes() for p in store.files()}
    with pytest.raises(SystemExit) as stopped:
        _command(*words)(store, monkeypatch)
    assert stopped.value.code == 2
    assert {p: p.read_bytes() for p in store.files()} == files
    said = capsys.readouterr()
    assert "The build stopped before replacing it" in said.err and "Done!" not in said.out


def test_the_tool_says_that_the_index_cannot_be_read(store, monkeypatch):
    def fails(self, read_now):
        raise sqlite3.DatabaseError("database disk image is malformed")
    monkeypatch.setattr(RecallDB, "load_turns_not_read", fails)
    files = {p: p.read_bytes() for p in store.files()}
    receipt = {"build_id": "build_" + "0" * 12}
    server._run_build_job(store.project, receipt, False)
    assert receipt["state"] == "failed" and "could not be read" in json.dumps(receipt)
    assert {p: p.read_bytes() for p in store.files()} == files

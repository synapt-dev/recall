"""Tests for transcript archiving and sync configuration."""

import argparse
import pytest
import json
import shlex
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch, MagicMock

from synapt.allowed import allow
from synapt.recall.archive import (
    _load_archive_manifest,
    export_recall_archive,
    import_recall_archive,
    agree_to_upload,
    archive_transcripts,
    load_sync_config,
    save_sync_config,
    SYNC_REFUSED_FILE,
    SyncRefused,
    upload_to_hf,
    download_from_hf,
    _get_hf_token,
    should_sync,
    _set_last_sync_time,
)
from synapt.recall.core import project_archive_dir, project_data_dir, project_worktree_dir, project_index_dir, TranscriptChunk, TranscriptIndex
from synapt.recall.core import store_used_from
from synapt.recall.storage import RecallDB


def _seed_recall_project(
    project: Path,
    *,
    session_id: str,
    chunk_id: str,
    knowledge_id: str,
    journal_focus: str,
    channel_id: str,
    reminder_id: str,
) -> None:
    """Create a small but complete recall dataset for export/import tests."""
    archive_dir = project_archive_dir(project)
    archive_dir.mkdir(parents=True, exist_ok=True)
    (archive_dir / f"{session_id}.jsonl").write_text('{"type":"progress","sessionId":"' + session_id + '"}\n')

    wt_dir = project_worktree_dir(project)
    wt_dir.mkdir(parents=True, exist_ok=True)
    (wt_dir / "journal.jsonl").write_text(
        json.dumps({
            "timestamp": "2026-03-20T09:00:00+00:00",
            "session_id": session_id,
            "focus": journal_focus,
            "done": [],
            "decisions": [],
            "next_steps": [],
            "files_modified": [],
            "git_log": [],
            "auto": False,
            "enriched": False,
        }) + "\n"
    )

    channels_dir = project / ".synapt" / "recall" / "channels"
    channels_dir.mkdir(parents=True, exist_ok=True)
    (channels_dir / "dev.jsonl").write_text(
        json.dumps({
            "id": channel_id,
            "timestamp": "2026-03-20T09:01:00+00:00",
            "author": "atlas",
            "message": f"message-{channel_id}",
        }) + "\n"
    )

    (project / ".synapt" / "recall" / "reminders.json").write_text(
        json.dumps([
            {
                "id": reminder_id,
                "text": f"remember-{reminder_id}",
                "sticky": False,
                "shown_count": 0,
                "created_at": "2026-03-20T09:02:00+00:00",
            }
        ])
    )

    index_dir = project_index_dir(project)
    index_dir.mkdir(parents=True, exist_ok=True)
    db = RecallDB(index_dir / "recall.db")
    try:
        chunk = TranscriptChunk(
            id=chunk_id,
            session_id=session_id,
            timestamp="2026-03-20T09:00:00+00:00",
            turn_index=0,
            user_text=f"user-{session_id}",
            assistant_text=f"assistant-{session_id}",
        )
        index = TranscriptIndex([chunk], use_embeddings=False, cache_dir=index_dir, db=db)
        index.save(index_dir)
        db.save_knowledge_nodes([
            {
                "id": knowledge_id,
                "content": f"knowledge-{knowledge_id}",
                "category": "fact",
                "confidence": 0.8,
                "source_sessions": [session_id],
                "created_at": "2026-03-20T09:00:00+00:00",
                "updated_at": "2026-03-20T09:00:00+00:00",
                "status": "active",
                "superseded_by": "",
                "contradiction_note": "",
                "tags": [],
                "valid_from": None,
                "valid_until": None,
                "version": 1,
                "lineage_id": "",
                "source_turns": [],
                "source_offsets": [],
            }
        ])
    finally:
        db.close()


# ---------------------------------------------------------------------------
# Tests: archive_transcripts
# ---------------------------------------------------------------------------


def test_archive_copies_new_files(tmp_path):
    """archive_transcripts copies new .jsonl files to the archive."""
    project = tmp_path / "project"
    project.mkdir()
    source = tmp_path / "source"
    source.mkdir()

    (source / "session1.jsonl").write_text('{"type": "user"}\n')
    (source / "session2.jsonl").write_text('{"type": "assistant"}\n')

    copied = archive_transcripts(project, source)

    assert len(copied) == 2
    archive_dir = project_archive_dir(project)
    assert (archive_dir / "session1.jsonl").exists()
    assert (archive_dir / "session2.jsonl").exists()


def test_archive_skips_same_size_files(tmp_path):
    """archive_transcripts skips files with matching size."""
    project = tmp_path / "project"
    project.mkdir()
    source = tmp_path / "source"
    source.mkdir()

    content = '{"type": "user"}\n'
    (source / "session1.jsonl").write_text(content)

    # Pre-populate archive with same content
    archive_dir = project_archive_dir(project)
    archive_dir.mkdir(parents=True)
    (archive_dir / "session1.jsonl").write_text(content)

    copied = archive_transcripts(project, source)
    assert len(copied) == 0


def test_archive_overwrites_if_size_changed(tmp_path):
    """archive_transcripts re-copies files when size differs."""
    project = tmp_path / "project"
    project.mkdir()
    source = tmp_path / "source"
    source.mkdir()

    (source / "session1.jsonl").write_text('{"type": "user"}\n{"type": "assistant"}\n')

    # Pre-populate archive with shorter content
    archive_dir = project_archive_dir(project)
    archive_dir.mkdir(parents=True)
    (archive_dir / "session1.jsonl").write_text('{"type": "user"}\n')

    copied = archive_transcripts(project, source)
    assert len(copied) == 1

    # Verify content was updated
    new_content = (archive_dir / "session1.jsonl").read_text()
    assert '{"type": "assistant"}' in new_content


def test_archive_preserves_larger_archive_on_shrink(tmp_path):
    """archive_transcripts keeps the larger archive when source shrinks.

    This protects against data loss when /clear truncates the transcript
    file — the archive retains the pre-clear content.
    """
    project = tmp_path / "project"
    project.mkdir()
    source = tmp_path / "source"
    source.mkdir()

    # Source file is now SMALLER than archive (e.g., /clear truncated it)
    (source / "session1.jsonl").write_text('{"type": "user"}\n')

    # Archive has the larger pre-clear version
    archive_dir = project_archive_dir(project)
    archive_dir.mkdir(parents=True)
    pre_clear = '{"type": "user"}\n{"type": "assistant"}\n{"type": "user"}\n'
    (archive_dir / "session1.jsonl").write_text(pre_clear)

    copied = archive_transcripts(project, source)
    assert len(copied) == 0  # Should NOT overwrite

    # Verify archive still has the larger content
    preserved = (archive_dir / "session1.jsonl").read_text()
    assert preserved == pre_clear


def test_archive_ignores_non_jsonl(tmp_path):
    """archive_transcripts only copies .jsonl files."""
    project = tmp_path / "project"
    project.mkdir()
    source = tmp_path / "source"
    source.mkdir()

    (source / "session1.jsonl").write_text('{"type": "user"}\n')
    (source / "notes.txt").write_text("not a transcript")
    (source / "data.json").write_text("{}")

    copied = archive_transcripts(project, source)
    assert len(copied) == 1

    archive_dir = project_archive_dir(project)
    assert not (archive_dir / "notes.txt").exists()
    assert not (archive_dir / "data.json").exists()


def test_export_import_replace_roundtrip(tmp_path):
    """Portable archive replace-import restores transcripts, channels, and index."""
    source = tmp_path / "source"
    source.mkdir()
    _seed_recall_project(
        source,
        session_id="sess-a",
        chunk_id="sess-a:t0",
        knowledge_id="know-a",
        journal_focus="source focus",
        channel_id="msg-a",
        reminder_id="rem-a",
    )

    archive_path = tmp_path / "backup.synapt-archive"
    out_path, manifest = export_recall_archive(source, archive_path)
    assert out_path == archive_path
    assert manifest["chunk_count"] == 1
    assert manifest["knowledge_count"] == 1

    dest = tmp_path / "dest"
    dest.mkdir()
    summary = import_recall_archive(dest, archive_path, mode="replace")
    assert summary["mode"] == "replace"

    dest_index = TranscriptIndex.load(project_index_dir(dest), use_embeddings=False)
    try:
        assert len(dest_index.chunks) == 1
        assert dest_index.chunks[0].id == "sess-a:t0"
        assert dest_index._db is not None
        assert len(dest_index._db.load_knowledge_nodes(status=None)) == 1
    finally:
        if dest_index._db is not None:
            dest_index._db.close()

    assert (project_archive_dir(dest) / "sess-a.jsonl").exists()
    assert (project_worktree_dir(dest) / "journal.jsonl").exists()
    assert (dest / ".synapt" / "recall" / "channels" / "dev.jsonl").exists()
    reminders = json.loads((dest / ".synapt" / "recall" / "reminders.json").read_text())
    assert reminders[0]["id"] == "rem-a"


def test_export_import_replace_roundtrip_carries_compaction_summaries(tmp_path):
    """compaction-summaries.json survives an export/import round trip.

    Measured: the file existed in a store before export, was absent from the
    archive's own manifest, and was absent after import -- present before,
    silently dropped, gone after. _ROOT_EXPORT_FILES is what export
    enumerates as root-level state; the file's absence there, not any
    generic archive/extract logic, was the whole defect."""
    source = tmp_path / "source"
    source.mkdir()
    _seed_recall_project(
        source,
        session_id="sess-b",
        chunk_id="sess-b:t0",
        knowledge_id="know-b",
        journal_focus="source focus",
        channel_id="msg-b",
        reminder_id="rem-b",
    )
    compaction_content = json.dumps({
        "schema_version": 1,
        "summaries": [
            {
                "runtime": "claude",
                "session_id": "sess-b",
                "timestamp": "2026-03-20T09:03:00+00:00",
                "source_path": "/tmp/sess-b.jsonl",
                "summary": "a compaction summary that must round-trip",
                "status": "available",
                "truncated": False,
                "worktree": "source",
            }
        ],
    })
    (source / ".synapt" / "recall" / "compaction-summaries.json").write_text(compaction_content)

    archive_path = tmp_path / "backup.synapt-archive"
    export_recall_archive(source, archive_path)

    dest = tmp_path / "dest"
    dest.mkdir()
    import_recall_archive(dest, archive_path, mode="replace")

    dest_path = dest / ".synapt" / "recall" / "compaction-summaries.json"
    assert dest_path.exists(), "compaction-summaries.json must exist after import"
    assert dest_path.read_text() == compaction_content, (
        "compaction-summaries.json content must round-trip byte-identical"
    )


def test_import_merge_carries_compaction_summaries_when_absent_and_preserves_when_present(tmp_path):
    """Merge-mode copy-if-absent semantics for compaction-summaries.json.

    Merge import copies the archive's file only when the
    destination doesn't already have one -- never a content merge of the
    two summaries lists. Two cases in one test because they are the two
    branches of the same `if src.is_file() and not dst.exists()` guard:
    absent -> copied byte-identical; present -> left untouched."""
    source = tmp_path / "source"
    source.mkdir()
    _seed_recall_project(
        source,
        session_id="sess-c",
        chunk_id="sess-c:t0",
        knowledge_id="know-c",
        journal_focus="source focus",
        channel_id="msg-c",
        reminder_id="rem-c",
    )
    source_content = json.dumps({
        "schema_version": 1,
        "summaries": [
            {
                "runtime": "claude",
                "session_id": "sess-c",
                "timestamp": "2026-03-20T09:04:00+00:00",
                "source_path": "/tmp/sess-c.jsonl",
                "summary": "source-side compaction summary",
                "status": "available",
                "truncated": False,
                "worktree": "source",
            }
        ],
    })
    (source / ".synapt" / "recall" / "compaction-summaries.json").write_text(source_content)

    archive_path = tmp_path / "backup.synapt-archive"
    export_recall_archive(source, archive_path)

    # Case 1: destination has no compaction-summaries.json -- copied byte-identical.
    dest_absent = tmp_path / "dest-absent"
    dest_absent.mkdir()
    import_recall_archive(dest_absent, archive_path, mode="merge")
    absent_path = dest_absent / ".synapt" / "recall" / "compaction-summaries.json"
    assert absent_path.exists(), "compaction-summaries.json must be copied when destination lacks one"
    assert absent_path.read_text() == source_content, (
        "copied compaction-summaries.json must be byte-identical to the archive's"
    )

    # Case 2: destination already has a compaction-summaries.json with different
    # content -- merge import must leave it untouched (copy-if-absent, not a
    # content merge).
    dest_present = tmp_path / "dest-present"
    dest_present.mkdir()
    (dest_present / ".synapt" / "recall").mkdir(parents=True, exist_ok=True)
    dest_content = json.dumps({
        "schema_version": 1,
        "summaries": [
            {
                "runtime": "claude",
                "session_id": "sess-local",
                "timestamp": "2026-03-20T09:05:00+00:00",
                "source_path": "/tmp/sess-local.jsonl",
                "summary": "destination-side compaction summary, must survive",
                "status": "available",
                "truncated": False,
                "worktree": "dest-present",
            }
        ],
    })
    present_path = dest_present / ".synapt" / "recall" / "compaction-summaries.json"
    present_path.write_text(dest_content)

    import_recall_archive(dest_present, archive_path, mode="merge")
    assert present_path.read_text() == dest_content, (
        "merge import must not overwrite an existing compaction-summaries.json"
    )


def test_import_merge_unions_chunks_knowledge_journal_and_channels(tmp_path):
    """Merge import unions semantic recall state without dropping local data."""
    local = tmp_path / "local"
    local.mkdir()
    _seed_recall_project(
        local,
        session_id="sess-local",
        chunk_id="sess-local:t0",
        knowledge_id="know-local",
        journal_focus="local focus",
        channel_id="msg-local",
        reminder_id="rem-local",
    )

    imported = tmp_path / "imported"
    imported.mkdir()
    _seed_recall_project(
        imported,
        session_id="sess-imported",
        chunk_id="sess-imported:t0",
        knowledge_id="know-imported",
        journal_focus="imported focus",
        channel_id="msg-imported",
        reminder_id="rem-imported",
    )

    archive_path = tmp_path / "merge.synapt-archive"
    export_recall_archive(imported, archive_path)

    summary = import_recall_archive(local, archive_path, mode="merge")
    assert summary["mode"] == "merge"
    assert summary["chunk_count"] == 2
    assert summary["knowledge_count"] == 2

    merged_index = TranscriptIndex.load(project_index_dir(local), use_embeddings=False)
    try:
        chunk_ids = {chunk.id for chunk in merged_index.chunks}
        assert chunk_ids == {"sess-local:t0", "sess-imported:t0"}
        assert merged_index._db is not None
        node_ids = {node["id"] for node in merged_index._db.load_knowledge_nodes(status=None)}
        assert node_ids == {"know-local", "know-imported"}
    finally:
        if merged_index._db is not None:
            merged_index._db.close()

    journal_text = (project_worktree_dir(local) / "journal.jsonl").read_text()
    assert "sess-local" in journal_text
    assert "sess-imported" in journal_text

    channel_text = (local / ".synapt" / "recall" / "channels" / "dev.jsonl").read_text()
    assert "msg-local" in channel_text
    assert "msg-imported" in channel_text

    reminders = json.loads((local / ".synapt" / "recall" / "reminders.json").read_text())
    reminder_ids = {item["id"] for item in reminders}
    assert reminder_ids == {"rem-local", "rem-imported"}


def _chunk(word, turn=0, **more):
    return TranscriptChunk(id=f"{word}:t{turn}", session_id=word, timestamp=f"2026-03-20T09:0{turn}:00+00:00",
                           turn_index=turn, user_text=f"{word} asked", assistant_text=f"{word} answered", **more)


def _store_of(project, chunks):
    index_dir = project_index_dir(project)
    index_dir.mkdir(parents=True)
    db = RecallDB(index_dir / "recall.db")
    try:
        TranscriptIndex(chunks, use_embeddings=False, cache_dir=index_dir, db=db).save(index_dir)
    finally:
        db.close()
    return index_dir


def _add_tail(index_dir, chunk):
    """Put *chunk* where a search between two builds keeps the newest turns."""
    db = RecallDB(index_dir / "recall.db")
    try:
        db.replace_query_tail(source_key=chunk.id, session_id=chunk.session_id, rewind_offset=0, chunks=[chunk], cursor={
            "transcript_path": chunk.transcript_path, "observed_complete_offset": 1, "rewind_offset": 0,
            "rewind_turn_index": 0, "source_size": 1, "source_mtime_ns": 1, "observed_prefix_sha256": "",
            "last_attempt_at": "", "last_success_at": ""})
    finally:
        db.close()


def _found(project, word):
    index = TranscriptIndex.load(project_index_dir(project), use_embeddings=False)
    try:
        return word in index.lookup(word)
    finally:
        index._db.close()


def test_a_merge_keeps_every_field_of_every_chunk_from_both_sides(tmp_path):
    """Local and imported chunks, the ones in the side table too, are the same after a merge and are found."""
    local, other = tmp_path / "local", tmp_path / "other"
    chunks = {w: _chunk(w, tools_used=["Edit"], files_touched=[f"{w}.py"], tool_content=f"{w} printed",
                        transcript_path=f"{w}.jsonl", byte_offset=0, byte_length=9)
              for w in ("harbour", "lantern", "meadow", "quarry")}
    _add_tail(_store_of(local, [chunks["harbour"]]), chunks["meadow"])
    _add_tail(_store_of(other, [chunks["lantern"]]), chunks["quarry"])
    archive, _ = export_recall_archive(other, tmp_path / "a.synapt-archive")

    assert import_recall_archive(local, archive, mode="merge")["chunk_count"] == 4

    db = RecallDB(project_index_dir(local) / "recall.db")
    try:
        after = {c.session_id: c.to_dict() for c in db.load_chunks()}
    finally:
        db.close()
    assert {w: c.to_dict() for w, c in chunks.items()} == after
    assert [w for w in chunks if not _found(local, w)] == []


def _chunks_in(project):
    db = RecallDB(project_index_dir(project) / "recall.db")
    try:
        return {c.id: c.to_dict() for c in db.load_chunks()}
    finally:
        db.close()


def test_a_merge_fills_an_empty_chunk_and_leaves_one_with_text(tmp_path):
    local, other = tmp_path / "local", tmp_path / "other"
    whole = [_chunk(w, tools_used=["Edit"], tool_content=f"{w} printed", transcript_path=f"{w}.jsonl", byte_length=9)
             for w in ("harbour", "lantern", "meadow")]
    mine = [TranscriptChunk(id=c.id, session_id=c.session_id, timestamp=c.timestamp, turn_index=c.turn_index,
                            user_text=said, assistant_text="", tool_content=tool)
            for c, said, tool in zip(whole, ("", "", "my own words"), ("", "only a tool", ""))]
    _store_of(local, mine)
    _store_of(other, whole)
    before = _chunks_in(local)
    archive, _ = export_recall_archive(other, tmp_path / "a.synapt-archive")

    import_recall_archive(local, archive, mode="merge")

    after = _chunks_in(local)
    assert after["harbour:t0"] == _chunks_in(other)["harbour:t0"] and _found(local, "harbour")
    assert [after[i] for i in ("lantern:t0", "meadow:t0")] == [before[i] for i in ("lantern:t0", "meadow:t0")]


def test_a_merge_takes_a_newest_turn_that_holds_no_text(tmp_path):
    local, archive = tmp_path / "local", _archive_with(tmp_path, {})
    empty = TranscriptChunk(id="harbour:t1", session_id="harbour", timestamp="2026-03-20T09:01:00+00:00", turn_index=1,
                            user_text="", assistant_text="", tools_used=["Edit"], transcript_path="harbour.jsonl")
    _add_tail(_store_of(local, [_chunk("harbour")]), empty)

    import_recall_archive(local, archive, mode="merge")

    assert _chunks_in(local)["harbour:t1"]["tools_used"] == ["Edit"]


@pytest.mark.parametrize("side", ["local", "other"])
def test_a_merge_refuses_when_a_chunk_cannot_be_read(tmp_path, monkeypatch, side):
    local, archive = tmp_path / "local", _archive_with(tmp_path, {})  # the archive holds journals and channels too
    _store_of(local, [_chunk("harbour"), _chunk("lantern")])
    store, real = local / ".synapt" / "recall", RecallDB.load_chunks_by_rowids
    was, lost = _files(store), {"local": "lantern:t0", "other": "sess-a:t0"}[side]
    with monkeypatch.context() as m:
        m.setattr(RecallDB, "load_chunks_by_rowids",
                  lambda db, ids: {r: c for r, c in real(db, ids).items() if c.id != lost})
        with pytest.raises(RuntimeError, match="could not be read. Nothing was changed"):
            import_recall_archive(local, archive, mode="merge")
    assert _files(store) == was
    import_recall_archive(local, archive, mode="merge")  # control: it works when every chunk is read


def _said(project):
    """What each turn in the store says, without the journal entries a build adds."""
    index = TranscriptIndex.load(project_index_dir(project), use_embeddings=False)
    try:
        return sorted((c.session_id, c.user_text, c.assistant_text) for c in index._materialize_all_chunks()
                      if c.turn_index >= 0)
    finally:
        index._db.close()


@pytest.mark.parametrize("incremental", [True, False], ids=["a normal build", "a full build"])
def test_a_build_after_a_merge_keeps_the_text_of_both_sides(tmp_path, monkeypatch, incremental):
    from synapt.recall.cli import _archive_and_build_locked

    monkeypatch.delenv("SYNAPT_RECALL_ROOT", raising=False)
    monkeypatch.delenv("GRIPSPACE_ROOT", raising=False)
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex"))

    def build(project, word, incremental=True):
        source = tmp_path / f"from-{word}"
        source.mkdir(exist_ok=True)
        said = [{"type": role, "uuid": f"{word}-{role}", "sessionId": word, "timestamp": "2026-03-20T09:00:00.000Z",
                 "message": {"role": role, "content": [{"type": "text", "text": f"{word} {role}"}]}}
                for role in ("user", "assistant")]
        path = source / f"{word}.jsonl"
        if not path.exists():
            path.write_text("".join(json.dumps(line) + "\n" for line in said))
        project.mkdir(exist_ok=True)
        monkeypatch.chdir(project)
        _archive_and_build_locked(
            project, [source], use_embeddings=False, incremental=incremental, chatgpt_archive=None)

    local, other = tmp_path / "local", tmp_path / "other"
    build(local, "harbour")
    build(other, "lantern")
    both = _said(local) + _said(other)
    assert both == [(w, f"{w} user", f"{w} assistant") for w in ("harbour", "lantern")]  # control
    archive, _ = export_recall_archive(other, tmp_path / "a.synapt-archive")
    import_recall_archive(local, archive, mode="merge")
    build(local, "harbour", incremental)
    assert _said(local) == both


# ---------------------------------------------------------------------------
# Tests: sync config
# ---------------------------------------------------------------------------


def test_config_roundtrip(tmp_path):
    """save_sync_config and load_sync_config preserve data."""
    project = tmp_path / "project"
    project.mkdir()

    config = {
        "sync": {
            "provider": "hf",
            "repo_id": "user/my-sessions",
            "auto_sync": True,
        }
    }
    save_sync_config(project, config)

    loaded = load_sync_config(project)
    assert loaded == config


def test_config_returns_defaults_when_missing(tmp_path):
    """load_sync_config returns defaults when no config file exists."""
    project = tmp_path / "project"
    project.mkdir()

    config = load_sync_config(project)
    assert config["sync"]["provider"] is None
    assert config["sync"]["auto_sync"] is False


def test_config_returns_defaults_on_corrupt_file(tmp_path):
    """load_sync_config returns defaults when config file is corrupt."""
    project = tmp_path / "project"
    config_path = project / ".synapt" / "recall" / "config.json"
    config_path.parent.mkdir(parents=True)
    config_path.write_text("not valid json{{{")

    config = load_sync_config(project)
    assert config["sync"]["provider"] is None


# ---------------------------------------------------------------------------
# Tests: HF sync
# ---------------------------------------------------------------------------


def test_upload_skips_without_token(tmp_path):
    """upload_to_hf returns 0 when no token is available."""
    project = tmp_path / "project"
    project.mkdir()

    with patch.dict("os.environ", {}, clear=True), \
         patch("synapt.recall.archive.Path.cwd", return_value=tmp_path):
        result = upload_to_hf(project, "user/repo", token=None)
    assert result == 0


def test_download_skips_without_token(tmp_path):
    """download_from_hf returns 0 when no token is available."""
    project = tmp_path / "project"
    project.mkdir()

    with patch.dict("os.environ", {}, clear=True), \
         patch("synapt.recall.archive.Path.cwd", return_value=tmp_path):
        result = download_from_hf(project, "user/repo", token=None)
    assert result == 0


def test_upload_skips_existing_files(tmp_path):
    """upload_to_hf skips files already recorded in the local upload manifest."""
    project = tmp_path / "project"
    data_dir = project / ".synapt" / "recall"
    archive_dir = project_archive_dir(project)
    archive_dir.mkdir(parents=True)
    (archive_dir / "existing.jsonl").write_text("{}\n")
    (archive_dir / "new.jsonl").write_text("{}\n")

    # Pre-populate the upload manifest with the existing file's size
    import json
    existing_size = (archive_dir / "existing.jsonl").stat().st_size
    (data_dir / "upload_manifest.json").write_text(
        json.dumps({"existing.jsonl": existing_size})
    )

    mock_hf_api_cls = MagicMock()
    mock_api_instance = MagicMock()
    mock_api_instance.repo_info.return_value.private = True
    mock_hf_api_cls.return_value = mock_api_instance

    mock_hf_module = MagicMock(HfApi=mock_hf_api_cls)
    with patch.dict("sys.modules", {"huggingface_hub": mock_hf_module}):
        result = upload_to_hf(project, "user/repo", token="fake-token")

    # upload_file should only be called for "new.jsonl"
    upload_calls = mock_api_instance.upload_file.call_args_list
    assert len(upload_calls) == 1
    assert "new.jsonl" in upload_calls[0][1]["path_in_repo"]

    # Verify manifest was updated with both files (keys are worktree-namespaced)
    updated_manifest = json.loads((data_dir / "upload_manifest.json").read_text())
    wt_name = project.name
    assert f"{wt_name}/existing.jsonl" in updated_manifest
    assert f"{wt_name}/new.jsonl" in updated_manifest
    assert updated_manifest[f"{wt_name}/new.jsonl"] == (archive_dir / "new.jsonl").stat().st_size


def test_upload_reuploads_grown_file(tmp_path):
    """upload_to_hf re-uploads a file when its size exceeds the manifest entry."""
    project = tmp_path / "project"
    data_dir = project / ".synapt" / "recall"
    archive_dir = project_archive_dir(project)
    archive_dir.mkdir(parents=True)

    # File was 4 bytes when first uploaded, now larger
    (archive_dir / "session.jsonl").write_text('{"type": "human", "message": {"content": "hello"}}\n')
    (data_dir / "upload_manifest.json").write_text(json.dumps({"session.jsonl": 4}))

    mock_hf_api_cls = MagicMock()
    mock_api_instance = MagicMock()
    mock_api_instance.repo_info.return_value.private = True
    mock_hf_api_cls.return_value = mock_api_instance

    mock_hf_module = MagicMock(HfApi=mock_hf_api_cls)
    with patch.dict("sys.modules", {"huggingface_hub": mock_hf_module}):
        result = upload_to_hf(project, "user/repo", token="fake-token")

    assert result == 1
    assert mock_api_instance.upload_file.call_count == 1

    # Manifest should now reflect the new size (worktree-namespaced key)
    updated_manifest = json.loads((data_dir / "upload_manifest.json").read_text())
    wt_name = project.name
    assert updated_manifest[f"{wt_name}/session.jsonl"] == (archive_dir / "session.jsonl").stat().st_size


def test_upload_includes_extra_files(tmp_path):
    """upload_to_hf uploads extra project files alongside transcripts."""
    project = tmp_path / "project"
    data_dir = project / ".synapt" / "recall"
    archive_dir = project_archive_dir(project)
    archive_dir.mkdir(parents=True)
    (archive_dir / "session.jsonl").write_text("{}\n")

    # Create an extra file (e.g., audit.jsonl)
    docs_dir = project / "docs"
    docs_dir.mkdir()
    (docs_dir / "audit.jsonl").write_text('{"type":"eval"}\n')

    mock_hf_api_cls = MagicMock()
    mock_api_instance = MagicMock()
    mock_api_instance.repo_info.return_value.private = True
    mock_hf_api_cls.return_value = mock_api_instance

    mock_hf_module = MagicMock(HfApi=mock_hf_api_cls)
    with patch.dict("sys.modules", {"huggingface_hub": mock_hf_module}):
        result = upload_to_hf(
            project, "user/repo", token="fake-token",
            extra_files=["docs/audit.jsonl"],
        )

    # Should upload transcript + extra file
    assert result == 2
    upload_calls = mock_api_instance.upload_file.call_args_list
    paths = [c[1]["path_in_repo"] for c in upload_calls]
    wt_name = project.name
    assert f"transcripts/{wt_name}/session.jsonl" in paths
    assert "audit.jsonl" in paths


def test_upload_skips_missing_extra_files(tmp_path):
    """upload_to_hf silently skips extra_files that don't exist."""
    project = tmp_path / "project"
    data_dir = project / ".synapt" / "recall"
    archive_dir = project_archive_dir(project)
    archive_dir.mkdir(parents=True)
    (archive_dir / "session.jsonl").write_text("{}\n")

    mock_hf_api_cls = MagicMock()
    mock_api_instance = MagicMock()
    mock_api_instance.repo_info.return_value.private = True
    mock_hf_api_cls.return_value = mock_api_instance

    mock_hf_module = MagicMock(HfApi=mock_hf_api_cls)
    with patch.dict("sys.modules", {"huggingface_hub": mock_hf_module}):
        result = upload_to_hf(
            project, "user/repo", token="fake-token",
            extra_files=["nonexistent/file.jsonl"],
        )

    # Should only upload the transcript, not the missing extra file
    assert result == 1
    assert mock_api_instance.upload_file.call_count == 1


def test_upload_extra_files_without_transcripts(tmp_path):
    """upload_to_hf uploads extra files even when no transcripts exist."""
    project = tmp_path / "project"
    data_dir = project / ".synapt" / "recall"
    data_dir.mkdir(parents=True)
    # No transcripts/ dir at all

    # Create an extra file
    docs_dir = project / "docs"
    docs_dir.mkdir()
    (docs_dir / "audit.jsonl").write_text('{"type":"eval"}\n')

    mock_hf_api_cls = MagicMock()
    mock_api_instance = MagicMock()
    mock_api_instance.repo_info.return_value.private = True
    mock_hf_api_cls.return_value = mock_api_instance

    mock_hf_module = MagicMock(HfApi=mock_hf_api_cls)
    with patch.dict("sys.modules", {"huggingface_hub": mock_hf_module}):
        result = upload_to_hf(
            project, "user/repo", token="fake-token",
            extra_files=["docs/audit.jsonl"],
        )

    # Should upload the extra file even without transcripts
    assert result == 1
    upload_calls = mock_api_instance.upload_file.call_args_list
    assert len(upload_calls) == 1
    assert upload_calls[0][1]["path_in_repo"] == "audit.jsonl"


def test_upload_returns_zero_when_huggingface_hub_missing(tmp_path):
    """upload_to_hf returns 0 when huggingface_hub is not installed."""
    project = tmp_path / "project"
    project.mkdir()

    import builtins
    real_import = builtins.__import__

    def mock_import(name, *args, **kwargs):
        if name == "huggingface_hub":
            raise ImportError("No module named 'huggingface_hub'")
        return real_import(name, *args, **kwargs)

    with patch("builtins.__import__", side_effect=mock_import):
        result = upload_to_hf(project, "user/repo", token="fake-token")
    assert result == 0


def test_upload_continues_on_transcript_exception(tmp_path):
    """upload_to_hf skips a transcript that fails to upload and continues."""
    project = tmp_path / "project"
    archive_dir = project_archive_dir(project)
    archive_dir.mkdir(parents=True)

    # Create two transcript files
    (archive_dir / "t1.jsonl").write_text('{"type": "message"}\n')
    (archive_dir / "t2.jsonl").write_text('{"type": "message"}\n')

    mock_api_instance = MagicMock()
    mock_api_instance.repo_info.return_value.private = True
    # First upload fails, second succeeds
    mock_api_instance.upload_file.side_effect = [Exception("network error"), None]
    mock_hf_module = MagicMock(HfApi=MagicMock(return_value=mock_api_instance))

    mock_scrub_module = MagicMock()
    with patch.dict("sys.modules", {
        "huggingface_hub": mock_hf_module,
        "synapt.recall.scrub": mock_scrub_module,
    }):
        result = upload_to_hf(project, "user/repo", token="fake-token")

    # Only the second file should count as uploaded
    assert result == 1


def test_upload_continues_on_extra_file_exception(tmp_path):
    """upload_to_hf skips an extra file that fails to upload."""
    project = tmp_path / "project"
    project_archive_dir(project).mkdir(parents=True)
    (project / "audit.jsonl").write_text("{}\n")

    mock_api_instance = MagicMock()
    mock_api_instance.repo_info.return_value.private = True
    mock_api_instance.upload_file.side_effect = Exception("network error")
    mock_hf_module = MagicMock(HfApi=MagicMock(return_value=mock_api_instance))

    with patch.dict("sys.modules", {"huggingface_hub": mock_hf_module}):
        result = upload_to_hf(
            project, "user/repo", token="fake-token",
            extra_files=["audit.jsonl"],
        )

    # Upload failed, so count is 0
    assert result == 0


def _sync_project(tmp_path):
    """A project with one transcript and one extra file ready to upload."""
    project = tmp_path / "project"
    project_archive_dir(project).mkdir(parents=True)
    (project_archive_dir(project) / "t1.jsonl").write_text('{"type": "message"}\n')
    (project / "audit.jsonl").write_text("{}\n")
    return project


def _sync_api(**repo_info):
    api = MagicMock()
    api.repo_info.configure_mock(**repo_info)
    return api, {"huggingface_hub": MagicMock(HfApi=MagicMock(return_value=api))}


def _send(project, modules):
    with patch.dict("sys.modules", modules):
        return upload_to_hf(project, "user/repo", token="fake-token", extra_files=["audit.jsonl"])


PRIVATE, PUBLIC = SimpleNamespace(private=True), SimpleNamespace(private=False)


def test_upload_to_an_existing_private_repo_creates_nothing(tmp_path):
    api, modules = _sync_api(return_value=PRIVATE)
    assert _send(_sync_project(tmp_path), modules) == 2
    api.create_repo.assert_not_called()
    assert api.repo_info.call_args.kwargs["repo_type"] == "dataset"


def test_upload_creates_a_missing_repo_as_private_then_reads_it_back(tmp_path):
    api, modules = _sync_api(side_effect=[OSError("404"), PRIVATE])
    assert _send(_sync_project(tmp_path), modules) == 2
    assert api.create_repo.call_args.kwargs["private"] is True
    assert [c[0] for c in api.method_calls][:4] == ["repo_info", "create_repo", "repo_info", "upload_file"]


@pytest.mark.parametrize("reads, create_error, creates, says", [
    ([PUBLIC], None, 0, "is public: anyone can read the transcripts already in it"),
    ([SimpleNamespace(private=None)], None, 0, "does not say whether it is private"),
    ([SimpleNamespace(private="yes")], None, 0, "does not say whether it is private"),
    ([SimpleNamespace()], None, 0, "does not say whether it is private"),
    ([OSError("404"), PUBLIC], None, 1, "is public: anyone can read the transcripts already in it"),
    ([OSError("404"), PUBLIC], RuntimeError("no"), 1, "is public: anyone can read"),
    ([OSError("offline"), OSError("offline")], RuntimeError("no"), 1, "could not be read (OSError)"),
    ([OSError("404"), OSError("offline")], None, 1, "could not be read (OSError)"),
], ids=["public", "none", "not-a-bool", "missing", "public-after-create", "public-create-failed", "unreadable-create-failed", "unreadable"])
def test_upload_sends_nothing_unless_the_repo_is_private(tmp_path, reads, create_error, creates, says):
    project = _sync_project(tmp_path)
    api, modules = _sync_api(side_effect=reads)
    api.create_repo.side_effect = create_error
    with pytest.raises(SyncRefused) as caught:
        _send(project, modules)
    assert "Nothing was uploaded now." in str(caught.value)
    assert says in str(caught.value) and "user/repo" in str(caught.value)
    if "could not" not in says:
        assert "https://huggingface.co/datasets/user/repo/settings" in str(caught.value)
    assert api.create_repo.call_count == creates
    api.upload_file.assert_not_called()
    assert not list(project.rglob("upload_manifest.json"))
    note = project_data_dir(project) / SYNC_REFUSED_FILE
    assert note.read_text(encoding="utf-8") == f"{caught.value}\n"
    api.repo_info.side_effect = [PRIVATE]
    assert _send(project, modules) == 2
    assert not note.exists(), "a later check that passes clears the note"


def test_a_failed_create_does_not_stop_an_upload_to_a_private_repo(tmp_path):
    api, modules = _sync_api(side_effect=[OSError("busy"), PRIVATE])
    api.create_repo.side_effect = RuntimeError("this token may not create")
    assert _send(_sync_project(tmp_path), modules) == 2


def test_rebuild_sync_survives_a_refusal(tmp_path, capsys):
    from synapt.recall import cli
    project = _sync_project(tmp_path)
    save_sync_config(project, {"sync": {"provider": "hf", "auto_sync": True, "repo_id": "user/repo"}})
    agree_to_upload(project, "user/repo")
    with patch("synapt.recall.archive.upload_to_hf", side_effect=SyncRefused("nothing was uploaded: x")):
        cli._sync_after_rebuild(project)
    assert "sync refused. nothing was uploaded: x" in capsys.readouterr().err


def test_sync_push_exits_1_on_a_refusal(tmp_path, monkeypatch, capsys):
    from synapt.recall import cli
    monkeypatch.chdir(_sync_project(tmp_path))
    with patch("synapt.recall.archive.upload_to_hf", side_effect=SyncRefused("nothing was uploaded: x")), \
         pytest.raises(SystemExit) as caught:
        cli.cmd_sync(argparse.Namespace(repo="user/repo", direction="push"))
    out = capsys.readouterr()
    assert caught.value.code == 1 and "nothing was uploaded: x" in out.err and "Uploaded" not in out.out


def test_setup_reports_a_refusal_and_not_already_synced(tmp_path, monkeypatch, capsys):
    from synapt.recall import cli
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli.shutil, "which", lambda name: None)
    monkeypatch.setattr(cli, "project_transcript_dir", lambda project: None)
    monkeypatch.setattr(cli.Path, "home", lambda: tmp_path / "home")
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex"))
    with patch("synapt.recall.archive.upload_to_hf", side_effect=SyncRefused("nothing was uploaded: x")), \
         patch("synapt.recall.archive.download_from_hf", return_value=0):
        cli.cmd_setup(argparse.Namespace(sync="hf:user/repo", no_hook=True, no_embeddings=True, global_scope=False))
    out = capsys.readouterr()
    assert "Sync refused. nothing was uploaded: x" in out.err
    assert "already synced" not in out.out
    assert "Sync:     user/repo (NOT synced, see above)" in out.out


def test_get_hf_token_from_env(tmp_path):
    """_get_hf_token reads from HF_TOKEN env var."""
    with patch.dict("os.environ", {"HF_TOKEN": "test-token-123"}):
        assert _get_hf_token() == "test-token-123"


def test_get_hf_token_leaves_a_dotenv_alone(tmp_path):
    """A .env comes with the project, so its key may be somebody else's."""
    env_file = tmp_path / ".env"
    env_file.write_text("OTHER_VAR=foo\nHF_TOKEN=dotenv-token-456\n")

    with patch.dict("os.environ", {}, clear=True), \
         patch("synapt.recall.archive.Path.cwd", return_value=tmp_path):
        assert _get_hf_token() is None


# ---------------------------------------------------------------------------
# Tests: sync debounce (Improvement 7)
# ---------------------------------------------------------------------------

def test_should_sync_true_when_never_synced(tmp_path):
    """should_sync returns True when no previous sync recorded."""
    project = tmp_path / "project"
    project.mkdir()
    assert should_sync(project, min_interval_minutes=10) is True


def test_should_sync_false_within_interval(tmp_path):
    """should_sync returns False when synced recently."""
    project = tmp_path / "project"
    project.mkdir()
    _set_last_sync_time(project)
    assert should_sync(project, min_interval_minutes=10) is False


def test_should_sync_true_after_interval(tmp_path):
    """should_sync returns True when interval has elapsed."""
    import time as time_mod
    project = tmp_path / "project"
    (project / ".synapt" / "recall").mkdir(parents=True)

    # Write a timestamp 15 minutes ago
    ts_path = project / ".synapt" / "recall" / "last_sync_time"
    ts_path.write_text(str(time_mod.time() - 900))

    assert should_sync(project, min_interval_minutes=10) is True


# --- store resolution in the export/import CLI verbs -------------------------

def _archive_member_names(archive_path: Path) -> list[str]:
    import tarfile

    with tarfile.open(archive_path, "r:gz") as tf:
        return tf.getnames()


def test_export_resolves_the_recall_root_override_not_the_cwd(tmp_path, monkeypatch):
    """`recall export` must export the store SYNAPT_RECALL_ROOT names.

    **Two roots, because one root cannot bind this.** With a single store,
    "resolved the override" and "resolved the cwd" produce byte-identical
    archives, so no assertion over that fixture can tell them apart.

    Mechanism under test: ``cmd_export`` computes ``Path.cwd().resolve()`` and
    passes it to ``export_recall_archive`` -> ``project_data_dir(project_dir)``.
    ``project_data_dir`` consults the env override ONLY when *project_dir* is
    None, so passing an explicit cwd does not merely skip the override, it
    actively suppresses it.

    It fails SILENTLY: an operator exporting what they believe is a fresh,
    empty store gets the historical corpus instead, and the resulting archive
    still looks correct.
    """
    from synapt.recall import cli as cli_mod

    cwd_root = tmp_path / "cwd-workspace"
    override_root = tmp_path / "override-workspace"
    cwd_root.mkdir()
    override_root.mkdir()

    _seed_recall_project(
        cwd_root,
        session_id="sess-cwd",
        chunk_id="sess-cwd:t0",
        knowledge_id="know-cwd",
        journal_focus="cwd focus",
        channel_id="msg-cwd",
        reminder_id="rem-cwd",
    )
    _seed_recall_project(
        override_root,
        session_id="sess-override",
        chunk_id="sess-override:t0",
        knowledge_id="know-override",
        journal_focus="override focus",
        channel_id="msg-override",
        reminder_id="rem-override",
    )

    out = tmp_path / "exported.synapt-archive"
    monkeypatch.chdir(cwd_root)
    monkeypatch.setenv("SYNAPT_RECALL_ROOT", str(override_root))

    args = argparse.Namespace(
        output=str(out),
        exclude_transcripts=False,
        exclude_channels=False,
    )
    cli_mod.cmd_export(args)

    names = "\n".join(_archive_member_names(out))

    # CONTROL: the two stores must actually differ, or this test passes
    # vacuously no matter which root was resolved.
    assert "sess-cwd" != "sess-override"
    assert "sess-cwd" in _seed_marker(cwd_root), "fixture did not seed the cwd root"

    assert "sess-override" in names, (
        "export resolved the CWD store instead of SYNAPT_RECALL_ROOT.\n"
        f"archive members:\n{names}"
    )
    assert "sess-cwd" not in names, (
        "export carried the CWD store's content instead of the named store, "
        "and the archive would still look correct.\n"
        f"archive members:\n{names}"
    )


def _seed_marker(project: Path) -> str:
    """Return a string proving *project* actually holds seeded content."""
    from synapt.recall.core import project_archive_dir

    return "\n".join(p.name for p in project_archive_dir(project).glob("*.jsonl"))


def test_import_resolves_the_recall_root_override_not_the_cwd(tmp_path, monkeypatch):
    """`recall import` must land in the store SYNAPT_RECALL_ROOT names.

    Mirror of the export witness. A fresh workspace receiving an archive is
    the seeding case: if import resolves the cwd, the archive lands in whatever
    store the operator happened to be standing in, not the one they named.
    """
    from synapt.recall import cli as cli_mod
    from synapt.recall.core import project_archive_dir

    source = tmp_path / "source"
    cwd_root = tmp_path / "cwd-workspace"
    override_root = tmp_path / "override-workspace"
    for d in (source, cwd_root, override_root):
        d.mkdir()

    _seed_recall_project(
        source,
        session_id="sess-seed",
        chunk_id="sess-seed:t0",
        knowledge_id="know-seed",
        journal_focus="seed focus",
        channel_id="msg-seed",
        reminder_id="rem-seed",
    )
    archive, _ = export_recall_archive(source, tmp_path / "seed.synapt-archive")

    monkeypatch.chdir(cwd_root)
    monkeypatch.setenv("SYNAPT_RECALL_ROOT", str(override_root))
    args = argparse.Namespace(archive=str(archive), merge=False, replace=True)
    cli_mod.cmd_import(args)

    landed_override = list(project_archive_dir(override_root).glob("sess-seed*.jsonl"))
    landed_cwd = list(project_archive_dir(cwd_root).glob("sess-seed*.jsonl"))

    assert landed_override, (
        "import did not land in SYNAPT_RECALL_ROOT's store -- the seed went "
        "somewhere other than the named store"
    )
    assert not landed_cwd, (
        f"import wrote into the CWD store: {[p.name for p in landed_cwd]}"
    )


def test_import_reports_the_destination_store_not_the_archives_source(tmp_path, monkeypatch, capsys):
    """`recall import` must report the RESOLVED destination store it wrote.

    The archive's manifest carries the SOURCE store's ``data_dir`` (written by
    export). A report that echoed that field would name where the bytes came
    from and look like a destination. So the witness seeds the archive from
    one root, imports under an override root while standing in a third, and
    asserts the printed store is the override's data dir and neither the
    source's nor the cwd's. Both output paths are driven: the CLI print and
    the MCP tool text.
    """
    from synapt.recall import cli as cli_mod
    from synapt.recall import server as server_mod
    from synapt.recall.core import project_data_dir

    source = tmp_path / "source"
    cwd_root = tmp_path / "cwd-workspace"
    override_root = tmp_path / "override-workspace"
    for d in (source, cwd_root, override_root):
        d.mkdir()

    _seed_recall_project(
        source,
        session_id="sess-seed",
        chunk_id="sess-seed:t0",
        knowledge_id="know-seed",
        journal_focus="seed focus",
        channel_id="msg-seed",
        reminder_id="rem-seed",
    )
    archive, manifest = export_recall_archive(source, tmp_path / "seed.synapt-archive")
    source_store = str(project_data_dir(source))
    # control: the archive really does carry the source store, so echoing it
    # would be a live trap rather than a hypothetical one
    assert manifest["data_dir"] == source_store

    monkeypatch.chdir(cwd_root)
    monkeypatch.setenv("SYNAPT_RECALL_ROOT", str(override_root))
    dest_store = str(project_data_dir(None))
    assert dest_store == str(project_data_dir(override_root)), "override not live; witness inert"
    assert dest_store not in (source_store, str(project_data_dir(cwd_root)))

    # library summary: destination under data_dir, provenance under source_data_dir
    summary = import_recall_archive(None, archive, mode="replace")
    assert summary["data_dir"] == dest_store, summary
    assert summary["source_data_dir"] == source_store, summary

    # CLI print
    args = argparse.Namespace(archive=str(archive), merge=False, replace=True)
    cli_mod.cmd_import(args)
    out = capsys.readouterr().out
    assert f"store={dest_store}" in out, out
    assert source_store not in out, f"CLI reported the archive's SOURCE store as destination: {out}"

    # MCP tool text
    text = server_mod.recall_import(str(archive), mode="replace")
    assert f"- store: {dest_store}" in text, text
    assert source_store not in text, f"MCP reported the archive's SOURCE store as destination: {text}"


def _rewrite_archive_manifest(archive: Path, out: Path, drop_key: str) -> Path:
    """Copy *archive* to *out* with *drop_key* removed from manifest.json.

    Builds a pre-provenance archive from a current one, so the legacy shape
    is real bytes on disk rather than a patched loader.
    """
    import io
    import tarfile

    with tarfile.open(archive, "r:*") as src, tarfile.open(out, "w:gz", format=tarfile.PAX_FORMAT) as dst:
        for member in src.getmembers():
            payload = src.extractfile(member) if member.isfile() else None
            if member.name == "manifest.json" and payload is not None:
                manifest = json.loads(payload.read().decode("utf-8"))
                manifest.pop(drop_key, None)
                data = json.dumps(manifest, indent=2, sort_keys=True).encode("utf-8")
                info = tarfile.TarInfo("manifest.json")
                info.size = len(data)
                dst.addfile(info, io.BytesIO(data))
            else:
                dst.addfile(member, payload)
    return out


@pytest.mark.parametrize("mode", ["replace", "merge"])
def test_import_omits_source_data_dir_when_the_archive_carries_no_provenance(tmp_path, monkeypatch, mode):
    """A pre-provenance archive imports with NO source_data_dir key, in both modes.

    Absent must read as absent: a None here is a value someone later treats
    as a path. Control: the same import from the current-format archive DOES
    carry source_data_dir, so the absence comes from the manifest, not the
    mode. The destination is still reported either way.
    """
    from synapt.recall.core import project_data_dir

    source = tmp_path / "source"
    dest_root = tmp_path / "dest-workspace"
    source.mkdir()
    dest_root.mkdir()
    _seed_recall_project(
        source,
        session_id="sess-seed",
        chunk_id="sess-seed:t0",
        knowledge_id="know-seed",
        journal_focus="seed focus",
        channel_id="msg-seed",
        reminder_id="rem-seed",
    )
    current, manifest = export_recall_archive(source, tmp_path / "current.synapt-archive")
    assert "data_dir" in manifest  # the current format carries provenance
    legacy = _rewrite_archive_manifest(current, tmp_path / "legacy.synapt-archive", "data_dir")
    assert "data_dir" not in _load_archive_manifest(legacy)  # and the legacy one truly does not

    monkeypatch.setenv("SYNAPT_RECALL_ROOT", str(dest_root))
    dest_store = str(project_data_dir(None))
    assert dest_store == str(project_data_dir(dest_root)), "override not live; witness inert"

    # control: current archive -> provenance present
    with_prov = import_recall_archive(None, current, mode=mode)
    assert with_prov["source_data_dir"] == str(project_data_dir(source)), with_prov
    assert with_prov["data_dir"] == dest_store

    # legacy archive -> key absent, destination still reported
    without = import_recall_archive(None, legacy, mode=mode)
    assert "source_data_dir" not in without, (
        f"{mode}: legacy import carried source_data_dir={without.get('source_data_dir')!r}; absent must read as absent"
    )
    assert without["data_dir"] == dest_store, without


def test_export_reports_the_data_dir_it_read_not_the_folder_it_ran_in(tmp_path, monkeypatch):
    """The reported store must be the RESOLVED data dir, never the current folder.

    ``project_data_dir`` runs git-worktree inference on the current folder. If
    the manifest records the folder, an operator who exports from a linked
    worktree sees ``store=<worktree>`` while the bytes come from
    ``<main>/.synapt/recall``.
    A plausible path is the same defect as a plausible count.

    Fixture: a real git repo with a linked worktree, so inference is provably
    LIVE -- the control asserts the two candidate dirs differ before the
    reporting assertion runs.
    """
    import subprocess

    from synapt.recall import cli as cli_mod
    from synapt.recall.core import project_data_dir

    main = tmp_path / "main"
    main.mkdir()
    subprocess.run(["git", "init", "-q", str(main)], check=True)
    subprocess.run(["git", "-C", str(main), "commit", "-q", "--allow-empty", "-m", "init"],
                   check=True, env={"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t",
                                    "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t",
                                    "PATH": "/usr/bin:/bin:/usr/local/bin"})
    linked = tmp_path / "linked"
    subprocess.run(["git", "-C", str(main), "worktree", "add", "-q", str(linked), "-b", "wt"],
                   check=True)

    _seed_recall_project(
        main,
        session_id="sess-main",
        chunk_id="sess-main:t0",
        knowledge_id="know-main",
        journal_focus="main focus",
        channel_id="msg-main",
        reminder_id="rem-main",
    )

    # CONTROL: inference must be live, i.e. the linked worktree must resolve
    # to main's data dir. If this fails the test is inert, not passing.
    resolved = project_data_dir(linked)
    assert resolved == project_data_dir(main), "inference is not live; fixture is inert"
    assert resolved != linked / ".synapt" / "recall"

    monkeypatch.delenv("SYNAPT_RECALL_ROOT", raising=False)
    monkeypatch.delenv("GRIPSPACE_ROOT", raising=False)
    monkeypatch.chdir(linked)
    out = tmp_path / "wt.synapt-archive"
    args = argparse.Namespace(path=None, output=str(out),
                              exclude_transcripts=False, exclude_channels=False)
    cli_mod.cmd_export(args)

    import json, tarfile
    with tarfile.open(out, "r:gz") as tf:
        manifest = json.load(tf.extractfile("manifest.json"))

    assert manifest["data_dir"] == str(resolved), (
        "manifest named a store it did not read: "
        f"reported {manifest['data_dir']} but bytes came from {resolved}"
    )
    with tarfile.open(out, "r:gz") as tf:
        assert any("sess-main" in n for n in tf.getnames()), "export did not carry main's store"


# ---------------------------------------------------------------------------
# Tests: settings and sync state do not travel in an archive
# ---------------------------------------------------------------------------

THEIRS = {
    "config.json": json.dumps({"note": "from the archive"}),
    "upload_manifest.json": json.dumps({"dest/sess-a.jsonl": 1}),
    "last_sync_time": "1.0",
}
OURS = {
    "config.json": json.dumps({"note": "from this store"}),
    "upload_manifest.json": json.dumps({"dest/mine.jsonl": 2}),
    "last_sync_time": "2.0",
    "no-auto-capture": "",
    "sync-refused.txt": "refused\n",
}


def _seeded(project):
    project.mkdir()
    _seed_recall_project(project, session_id="sess-a", chunk_id="sess-a:t0", knowledge_id="know-a",
                         journal_focus="focus", channel_id="msg-a", reminder_id="rem-a")
    return project


def _store_with(project, files):
    store = project / ".synapt" / "recall"
    store.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (store / name).write_text(text)
    return store


def _archive_with(tmp_path, extra):
    """A real export, plus the members an older or foreign archive may carry."""
    import io
    import tarfile

    plain, _ = export_recall_archive(_seeded(tmp_path / "source"), tmp_path / "plain.synapt-archive")
    out = tmp_path / "foreign.synapt-archive"
    with tarfile.open(plain, "r:*") as src, tarfile.open(out, "w:gz") as dst:
        for member in src.getmembers():
            dst.addfile(member, src.extractfile(member))
        for name, text in extra.items():
            info = tarfile.TarInfo(name)
            info.size = len(text.encode())
            dst.addfile(info, io.BytesIO(text.encode()))
    return out


def test_export_holds_no_settings_or_sync_state(tmp_path):
    import tarfile

    source = _seeded(tmp_path / "source")
    _store_with(source, {**OURS, **THEIRS})
    archive, _ = export_recall_archive(source, tmp_path / "a.synapt-archive")
    with tarfile.open(archive) as tf:
        names = set(tf.getnames())
    assert "reminders.json" in names  # control: root files are exported
    assert not names & set(OURS)


@pytest.mark.parametrize("mode", ["replace", "merge"])
def test_import_brings_no_settings(tmp_path, mode):
    dest = tmp_path / "dest"
    dest.mkdir()
    summary = import_recall_archive(dest, _archive_with(tmp_path, THEIRS), mode=mode)
    store = dest / ".synapt" / "recall"
    assert summary["settings_skipped"] is True
    assert (store / "reminders.json").exists()  # control: the import did run
    assert not [n for n in THEIRS if (store / n).exists()]


@pytest.mark.parametrize("mode", ["replace", "merge"])
def test_import_keeps_this_stores_own_settings_and_sync_state(tmp_path, mode):
    dest = tmp_path / "dest"
    store = _store_with(dest, OURS)
    import_recall_archive(dest, _archive_with(tmp_path, THEIRS), mode=mode)
    assert {n: (store / n).read_text() for n in OURS} == OURS


@pytest.mark.parametrize("mode", ["replace", "merge"])
@pytest.mark.parametrize("name", ["Config.json", "index/../config.json", "no-auto-capture", "notes.txt", "other/x.json"])
def test_import_skips_a_name_it_does_not_know(tmp_path, mode, name):
    dest = tmp_path / "dest"
    dest.mkdir()
    summary = import_recall_archive(dest, _archive_with(tmp_path, {name: "{}"}), mode=mode)
    left = {p.name.lower() for p in (dest / ".synapt" / "recall").iterdir()}
    assert "reminders.json" in left
    assert not left & {"config.json", "no-auto-capture", "notes.txt", "other"}
    assert summary["settings_skipped"] is name.lower().endswith("config.json")


def test_import_refuses_a_member_beside_the_extract_folder(tmp_path):
    dest = tmp_path / "dest"
    dest.mkdir()
    with pytest.raises(ValueError, match="Unsafe archive member path"):
        import_recall_archive(dest, _archive_with(tmp_path, {"../archive-2/x": "{}"}), mode="replace")


@pytest.mark.parametrize("held", [True, False])
def test_command_and_tool_say_settings_were_not_imported(tmp_path, monkeypatch, capsys, held):
    from synapt.recall.cli import cmd_import
    from synapt.recall.server import recall_import

    dest = tmp_path / "dest"
    dest.mkdir()
    monkeypatch.setenv("SYNAPT_RECALL_ROOT", str(dest))
    archive = _archive_with(tmp_path, THEIRS if held else {})
    line = "Settings in the archive were not imported. Yours are unchanged."
    cmd_import(SimpleNamespace(archive=str(archive), merge=False, replace=True, path=None))
    assert (line in capsys.readouterr().out) is held
    assert (line in recall_import(str(archive), mode="merge")) is held


def test_sync_push_sends_no_extra_file_from_outside_the_project(tmp_path, monkeypatch, capsys):
    from synapt.recall.cli import cmd_sync

    api, modules = _sync_api(return_value=PRIVATE)
    project = _sync_project(tmp_path)
    outside = tmp_path / "outside.txt"
    outside.write_text("x")
    extra = ["audit.jsonl", "../outside.txt", str(outside)]
    try:
        (project / "link.txt").symlink_to(outside)
        extra.append("link.txt")
    except OSError:
        pass  # Windows without the symlink right
    _store_with(project, {"config.json": json.dumps(
        {"sync": {"provider": "hf", "repo_id": "me/logs", "auto_sync": True, "extra_files": extra}})})
    monkeypatch.chdir(project)
    monkeypatch.setenv("HF_TOKEN", "fake-token")
    agree_to_upload(project, "me/logs")
    with patch.dict("sys.modules", modules):
        cmd_sync(SimpleNamespace(repo=None, direction="push"))
    sent = {c.kwargs["path_in_repo"] for c in api.upload_file.call_args_list}
    assert "audit.jsonl" in sent
    assert not sent & {"outside.txt", "link.txt"}
    err = capsys.readouterr().err
    for name in extra[1:]:
        assert f"Not sent: {name} is outside the project." in err


def test_a_refusal_note_that_cannot_be_deleted_does_not_stop_the_sync(tmp_path):
    api, modules = _sync_api(return_value=PRIVATE)
    project = _sync_project(tmp_path)
    (_store_with(project, {}) / "sync-refused.txt").mkdir()  # unlink on a folder raises on every platform
    assert _send(project, modules) == 2


# ---------------------------------------------------------------------------
# Tests: a replace keeps the earlier store
# ---------------------------------------------------------------------------


def _files(folder):
    """Every file and its bytes, without the locks and SQLite's scratch file, which a read may write again."""
    return {p.relative_to(folder).as_posix(): p.read_bytes() for p in folder.rglob("*")
            if p.is_file() and not p.name.endswith((".lock", "-shm"))}


def _beside(store):
    return sorted(p.name for p in store.parent.iterdir() if p != store and p.name != ".gitignore")


def _full_dest(tmp_path):
    """A destination store with data that no archive holds."""
    dest = _seeded(tmp_path / "dest")
    return dest, _store_with(dest, {**OURS, "mine.db": "only here"})


def test_replace_keeps_the_earlier_store_whole_and_says_where(tmp_path, capsys):
    from synapt.recall.cli import cmd_import

    dest, store = _full_dest(tmp_path)
    was = _files(store)
    archive = _archive_with(tmp_path, {})
    for n in (1, 2):  # two in one second must not share a name
        cmd_import(SimpleNamespace(archive=str(archive), merge=False, replace=True, path=str(dest)))
        out = capsys.readouterr().out
        kept = [store.parent / name for name in _beside(store)]
        assert len(kept) == n
        assert sum(str(k) in out for k in kept) == 1 and "Restart your agent" in out
    assert was in [_files(k) for k in kept]
    assert not (store / "mine.db").exists()


@pytest.mark.parametrize("fails", ["copy", "first rename", "second rename"])
def test_a_replace_that_fails_leaves_the_store_as_it_was(tmp_path, monkeypatch, fails):
    from synapt.recall import archive as mod

    dest, store = _full_dest(tmp_path)
    archive, was, real = _archive_with(tmp_path, {}), _files(store), Path.rename

    def copytree(src, dst):
        Path(dst).mkdir()
        (Path(dst) / "part").write_text("x")
        raise OSError("no space left")

    def rename(self, target):
        if self.name == "recall" and fails == "first rename" or self.name.startswith("recall.incoming-"):
            raise OSError("rename failed")
        return real(self, target)

    if fails == "copy":
        monkeypatch.setattr(mod.shutil, "copytree", copytree)
    else:
        monkeypatch.setattr(Path, "rename", rename)
    with pytest.raises(OSError):
        import_recall_archive(dest, archive, mode="replace")
    assert _files(store) == was
    assert _beside(store) == []


@pytest.mark.parametrize("in_the_gap", ["a new store appears", "another command repairs it"])
def test_a_store_that_appears_between_the_renames_does_not_cost_the_earlier_one(tmp_path, monkeypatch, in_the_gap):
    from synapt.recall.core import project_data_dir

    dest, store = _full_dest(tmp_path)
    archive, was, real = _archive_with(tmp_path, {}), _files(store), Path.rename

    def rename(self, target):
        if self.name.startswith("recall.incoming-"):
            if in_the_gap == "a new store appears":
                store.mkdir()
                (store / "new").write_text("x")
            else:
                project_data_dir(dest)
        return real(self, target)

    monkeypatch.setattr(Path, "rename", rename)
    with pytest.raises(OSError):
        import_recall_archive(dest, archive, mode="replace")
    assert _files(store) == was
    aside = _beside(store)
    assert [n.rsplit("-", 2)[0] for n in aside] == (
        ["recall.made-during-import"] if in_the_gap == "a new store appears" else [])


def _stopped(store, before=("1-a",), incoming=("1-a",)):
    """The folders a stopped import leaves: no live store, earlier ones and unfinished ones."""
    for stamp in before[1:]:
        (store.parent / f"recall.before-import-{stamp}").mkdir()
    store.rename(store.parent / f"recall.before-import-{before[0]}")
    for stamp in incoming:
        (store.parent / f"recall.incoming-{stamp}").mkdir()


@pytest.mark.parametrize("before", [("1-a",), ("1-a", "0-z")])
def test_an_import_stopped_between_the_renames_is_put_back(tmp_path, capsys, before):
    from synapt.recall.core import project_data_dir

    dest, store = _full_dest(tmp_path)
    was = _files(store)
    _stopped(store, before=before)
    assert project_data_dir(dest) == store
    assert _files(store) == was
    said = capsys.readouterr().err
    assert f"Your earlier store is back at {store}." in said
    assert f"What the import had copied is at {store.parent / 'recall.incoming-1-a'}." in said
    project_data_dir(dest)
    assert capsys.readouterr().err == ""  # said once


@pytest.mark.parametrize("before, incoming", [(("1-a",), ("2-b",)), (("1-a", "2-b"), ("1-a", "2-b"))])
def test_leftovers_that_do_not_say_which_store_are_refused(tmp_path, before, incoming):
    from synapt.recall.core import project_data_dir

    dest, store = _full_dest(tmp_path)
    _stopped(store, before, incoming)
    was = _beside(store)
    with pytest.raises(ValueError, match="No recall store at") as refused:
        project_data_dir(dest)
    assert not store.exists() and _beside(store) == was
    for name in was:
        assert name in str(refused.value)


def test_an_earlier_store_alone_does_not_come_back(tmp_path):
    from synapt.recall.core import project_data_dir

    dest, store = _full_dest(tmp_path)
    _stopped(store, incoming=())
    assert project_data_dir(dest) == store
    assert not store.exists()


def test_a_stopped_import_in_a_nested_store_is_not_walked_past(tmp_path, monkeypatch):
    from synapt.recall.core import _gripspace_cache, project_data_dir

    outer = _seeded(tmp_path / "outer")
    nested = _seeded(outer / "nested")  # before the marker: seeding a folder in a workspace fills the workspace's store
    (outer / ".grip").mkdir()
    _gripspace_cache.clear()
    monkeypatch.delenv("SYNAPT_RECALL_ROOT", raising=False)
    monkeypatch.delenv("GRIPSPACE_ROOT", raising=False)
    monkeypatch.chdir(nested)
    store = nested / ".synapt" / "recall"
    assert project_data_dir().resolve() == store.resolve()  # control: the nested store is the one in use
    was = _files(store)
    _stopped(store)
    assert project_data_dir().resolve() == store.resolve()
    assert _files(store) == was


@pytest.mark.parametrize("holds", ["everything", "one transcript", "the old flat layout", "a linked index"])
def test_import_with_no_mode_refuses_a_store_that_holds_data(tmp_path, monkeypatch, capsys, holds):
    from synapt.recall.cli import cmd_import
    from synapt.recall.server import recall_import

    dest = tmp_path / "dest"
    if holds == "everything":
        dest, store = _full_dest(tmp_path)
    elif holds == "a linked index":
        store, elsewhere = dest / ".synapt" / "recall", tmp_path / "elsewhere"
        store.mkdir(parents=True)
        elsewhere.mkdir()
        (elsewhere / "recall.db").write_text("on another disk")
        try:
            (store / "index").symlink_to(elsewhere, target_is_directory=True)
        except OSError:
            pytest.skip("this system does not let the test make a link")
        allow(dest, links=True)
    else:
        folder = "worktrees/dest/transcripts" if holds == "one transcript" else "transcripts"
        store = dest / ".synapt" / "recall"
        (store / folder).mkdir(parents=True)
        (store / folder / "s.jsonl").write_text("{}\n")
    monkeypatch.setenv("SYNAPT_RECALL_ROOT", str(dest))
    archive, was = _archive_with(tmp_path, {}), _files(store)
    with pytest.raises(SystemExit) as stop:
        cmd_import(SimpleNamespace(archive=str(archive), merge=False, replace=False, path=None))
    assert stop.value.code == 1
    for text in (capsys.readouterr().err, recall_import(str(archive))):
        assert "already holds data. Nothing was changed" in text and "--merge or --replace" in text
    assert _files(store) == was and _beside(store) == []
    assert (store / "index").is_symlink() is (holds == "a linked index")


@pytest.mark.parametrize("has", ["no store", "settings only", "a dead build's marker"])
def test_import_with_no_mode_fills_a_store_without_data(tmp_path, has):
    dest = tmp_path / "dest"
    dest.mkdir()
    store = dest / ".synapt" / "recall"
    if has == "settings only":
        _store_with(dest, {**OURS, "build.lock": ""})
    elif has == "a dead build's marker":
        _store_with(dest, {"build.lock": "", "build.running": "pid 1\n"})
    summary = import_recall_archive(dest, _archive_with(tmp_path, {}))
    assert summary["mode"] == "replace" and summary["kept_store"] is None
    assert (store / "reminders.json").exists()
    assert (store / "config.json").exists() is (has == "settings only")
    assert _beside(store) == []


@pytest.mark.parametrize("mode", ["replace", "merge"])
def test_import_refuses_while_a_build_holds_the_lock(tmp_path, mode):
    from synapt.recall.cli import _acquire_build_lock, _release_build_lock

    dest, store = _full_dest(tmp_path)
    archive, was = _archive_with(tmp_path, {}), _files(store)
    lock = _acquire_build_lock(store, timeout=0)
    try:
        with pytest.raises(RuntimeError, match="a build is using"):
            import_recall_archive(dest, archive, mode=mode)
    finally:
        _release_build_lock(lock)
    assert _files(store) == was and _beside(store) == []
    import_recall_archive(dest, archive, mode=mode)  # control: it works once the lock is free


def test_a_merge_holds_the_build_lock_while_it_writes_and_lets_it_go(tmp_path, monkeypatch):
    from synapt.recall import archive as mod
    from synapt.recall.cli import _acquire_build_lock, _release_build_lock

    dest, store = _full_dest(tmp_path)
    archive, held, real = _archive_with(tmp_path, {}), [], mod._write_knowledge_jsonl

    def last_write(*a):
        held.append(_acquire_build_lock(store, timeout=0))
        return real(*a)

    monkeypatch.setattr(mod, "_write_knowledge_jsonl", last_write)
    import_recall_archive(dest, archive, mode="merge")
    assert held == [None]
    lock = _acquire_build_lock(store, timeout=0)
    assert lock is not None
    _release_build_lock(lock)


def _folder_below_another_store(tmp_path, kind):
    """A seeded store, and a folder without one from which recall uses that store."""
    import subprocess

    above = _seeded(tmp_path / "above")
    if kind == "a plain folder in a workspace":
        (above / ".grip").mkdir()
        named = above / "drafts"
        named.mkdir()
    elif kind == "a folder in a plain checkout":
        (above / ".git").mkdir()
        named = above / "drafts"
        named.mkdir()
    else:
        who = ["-c", "user.name=t", "-c", "user.email=t@t"]
        named = tmp_path / "linked"
        for args in (["init", "-q"], [*who, "commit", "-q", "--allow-empty", "-m", "init"],
                     ["worktree", "add", "-q", str(named), "-b", "side"]):
            subprocess.run(["git", "-C", str(above), *args], check=True)
    return above / ".synapt" / "recall", named


def _import(archive, mode, path=None):
    from synapt.recall.cli import cmd_import

    cmd_import(SimpleNamespace(archive=str(archive), merge=mode == "merge", replace=mode == "replace",
                               path=str(path) if path else None))


@pytest.fixture
def no_root_set(tmp_path, monkeypatch):
    monkeypatch.delenv("SYNAPT_RECALL_ROOT", raising=False)
    monkeypatch.delenv("GRIPSPACE_ROOT", raising=False)
    monkeypatch.chdir(tmp_path)


BELOW = pytest.mark.parametrize(
    "kind", ["a plain folder in a workspace", "a linked worktree", "a folder in a plain checkout"]
)
MODES = pytest.mark.parametrize("mode", ["replace", "merge", None])


@MODES
@BELOW
def test_import_refuses_a_folder_named_from_which_recall_uses_another_store(tmp_path, monkeypatch, capsys, no_root_set,
                                                                            kind, mode):
    above, named = _folder_below_another_store(tmp_path, kind)
    archive = _archive_with(tmp_path, {})
    was, beside = _files(above), _beside(above)
    with pytest.raises(SystemExit) as stop:
        _import(archive, mode, named)
    said = capsys.readouterr().err
    assert stop.value.code == 1 and "Nothing was changed" in said
    monkeypatch.chdir(named)
    used = project_data_dir()  # what recall really uses from there
    assert used.resolve() == above.resolve()
    assert f"uses the store at {used}," in said and f"name {used.parent.parent}." in said
    assert f"SYNAPT_RECALL_ROOT={shlex.quote(str(named.resolve()))} " in said
    assert _files(above) == was and _beside(above) == beside
    assert not (named / ".synapt").exists()


@MODES
@BELOW
def test_import_with_the_root_variable_lands_in_that_folder(tmp_path, monkeypatch, capsys, no_root_set, kind, mode):
    above, named = _folder_below_another_store(tmp_path, kind)
    archive = _archive_with(tmp_path, {})
    assert store_used_from(named).resolve() == above.resolve()  # control: recall run in the folder goes up
    monkeypatch.setenv("SYNAPT_RECALL_ROOT", str(named))
    was, beside = _files(above), _beside(above)
    _import(archive, mode)
    store = named / ".synapt" / "recall"
    assert f"store={store.resolve()}" in capsys.readouterr().out
    assert project_data_dir().resolve() == store.resolve()  # recall with the variable set reads what was imported
    assert (store / "reminders.json").exists() and (store / "index").is_dir()
    assert _files(above) == was and _beside(above) == beside


@BELOW
def test_import_into_the_root_above_works_when_it_is_named(tmp_path, no_root_set, kind):
    above, _ = _folder_below_another_store(tmp_path, kind)
    (above / "mine.db").write_text("only here")
    _import(_archive_with(tmp_path, {}), "replace", above.parent.parent)
    assert (above / "reminders.json").exists() and not (above / "mine.db").exists()


@pytest.mark.parametrize("own", ["its own store", "its own store in a plain checkout"])
def test_import_into_a_folder_named_works_when_recall_uses_its_own_store(tmp_path, no_root_set, own):
    from synapt.recall.core import _gripspace_cache

    above = _seeded(tmp_path / "above")
    named = above / "drafts"
    if own == "its own store":
        _seeded(named)  # before the marker: seeding a folder in a workspace fills the workspace's store
        (above / ".grip").mkdir()
        _gripspace_cache.clear()
        assert project_data_dir(named).resolve() == (above / ".synapt" / "recall").resolve()  # control: it goes up
    else:  # a folder with no store of its own in a checkout is refused: the refusing rows above
        _seeded(named)
        (above / ".git").mkdir()
    store = named / ".synapt" / "recall"
    was = _files(above / ".synapt" / "recall")
    _import(_archive_with(tmp_path, {"index/new.txt": "in"}), "replace", named)
    assert (store / "index" / "new.txt").read_text() == "in"
    assert _files(above / ".synapt" / "recall") == was


# ---------------------------------------------------------------------------
# Tests: export reads the store in the folder set or named
# ---------------------------------------------------------------------------

def _export(out, path=None):
    from synapt.recall.cli import cmd_export

    cmd_export(SimpleNamespace(output=str(out), path=str(path) if path else None,
                               exclude_transcripts=False, exclude_channels=False))


def _manifest_of(archive):
    import tarfile

    with tarfile.open(archive, "r:gz") as tf:
        return json.load(tf.extractfile("manifest.json"))


@BELOW
@pytest.mark.parametrize("how", ["the variable names it", "run from the folder"])
def test_export_reads_the_store_the_folder_itself_holds(tmp_path, monkeypatch, capsys, no_root_set, kind, how):
    above, named = _folder_below_another_store(tmp_path, kind)
    store = named / ".synapt" / "recall"
    store.mkdir(parents=True)
    (store / "knowledge.jsonl").write_text("")  # recall counts a store as begun from this file on
    # control: a second look at the folder by name goes up, but in a plain checkout a named folder is used itself
    named_store = store if kind == "a folder in a plain checkout" else above
    assert project_data_dir(named).resolve() == named_store.resolve()
    if how == "run from the folder":
        monkeypatch.chdir(named)
    else:
        monkeypatch.setenv("SYNAPT_RECALL_ROOT", str(named))
    assert project_data_dir().resolve() == store.resolve()  # control: recall itself uses the folder's own store
    out = tmp_path / "out.synapt-archive"
    _export(out)
    assert sorted(_archive_member_names(out)) == ["knowledge.jsonl", "manifest.json"]
    assert _manifest_of(out)["data_dir"] == str(store.resolve())
    assert _manifest_of(out)["chunk_count"] == 0
    assert f"store={store.resolve()}" in capsys.readouterr().out


@BELOW
def test_export_refuses_a_folder_named_from_which_recall_uses_another_store(tmp_path, monkeypatch, capsys, no_root_set,
                                                                            kind):
    above, named = _folder_below_another_store(tmp_path, kind)
    was, out = _files(above), tmp_path / "new" / "out.synapt-archive"
    with pytest.raises(SystemExit) as stop:
        _export(out, named)
    said = capsys.readouterr().err
    assert stop.value.code == 1 and "Nothing was written" in said
    monkeypatch.chdir(named)
    used = project_data_dir()  # what recall really uses from there
    assert used.resolve() == above.resolve()
    assert f"uses the store at {used}," in said and f"name {used.parent.parent}." in said
    assert not out.parent.exists() and not (named / ".synapt").exists() and _files(above) == was


@BELOW
@pytest.mark.parametrize("how", ["run from the folder below", "the root above is named"])
def test_export_of_the_store_above_works_as_before(tmp_path, monkeypatch, no_root_set, kind, how):
    above, named = _folder_below_another_store(tmp_path, kind)
    out = tmp_path / "out.synapt-archive"
    if how == "run from the folder below":
        monkeypatch.chdir(named)
        _export(out)
    else:
        _export(out, above.parent.parent)
    assert Path(_manifest_of(out)["data_dir"]).resolve() == above.resolve()
    assert "reminders.json" in _archive_member_names(out)


@pytest.mark.parametrize("has", ["nothing", "settings only"])
def test_export_of_a_folder_without_data_writes_no_archive(tmp_path, monkeypatch, capsys, no_root_set, has):
    _, named = _folder_below_another_store(tmp_path, "a plain folder in a workspace")
    if has == "settings only":
        (named / ".synapt" / "recall").mkdir(parents=True)
        (named / ".synapt" / "recall" / "config.json").write_text("{}")
    monkeypatch.setenv("SYNAPT_RECALL_ROOT", str(named))
    out = tmp_path / "out.synapt-archive"
    with pytest.raises(SystemExit) as stop:
        _export(out)
    said = capsys.readouterr().err
    assert stop.value.code == 1 and "No recall data found at" in said and "Nothing was written" in said
    assert not out.exists()


def test_the_root_in_a_refusal_can_be_pasted_when_the_folder_has_a_space(tmp_path, capsys, no_root_set):
    above, _ = _folder_below_another_store(tmp_path, "a plain folder in a workspace")
    named = above.parent.parent / "my drafts"
    named.mkdir()
    with pytest.raises(SystemExit):
        _export(tmp_path / "out.synapt-archive", named)
    assert f"SYNAPT_RECALL_ROOT='{named.resolve()}' and" in capsys.readouterr().err

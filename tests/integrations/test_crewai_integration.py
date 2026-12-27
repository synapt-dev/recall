from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

pytest.importorskip("crewai")
from crewai.memory.storage.backend import MemoryRecord

from synapt.integrations import crewai as synapt_crewai


def test_synapt_storage_saves_and_searches(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    saved: list[tuple[str, str, bool]] = []

    def fake_recall_save(**kwargs) -> str:
        saved.append((kwargs.get("node_id", ""), kwargs.get("content", ""), kwargs.get("retract", False)))
        return "Knowledge node ok"

    monkeypatch.setattr(synapt_crewai, "_recall_save", fake_recall_save)
    storage = synapt_crewai.SynaptStorage(path=tmp_path / "crewai.jsonl")
    record = MemoryRecord(content="CrewAI adapter stored in recall", scope="/crew/test", categories=["integration"], metadata={"kind": "note"}, importance=0.9, embedding=[1.0, 0.0])

    storage.save([record])
    results = storage.search([1.0, 0.0], scope_prefix="/crew", categories=["integration"], metadata_filter={"kind": "note"})

    assert saved == [(record.id, record.content, False)]
    assert len(results) == 1
    assert results[0][0].id == record.id


def test_synapt_storage_delete_retracts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    retracted: list[str] = []

    def fake_recall_save(**kwargs) -> str:
        if kwargs.get("retract") and kwargs.get("node_id"):
            retracted.append(kwargs["node_id"])
        return "Knowledge node ok"

    monkeypatch.setattr(synapt_crewai, "_recall_save", fake_recall_save)
    storage = synapt_crewai.SynaptStorage(path=tmp_path / "crewai.jsonl")
    record = MemoryRecord(content="delete me", embedding=[0.0, 1.0])
    storage.save([record])

    assert storage.delete(record_ids=[record.id]) == 1
    assert retracted == [record.id]
    assert storage.count() == 0


def test_list_scopes_returns_immediate_children(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(synapt_crewai, "_recall_save", lambda **kwargs: "Knowledge node ok")
    storage = synapt_crewai.SynaptStorage(path=tmp_path / "crewai.jsonl")
    storage.save(
        [
            MemoryRecord(content="alpha", scope="/crew/test", embedding=[1.0, 0.0]),
            MemoryRecord(content="beta", scope="/ops/runbook", embedding=[0.0, 1.0]),
        ]
    )

    assert storage.list_scopes("/") == ["/crew", "/ops"]
    assert storage.list_scopes("/crew") == ["/crew/test"]


OLD = datetime(2020, 1, 1)
NEW = datetime(2030, 1, 1)
CUTOFF = datetime(2025, 1, 1)


def _seed(path: Path, *records: MemoryRecord) -> object:
    storage = synapt_crewai.SynaptStorage(path=path)
    storage.save(list(records))
    return storage


def _left(path: Path) -> list[str]:
    return sorted(r.content for r in synapt_crewai.SynaptStorage(path=path).list_records())


def test_older_than_alone_keeps_new_records(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(synapt_crewai, "_recall_save", lambda **kwargs: "Knowledge node ok")
    path = tmp_path / "crewai.jsonl"
    storage = _seed(path, MemoryRecord(content="old", created_at=OLD), MemoryRecord(content="new", created_at=NEW))

    assert storage.delete(older_than=CUTOFF) == 1
    assert _left(path) == ["new"]


def test_older_than_with_scope_keeps_old_record_of_another_scope(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(synapt_crewai, "_recall_save", lambda **kwargs: "Knowledge node ok")
    path = tmp_path / "crewai.jsonl"
    storage = _seed(
        path,
        MemoryRecord(content="old a", scope="/a", created_at=OLD),
        MemoryRecord(content="old b", scope="/b", created_at=OLD),
        MemoryRecord(content="new a", scope="/a", created_at=NEW),
    )

    assert storage.delete(older_than=CUTOFF, scope_prefix="/a") == 1
    assert _left(path) == ["new a", "old b"]


def test_older_than_with_record_ids_takes_only_old_named_records(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(synapt_crewai, "_recall_save", lambda **kwargs: "Knowledge node ok")
    path = tmp_path / "crewai.jsonl"
    old_one = MemoryRecord(content="old one", created_at=OLD)
    new_one = MemoryRecord(content="new one", created_at=NEW)
    storage = _seed(path, old_one, MemoryRecord(content="old two", created_at=OLD), new_one)

    assert storage.delete(record_ids=[old_one.id, new_one.id], older_than=CUTOFF) == 1
    assert _left(path) == ["new one", "old two"]


def test_delete_with_no_condition_takes_all(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(synapt_crewai, "_recall_save", lambda **kwargs: "Knowledge node ok")
    path = tmp_path / "crewai.jsonl"
    storage = _seed(path, MemoryRecord(content="old", created_at=OLD), MemoryRecord(content="new", scope="/a", created_at=NEW))

    assert storage.delete() == 2
    assert _left(path) == []


@pytest.mark.parametrize("other", [{}, {"older_than": CUTOFF}, {"scope_prefix": "/"}], ids=["alone", "older_than", "scope"])
@pytest.mark.parametrize("empty", [{"record_ids": []}, {"categories": []}, {"metadata_filter": {}}], ids=["ids", "categories", "metadata"])
def test_delete_with_an_empty_condition_takes_none(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, empty: dict, other: dict) -> None:
    monkeypatch.setattr(synapt_crewai, "_recall_save", lambda **kwargs: "Knowledge node ok")
    path = tmp_path / "crewai.jsonl"
    storage = _seed(path, MemoryRecord(content="old", created_at=OLD), MemoryRecord(content="new", created_at=NEW))

    assert storage.delete(**empty, **other) == 0
    assert _left(path) == ["new", "old"]


def test_memory_forget_with_empty_categories_takes_none_and_reset_takes_all(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(synapt_crewai, "_recall_save", lambda **kwargs: "Knowledge node ok")
    path = tmp_path / "crewai.jsonl"
    _seed(path, MemoryRecord(content="old", created_at=OLD), MemoryRecord(content="new", created_at=NEW))
    memory = synapt_crewai.SynaptMemory(path=path)

    assert memory.forget(categories=[]) == 0
    assert _left(path) == ["new", "old"]
    memory.reset()
    assert _left(path) == []


def test_reset_with_scope_takes_that_scope_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(synapt_crewai, "_recall_save", lambda **kwargs: "Knowledge node ok")
    path = tmp_path / "crewai.jsonl"
    storage = _seed(path, MemoryRecord(content="in a", scope="/a/x"), MemoryRecord(content="in b", scope="/b"))

    storage.reset(scope_prefix="/a")

    assert _left(path) == ["in b"]


@pytest.mark.parametrize(
    ("created_tz", "cutoff_tz"),
    [(None, timezone.utc), (timezone.utc, None), (timezone(timedelta(hours=5)), timezone.utc)],
)
def test_older_than_compares_naive_and_aware_times(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, created_tz, cutoff_tz) -> None:
    monkeypatch.setattr(synapt_crewai, "_recall_save", lambda **kwargs: "Knowledge node ok")
    path = tmp_path / "crewai.jsonl"
    storage = _seed(path, MemoryRecord(content="old", created_at=OLD.replace(tzinfo=created_tz)), MemoryRecord(content="new", created_at=NEW.replace(tzinfo=created_tz)))

    assert storage.delete(older_than=CUTOFF.replace(tzinfo=cutoff_tz)) == 1
    assert _left(path) == ["new"]


def test_memory_forget_older_than_keeps_new_records(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(synapt_crewai, "_recall_save", lambda **kwargs: "Knowledge node ok")
    path = tmp_path / "crewai.jsonl"
    _seed(path, MemoryRecord(content="old", created_at=OLD), MemoryRecord(content="new", created_at=NEW))
    memory = synapt_crewai.SynaptMemory(path=path)

    assert memory.forget(older_than=CUTOFF) == 1
    assert _left(path) == ["new"]


@pytest.mark.parametrize("scope", ["crew/x", "/crew/x/", "/crew/x"])
def test_delete_with_record_ids_reads_scope_as_crewai_stores_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, scope: str) -> None:
    monkeypatch.setattr(synapt_crewai, "_recall_save", lambda **kwargs: "Knowledge node ok")
    path = tmp_path / "crewai.jsonl"
    named = MemoryRecord(content="named", scope="/crew/x")
    storage = _seed(path, named, MemoryRecord(content="other", scope="/crew/x"))

    assert storage.delete(record_ids=[named.id], scope_prefix=scope) == 1
    assert _left(path) == ["other"]


def test_older_than_reads_naive_time_as_utc_hours_apart(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(synapt_crewai, "_recall_save", lambda **kwargs: "Knowledge node ok")
    path = tmp_path / "crewai.jsonl"
    storage = _seed(path, MemoryRecord(content="noon", created_at=datetime(2026, 6, 1, 12)), MemoryRecord(content="two", created_at=datetime(2026, 6, 1, 14)))

    assert storage.delete(older_than=datetime(2026, 6, 1, 13, tzinfo=timezone.utc)) == 1
    assert _left(path) == ["two"]


def _save_alpha_beta(path: Path) -> tuple[object, MemoryRecord, MemoryRecord]:
    storage = synapt_crewai.SynaptStorage(path=path)
    alpha = MemoryRecord(content="alpha text", embedding=[1.0, 0.0])
    beta = MemoryRecord(content="beta text", embedding=[0.0, 1.0])
    storage.save([alpha, beta])
    return storage, alpha, beta


def _assert_beta_ranks_first(path: Path, beta: MemoryRecord) -> None:
    results = synapt_crewai.SynaptStorage(path=path).search([0.0, 1.0])
    assert [r.content for r, _ in results][0] == beta.content
    assert results[0][1] > results[1][1]


def test_search_ranks_by_saved_embedding(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(synapt_crewai, "_recall_save", lambda **kwargs: "Knowledge node ok")
    path = tmp_path / "crewai.jsonl"
    _, _, beta = _save_alpha_beta(path)

    _assert_beta_ranks_first(path, beta)


def test_update_keeps_embeddings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(synapt_crewai, "_recall_save", lambda **kwargs: "Knowledge node ok")
    path = tmp_path / "crewai.jsonl"
    storage, alpha, beta = _save_alpha_beta(path)

    storage.update(alpha.model_copy(update={"content": "alpha text v2"}))

    _assert_beta_ranks_first(path, beta)


def test_delete_of_another_record_keeps_embeddings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(synapt_crewai, "_recall_save", lambda **kwargs: "Knowledge node ok")
    path = tmp_path / "crewai.jsonl"
    storage, _, beta = _save_alpha_beta(path)
    gamma = MemoryRecord(content="gamma text", embedding=[0.5, 0.5])
    storage.save([gamma])

    assert storage.delete(record_ids=[gamma.id]) == 1

    _assert_beta_ranks_first(path, beta)


def test_second_save_keeps_embeddings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(synapt_crewai, "_recall_save", lambda **kwargs: "Knowledge node ok")
    path = tmp_path / "crewai.jsonl"
    storage, _, beta = _save_alpha_beta(path)

    storage.save([MemoryRecord(content="gamma text", embedding=[-1.0, 0.0])])

    _assert_beta_ranks_first(path, beta)


@pytest.mark.parametrize("call", ["update", "delete_other", "second_save"])
def test_call_on_file_with_embeddings_keeps_them(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, call: str) -> None:
    monkeypatch.setattr(synapt_crewai, "_recall_save", lambda **kwargs: "Knowledge node ok")
    path = tmp_path / "crewai.jsonl"
    alpha = MemoryRecord(content="alpha text", embedding=[1.0, 0.0])
    beta = MemoryRecord(content="beta text", embedding=[0.0, 1.0])
    gamma = MemoryRecord(content="gamma text", embedding=[0.5, 0.5])
    path.write_text("".join(json.dumps({**r.model_dump(mode="json"), "embedding": r.embedding}) + "\n" for r in (alpha, beta, gamma)))
    storage = synapt_crewai.SynaptStorage(path=path)

    if call == "update":
        storage.update(alpha.model_copy(update={"content": "alpha text v2"}))
    elif call == "delete_other":
        assert storage.delete(record_ids=[gamma.id]) == 1
    else:
        storage.save([MemoryRecord(content="delta text", embedding=[-1.0, 0.0])])

    _assert_beta_ranks_first(path, beta)


def test_save_aware_record_beside_naive_one(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(synapt_crewai, "_recall_save", lambda **kwargs: "Knowledge node ok")
    path = tmp_path / "crewai.jsonl"
    naive = MemoryRecord(content="naive", scope="/a", created_at=datetime(2026, 6, 1, 12))
    aware = MemoryRecord(content="aware", scope="/a", created_at=datetime(2026, 6, 1, 20, tzinfo=timezone(timedelta(hours=9))))
    storage = _seed(path, naive, aware)

    assert [r.content for r in storage.list_records()] == ["naive", "aware"]
    info = storage.get_scope_info("/a")
    assert (info.oldest_record, info.newest_record) == (aware.created_at, naive.created_at)


@pytest.mark.parametrize("place", [0, 1, 2])
def test_batch_with_a_record_recall_refuses_is_kept_whole(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, place: int) -> None:
    _real_recall(tmp_path, monkeypatch)
    path = tmp_path / "crewai.jsonl"
    storage = _seed(path, MemoryRecord(content="kept"))
    batch = [MemoryRecord(content="one"), MemoryRecord(content="two")]
    batch.insert(place, MemoryRecord(content="x" * 4001))

    storage.save(batch)

    assert _left(path) == sorted(["kept", "one", "two", "x" * 4001])
    assert [storage.get_record(r.id).content for r in batch] == [r.content for r in batch]
    # Recall took the other two, and the log names the one it did not take, with the limit.
    (told,) = [r.getMessage() for r in caplog.records if r.name == synapt_crewai.logger.name]
    assert f"recall did not save node {batch[place].id}: " in told and "4000" in told
    for record in batch:
        answer = synapt_crewai._recall_save(node_id=record.id, retract=True)
        assert answer.startswith("Knowledge node retracted") == (record is not batch[place]), answer


@pytest.mark.parametrize("merged_text, new_text", [("y" * 4001, "new"), ("merged", "z" * 4001)], ids=["update-refused", "new-refused"])
def test_background_save_keeps_all_when_recall_refuses_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, merged_text: str, new_text: str
) -> None:
    """CrewAI's own background save updates a merged record, then saves the new one, with no catch between."""
    import crewai.memory.encoding_flow as encoding_flow
    from crewai.memory.analyze import ConsolidationAction, ConsolidationPlan

    _real_recall(tmp_path, monkeypatch)
    path = tmp_path / "crewai.jsonl"
    old = MemoryRecord(content="old", categories=["c"], embedding=[1.0, 0.0])
    _seed(path, old)
    # Only the model's answer and the vectors are made up.
    merge = ConsolidationAction(action="update", record_id=old.id, new_content=merged_text, reason="merged")
    plan = ConsolidationPlan(actions=[merge], insert_new=True)
    monkeypatch.setattr(encoding_flow, "analyze_for_consolidation", lambda *args, **kwargs: plan)
    memory = synapt_crewai.SynaptMemory(path=path, embedder=lambda texts: [[1.0, 0.0] for _ in texts])

    monkeypatch.setattr(memory, "_on_save_done", lambda future: None)  # keeps the finished save in the list
    memory.remember_many([new_text], scope="/", categories=["c"], metadata={}, importance=0.5)
    memory.drain_writes()

    (save,) = memory._pending_saves
    assert save.exception() is None
    assert _left(path) == sorted([merged_text, new_text])
    assert caplog.text.count("the limit is 4000") == 1


@pytest.mark.parametrize("kind", [OSError, RuntimeError])
def test_save_keeps_the_records_when_recall_itself_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, kind: type) -> None:
    def broken(**kwargs):
        raise kind("a text of the library")

    monkeypatch.setattr(synapt_crewai, "_recall_save", broken)
    path = tmp_path / "crewai.jsonl"
    _seed(path, MemoryRecord(content="one"), MemoryRecord(content="two"))

    assert _left(path) == ["one", "two"]
    assert caplog.text.count(f": {kind.__name__}. ") == 2 and "a text of the library" not in caplog.text


def _real_recall(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    (tmp_path / "recall").mkdir()
    monkeypatch.setenv("SYNAPT_RECALL_ROOT", str(tmp_path / "recall"))


def test_delete_of_record_recall_never_held_succeeds(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "crewai.jsonl"
    with monkeypatch.context() as m:
        m.setattr(synapt_crewai, "_recall_save", lambda **kwargs: "Knowledge node ok")
        storage = _seed(path, MemoryRecord(content="ghost"), MemoryRecord(content="kept"))
    _real_recall(tmp_path, monkeypatch)
    ghost = next(r for r in storage.list_records() if r.content == "ghost")

    assert storage.delete(record_ids=[ghost.id]) == 1
    assert _left(path) == ["kept"]


def test_delete_of_record_already_retracted_succeeds(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _real_recall(tmp_path, monkeypatch)
    path = tmp_path / "crewai.jsonl"
    storage = _seed(path, MemoryRecord(content="gone before"), MemoryRecord(content="kept"))
    gone = next(r for r in storage.list_records() if r.content == "gone before")
    first = synapt_crewai._recall_save(node_id=gone.id, retract=True)
    assert first.startswith("Knowledge node retracted")

    assert storage.delete(record_ids=[gone.id]) == 1
    assert _left(path) == ["kept"]


@pytest.mark.parametrize(
    "answer",
    [
        "Error: node_id is required for retract.",
        "Error: node other-id not found.",
        "Error: node {id} not found. Try again.",
    ],
)
def test_delete_raises_on_any_other_refusal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, answer: str) -> None:
    path = tmp_path / "crewai.jsonl"
    storage = _seed_ok(path, monkeypatch)
    before = path.read_text()
    gone = storage.list_records()[0]
    monkeypatch.setattr(synapt_crewai, "_recall_save", lambda **kwargs: answer.replace("{id}", gone.id))

    with pytest.raises(RuntimeError, match="recall did not save node"):
        storage.delete(record_ids=[gone.id])
    assert path.read_text() == before


def test_warning_of_a_save_that_failed_inside_recall_quotes_no_library_text(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    import sqlite3

    from synapt.recall.storage import RecallDB

    def broken(self, *args, **kwargs):
        raise sqlite3.OperationalError("Could not decode to UTF-8 column with text 'a stored text'")

    _real_recall(tmp_path, monkeypatch)
    monkeypatch.setattr(RecallDB, "upsert_knowledge_node", broken)
    path = tmp_path / "crewai.jsonl"
    _seed(path, MemoryRecord(content="one"))

    assert _left(path) == ["one"]
    assert "the save failed inside recall." in caplog.text and "a stored text" not in caplog.text


def test_save_answer_not_found_is_told(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    path = tmp_path / "crewai.jsonl"
    storage = _seed_ok(path, monkeypatch)
    record = MemoryRecord(content="new")
    monkeypatch.setattr(synapt_crewai, "_recall_save", lambda **kwargs: f"Error: node {record.id} not found.")

    storage.save([record])
    assert _left(path) == ["gone", "kept", "new"]
    assert f"recall did not save node {record.id}: " in caplog.text


def _seed_ok(path: Path, monkeypatch: pytest.MonkeyPatch) -> object:
    with monkeypatch.context() as m:
        m.setattr(synapt_crewai, "_recall_save", lambda **kwargs: "Knowledge node ok")
        return _seed(path, MemoryRecord(content="gone"), MemoryRecord(content="kept"))


def test_retract_that_fails_raises_and_leaves_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import sqlite3

    from synapt.recall.storage import RecallDB

    _real_recall(tmp_path, monkeypatch)
    path = tmp_path / "crewai.jsonl"
    storage = _seed(path, MemoryRecord(content="gone"), MemoryRecord(content="kept"))
    before = path.read_text()
    gone = next(r for r in storage.list_records() if r.content == "gone")

    def locked(self, node):
        raise sqlite3.OperationalError("database is locked")

    with monkeypatch.context() as stop:
        stop.setattr(RecallDB, "upsert_knowledge_node", locked)
        with pytest.raises(RuntimeError, match="did not finish the delete .*database is locked"):
            storage.delete(record_ids=[gone.id])
    assert path.read_text() == before

    # The same delete again finishes it.
    assert storage.delete(record_ids=[gone.id]) == 1
    assert _left(path) == ["kept"]


def _scoped(path: Path, monkeypatch: pytest.MonkeyPatch) -> object:
    monkeypatch.setattr(synapt_crewai, "_recall_save", lambda **kwargs: "Knowledge node ok")
    return _seed(
        path,
        MemoryRecord(content="a", scope="/a", embedding=[1.0, 0.0]),
        MemoryRecord(content="ab", scope="/ab", embedding=[1.0, 0.0]),
        MemoryRecord(content="a/b", scope="/a/b", embedding=[1.0, 0.0]),
    )


def test_delete_of_scope_keeps_scope_that_only_shares_its_letters(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "crewai.jsonl"
    storage = _scoped(path, monkeypatch)

    assert storage.delete(scope_prefix="/a") == 2
    assert _left(path) == ["ab"]


def test_search_of_scope_skips_scope_that_only_shares_its_letters(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    storage = _scoped(tmp_path / "crewai.jsonl", monkeypatch)

    found = storage.search([1.0, 0.0], scope_prefix="/a")
    assert sorted(r.content for r, _ in found) == ["a", "a/b"]


def test_save_of_deleted_record_is_kept_and_told(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    _real_recall(tmp_path, monkeypatch)
    path = tmp_path / "crewai.jsonl"
    storage = _seed(path, MemoryRecord(content="gone"), MemoryRecord(content="kept"))
    gone = next(r for r in storage.list_records() if r.content == "gone")
    storage.delete(record_ids=[gone.id])

    storage.save([gone])
    assert _left(path) == ["gone", "kept"]
    assert "is retracted" in caplog.text


def _scoped_categories(path: Path, monkeypatch: pytest.MonkeyPatch) -> object:
    monkeypatch.setattr(synapt_crewai, "_recall_save", lambda **kwargs: "Knowledge node ok")
    return _seed(
        path,
        MemoryRecord(content="a", scope="/a", categories=["in-a"], embedding=[1.0, 0.0]),
        MemoryRecord(content="ab", scope="/ab", categories=["in-ab"], embedding=[1.0, 0.0]),
        MemoryRecord(content="a/b", scope="/a/b", categories=["in-a-b"], embedding=[1.0, 0.0]),
    )


@pytest.mark.parametrize(
    ("scope", "count", "categories", "children"),
    [
        ("/a", 2, ["in-a", "in-a-b"], ["/a/b"]),
        ("/ab", 1, ["in-ab"], []),
        ("/a/b", 1, ["in-a-b"], []),
        ("/", 3, ["in-a", "in-a-b", "in-ab"], ["/a", "/ab"]),
    ],
)
def test_scope_info_skips_scope_that_only_shares_its_letters(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, scope: str, count: int, categories: list[str], children: list[str]) -> None:
    storage = _scoped_categories(tmp_path / "crewai.jsonl", monkeypatch)

    info = storage.get_scope_info(scope)
    assert info.record_count == count
    assert info.categories == categories
    assert storage.list_scopes(scope) == children


def _write_lines(path: Path, records: list[MemoryRecord], embeddings: list[list[float] | None]) -> None:
    # Straight into the storage file, as an older version or a long run left it; no save runs.
    lines = []
    for record, embedding in zip(records, embeddings):
        line = record.model_dump(mode="json")
        line.pop("embedding", None)
        if embedding is not None:
            line["embedding"] = embedding
        lines.append(json.dumps(line))
    path.write_text("\n".join(lines) + "\n")


def test_count_and_categories_go_past_one_page(tmp_path: Path) -> None:
    path = tmp_path / "crewai.jsonl"
    records = [MemoryRecord(content=f"r{i}", scope="/a", categories=["c"]) for i in range(201)]
    _write_lines(path, records, [[1.0, 0.0]] * 201)
    storage = synapt_crewai.SynaptStorage(path=path)

    assert storage.count() == 201
    assert storage.count("/a") == 201
    assert storage.list_categories() == {"c": 201}
    assert storage.list_categories("/a") == {"c": 201}
    assert len(storage.list_records()) == 200


def _in_categories(path: Path) -> object:
    return _seed(
        path,
        MemoryRecord(content="x", categories=["x"], embedding=[1.0, 0.0]),
        MemoryRecord(content="y", categories=["y", "z"], embedding=[1.0, 0.0]),
        MemoryRecord(content="z", categories=["z"], embedding=[1.0, 0.0]),
        MemoryRecord(content="none", embedding=[1.0, 0.0]),
    )


def test_delete_takes_a_record_with_any_of_the_categories(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(synapt_crewai, "_recall_save", lambda **kwargs: "Knowledge node ok")
    path = tmp_path / "crewai.jsonl"

    assert _in_categories(path).delete(categories=["x", "y"]) == 2
    assert _left(path) == ["none", "z"]


def test_search_finds_a_record_with_any_of_the_categories(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(synapt_crewai, "_recall_save", lambda **kwargs: "Knowledge node ok")

    results = _in_categories(tmp_path / "crewai.jsonl").search([1.0, 0.0], categories=["x", "y"])
    assert sorted(r.content for r, _ in results) == ["x", "y"]


def test_delete_by_category_and_age_needs_both(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(synapt_crewai, "_recall_save", lambda **kwargs: "Knowledge node ok")
    path = tmp_path / "crewai.jsonl"
    storage = _seed(
        path,
        MemoryRecord(content="old x", categories=["x"], created_at=OLD),
        MemoryRecord(content="new x", categories=["x"], created_at=NEW),
        MemoryRecord(content="old z", categories=["z"], created_at=OLD),
    )

    assert storage.delete(categories=["x", "y"], older_than=CUTOFF) == 1
    assert _left(path) == ["new x", "old z"]


def test_search_ranks_record_with_embedding_above_one_saved_without(tmp_path: Path) -> None:
    path = tmp_path / "crewai.jsonl"
    old = MemoryRecord(content="saved before", embedding=[0.0, 1.0])
    new = MemoryRecord(content="saved after", embedding=[0.0, 1.0])
    _write_lines(path, [old, new], [None, [0.0, 1.0]])

    results = synapt_crewai.SynaptStorage(path=path).search([0.0, 1.0])
    assert [r.content for r, _ in results] == ["saved after", "saved before"]
    assert results[0][1] > results[1][1]

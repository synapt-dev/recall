from __future__ import annotations

import json
import logging
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:
    from crewai.memory import Memory
    from crewai.memory.storage.backend import MemoryRecord, ScopeInfo
except ImportError as exc:  # pragma: no cover
    Memory = MemoryRecord = ScopeInfo = None
    _IMPORT_ERROR = exc
else:
    _IMPORT_ERROR = None


logger = logging.getLogger(__name__)


def _require_crewai() -> None:
    if _IMPORT_ERROR is not None:  # pragma: no cover
        raise ImportError("Install synapt[crewai] to use the CrewAI adapter") from _IMPORT_ERROR


def _storage_path(project_dir: str | Path | None, path: str | Path | None) -> Path:
    if path:
        return Path(path).resolve()
    from synapt.recall.core import project_data_dir

    root = project_data_dir(Path(project_dir) if project_dir else None) / "crewai-memory.jsonl"
    return root.resolve()


def _utc(moment: datetime) -> datetime:
    # CrewAI stamps created_at naive in UTC; read a naive time as UTC so aware and naive times compare.
    return moment if moment.tzinfo else moment.replace(tzinfo=timezone.utc)


def _older(created_at: datetime, cutoff: datetime) -> bool:
    return _utc(created_at) < _utc(cutoff)


def _scope(path: str | None) -> str | None:
    # Read a scope as CrewAI's normalize_scope_path stores it; "/" and empty mean every scope.
    parts = [part for part in (path or "").split("/") if part]
    return "/" + "/".join(parts) if parts else None


def _recall_save(**kwargs: Any) -> str:
    from synapt.recall.server import recall_save

    return recall_save(**kwargs)


class _RecallRefused(RuntimeError):
    """recall answered, and did not write; the text is recall's own reason."""


def _recall_write(**kwargs: Any) -> None:
    # recall_save answers its failures as text; anything but "Knowledge node ..." did not write.
    from synapt.recall.server import SAVE_FAILED, SAVE_RETRACTED_FILE_ONLY

    answer = _recall_save(**kwargs)
    if kwargs.get("retract") and answer == f"Error: node {kwargs.get('node_id')} not found.":
        # recall never held this node (or no longer does): it is gone, as a delete wants.
        return
    # A retract that reached recall's file and not its index: search can still show the fact.
    half = getattr(answer, "outcome", None) == SAVE_RETRACTED_FILE_ONLY
    if getattr(answer, "outcome", None) == SAVE_FAILED and not kwargs.get("retract"):
        # This answer ends in a library's error, which can quote a stored text; a save's reason goes to a log.
        answer = "the save failed inside recall."
    if half or not answer.startswith("Knowledge node "):
        done = "finish the delete of" if half else "save"
        raise _RecallRefused(f"recall did not {done} node {kwargs.get('node_id')}: {answer}")


def _recall_save_or_warn(record_id: str, **kwargs: Any) -> None:
    # The record is in the CrewAI file by now. An error here would lose what CrewAI writes next in the same batch.
    try:
        _recall_write(node_id=record_id, **kwargs)
        return
    except _RecallRefused as exc:
        reason = str(exc)
    except Exception as exc:
        reason = f"recall did not save node {record_id}: {type(exc).__name__}."
    logger.warning("%s The record is kept in the CrewAI file; recall's own search will not show this version.", reason)


class SynaptStorage:
    """CrewAI storage backend backed by local recall persistence."""

    def __init__(self, project_dir: str | Path | None = None, path: str | Path | None = None) -> None:
        _require_crewai()
        self.path = _storage_path(project_dir, path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def _load(self) -> list[MemoryRecord]:
        if not self.path.exists():
            return []
        return [MemoryRecord.model_validate(json.loads(line)) for line in self.path.read_text().splitlines() if line.strip()]

    def _write(self, records: list[MemoryRecord]) -> None:
        text = "\n".join(json.dumps({**r.model_dump(mode="json"), "embedding": r.embedding}) for r in records)
        self.path.write_text(f"{text}\n" if text else "")

    def _match(self, record: MemoryRecord, scope_prefix: str | None, categories: list[str] | None, metadata_filter: dict[str, Any] | None) -> bool:
        scope_prefix = _scope(scope_prefix)
        # The scope itself or one below it: "/a" takes "/a/b", never "/ab".
        if scope_prefix and record.scope != scope_prefix and not record.scope.startswith(scope_prefix + "/"):
            return False
        # CrewAI's own store takes a record with any of the categories given.
        if categories and not set(categories) & set(record.categories):
            return False
        if metadata_filter and any(record.metadata.get(k) != v for k, v in metadata_filter.items()):
            return False
        return True

    def _doomed(self, record: MemoryRecord, scope_prefix: str | None, categories: list[str] | None, record_ids: list[str] | None, older_than: datetime | None, metadata_filter: dict[str, Any] | None) -> bool:
        # Every condition given must hold; none given takes all (reset).
        if record_ids is not None and record.id not in record_ids:
            return False
        if older_than is not None and not _older(record.created_at, older_than):
            return False
        return self._match(record, scope_prefix, categories, metadata_filter)

    def _score(self, left: list[float] | None, right: list[float]) -> float:
        if not left:
            return 0.0
        dot = sum(a * b for a, b in zip(left, right))
        norm = math.sqrt(sum(a * a for a in left)) * math.sqrt(sum(b * b for b in right))
        return dot / norm if norm else 0.0

    def save(self, records: list[MemoryRecord]) -> None:
        from synapt.recall.knowledge import VALID_CATEGORIES

        saved = {r.id: r for r in self._load()}
        saved.update((r.id, r) for r in records)
        self._write(sorted(saved.values(), key=lambda r: _utc(r.created_at)))
        for record in records:
            # A CrewAI record's own categories are that framework's
            # vocabulary, not synapt's -- recall_save now refuses an
            # unrecognized category (a sibling fix) rather than silently
            # coercing it, so validate here and fall back exactly as the
            # coercion always did, rather than letting an unmatched
            # CrewAI category value fail the save outright.
            crewai_category = record.categories[0] if record.categories else None
            category = crewai_category if crewai_category in VALID_CATEGORIES else "workflow"
            _recall_save_or_warn(
                record.id,
                content=record.content,
                category=category,
                confidence=record.importance,
                tags=record.categories or None,
            )

    def search(self, query_embedding: list[float], scope_prefix: str | None = None, categories: list[str] | None = None, metadata_filter: dict[str, Any] | None = None, limit: int = 10, min_score: float = 0.0) -> list[tuple[MemoryRecord, float]]:
        matches = []
        for record in self._load():
            if not self._match(record, scope_prefix, categories, metadata_filter):
                continue
            score = self._score(record.embedding, query_embedding)
            if score >= min_score:
                matches.append((record, score))
        return sorted(matches, key=lambda item: item[1], reverse=True)[:limit]

    def delete(self, scope_prefix: str | None = None, categories: list[str] | None = None, record_ids: list[str] | None = None, older_than=None, metadata_filter: dict[str, Any] | None = None) -> int:
        # A condition given and empty matches nothing. In a search or a list, empty means no filter.
        if any(given is not None and not given for given in (categories, record_ids, metadata_filter)):
            return 0
        keep, removed = [], 0
        for record in self._load():
            if self._doomed(record, scope_prefix, categories, record_ids, older_than, metadata_filter):
                removed += 1
                _recall_write(node_id=record.id, retract=True)
            else:
                keep.append(record)
        self._write(keep)
        return removed

    def update(self, record: MemoryRecord) -> None:
        self.save([record])

    def get_record(self, record_id: str) -> MemoryRecord | None:
        return next((r for r in self._load() if r.id == record_id), None)

    def list_records(self, scope_prefix: str | None = None, limit: int = 200, offset: int = 0) -> list[MemoryRecord]:
        records = [r for r in self._load() if self._match(r, scope_prefix, None, None)]
        records.sort(key=lambda r: _utc(r.created_at), reverse=True)
        return records[offset : offset + limit]

    def get_scope_info(self, scope: str) -> ScopeInfo:
        records = [r for r in self._load() if self._match(r, scope, None, None)]
        depth = 0 if scope == "/" else len([part for part in scope.strip("/").split("/") if part])
        child_scopes = sorted(
            {
                "/" + "/".join(parts[: depth + 1])
                for r in records
                for parts in [[part for part in r.scope.strip("/").split("/") if part]]
                if len(parts) > depth
            }
        )
        return ScopeInfo(path=scope, record_count=len(records), categories=sorted({c for r in records for c in r.categories}), oldest_record=min((r.created_at for r in records), key=_utc, default=None), newest_record=max((r.created_at for r in records), key=_utc, default=None), child_scopes=child_scopes)

    def list_scopes(self, parent: str = "/") -> list[str]:
        return self.get_scope_info(parent).child_scopes

    def _in_scope(self, scope_prefix: str | None) -> list[MemoryRecord]:
        # Every matching record, not one page of list_records.
        return [r for r in self._load() if self._match(r, scope_prefix, None, None)]

    def list_categories(self, scope_prefix: str | None = None) -> dict[str, int]:
        counts: dict[str, int] = {}
        for record in self._in_scope(scope_prefix):
            for category in record.categories:
                counts[category] = counts.get(category, 0) + 1
        return counts

    def count(self, scope_prefix: str | None = None) -> int:
        return len(self._in_scope(scope_prefix))

    def reset(self, scope_prefix: str | None = None) -> None:
        self.delete(scope_prefix=scope_prefix)

    async def asave(self, records: list[MemoryRecord]) -> None:
        self.save(records)

    async def asearch(self, query_embedding: list[float], scope_prefix: str | None = None, categories: list[str] | None = None, metadata_filter: dict[str, Any] | None = None, limit: int = 10, min_score: float = 0.0) -> list[tuple[MemoryRecord, float]]:
        return self.search(query_embedding, scope_prefix, categories, metadata_filter, limit, min_score)

    async def adelete(self, scope_prefix: str | None = None, categories: list[str] | None = None, record_ids: list[str] | None = None, older_than=None, metadata_filter: dict[str, Any] | None = None) -> int:
        return self.delete(scope_prefix, categories, record_ids, older_than, metadata_filter)


def SynaptMemory(*, project_dir: str | Path | None = None, path: str | Path | None = None, **kwargs: Any) -> Memory:
    """Build a CrewAI Memory instance backed by synapt."""
    _require_crewai()
    return Memory(storage=SynaptStorage(project_dir=project_dir, path=path), **kwargs)

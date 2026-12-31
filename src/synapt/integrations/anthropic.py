"""Anthropic Memory Tool backend powered by synapt recall.

Provides SynaptMemoryTool, a drop-in replacement for Anthropic's
BetaAbstractMemoryTool that routes all memory operations through recall's
hybrid search and knowledge persistence.

Usage:
    from anthropic import Anthropic
    from synapt.integrations.anthropic import SynaptMemoryTool

    client = Anthropic()
    memory = SynaptMemoryTool()

    response = client.beta.messages.run_tools(
        model="claude-sonnet-4-6",
        messages=[{"role": "user", "content": "Remember that deployments use blue-green strategy"}],
        tools=[memory],
    ).until_done()

    # Async variant
    from synapt.integrations.anthropic import SynaptAsyncMemoryTool

    async_memory = SynaptAsyncMemoryTool()
    response = await client.beta.messages.run_tools(
        model="claude-sonnet-4-6",
        messages=[...],
        tools=[async_memory],
    ).until_done()
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import threading
import uuid
from pathlib import PurePosixPath
from typing import Any

from synapt._models._utils import error_reason

try:
    from anthropic.lib.tools import (
        BetaAbstractMemoryTool,
        BetaAsyncAbstractMemoryTool,
        BetaFunctionToolResultType,
    )
    from anthropic.types.beta import (
        BetaCacheControlEphemeralParam,
        BetaMemoryTool20250818CreateCommand,
        BetaMemoryTool20250818DeleteCommand,
        BetaMemoryTool20250818InsertCommand,
        BetaMemoryTool20250818RenameCommand,
        BetaMemoryTool20250818StrReplaceCommand,
        BetaMemoryTool20250818ViewCommand,
    )
except ImportError as exc:
    BetaAbstractMemoryTool = None  # type: ignore[assignment,misc]
    BetaAsyncAbstractMemoryTool = None  # type: ignore[assignment,misc]
    _IMPORT_ERROR = exc
else:
    _IMPORT_ERROR = None

log = logging.getLogger("synapt.integrations.anthropic")

_VIRTUAL_ROOT = "/memories"
_VIRTUAL_DIRS = ("knowledge", "sessions", "notes")
_MAX_LISTED = 200  # records a new session lists
_LISTED_STATUSES = ("active", "contested")  # the states a new session lists
_OWN_TAG = "anthropic-memory"


def _require_anthropic() -> None:
    if _IMPORT_ERROR is not None:
        raise ImportError(
            "Install anthropic>=0.77.0 to use the Anthropic memory backend"
        ) from _IMPORT_ERROR


class _PathTraversalError(Exception):
    """Raised when a path escapes the virtual root."""

    def __init__(self, path: str) -> None:
        self.path = path
        super().__init__(f"Error: path traversal detected in '{path}'")


def _normalize_path(path: str) -> str:
    p = PurePosixPath(path)
    if not p.is_absolute():
        p = PurePosixPath(_VIRTUAL_ROOT) / p
    parts: list[str] = []
    for part in p.parts:
        if part == "/":
            continue
        if part == "..":
            if parts:
                parts.pop()
            continue
        parts.append(part)
    result = "/" + "/".join(parts) if parts else "/"
    if not result.startswith(_VIRTUAL_ROOT):
        raise _PathTraversalError(path)
    return result


def _path_to_node_id(path: str) -> str:
    return hashlib.sha1(path.encode("utf-8")).hexdigest()[:12]


def _node_tags(node: dict) -> list:
    tags = node.get("tags") or []
    if isinstance(tags, str):
        try:
            tags = json.loads(tags)
        except ValueError:
            return []
    return tags if isinstance(tags, list) else []


def _refusal(result: Any) -> str | None:
    """The store's reason when a write did not happen, else None.

    recall_save answers in text rather than raising: every success begins
    "Knowledge node ", and any other answer ("Error: ...", "Knowledge save
    failed: ...") is the reason.
    """
    if isinstance(result, str) and result.startswith("Knowledge node "):
        return None
    text = str(result)
    return text[len("Error:"):].strip() if text.startswith("Error:") else text


def _store(call: Any, *args: Any) -> str | None:
    try:
        return _refusal(call(*args))
    except Exception as e:
        return str(e) or type(e).__name__


def _numbered_lines(text: str, start: int = 1) -> str:
    lines = text.split("\n")
    width = len(str(start + len(lines) - 1))
    return "\n".join(
        f"{i:>{width}}\t{line}" for i, line in enumerate(lines, start=start)
    )


class _FileCache:
    """Thread-safe in-memory cache for virtual memory files."""

    def __init__(self) -> None:
        self._files: dict[str, str] = {}
        # path -> id of the recall record that holds it; an edit or delete
        # must reach that record, whatever name it is listed under.
        self._ids: dict[str, Any] = {}
        self._lock = threading.Lock()

    def get(self, path: str) -> str | None:
        with self._lock:
            return self._files.get(path)

    def get_id(self, path: str) -> Any:
        with self._lock:
            return self._ids.get(path)

    def set(self, path: str, content: str, node_id: Any = None) -> None:
        with self._lock:
            self._files[path] = content
            if node_id is not None:
                self._ids[path] = node_id

    def delete(self, path: str) -> bool:
        with self._lock:
            self._ids.pop(path, None)
            return self._files.pop(path, None) is not None

    def rename(self, old_path: str, new_path: str) -> bool:
        with self._lock:
            content = self._files.pop(old_path, None)
            if content is None:
                return False
            self._files[new_path] = content
            node_id = self._ids.pop(old_path, None)
            if node_id is not None:
                self._ids[new_path] = node_id
            return True

    def list_dir(self, dir_path: str) -> list[str]:
        with self._lock:
            prefix = dir_path.rstrip("/") + "/"
            children: set[str] = set()
            for p in self._files:
                if p.startswith(prefix):
                    remainder = p[len(prefix):]
                    child = remainder.split("/")[0]
                    children.add(child)
            return sorted(children)

    def list_all(self) -> list[str]:
        with self._lock:
            return sorted(self._files.keys())

    def clear(self) -> None:
        with self._lock:
            self._files.clear()
            self._ids.clear()


class _RecallBridge:
    """Bridges virtual file operations to recall's knowledge store."""

    def __init__(self, *, project_root: "Path | None" = None) -> None:
        self._project_root = project_root

    def _open_db(self) -> Any:
        from pathlib import Path

        from synapt.recall.core import project_index_dir
        from synapt.recall.sharding import live_store_path
        from synapt.recall.storage import RecallDB

        # The store recall_save writes to: with no project_root, None lets
        # project_index_dir follow SYNAPT_RECALL_ROOT and the project's own
        # root, not the current folder.
        project = self._project_root.resolve() if self._project_root else None
        db_path = live_store_path(project_index_dir(project))
        if not db_path.exists():
            return None
        return RecallDB(db_path)

    def _all_nodes(self) -> list[dict]:
        db = self._open_db()
        if db is None:
            return []
        try:
            return db.load_knowledge_nodes()
        finally:
            db.close()

    def new_node_id(self, path: str) -> str:
        """The path hash, unless a record of any state already has it."""
        node_id = _path_to_node_id(path)
        db = self._open_db()
        if db is None:
            return node_id
        try:
            if db.get_knowledge_node(node_id) is None:
                return node_id
        finally:
            db.close()
        return _path_to_node_id(f"{path}\0{uuid.uuid4().hex}")

    def live_ids(self) -> tuple[list[str], int]:
        """Ids of this tool's live records in the store, and the count of others."""
        own: list[str] = []
        others = 0
        for node in self._all_nodes():
            if node.get("status") == "retracted":
                continue
            if _OWN_TAG in _node_tags(node):
                own.append(node.get("id", ""))
            else:
                others += 1
        return own, others

    def update(self, node_id: str, content: str) -> str:
        from synapt.recall.server import recall_save

        # Text and id only: recall_save keeps the record's own category,
        # confidence and tags when they are left out.
        return recall_save(content=content, node_id=node_id)

    def save(self, path: str, content: str, node_id: str | None = None) -> str:
        from synapt.recall.knowledge import VALID_CATEGORIES
        from synapt.recall.server import recall_save

        virtual_dir = "memory"
        parts = PurePosixPath(path).parts
        if len(parts) >= 3 and parts[1] == "memories":
            virtual_dir = parts[2]
        # The virtual directory ("memory", "notes", "sessions", ...) is this
        # bridge's own concept, not synapt's category taxonomy -- neither the
        # default nor any real subdirectory name is in VALID_CATEGORIES.
        # recall_save now refuses an unrecognized category (a sibling fix)
        # rather than silently coercing it, so validate here and fall back
        # exactly as the coercion always did: to "workflow", unconditionally,
        # for any virtual_dir outside the enum. This changes nothing observable
        # -- load_knowledge_files() below already reads the stored category
        # back and defaults every node whose category isn't itself one of
        # _VIRTUAL_DIRS to "knowledge" regardless of the original
        # subdirectory, which "workflow" already was and remains.
        category = virtual_dir if virtual_dir in VALID_CATEGORIES else "workflow"

        return recall_save(
            content=content,
            category=category,
            confidence=0.85,
            tags=[_OWN_TAG, PurePosixPath(path).name],
            node_id=node_id or _path_to_node_id(path),
        )

    def retract(self, node_id: str) -> str:
        from synapt.recall.server import recall_save

        return recall_save(
            node_id=node_id,
            retract=True,
        )

    def search(self, query: str, max_chunks: int = 3) -> str:
        from synapt.recall.server import recall_search

        return recall_search(
            query=query,
            max_chunks=max_chunks,
            max_tokens=800,
        )

    def load_knowledge_files(self, cache: _FileCache) -> None:
        """Seed the cache with existing recall knowledge nodes."""
        try:
            db = self._open_db()
            if db is None:
                return
            try:
                # load_knowledge_nodes has no limit= parameter -- slice after,
                # not before (the method existed as list_knowledge_nodes(limit=200),
                # which RecallDB has never defined; silently swallowed by the
                # except below, so this seeded nothing on any store, ever).
                # Only facts that stand are listed: a forgotten, replaced or
                # retracted one is not, nor a status this code does not know.
                # A contested fact is in question; nobody has put it down.
                # They go first: cut before that, a store with 200 cleared
                # files in it lists no new one.
                live = [n for n in db.load_knowledge_nodes() if n.get("status", "active") in _LISTED_STATUSES]
                # The last written first, so a file just created is always listed.
                live.sort(key=lambda n: n.get("updated_at") or "", reverse=True)
                for node in live[:_MAX_LISTED]:
                    content = node.get("content", "")
                    node_id = node.get("id", "")
                    category = node.get("category", "knowledge")
                    if category not in _VIRTUAL_DIRS:
                        category = "knowledge"
                    slug = re.sub(r"[^a-z0-9]+", "-", content[:60].lower()).strip("-")
                    filename = f"{slug}-{node_id[:6]}.md"
                    path = f"{_VIRTUAL_ROOT}/{category}/{filename}"
                    cache.set(path, content, node_id)
            finally:
                db.close()
        except Exception as e:
            log.debug("Could not seed knowledge files: %s", error_reason(e, ": "))


class _MemoryToolCore:
    """Shared implementation for sync and async memory tools."""

    def __init__(self, *, project_root: "Path | None" = None) -> None:
        self._cache = _FileCache()
        self._bridge = _RecallBridge(project_root=project_root)
        self._project_root = project_root
        self._initialized = False

    def _ensure_initialized(self) -> None:
        if not self._initialized:
            self._bridge.load_knowledge_files(self._cache)
            self._initialized = True

    def do_view(self, command: Any) -> str:
        self._ensure_initialized()
        path = _normalize_path(command.path)

        if path == _VIRTUAL_ROOT or path == _VIRTUAL_ROOT + "/":
            entries = list(_VIRTUAL_DIRS)
            cached_top = set()
            all_files = self._cache.list_all()
            for p in all_files:
                rel = p[len(_VIRTUAL_ROOT) + 1:] if p.startswith(_VIRTUAL_ROOT + "/") else p
                top = rel.split("/")[0]
                cached_top.add(top)
            entries = sorted(set(entries) | cached_top)
            dir_listing = "\n".join(f"  {e}/" for e in entries)
            file_listing = "\n".join(f"  {f}" for f in all_files)
            return f"Here's the content of {path}\n{dir_listing}\n{file_listing}\n"

        content = self._cache.get(path)
        if content is None:
            children = self._cache.list_dir(path)
            if children:
                listing = "\n".join(f"  {c}" for c in children)
                return f"Here's the content of {path}\n{listing}\n"

            if path.rstrip("/").split("/")[-1] in _VIRTUAL_DIRS:
                return f"Here's the content of {path}\n  (empty directory)\n"

            raise Exception(f"path '{path}' does not exist. Use `view` on '{_VIRTUAL_ROOT}' to see available files.")

        view_range = getattr(command, "view_range", None)
        lines = content.split("\n")

        if view_range and len(view_range) == 2:
            start, end = view_range
            start = max(1, start)
            if end == -1:
                end = len(lines)
            end = min(len(lines), end)
            selected = lines[start - 1:end]
            numbered = _numbered_lines("\n".join(selected), start=start)
        else:
            numbered = _numbered_lines(content)

        return f"Here's the content of {path}\n{numbered}\n"

    def do_create(self, command: Any) -> str:
        self._ensure_initialized()
        path = _normalize_path(command.path)

        if self._cache.get(path) is not None:
            raise Exception(f"file '{path}' already exists. Use `str_replace` to edit or `delete` first.")

        try:
            node_id = self._bridge.new_node_id(path)
        except Exception as e:
            raise Exception(f"{path} was not saved: {e}") from e
        reason = _store(self._bridge.save, path, command.file_text, node_id)
        if reason is not None:
            raise Exception(f"{path} was not saved: {reason}")
        self._cache.set(path, command.file_text, node_id)

        return f"File created successfully at: {path}"

    def _write(self, path: str, old: str, new: str) -> None:
        """Send an edit to the path's own record; on refusal keep the old text."""
        self._cache.set(path, new)
        reason = _store(self._bridge.update, self._cache.get_id(path), new)
        if reason is not None:
            self._cache.set(path, old)
            raise Exception(f"{path} was not saved: {reason}")

    def do_str_replace(self, command: Any) -> str:
        self._ensure_initialized()
        path = _normalize_path(command.path)
        content = self._cache.get(path)

        if content is None:
            raise Exception(f"file '{path}' does not exist.")

        occurrences = content.count(command.old_str)
        if occurrences == 0:
            raise Exception(f"`old_str` not found in {path}. No changes made.")
        if occurrences > 1:
            raise Exception(f"`old_str` found {occurrences} times in {path}. Please provide a more unique string.")

        new_content = content.replace(command.old_str, command.new_str, 1)
        self._write(path, content, new_content)

        replace_start = new_content.find(command.new_str)
        all_lines = new_content.split("\n")
        char_count = 0
        snippet_start = 1
        for i, line in enumerate(all_lines):
            if char_count + len(line) >= replace_start:
                snippet_start = i + 1
                break
            char_count += len(line) + 1

        ctx = 3
        s = max(1, snippet_start - ctx)
        e = min(len(all_lines), snippet_start + ctx + 1)
        snippet = _numbered_lines("\n".join(all_lines[s - 1:e]), start=s)

        return f"The memory file has been edited.\n{snippet}\n"

    def do_insert(self, command: Any) -> str:
        self._ensure_initialized()
        path = _normalize_path(command.path)
        content = self._cache.get(path)

        if content is None:
            raise Exception(f"file '{path}' does not exist.")

        lines = content.split("\n")
        insert_line = command.insert_line

        if insert_line < 0 or insert_line > len(lines):
            raise Exception(f"insert_line {insert_line} is out of range [0, {len(lines)}].")

        text = command.insert_text
        if text.endswith("\n"):
            text = text[:-1]
        new_lines = text.split("\n")
        lines[insert_line:insert_line] = new_lines
        new_content = "\n".join(lines)
        self._write(path, content, new_content)

        return f"The file {path} has been edited."

    def do_delete(self, command: Any) -> str:
        self._ensure_initialized()
        path = _normalize_path(command.path)

        prefix = path.rstrip("/") + "/"
        inside = [p for p in self._cache.list_all() if p.startswith(prefix)]
        if inside:
            # Only this tool's own records are withdrawn; a fact saved
            # another way stays, though it is listed here.
            removed = kept = 0
            reasons: list[str] = []
            try:
                own_ids = set(self._bridge.live_ids()[0])
            except Exception as e:
                own_ids = set()
                reasons.append(str(e))
            for child_path in inside:
                node_id = self._cache.get_id(child_path)
                if node_id not in own_ids:
                    kept += 1
                    continue
                reason = _store(self._bridge.retract, node_id)
                if reason is not None:
                    kept += 1
                    reasons.append(reason)
                    continue
                self._cache.delete(child_path)
                removed += 1
            said = f"Directory '{path}': {removed} file(s) deleted, {kept} kept"
            if reasons:
                return f"{said}; some were not deleted: {reasons[0]}"
            return f"{said} (saved another way, not by this tool)."

        content = self._cache.get(path)
        if content is None:
            raise Exception(f"path '{path}' does not exist.")
        reason = _store(self._bridge.retract, self._cache.get_id(path))
        if reason is not None:
            raise Exception(f"{path} was not deleted: {reason}")
        self._cache.delete(path)

        return f"Successfully deleted {path}"

    def do_rename(self, command: Any) -> str:
        self._ensure_initialized()
        old_path = _normalize_path(command.old_path)
        new_path = _normalize_path(command.new_path)

        if self._cache.get(new_path) is not None:
            raise Exception(f"destination '{new_path}' already exists.")

        # The record keeps its id under the new name; nothing is written.
        if not self._cache.rename(old_path, new_path):
            raise Exception(f"source '{old_path}' does not exist.")

        return f"Successfully renamed {old_path} to {new_path}"

    def do_clear_all(self) -> str:
        # Every live record this tool wrote, found in the store and not only
        # among the listed ones; facts saved another way are kept.
        try:
            own, kept = self._bridge.live_ids()
        except Exception as e:
            raise Exception(f"Memory was not cleared: {e}") from e
        removed = 0
        reasons: list[str] = []
        for node_id in own:
            reason = _store(self._bridge.retract, node_id)
            if reason is None:
                removed += 1
            else:
                reasons.append(reason)
        self._cache.clear()
        self._initialized = False
        if reasons:
            return (
                f"Memory not fully cleared: {removed} note(s) removed, "
                f"{len(reasons)} not removed ({reasons[0]}), {kept} other fact(s) kept."
            )
        return f"All memory cleared: {removed} note(s) removed, {kept} other fact(s) kept."


if BetaAbstractMemoryTool is not None:

    class SynaptMemoryTool(BetaAbstractMemoryTool):
        """Anthropic Memory Tool backed by synapt recall.

        Drop-in replacement for BetaAbstractMemoryTool. Routes all file
        operations through a virtual filesystem facade backed by recall's
        hybrid search and knowledge persistence.

        Args:
            cache_control: Optional Anthropic cache control parameter.
            project_root: Optional project root for recall discovery (test isolation).
        """

        def __init__(
            self,
            *,
            cache_control: BetaCacheControlEphemeralParam | None = None,
            project_root: "Path | None" = None,
        ) -> None:
            _require_anthropic()
            super().__init__(cache_control=cache_control)
            self._core = _MemoryToolCore(project_root=project_root)

        def _schedule_enrichment(self, path: str, content: str) -> None:
            pass

        def view(self, command: BetaMemoryTool20250818ViewCommand) -> BetaFunctionToolResultType:
            return self._core.do_view(command)

        def create(self, command: BetaMemoryTool20250818CreateCommand) -> BetaFunctionToolResultType:
            result = self._core.do_create(command)
            path = _normalize_path(command.path)
            self._schedule_enrichment(path, command.file_text)
            return result

        def str_replace(self, command: BetaMemoryTool20250818StrReplaceCommand) -> BetaFunctionToolResultType:
            result = self._core.do_str_replace(command)
            path = _normalize_path(command.path)
            content = self._core._cache.get(path)
            if content is not None:
                self._schedule_enrichment(path, content)
            return result

        def insert(self, command: BetaMemoryTool20250818InsertCommand) -> BetaFunctionToolResultType:
            result = self._core.do_insert(command)
            path = _normalize_path(command.path)
            content = self._core._cache.get(path)
            if content is not None:
                self._schedule_enrichment(path, content)
            return result

        def delete(self, command: BetaMemoryTool20250818DeleteCommand) -> BetaFunctionToolResultType:
            return self._core.do_delete(command)

        def rename(self, command: BetaMemoryTool20250818RenameCommand) -> BetaFunctionToolResultType:
            return self._core.do_rename(command)

        def clear_all_memory(self) -> BetaFunctionToolResultType:
            return self._core.do_clear_all()

        def get_context(self, query: str, *, max_chunks: int = 3) -> str:
            """Search recall for context related to a query.

            Use this outside the memory tool loop to retrieve relevant
            recall context without polluting view() responses.
            """
            try:
                result = self._core._bridge.search(query, max_chunks=max_chunks)
                if result and "No results" not in result:
                    return result
                return ""
            except Exception:
                return ""


if BetaAsyncAbstractMemoryTool is not None:

    class SynaptAsyncMemoryTool(BetaAsyncAbstractMemoryTool):
        """Async variant of SynaptMemoryTool.

        Same behavior as SynaptMemoryTool but implements the async interface
        for use with AsyncAnthropic clients.
        """

        def __init__(
            self,
            *,
            cache_control: BetaCacheControlEphemeralParam | None = None,
            project_root: "Path | None" = None,
        ) -> None:
            _require_anthropic()
            super().__init__(cache_control=cache_control)
            self._core = _MemoryToolCore(project_root=project_root)

        def _schedule_enrichment(self, path: str, content: str) -> None:
            pass

        async def view(self, command: BetaMemoryTool20250818ViewCommand) -> BetaFunctionToolResultType:
            return self._core.do_view(command)

        async def create(self, command: BetaMemoryTool20250818CreateCommand) -> BetaFunctionToolResultType:
            result = self._core.do_create(command)
            path = _normalize_path(command.path)
            self._schedule_enrichment(path, command.file_text)
            return result

        async def str_replace(self, command: BetaMemoryTool20250818StrReplaceCommand) -> BetaFunctionToolResultType:
            result = self._core.do_str_replace(command)
            path = _normalize_path(command.path)
            content = self._core._cache.get(path)
            if content is not None:
                self._schedule_enrichment(path, content)
            return result

        async def insert(self, command: BetaMemoryTool20250818InsertCommand) -> BetaFunctionToolResultType:
            result = self._core.do_insert(command)
            path = _normalize_path(command.path)
            content = self._core._cache.get(path)
            if content is not None:
                self._schedule_enrichment(path, content)
            return result

        async def delete(self, command: BetaMemoryTool20250818DeleteCommand) -> BetaFunctionToolResultType:
            return self._core.do_delete(command)

        async def rename(self, command: BetaMemoryTool20250818RenameCommand) -> BetaFunctionToolResultType:
            return self._core.do_rename(command)

        async def clear_all_memory(self) -> BetaFunctionToolResultType:
            return self._core.do_clear_all()

        def get_context(self, query: str, *, max_chunks: int = 3) -> str:
            """Search recall for context related to a query."""
            try:
                result = self._core._bridge.search(query, max_chunks=max_chunks)
                if result and "No results" not in result:
                    return result
                return ""
            except Exception:
                return ""

else:

    class SynaptMemoryTool:  # type: ignore[no-redef]
        """Stub when anthropic SDK is not installed."""

        def __init__(self, **kwargs: Any) -> None:
            _require_anthropic()

    class SynaptAsyncMemoryTool:  # type: ignore[no-redef]
        """Stub when anthropic SDK is not installed."""

        def __init__(self, **kwargs: Any) -> None:
            _require_anthropic()

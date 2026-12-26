"""Knowledge nodes — durable facts distilled from multiple sessions.

Storage: .synapt/recall/knowledge.jsonl (append-only, one JSON entry per node).
Each node represents a fact, pattern, or decision confirmed across sessions.
Nodes are also indexed in SQLite for FTS5 search.
"""

from __future__ import annotations

import io
import json
import logging
import math
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path

from synapt.recall.core import project_data_dir
from synapt.recall._llm_util import truncate_at_word as _tw

logger = logging.getLogger(__name__)


VALID_CATEGORIES = frozenset({
    "workflow", "architecture", "infrastructure", "debugging",
    "convention", "tooling", "lesson-learned", "decision",
    "preference", "fact", "collection",
})

VALID_STATUSES = frozenset({"active", "stale", "contradicted", "contested"})


def _knowledge_path(project_dir: Path | None = None) -> Path:
    """Return path to knowledge.jsonl in the project's .synapt/recall/ dir."""
    return project_data_dir(project_dir) / "knowledge.jsonl"


def _new_id(content: str = "") -> str:
    """Generate a short ID for a knowledge node.

    When *content* is provided, returns a stable content-hash so that
    identical content always produces the same ID (preventing duplicates
    at the DB level, where a node is written by its id).  Falls back to a random UUID
    when no content is given.
    """
    if content:
        import hashlib
        return hashlib.sha1(content.encode("utf-8")).hexdigest()[:12]
    return uuid.uuid4().hex[:12]


KNOWLEDGE_CONTENT_MAX_CHARS = 4000


def check_content_length(content: str) -> None:
    """Raise ValueError when content is over the stored-node limit."""
    if len(content) > KNOWLEDGE_CONTENT_MAX_CHARS:
        raise ValueError(
            f"knowledge content is {len(content)} chars; the limit is "
            f"{KNOWLEDGE_CONTENT_MAX_CHARS}. Nothing was saved. Split the fact "
            "into smaller nodes."
        )


def _id_basis(content: str) -> str:
    """The auto id of a created node.

    It hashes the word-cut first 300 characters, exactly as before content
    was stored whole, so existing ids stay stable. A plain ``content[:300]``
    would move every id whose word cut lands before character 300.
    """
    return _new_id(_tw(content, 300))


@dataclass
class KnowledgeNode:
    """A durable fact distilled from multiple sessions."""

    id: str
    content: str                         # The fact (max ~300 chars)
    category: str                        # One of VALID_CATEGORIES
    confidence: float                    # 0.0-1.0
    source_sessions: list[str] = field(default_factory=list)
    source_turns: list[str] = field(default_factory=list)  # "session_id:turn_num"
    source_offsets: list[dict] = field(default_factory=list)  # [{"s": sid, "t": turn, "b": begin, "e": end}]
    created_at: str = ""                 # ISO 8601
    updated_at: str = ""                 # ISO 8601
    status: str = "active"               # active | stale | contradicted
    superseded_by: str = ""              # ID of newer contradicting node
    contradiction_note: str = ""         # Why contradicted
    tags: list[str] = field(default_factory=list)
    valid_from: str | None = None        # ISO 8601: when this became true
    valid_until: str | None = None       # ISO 8601: when this stopped being true
    version: int = 1                     # Increments on supersession — the LINEAGE position
    # Separate from `version`, which is the lineage position: the successor gets
    # old+1 and `knowledge_lineage` orders by it, so the predecessor of a
    # supersession shares a number with its successor. `revision` answers the
    # other question — which record for THIS id is newest — and is what dedup
    # orders by. A clock must not decide that; see `_dedup_nodes`.
    revision: int = 0                    # Increments on every appended transition
    lineage_id: str = ""                 # Shared ID across versions of same fact
    # Fix B (internal design spec, section 3):
    # the node's TRUE source chronology, distinct from created_at/updated_at (consolidation
    # run-time, not event-time). None on any node persisted before this field existed, or any
    # node from a path that doesn't thread source_unit_id (legacy, collection pass) -- callers
    # must treat None as "chronology unknown," never fall back to created_at as a proxy.
    source_unit_id: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> KnowledgeNode:
        """The node in *d*. A field that is null reads as a field that is missing: other programs write "nothing" so."""
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__ and v is not None})

    @classmethod
    def create(
        cls,
        content: str,
        category: str,
        source_sessions: list[str] | None = None,
        confidence: float = 0.5,
        tags: list[str] | None = None,
        source_turns: list[str] | None = None,
        node_id: str | None = None,
        source_unit_id: str | None = None,
    ) -> KnowledgeNode:
        """Create a new knowledge node with auto-generated ID and timestamps.

        The content is stored whole. Content over
        ``KNOWLEDGE_CONTENT_MAX_CHARS`` raises ``ValueError`` and nothing is
        created, so a long fact is refused loudly instead of cut silently.
        """
        check_content_length(content)
        now = datetime.now(timezone.utc).isoformat()
        return cls(
            id=node_id or _id_basis(content),
            content=content,
            category=category if category in VALID_CATEGORIES else "workflow",
            confidence=max(0.0, min(1.0, confidence)),
            source_sessions=source_sessions or [],
            source_turns=source_turns or [],
            created_at=now,
            updated_at=now,
            tags=tags or [],
            source_unit_id=source_unit_id,
        )


def compute_confidence(source_count: int, age_days: float = 0.0) -> float:
    """Compute confidence score based on corroboration count and age.

    Base confidence increases with number of corroborating sessions,
    then decays with a 90-day half-life (much slower than search recency).

    1 session  -> 0.45
    2 sessions -> 0.60
    3 sessions -> 0.75
    5+ sessions -> 0.90 cap
    """
    base = min(0.9, 0.3 + 0.15 * max(1, source_count))
    if age_days <= 0:
        return base
    decay = math.exp(-math.log(2) / 90.0 * age_days)
    return base * decay


def _max_revision_for_id(node_id: str, path: Path) -> int | None:
    """The highest ``revision`` the file already carries for one id, or None.

    Read from the FILE and never from SQLite: the knowledge table has no
    revision column, so a value taken from the DB would always read as 0 and the
    bump would silently do nothing.
    """
    if not path.exists():
        return None
    best: int | None = None
    needle = node_id.encode("utf-8", "surrogatepass")
    # Bytes, so a line that is no UTF-8 is passed over like any other line that cannot be read, and stops no save.
    with open(path, "rb") as fh:
        for line in fh:
            line = line.strip()
            # cheap pre-filter before parsing: most lines are other ids
            if not line or needle not in line:
                continue
            try:
                record = json.loads(line.decode("utf-8-sig"))
            except (ValueError, RecursionError):
                continue
            if not isinstance(record, dict) or record.get("id") != node_id:
                continue
            revision = record.get("revision", 0)
            revision = revision if isinstance(revision, int) else 0
            best = revision if best is None else max(best, revision)
    return best


def _next_revision(prior: int | None) -> int:
    """The revision a new record for an id takes, given the file's current max.

    One authority for the numbering, so ``append_node`` and the batch pass
    cannot drift apart: a first record is 0, every later one is prior + 1.
    """
    return 0 if prior is None else prior + 1


def append_node(node: KnowledgeNode, path: Path | None = None) -> Path:
    """Append a knowledge node to the JSONL file, stamping its ``revision``.

    THE REVISION IS STAMPED BY THE APPENDER, not by the callers, because a
    caller's bump is a bump this function cannot see. Every path that appends
    stamps, and all of them take the number from ``_next_revision`` so the
    arithmetic has one authority even though there are two appliers:
    ``append_node`` (``save_knowledge_node``'s create and restore paths, the
    supersession fallback, and ``update_node``, which has read the file already)
    and ``batch_update_nodes``, which writes its records inline under a single
    lock and stamps from the deduped target it is already holding. Putting the
    bump in the update paths alone left ``recall_save(restore_retracted=True)``
    appending at revision 0, which loses the dedup to the retract's revision 1:
    the tool said "re-activated" while the file's current record stayed
    retracted, and the next sync buried it again.

    It is computed from the highest revision already on disk for this id, so the
    number is monotone per id no matter which path writes. A new id gets 0.

    Cost, named rather than hidden: this reads the file to find the id's current
    maximum, so an append is now a scan (measured at 10 ms against 0.1 ms per
    append at 20k records). ``update_node`` already read the file before
    appending; the create and restore paths did not. If that ever matters, a
    cached per-id maximum is the follow-on, not a smaller guarantee.

    Uses exclusive file locking (same pattern as journal.py). Two writers can
    still read the same maximum and append the same revision — they then tie, and
    ``_dedup_nodes`` resolves ties by file position, which is the later write.
    """
    path = path or _knowledge_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    prior = _max_revision_for_id(node.id, path)
    record = node.to_dict()
    record["revision"] = _next_revision(prior)
    _scrub_record(record)
    from synapt.recall._filelock import write_line
    from synapt.recall.journal import _open_locked
    with _open_locked(path, "a+") as f:  # a save that waited for a rewrite writes to the new file
        write_line(f, json.dumps(record))
    return path


def _scrub_record(record: dict) -> None:
    """Clean the two free texts of a record, whoever wrote it. Ids and tags are left as they are."""
    from synapt.recall.scrub import scrub_text

    for name in ("content", "contradiction_note"):
        if record.get(name):
            record[name] = scrub_text(record[name])


def save_knowledge_node(
    node: KnowledgeNode,
    knowledge_path: Path,
    index_dir: Path,
) -> Path:
    """Write a node to both halves of the store: append to the durable JSONL
    record at knowledge_path, then upsert into the queryable SQLite index at
    index_dir.

    recall#1122: recall_save (server.py) and SynaptMemoryService._save_to_recall
    (google_adk.py) each independently reimplemented this same pair of writes
    because recall_save's own project scope is hard-coded to None (ambient
    resolution) with no override, so the ADK integration (which needs a
    non-ambient, per-instance scope for test/sandbox isolation) couldn't call
    it directly and had to duplicate its body instead. That duplication is
    exactly the risk this helper closes: the two write calls drifting apart
    the next time either one changes.

    Takes ALREADY-RESOLVED paths rather than a project_root to resolve itself:
    each caller keeps doing its own project_data_dir(...)/project_index_dir(...)
    resolution (recall_save's via server.py's own imports, the ADK integration's
    via self._project_root) and passes the result in. A version of this helper
    that re-resolved project_root internally was tried and reverted -- it
    silently diverged from recall_save's own read-side resolution under any
    caller that patches or overrides resolution (e.g. a sharded-store test
    patching server.py's own project_index_dir reference), since a second,
    independent resolution call in a different module isn't reached by a
    patch on the first one. Passing resolved paths in makes that divergence
    structurally impossible: there is only one resolution, by the caller.

    Deliberately narrower than recall_save's own create/update branch: no
    retract, no version-bump-on-existing, no embeddings. Those stay
    caller-specific, wrapped around a call to this helper.

    Returns the JSONL path written to.
    """
    from synapt.recall.sharding import live_store_path
    from synapt.recall.storage import RecallDB

    jsonl_path = append_node(node, knowledge_path)
    record = node.to_dict()
    _scrub_record(record)
    db = RecallDB(live_store_path(index_dir))
    try:
        db.upsert_knowledge_node(record)
    finally:
        db.close()
    return jsonl_path


def _is_later(a: str | None, b: str | None) -> bool:
    """True when both are times that can be read and *a* is after *b*."""
    try:
        first, second = (datetime.fromisoformat((t or "").replace("Z", "+00:00")) for t in (a, b))
    except ValueError:
        return False
    first, second = (t if t.tzinfo else t.replace(tzinfo=timezone.utc) for t in (first, second))
    return first > second


def _right_kinds(node: KnowledgeNode) -> bool:
    """True when every field of *node* holds the kind of value the readers take. A line written by hand may not."""
    return not _wrong_kind(node)


def _wrong_kind(node: KnowledgeNode) -> str:
    """The name of the first field of *node* that holds a kind of value the readers do not take, or "".

    The items of the lists are looked at too, and true and false are not numbers. A field the line does not have reads
    as its default, which fits. A whole number too big for the index is no confidence.
    """
    def words(value) -> bool:
        return isinstance(value, list) and all(isinstance(i, str) for i in value)

    fits = {name: isinstance(getattr(node, name), str) for name in (
        "id", "content", "category", "created_at", "updated_at", "status", "superseded_by", "contradiction_note",
        "lineage_id")}
    fits.update({name: words(getattr(node, name)) for name in ("source_sessions", "source_turns", "tags")})
    fits["source_offsets"] = (
        isinstance(node.source_offsets, list) and all(isinstance(o, dict) for o in node.source_offsets))
    fits.update({name: getattr(node, name) is None or isinstance(getattr(node, name), str)
                 for name in ("valid_from", "valid_until", "source_unit_id")})
    fits["confidence"] = (type(node.confidence) is float and math.isfinite(node.confidence)
                          or type(node.confidence) is int and abs(node.confidence) < 2**63)
    fits.update({name: type(getattr(node, name)) is int for name in ("version", "revision")})
    return next((name for name, fit in fits.items() if not fit), "")


def field_the_reader_refuses(node: KnowledgeNode) -> str:
    """The name of the first field for which a reader would leave *node* out once it is written, or "".

    Asked of the fact as it reads back from its line, so that a save and every reader hold one rule.
    """
    return _wrong_kind(KnowledgeNode.from_dict(json.loads(json.dumps(node.to_dict()))))


def _can_be_indexed(node: KnowledgeNode) -> bool:
    """True when the index can hold *node*: its kinds are right, and its words and numbers fit SQLite."""
    try:
        json.dumps(node.to_dict(), ensure_ascii=False, allow_nan=False).encode("utf-8")
    except (TypeError, ValueError):
        return False
    return _right_kinds(node) and abs(node.version) < 2**63


def _newest_records(path: Path) -> tuple[list[KnowledgeNode], int]:
    """The newest record of each fact in the file at *path*, and how many lines or facts were left out as damaged.

    A fact whose newest record is damaged is left out whole: an older line of it may show a state that it no longer
    has. :func:`_scan` holds that rule for a line of the wrong kind; here it is held for one the index cannot hold.
    """
    facts, unreadable = _scan(path)
    newest = _dedup_nodes(facts)
    usable = [n for n in newest if _can_be_indexed(n)]
    return usable, len(unreadable) + len(newest) - len(usable)


def _facts_to_write(db, path: Path) -> tuple[list[dict], int]:
    """The records of the file at *path* that the index *db* lacks or has in an older version, and the damaged count."""
    nodes, damaged = _newest_records(path)
    indexed = {n["id"]: n for n in db.load_knowledge_nodes(status=None)}
    changed = []
    for node in nodes:
        held = indexed.get(node.id)
        if held is not None and not _is_later(node.updated_at, held["updated_at"]):
            continue
        record = node.to_dict()
        _scrub_record(record)
        if held is None or any(record[k] != v for k, v in held.items()
                               if k in record and k not in ("updated_at", "revision")):
            changed.append(record)
    return changed, damaged


def index_saved_facts(db, path: Path) -> tuple[int, int]:
    """Bring into the index *db* the facts of the file at *path* that it lacks.

    Returns how many were written, and how many lines or facts of the file were left out as damaged.

    A fact the index does not have is added with the status it has in the file. One that both have is replaced only
    when the file's version is later and says something else. Every other row stays as it is: no writer here writes
    the index first any more, but an index can still be ahead of its file (left so by an earlier release that did, or
    beside a file put back from an older copy), and the file must not undo it. When nothing differs nothing is
    written, because a running server watches the index for changes.

    What is written is read again under the write lock. A redaction cleans the file first and the index second, so
    either the clean file is read here, or its index step comes after this write.
    """
    if not path.exists():
        return 0, 0
    changed, damaged = _facts_to_write(db, path)
    if changed:
        with db.write_lock():
            changed, damaged = _facts_to_write(db, path)
            if changed:
                db.save_knowledge_nodes(changed)
    return len(changed), damaged


_warned: set[tuple[str, int]] = set()


def _scan(path: Path, hidden_too: bool = False) -> tuple[list[KnowledgeNode], list[bytes]]:
    """Every fact in the file at *path*, and every other line that is not blank, as its bytes without the newline.

    A line is cut at b"\\n" only, so a "\\r" in a line stays in it. A line that is no UTF-8, no JSON, JSON that is no
    fact with a word for an id, or a fact with a field of the wrong kind (see :func:`_right_kinds`) cannot be read.
    It stops nothing: it is said once, and a rewrite of the file keeps it.
    The line is decoded as strict UTF-8 first (a byte order mark at its start is let through): json.loads of bytes
    would also take half a character pair written raw, or a line in UTF-16, and the index cannot hold the first.

    When such a line names a fact, the fact is left out up to that line's revision: an older line of it may show a
    state it no longer has (retracted, corrected). Its position cannot tell, because a rewrite puts the kept lines
    last. A later save of the fact takes a higher revision and is shown. A line whose revision is itself of the wrong
    kind hides the fact until the line is mended by hand. *hidden_too* gives back, in place of the lines that cannot be
    read, every line a rewrite must keep as it is: those, and every line of a fact they leave out, which may hold the
    only words of that fact.
    """
    rows, unreadable, first, hidden = [], [], 0, {}
    for number, line, node in _lines(path, hidden):
        rows.append((line, node))
        if node is None:
            unreadable.append(line)
            first = first or number
    shown = [n for _, n in rows if not _left_out_by(n, hidden)]
    if unreadable and (str(path), len(unreadable)) not in _warned:
        _warned.add((str(path), len(unreadable)))
        logger.warning("%s: %d line(s) could not be read (first at line %d); they are kept as they are, and %d fact(s)"
                       " that one of them names are left out", path, len(unreadable), first,
                       len(hidden.keys() - {n.id for n in shown}))
    if hidden_too:
        return shown, [line for line, n in rows if _left_out_by(n, hidden)]
    return shown, unreadable


def _left_out_by(node: KnowledgeNode | None, hidden: dict[str, float]) -> bool:
    """True when *node* is None, a line that cannot be read, or a fact *hidden* leaves out at its revision."""
    return node is None or node.revision <= hidden.get(node.id, -math.inf)


def _lines(path: Path, hidden: dict[str, float]):
    """Each line of the file at *path* that is not blank: its number, its bytes, its fact or None (see :func:`_scan`).

    The revision up to which a line that cannot be read leaves out the fact it names goes into *hidden*.
    """
    with open(path, "rb") as f:
        for number, raw in enumerate(f, 1):
            line = raw[:-1] if raw.endswith(b"\n") else raw
            if not line.strip():
                continue
            record = node = None
            try:
                record = json.loads(line.decode("utf-8-sig"))
                node = KnowledgeNode.from_dict(record)
            except (AttributeError, TypeError, ValueError, RecursionError):
                pass
            if node is None or not isinstance(node.id, str) or not node.id or not _right_kinds(node):
                name = record.get("id") if isinstance(record, dict) else None
                if isinstance(name, str) and name:
                    revision = record.get("revision")
                    revision = 0 if revision is None else revision
                    upto = revision if type(revision) is int else math.inf
                    hidden[name] = max(hidden.get(name, upto), upto)
                node = None
            yield number, line, node


def damaged_line_numbers(path: Path) -> list[int]:
    """The numbers of the lines of the knowledge file at *path* that hold no fact (see :func:`_lines`).

    Says nothing: the count names the lines in its own words, and the reader that comes later still warns.
    """
    return [number for number, _, node in _lines(path, {}) if node is None]


def unreadable_lines(path: Path) -> list[bytes]:
    """The lines of the knowledge file at *path* that hold no fact, as their bytes; a rewrite of the file keeps them."""
    return _scan(path)[1] if path.exists() else []


def left_out(*paths: Path) -> dict[str, float]:
    """For each fact a line of the files at *paths* leaves out, the revision up to which it is left out.

    Written into one file, the lines of all of them leave out the same: the newest bad line of a fact decides.
    """
    hidden: dict[str, float] = {}
    for path in paths:
        if path.exists():
            for _ in _lines(path, hidden):
                pass
    return hidden


def kept_lines(path: Path, hidden: dict[str, float]) -> list[bytes]:
    """The lines of the file at *path* a merge import keeps as they are, as their bytes.

    Those are the lines that hold no fact, and every line of a fact named in *hidden* (see :func:`left_out`), whatever
    its revision. Such a fact is carried as its lines: the index holds no revision, so a fact written back from it
    would lose the one a later save took, and a line hidden now may hold the fact's only words.
    """
    if not path.exists():
        return []
    return [line for _, line, node in _lines(path, {}) if node is None or node.id in hidden]


def shown_by_lines(hidden: dict[str, float], *paths: Path) -> list[KnowledgeNode]:
    """What each fact named in *hidden* shows when the files at *paths* are read as one, in that order.

    A fact all of whose lines are left out shows nothing. At one revision the line read last is shown, as in a file.
    """
    nodes = [node for path in paths if path.exists() for _, _, node in _lines(path, {})
             if node is not None and node.id in hidden and not _left_out_by(node, hidden)]
    return _dedup_nodes(nodes)


def _write_kept(f, nodes: list[KnowledgeNode], kept: list[bytes]) -> None:
    """Write *nodes* as JSON lines, then each line of *kept* as it was, to the file *f* opened in bytes."""
    for node in nodes:
        f.write(json.dumps(node.to_dict()).encode("utf-8") + b"\n")
    for line in kept:
        f.write(line + b"\n")


@contextmanager
def _store_locked(path: Path, create: bool = False):
    """Hold the lock a save takes, on the file at *path*, for a whole read and rewrite; yield its handle in bytes.

    A save locks knowledge.jsonl itself. A rewrite that locked any other file did not stop a save landing between
    its read and its replace, and the replace dropped that fact without a word. So every rewrite reads after this
    lock and replaces with :func:`_replace_store` before leaving. The open and the second look are journal's
    ``_open_locked``: a save that waited wakes on a file no longer at *path*, and opens the new one.

    Yields None when there is no file and *create* is False. The lock is not taken twice in one process: a flock on a
    second handle of the same file waits on the first, so nothing called inside may save to *path*.

    The handle is opened to write: on NFS, Linux turns a flock into a byte-range lock, and an exclusive one needs a
    handle open for writing. Only where the rewrite is a rename, and the user may not write the file, is it opened to
    read, which a local disk's flock allows: that file is still read, and still replaced through its folder, as
    before the lock.
    """
    from synapt.recall.journal import _RENAME_OVER_OPEN, _open_locked

    try:
        f = _open_locked(path, "a+b" if create else "r+b")
    except FileNotFoundError:
        if create:
            raise
        yield None
        return
    except PermissionError as refused:
        if not _RENAME_OVER_OPEN:
            raise
        try:
            f = _open_locked(path, "rb")
        except FileNotFoundError:
            raise refused from None  # no file to read, and none may be made: as before the lock
    with f:
        yield f


def _replace_store(f, path: Path, data: bytes) -> None:
    """Put *data* in the place of the file at *path*, whose lock *f* holds (see :func:`_store_locked`).

    Windows does not rename over a file that is open, and the lock keeps it open, so there the file is rewritten in
    place, as compact_journal does: a stop there can cut it short.
    """
    from synapt.recall.journal import _RENAME_OVER_OPEN

    if _RENAME_OVER_OPEN:
        from synapt.recall.archive import _replace_text

        _replace_text(path, data)
    else:
        f.seek(0)
        f.truncate(0)
        f.write(data)
        f.flush()


def _read_all_nodes(path: Path) -> list[KnowledgeNode]:
    """Read every node from a knowledge JSONL file."""
    return _scan(path)[0]


def read_nodes(
    path: Path | None = None,
    status: str | None = None,
) -> list[KnowledgeNode]:
    """Read knowledge nodes, optionally filtered by status.

    Deduplicates by id (keeps latest by updated_at).
    Returns sorted by confidence descending.
    """
    path = path or _knowledge_path()
    if not path.exists():
        return []
    raw = _read_all_nodes(path)
    deduped = _dedup_nodes(raw)
    if status:
        deduped = [n for n in deduped if n.status == status]
    deduped.sort(key=lambda n: n.confidence, reverse=True)
    return deduped


def _dedup_nodes(nodes: list[KnowledgeNode]) -> list[KnowledgeNode]:
    """Keep only the latest version of each node (by id, highest ``version``).

    ORDERED BY THE NODE'S MONOTONE ``version``, NOT BY WALL-CLOCK ``updated_at``
    (the dual-store resurrection class, tracked privately). A timestamp was the
    wrong authority for this store: other
    writers reach it (migrations, synthesized or imported records, an eval
    adapter), and a record stamped in the FUTURE beat the newer transition, so
    the next read — and therefore ``_sync_knowledge_to_db`` — reverted a
    retraction or a supersession. ``version`` is stamped by the transition
    itself and cannot be forged by a clock.

    Uses ``>=`` on the revision so ties still resolve to the *last* entry in the
    file, which is the append-only property ``update_node`` relies on.

    A record written before the field existed reads as ``KnowledgeNode``'s default
    (0), so a stamped transition always beats it. Among LEGACY records only —
    which all read 0 and therefore all tie — the winner is the file's last entry,
    and that is NOT always what the previous rule chose: the old comparison was
    ``updated_at``, so a file whose records were written out of timestamp order
    (an import, a migration, a clock that stepped) can resolve to a different
    record than it used to. The claim is "legacy records tie and position
    decides", not "legacy files dedup exactly as they did".

    ``version`` is deliberately NOT consulted: it is the lineage position, and a
    supersession's predecessor shares a number with its successor, so ordering
    by it would turn "which transition is newer" into "which of two equal numbers
    came last".
    """
    best: dict[str, KnowledgeNode] = {}
    for node in nodes:
        existing = best.get(node.id)
        if existing is None or node.revision >= existing.revision:
            best[node.id] = node
    return list(best.values())


def update_node(
    node_id: str,
    updates: dict,
    path: Path | None = None,
) -> bool:
    """Update a knowledge node by appending a modified version.

    Reads the current version, applies updates, appends the new version.
    Deduplication on read ensures only the latest version is used.

    Returns True if the node was found and updated.
    """
    path = path or _knowledge_path()
    if not path.exists():
        return False
    nodes = _dedup_nodes(_read_all_nodes(path))
    target = None
    for n in nodes:
        if n.id == node_id:
            target = n
            break
    if target is None:
        return False

    d = target.to_dict()
    d.update(updates)
    d["updated_at"] = datetime.now(timezone.utc).isoformat()
    # `revision` is NOT stamped here: append_node stamps it from the file, so
    # this path and every other appender share one authority.
    updated = KnowledgeNode.from_dict(d)
    append_node(updated, path)
    return True


def batch_update_nodes(
    updates: dict[str, dict],
    path: Path | None = None,
) -> int:
    """Batch-update multiple knowledge nodes in one read/write pass.

    Args:
        updates: Mapping of node_id -> dict of field updates.
        path: Path to knowledge.jsonl.

    Returns the number of nodes actually updated.
    """
    path = path or _knowledge_path()
    if not path.exists() or not updates:
        return 0
    nodes = _dedup_nodes(_read_all_nodes(path))
    by_id = {n.id: n for n in nodes}
    now = datetime.now(timezone.utc).isoformat()
    to_append: list[KnowledgeNode] = []
    for node_id, fields in updates.items():
        target = by_id.get(node_id)
        if target is None:
            continue
        d = target.to_dict()
        d.update(fields)
        d["updated_at"] = now
        # Stamped here, inline, because this pass writes under its own lock
        # rather than through append_node. `target` is the deduped record, so
        # its revision IS the id's current maximum: no scan needed, and the
        # number stays monotone against the append_node path. Without this the
        # file reads [0, 1, 1] after create/update/batch and the batch's record
        # only wins by the tie-break, which the docstring says it does not.
        d["revision"] = _next_revision(target.revision)
        _scrub_record(d)
        to_append.append(KnowledgeNode.from_dict(d))
    if not to_append:
        return 0
    path.parent.mkdir(parents=True, exist_ok=True)
    from synapt.recall._filelock import write_line
    from synapt.recall.journal import _open_locked
    with _open_locked(path, "a+") as f:
        for node in to_append:
            write_line(f, json.dumps(node.to_dict()))
    return len(to_append)


def compact_knowledge(path: Path | None = None) -> int:
    """Physically dedup knowledge.jsonl.

    Reads all entries, deduplicates by id (keeps latest updated_at),
    and rewrites the file atomically.

    Returns the number of duplicate entries removed.
    """
    path = path or _knowledge_path()
    with _store_locked(path) as held:
        if held is None:
            return 0
        raw, kept = _scan(path, hidden_too=True)
        deduped = _dedup_nodes(raw)
        removed = len(raw) - len(deduped)
        if removed == 0:
            return 0
        deduped.sort(key=lambda n: n.created_at)
        buf = io.BytesIO()
        _write_kept(buf, deduped, kept)
        _replace_store(held, path, buf.getvalue())
    return removed


def format_knowledge_for_display(nodes: list[KnowledgeNode]) -> str:
    """Format knowledge nodes for `recall consolidate --show` display."""
    if not nodes:
        return "No knowledge nodes found."
    lines = []
    for node in nodes:
        conf = f"{node.confidence:.0%}"
        status_tag = f" [{node.status}]" if node.status != "active" else ""
        lines.append(f"  [{node.category}] {node.content} ({conf}{status_tag})")
        if node.contradiction_note:
            lines.append(f"    ^ {node.contradiction_note}")
    return "\n".join(lines)


def format_knowledge_for_session_start(
    nodes: list[KnowledgeNode],
    max_nodes: int = 3,
) -> str:
    """Format top knowledge nodes for session-start hook output.

    Selects the top N active nodes by confidence, formats concisely.
    """
    active = [n for n in nodes if n.status == "active"]
    active.sort(key=lambda n: n.confidence, reverse=True)
    top = active[:max_nodes]
    if not top:
        return ""
    lines = ["Knowledge:"]
    for node in top:
        lines.append(f"  - [{node.category}] {node.content}")
    return "\n".join(lines)


def dedup_knowledge_nodes(
    threshold: float = 0.7,
    project_dir: Path | None = None,
    *,
    embedding_threshold: float = 0.85,
    merged_pairs: list | None = None,
    lookalikes: list | None = None,
) -> int:
    """Merge active knowledge nodes that say the same words.

    Two nodes merge only when _same_fact holds: the same words in the
    same order, ignoring case, end-of-clause punctuation, quote marks and a
    small-letter "the"/"a"/"an". Facts that differ in a name, a number,
    "not" or word order stay active, however alike they look.

    Two similarity signals find LOOK-ALIKES and merge nothing by themselves:
    1. **Keyword Jaccard** >= threshold (default 0.7).
    2. **Embedding cosine** >= embedding_threshold (default 0.85).
    A pair either signal flags is compared with _same_fact; a pair that
    passes is merged, any other is appended to lookalikes (when given)
    as (content, content) and left in place.

    On a merge the older node is marked status="contradicted" with
    superseded_by pointing to the newer survivor. Source sessions from
    the duplicate are transferred to the survivor and confidence is
    recomputed. merged_pairs (when given) gets (duplicate content,
    survivor content) for each merge.

    Logs every merge decision to ``dedup_decisions.jsonl``.

    Returns the number of duplicate nodes merged.
    """
    from synapt.recall.consolidate import (
        _extract_keywords,
        _jaccard,
        _same_fact,
        _dedup_decisions_path,
        _log_dedup_decision,
    )

    kn_path = _knowledge_path(project_dir)
    if not kn_path.exists():
        return 0

    active = read_nodes(kn_path, status="active")
    if len(active) < 2:
        return 0

    # Pre-compute keyword sets
    kw_sets = {n.id: _extract_keywords(n.content) for n in active}

    # Pre-compute embeddings (best-effort — falls back to Jaccard-only).
    # Try SQLite cache first (cheap), then fresh embedding (expensive).
    emb_map: dict[str, list[float]] = {}
    cosine_fn = None
    try:
        from synapt.recall.embeddings import (
            cosine_similarity, get_embedding_provider,
        )
        # Try loading cached embeddings from SQLite
        from synapt.recall.core import project_index_dir
        from synapt.recall.storage import RecallDB
        from synapt.recall.sharding import live_store_path
        db_path = live_store_path(project_index_dir(project_dir))
        try:
            db = RecallDB(db_path)
            emb_map = db.get_knowledge_embeddings_by_id()
            db.close()
        except Exception:
            pass  # DB missing or corrupt — will embed fresh below

        # Embed any nodes not yet in the cache
        missing = [n for n in active if n.id not in emb_map]
        if missing:
            provider = get_embedding_provider()
            if provider:
                texts = [n.content for n in missing]
                new_embs = provider.embed(texts)
                for node, emb in zip(missing, new_embs):
                    emb_map[node.id] = emb

        if emb_map:
            cosine_fn = cosine_similarity
    except Exception:
        import logging as _log
        _log.getLogger(__name__).debug(
            "Embedding pre-compute failed, falling back to Jaccard-only",
            exc_info=True,
        )

    # Track which node IDs have been absorbed (duplicate → survivor)
    absorbed: set[str] = set()
    merges: list[tuple[str, str]] = []  # (duplicate_id, survivor_id)
    now = datetime.now(timezone.utc).isoformat()

    # Pairwise comparison — O(n²) but n is small (tens to low hundreds)
    for i in range(len(active)):
        if active[i].id in absorbed:
            continue
        for j in range(i + 1, len(active)):
            if active[j].id in absorbed:
                continue

            jac = _jaccard(kw_sets[active[i].id], kw_sets[active[j].id])

            cos = 0.0
            if cosine_fn and active[i].id in emb_map and active[j].id in emb_map:
                cos = cosine_fn(emb_map[active[i].id], emb_map[active[j].id])

            jac_triggered = jac >= threshold
            cos_triggered = cos >= embedding_threshold
            if not (jac_triggered or cos_triggered):
                continue

            # The measures only find look-alikes; they hide nothing by
            # themselves. Two facts merge only when they say the same words.
            if not _same_fact(active[i].content, active[j].content):
                if lookalikes is not None:
                    lookalikes.append((active[i].content, active[j].content))
                continue

            # Label by which criterion actually triggered the merge
            if cos_triggered and (not jac_triggered or cos >= jac):
                method = "cosine"
                sim = cos
            else:
                method = "jaccard"
                sim = jac

            # Keep the most recently updated node
            if active[i].updated_at >= active[j].updated_at:
                survivor, duplicate = active[i], active[j]
            else:
                survivor, duplicate = active[j], active[i]
            absorbed.add(duplicate.id)
            merges.append((duplicate.id, survivor.id))
            if merged_pairs is not None:
                merged_pairs.append((duplicate.content, survivor.content))

            # Transfer source sessions in-memory (subsequent merges accumulate).
            # Do NOT update survivor.updated_at here — it would change the
            # comparison for subsequent pairwise merges (triple-merge bug).
            merged_sessions = list(
                set(survivor.source_sessions + duplicate.source_sessions)
            )
            survivor.source_sessions = merged_sessions
            survivor.confidence = compute_confidence(len(merged_sessions))

            # Mark duplicate as contradicted in-memory
            duplicate.status = "contradicted"
            duplicate.superseded_by = survivor.id
            duplicate.contradiction_note = (
                f"Merged ({method}={sim:.2f}, "
                f"jac={jac:.2f}, cos={cos:.2f})"
            )

            # Log decision
            decision_path = _dedup_decisions_path(project_dir)
            _log_dedup_decision(
                decision_path,
                action="dedup-merge",
                candidate_content=duplicate.content,
                candidate_category=duplicate.category,
                existing_id=survivor.id,
                existing_content=survivor.content,
                similarity_score=sim,
                source=f"knowledge-dedup-{method}",
            )

            # If active[i] was the duplicate, stop comparing it
            # against remaining nodes (prevents triple-merge data loss)
            if active[i].id in absorbed:
                break

    # Batch-write all mutations in a single atomic rewrite.
    # The `active` list has correct in-memory state for all active nodes.
    # Merge with any pre-existing non-active nodes from the file.
    if merges:
        # Stamp updated_at on all dirty nodes (deferred from the loop
        # to avoid changing pairwise comparison outcomes).
        dirty_ids = absorbed.copy()
        for _, surv_id in merges:
            dirty_ids.add(surv_id)
        for n in active:
            if n.id in dirty_ids:
                n.updated_at = now
        active_by_id = {n.id: n for n in active}
        # Read again under the save lock and hold it to the replace, so a fact saved since the read above is kept.
        with _store_locked(kn_path) as held:
            if held is None:
                return 0
            file_nodes, kept = _scan(kn_path, hidden_too=True)
            all_file_nodes = _dedup_nodes(file_nodes)
            final: list[KnowledgeNode] = []
            for node in all_file_nodes:
                # Use the mutated in-memory version if available
                final.append(active_by_id.get(node.id, node))
            final.sort(key=lambda n: n.created_at)
            buf = io.BytesIO()
            _write_kept(buf, final, kept)
            _replace_store(held, kn_path, buf.getvalue())
        # The rewrite above changed node statuses and the survivor's sources in
        # the jsonl only. Search and quick read the DB, so without this a
        # merged duplicate stays active there (and is served beside its
        # survivor) until some later sync. Finish the job in both stores, as
        # forget and retract do. The sync catches failures while writing the
        # DB; resolving the store can raise, as it already can earlier in this
        # function, which resolves the same root.
        from synapt.recall.consolidate import _sync_knowledge_to_db
        _sync_knowledge_to_db(project_dir, kn_path)

    return len(merges)


def _clip_pair(a: str, b: str, width: int = 60) -> tuple[str, str]:
    """Cut two texts to ``width`` letters without hiding where they differ.

    When the first ``width`` letters agree, both are shown from a little
    before the first letter that differs, marked with a leading "...".
    """
    def cut(text: str, start: int) -> str:
        part = text[start:start + width]
        if start:
            part = "..." + part
        if start + width < len(text):
            part += "..."
        return part

    start = 0
    if a[:width] == b[:width]:
        at = next(
            (k for k, (x, y) in enumerate(zip(a, b)) if x != y),
            min(len(a), len(b)),
        )
        start = max(0, at - 10)
    return cut(a, start), cut(b, start)


def format_dedup_pairs(pairs: list, joiner: str, limit: int = 5) -> list[str]:
    """One line per pair, ``limit`` at most, then "and N more"."""
    lines = []
    for a, b in pairs[:limit]:
        ca, cb = _clip_pair(a, b)
        lines.append(f"{ca!r} {joiner} {cb!r}")
    if len(pairs) > limit:
        lines.append(f"and {len(pairs) - limit} more")
    return lines


def hidden_by_merge(project_dir: Path | None = None) -> list[tuple[KnowledgeNode, KnowledgeNode, KnowledgeNode]]:
    """Facts an older dedup hid although their words differ from the one that hid them.

    A candidate is still ``contradicted``, its note still starts with
    "Merged (", and it is not ``_same_fact`` with the node named in its
    ``superseded_by``. A node a person has retracted since has another status
    and is not listed. Returns ``(hidden, hider, standing)``, where
    ``standing`` is the end of the chain (A hidden by B, B hidden by C gives
    C).
    """
    from synapt.recall.consolidate import _same_fact

    kn_path = _knowledge_path(project_dir)
    if not kn_path.exists():
        return []
    by_id = {n.id: n for n in _dedup_nodes(_read_all_nodes(kn_path))}
    found = []
    for node in by_id.values():
        if node.status != "contradicted":
            continue
        if not (node.contradiction_note or "").startswith("Merged ("):
            continue
        hider = by_id.get(node.superseded_by or "")
        if hider is None or _same_fact(node.content, hider.content):
            continue
        standing, seen = hider, {node.id}
        while standing.superseded_by in by_id and standing.id not in seen:
            seen.add(standing.id)
            standing = by_id[standing.superseded_by]
        found.append((node, hider, standing))
    found.sort(key=lambda t: t[0].created_at)
    return found


def restore_hidden(node_id: str, project_dir: Path | None = None) -> bool:
    """Bring back ONE fact listed by ``hidden_by_merge``; False if it is not listed."""
    if node_id not in {h.id for h, _, _ in hidden_by_merge(project_dir)}:
        return False
    kn_path = _knowledge_path(project_dir)
    update_node(
        node_id,
        {"status": "active", "superseded_by": "", "contradiction_note": ""},
        kn_path,
    )
    from synapt.recall.consolidate import _sync_knowledge_to_db
    _sync_knowledge_to_db(project_dir, kn_path)
    return True

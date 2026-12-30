"""Remove one value from a knowledge node everywhere recall keeps its text.

A save over an existing node id appends a higher-revision row to
``knowledge.jsonl`` and changes what recall returns, but every older row of the
id stays on disk as written until a build compacts the file. For a value that
must not survive (an address, a token), that is not enough: this module rewrites
EVERY row of the named id, in the jsonl and in the index (the ``knowledge`` table,
its ``knowledge_fts`` index, and any pending contradiction that quotes the
value), then counts what is left.

It rewrites only the declared CONTENT fields: ``content``, ``tags`` and
``contradiction_note`` of the node (jsonl and index), and ``new_content``,
``reason`` and ``claim_text`` of a pending contradiction. It COUNTS every text
column, so a copy anywhere else still reads as a count. A value that sits in a
structural field (an id, a status, a date, a category, a session id, a node
reference) is REFUSED before anything is written, the backup included: rewriting
a structural field would break the store, so the caller decides what to do.

The value is read by the caller from a file or stdin, never from argv, and is
never printed or logged here: results are counts only.

Concurrency, stated: the jsonl rewrite is a read, a write beside the file and a
swap, the same pattern as ``compact_knowledge``; it does not hold the lock
``append_node`` takes, so a save that lands between the read and the swap is lost.
Taking ``append_node``'s lock would not close it, because the swap replaces the
file that lock is held on; only a separate lock file would. Run it while nothing
is saving to the store.

Scope, stated so the result is not read as more than it is: it reaches the one
store it is pointed at. It does not reach copies of that store (backups, other
gripspaces) or the session transcripts the value may also appear in; those are
for the caller to name.

Old bytes, stated: replacing a value in a row and rebuilding the word index does not take the old
bytes out of the index FILE. SQLite keeps freed pages, and the word index holds words in small
letters. ``clean_store_file`` is the separate step that rewrites the file and empties its log. It
does not reach the free space of the disk itself.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import sqlite3
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

MARKER = "[redacted]"
CONTENT_KEYS = ("content", "tags", "contradiction_note")      # the node's content fields (jsonl keys and knowledge columns)
PENDING_CONTENT = ("new_content", "reason", "claim_text")     # a pending contradiction's content columns


class NodeNotFound(Exception):
    """No row of the id exists in the jsonl; nothing was written."""


class StructuralValue(Exception):
    """The value sits in a structural field; nothing was written. ``places`` names fields only, never the value."""

    def __init__(self, places):
        super().__init__(", ".join(places))
        self.places = list(places)


class EmptyValue(Exception):
    """An empty value would match everywhere; refused before any read."""


@dataclass
class RedactResult:
    rows_rewritten: int       # jsonl rows of the id that held the value and were rewritten
    jsonl_left: int           # occurrences of the value left in the whole jsonl
    db_left: int              # rows in knowledge / pending_contradictions still holding it
    fts_left: int             # knowledge_fts rows still matching it; -1 = the check could not run
    backup_dir: Path | None = None   # the masked backup taken before the rewrite
    backup_left: int = 0      # occurrences of the value left in the backup (jsonl + its tables)
    chunks_left: int = -1     # transcript chunks still holding it; NOT touched by this command; -1 = not measured
    set_aside_left: int = 0   # occurrences of the value left in the file of facts a rewrite set aside
    set_aside_file: Path | None = None   # that file, when there is one
    set_aside_renamed: list = field(default_factory=list)   # (old id, new id) of each set-aside fact rewritten

    @property
    def clean(self) -> bool:
        return (self.jsonl_left == 0 and self.db_left == 0 and self.fts_left == 0 and self.backup_left == 0
                and self.set_aside_left == 0)


def _safe_load(line: str):
    try:
        return json.loads(line)
    except ValueError:
        return None


def _utc_stamp() -> str:
    import datetime
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")


def _scrub(obj, value: str):
    """Replace ``value`` in every string of a JSON-shaped object (values, never keys)."""
    if isinstance(obj, str):
        return obj.replace(value, MARKER)
    if isinstance(obj, list):
        return [_scrub(v, value) for v in obj]
    if isinstance(obj, dict):
        return {k: _scrub(v, value) for k, v in obj.items()}
    return obj


def _scrub_fields(rec: dict, value: str, keys) -> dict:
    """``rec`` with ``value`` replaced in the named keys only; every other key is returned untouched."""
    new = dict(rec)
    for k in keys:
        if k in new:
            new[k] = _scrub(new[k], value)
    return new


def _forms(value: str) -> set[str]:
    """The value as it can sit in the file: raw, and JSON-escaped (a quote or a non-ASCII character)."""
    return {value, json.dumps(value)[1:-1], json.dumps(value, ensure_ascii=False)[1:-1]}


def _count_in_text(text: str, value: str) -> int:
    return sum(text.count(f) for f in _forms(value))


def redact_jsonl(path: Path, node_id: str, value: str) -> int:
    """Rewrite every row of ``node_id`` that holds ``value``; every other row is written back byte for byte.

    The new file is written beside the old one and swapped in with ``os.replace``, so a crash
    before the swap leaves the original intact. Raises NodeNotFound (nothing written) when no
    row carries the id.
    """
    raw = path.read_text(encoding="utf-8").splitlines(keepends=True)
    out: list[str] = []
    seen = 0
    changed = 0
    for line in raw:
        try:
            rec = json.loads(line)
        except ValueError:
            out.append(line)
            continue
        if isinstance(rec, dict) and rec.get("id") == node_id:
            seen += 1
            new = _scrub_fields(rec, value, CONTENT_KEYS)
            if new != rec:
                changed += 1
                out.append(json.dumps(new) + "\n")
                continue
        out.append(line)
    if seen == 0:
        raise NodeNotFound(node_id)
    if changed == 0:
        return 0
    tmp = path.with_name(path.name + ".redact.tmp")
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            f.writelines(out)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return changed


def _fts_phrase(value: str) -> str:
    return '"' + value.replace('"', '""') + '"'


def _text_cols(con: sqlite3.Connection, table: str) -> list[str]:
    """Every TEXT column of ``table``, read from the schema so a column added later cannot hide a copy."""
    return [r[1] for r in con.execute(f"PRAGMA table_info({table})") if "TEXT" in (r[2] or "").upper()]


def _scrub_cell(v, value: str, col: str = ""):
    """Replace ``value`` in one stored cell. Only the ``tags`` column holds JSON by the schema: it is scrubbed as the
    DECODED object and written back with the encoding the save path uses, because a non-ASCII character, a quote or a
    backslash sits in it as an escape that a replace on the raw text never matches. Every other column is plain text,
    even when that text happens to parse as JSON, and gets a plain replace so its other characters are never re-encoded."""
    if not isinstance(v, str):
        return v
    if col == "tags":
        try:
            obj = json.loads(v)
        except ValueError:
            obj = None
        if isinstance(obj, (list, dict)):
            new = _scrub(obj, value)
            return json.dumps(new) if new != obj else v
    return v.replace(value, MARKER)


def _leaves(obj):
    """Every string inside a decoded JSON object."""
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, list):
        for v in obj:
            yield from _leaves(v)
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from _leaves(v)


def _cell_holds(c, value: str) -> bool:
    """Does this stored cell still hold the value? Counted by a path of its own, NOT by the rewriter: the raw text in
    every form, or any string leaf of the decoded JSON, so one regression in the rewriter cannot hide itself here."""
    if not isinstance(c, str):
        return False
    if any(f in c for f in _forms(value)):
        return True
    try:
        obj = json.loads(c)
    except ValueError:
        return False
    return any(value in leaf for leaf in _leaves(obj))


def _rows_holding(con: sqlite3.Connection, table: str, value: str) -> int:
    """Counts only: rows of ``table`` where any TEXT cell still holds the value, raw or inside a JSON cell."""
    cols = _text_cols(con, table)
    if not cols:
        return 0
    n = 0
    for row in con.execute(f"SELECT {','.join(_quoted(c) for c in cols)} FROM {table}"):
        if any(_cell_holds(c, value) for c in row):
            n += 1
    return n


def structural_places(jsonl_path: Path, db_path: Path | None, node_id: str, value: str) -> list[str]:
    """Names (fields only, never the value) of the structural fields that hold the value: in the node's jsonl rows,
    its ``knowledge`` row, and ANY pending contradiction row. Empty means the rewrite may go ahead."""
    places: set[str] = set()
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        rec = _safe_load(line)
        if isinstance(rec, dict) and rec.get("id") == node_id:
            for k, v in rec.items():
                if k not in CONTENT_KEYS and any(value in leaf for leaf in _leaves(v)):
                    places.add(f"jsonl:{k}")
    if db_path is not None and db_path.exists():
        con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=30)
        try:
            for table, where, args, content in (("knowledge", "id = ?", (node_id,), CONTENT_KEYS),
                                                ("pending_contradictions", "1 = 1", (), PENDING_CONTENT)):
                cols = _text_cols(con, table)
                if not cols:
                    continue
                for row in con.execute(f"SELECT {','.join(cols)} FROM {table} WHERE {where}", args):
                    for c, cell in zip(cols, row):
                        if c not in content and _cell_holds(cell, value):
                            places.add(f"{table}.{c}")
        finally:
            con.close()
    return sorted(places)


def redact_db(db_path: Path, node_id: str, value: str) -> None:
    """Replace ``value`` in the index rows that carry the node's text, and drop the row's embedding.

    The ``knowledge_au`` trigger keeps ``knowledge_fts`` in step with the content and tags updates.
    The embedding is cleared because it was computed from the original text; it is rebuilt from the
    redacted content.
    """
    con = sqlite3.connect(str(db_path), timeout=30)
    try:
        with con:
            # The lock comes before the read. A build that is writing the old text would else end after this read, and
            # its row would keep the value.
            con.execute("BEGIN IMMEDIATE")
            for table, where, args, content in (("knowledge", "id = ?", (node_id,), CONTENT_KEYS),
                                                ("pending_contradictions", "1 = 1", (), PENDING_CONTENT)):
                cols = [c for c in _text_cols(con, table) if c in content]
                if not cols:
                    continue
                for row in con.execute(f"SELECT rowid, {','.join(cols)} FROM {table} WHERE {where}", args).fetchall():
                    new = [_scrub_cell(c, value, name) for name, c in zip(cols, row[1:])]
                    changed = [(c, n) for c, o, n in zip(cols, row[1:], new) if n != o]
                    if not changed:
                        continue
                    sets = ", ".join(f"{c} = ?" for c, _ in changed) + (", embedding = NULL" if table == "knowledge" else "")
                    con.execute(f"UPDATE {table} SET {sets} WHERE rowid = ?", [n for _, n in changed] + [row[0]])
            # A fact saved again leaves the words of its earlier row in the word index; only a rebuild takes them out.
            if con.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'knowledge_fts'").fetchone():
                con.execute("INSERT INTO knowledge_fts(knowledge_fts) VALUES('rebuild')")
    finally:
        con.close()


def count_left(jsonl_path: Path, db_path: Path | None, value: str) -> tuple[int, int, int]:
    """Counts only: (jsonl occurrences, db rows still holding it, fts rows still matching it)."""
    jsonl_left = _count_in_text(jsonl_path.read_text(encoding="utf-8"), value) if jsonl_path.exists() else 0
    if db_path is None or not db_path.exists():
        return jsonl_left, 0, 0
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=30)
    try:
        db_left = _rows_holding(con, "knowledge", value) + _rows_holding(con, "pending_contradictions", value)
        try:
            fts_left = con.execute(
                "SELECT count(*) FROM knowledge_fts WHERE knowledge_fts MATCH ?", (_fts_phrase(value),)
            ).fetchone()[0]
        except sqlite3.OperationalError:
            fts_left = -1
        return jsonl_left, db_left, fts_left
    finally:
        con.close()


def make_masked_backup(jsonl_path: Path, db_path: Path | None, value: str, stamp: str) -> Path:
    """Write the backup the head ruled: a copy of the store's knowledge text WITH THE VALUE ALREADY MASKED.

    Every other byte stays restorable. The value is masked in the content fields of every row; every
    other field is copied as stored, so a value that sits in another node's structural field stays in
    the backup and is counted (exit 3). Of the index, only the tables that hold node text and are
    not derivable from the jsonl are kept (``knowledge`` and ``pending_contradictions``), masked, in a
    small database; ``chunks`` (transcripts) are neither backed up nor touched here. Returns the dir.
    """
    from synapt.recall.knowledge import set_aside_path

    bdir = jsonl_path.parent / "redact-backups" / stamp
    bdir.mkdir(parents=True, exist_ok=False)
    out: list[str] = []
    for line in jsonl_path.read_text(encoding="utf-8").splitlines(keepends=True) if jsonl_path.exists() else ():
        rec = _safe_load(line)
        if isinstance(rec, dict):
            out.append(json.dumps(_scrub_fields(rec, value, CONTENT_KEYS)) + "\n")   # content values only, as the live rewrite
        else:
            for f in sorted(_forms(value), key=len, reverse=True):
                line = line.replace(f, MARKER)
            out.append(line)
    (bdir / jsonl_path.name).write_text("".join(out), encoding="utf-8")
    aside = set_aside_path(jsonl_path)
    if aside.exists():
        # The set-aside file holds a person's facts too; its copy is masked in every place and made owner-only.
        text = aside.read_bytes().decode("utf-8", "replace")
        for f in sorted(_forms(value), key=len, reverse=True):
            text = text.replace(f, MARKER)
        fd = os.open(bdir / aside.name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            f.write(text)
    if db_path is not None and db_path.exists():
        src = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=30)
        dst = sqlite3.connect(str(bdir / "tables.db"))
        try:
            for table in ("knowledge", "pending_contradictions"):
                ddl = src.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone()
                if ddl is None:
                    continue
                dst.execute(ddl[0])
                cols = [r[1] for r in src.execute(f"PRAGMA table_info({table})")]
                marks = ",".join("?" for _ in cols)
                content = CONTENT_KEYS if table == "knowledge" else PENDING_CONTENT
                for row in src.execute(f"SELECT {','.join(cols)} FROM {table}"):
                    dst.execute(
                        f"INSERT INTO {table} ({','.join(cols)}) VALUES ({marks})",
                        [_scrub_cell(v, value, c) if c in content else v for c, v in zip(cols, row)],
                    )
            dst.execute("UPDATE knowledge SET embedding = NULL WHERE embedding IS NOT NULL")
            dst.commit()
        finally:
            src.close()
            dst.close()
    return bdir


def count_backup_left(bdir: Path, value: str) -> int:
    """Counts only: occurrences of the value left in a masked backup (its jsonl text and its tables)."""
    n = 0
    for f in bdir.glob("*.jsonl"):
        n += _count_in_text(f.read_text(encoding="utf-8"), value)
    dbf = bdir / "tables.db"
    if dbf.exists():
        con = sqlite3.connect(f"file:{dbf}?mode=ro", uri=True, timeout=30)
        try:
            n += _rows_holding(con, "knowledge", value) + _rows_holding(con, "pending_contradictions", value)
        finally:
            con.close()
    return n


def count_chunks(db_path: Path | None, value: str) -> int:
    """Transcript chunks still holding the value. Informational: this command does not touch them. -1 = not measured."""
    if db_path is None or not db_path.exists():
        return -1
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=30)
    try:
        return con.execute(
            "SELECT count(*) FROM chunks WHERE instr(user_text, ?) > 0 OR instr(assistant_text, ?) > 0 "
            "OR instr(tool_content, ?) > 0", (value, value, value)).fetchone()[0]
    except sqlite3.OperationalError:
        return -1
    finally:
        con.close()


def _aside_tags(entry: dict) -> list:
    tags = entry.get("tags")
    return tags if isinstance(tags, list) else []


def redact_set_aside(jsonl_path: Path, node_id: str, value: str, renamed: list | None = None) -> int:
    """Rewrite each fact set aside beside ``jsonl_path`` that holds ``value`` in its text or its tags, as the store's
    content fields, and lost ``node_id`` or comes back under it; every other entry is kept. The entry takes its key
    and its id again from the new text, so the next rewrite of the store, which reads the same redacted line, finds it
    already there; each (old id, new id) goes into *renamed*. Returns how many were rewritten."""
    from synapt.recall.knowledge import CARRIED, _set_aside_entry, edit_set_aside
    from synapt.recall.scrub import scrub_text

    def edit(entries):
        out, changed = [], 0
        for e in entries:
            tags = _aside_tags(e)
            if node_id in (e["id"], e["new_id"]) and (
                    value in e["text"] or any(isinstance(t, str) and value in t for t in tags)):
                text = scrub_text(e["text"].replace(value, MARKER))
                carried = {k: e[k] for k in CARRIED if k in e}
                if "tags" in e and isinstance(e["tags"], list):
                    carried["tags"] = [t.replace(value, MARKER) if isinstance(t, str) else t for t in tags]
                old = e["new_id"]
                e = dict(e, **_set_aside_entry(e["id"], text, e["status"], e.get("created_at"), e.get("category"),
                                               carried))
                if renamed is not None and e["new_id"] != old:
                    renamed.append((old, e["new_id"]))
                changed += 1
            out.append(e)
        return out, changed

    return edit_set_aside(jsonl_path, edit) or 0


def _has_rows(jsonl_path: Path, node_id: str) -> bool:
    return jsonl_path.exists() and any(
        isinstance(r, dict) and r.get("id") == node_id
        for r in (_safe_load(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines()))


def redact_node_value(node_id: str, value: str, jsonl_path: Path, db_path: Path | None) -> RedactResult:
    """Redact ``value`` from every row of ``node_id``, then count what is left. Counts only.

    The facts a rewrite set aside are reached too: one that lost ``node_id``, or comes back under it. For the second,
    the rows of the id it lost are redacted as well, since the store still holds its words there until it is tidied.
    """
    from synapt.recall.knowledge import _read_set_aside, set_aside_path

    if not value:
        raise EmptyValue()
    file = set_aside_path(jsonl_path)
    aside = _read_set_aside(file)
    ids = [node_id] + sorted({e["id"] for e in aside if e["new_id"] == node_id} - {node_id})
    ids = [i for i in ids if _has_rows(jsonl_path, i)]
    # A missing node is refused before ANY write, the masked backup included.
    if not ids and not any(node_id in (e["id"], e["new_id"]) for e in aside):
        raise NodeNotFound(node_id)
    # A value in a structural field is refused before ANY write, the masked backup included.
    places = {p for i in ids for p in structural_places(jsonl_path, db_path, i, value)}
    # In an entry, as in the store, the sessions and turns are structural: a value there is refused, not rewritten.
    for e in aside:
        if node_id in (e["id"], e["new_id"]):
            for k in ("source_sessions", "source_turns"):
                if any(value in leaf for leaf in _leaves(e.get(k))):
                    places.add(f"set-aside:{k}")
    places = sorted(places)
    if places:
        raise StructuralValue(places)
    stamp = _utc_stamp()
    bdir = make_masked_backup(jsonl_path, db_path, value, stamp)
    rows = sum(redact_jsonl(jsonl_path, i, value) for i in ids)
    if db_path is not None and db_path.exists():
        for i in ids:
            redact_db(db_path, i, value)
    renamed: list = []
    rows += redact_set_aside(jsonl_path, node_id, value, renamed)
    jsonl_left, db_left, fts_left = count_left(jsonl_path, db_path, value)
    aside_left = _count_in_text(file.read_bytes().decode("utf-8", "replace"), value) if file.exists() else 0
    return RedactResult(rows, jsonl_left, db_left, fts_left, bdir, count_backup_left(bdir, value),
                        count_chunks(db_path, value), aside_left, file if file.exists() else None, renamed)


# --- the store's file: old bytes ---

CLEAN_WAIT_S = 5          # how long the file step waits for another program before it says NOT CLEAN
_READ_BLOCK = 8 << 20

HELD = "another program is using the index; stop your agents and run this again"
NO_ROOM = "there is not enough free disk space to rewrite the index file"
ACCESS_ROWS = "the index still holds access records that belong in access.db; run a recall search, then this again"
FAILED = "the index file could not be rewritten"


@dataclass
class FileCleanResult:
    """What ``clean_store_file`` did. Counts and table names only, never the value."""

    reason: str = ""                                          # why the file was not rewritten; empty = it was
    rows_left: dict[str, int] = field(default_factory=dict)   # table -> rows that still hold the value
    bytes_left: int = -1      # places in the file and its log that hold the value; -1 = not looked at
    word_left: int = -1       # places that hold its longest word, which other text may also use

    @property
    def clean(self) -> bool:
        return not self.reason and not self.rows_left and self.bytes_left == 0


def _quoted(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _tables(con: sqlite3.Connection) -> tuple[list[str], list[str]]:
    """(ordinary tables, word indexes). The tables a word index keeps for itself are in neither list."""
    rows = con.execute("SELECT name, sql FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite~_%' ESCAPE '~'")
    found = [(n, (q or "").upper()) for n, q in rows]
    virtual = [n for n, q in found if q.startswith("CREATE VIRTUAL TABLE")]
    own = {f"{v}_{part}" for v in virtual for part in ("data", "idx", "content", "docsize", "config")}
    return ([n for n, _ in found if n not in virtual and n not in own],
            [n for n, q in found if n in virtual and "USING FTS5" in q])


def _sqlite_temp_dir() -> Path:
    """The folder SQLite puts VACUUM's temporary file in."""
    if sys.platform == "win32":
        return Path(tempfile.gettempdir())
    for d in (os.environ.get("SQLITE_TMPDIR"), os.environ.get("TMPDIR"), "/var/tmp", "/usr/tmp", "/tmp"):
        if d and os.path.isdir(d) and os.access(d, os.W_OK | os.X_OK):
            return Path(d)
    return Path(".")


def _log_path(db_path: Path) -> Path:
    return db_path.with_name(db_path.name + "-wal")


def _size_with_log(db_path: Path) -> int:
    log = _log_path(db_path)
    return db_path.stat().st_size + (log.stat().st_size if log.exists() else 0)


def _room_for_one_copy(size: int) -> int:
    """Bytes to ask for each of the two copies. The margin (an eighth, and 16 MiB) is a choice: runs on Linux
    used 2.01 times a store of 1 GB and 2.16 times one of 30 MB, both copies together."""
    return size + size // 8 + (16 << 20)


def _has_room(db_path: Path) -> bool:
    """VACUUM writes the whole file twice: to a temporary file, and to the log beside the store."""
    need = _room_for_one_copy(_size_with_log(db_path))
    temp = _sqlite_temp_dir()
    here = shutil.disk_usage(db_path.parent).free
    if os.stat(temp).st_dev == os.stat(db_path.parent).st_dev:
        return here >= 2 * need
    return here >= need and shutil.disk_usage(temp).free >= need


def _places_in(path: Path, needles: set[bytes]) -> int:
    """How often the needles stand in the bytes of ``path``, one that crosses two blocks included."""
    if not needles or not path.exists():
        return 0
    n, tail, keep = 0, b"", max(map(len, needles)) - 1
    with path.open("rb") as f:
        while block := f.read(_READ_BLOCK):
            buf = tail + block
            for x in needles:
                # A needle that ends inside the tail was counted with the block before.
                n += buf.count(x) - tail.count(x)
            tail = buf[-keep:] if keep else b""
    return n


def _bytes_left(db_path: Path, value: str) -> tuple[int, int]:
    """(places holding the value, places holding only its longest word), in the file and its log.

    0 is not proof: the word index stores words that begin alike in a shortened form, and a long value
    can lie across two pages.
    """
    forms = {f.encode("utf-8", "surrogatepass") for v in (value, value.lower()) for f in _forms(v)}
    word = max(re.findall(r"\w+", value.lower()), key=len, default="")
    words = {word.encode("utf-8", "surrogatepass")} - forms if word else set()
    files = (db_path, _log_path(db_path))
    return sum(_places_in(p, forms) for p in files), sum(_places_in(p, words) for p in files)


def _why(exc: Exception) -> str:
    text = str(exc).lower()
    if "locked" in text or "busy" in text:
        return HELD
    return NO_ROOM if "full" in text else FAILED


def _rewrite(con: sqlite3.Connection, indexes: list[str]) -> bool:
    """Rebuild the word indexes, rewrite the file, empty the log. False: the log could not be emptied."""
    from synapt.recall.sharded_db import _wal_checkpoint_complete

    # The rebuild comes first: old words are live pages of the index until then, and VACUUM keeps live pages.
    con.execute("BEGIN IMMEDIATE")
    for name in indexes:
        con.execute(f"INSERT INTO {_quoted(name)}({_quoted(name)}) VALUES('rebuild')")
    con.execute("COMMIT")
    con.execute("VACUUM")
    return _wal_checkpoint_complete(con)


def clean_store_file(db_path: Path, value: str) -> FileCleanResult:
    """Take old bytes of ``value`` out of the index file. Run it after the redact, with no agent on the store.

    It rewrites the whole file, so it needs room and others wait for it. Before anything is written it
    asks for the write lock; when another program has it, the file is left as it was. A row that still
    holds the value is counted and named by table, not changed.
    """
    from synapt.recall.sharded_db import _wal_checkpoint_complete
    from synapt.recall.storage import _ACCESS_TABLES, RecallDB

    if not value:
        raise EmptyValue()
    res = FileCleanResult()
    con = sqlite3.connect(str(db_path), timeout=CLEAN_WAIT_S, isolation_level=None)
    try:
        con.execute("BEGIN IMMEDIATE")
        con.execute("ROLLBACK")
        # Opening the store finishes a move of access rows to access.db that was stopped halfway. That move
        # remembers row numbers, and VACUUM may give new ones to a table without an integer primary key.
        RecallDB(db_path).close()
        tables, indexes = _tables(con)
        if any(con.execute(f"SELECT 1 FROM {t} LIMIT 1").fetchone() for t in _ACCESS_TABLES if t in tables):
            res.reason = ACCESS_ROWS
            return res
        res.rows_left = {t: n for t in tables if (n := _rows_holding(con, _quoted(t), value))}
        if not _has_room(db_path):
            res.reason = NO_ROOM
        elif not _wal_checkpoint_complete(con) or not _rewrite(con, indexes):
            res.reason = HELD
    except (sqlite3.Error, OSError) as exc:
        if con.in_transaction:
            con.execute("ROLLBACK")
        res.reason = _why(exc)
    finally:
        con.close()
    if not res.reason:
        res.bytes_left, res.word_left = _bytes_left(db_path, value)
    return res

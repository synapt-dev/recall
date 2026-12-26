"""Which files under a folder hold a text, and a small made-up store to ask it of.

Two parts that do not know each other:

``files_holding(folder, text)`` reads every regular file below *folder* as
bytes, and the name of every file and folder below it, and says, per file, how
the text was found: as UTF-8, in small letters, as UTF-16, as JSON escapes a
letter outside ASCII, or only as a part of it (a run of half its length or
more, which is what a cut in one place always leaves, say where SQLite spreads
a long value over two pages). It looks inside
gzip (every member, wherever it starts), zip and tar, three layers deep.
SQLite files and their ``-wal`` are read as the raw bytes they are. The answer
also carries how many files were read, which could not be read whole, and
which are links, so a look at an empty or wrong folder, or a packing it could
not open, never reads as a clean one.

``made_up_store(folder, text)`` builds a store with recall's own commands, in a
new HOME and project below *folder*, from one short made-up session that holds
*text* in one user turn and one reply; *also_in* puts it in the search, the
saved fact or the journal entry as well. Each command runs with recall's real
defaults and keeps its exit code; only HOME, the project (and so the store) and
the session folder are moved, and ``build`` skips embeddings since no model is
here. Before the first command it asks recall where the store and the session
folders are, and refuses to go on when either is outside *folder*.
"""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import tarfile
import unicodedata
import zipfile
import zlib
from dataclasses import dataclass, field
from pathlib import Path

from environment_isolation import AMBIENT_PROCESS_ENV_VARS

# ---------------------------------------------------------------------------
# Part 1: which files hold a text
# ---------------------------------------------------------------------------

LAYERS = 3
_GZIP_MAGIC = b"\x1f\x8b\x08"
_ZIP_MAGICS = (b"PK\x03\x04", b"PK\x05\x06")
# Enough for any store a test makes; a member that inflates past it is read up to it and named.
_INFLATE_LIMIT = 64 * 1024 * 1024
# A part shorter than this could be anywhere by chance, so a text must be at least twice as long.
SHORTEST_PART = 6
_OPEN_ERRORS = (OSError, EOFError, ValueError, RuntimeError, NotImplementedError,
                tarfile.TarError, zipfile.BadZipFile, zlib.error)


class Holding(dict):
    """Relative path (with ``/``) -> the forms the text was found in, as a tuple.

    A form inside packing names the way in, e.g. ``gzip@120/tar:a.jsonl/utf-8``.
    ``files_read`` counts the regular files read; ``unreadable`` maps each file
    (or folder) that could not be read whole to why; ``links`` lists the links,
    which are not followed.
    """

    def __init__(self) -> None:
        super().__init__()
        self.files_read = 0
        self.unreadable: dict[str, str] = {}
        self.links: list[str] = []

    @property
    def clean(self) -> bool:
        """True only when files were read, every one of them whole, no link was passed, and none holds the text."""
        return self.files_read > 0 and not self.unreadable and not self.links and not self


def _forms(text: str) -> list[tuple[str, tuple[bytes, ...]]]:
    # One UTF-16 form for both byte orders: shifted by a byte, ASCII in one order reads as the other.
    whole = [
        ("utf-8", (text.encode("utf-8"),)),
        ("lower", (text.lower().encode("utf-8"),)),
        ("utf-16", (text.encode("utf-16-le"), text.encode("utf-16-be"))),
        ("json", (json.dumps(text)[1:-1].encode("ascii"),)),
        ("json-lower", (json.dumps(text.lower())[1:-1].encode("ascii"),)),
    ]
    seen: set[bytes] = set()
    forms = []
    for name, needles in whole:
        needles = tuple(n for n in needles if n not in seen)
        if needles:
            seen.update(needles)
            forms.append((name, needles))
    return forms


def _parts(forms: list[tuple[str, tuple[bytes, ...]]]) -> tuple[bytes, ...]:
    """Every run of half a form's bytes (rounded up), so any longer run holds one of them."""
    parts: set[bytes] = set()
    for _, needles in forms:
        for whole in needles:
            size = (len(whole) + 1) // 2
            for start in range(len(whole) - size + 1):
                parts.add(whole[start:start + size])
    return tuple(sorted(parts))


def _found_in(data: bytes, forms, parts: tuple[bytes, ...]) -> list[str]:
    found = [name for name, needles in forms if any(n in data for n in needles)]
    if not found and any(p in data for p in parts):
        found.append("part")
    return found


def _begins_packed(data: bytes) -> str:
    if data.startswith(_GZIP_MAGIC):
        return "gzip"
    if data.startswith(_ZIP_MAGICS):
        return "zip"
    if data[257:262] == b"ustar":
        return "tar"
    return ""


def _gzip_members(data: bytes, way: str, problems: list[str]):
    """(offset, inflated bytes, whole) for every gzip member that starts anywhere in *data*.

    Bytes that only look like a gzip start are passed over, but a member that
    inflates past the limit is named, and so is one that begins the file or
    follows a whole member straight on and is not whole itself.
    """
    chained = 0
    start = data.find(_GZIP_MAGIC)
    while start != -1:
        inflater = zlib.decompressobj(31)
        try:
            out = inflater.decompress(data[start:], _INFLATE_LIMIT)
        except zlib.error as exc:
            if start == chained:
                problems.append(f"{way}gzip@{start}: does not open: {exc}")
            out = None
        if out is not None:
            if inflater.eof:
                if start == chained:
                    chained = len(data) - len(inflater.unused_data)
            elif inflater.unconsumed_tail:
                problems.append(f"{way}gzip@{start}: inflates past {_INFLATE_LIMIT} bytes; only those were read")
            elif start == chained:
                problems.append(f"{way}gzip@{start}: the member is not whole")
            yield start, out, inflater.eof
        start = data.find(_GZIP_MAGIC, start + 1)


def _zip_entries(data: bytes):
    if not any(magic in data for magic in _ZIP_MAGICS):
        return
    try:
        archive = zipfile.ZipFile(io.BytesIO(data))
    except (zipfile.BadZipFile, OSError, ValueError):
        # A zip start somewhere inside other bytes is only a look-alike; at the start it is a zip that does not open.
        if data.startswith(_ZIP_MAGICS):
            raise
        return
    with archive:
        for info in archive.infolist():
            if not info.is_dir():
                yield info.filename, archive.read(info)


def _tar_entries(data: bytes):
    # Plain tar only: a compressed tar is reached through its gzip member.
    if len(data) < 512 or data[257:262] != b"ustar":
        return
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:") as archive:
        for member in archive:
            if member.isfile():
                handle = archive.extractfile(member)
                if handle is not None:
                    yield member.name, handle.read()


def _look(data: bytes, forms, parts, way: str, depth: int, problems: list[str]) -> list[str]:
    found = [way + name for name in _found_in(data, forms, parts)]
    if depth == 0:
        kind = _begins_packed(data)
        if kind:
            problems.append(f"{way or './'}: begins as {kind}, below the layers read")
        return found
    for offset, inner, whole in _gzip_members(data, way, problems):
        cut = "" if whole else "(cut)"
        found += _look(inner, forms, parts, f"{way}gzip@{offset}{cut}/", depth - 1, problems)
    for kind, entries in (("zip", _zip_entries), ("tar", _tar_entries)):
        try:
            for name, inner in entries(data):
                found += _look(inner, forms, parts, f"{way}{kind}:{name}/", depth - 1, problems)
        except _OPEN_ERRORS as exc:
            problems.append(f"{way}{kind}: {type(exc).__name__}: {exc}")
    return found


def _read(path: Path) -> bytes:
    return path.read_bytes()


def files_holding(folder: Path, text: str, *, layers: int = LAYERS) -> Holding:
    """Every regular file below *folder* that holds *text* in any form, and how.

    It cannot see a text taken apart into words and stored word by word, as a
    word index stores it, nor one compressed or encoded in a way it does not know,
    nor the first of two zips one behind the other in one file (only the last is
    opened), nor the text in capitals, nor attributes a system keeps beside a file.
    """
    if (len(text) + 1) // 2 < SHORTEST_PART:
        raise ValueError(
            f"files_holding needs a text of at least {2 * SHORTEST_PART - 1} letters, got {len(text)}: "
            f"half of it is what a cut leaves, and fewer than {SHORTEST_PART} letters prove nothing"
        )
    folder = Path(folder)
    forms = _forms(text)
    parts = _parts(forms)
    # A system may keep an accented letter in a name as the letter and a mark after it.
    decomposed = unicodedata.normalize("NFD", text)
    name_forms = forms + [(f"nfd-{form}", needles) for form, needles in _forms(decomposed) if decomposed != text]
    name_parts = _parts(name_forms)
    holding = Holding()
    if not folder.is_dir():
        holding.unreadable["."] = f"not a folder: {folder}"
        return holding

    def _walk_error(exc: OSError) -> None:
        where = Path(exc.filename) if exc.filename else folder
        holding.unreadable[_relative(where, folder)] = f"{type(exc).__name__}: {exc}"

    for top, dirs, files in os.walk(folder, onerror=_walk_error):
        dirs.sort()
        for name in (*dirs, *files):
            named = _found_in(os.fsencode(name), name_forms, name_parts)
            if named:
                holding[_relative(Path(top) / name, folder)] = tuple(f"name:{form}" for form in named)
        # os.walk lists a link to a folder among the folders and does not go in.
        holding.links += [_relative(Path(top) / name, folder) for name in dirs if (Path(top) / name).is_symlink()]
        for name in sorted(files):
            path = Path(top) / name
            relative = _relative(path, folder)
            if path.is_symlink():
                holding.links.append(relative)
                continue
            if not path.is_file():
                holding.unreadable[relative] = "not a regular file"
                continue
            try:
                data = _read(path)
            except OSError as exc:
                holding.unreadable[relative] = f"{type(exc).__name__}: {exc}"
                continue
            holding.files_read += 1
            problems: list[str] = []
            found = _look(data, forms, parts, "", layers, problems)
            if problems:
                holding.unreadable[relative] = "; ".join(problems)
            if found:
                holding[relative] = tuple(dict.fromkeys((*holding.get(relative, ()), *found)))
    return holding


def _relative(path: Path, folder: Path) -> str:
    relative = path.relative_to(folder).as_posix()
    return relative or "."


# ---------------------------------------------------------------------------
# Part 2: a made-up store
# ---------------------------------------------------------------------------

SESSION_ID = "0b5e7a1c-2d4f-4a6b-8c9d-0e1f2a3b4c5d"
HARMLESS_WORD = "zucchini plant"
# Where else the text may go, besides the session; each names the step that carries it.
ALSO_IN = {"search": "search", "fact": "save", "journal": "journal"}

_TOPIC = [
    ("When should I plant tomatoes?", "After the last frost, when the soil is warm."),
    ("How deep do the seeds go?", "About a quarter inch for tomato seeds."),
    ("Do zucchini need much room?", "Yes, give each zucchini plant about a metre."),
    ("How often should I water?", "Deeply, twice a week, more in a heat wave."),
    ("Is mulch worth it?", "Straw mulch keeps the soil damp and cool."),
    ("What about basil?", "Basil likes sun and pinching off the flowers."),
    ("Can beans follow peas?", "They can; both like a sunny bed."),
    ("Which compost is best?", "Leaf mould and kitchen scraps, well turned."),
    ("When do I pick zucchini?", "Small, about the length of your hand."),
    ("Do slugs eat lettuce?", "They do; a ring of grit slows them down."),
    ("Should I stake tomatoes?", "Stake or cage them before they sprawl."),
]
# The text goes in this user turn and the reply that follows it.
_TEXT_TURN = 5

_COMMAND = (sys.executable, "-m", "synapt.cli", "recall")
_TIMEOUT = 300


@dataclass
class Step:
    name: str
    argv: list[str]
    returncode: int
    stdout: str
    stderr: str
    # What went in on stdin, if anything.
    stdin: str | None = None


@dataclass
class Store:
    folder: Path
    home: Path
    project: Path
    store: Path = Path()
    session_folders: list[Path] = field(default_factory=list)
    steps: list[Step] = field(default_factory=list)

    def env(self, extra: dict[str, str] | None = None) -> dict[str, str]:
        env = {k: v for k, v in os.environ.items() if k not in AMBIENT_PROCESS_ENV_VARS}
        # The test harness points the room map at nothing; its real default is under HOME.
        env.pop("SYNAPT_ROOM_MAP", None)
        env["HOME"] = str(self.home)
        env["USERPROFILE"] = str(self.home)
        env["HF_HUB_OFFLINE"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        env.update(extra or {})
        return env


class StoreOutsideFolder(AssertionError):
    """recall would put the store or the sessions outside the made-up folder."""


def _run(store: Store, name: str, argv: list[str], extra_env, said: str | None = None) -> Step:
    done = subprocess.run(
        argv, cwd=store.project, env=store.env(extra_env), capture_output=True,
        timeout=_TIMEOUT, input=said or "", encoding="utf-8", errors="replace",
    )
    step = Step(name, argv, done.returncode, done.stdout, done.stderr, said)
    store.steps.append(step)
    return step


_WHERE = (
    "import json; from synapt.recall import core; "
    "print(json.dumps({'store': str(core.project_data_dir()), "
    "'sessions': [str(p) for p in core.claude_project_folders()], "
    "'roots': [str(p) for p in core.claude_projects_roots()]}))"
)

_SAVE = (
    "import sys; from synapt.recall.server import recall_save; "
    "reply = recall_save(content=sys.stdin.read()); print(reply); "
    "sys.exit(0 if reply.startswith('Knowledge node ') else 1)"
)


def _inside(path: Path, folder: Path) -> bool:
    try:
        Path(path).resolve().relative_to(folder.resolve())
        return True
    except ValueError:
        return False


def _ask_where(store: Store, extra_env) -> None:
    step = _run(store, "where", [sys.executable, "-c", _WHERE], extra_env)
    if step.returncode != 0:
        raise StoreOutsideFolder(f"recall could not say where its store is: {step.stderr.strip()}")
    where = json.loads(step.stdout.strip().splitlines()[-1])
    store.store = Path(where["store"])
    store.session_folders = [Path(p) for p in where["sessions"]]
    outside = [p for p in [where["store"], *where["sessions"], *where["roots"]] if not _inside(Path(p), store.folder)]
    if outside or not store.session_folders:
        raise StoreOutsideFolder(f"outside {store.folder}: {outside or 'no session folder'}")


def _session_lines(text: str) -> list[str]:
    turns = list(_TOPIC)
    turns.insert(_TEXT_TURN, (f"Please keep this label for the shed: {text}", f"Kept. The shed label reads {text}."))
    lines = []
    parent = None
    for n, (asked, answered) in enumerate(turns):
        for role, said in (("user", asked), ("assistant", answered)):
            uuid = f"{role[0]}{n:04d}-0000-4000-8000-000000000000"
            when = f"2026-03-01T10:{n:02d}:{0 if role == 'user' else 30:02d}Z"
            content = said if role == "user" else [{"type": "text", "text": said}]
            lines.append(json.dumps({
                "type": role, "uuid": uuid, "parentUuid": parent, "timestamp": when,
                "sessionId": SESSION_ID, "cwd": "", "message": {"role": role, "content": content},
            }))
            parent = uuid
    return lines


def _write_session(store: Store, text: str) -> Path:
    folder = store.session_folders[0]
    folder.mkdir(parents=True, exist_ok=True)
    session = folder / f"{SESSION_ID}.jsonl"
    lines = [line.replace('"cwd": ""', f'"cwd": {json.dumps(str(store.project))}') for line in _session_lines(text)]
    # Bytes, so Windows writes "\n" and not "\r\n".
    session.write_bytes(("\n".join(lines) + "\n").encode("utf-8"))
    return session


def _check_also_in(also_in) -> None:
    # A bare string is refused too: "fact" would otherwise read as four letters.
    if isinstance(also_in, str) or not set(also_in) <= set(ALSO_IN):
        raise ValueError(f"also_in takes names from {tuple(ALSO_IN)}, not {also_in!r}")


def store_steps(folder: Path, text: str, *, also_in: tuple[str, ...] = (),
                extra_env: dict[str, str] | None = None):
    """Build a made-up store below *folder*, yielding the Store after each command.

    Stop iterating to stop after any step. The first value is yielded once
    recall has said where the store is and the session is written, before any
    command runs. *also_in* names where else *text* goes: "search" searches for
    it, "fact" saves it in a fact, "journal" writes it in the journal entry.
    *extra_env* exists for the guard's own row.
    """
    _check_also_in(also_in)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    store = Store(folder=folder, home=folder / "home", project=folder / "project")
    store.home.mkdir(exist_ok=True)
    store.project.mkdir(exist_ok=True)
    _ask_where(store, extra_env)
    _write_session(store, text)
    yield store
    remote = folder / "pack-remote"
    remote.mkdir(exist_ok=True)
    fact = "Tomatoes in the shed bed need a stake before June."
    done = "planned the beds"
    commands = [
        ("build", [*_COMMAND, "build", "--no-embeddings"]),
        ("search", [*_COMMAND, "search", text if "search" in also_in else HARMLESS_WORD]),
        ("save", [sys.executable, "-c", _SAVE], f"{fact} The shed label reads {text}." if "fact" in also_in else fact),
        ("journal", [*_COMMAND, "journal", "--write", "--focus", "garden plan",
                     "--done", f"{done} and wrote the shed label {text}" if "journal" in also_in else done,
                     "--next", "buy stakes"]),
        ("pack", [*_COMMAND, "pack"]),
        ("split", [*_COMMAND, "split"]),
        ("build-again", [*_COMMAND, "build", "--no-embeddings"]),
        ("export", [*_COMMAND, "export", str(folder / "garden.synapt-archive")]),
        ("pack-push", [*_COMMAND, "pack", "push", str(remote)]),
    ]
    for name, argv, *said in commands:
        _run(store, name, argv, extra_env, *said)
        yield store


STEP_NAMES = ("build", "search", "save", "journal", "pack", "split", "build-again", "export", "pack-push")


def made_up_store(folder: Path, text: str, *, also_in: tuple[str, ...] = (), stop_after: str | None = None,
                  extra_env: dict[str, str] | None = None) -> Store:
    """The whole store (or up to and including *stop_after*); see ``store_steps``."""
    if stop_after is not None and stop_after not in STEP_NAMES:
        raise ValueError(f"no step {stop_after!r}; steps are {STEP_NAMES}")
    _check_also_in(also_in)
    store = None
    for store in store_steps(folder, text, also_in=also_in, extra_env=extra_env):
        if store.steps and store.steps[-1].name == stop_after:
            break
    return store

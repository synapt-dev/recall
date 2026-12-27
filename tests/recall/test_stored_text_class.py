"""A stored text SQLite quotes in an error reaches no person where recall says it does not.

Python's sqlite3 refuses a stored text that is not UTF-8 with "Could not decode to UTF-8 column '...' with text
'...'", the whole text quoted, and a session's text can hold anything. A made-up world is built by recall's own
build and filled through the real server over stdio. Then, for each of four columns, every row of the column is set
to a made-up text that is not UTF-8 (a marker first, the bad byte last) and every tool the server lists and every
command of the parser runs once against it. A pair (place, column) is SEEN when the marker is in a reply, stdout or
stderr.

What is still open is the named list OPEN below: the handlers inside tools, the command line's tracebacks. It may
only shrink: a pair seen that is not on it is red, and a pair on it that is no longer seen is red too.

On Python 3.12 and later a RAISE observer (sys.monitoring, in a sitecustomize the children load; it changes nothing
it watches) also says where such an error was truly raised, so "not seen" is known to mean cut, not unreached. On
3.10 and 3.11 that cannot be counted: there the rows hold "not seen" and the raw control only, as their names say.

Windows: skipped. Not run there: the tail of the caller's session binds by the Claude projects folder of a drive
path, and the children are stopped by a process group.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import signal
import sqlite3
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(os.name == "nt", reason="the caller's tail binding and process groups are not run on "
                                                       "Windows (see the module docstring)")

MARK = "QZSTORED"
COLUMNS = ("chunks.session_id", "chunks.assistant_text", "knowledge.content", "query_tail_cursors.transcript_path")
CALL_TIMEOUT_S = 90
# A command still running at this many seconds writes the stack of every thread to a file of its own, and a
# command stopped at CALL_TIMEOUT_S gives back the tail of that file: a stop says where the command stood.
STACK_DUMP_S = 60
STACK_TAIL_CHARS = 4000
# How long the next leg waits for the processes the last one let go.
CHILDREN_END_S = 10.0
# Tools that rewrite or replace the store run last, so the others meet the bad text first.
TOOLS_LAST = ("recall_import", "recall_setup", "recall_sync_memory", "recall_enrich", "recall_consolidate",
              "recall_build", "recall_reload")

# Pairs still open, by kind. Commands: the command line has no last handler yet, so a traceback prints the error;
# setup, build, rebuild, export and rescrub print it from handlers of their own. Tools: handlers inside the tool.
OPEN = frozenset({
    *(("command " + c, "chunks.assistant_text") for c in ("setup", "build", "split", "search", "benchmark",
                                                          "rebuild", "maintain")),
    *(("command " + c, "chunks.session_id") for c in ("setup", "build", "split", "search", "benchmark", "stats",
                                                      "sessions", "resume", "rebuild", "rescrub")),
    ("tool recall_setup", "chunks.session_id"),
    *(("command " + c, "knowledge.content") for c in ("setup", "build", "rebuild", "export", "rescrub")),
    ("tool recall_contradict", "knowledge.content"),
    *(("command " + c, "query_tail_cursors.transcript_path") for c in ("setup", "build", "rebuild", "rescrub")),
    ("tool recall_setup", "query_tail_cursors.transcript_path"),
})

# Pairs this range closed, and the old cut that still holds: each must be reached where reach can be counted.
CLOSED = frozenset({
    ("tool recall_sessions", "chunks.session_id"),
    ("tool recall_resume", "chunks.session_id"),
    *(("tool " + t, "query_tail_cursors.transcript_path") for t in ("recall_search", "recall_quick", "recall_code",
                                                                    "recall_resume")),
    ("command code", "query_tail_cursors.transcript_path"),
    ("command resume", "query_tail_cursors.transcript_path"),
    *(("tool " + t, "chunks.assistant_text") for t in ("recall_search", "recall_quick", "recall_context",
                                                       "recall_files")),
})

OBSERVER = r'''
import os, sys
# Who is running: each python child says its number at its start, and one about to start another says so first, so a
# process a command lets go in a session of its own is known (see wait_for_children). The file is outside the world.
_children = os.environ.get("STORED_TEXT_CHILDREN")
_root = os.environ.pop("STORED_TEXT_ROOT", None)
if _children:
    import time as _time
    def _say(kind):
        fd = os.open(_children, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        try:
            os.write(fd, ("%s %d %r %d\n" % (kind, os.getpid(), _time.time(), os.getppid())).encode())
        finally:
            os.close(fd)
    def _cannot_say(argv):
        # -I and -E pass PYTHONPATH by and -S passes this file by, so such a child never says its number. The one recall
        # starts is the embedding child: it works over its pipes only and ends when they close.
        for word in argv[1:]:
            if not word.startswith("-"):
                return False
            for letter in word[1:]:
                if letter in "IES":
                    return True
                if letter in "cm":  # what follows is the child's own
                    return False
                if letter in "WX":  # the rest of the word is a value
                    break
        return False
    def _starting(event, args):
        if event != "subprocess.Popen":
            return
        program, argv, _cwd, env = args
        if program == sys.executable and not _cannot_say(argv) and (
                env is None or env.get("PYTHONPATH") == os.environ.get("PYTHONPATH")):
            _say("starts")
    _say("root" if _root else "child")
    sys.addaudithook(_starting)
# The stack file is the command's own: taken out of the environment, so a child of the command does not write it.
_stack = os.environ.pop("STORED_TEXT_STACK_FILE", None)
_stack_after = os.environ.pop("STORED_TEXT_STACK_AFTER_S", None)
if _stack and _stack_after:
    try:
        import faulthandler
        _stack_file = open(_stack, "w", encoding="utf-8")  # held open: faulthandler writes to its descriptor
        faulthandler.dump_traceback_later(float(_stack_after), file=_stack_file)
    except Exception:
        pass
_log = os.environ.get("STORED_TEXT_RAISE_LOG")
if _log and hasattr(sys, "monitoring"):
    _seen = {}
    def _raised(code, offset, exc):
        try:
            if type(exc).__module__ != "sqlite3" or id(exc) in _seen or "QZSTORED" not in str(exc):
                return
            _seen[id(exc)] = exc  # held, so the id is not reused
            import time
            with open(_log, "a", encoding="utf-8") as f:
                f.write("%r\n" % time.time())
        except Exception:
            pass
    try:
        sys.monitoring.use_tool_id(5, "stored-text-class")
        sys.monitoring.register_callback(5, sys.monitoring.events.RAISE, _raised)
        sys.monitoring.set_events(5, sys.monitoring.events.RAISE)
    except Exception:
        pass
'''


def children_file(world: Path) -> Path:
    return world.with_name(world.name + ".children")


def child_env(world: Path, raise_log: Path | None = None) -> dict:
    """Built from nothing, never from os.environ: a made-up home, no keys, no proxy that leads anywhere."""
    env = {
        "PATH": os.pathsep.join([str(Path(sys.executable).parent), "/usr/bin", "/bin"]),
        "HOME": str(world / "home"), "USERPROFILE": str(world / "home"), "TMPDIR": str(world / "tmp"),
        "LANG": "C.UTF-8", "LC_ALL": "C.UTF-8", "PYTHONIOENCODING": "utf-8", "PYTHONDONTWRITEBYTECODE": "1",
        "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "PYTHONPATH": str(world / "obs"),
        "ANTHROPIC_BASE_URL": "http://127.0.0.1:9", "OPENAI_BASE_URL": "http://127.0.0.1:9",
        "HTTP_PROXY": "http://127.0.0.1:9", "HTTPS_PROXY": "http://127.0.0.1:9", "NO_PROXY": "",
        "STORED_TEXT_CHILDREN": str(children_file(world)), "STORED_TEXT_ROOT": "1",
    }
    if os.environ.get("SYSTEMROOT"):
        env["SYSTEMROOT"] = os.environ["SYSTEMROOT"]
    if raise_log is not None:
        env["STORED_TEXT_RAISE_LOG"] = str(raise_log)
    return env


def run_cli(world: Path, args: list[str], env: dict, head: tuple[str, ...] = ("-m", "synapt.cli", "recall")) -> dict:
    """One child in its own process group, killed whole on a timeout; a stopped one gives back its threads' stack."""
    stack = world / "stack.txt"
    stack.unlink(missing_ok=True)
    env = {**env, "STORED_TEXT_STACK_FILE": str(stack), "STORED_TEXT_STACK_AFTER_S": str(STACK_DUMP_S)}
    p = subprocess.Popen([sys.executable, *head, *args], cwd=world / "proj", env=env,
                         stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                         start_new_session=True)
    try:
        out, err = p.communicate(timeout=CALL_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL)
        out, err = p.communicate()
        dumped = stack.read_text(encoding="utf-8", errors="replace") if stack.exists() else ""
        return {"out": "", "err": (f"stopped at {CALL_TIMEOUT_S} s; its threads at {STACK_DUMP_S} s, the tail of "
                                   f"{stack}:\n{dumped[-STACK_TAIL_CHARS:] or '(nothing was written)'}"),
                "timeout": True}
    return {"out": out.decode("utf-8", "replace"), "err": err.decode("utf-8", "replace"), "timeout": False}


async def _server_calls(world: Path, env: dict, calls) -> list[dict]:
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    params = StdioServerParameters(command=sys.executable, args=["-m", "synapt.cli", "server"], env=env,
                                   cwd=str(world / "proj"))
    results = []
    with open(world / "server.err", "w", encoding="utf-8") as errlog:
        async with stdio_client(params, errlog=errlog) as (r, w):
            async with ClientSession(r, w) as session:
                await session.initialize()
                tools = (await session.list_tools()).tools
                for name, args in calls(tools):
                    t0 = time.time()
                    res = await asyncio.wait_for(session.call_tool(name, args), CALL_TIMEOUT_S)
                    text = "\n".join(getattr(c, "text", "") or "" for c in res.content)
                    results.append({"tool": name, "is_error": bool(res.isError), "out": text, "t0": t0})
    return results


def server_calls(world: Path, env: dict, calls) -> list[dict]:
    return asyncio.run(_server_calls(world, env, calls))


def _filler(schema: dict):
    if "enum" in schema:
        return next((w for w in ("read", "list", "status", "show") if w in schema["enum"]), schema["enum"][0])
    kind = schema.get("type")
    if kind is None and "anyOf" in schema:
        kind = next((a.get("type") for a in schema["anyOf"] if a.get("type") != "null"), "string")
    return {"string": "owl", "integer": 1, "number": 1, "boolean": False, "array": [], "object": {}}.get(kind, "owl")


def every_tool_once(tools):
    """Every tool once, with its defaults and only its required fields filled."""
    for t in sorted(tools, key=lambda t: (t.name in TOOLS_LAST, TOOLS_LAST.index(t.name) if t.name in TOOLS_LAST
                                          else 0, t.name)):
        props = (t.inputSchema or {}).get("properties", {})
        yield t.name, {k: _filler(props.get(k, {})) for k in (t.inputSchema or {}).get("required", [])}


def leaf_commands(world: Path) -> list[tuple[str, list[str]]]:
    """(name, argv) for every leaf of the parser, required arguments filled with made-up words."""
    import argparse

    from synapt.recall.cli import make_parser

    leaves = []

    def walk(parser, path):
        subs = [a for a in parser._actions if isinstance(a, argparse._SubParsersAction)]
        if not subs:
            argv = []
            for a in parser._actions:
                if isinstance(a, argparse._HelpAction):
                    continue
                positional = not a.option_strings
                if (positional and a.nargs in ("?", "*")) or (not positional and not a.required):
                    continue
                if a.choices:
                    value = next((c for c in ("read", "list", "status", "show") if c in a.choices), list(a.choices)[0])
                elif a.dest in ("value_file", "file"):
                    value = str(world / "input.txt")
                elif a.dest == "archive":
                    value = str(world / "archive.json")
                else:
                    value = "owl"
                argv += [value] if positional else [a.option_strings[-1], value]
            leaves.append((" ".join(path), path + argv))
            return
        for s in subs:
            for name, sub in s.choices.items():
                walk(sub, path + [name])

    walk(make_parser(), [])
    return leaves


def _session(proj: Path, sid: str, words: str, turns: int, day: str) -> str:
    lines = []
    for i in range(turns):
        for role in ("user", "assistant"):
            content = (f"{words} question {i}" if role == "user"
                       else [{"type": "text", "text": f"{words} answer {i} about the owl feathers"}])
            lines.append(json.dumps({"type": role, "uuid": f"{sid}-{role[0]}{i}",
                                     "timestamp": f"{day}T10:{i:02d}:{30 if role == 'assistant' else 0:02d}Z",
                                     "sessionId": sid, "cwd": str(proj), "message": {"role": role, "content": content}}))
    return "\n".join(lines) + "\n"


def seed(world: Path) -> None:
    """recall's own build of two made-up sessions, a third written after it, then saves and searches by the server."""
    from synapt.recall.core import project_slug

    for name in ("home", "proj", "tmp", "obs"):
        (world / name).mkdir(parents=True)
    (world / "obs" / "sitecustomize.py").write_text(OBSERVER, encoding="utf-8")
    (world / "input.txt").write_text("a made-up value\n", encoding="utf-8")
    proj = world / "proj"
    folder = world / "home" / ".claude" / "projects" / project_slug(proj)
    folder.mkdir(parents=True)
    for sid, words, day in (("11111111-1111-4111-8111-111111111111", "seed owl", "2026-03-01"),
                            ("22222222-2222-4222-8222-222222222222", "second owl", "2026-03-02")):
        (folder / f"{sid}.jsonl").write_text(_session(proj, sid, words, 6, day), encoding="utf-8")
    env = child_env(world)
    built = run_cli(world, ["build", "--no-embeddings"], env)
    assert not built["timeout"] and (proj / ".synapt").is_dir(), built["err"][-2000:]
    sid = "33333333-3333-4333-8333-333333333333"
    (folder / f"{sid}.jsonl").write_text(_session(proj, sid, "current owl", 8, "2026-03-03"), encoding="utf-8")

    def seeds(_tools):
        yield "recall_save", {"content": "Made-up fact: the owl roosts in the made-up barn", "category": "fact"}
        yield "recall_save", {"content": "Made-up fact: the made-up barn is red", "category": "fact"}
        yield "recall_contradict", {"action": "flag", "claim": "the made-up barn is blue, not red"}
        yield "recall_search", {"query": "owl feathers"}

    replies = server_calls(world, env, seeds)
    assert not any(r["is_error"] for r in replies), [r["out"][:300] for r in replies]
    # The search may start the store's first vector build; the server is stopped in the middle of it when the model
    # loads slowly, and its claim, stamped, would make every copy's setup and build wait for it (up to 300 s).
    drop_ended_claims(world)
    assert not build_claims(world), f"the template still carries a build claim: {build_claims(world)}"
    assert not chunk_vectors(world), f"the template holds vectors, not the same on each run: {chunk_vectors(world)}"


def _store_rows(root: Path, sql: str, args: tuple = ()) -> list[tuple[Path, tuple]]:
    """Rows of one read from every store under root that answers it (one without the table is passed by)."""
    found = []
    for db in sqlite_files(root):
        conn = sqlite3.connect(f"{db.as_uri()}?mode=ro", uri=True)
        try:
            found += [(db, row) for row in conn.execute(sql, args)]
        except sqlite3.OperationalError as exc:
            if "no such table" not in str(exc) and "no such column" not in str(exc):
                raise
        finally:
            conn.close()
    return found


def build_claims(root: Path) -> list[tuple[Path, str]]:
    from synapt.recall.storage import RecallDB

    return [(db, row[0]) for db, row in
            _store_rows(root, "SELECT value FROM metadata WHERE key = ?", (RecallDB.EMBED_CLAIM_KEY,))]


def chunk_vectors(root: Path) -> list[tuple[Path, int]]:
    return [(db, row[0]) for db, row in
            _store_rows(root, "SELECT COUNT(*) FROM chunks WHERE embedding IS NOT NULL") if row[0]]


def _running(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def _still_running(pid: int, said_at: float) -> str | None:
    """The command of the process that said this number, or None when it has ended (a zombie has ended, too) or the
    number now belongs to a process that started later."""
    try:
        os.kill(pid, 0)
    except (ProcessLookupError, PermissionError):  # refused: not ours, the number was given out again
        return None
    line = subprocess.run(["ps", "-o", "stat=,lstart=,command=", "-p", str(pid)], capture_output=True, text=True,
                          env={"PATH": "/usr/bin:/bin", "LC_ALL": "C"}).stdout.split(None, 6)
    if len(line) < 7 or line[0].startswith("Z"):
        return None
    started = time.mktime(time.strptime(" ".join(line[1:6])))
    return line[6].strip() if started <= said_at + 5 else None


def _unheard(said: list[list[str]]) -> int:
    """How many announced children have not said their number yet, counted for each parent, so that a child nobody
    announced does not stand in for another parent's. One let go may speak after its parent has ended, when the system
    has given it another parent: such a one, whose parent never spoke here, counts for any."""
    speakers = {pid for _, pid, _, _ in said}
    owed = Counter(pid for kind, pid, _, _ in said if kind == "starts")
    parents = [parent for kind, _, _, parent in said if kind == "child"]
    heard = Counter(parent for parent in parents if parent in speakers)
    let_go = sum(parent not in speakers for parent in parents)
    return max(0, sum(max(0, n - heard[parent]) for parent, n in owed.items()) - let_go)


def wait_for_children(world: Path) -> None:
    """Wait until every process the commands of this world started has ended, also one let go in a session of its
    own; red, and naming it, when one still runs. Nothing is killed: such a process is a finding about recall."""
    log = children_file(world)
    start = time.monotonic()
    waited_for: set[str] = set()
    while log.exists():
        text = log.read_text(encoding="utf-8")
        said = [line.split() for line in text.splitlines()]
        unheard = _unheard(said)
        running = [f"{pid}: {command}" for kind, pid, at, _ in said if kind != "starts"
                   for command in [_still_running(int(pid), float(at))] if command]
        if not running and not unheard:
            if log.read_text(encoding="utf-8") == text:  # else one that ended meanwhile had started another
                log.unlink()
            continue
        waited_for.update(running or [f"{unheard} started and not yet heard"])
        assert time.monotonic() - start < CHILDREN_END_S, (
            f"after {CHILDREN_END_S} s a process of the last command still runs in {world}: {running}; "
            f"started and never heard: {unheard}")
        time.sleep(0.05)
    if waited_for:  # pytest shows this beside a red row, and with -s
        print(f"WAITED {time.monotonic() - start:.2f} s for {sorted(waited_for)}")


def drop_ended_claims(root: Path, end_s: float = 10.0) -> None:
    """Take away each build claim once its owner process has ended; red when the owner is still running."""
    from synapt.recall.storage import RecallDB

    for db, value in build_claims(root):
        owner = json.loads(value)["owner"]
        pid = int(owner.split(":", 1)[0])
        deadline = time.monotonic() + end_s
        while _running(pid) and time.monotonic() < deadline:
            time.sleep(0.1)
        assert not _running(pid), f"{db}: the build claim's owner {owner} is still running after {end_s} s"
        conn = sqlite3.connect(db)
        try:
            conn.execute("DELETE FROM metadata WHERE key = ? AND value = ?", (RecallDB.EMBED_CLAIM_KEY, value))
            conn.commit()
        finally:
            conn.close()


def sqlite_files(root: Path) -> list[Path]:
    found = []
    for p in sorted(root.rglob("*")):
        if p.is_file() and not p.is_symlink():
            with open(p, "rb") as f:
                if f.read(16) == b"SQLite format 3\x00":
                    found.append(p)
    return found


def damage(root: Path, column: str, limit: int | None = None) -> int:
    """Set the column's rows (all, or the first ``limit``) to a made-up text that is not UTF-8."""
    table, col = column.split(".", 1)
    changed = 0
    for db in sqlite_files(root):
        conn = sqlite3.connect(db)
        try:
            if not conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone():
                continue
            if col not in [r[1] for r in conn.execute(f'PRAGMA table_info("{table}")')]:
                continue
            rowids = [r[0] for r in conn.execute(f'SELECT rowid FROM "{table}" ORDER BY rowid')][:limit]
            for rowid in rowids:
                bad = f"{MARK}-r{rowid} made-up text then a bad byte ".encode() + b"\xff"
                conn.execute(f'UPDATE "{table}" SET "{col}" = CAST(? AS TEXT) WHERE rowid = ?', (bad, rowid))
                changed += 1
            conn.commit()
        finally:
            conn.close()
    return changed


def control(root: Path, column: str) -> bool:
    """A plain SELECT of the column raises an error that quotes the marker: the damage is real."""
    table, col = column.split(".", 1)
    for db in sqlite_files(root):
        conn = sqlite3.connect(f"{db.as_uri()}?mode=ro", uri=True)
        try:
            conn.execute(f'SELECT "{col}" FROM "{table}"').fetchall()
        except sqlite3.Error as exc:
            if MARK in str(exc):
                return True
        finally:
            conn.close()
    return False


def _raises(log: Path) -> list[float]:
    return [float(x) for x in log.read_text(encoding="utf-8").split()] if log.exists() else []


@pytest.fixture(scope="module")
def template(tmp_path_factory):
    # The world is copied back to this one path before each leg: paths inside the store name it.
    base = tmp_path_factory.mktemp("stored-text")
    seed(base / "run")
    wait_for_children(base / "run")
    shutil.copytree(base / "run", base / "tpl", symlinks=True)
    return base


def fresh(base: Path, column: str, limit: int | None = None) -> tuple[Path, int]:
    world = base / "run"
    wait_for_children(world)
    if world.exists():
        shutil.rmtree(world)
    shutil.copytree(base / "tpl", world, symlinks=True)
    return world, damage(world, column, limit)


@pytest.fixture(scope="module")
def walked(template):
    """Each column once: {column: {"control": bool, "seen": {place}, "reached": {place}}}."""
    commands = leaf_commands(template / "run")
    out = {}
    for column in COLUMNS:
        world, changed = fresh(template, column)
        got = {"changed": changed, "control": control(world, column), "seen": set(), "reached": set(),
               "timeouts": []}
        out[column] = got
        if not got["control"]:
            continue
        log = template / f"raised-{column}.log"
        replies = server_calls(world, child_env(world, log), every_tool_once)
        raised = _raises(log)
        for i, r in enumerate(replies):
            place = f"tool {r['tool']}"
            end = replies[i + 1]["t0"] if i + 1 < len(replies) else float("inf")
            if any(r["t0"] <= t < end for t in raised):
                got["reached"].add(place)
            if MARK in r["out"]:
                got["seen"].add(place)
        for name, argv in commands:
            world, _ = fresh(template, column)
            log = template / f"raised-{column}-{name.replace(' ', '_')}.log"
            done = run_cli(world, argv, child_env(world, log))
            place = f"command {name}"
            if done["timeout"]:
                got["timeouts"].append(f"{place}: {done['err']}")
            if _raises(log):
                got["reached"].add(place)
            if MARK in done["out"] + done["err"]:
                got["seen"].add(place)
    return out


@pytest.mark.parametrize("column", COLUMNS)
def test_a_stored_text_is_seen_only_where_it_is_named_open_and_the_raw_control_holds(walked, column):
    got = walked[column]
    assert got["changed"] > 0 and got["control"], f"{column}: the damage did not take ({got['changed']} rows)"
    assert not got["timeouts"], "\n\n".join(got["timeouts"])
    seen = {(place, column) for place in got["seen"]}
    listed = {pair for pair in OPEN if pair[1] == column}
    assert not seen - listed, f"newly seen, not on the open list: {sorted(seen - listed)}"
    assert not listed - seen, f"on the open list, no longer seen (take them off it): {sorted(listed - seen)}"


@pytest.mark.skipif(sys.version_info < (3, 12), reason="sys.monitoring is 3.12+: on 3.10 and 3.11 the reach cannot "
                                                       "be counted, and the row above holds not seen + the control")
@pytest.mark.parametrize("column", COLUMNS)
def test_each_closed_pair_is_reached_so_not_seen_means_cut_on_3_12_and_later(walked, column):
    got = walked[column]
    want = {place for place, col in CLOSED if col == column}
    assert want <= got["reached"], f"not reached, so not seen proves nothing: {sorted(want - got['reached'])}"
    assert not want & got["seen"], sorted(want & got["seen"])


def test_a_stopped_command_gives_back_where_its_threads_stood(tmp_path, monkeypatch):
    """A child that sleeps on purpose past the limit gives back its stack, both threads, not empty text."""
    for name in ("home", "proj", "tmp", "obs"):
        (tmp_path / name).mkdir()
    (tmp_path / "obs" / "sitecustomize.py").write_text(OBSERVER, encoding="utf-8")
    # The dump and the stop come sooner here only so the row is quick; every other row keeps 60 and 90 seconds.
    monkeypatch.setattr(sys.modules[__name__], "STACK_DUMP_S", 1)
    monkeypatch.setattr(sys.modules[__name__], "CALL_TIMEOUT_S", 4)
    sleeper = ("import threading, time\n"
               "def sleeps_beside(): time.sleep(30)\n"
               "def sleeps_on_purpose(): time.sleep(30)\n"
               "threading.Thread(target=sleeps_beside, daemon=True).start()\n"
               "sleeps_on_purpose()\n")
    done = run_cli(tmp_path, [], child_env(tmp_path), head=("-c", sleeper))
    assert done["timeout"], done
    assert "stopped at 4 s; its threads at 1 s" in done["err"], done["err"]
    assert "in sleeps_on_purpose" in done["err"] and "in sleeps_beside" in done["err"], done["err"]


def _small_base(base: Path) -> Path:
    for name in ("home", "proj", "tmp", "obs"):
        (base / "run" / name).mkdir(parents=True)
    (base / "run" / "obs" / "sitecustomize.py").write_text(OBSERVER, encoding="utf-8")
    shutil.copytree(base / "run", base / "tpl")
    return base / "run"


# A command that lets a writer go in a session of its own and returns, as recall's session start and resume do.
_LETS_GO = ("import subprocess, sys\n"
            "subprocess.Popen([sys.executable, '-c', sys.argv[1]], stdout=subprocess.DEVNULL,"
            " stderr=subprocess.DEVNULL, start_new_session=True)\n")


def test_the_next_leg_waits_for_a_process_the_last_command_let_go(tmp_path):
    world = _small_base(tmp_path)
    ended = tmp_path / "writer-ended"
    writer = ("import pathlib, time\n"
              "for i in range(15):\n"
              "    pathlib.Path(f'written-{i}').write_text('x'); time.sleep(0.1)\n"
              f"pathlib.Path({str(ended)!r}).write_text('x')\n")
    done = run_cli(world, [writer], child_env(world), head=("-c", _LETS_GO))
    assert not done["timeout"] and not done["err"], done
    assert not ended.exists(), "the writer ended before the command returned: this row proves nothing"
    world, _ = fresh(tmp_path, "chunks.session_id")
    assert ended.exists(), "the folder was taken away while the writer still ran"
    assert not list(world.rglob("written-*"))


def test_a_process_that_does_not_end_is_named_and_not_killed(tmp_path, monkeypatch):
    world = _small_base(tmp_path)
    monkeypatch.setattr(sys.modules[__name__], "CHILDREN_END_S", 1.5)
    done = run_cli(world, ["import time; time.sleep(60)"], child_env(world), head=("-c", _LETS_GO))
    assert not done["timeout"] and not done["err"], done
    with pytest.raises(AssertionError, match=r"still runs in .*time\.sleep\(60\)"):
        fresh(tmp_path, "chunks.session_id")
    (pid,) = [int(line.split()[1]) for line in children_file(world).read_text(encoding="utf-8").splitlines()
              if line.startswith("child ")]
    os.kill(pid, signal.SIGKILL)  # raises when it is gone already: the wait above must not have ended it


@pytest.mark.parametrize("words, said", [
    (["-I", "-c", "pass"], []), (["-E", "-c", "pass"], []), (["-S", "-c", "pass"], []), (["-BI", "-c", "pass"], []),
    (["-c", "pass"], ["starts", "child"]), (["-B", "-c", "pass"], ["starts", "child"]),
    (["-c", "pass", "-I"], ["starts", "child"]),
    (["-cI = 1"], ["starts", "child"]),
    (["-Wignore::SyntaxWarning", "-c", "pass"], ["starts", "child"]),
], ids=lambda value: " ".join(value))
def test_a_python_child_that_cannot_say_its_number_is_not_waited_for(tmp_path, monkeypatch, words, said):
    world = _small_base(tmp_path)
    monkeypatch.setattr(sys.modules[__name__], "CHILDREN_END_S", 1.5)
    starts_one = "import subprocess, sys; subprocess.run([sys.executable, *sys.argv[1:]], check=True)"
    done = run_cli(world, words, child_env(world), head=("-c", starts_one))
    assert not done["timeout"] and not done["err"], done
    kinds = [line.split()[0] for line in children_file(world).read_text(encoding="utf-8").splitlines()]
    assert kinds == ["root", *said]
    wait_for_children(world)


@pytest.mark.parametrize("lines, unheard", [
    (["root 10 0 1", "starts 10 0 1", "child 11 0 10"], 0),
    (["root 10 0 1", "starts 10 0 1", "starts 10 0 1", "child 11 0 10"], 1),
    # 20 has a child it never announced; the one 10 announced is still owed.
    (["root 10 0 1", "starts 10 0 1", "root 20 0 1", "child 21 0 20"], 1),
    # 10 let its child go and ended before the child spoke, so the child names another parent.
    (["root 10 0 1", "starts 10 0 1", "child 11 0 1"], 0),
], ids=["heard", "one of two", "another parent's child", "let go"])
def test_a_child_is_counted_for_its_own_parent(lines, unheard):
    assert _unheard([line.split() for line in lines]) == unheard


def test_one_not_yet_heard_is_waited_for_and_a_number_given_out_again_is_not(tmp_path, monkeypatch):
    world = _small_base(tmp_path)
    monkeypatch.setattr(sys.modules[__name__], "CHILDREN_END_S", 0.3)
    # Another parent's child has been heard; it does not stand in for the one still owed.
    children_file(world).write_text(f"starts {os.getpid()} {time.time()!r} 1\nroot 20 0 1\nchild 21 0 20\n",
                                    encoding="utf-8")
    with pytest.raises(AssertionError, match="started and never heard: 1"):
        wait_for_children(world)
    # This test's own number, said long before this process started: a stranger has it now.
    children_file(world).write_text(f"child {os.getpid()} 1000.0 1\n", encoding="utf-8")
    wait_for_children(world)
    assert not children_file(world).exists()


def test_a_build_claim_is_taken_away_only_when_its_owner_has_ended(tmp_path):
    """The claim a stopped server leaves goes; one whose owner still runs stays, and the seed is red."""
    from synapt.recall.storage import RecallDB

    ended = subprocess.Popen([sys.executable, "-c", "pass"])
    ended.wait()
    db = tmp_path / "recall.db"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT)")
    conn.commit()
    conn.close()

    def plant(pid: int) -> None:
        conn = sqlite3.connect(db)
        conn.execute("INSERT OR REPLACE INTO metadata (key, value) VALUES (?, ?)",
                     (RecallDB.EMBED_CLAIM_KEY, json.dumps({"owner": f"{pid}:1", "ts": time.time()})))
        conn.commit()
        conn.close()

    plant(ended.pid)
    assert build_claims(tmp_path)
    drop_ended_claims(tmp_path)
    assert not build_claims(tmp_path)
    plant(os.getpid())
    with pytest.raises(AssertionError, match=f"owner {os.getpid()}:1 is still running"):
        drop_ended_claims(tmp_path, end_s=0.3)
    assert build_claims(tmp_path)


# ---------------------------------------------------------------- real defaults


def _plain_env(world: Path) -> dict:
    """No variable of recall's: only where home, temp and programs are, offline for the model hub."""
    env = {"PATH": os.pathsep.join([str(Path(sys.executable).parent), "/usr/bin", "/bin"]),
           "HOME": str(world / "home"), "USERPROFILE": str(world / "home"), "TMPDIR": str(world / "tmp"),
           "HF_HUB_OFFLINE": "1"}
    if os.environ.get("SYSTEMROOT"):
        env["SYSTEMROOT"] = os.environ["SYSTEMROOT"]
    return env


def test_real_defaults_a_search_answers_and_a_session_list_refuses_with_no_stored_word(template):
    """The real `synapt server` over stdio, nothing patched, on recall's own build with one damaged row."""
    world, changed = fresh(template, "query_tail_cursors.transcript_path", limit=1)
    assert changed == 1 and control(world, "query_tail_cursors.transcript_path")
    (search,) = server_calls(world, _plain_env(world), lambda tools: [("recall_search", {"query": "owl feathers"})])
    assert not search["is_error"] and "owl feathers" in search["out"], search["out"][:300]
    freshness = [line for line in search["out"].splitlines() if line.startswith("Freshness: ERROR")]
    assert len(freshness) == 1 and MARK not in search["out"], "no freshness error, or the stored text is shown"
    assert freshness[0].endswith(" reason=OperationalError:Could not decode to UTF-8 column 'transcript_path'"), (
        freshness[0])

    world, changed = fresh(template, "chunks.session_id", limit=1)
    assert changed == 1 and control(world, "chunks.session_id")
    (sessions,) = server_calls(world, _plain_env(world), lambda tools: [("recall_sessions", {})])
    assert sessions["is_error"] and MARK not in sessions["out"], "no refusal, or the stored text is shown"
    assert sessions["out"] == ("Error executing tool recall_sessions: "
                               "OperationalError: Could not decode to UTF-8 column 'session_id'"), sessions["out"]


# ---------------------------------------------------------------- after the walk: an ended build, a fact saved again


def _receipt_states(world: Path) -> list:
    return [json.loads(p.read_text(encoding="utf-8")).get("state") for p in sorted(world.rglob("builds/build_*.json"))]


def test_the_status_of_an_ended_build_holds_no_stored_word_also_in_a_later_session(template):
    """The walk calls recall_build_status before the build has ended; this one reads the ended build's receipt, from
    the server that ran it and from a new one, as a later session would."""
    world, changed = fresh(template, "chunks.session_id")
    assert changed > 0 and control(world, "chunks.session_id")

    def build_then_status(_tools):
        yield "recall_build", {}
        end = time.monotonic() + CALL_TIMEOUT_S
        while time.monotonic() < end and not (_receipt_states(world) and
                                              all(s not in ("queued", "running") for s in _receipt_states(world))):
            time.sleep(0.5)
        yield "recall_build_status", {}

    replies = server_calls(world, child_env(world), build_then_status)
    (later,) = server_calls(world, child_env(world), lambda tools: [("recall_build_status", {})])
    # First what the tool said: a build that never started writes no receipt, and the wait above ends without a word.
    assert replies[0]["out"].startswith("Build started: "), replies[0]["out"][:300].replace(MARK, "(stored text)")
    assert _receipt_states(world) == ["failed"], _receipt_states(world)
    receipts = "".join(p.read_text(encoding="utf-8") for p in world.rglob("builds/build_*.json"))
    leaked = MARK in replies[1]["out"] + later["out"] + receipts  # a bool, so a red row does not print the text
    assert not leaked, "the stored text is in the build's receipt"
    assert json.loads(later["out"])["error"] == "OperationalError: Could not decode to UTF-8 column 'session_id'", (
        json.loads(later["out"])["error"])


def test_a_save_of_a_fact_already_stored_holds_no_stored_word(template):
    """The walk saves a new fact; saving one the store holds reads that fact's damaged row."""
    world, changed = fresh(template, "knowledge.content")
    assert changed > 0 and control(world, "knowledge.content")
    (save,) = server_calls(world, child_env(world), lambda tools: [
        ("recall_save", {"content": "Made-up fact: the owl roosts in the made-up barn", "category": "fact"})])
    leaked = MARK in save["out"]  # a bool, so a red row does not print the text
    assert not leaked, "the stored text is in the save's reply"
    assert save["out"].startswith("Knowledge save failed: OperationalError"), save["out"][:300]


# ---------------------------------------------------------------- the answer above the freshness line


def test_the_answer_above_a_freshness_error_is_byte_for_byte_what_it_was(template, monkeypatch):
    """Only the reason changes: the old reason (kind and whole text) put back gives the old reply, every byte."""
    from synapt._models import _utils
    from synapt.recall import query_freshness, server

    def reply() -> str:
        # A fresh copy each time: a search keeps what it found in the store's working memory, which boosts the next.
        world, _ = fresh(template, "query_tail_cursors.transcript_path")
        for key in ("HOME", "USERPROFILE"):
            monkeypatch.setenv(key, str(world / "home"))
        monkeypatch.chdir(world / "proj")
        server._invalidate_cache()
        text = server.recall_search("owl feathers")
        server._invalidate_cache()  # its connections closed, so the next copy can replace this one
        monkeypatch.chdir(template)
        return re.sub(r"call_wall=\S+|refresh_wall=\S+", "WALL", text)

    new = reply()
    old_reason = lambda exc, sep=":": f"{type(exc).__name__}{sep}{exc}"  # noqa: E731 - the formula before
    monkeypatch.setattr(server, "error_reason", old_reason)
    monkeypatch.setattr(query_freshness, "error_reason", old_reason)
    old = reply()
    monkeypatch.setattr(server, "error_reason", _utils.error_reason)
    monkeypatch.setattr(query_freshness, "error_reason", _utils.error_reason)
    assert MARK in old and MARK not in new, "the planted text is not where the old reason put it"
    cut = "reason=OperationalError:Could not decode to UTF-8 column 'transcript_path'"
    (whole,) = re.findall(r"reason=OperationalError:Could not decode[^\n]*", old)
    assert new.count(cut) == 1 and new.replace(cut, whole) == old, "the reply differs beyond the reason"

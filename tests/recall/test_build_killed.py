"""A build killed from outside: no line of it runs, so what is left must say it did not finish.

The kill is real (SIGKILL, in a child running `synapt init`) and lands at a named step, not on a
timer: before the index is saved, where the store holds an empty index, or after it, at grouping.
"""
from __future__ import annotations

import asyncio
import os
import signal
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import synapt.recall
from conftest import assistant_entry, user_text_entry, write_jsonl
from synapt.recall import cli, server
from synapt.recall.core import project_data_dir, project_index_dir, project_slug

BUILD_RUNNING_FILENAME = "build.running"
AWAY_FROM_HOME = ("CLAUDE_CONFIG_DIR", "CODEX_HOME")

# Where there is no SIGKILL (Windows), the child ends itself by TerminateProcess, which also runs no
# `finally`; os.kill with any other signal there is TerminateProcess, and the exit code is that signal.
KILLED_RC = -signal.SIGKILL if hasattr(signal, "SIGKILL") else signal.SIGTERM

NOTHING_SAVED = (
    "The last index build did not finish, so nothing was saved to search yet. Run `synapt init` again to finish it."
)
PART_SAVED = (
    "The last index build did not finish, so this index may be missing recent chats or topic groups. "
    "Run `synapt init` again to finish it."
)
RUNNING = "A build of this index is running now; search again when it has finished."
PICKS_UP = "The last build here did not finish; this one builds on what it left."

KILL_AT = (
    "import os, signal, sys\n"
    "from synapt.recall import clustering, core\n"
    "def killed(*a, **k):\n"
    "    os.kill(os.getpid(), getattr(signal, 'SIGKILL', signal.SIGTERM))\n"
    "if sys.argv[1] == 'before_save':\n"
    "    core.TranscriptIndex._build_bm25 = killed\n"
    "else:\n"
    "    clustering.cluster_chunks = killed\n"
    "sys.argv = ['synapt', 'init', '--no-embeddings']\n"
    "from synapt.cli import main\n"
    "main()\n"
)
RUN = "import sys\nfrom synapt.cli import main\nsys.argv = ['synapt', *sys.argv[1:]]\nmain()\n"
# A command run where the embedding provider is a stand-in (argv[1] is the file it notes each call in) or, for
# argv[1] "-", where none resolves; the machine's own provider never decides the row.
WITH_PROVIDER = (
    "import sys\n"
    "import synapt.recall.embeddings as e\n"
    "from synapt.recall.storage import EMBEDDING_DIM\n"
    "calls = sys.argv[1]\n"
    "class StandIn:\n"
    "    def embed(self, texts):\n"
    "        with open(calls, 'a') as f:\n"
    "            f.write(f'{len(texts)}\\n')\n"
    "        return [[0.5] * EMBEDDING_DIM for _ in texts]\n"
    "    def embed_single(self, text):\n"
    "        return self.embed([text])[0]\n"
    "e.get_embedding_provider = (lambda *a, **k: None) if calls == '-' else (lambda *a, **k: StandIn())\n"
    "sys.argv = ['synapt', *sys.argv[2:]]\n"
    "from synapt.cli import main\n"
    "main()\n"
)


class Project:
    def __init__(self, root: Path):
        self.home = root / "home"
        self.dir = self.home / "proj"
        self.dir.mkdir(parents=True)
        subprocess.run(["git", "init", "-q", str(self.dir)], check=True)
        chats = self.home / ".claude" / "projects" / project_slug(self.dir)
        chats.mkdir(parents=True)
        for s in ("a", "b"):
            entries = []
            for i in range(3):
                entries.append(user_text_entry(f"owl feathers question {i}", uuid=f"{s}-u{i}",
                                               ts=f"2026-03-01T10:0{i}:00Z"))
                entries.append(assistant_entry(text=f"owl feathers answer {i}", uuid=f"{s}-a{i}",
                                               ts=f"2026-03-01T10:0{i}:30Z"))
            for e in entries:
                e["sessionId"] = f"sess-{s}"
            write_jsonl(chats / f"sess-{s}.jsonl", entries)
        (root / "tmp").mkdir()
        # Path.home() reads USERPROFILE on Windows and HOME elsewhere; a chat dir named from outside
        # would send the child away from the made-up home.
        tmp = str(root / "tmp")
        self.env = {
            **{k: v for k, v in os.environ.items() if k not in AWAY_FROM_HOME},
            "HOME": str(self.home), "USERPROFILE": str(self.home),
            "TMPDIR": tmp, "TEMP": tmp, "TMP": tmp, "HF_HUB_OFFLINE": "1",
            "PYTHONPATH": str(Path(synapt.recall.__file__).resolve().parents[2]),
        }
        self.data = project_data_dir(self.dir)

    def be_home(self, monkeypatch) -> None:
        """Make the made-up home this process's home too, as the child's env does."""
        for name in ("HOME", "USERPROFILE"):
            monkeypatch.setenv(name, str(self.home))
        for name in AWAY_FROM_HOME:
            monkeypatch.delenv(name, raising=False)

    def run(self, code: str, *args: str) -> subprocess.CompletedProcess:
        return subprocess.run([sys.executable, "-c", code, *args], cwd=self.dir, env=self.env,
                              capture_output=True, text=True, timeout=300)

    def killed_init(self, at: str) -> None:
        out = self.run(KILL_AT, at)
        assert out.returncode == KILLED_RC, out.stdout + out.stderr

    def search(self, query: str = "owl feathers") -> subprocess.CompletedProcess:
        out = self.run(RUN, "recall", "search", query)
        assert out.returncode == 0, out.stderr
        return out


@pytest.fixture
def project(tmp_path):
    return Project(tmp_path)


def test_a_search_after_an_init_killed_before_its_save_says_nothing_was_saved(project):
    project.killed_init("before_save")
    assert (project_index_dir(project.dir) / "recall.db").exists()  # the empty index a search opens

    for query in ("owl feathers", "zebra"):
        out = project.search(query)
        assert f"No results found. {NOTHING_SAVED}" in out.stdout
        assert "No results found.\n" not in out.stdout


def test_a_search_after_an_init_killed_after_its_save_finds_and_says_it_is_incomplete(project):
    project.killed_init("after_save")

    out = project.search()
    assert "owl feathers answer" in out.stdout
    assert f"Note: {PART_SAVED}" in out.stderr
    assert "No results found" not in out.stdout
    assert f"No results found. {PART_SAVED}" in project.search("zebra").stdout


def test_the_next_init_says_it_picks_up_and_its_finish_ends_the_notice(project):
    project.killed_init("before_save")

    again = project.run(RUN, "init", "--no-embeddings")
    assert again.returncode == 0, again.stderr
    assert PICKS_UP in again.stdout
    assert "Index saved: 8 chunks, 2 sessions" in again.stdout
    assert not (project.data / BUILD_RUNNING_FILENAME).exists()

    out = project.search()
    assert "owl feathers answer" in out.stdout
    assert "did not finish" not in out.stdout + out.stderr
    assert PICKS_UP not in project.run(RUN, "init", "--no-embeddings").stdout


def test_a_build_that_raises_leaves_its_marker(project, monkeypatch):
    def fails(*a, **k):
        assert (project.data / BUILD_RUNNING_FILENAME).exists()
        raise RuntimeError("boom")

    monkeypatch.setattr(cli, "_archive_and_build_locked", fails)
    with pytest.raises(RuntimeError):
        cli._archive_and_build(project.dir, use_embeddings=False)
    assert (project.data / BUILD_RUNNING_FILENAME).exists()
    assert cli.unfinished_build_line(project_index_dir(project.dir)) == NOTHING_SAVED


# `synapt init` stopped for memory at a named step: the step does what the watchdog does (its reason, then the raise).
STOP_AT = (
    "import sys\n"
    "from synapt.recall import cli, clustering, core\n"
    "def stopped(*a, **k):\n"
    "    raise cli.BuildStoppedByPressure('pressure_level=4')\n"
    "cli._PressureWatchdog.stop_reason = lambda self: 'pressure_level=4'\n"
    "if sys.argv[1] == 'before_save':\n"
    "    core.TranscriptIndex._build_bm25 = stopped\n"
    "else:\n"
    "    clustering.cluster_chunks = stopped\n"
    "sys.argv = ['synapt', 'init', '--no-embeddings']\n"
    "from synapt.cli import main\n"
    "main()\n"
)


def test_a_stop_that_cannot_tell_whether_it_saved_leaves_its_marker(project, monkeypatch):
    from synapt.recall import generations

    reads = iter([None])

    def read(index_dir):  # noqa: ANN001
        try:
            return next(reads)
        except StopIteration:
            raise OSError("unreadable") from None

    def stops(*a, **k):
        raise cli.BuildStoppedByPressure("pressure_level=4")

    monkeypatch.setattr(generations, "read_current_generation", read)
    monkeypatch.setattr(cli._PressureWatchdog, "stop_reason", lambda self: "pressure_level=4")
    monkeypatch.setattr(cli, "_archive_and_build_locked", stops)
    phases: list[str] = []
    assert cli._archive_and_build(project.dir, use_embeddings=False, progress=phases.append) is None
    assert phases[-1] == "stopped_unsure_save"
    assert (project.data / BUILD_RUNNING_FILENAME).exists()


@pytest.mark.parametrize("at", ["before_save", "after_save"])
def test_an_init_stopped_for_memory_after_a_kill_keeps_the_notice_until_a_save_stands(project, at):
    project.killed_init("before_save")

    stopped = project.run(STOP_AT, at)
    assert "Build STOPPED mid-run" in stopped.stderr, stopped.stdout + stopped.stderr
    assert (project.data / BUILD_RUNNING_FILENAME).exists() is (at == "before_save")

    out = project.search()
    if at == "before_save":
        assert f"No results found. {NOTHING_SAVED}" in out.stdout
    else:
        assert "owl feathers answer" in out.stdout
        assert "did not finish" not in out.stdout + out.stderr


def test_a_marker_under_a_held_lock_is_a_build_still_running(project):
    project.killed_init("before_save")
    index = project_index_dir(project.dir)
    assert cli.unfinished_build_line(index) == NOTHING_SAVED

    fd = cli._acquire_build_lock(project.data, timeout=0)
    try:
        assert cli.unfinished_build_line(index) == RUNNING
        assert f"No results found. {RUNNING}" in project.search().stdout
    finally:
        cli._release_build_lock(fd)
    assert cli.unfinished_build_line(index) == NOTHING_SAVED


def test_a_running_build_over_a_saved_index_is_not_called_out(project):
    done = project.run(RUN, "init", "--no-embeddings")
    assert done.returncode == 0, done.stderr
    (project.data / BUILD_RUNNING_FILENAME).write_text("pid 1\n")
    fd = cli._acquire_build_lock(project.data, timeout=0)
    try:
        found, missed = project.search(), project.search("zebra")
        assert "owl feathers answer" in found.stdout
        assert "No results found.\n" in missed.stdout
        for out in (found, missed):
            assert RUNNING not in out.stdout + out.stderr
            assert "did not finish" not in out.stdout + out.stderr
    finally:
        cli._release_build_lock(fd)
    assert cli.unfinished_build_line(project_index_dir(project.dir)) == PART_SAVED


@pytest.mark.parametrize("state, line", [
    ("killed before save", NOTHING_SAVED),
    ("killed after save", PART_SAVED),
    ("running over nothing saved", RUNNING),
    ("running over a saved index", None),
])
def test_what_the_mcp_tool_hands_back(project, monkeypatch, state, line):
    if state == "running over a saved index":
        assert project.run(RUN, "init", "--no-embeddings").returncode == 0
        (project.data / BUILD_RUNNING_FILENAME).write_text("pid 1\n")
    else:
        project.killed_init("after_save" if state == "killed after save" else "before_save")
    project.be_home(monkeypatch)
    monkeypatch.chdir(project.dir)
    monkeypatch.setattr(server, "_query_freshness_line", _plain_freshness(server._query_freshness_line))

    fd = cli._acquire_build_lock(project.data, timeout=0) if state.startswith("running") else None
    try:
        found, missed = _call_tool("recall_search", query="owl feathers"), _call_tool("recall_search", query="zebra")
    finally:
        if fd is not None:
            cli._release_build_lock(fd)
    for out in (found, missed):
        assert out.rstrip().splitlines()[-1].startswith("Freshness:"), out
        if line:
            assert line in out, out
        else:
            assert RUNNING not in out and "did not finish" not in out, out


def _call_tool(name: str, **kwargs) -> str:
    """The text an agent reads back from the MCP tool."""
    mcp = server.ValidatingFastMCP(f"test-build-killed-{name}")
    server.register_tools(mcp)
    blocks, _structured = asyncio.run(mcp.call_tool(name, kwargs))
    return blocks[0].text


def _plain_freshness(real):
    """The real line and its notice, with the caller-tail refresh left out: this test has no live session."""
    from synapt.recall import query_freshness

    def line(index_dir):
        with pytest.MonkeyPatch.context() as m:
            m.setattr(query_freshness, "refresh_current_session", lambda *a, **k: (_ for _ in ()).throw(OSError("x")))
            return real(index_dir)

    return line


def _setup_reaching_the_build(project, monkeypatch) -> list[dict]:
    """Run cmd_setup up to its build call, which is recorded and not run."""
    calls = []
    monkeypatch.setattr(cli, "_archive_and_build", lambda *a, **k: calls.append(k))
    project.be_home(monkeypatch)
    monkeypatch.chdir(project.dir)
    args = SimpleNamespace(
        no_embeddings=True, register_mcp=False, install_hooks=False, sync=None, global_scope=False,
    )
    try:
        cli.cmd_setup(args)
    except (AttributeError, SystemExit):
        pass  # only the build call is read here
    return calls


def test_setup_builds_incrementally(project, monkeypatch):
    calls = _setup_reaching_the_build(project, monkeypatch)
    assert calls and calls[0]["incremental"] is True


def test_setup_does_not_call_a_running_build_unfinished(project, monkeypatch, capsys):
    project.killed_init("before_save")
    fd = cli._acquire_build_lock(project.data, timeout=0)
    try:
        assert _setup_reaching_the_build(project, monkeypatch)
        assert PICKS_UP not in capsys.readouterr().out
    finally:
        cli._release_build_lock(fd)
    assert _setup_reaching_the_build(project, monkeypatch)
    assert PICKS_UP in capsys.readouterr().out


def _with_provider(project, calls: Path | None, *args: str) -> subprocess.CompletedProcess:
    out = project.run(WITH_PROVIDER, str(calls) if calls else "-", *args)
    assert out.returncode == 0, out.stdout + out.stderr
    return out


def _vectors(project) -> int:
    from synapt.recall.sharded_db import ShardedRecallDB

    db = ShardedRecallDB.open_readonly(project_index_dir(project.dir))
    try:
        return db.embedded_chunk_count()
    finally:
        db.close()


def _embedded(calls: Path) -> int:
    return sum(int(n) for n in calls.read_text().split()) if calls.exists() else 0


@pytest.mark.parametrize("command", [["init"], ["recall", "build"]])
def test_a_provider_installed_after_the_first_init_gets_its_vectors(project, tmp_path, command):
    _with_provider(project, None, "init")
    assert _vectors(project) == 0

    # No chat is new, so the build takes its short way out; that way must still build the vectors.
    calls = tmp_path / "calls"
    out = _with_provider(project, calls, *command)
    assert "Up to date" in out.stdout, out.stdout
    assert cli.BUILDING_LINE in out.stdout, out.stdout
    assert _vectors(project) == 8
    done = _embedded(calls)
    assert done >= 8

    again = _with_provider(project, calls, "init")
    assert "Up to date" in again.stdout, again.stdout
    assert cli.BUILDING_LINE not in again.stdout
    assert _embedded(calls) == done  # the third run starts nothing
    assert _vectors(project) == 8


def test_init_without_embeddings_builds_none_on_its_short_way(project, tmp_path):
    _with_provider(project, None, "init")
    calls = tmp_path / "calls"
    out = _with_provider(project, calls, "init", "--no-embeddings")
    assert "Up to date" in out.stdout, out.stdout
    assert _vectors(project) == 0
    assert not calls.exists()

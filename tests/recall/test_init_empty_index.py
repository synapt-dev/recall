"""`synapt init` on a fresh project leaves an empty index, so the first search answers instead of failing.

A stranger on a fresh machine ran `synapt init` in a new project: with no Claude Code or Codex transcripts yet, init
wrote only .gitignore and skipped the index, and the first `synapt recall search` then exited 1 with "no index
found". The README says a fresh project has an empty index until the first save. These rows run the real CLI in a
child process with an empty HOME, so nothing on the host leaks in.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest


def _env(tmp_path: Path) -> dict[str, str]:
    """An empty HOME, and PYTHONPATH on the tree this test imported, so the child runs the same code as the test."""
    import synapt.recall
    tree = Path(synapt.recall.__file__).resolve().parents[2]
    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    env = {
        "PYTHONPATH": str(tree),
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": str(home),
        "USERPROFILE": str(home),  # Windows reads the home directory from here, not HOME
        "CLAUDE_CONFIG_DIR": str(home / ".claude"),
        "CODEX_HOME": str(home / ".codex"),
        "TMPDIR": os.environ.get("TMPDIR", "/tmp"),
    }
    if "SYSTEMROOT" in os.environ:  # Windows Python cannot start without it
        env["SYSTEMROOT"] = os.environ["SYSTEMROOT"]
    return env


def _synapt(project: Path, env: dict[str, str], *argv: str) -> subprocess.CompletedProcess:
    code = "import sys; from synapt.cli import main; sys.argv = ['synapt', *sys.argv[1:]]; main()"
    return subprocess.run([sys.executable, "-c", code, *argv], cwd=project, env=env,
                          capture_output=True, text=True, timeout=300)


def _fresh(tmp_path: Path) -> Path:
    project = tmp_path / "proj"
    project.mkdir()
    subprocess.run(["git", "init", "-q", str(project)], check=True)
    return project


def _index(project: Path) -> Path:
    return project / ".synapt" / "recall" / "index"


def test_init_on_a_fresh_project_creates_an_empty_index(tmp_path):
    project, env = _fresh(tmp_path), _env(tmp_path)
    ran = _synapt(project, env, "init")
    assert ran.returncode == 0, ran.stdout + ran.stderr
    db = _index(project) / "recall.db"
    assert db.is_file(), ran.stdout
    assert "Created an empty index" in ran.stdout, ran.stdout
    assert "(empty; no transcripts yet)" in ran.stdout and "not yet built" not in ran.stdout, ran.stdout
    from synapt.recall.storage import RecallDB
    opened = RecallDB(db)
    try:
        assert opened.index_conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0] == 0
    finally:
        opened.close()


def test_the_first_search_after_init_answers_no_results(tmp_path):
    project, env = _fresh(tmp_path), _env(tmp_path)
    assert _synapt(project, env, "init").returncode == 0
    found = _synapt(project, env, "recall", "search", "billing")
    assert found.returncode == 0, found.stdout + found.stderr
    assert "no index found" not in found.stderr
    assert "No results found." in found.stdout, found.stdout


def test_control_init_leaves_a_sharded_index_alone(tmp_path):
    """A sharded layout is index.db with no recall.db; init must not add a monolithic recall.db beside it."""
    project, env = _fresh(tmp_path), _env(tmp_path)
    index = _index(project)
    index.mkdir(parents=True)
    (index / "index.db").write_bytes(b"")
    ran = _synapt(project, env, "init")
    assert ran.returncode == 0, ran.stdout + ran.stderr
    assert sorted(p.name for p in index.iterdir()) == ["index.db"]
    assert "Created an empty index" not in ran.stdout, ran.stdout


@pytest.mark.skipif(sys.platform == "win32", reason="chmod does not make a directory read-only on Windows")
def test_init_where_the_index_cannot_be_written_still_finishes(tmp_path):
    """A .synapt dir the user cannot write must not turn init's quiet skip into a traceback."""
    project, env = _fresh(tmp_path), _env(tmp_path)
    synapt_dir = project / ".synapt"
    synapt_dir.mkdir()
    synapt_dir.chmod(0o555)
    try:
        ran = _synapt(project, env, "init")
    finally:
        synapt_dir.chmod(0o755)
    assert ran.returncode == 0, ran.stdout + ran.stderr
    assert "Traceback" not in ran.stderr, ran.stderr
    assert "Could not create an empty index" in ran.stdout, ran.stdout
    assert "MCP:" in ran.stdout, ran.stdout  # the summary still prints


@pytest.mark.skipif(sys.platform == "win32", reason="creating a symlink needs extra rights on Windows")
def test_init_where_the_database_cannot_be_opened_still_finishes(tmp_path):
    """recall.db a dangling symlink in an existing index dir: the sqlite3.Error arm, not the OSError one."""
    project, env = _fresh(tmp_path), _env(tmp_path)
    index = _index(project)
    index.mkdir(parents=True)
    (index / "recall.db").symlink_to(tmp_path / "missing" / "recall.db")
    ran = _synapt(project, env, "init")
    assert ran.returncode == 0, ran.stdout + ran.stderr
    assert "Traceback" not in ran.stderr, ran.stderr
    assert "Could not create an empty index" in ran.stdout, ran.stdout


def test_control_init_keeps_an_index_that_already_exists(tmp_path):
    project, env = _fresh(tmp_path), _env(tmp_path)
    assert _synapt(project, env, "init").returncode == 0
    db = _index(project) / "recall.db"
    before = (db.stat().st_ino, db.stat().st_mtime_ns)
    again = _synapt(project, env, "init")
    assert again.returncode == 0, again.stdout + again.stderr
    assert (db.stat().st_ino, db.stat().st_mtime_ns) == before
    assert "Created an empty index" not in again.stdout, again.stdout

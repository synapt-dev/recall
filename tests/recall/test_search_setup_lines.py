"""`synapt recall search` shows the answer, not the setup it went through.

A person asked `synapt recall search "why not Postgres"` and the terminal showed
four lines about setup before the answer: the content profile, sentence-transformers
not installed, Ollama unavailable, and "No embedding provider found". A search on a
store that never held vectors lost nothing, so it says nothing about them. A store
that HOLDS vectors nothing can read now did lose something: search fell from meaning
to words, and the person hears that in one line. `synapt init` says words-or-meaning
once, only when no provider is at work.

Every row runs the real CLI in a child process and reads its stderr as a terminal
shows it: no log capture. The child fixes the providers, so the rows read the same on
any machine: sentence-transformers is reported absent, and Ollama is a stand-in that
refuses (no STAND_IN_OLLAMA_WIDTH) or answers with vectors of the width given.
"""

from __future__ import annotations

import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from _store_text import store_steps
from synapt.recall import cli, embeddings, server
from synapt.recall.core import TranscriptChunk
from synapt.recall.storage import RecallDB

QUERY = "why not Postgres"
UNREAD = ("Searching by words only: this store was also searchable by meaning, but nothing here can read its "
          "vectors now (sentence-transformers is not installed and no Ollama model answers). To get it back: "
          'install "synapt[all]" (several GB) the way you installed synapt (uv tool, pipx or pip), or start the '
          "Ollama model that made them.")
WORDS_ONLY = ('Search looks for your words. For search by meaning, install "synapt[all]" (several GB) the way you '
              "installed synapt (uv tool, pipx or pip).")
SETUP_LINES = (
    "Content profile:",
    "sentence-transformers not installed",
    "Ollama embeddings unavailable",
    "No embedding provider found",
)

_PRELUDE = (
    "import os, runpy, sys\n"
    "import synapt.recall.embeddings as e\n"
    "_present = e._module_present\n"
    "e._module_present = lambda name: False if name == 'sentence_transformers' else _present(name)\n"
    "_width = os.environ.get('STAND_IN_OLLAMA_WIDTH')\n"
    "def _embed(self, texts):\n"
    "    if not _width:\n"
    "        raise OSError('connection refused')\n"
    "    return [[0.1 + (i % 7) / 10 for i in range(int(_width))] for _ in texts]\n"
    "e.OllamaEmbeddings.embed = _embed\n"
)
_CLI = _PRELUDE + "sys.argv = ['synapt'] + sys.argv[1:]\nrunpy.run_module('synapt.cli', run_name='__main__')\n"
_SAVE = _PRELUDE + (
    "from synapt.recall.server import recall_save\n"
    "reply = recall_save(content=sys.argv[1]); print(reply)\n"
    "sys.exit(0 if reply.startswith('Knowledge node ') else 1)\n"
)
# The MCP server leaves logging as it is; its search tool must still say what it said.
_SERVER_SEARCH = _PRELUDE + (
    "import synapt.server\n"
    "from synapt.recall.server import recall_search\n"
    "print(recall_search(sys.argv[1]))\n"
)


def _run(store, code: str, *argv: str, width: int | None = None) -> subprocess.CompletedProcess:
    env = store.env({"STAND_IN_OLLAMA_WIDTH": str(width)} if width else None)
    return subprocess.run([sys.executable, "-B", "-c", code, *argv], cwd=store.project, env=env,
                          capture_output=True, text=True, timeout=300)


def _synapt(store, *argv: str, width: int | None = None) -> subprocess.CompletedProcess:
    return _run(store, _CLI, *argv, width=width)


def _vectors(store) -> tuple[int, int]:
    """(chunk vectors, knowledge vectors) in every database under the project's store."""
    counts = [0, 0]
    for db in sorted((store.project / ".synapt").rglob("*.db")):
        conn = sqlite3.connect(db)
        try:
            for i, table in enumerate(("chunks", "knowledge")):
                try:
                    counts[i] += conn.execute(f"SELECT count(*) FROM {table} WHERE embedding IS NOT NULL").fetchone()[0]
                except sqlite3.OperationalError:
                    pass
        finally:
            conn.close()
    return counts[0], counts[1]


def _fresh_store(folder: Path, *, built: bool = True, width: int | None = None):
    """A made-up project with one session in it; *built* runs `build` (with a stand-in of *width*, vectors too)."""
    store = next(iter(store_steps(folder, QUERY)))
    if built:
        argv = ("recall", "build") if width else ("recall", "build", "--no-embeddings")
        done = _synapt(store, *argv, width=width)
        assert done.returncode == 0, done.stdout + done.stderr
    return store


def _no_setup_lines(stderr: str) -> None:
    for line in SETUP_LINES:
        assert line not in stderr, stderr
    assert UNREAD not in stderr, stderr


def test_search_with_a_hit_shows_no_setup_line(tmp_path):
    store = _fresh_store(tmp_path)
    assert _vectors(store) == (0, 0)
    done = _synapt(store, "recall", "search", QUERY)
    assert done.returncode == 0, done.stderr
    assert QUERY in done.stdout, done.stdout
    _no_setup_lines(done.stderr)


def test_search_with_no_hit_shows_no_setup_line(tmp_path):
    store = _fresh_store(tmp_path)
    done = _synapt(store, "recall", "search", "kumquat orbit")
    assert done.returncode == 0, done.stderr
    assert done.stdout == "No results found.\n"
    _no_setup_lines(done.stderr)


def test_chunk_vectors_nothing_reads_now_say_so_once(tmp_path):
    store = _fresh_store(tmp_path, width=384)
    chunks, _ = _vectors(store)
    assert chunks > 0, "the build with a provider wrote no chunk vectors"
    done = _synapt(store, "recall", "search", QUERY)
    assert done.returncode == 0, done.stderr
    assert done.stderr.count(UNREAD) == 1, done.stderr
    assert done.stderr.strip() == UNREAD, done.stderr
    assert UNREAD not in done.stdout
    assert QUERY in done.stdout, done.stdout


def test_knowledge_vectors_only_nothing_reads_now_say_so_once(tmp_path):
    store = _fresh_store(tmp_path / "s", built=False)
    # A project with no session: init leaves an empty index, and the store holds saved knowledge only.
    next(store.session_folders[0].glob("*.jsonl")).unlink()
    init = _synapt(store, "init", width=384)
    assert init.returncode == 0, init.stdout + init.stderr
    saved = _run(store, _SAVE, "We chose SQLite over Postgres because the store lives in one file.", width=384)
    assert saved.returncode == 0, saved.stdout + saved.stderr
    assert _vectors(store)[0] == 0 and _vectors(store)[1] > 0, _vectors(store)
    done = _synapt(store, "recall", "search", "Postgres")
    assert done.returncode == 0, done.stderr
    assert done.stderr.count(UNREAD) == 1, done.stderr
    assert done.stderr.strip() == UNREAD, done.stderr


def test_ollama_of_the_wrong_width_still_warns(tmp_path):
    store = _fresh_store(tmp_path, width=384)
    assert _vectors(store)[0] > 0
    done = _synapt(store, "recall", "search", QUERY, width=768)
    assert done.returncode == 0, done.stderr
    assert "returns 768 dimensions but this store holds 384" in done.stderr, done.stderr
    # That warning already says search fell back to keywords; the line is not said twice over.
    assert UNREAD not in done.stderr, done.stderr


def test_build_still_shows_progress(tmp_path):
    store = _fresh_store(tmp_path, built=False)
    done = _synapt(store, "recall", "build", "--no-embeddings")
    assert done.returncode == 0, done.stdout + done.stderr
    assert "build: complete in" in done.stderr, done.stderr


def test_init_with_no_provider_says_words_only_once(tmp_path):
    store = _fresh_store(tmp_path, built=False)
    done = _synapt(store, "init")
    assert done.returncode == 0, done.stdout + done.stderr
    assert "Index saved:" in done.stdout, done.stdout
    both = done.stdout + done.stderr
    assert both.count("Search looks for your words") == 1, both
    assert f"  {WORDS_ONLY}\n" in done.stdout
    for line in SETUP_LINES[1:]:
        assert line not in done.stderr, done.stderr
    assert cli.KEYWORD_ONLY_LINE not in done.stdout


def test_init_of_an_empty_project_with_no_provider_says_it_once(tmp_path):
    store = _fresh_store(tmp_path, built=False)
    next(store.session_folders[0].glob("*.jsonl")).unlink()
    done = _synapt(store, "init")
    assert done.returncode == 0, done.stdout + done.stderr
    assert "Created an empty index" in done.stdout, done.stdout
    assert (done.stdout + done.stderr).count("Search looks for your words") == 1, done.stdout + done.stderr


def test_init_with_a_provider_at_work_does_not_say_it(tmp_path):
    store = _fresh_store(tmp_path, built=False)
    done = _synapt(store, "init", width=384)
    assert done.returncode == 0, done.stdout + done.stderr
    assert "Index saved:" in done.stdout, done.stdout
    assert "Search looks for your words" not in done.stdout + done.stderr
    assert _vectors(store)[0] > 0, "init with a provider built no vectors"


@pytest.mark.parametrize("query", [QUERY, "kumquat orbit"])
def test_search_stdout_is_the_answer_byte_for_byte(tmp_path, query):
    """Stdout is what lookup answers (or "No results found."), with nothing else, vectors or not."""
    store = _fresh_store(tmp_path, width=384)
    done = _synapt(store, "recall", "search", query)
    direct = _run(store, (
        "import sys\n"
        "from synapt.recall.cli import make_parser, _resolve_index_dir\n"
        "from synapt.recall.config import load_config\n"
        "from synapt.recall.core import TranscriptIndex\n"
        "a = make_parser('synapt recall').parse_args(['search', sys.argv[1]])\n"
        "index = TranscriptIndex.load(_resolve_index_dir(a), use_embeddings=True)\n"
        "r = index.lookup(sys.argv[1], max_chunks=a.max_chunks, max_tokens=min(500, load_config().get_max_tokens()),\n"
        "                 max_sessions=a.max_sessions, after=a.after, before=a.before)\n"
        "sys.stdout.write((r or 'No results found.') + '\\n')\n"
    ), query)
    assert direct.returncode == 0, direct.stderr
    assert done.stdout == direct.stdout


def test_the_mcp_servers_logging_is_unchanged(tmp_path):
    """The server's search goes through the same resolver; its records reach stderr as before."""
    store = _fresh_store(tmp_path)
    done = _run(store, _SERVER_SEARCH, QUERY)
    assert done.returncode == 0, done.stderr
    assert "No embedding provider found" in done.stderr, done.stderr
    assert UNREAD not in done.stderr


def test_every_message_names_a_repair_that_reaches_the_install():
    """`pip install sentence-transformers` goes past a uv tool or pipx install: the person follows it and nothing changes."""
    folder = Path(embeddings.__file__).parent
    told = [f"{f.name}:{n}" for f in sorted(folder.glob("*.py"))
            for n, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1)
            if "pip install sentence-transformers" in line and not line.lstrip().startswith("#")]
    assert not told, told


@pytest.mark.parametrize("vectors", [0, 1])
def test_stats_with_nothing_to_read_vectors_says_what_to_install(tmp_path, monkeypatch, vectors):
    """With no provider a build makes no vector, so `run a build` alone was no way out."""
    db = RecallDB(tmp_path / "recall.db")
    db.save_chunks([TranscriptChunk(id="c", session_id="s", timestamp="2026-01-01T10:00:00Z", turn_index=0,
                                    user_text="where do owls nest", assistant_text="in the barn")])
    if vectors:
        db.save_embeddings({r[0]: [0.1] * 384 for r in db._conn.execute("SELECT rowid FROM chunks").fetchall()})
    db.close()
    monkeypatch.setattr(server, "project_index_dir", lambda *a, **k: tmp_path)
    monkeypatch.setattr(embeddings, "get_embedding_provider", lambda *a, **k: None)
    [line] = [row for row in server.recall_stats().splitlines() if row.startswith("Embeddings:")]
    assert embeddings.INSTALL_MEANING in line
    assert ("run `synapt recall build`" in line) is not bool(vectors)

"""A word is found in any alphabet, asked as it stands in the chat or in other letters' case."""
from __future__ import annotations

import json
import unicodedata

import pytest

from synapt.recall import cli, live, server
from synapt.recall.bm25 import _search_tokens, _tokenize, lowered_words, pieces_in
from synapt.recall.config import clear_config_cache
from synapt.recall.core import TranscriptIndex, project_slug
from synapt.recall.storage import RecallDB, _escape_fts_query

# One turn per line; every question but the last of a line names a word that stands in that line alone.
LINES = {
    "die überweisung geht erst am montag raus": ["überweisung", "Überweisung", "ÜBERWEISUNG", "uberweisung"],
    "notre échéance tombe le douze mars": ["échéance", "ÉCHÉANCE", "echeance"],
    unicodedata.normalize("NFD", "la montaña queda lejos"): ["montaña"],
    "przycisk jest teraz żółty na stronie": ["żółty", "ŻÓŁTY"],
    "İstanbul seferi yarın": ["İstanbul", "istanbul"],
    "новый ключ лежит в ящике": ["ключ", "Ключ", "где новый ключ?"],
    "το κλειδί είναι εδώ": ["κλειδί", "ΚΛΕΙΔΊ"],
    "وضعنا مفتاح الخزنة هنا": ["مفتاح"],
    "קנינו סֵפֶר חדש": ["סֵפֶר"],
    "मेरी चाबी मेज पर है": ["चाबी"],
    "새 열쇠 책상 위에 있어요": ["열쇠"],
    "冰箱 里 有 茶": ["茶"],
    "the transfer leaves on monday": ["transfer", "transfer monday"],
    # An English word, a file or a number written straight against other letters.
    "we restart Docker every night": ["Dockerを再起動", "なぜDockerを再起動したの", "Docker를 다시 시작"],
    "open storage.py first": ["storage.pyを開く", "打开storage.py文件"],
    "version 0.31 is out": ["0.31の変更点"],
    "the 1987 budget": ["1987年の計画"],  # not the year of the chats: their dates are searched too
    "foo_bar is unused": ["foo_barを直す"],
    "the commit is pushed": ["commitów"],
    "it took 40 seconds": ["40µs"],
    "Kafkaを止めた": ["Kafkaを止めた"],
}


@pytest.fixture(scope="module")
def answers(tmp_path_factory):
    """Every question asked of one real build, by recall_search: question -> the line of the first turn shown."""
    with pytest.MonkeyPatch.context() as patch:
        home, project = tmp_path_factory.mktemp("home"), tmp_path_factory.mktemp("project")
        for name in ("HOME", "USERPROFILE"):
            patch.setenv(name, str(home))
        for name in ("CLAUDE_CONFIG_DIR", "CODEX_HOME", "SYNAPT_RECALL_ROOT", "GRIPSPACE_ROOT"):
            patch.delenv(name, raising=False)
        patch.chdir(project)
        # Words alone: with a model installed the first search starts making vectors, and later questions get both.
        patch.setattr("synapt.recall.embeddings.get_embedding_provider", lambda *a, **k: None)
        clear_config_cache()
        folder = home / ".claude" / "projects" / project_slug(project.resolve())
        folder.mkdir(parents=True)
        for n, line in enumerate(LINES):
            stamp = f"2026-08-20T12:{n:02d}:00Z"
            rows = [{"type": "user", "uuid": f"u{n}", "message": {"role": "user", "content": line}},
                    {"type": "assistant", "uuid": f"a{n}",
                     "message": {"role": "assistant", "content": [{"type": "text", "text": "ok"}]}}]
            text = "".join(json.dumps({**r, "sessionId": f"chat-{n}", "cwd": str(project), "timestamp": stamp},
                                      ensure_ascii=False) + "\n" for r in rows)
            (folder / f"chat-{n}.jsonl").write_text(text, encoding="utf-8")
        patch.setattr("sys.argv", ["synapt recall", "build", "--no-embeddings"])
        cli.main()
        server._invalidate_cache()
        yield {q: next((x[6:] for x in server.recall_search(q).splitlines() if x.startswith("User: ")), "")
               for asked in LINES.values() for q in asked}
        server._invalidate_cache()
        clear_config_cache()


@pytest.mark.parametrize("line, question", [(line, q) for line, asked in LINES.items() for q in asked])
def test_a_word_is_found_in_any_alphabet(answers, line, question):
    assert answers[question] == line


@pytest.mark.parametrize("text, words", [
    ("Hello World! foo-bar baz_qux a b", ["hello", "world", "foo", "bar", "baz_qux"]),
    ("api_index.py, os.path", ["api_index.py", "os.path"]),
    ("c++ and naïve", ["and", "naïve"]),
    ("“quoted” — dash…", ["quoted", "dash"]),
    ("à é я b", []),  # one letter of an alphabet with capitals is noise, as in English
    ("喝 茶", ["喝", "茶"]),
    ("\u093e \u093e\u0947", []),  # signs with no letter are no word, and one of them alone would empty the whole answer
])
def test_what_a_word_is(text, words):
    assert lowered_words(text) == words


@pytest.mark.parametrize("word, pieces", [
    ("dockerを再起動", ["docker"]), ("打开storage.py文件", ["storage.py"]), ("release.次は", ["release"]),
    ("2026年", ["2026"]), ("10µs", ["10"]), ("commitów", ["commit"]), ("buildу", ["build"]), ("üstorage.py", ["storage.py"]), ("на2026", ["2026"]), ("ＡＢdocker", ["docker"]),
    ("step①", ["step"]),
    ("überweisung", []), ("échéance", []), ("fenêtre", []), (unicodedata.normalize("NFD", "présent"), []), ("docker", []),
])
def test_the_pieces_written_into_a_word(word, pieces):
    assert pieces_in(word) == pieces
    assert _tokenize(word)[1:] == [w for p in pieces for w in _tokenize(p)]


def test_a_piece_is_asked_for_only_when_any_word_will_do():
    assert _escape_fts_query("dockerを 再起動") == "dockerを 再起動"
    assert _escape_fts_query("dockerを 再起動", use_or=True) == "dockerを OR 再起動 OR docker"
    assert _escape_fts_query("c++を", use_or=True) == '"c++を" OR "c++"'
    assert _escape_fts_query("Docker — Docker dockerを", use_or=True) == "docker OR docker OR dockerを"


RUSSIAN = "где у нас лежит настройка порта для сервера Docker?"


ACCENTS = ("équipe mémoire données forêt vérifiée système présentée hôtel déréférencée modèle fenêtre dépôt naïve "
           "modèle numéro")


@pytest.mark.parametrize("fact, question", [
    ("Docker runs on port 5000", RUSSIAN), ("Port 5000 belongs to Docker.", RUSSIAN),
    ("forêt çà de modèle paramètre le", ACCENTS)])
def test_a_saved_fact_answers_a_long_question_that_shares_a_word_with_it(tmp_path, fact, question):
    db = RecallDB(tmp_path / "recall.db")
    try:
        db.save_knowledge_nodes([{"id": "n1", "category": "workflow", "content": fact,
                                  "confidence": 0.9, "source_sessions": [], "status": "active"}])
        assert fact in TranscriptIndex([], db=db).lookup(question)
    finally:
        db.close()


def test_the_running_chat_answers_it_too(tmp_path, monkeypatch):
    chat = tmp_path / "3b0c1c52-0000-4000-8000-000000000000.jsonl"
    row = {"type": "user", "uuid": "u", "sessionId": chat.stem, "timestamp": "2026-08-20T12:00:00Z",
           "message": {"role": "user", "content": "Docker runs on port 5000"}}
    chat.write_text(json.dumps(row) + "\n", encoding="utf-8")
    monkeypatch.setattr(live, "latest_transcript_path", lambda *a, **k: str(chat))
    for question in ("Docker?", RUSSIAN, "Dockerを再起動"):
        assert "port 5000" in live.search_live_transcript(question, index=None), question


def test_a_plus_stays_in_a_question_only():
    assert _escape_fts_query("c++ überweisung") == '"c++" überweisung'


def test_a_full_stop_after_any_letter_ends_the_sentence():
    assert _search_tokens("новый ключ.") == ["новый", "ключ"]
    assert _search_tokens("см. api_index.py.") == ["см", "api_index.py"]
    assert _search_tokens("ключ.новый") == ["ключ.новый"], "as release.next stays one word, here and in the table"


def test_the_roots_stay_english():
    assert _tokenize("decisions") == _tokenize("decision")
    assert _tokenize("ключ") == ["ключ"]

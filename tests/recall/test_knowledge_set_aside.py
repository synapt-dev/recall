"""A fact a rewrite of knowledge.jsonl would drop is set aside first, and a person can list it and bring it back.

Two facts made by a cut road that begin alike share an id; the later one stood in place of the first, and the next
tidy dropped the first one's words from the store for good. Each row plants such a pair, with the dates written in, so
no row leans on the clock.
"""

import errno
import hashlib
import json
import logging
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from synapt.recall import archive as A
from synapt.recall import cli as CLI
from synapt.recall import embeddings
from synapt.recall import journal as J
from synapt.recall import knowledge as K
from synapt.recall.core import claude_project_folders, project_index_dir

SRC = str(Path(K.__file__).resolve().parents[2])
WORDS = ("the build step reads every saved fact from the store and writes the search rows again "
         "so that a later query finds the newest words for each fact without any stale copy left behind ")
HEAD = (WORDS * 3)[:320].rsplit(" ", 1)[0]
FIRST, SECOND = "2026-11-02T10:00:00+00:00", "2026-11-03T10:00:00+00:00"
SECRET = "ghp_" + "Ab3dEf6hIj9kLm2nOp5qRs8tUv1wXy4zAb7d"
REAL_PUT = getattr(K, "_put", None)  # None on a release without the seam, so each row says its own red
REAL_APPEND = getattr(K, "_append_entries", None)


def _stop(*a):
    """A stop after the set-aside and before the store is replaced."""
    raise KeyboardInterrupt


def fact(mark):
    return f"{HEAD} and after that the {mark} part differs from the other fact in its closing words."


def back_id(text):
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]


def made(text, created_at, **fields):
    node = K.KnowledgeNode.create(text, "fact")
    node.created_at = node.updated_at = created_at
    for name, value in fields.items():
        setattr(node, name, value)
    return node


def clash(kn, first="zqalpha", second="zqbeta", days=(2, 3), **first_fields):
    """Two facts by the cut road, one id; the first one's line is still in the file. Each fact has its own date."""
    a = made(fact(first), f"2026-11-{days[0]:02d}T10:00:00+00:00", **first_fields)
    b = made(fact(second), f"2026-11-{days[1]:02d}T10:00:00+00:00")
    assert a.id == b.id
    K.append_node(a, kn)
    K.append_node(b, kn)
    return a.id


def raw(kn, *records):
    """Lines written as an older release or another program wrote them: no scrub, no revision stamped."""
    with open(kn, "a", encoding="utf-8", newline="") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")


def aside(kn):
    return K._read_set_aside(K.set_aside_path(kn))


def lines_with(path, word):
    return sum(word.encode() in line for line in path.read_bytes().splitlines()) if path.exists() else 0


def cli(capsys, *argv):
    old = sys.argv
    sys.argv = ["synapt-recall", *argv]
    code = 0
    try:
        CLI.main()
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else (0 if exc.code is None else 1)
    finally:
        sys.argv = old
    out = capsys.readouterr()
    return code, out.out + out.err


def transcript(folder, sid, word):
    folder.mkdir(parents=True, exist_ok=True)
    ts = "2026-12-26T10:00:00Z"
    rows = [
        {"type": "user", "sessionId": sid, "uuid": f"{sid}-u", "timestamp": ts,
         "message": {"role": "user", "content": f"{word} please explain the build step"}},
        {"type": "assistant", "sessionId": sid, "uuid": f"{sid}-a", "parentUuid": f"{sid}-u", "timestamp": ts,
         "message": {"role": "assistant", "content": [{"type": "text", "text": f"{word} it reads"}]}},
    ]
    with open(folder / f"{sid}.jsonl", "w", encoding="utf-8", newline="") as f:
        f.write("".join(json.dumps(r) + "\n" for r in rows))


def fresh(tmp_path, monkeypatch, root_var=True):
    """A made-up project and home in a fresh folder. The folders above it may hold a store or a checkout: a home that
    recall was used in has ``.synapt``, and a temp folder can lie below it. The store root is named, or the row checks
    which store it got before it writes."""
    root, home = tmp_path / "proj", tmp_path / "home"
    root.mkdir()
    home.mkdir()
    for name in ("HOME", "USERPROFILE"):
        monkeypatch.setenv(name, str(home))
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(home / ".claude"))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.delenv("HF_TOKEN", raising=False)
    if root_var:
        monkeypatch.setenv("SYNAPT_RECALL_ROOT", str(root))
    monkeypatch.chdir(root)
    return root, home


@pytest.fixture
def store(tmp_path, monkeypatch):
    root, home = fresh(tmp_path, monkeypatch)
    monkeypatch.setattr(embeddings, "get_embedding_provider", lambda *a, **kw: None)
    # The PreCompact road asks the memory gate first; on macOS it would measure the machine these rows run on.
    monkeypatch.setenv("SYNAPT_RECALL_MEM_FAKE", "100:7168:20.0:9")
    kn = K._knowledge_path()
    assert kn == root / ".synapt" / "recall" / "knowledge.jsonl", f"the store is {kn}"
    kn.parent.mkdir(parents=True)
    s = SimpleNamespace(root=root, home=home, kn=kn, tmp=tmp_path, others=[])
    yield s
    assert K._knowledge_path() == kn
    stores = sorted(p.parent for p in tmp_path.rglob("recall") if p.parent.name == ".synapt" and p.is_dir())
    assert stores == sorted([root / ".synapt"] + s.others), f"a store other than the one made: {stores}"


def other_store(s, name, *texts):
    """An archive of another made-up store holding *texts*, exported from a folder beside the project."""
    other = s.tmp / name
    s.others.append(other / ".synapt")
    other.mkdir()
    okn = K._knowledge_path(other)
    for t in texts:
        K.append_node(made(t, FIRST), okn)
    out, _ = A.export_recall_archive(other, s.tmp / f"{name}.synapt-archive")
    return Path(out)


def hook_folder(s):
    folders = [Path(d) for d in claude_project_folders(s.root) if str(d).startswith(str(s.home))]
    assert folders, "no transcript folder of the made-up home"
    return folders[0]


def mcp_build(s):
    from synapt.recall import server as S

    transcript(hook_folder(s), "s3cccccc-0000-0000-0000-000000000001", "zqmcp")
    reply = S.recall_build(incremental=False)
    build_id = reply.split("Build started: ")[1].split(".")[0]
    S._BUILD_THREADS[build_id].join()
    return json.loads(S.recall_build_status(build_id))


def road(s, capsys, name):
    """Run one road that rewrites the store; give back what it said."""
    if name == "compact":
        K.compact_knowledge(s.kn)
        return ""
    if name == "dedup":
        K.append_node(made("zqtwin a fact said twice", FIRST, id="twin00000001"), s.kn)
        K.append_node(made("zqtwin a fact said twice", SECOND, id="twin00000002"), s.kn)
        assert K.dedup_knowledge_nodes(project_dir=s.root) == 1
        return ""
    if name == "import":
        arc = other_store(s, "other", "zqother a fact from the other machine")
        code, out = cli(capsys, "import", str(arc), "--merge")
        assert code == 0, out
        return out
    if name == "build":
        transcript(s.tmp / "src", "s1aaaaaa-0000-0000-0000-000000000001", "zqtranscript")
        code, out = cli(capsys, "build", "--no-embeddings", "--source", str(s.tmp / "src"))
        assert code == 0, out
        return out
    if name == "precompact":
        transcript(hook_folder(s), "s2bbbbbb-0000-0000-0000-000000000001", "zqhook")
        code, out = cli(capsys, "hook", "precompact")
        assert code == 0, out
        return out
    if name == "mcp":
        state = mcp_build(s)
        assert state.get("state") == "completed", state
        return json.dumps(state) + capsys.readouterr().out
    raise AssertionError(name)


ROADS = ["compact", "dedup", "import", "build", "precompact", "mcp"]


# ---- 1. every road keeps the lost fact ------------------------------------------------------------------------

@pytest.mark.parametrize("name", ROADS)
def test_every_road_sets_the_lost_fact_aside(store, capsys, name):
    node_id = clash(store.kn)
    road(store, capsys, name)
    assert lines_with(store.kn, "zqalpha") == 0 and lines_with(store.kn, "zqbeta") >= 1
    got = aside(store.kn)
    assert [(e["id"], e["new_id"], e["status"], e["text"]) for e in got] == [
        (node_id, back_id(fact("zqalpha")), "active", fact("zqalpha"))]


def test_two_lost_facts_of_one_id_are_both_kept_and_a_second_tidy_adds_nothing(store):
    node_id = clash(store.kn)
    K.append_node(made(fact("zqgamma"), "2026-11-04T10:00:00+00:00"), store.kn)
    K.compact_knowledge(store.kn)
    assert sorted(e["new_id"] for e in aside(store.kn)) == sorted(back_id(fact(m)) for m in ("zqalpha", "zqbeta"))
    # The same line again, as an import brings it, and a second tidy: nothing is added.
    raw(store.kn, dict(made(fact("zqalpha"), FIRST).to_dict(), revision=0))
    K.compact_knowledge(store.kn)
    assert len(aside(store.kn)) == 2
    assert {e["id"] for e in aside(store.kn)} == {node_id}


def test_a_stop_between_the_set_aside_and_the_replace_leaves_the_store_and_one_entry(store, monkeypatch):
    clash(store.kn)
    before = store.kn.read_bytes()
    monkeypatch.setattr(K, "_put", _stop)
    with pytest.raises(KeyboardInterrupt):
        K.compact_knowledge(store.kn)
    assert store.kn.read_bytes() == before
    assert len(aside(store.kn)) == 1
    monkeypatch.setattr(K, "_put", REAL_PUT)
    K.compact_knowledge(store.kn)
    assert len(aside(store.kn)) == 1 and lines_with(store.kn, "zqalpha") == 0


# ---- 2. what is not a lost fact ---------------------------------------------------------------------------------

def test_an_edit_keeps_no_old_words(store):
    node = made(fact("zqalpha"), FIRST)
    K.append_node(node, store.kn)
    assert K.update_node(node.id, {"content": fact("zqedited")}, store.kn)
    K.compact_knowledge(store.kn)
    assert aside(store.kn) == [] and lines_with(store.kn, "zqalpha") == 0


def test_a_save_over_an_existing_id_keeps_no_old_words(store):
    from synapt.recall import server as S

    node = made(fact("zqalpha"), FIRST)
    K.save_knowledge_node(node, store.kn, project_index_dir())
    S.recall_save(content=fact("zqsaved"), node_id=node.id, category="fact")
    assert lines_with(store.kn, "zqsaved") == 1
    K.compact_knowledge(store.kn)
    assert aside(store.kn) == []


def test_lines_that_differ_only_by_what_the_scrubber_takes_are_one_fact(store):
    from synapt.recall.scrub import scrub_text

    # An older release wrote the value; the later line holds what today's scrubber makes of it.
    node = made(fact("zqalpha") + " key " + SECRET, FIRST)
    later = made(fact("zqalpha") + " key " + scrub_text(SECRET), SECOND)
    assert node.id == later.id and node.content != later.content
    raw(store.kn, node.to_dict(), dict(later.to_dict(), revision=1))
    K.compact_knowledge(store.kn)
    assert aside(store.kn) == []


def test_a_value_an_older_scrub_left_is_cleaned_before_it_is_set_aside(store):
    lost = made(fact("zqalpha") + " key " + SECRET, FIRST)
    raw(store.kn, lost.to_dict(), dict(made(fact("zqbeta"), SECOND).to_dict(), revision=1))
    K.compact_knowledge(store.kn)
    assert len(aside(store.kn)) == 1
    assert lines_with(K.set_aside_path(store.kn), SECRET) == 0
    assert lines_with(K.set_aside_path(store.kn), "zqalpha") == 1


def test_a_retracted_first_fact_keeps_its_own_status(store):
    first = made(fact("zqalpha"), FIRST)
    K.append_node(first, store.kn)
    K.update_node(first.id, {"status": "retracted"}, store.kn)
    K.append_node(made(fact("zqbeta"), SECOND), store.kn)
    K.compact_knowledge(store.kn)
    assert [e["status"] for e in aside(store.kn)] == ["retracted"]


def test_a_record_with_no_date_of_making_is_a_creation_of_its_own(store):
    a, b = made(fact("zqalpha"), FIRST).to_dict(), made(fact("zqbeta"), SECOND).to_dict()
    del a["created_at"], b["created_at"]
    raw(store.kn, a, dict(b, revision=1))
    K.compact_knowledge(store.kn)
    assert [e["new_id"] for e in aside(store.kn)] == [back_id(fact("zqalpha"))]


def test_a_date_of_the_wrong_kind_keeps_the_line_as_it_is(store):
    a = dict(made(fact("zqalpha"), FIRST).to_dict(), created_at=20261102)
    raw(store.kn, a, dict(made(fact("zqbeta"), SECOND).to_dict(), revision=1))
    K.compact_knowledge(store.kn)
    assert aside(store.kn) == [] and lines_with(store.kn, "zqalpha") == 1


def test_an_id_no_cut_road_made_is_not_read_as_a_clash(store):
    a = dict(made("zqalpha a fact kept in a memory file", FIRST).to_dict(), id="memory/notes.md")
    b = dict(made("zqbeta the same memory file edited", SECOND).to_dict(), id="memory/notes.md", revision=1)
    del a["created_at"], b["created_at"]
    raw(store.kn, a, b)
    K.compact_knowledge(store.kn)
    assert aside(store.kn) == []


# ---- 3. the file ------------------------------------------------------------------------------------------------

@pytest.mark.skipif(os.name == "nt", reason="Windows has no mode bits; the file takes the rights of its folder")
def test_the_file_is_made_owner_only(store):
    clash(store.kn)
    K.compact_knowledge(store.kn)
    assert oct(os.stat(K.set_aside_path(store.kn)).st_mode & 0o777) == oct(0o600)


def test_export_leaves_the_file_out_and_a_replace_carries_it(store, capsys):
    clash(store.kn)
    K.compact_knowledge(store.kn)
    kept = K.set_aside_path(store.kn).read_bytes()
    out, _ = A.export_recall_archive(store.root, store.tmp / "mine.synapt-archive")
    assert K.SET_ASIDE_NAME.encode() not in Path(out).read_bytes()
    arc = other_store(store, "other", "zqother a fact from the other machine")
    code, said = cli(capsys, "import", str(arc), "--replace")
    assert code == 0, said
    assert K.set_aside_path(store.kn).read_bytes() == kept
    for kept_store in store.root.joinpath(".synapt").glob("recall.before-import-*"):
        assert (kept_store / K.SET_ASIDE_NAME).exists()


# ---- A. only an active fact is offered --------------------------------------------------------------------------

@pytest.mark.parametrize("status", ["retracted", "archived", "contradicted", "superseded"])
def test_only_an_active_fact_is_offered(store, capsys, status):
    clash(store.kn, status=status)
    K.compact_knowledge(store.kn)
    [entry] = aside(store.kn)
    assert entry["status"] == status
    code, out = cli(capsys, "hidden")
    assert code == 0 and entry["new_id"] not in out
    assert "none to bring back" in out and "1 more kept with the status they had" in out
    code, out = cli(capsys, "hidden", "--restore", entry["new_id"])
    assert code == 5 and f"with the status {status}" in out
    assert len(aside(store.kn)) == 1 and lines_with(store.kn, "zqalpha") == 0


# ---- B. redact reaches the file ---------------------------------------------------------------------------------

@pytest.mark.parametrize("by", ["lost id", "id it comes back under"])
def test_redact_rewrites_the_entry_and_a_second_tidy_adds_no_old_words(store, capsys, monkeypatch, by):
    node_id = clash(store.kn, first="zqalpha zqsecretword")
    monkeypatch.setattr(K, "_put", _stop)
    with pytest.raises(KeyboardInterrupt):
        K.compact_knowledge(store.kn)  # set aside; the store still holds the line
    monkeypatch.setattr(K, "_put", REAL_PUT)
    [entry] = aside(store.kn)
    value = store.tmp / "value.txt"
    value.write_text("zqsecretword", encoding="utf-8")
    code, out = cli(capsys, "redact", "--id", node_id if by == "lost id" else entry["new_id"],
                    "--value-file", str(value))
    assert f"left in the facts a build set aside ({K.set_aside_path(store.kn)}): 0" in out, out
    assert lines_with(K.set_aside_path(store.kn), "zqsecretword") == 0
    [backup] = store.kn.parent.glob(f"redact-backups/*/{K.SET_ASIDE_NAME}")
    assert lines_with(backup, "zqalpha") == 1 and lines_with(backup, "zqsecretword") == 0
    if os.name != "nt":
        assert oct(os.stat(backup).st_mode & 0o777) == oct(0o600)
    [again] = aside(store.kn)
    assert (again["key"], again["new_id"]) != (entry["key"], entry["new_id"])
    assert again["new_id"] == back_id(again["text"])
    K.compact_knowledge(store.kn)
    assert len(aside(store.kn)) == 1
    assert lines_with(K.set_aside_path(store.kn), "zqsecretword") == 0
    assert lines_with(store.kn, "zqsecretword") == 0


# ---- C. the file cannot be written ------------------------------------------------------------------------------

def _no_room(*a):
    raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))


@pytest.mark.parametrize("name", ROADS)
def test_a_set_aside_that_cannot_be_written_stops_the_tidy_and_not_the_build(store, capsys, monkeypatch, name):
    clash(store.kn)
    monkeypatch.setattr(K, "_append_entries", _no_room)
    if name in ("compact", "dedup"):
        if name == "dedup":
            K.append_node(made("zqtwin a fact said twice", FIRST, id="twin00000001"), store.kn)
            K.append_node(made("zqtwin a fact said twice", SECOND, id="twin00000002"), store.kn)
        before = store.kn.read_bytes()
        with pytest.raises(K.SetAsideFailed, match=os.strerror(errno.ENOSPC)):
            if name == "compact":
                K.compact_knowledge(store.kn)
            else:
                K.dedup_knowledge_nodes(project_dir=store.root)
        assert store.kn.read_bytes() == before
        return
    if name == "import":
        arc = other_store(store, "other", "zqother a fact from the other machine")
        before = store.kn.read_bytes()
        code, out = cli(capsys, "import", str(arc), "--merge")
        assert code == 0, out
        assert store.kn.read_bytes() == before
        assert sum("was NOT rewritten and is as it was" in line for line in out.splitlines()) == 1
        return
    before = store.kn.read_bytes()
    out = road(store, capsys, name)
    assert store.kn.read_bytes() == before
    if name != "mcp":
        assert sum("NOT DONE, your saved facts are as they were" in line for line in out.splitlines()) == 1, out
    assert project_index_dir().joinpath("recall.db").exists() or any(project_index_dir().iterdir())


@pytest.mark.skipif(os.name == "nt" or (hasattr(os, "geteuid") and os.geteuid() == 0),
                    reason="needs mode bits, and a user who is not root (root writes a file whatever its mode)")
def test_a_set_aside_file_the_user_may_not_write_stops_the_tidy(store):
    clash(store.kn)
    f = K.set_aside_path(store.kn)
    f.write_bytes(b"")
    f.chmod(0o400)
    before = store.kn.read_bytes()
    with pytest.raises(K.SetAsideFailed):
        K.compact_knowledge(store.kn)
    assert store.kn.read_bytes() == before


def test_a_folder_in_the_place_of_the_file_stops_the_tidy(store, capsys):
    clash(store.kn)
    K.set_aside_path(store.kn).mkdir()
    before = store.kn.read_bytes()
    out = road(store, capsys, "build")
    assert store.kn.read_bytes() == before
    assert sum("NOT DONE" in line for line in out.splitlines()) == 1


# ---- D. "only you can read the file" ----------------------------------------------------------------------------

def _build_line(store, capsys):
    clash(store.kn)
    out = road(store, capsys, "build")
    return [line for line in out.splitlines() if "set aside, because" in line]


@pytest.mark.skipif(os.name == "nt", reason="Windows has no mode bits to read back")
def test_owner_only_is_said_where_the_mode_read_back_says_so(store, capsys):
    [line] = _build_line(store, capsys)
    assert "Only you can read the file" in line


@pytest.mark.parametrize("side", ["windows", "a disk that ignores modes"])
def test_owner_only_is_not_said_where_it_is_not_true(store, capsys, monkeypatch, side):
    if side == "windows":
        monkeypatch.setattr(K, "_MODES_APPLY", False)
    else:
        if os.name == "nt":
            pytest.skip("Windows has no mode bits")
        os.close(os.open(K.set_aside_path(store.kn), os.O_WRONLY | os.O_CREAT, 0o644))
        os.chmod(K.set_aside_path(store.kn), 0o644)
    [line] = _build_line(store, capsys)
    assert "Only you can read" not in line


# ---- E. ids and counts only -------------------------------------------------------------------------------------

def test_no_word_of_a_set_aside_fact_is_printed_but_by_show_and_restore(store, capsys, caplog):
    caplog.set_level(logging.DEBUG)
    clash(store.kn, first="zqplantedword")
    said = [road(store, capsys, "build")]
    clash(store.kn, first="zqplantedword two", second="zqbeta two", days=(4, 5))
    said.append(road(store, capsys, "import"))
    clash(store.kn, first="zqplantedword three", second="zqbeta three", days=(6, 7))
    said.append(road(store, capsys, "dedup") + capsys.readouterr().out)
    clash(store.kn, first="zqplantedword four", second="zqbeta four", days=(8, 9))
    said.append(road(store, capsys, "mcp"))
    said.append(cli(capsys, "hidden")[1])
    planted = {back_id(fact(m)): fact(m) for m in ("zqplantedword", "zqplantedword two", "zqplantedword three",
                                                    "zqplantedword four")}
    assert set(planted) <= {e["new_id"] for e in aside(store.kn)}
    first, *rest = planted
    said.append(cli(capsys, "hidden", "--drop", rest[0])[1])
    said.append(cli(capsys, "hidden", "--show", first[:8])[1])
    said.append(caplog.text)
    # Not the word, and no other piece of a fact either: a line that prints the end of a fact is no safer.
    pieces = {text[i:i + 30] for text in planted.values() for i in range(0, len(text) - 30, 5)}
    for out in said:
        assert "zqplantedword" not in out
        assert not [p for p in pieces if p in out]
    # The build and the import name what they set aside; the dedup called on its own says nothing.
    assert first in said[0] and rest[0] in said[1]
    assert all(new_id in said[4] for new_id in planted)
    code, out = cli(capsys, "hidden", "--show", first)
    assert code == 0 and planted[first] in out
    code, out = cli(capsys, "hidden", "--restore", first)
    assert code == 0 and planted[first] in out


# ---- G. drop ----------------------------------------------------------------------------------------------------

def test_drop_takes_one_full_id_and_nothing_it_does_not_know(store, capsys):
    clash(store.kn)
    clash(store.kn, first="zqgamma", second="zqdelta", days=(4, 5))
    K.compact_knowledge(store.kn)
    first, second, third = aside(store.kn)
    before = K.set_aside_path(store.kn).read_bytes()
    for unknown in (first["new_id"][:8], first["id"], "000000000000"):
        code, out = cli(capsys, "hidden", "--drop", unknown)
        assert code == 4 and "nothing was changed" in out
    assert K.set_aside_path(store.kn).read_bytes() == before
    code, out = cli(capsys, "hidden", "--drop", first["new_id"])
    assert code == 0
    assert aside(store.kn) == [second, third]
    assert cli(capsys, "hidden", "--drop", first["new_id"])[0] == 4


def test_drop_says_what_is_gone_and_what_may_still_stand(store, capsys):
    clash(store.kn)
    K.compact_knowledge(store.kn)
    [entry] = aside(store.kn)
    code, out = cli(capsys, "hidden", "--drop", entry["new_id"])
    assert code == 0
    assert "the last saved copy of this fact is gone from this store" in out
    assert "transcript it came from may still be in the store" in out
    assert "for good" not in out
    code, out = cli(capsys, "hidden", "--help")
    assert "for good" not in out and "--show" in out


# ---- J. show ------------------------------------------------------------------------------------------------------

def test_show_prints_the_words_and_changes_nothing(store, capsys):
    clash(store.kn)
    K.compact_knowledge(store.kn)
    [entry] = aside(store.kn)
    before = store.kn.read_bytes(), K.set_aside_path(store.kn).read_bytes()
    code, out = cli(capsys, "hidden", "--show", entry["new_id"])
    assert code == 0, out
    assert fact("zqalpha") in out
    assert "status active" in out and "made 2026-11-02" in out
    assert "Nothing was changed: the fact is still set aside." in out.splitlines()
    assert (store.kn.read_bytes(), K.set_aside_path(store.kn).read_bytes()) == before
    assert aside(store.kn) == [entry]
    code, out = cli(capsys, "hidden")
    assert code == 0 and entry["new_id"] in out
    assert out.index("--show <id>") < out.index("--restore <id>") < out.index("--drop <id>")


def test_show_knows_one_full_id_only(store, capsys):
    clash(store.kn)
    K.compact_knowledge(store.kn)
    [entry] = aside(store.kn)
    before = store.kn.read_bytes(), K.set_aside_path(store.kn).read_bytes()
    pieces = {fact("zqalpha")[i:i + 30] for i in range(0, len(fact("zqalpha")) - 30, 5)}
    for unknown in (entry["new_id"][:8], entry["id"], "000000000000"):
        code, out = cli(capsys, "hidden", "--show", unknown)
        assert code == 4, out
        assert "zqalpha" not in out and not [p for p in pieces if p in out]
    assert (store.kn.read_bytes(), K.set_aside_path(store.kn).read_bytes()) == before


def test_show_prints_a_retracted_entry_with_its_status(store, capsys):
    clash(store.kn, status="retracted")
    K.compact_knowledge(store.kn)
    [entry] = aside(store.kn)
    code, out = cli(capsys, "hidden", "--show", entry["new_id"])
    assert code == 0 and "status retracted" in out and fact("zqalpha") in out


# ---- K. the roads named without a row -----------------------------------------------------------------------------

def test_consolidate_ends_as_it_does_when_its_dedup_cannot_set_aside(store, monkeypatch, caplog):
    import synapt.recall.consolidate as cons
    from synapt.recall.sharding import live_store_path
    from synapt.recall.storage import RecallDB

    class Model:
        def chat(self, messages, **_):
            return json.dumps({"nodes": [{
                "action": "create", "content": "Run bounce_worker.py with BATCH_SIZE=40", "category":
                "convention", "confidence": 0.7, "tags": [], "contradiction_note": "", "source_turns": []}]})

    db = live_store_path(project_index_dir(store.root))
    db.parent.mkdir(parents=True, exist_ok=True)
    RecallDB(db).close()
    journal = store.tmp / "journal.jsonl"
    with open(journal, "w", encoding="utf-8", newline="") as f:
        for i in range(4):
            f.write(json.dumps({
                "timestamp": f"2026-11-01T00:0{i}:00+00:00", "session_id": f"zqs-{i}", "branch": "main",
                "focus": f"bounce queue sender attempt {i}", "done": ["bounce queue sender"], "decisions": [],
                "next_steps": [], "files_modified": [], "git_log": [], "auto": False, "enriched": True}) + "\n")
    monkeypatch.setenv("SYNAPT_DISABLE_ENTITY_COLLECTION", "1")
    monkeypatch.delenv("SYNAPT_USE_EXTRACT", raising=False)
    monkeypatch.setattr(cons, "_get_consolidation_client", lambda *a, **k: Model())
    clash(store.kn)
    K.append_node(made("zqtwin a fact said twice", FIRST, id="twin00000001"), store.kn)
    K.append_node(made("zqtwin a fact said twice", SECOND, id="twin00000002"), store.kn)
    seen = {}
    real = cons.dedup_knowledge_nodes

    def dedup(**kw):
        seen["before"] = store.kn.read_bytes()
        monkeypatch.setattr(K, "_append_entries", _no_room)
        try:
            return real(**kw)
        finally:
            monkeypatch.setattr(K, "_append_entries", REAL_APPEND)
            seen["after"] = store.kn.read_bytes()

    monkeypatch.setattr(cons, "dedup_knowledge_nodes", dedup)
    caplog.set_level(logging.WARNING)
    result = cons.consolidate(project_dir=store.root, model="m-test", min_entries=3,
                              explicit_journal_path=journal, explicit_knowledge_path=store.kn)
    assert result.nodes_created == 1 and result.nodes_deduped == 0
    assert seen["after"] == seen["before"]
    assert lines_with(store.kn, "zqalpha") == 1 and aside(store.kn) == []
    assert sum("Post-consolidation dedup NOT DONE" in r.getMessage() for r in caplog.records) == 1


def test_a_store_that_holds_only_the_set_aside_file_holds_data(store, capsys):
    clash(store.kn)
    K.compact_knowledge(store.kn)
    kept = K.set_aside_path(store.kn).read_bytes()
    store.kn.unlink()
    assert sorted(p.name for p in store.kn.parent.iterdir() if not p.name.endswith(".lock")) == [K.SET_ASIDE_NAME]
    assert A.store_holds_data(store.kn.parent)
    arc = other_store(store, "other", "zqother a fact from the other machine")
    code, out = cli(capsys, "import", str(arc))
    assert code != 0 and "already holds data" in out
    assert K.set_aside_path(store.kn).read_bytes() == kept and not store.kn.exists()


# ---- H. one verb, two parts -------------------------------------------------------------------------------------

def _merge_hidden(kn):
    hider = made("zqhider the cache lives in the home folder", FIRST, id="hider0000001")
    hidden = made("zqhidden the cache lives in the work folder", FIRST, id="hidden000001", status="contradicted",
                  superseded_by="hider0000001", contradiction_note="Merged (same words)")
    K.append_node(hider, kn)
    K.append_node(hidden, kn)


@pytest.mark.parametrize("merged", [False, True])
@pytest.mark.parametrize("set_by_build", [False, True])
def test_the_list_says_only_true_things_with_each_part_empty_and_full(store, capsys, merged, set_by_build):
    if merged:
        _merge_hidden(store.kn)
    if set_by_build:
        clash(store.kn)
        K.compact_knowledge(store.kn)
    code, out = cli(capsys, "hidden")
    assert code == 0
    assert ("none to bring back" in out) is not set_by_build
    assert (back_id(fact("zqalpha")) in out) is set_by_build
    assert ("--drop <id>" in out) is set_by_build
    assert ("No facts hidden by a merge" in out) is not merged
    assert ("hidden000001" in out) is merged


def test_restore_looks_in_both_parts(store, capsys):
    _merge_hidden(store.kn)
    clash(store.kn)
    K.compact_knowledge(store.kn)
    assert cli(capsys, "hidden", "--restore", "hidden000001")[0] == 0
    assert cli(capsys, "hidden", "--restore", back_id(fact("zqalpha")))[0] == 0
    assert cli(capsys, "hidden", "--restore", "000000000000")[0] == 4
    active = {n.id for n in K.read_nodes(store.kn, status="active")}
    assert {"hidden000001", back_id(fact("zqalpha"))} <= active


# ---- I. the lock ------------------------------------------------------------------------------------------------

PROBE = (
    "import fcntl, sys\n"
    "f = open(sys.argv[1], 'rb')\n"
    "try: fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB); print('free')\n"
    "except OSError: print('busy')\n"
)


def _probe(path):
    return subprocess.run([sys.executable, "-c", PROBE, str(path)], capture_output=True, text=True,
                          timeout=60).stdout.strip()


@pytest.mark.skipif(os.name == "nt", reason="the probe uses flock, which Windows does not have")
@pytest.mark.parametrize("writer", ["tidy", "redact", "drop", "restore"])
def test_every_writer_of_the_file_holds_its_lock_from_its_read_to_its_write(store, capsys, monkeypatch, writer):
    """Read from another process at the write itself, so a lock let go early, or never taken, is seen and not raced."""
    node_id = clash(store.kn, first="zqalpha zqsecretword")
    clash(store.kn, first="zqgamma", second="zqdelta", days=(4, 5))
    file = K.set_aside_path(store.kn)
    if writer != "tidy":
        K.compact_knowledge(store.kn)
    seen = []
    real_read, real_put = K._set_aside_lines, K._put

    def read(f):
        if Path(f) == file:
            seen.append(("read", _probe(file)))
        return real_read(f)

    def put(f, p, data):
        if Path(p) == file:
            seen.append(("write", _probe(file)))
        return real_put(f, p, data)

    monkeypatch.setattr(K, "_set_aside_lines", read)
    monkeypatch.setattr(K, "_put", put)
    real_append = K._append_entries

    def append(held, data):
        seen.append(("write", _probe(file)))
        return real_append(held, data)

    monkeypatch.setattr(K, "_append_entries", append)
    if writer == "tidy":
        K.compact_knowledge(store.kn)
    elif writer == "redact":
        value = store.tmp / "value.txt"
        value.write_text("zqsecretword", encoding="utf-8")
        cli(capsys, "redact", "--id", node_id, "--value-file", str(value))
    elif writer == "drop":
        assert K.drop_set_aside(back_id(fact("zqgamma")))
    else:
        assert K.restore_set_aside(back_id(fact("zqgamma")))[0] == "back"
    writes = [w for w in seen if w[0] == "write"]
    assert writes and all(state == "busy" for _, state in writes), seen
    assert ("read", "busy") in seen, seen


def test_a_redact_and_a_tidy_one_after_the_other_lose_no_entry(store, capsys):
    node_id = clash(store.kn, first="zqalpha zqsecretword")
    K.compact_knowledge(store.kn)
    value = store.tmp / "value.txt"
    value.write_text("zqsecretword", encoding="utf-8")
    cli(capsys, "redact", "--id", node_id, "--value-file", str(value))
    clash(store.kn, first="zqgamma", second="zqdelta", days=(4, 5))
    K.compact_knowledge(store.kn)
    assert len(aside(store.kn)) == 3


# ---- J. the way back --------------------------------------------------------------------------------------------

def test_a_restored_fact_is_in_the_file_and_the_index_and_stays_after_the_next_build(store, capsys):
    from synapt.recall import server as S

    road(store, capsys, "build")
    clash(store.kn)
    transcript(store.tmp / "src", "s1aaaaaa-0000-0000-0000-000000000002", "zqtranscripttwo")
    code, out = cli(capsys, "build", "--no-embeddings", "--source", str(store.tmp / "src"))
    new_id = back_id(fact("zqalpha"))
    assert new_id in out
    code, out = cli(capsys, "hidden", "--restore", new_id)
    assert code == 0 and fact("zqalpha") in out
    assert aside(store.kn) == []
    assert new_id in {n.id for n in K.read_nodes(store.kn, status="active")}
    assert "zqalpha" in S.recall_search("zqalpha")
    transcript(store.tmp / "src", "s1aaaaaa-0000-0000-0000-000000000003", "zqtranscriptthree")
    code, out = cli(capsys, "build", "--no-embeddings", "--source", str(store.tmp / "src"))
    assert code == 0 and aside(store.kn) == [] and "set aside" not in out
    assert "zqalpha" in S.recall_search("zqalpha") and "zqbeta" in S.recall_search("zqbeta")
    assert cli(capsys, "hidden", "--restore", new_id)[0] == 4


def test_a_short_fact_a_longer_one_begins_with_comes_back_under_an_id_of_its_own(store, capsys):
    short = "zqshort " + (WORDS * 3)[:292].rsplit(" ", 1)[0]
    a, b = made(short, FIRST), made(short + " zqlongwordthatcrossesthemark and a tail", SECOND)
    assert a.id == b.id == back_id(short), "the planted pair does not share an id"
    raw(store.kn, a.to_dict(), dict(b.to_dict(), revision=1))
    K.compact_knowledge(store.kn)
    [entry] = aside(store.kn)
    assert entry["new_id"] != a.id
    assert cli(capsys, "hidden", "--restore", entry["new_id"])[0] == 0
    assert {n.content for n in K.read_nodes(store.kn)} == {short, b.content}


# ---- the real defaults ------------------------------------------------------------------------------------------

MAKE = (
    "import sys; from pathlib import Path; from synapt.recall import knowledge as K\n"
    "kn = K._knowledge_path()\n"
    "print('store', kn)\n"
    "if str(kn) != sys.argv[2]: sys.exit('not the store of this row, so nothing is written')\n"
    "for mark, when in (('zqalpha', '2026-11-02T10:00:00+00:00'), ('zqbeta', '2026-11-03T10:00:00+00:00')):\n"
    "    n = K.KnowledgeNode.create(sys.argv[1].replace('MARK', mark), 'fact')\n"
    "    n.created_at = n.updated_at = when\n"
    "    K.append_node(n, kn)\n"
)
RUN = "import sys; from synapt.recall.cli import main; sys.argv[0] = 'synapt-recall'; main()"


def test_the_command_on_a_fresh_store_with_nothing_set(tmp_path, monkeypatch):
    """The command as a child, nothing patched, no store root named: the store is the one the project folder makes."""
    root, home = fresh(tmp_path, monkeypatch, root_var=False)
    env = {k: v for k, v in os.environ.items()
           if k not in ("SYNAPT_RECALL_ROOT", "GRIPSPACE_ROOT", "HF_TOKEN", "PYTHONPATH")}
    env["PYTHONPATH"] = SRC
    env["PYTHONIOENCODING"] = "utf-8"  # the pipe is read as UTF-8 below; Windows would write its own code page
    if os.name == "nt":
        env.setdefault("SYSTEMROOT", os.environ.get("SYSTEMROOT", r"C:\Windows"))

    def run(*argv, code=RUN):
        done = subprocess.run([sys.executable, "-c", code, *argv], cwd=root, env=env, capture_output=True,
                              text=True, encoding="utf-8", timeout=600)
        return done.returncode, done.stdout + done.stderr

    rc, out = run(fact("MARK"), str(root / ".synapt" / "recall" / "knowledge.jsonl"), code=MAKE)
    assert rc == 0, out
    transcript(tmp_path / "src", "s9aaaaaa-0000-0000-0000-000000000001", "zqtranscript")
    rc, out = run("build", "--source", str(tmp_path / "src"))
    assert rc == 0, out
    new_id = back_id(fact("zqalpha"))
    assert new_id in out and "zqalpha" not in out
    rc, out = run("hidden")
    assert rc == 0 and new_id in out and "zqalpha" not in out
    rc, out = run("hidden", "--restore", new_id)
    assert rc == 0 and fact("zqalpha") in out
    for mark in ("zqalpha", "zqbeta"):
        rc, out = run("search", mark)
        assert rc == 0 and mark in out, out
    stores = sorted(p.parent for p in tmp_path.rglob("recall") if p.parent.name == ".synapt" and p.is_dir())
    assert stores == [root / ".synapt"], f"a store other than the one made: {stores}"


# ---- F. an entry carries the rest of its record -----------------------------------------------------------------

RECORD = {"confidence": 0.9, "tags": ["zqtagone", "zqtagtwo"], "source_sessions": ["s-one"],
          "source_turns": ["s-one:4"], "valid_from": "2026-10-01T00:00:00+00:00",
          "valid_until": "2026-12-01T00:00:00+00:00"}


def set_aside_one(store, monkeypatch, **first_fields):
    """The first fact of a clash set aside; the store still holds its line, as a stop before the replace leaves it."""
    node_id = clash(store.kn, **first_fields)
    monkeypatch.setattr(K, "_put", _stop)
    with pytest.raises(KeyboardInterrupt):
        K.compact_knowledge(store.kn)
    monkeypatch.setattr(K, "_put", REAL_PUT)
    return node_id


def index_node(store, node_id):
    from synapt.recall.sharding import live_store_path
    from synapt.recall.storage import RecallDB

    db = RecallDB(live_store_path(project_index_dir(store.root)))
    try:
        return db.get_knowledge_node(node_id)
    finally:
        db.close()


def make_index(store):
    from synapt.recall.sharding import live_store_path
    from synapt.recall.storage import RecallDB

    db = live_store_path(project_index_dir(store.root))
    db.parent.mkdir(parents=True, exist_ok=True)
    RecallDB(db).close()


def test_a_restored_fact_gets_back_the_rest_of_its_record_in_the_file_and_the_index(store, monkeypatch):
    make_index(store)
    tags = RECORD["tags"] + [f"token {SECRET}"]
    set_aside_one(store, monkeypatch, **dict(RECORD, tags=tags))
    [entry] = aside(store.kn)
    assert lines_with(K.set_aside_path(store.kn), SECRET) == 0
    new_id = back_id(fact("zqalpha"))
    assert K.restore_set_aside(new_id)[0] == "back"
    [node] = [n for n in K.read_nodes(store.kn) if n.id == new_id]
    assert {k: getattr(node, k) for k in RECORD} == dict(RECORD, tags=entry["tags"])
    assert entry["tags"][:2] == RECORD["tags"] and SECRET not in entry["tags"][2]
    row = index_node(store, new_id)
    assert row is not None and row["confidence"] == 0.9 and row["tags"] == entry["tags"]
    assert (row["valid_from"], row["valid_until"]) == (RECORD["valid_from"], RECORD["valid_until"])
    assert row["source_sessions"] == ["s-one"] and row["source_turns"] == ["s-one:4"]


def test_an_entry_written_without_the_record_restores_as_before(store, monkeypatch):
    set_aside_one(store, monkeypatch)
    old = {k: v for k, v in aside(store.kn)[0].items() if k not in RECORD}
    K.set_aside_path(store.kn).write_text(json.dumps(old) + "\n", encoding="utf-8")
    assert K.restore_set_aside(old["new_id"])[0] == "back"
    [node] = [n for n in K.read_nodes(store.kn) if n.id == old["new_id"]]
    assert (node.confidence, node.tags, node.source_sessions, node.source_turns) == (0.5, [], [], [])
    assert (node.valid_from, node.valid_until, node.content) == (None, None, fact("zqalpha"))


@pytest.mark.parametrize("name,value", [
    ("confidence", "0.9"), ("confidence", True), ("confidence", float("nan")), ("confidence", 7),
    ("confidence", -1), pytest.param("confidence", 10 ** 400, id="confidence-bigint"), ("confidence", None), ("tags", "zqtagone"),
    ("tags", {"a": 1}), ("source_sessions", "s-one"), ("source_turns", 4), ("valid_from", 5),
    ("valid_until", ["2026-12-01"]), ("valid_from", None)])
def test_a_part_of_the_wrong_kind_falls_back_to_the_default(store, monkeypatch, name, value):
    set_aside_one(store, monkeypatch, **RECORD)
    entry = dict(aside(store.kn)[0], **{name: value})
    K.set_aside_path(store.kn).write_text(json.dumps(entry) + "\n", encoding="utf-8")
    assert K.restore_set_aside(entry["new_id"])[0] == "back"
    [node] = [n for n in K.read_nodes(store.kn) if n.id == entry["new_id"]]
    default = K.KnowledgeNode(id="x", content="x", category="fact", confidence=0.5)
    assert getattr(node, name) == getattr(default, name)
    assert 0 <= node.confidence <= 1


def test_a_list_keeps_only_its_words(store, monkeypatch):
    set_aside_one(store, monkeypatch, **RECORD)
    entry = dict(aside(store.kn)[0], tags=["zqtagone", 3, None, {"a": 1}])
    K.set_aside_path(store.kn).write_text(json.dumps(entry) + "\n", encoding="utf-8")
    assert K.restore_set_aside(entry["new_id"])[0] == "back"
    assert [n.tags for n in K.read_nodes(store.kn) if n.id == entry["new_id"]] == [["zqtagone"]]


def test_a_value_in_a_tag_alone_is_found_and_masked_by_redact(store, capsys, monkeypatch):
    node_id = set_aside_one(store, monkeypatch, tags=["zqtagone", "zqtagsecret"])
    [entry] = aside(store.kn)
    value = store.tmp / "value.txt"
    value.write_text("zqtagsecret", encoding="utf-8")
    code, out = cli(capsys, "redact", "--id", node_id, "--value-file", str(value))
    assert code == 0, out
    assert f"left in the facts a build set aside ({K.set_aside_path(store.kn)}): 0" in out, out
    [again] = aside(store.kn)
    assert again["tags"][0] == "zqtagone" and "zqtagsecret" not in again["tags"][1]
    assert lines_with(K.set_aside_path(store.kn), "zqtagsecret") == 0
    [backup] = store.kn.parent.glob(f"redact-backups/*/{K.SET_ASIDE_NAME}")
    assert lines_with(backup, "zqtagone") == 1 and lines_with(backup, "zqtagsecret") == 0
    assert again["new_id"] == entry["new_id"]  # the text is the same, so the id is too


def test_a_value_in_the_sessions_of_an_entry_is_refused_as_in_the_store(store, capsys, monkeypatch):
    set_aside_one(store, monkeypatch, source_sessions=["s-zqsession"])
    [entry] = aside(store.kn)
    value = store.tmp / "value.txt"
    value.write_text("zqsession", encoding="utf-8")
    code, out = cli(capsys, "redact", "--id", entry["new_id"], "--value-file", str(value))
    assert code == 6 and "set-aside:source_sessions" in out, out
    assert aside(store.kn) == [entry]


def test_the_same_fact_set_aside_again_keeps_the_first_entry(store, monkeypatch):
    set_aside_one(store, monkeypatch, **RECORD)
    [entry] = aside(store.kn)
    later = K._set_aside_entry(entry["id"], entry["text"], "active", entry["created_at"], "fact",
                               dict(RECORD, tags=["zqother"], confidence=0.2))
    assert later["key"] == entry["key"]
    assert K._set_aside([later], store.kn) == []
    assert aside(store.kn) == [entry]


def test_redact_names_the_new_id_and_never_the_value(store, capsys, monkeypatch):
    node_id = set_aside_one(store, monkeypatch, first="zqalpha zqsecretword")
    [entry] = aside(store.kn)
    value = store.tmp / "value.txt"
    value.write_text("zqsecretword", encoding="utf-8")
    code, out = cli(capsys, "redact", "--id", node_id, "--value-file", str(value))
    [again] = aside(store.kn)
    assert again["new_id"] != entry["new_id"]
    assert f"the set-aside fact {entry['new_id']} is now {again['new_id']}" in out, out
    assert "zqsecretword" not in out
    assert cli(capsys, "hidden", "--show", again["new_id"])[0] == 0


def test_show_prints_the_tags_cleaned_and_the_list_does_not(store, capsys, monkeypatch):
    set_aside_one(store, monkeypatch, tags=["zqtagone"])
    [entry] = aside(store.kn)
    entry["tags"] = ["zqtagone", f"token {SECRET}"]  # as a hand edit may leave it
    K.set_aside_path(store.kn).write_text(json.dumps(entry) + "\n", encoding="utf-8")
    code, out = cli(capsys, "hidden", "--show", entry["new_id"])
    assert code == 0 and "tags: zqtagone, token " in out and SECRET not in out, out
    code, out = cli(capsys, "hidden")
    assert code == 0 and "zqtagone" not in out, out


@pytest.mark.parametrize("mine_at", ["2026-11-01T10:00:00+00:00", "2026-11-05T10:00:00+00:00"],
                         ids=["the archive's stands", "this store's stands"])
def test_an_import_whose_fact_shares_an_id_leaves_this_stores_own_fact(store, capsys, mine_at):
    """Two machines, two facts, one cut id: the clash is in no file yet, it comes with the merge."""
    mine = made(fact("zqmine"), mine_at)
    K.append_node(mine, store.kn)
    arc = other_store(store, "other", fact("zqtheirs"))
    code, out = cli(capsys, "import", str(arc), "--merge")
    assert code == 0, out
    standing, = K.read_nodes(store.kn)
    if mine_at < FIRST:
        assert "zqtheirs part" in standing.content
        entry, = aside(store.kn)
        assert "zqmine part" in entry["text"] and entry["new_id"] in out and "zqmine" not in out
        assert cli(capsys, "hidden", "--restore", entry["new_id"])[0] == 0
        assert len(K.read_nodes(store.kn)) == 2
    else:
        assert "zqmine part" in standing.content and aside(store.kn) == []


def test_an_import_of_the_same_fact_with_other_words_sets_nothing_aside(store, capsys):
    """One creation on both machines, edited on the other one: an older version of the fact that stands, no lost fact."""
    K.append_node(made(fact("zqsame"), FIRST), store.kn)
    arc = other_store(store, "other", fact("zqedited"))
    code, out = cli(capsys, "import", str(arc), "--merge")
    assert code == 0, out
    standing, = K.read_nodes(store.kn)
    assert "zqedited part" in standing.content and aside(store.kn) == []

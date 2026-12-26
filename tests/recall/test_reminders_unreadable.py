"""Rows for a reminders file that cannot be read: it never reads as empty and is never written over.

Made-up stores in a folder of the row's own, made-up words. A file that is not JSON, not a list, or not UTF-8 is
said by every read and kept beside itself before an add writes; an entry that is not a reminder, and a key this
version does not know, go back into the file as they were.
"""

from __future__ import annotations

import json
import logging
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from synapt.recall import cli
from synapt.recall import reminders as R
from synapt.recall.archive import _merge_reminders, import_notes

PRIVATE = "water the made-up ferns by the shed"
ONE = {"id": "aaaa1111", "text": PRIVATE, "created_at": "2026-01-01T00:00:00+00:00", "sticky": False,
       "shown_count": 0}
TWO = dict(ONE, id="bbbb2222", text="another made-up one")
GOOD = json.dumps([ONE], indent=2)
DAMAGES = {
    "missing-bracket": GOOD.rstrip("]").encode(),
    "not-a-list": json.dumps(ONE).encode(),
    "not-utf8": GOOD.replace("shed", "shed \xff").encode("latin-1"),
    "too-deep": b"[" * 100_000,
}
ODD = [ONE, {"id": "cccc3333", "text": "no date on this made-up one"}, "a bare string", 7, None,
       dict(TWO, colour="green", sticky=True)]


@pytest.fixture
def store(tmp_path, monkeypatch):
    root = tmp_path / "proj"
    (root / ".synapt" / "recall").mkdir(parents=True)
    monkeypatch.setenv("SYNAPT_RECALL_ROOT", str(root))
    return root / ".synapt" / "recall" / "reminders.json"


def remind(capsys, *argv):
    """The real ``remind`` command in this process: (exit code, stdout, stderr)."""
    args = cli.make_parser().parse_args(["remind", *argv])
    capsys.readouterr()
    try:
        cli.cmd_remind(args)
        rc = 0
    except SystemExit as e:
        rc = e.code
    out, err = capsys.readouterr()
    return rc, out, err


def copies(path: Path) -> list[Path]:
    return sorted(path.parent.glob(path.name + ".damaged-*"))


# --- A: a file that cannot be read --------------------------------------------------------------------------------


@pytest.mark.parametrize("damage", DAMAGES)
def test_a_read_alone_says_the_file_cannot_be_read_and_writes_nothing(store, capsys, damage):
    store.write_bytes(DAMAGES[damage])
    before = os.stat(store)
    rc, out, err = remind(capsys, "--list")
    assert rc == 1 and "No reminders" not in out + err
    assert "cannot be read" in err and str(store) in err
    rc, out, err = remind(capsys, "--pending")
    assert rc == 0 and len(out.splitlines()) == 1 and "cannot be read" in out and "Traceback" not in out + err
    for action in ("list", "pending"):
        said = R_tool(action=action)
        assert "cannot be read" in said and "No reminders" not in said and "No pending" not in said
    with pytest.raises(R.RemindersUnreadable):
        R.load_reminders(store)
    with pytest.raises(R.RemindersUnreadable):
        R.pop_pending(store)
    with pytest.raises(R.RemindersUnreadable):
        R.mark_shown(None, store)
    after = os.stat(store)
    assert store.read_bytes() == DAMAGES[damage] and (after.st_ino, after.st_mtime_ns) == (before.st_ino, before.st_mtime_ns)
    assert copies(store) == []


def R_tool(**kw) -> str:
    from synapt.recall.server import recall_remind

    return recall_remind(**kw)


@pytest.mark.parametrize("by", ["command", "tool"])
@pytest.mark.parametrize("damage", DAMAGES)
def test_a_add_keeps_the_file_beside_itself_with_its_mode_then_saves(store, capsys, damage, by):
    store.write_bytes(DAMAGES[damage])
    os.chmod(store, 0o640)
    mode = stat.S_IMODE(store.stat().st_mode)  # 0o640 here; Windows keeps only the read-only bit
    if by == "command":
        rc, said, _ = remind(capsys, "a second made-up note")
        assert rc == 0
    else:
        said = R_tool(action="add", text="a second made-up note")
    kept = copies(store)
    assert len(kept) == 1 and kept[0].read_bytes() == DAMAGES[damage]
    assert stat.S_IMODE(kept[0].stat().st_mode) == mode
    assert ":" not in kept[0].name
    assert [r.text for r in R.load_reminders(store)] == ["a second made-up note"]
    assert "could not be read" in said and str(kept[0]) in said and "mended by hand" in said
    assert said.count("could not be read") == 1


def test_a_second_damaged_file_does_not_replace_the_first_kept_copy(store):
    store.write_bytes(DAMAGES["missing-bracket"])
    R.add_reminder("first made-up note", path=store)
    (kept1,) = copies(store)
    store.write_bytes(DAMAGES["not-a-list"])
    R.add_reminder("second made-up note", path=store)
    store.write_bytes(DAMAGES["missing-bracket"])  # the same bytes again, in the same second most likely
    R.add_reminder("third made-up note", path=store)
    kept = copies(store)
    assert len(kept) == 3 and kept1 in kept
    assert kept1.read_bytes() == DAMAGES["missing-bracket"]
    assert sorted(p.read_bytes() for p in kept) == sorted([DAMAGES["missing-bracket"], DAMAGES["not-a-list"],
                                                           DAMAGES["missing-bracket"]])


def test_a_copy_that_cannot_be_made_refuses_the_reminder_and_leaves_the_file(store, capsys, monkeypatch):
    from synapt.recall import transcript_pack

    def no_room(*a, **k):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(transcript_pack, "_set_aside", no_room)
    store.write_bytes(DAMAGES["missing-bracket"])
    rc, out, err = remind(capsys, "a made-up note")
    assert rc == 1 and "Added" not in out and "nothing was saved" in err
    with pytest.raises(R.RemindersUnreadable, match="nothing was saved"):
        R.add_reminder("a made-up note", path=store)
    assert "nothing was saved" in R_tool(action="add", text="a made-up note")
    assert store.read_bytes() == DAMAGES["missing-bracket"] and copies(store) == []


def test_a_session_start_with_a_damaged_file_says_one_line_and_never_fails(store, tmp_path):
    from unittest.mock import patch

    store.write_bytes(DAMAGES["missing-bracket"])
    with patch("synapt.recall.journal._get_branch", return_value=None):
        lines = cli.generate_startup_context(store.parent.parent.parent, include_continuity=False)
    said = [x for x in "\n".join(lines).splitlines() if "reminders" in x.lower()]
    assert len(said) == 1 and "cannot be read" in said[0] and str(store) in said[0]
    assert store.read_bytes() == DAMAGES["missing-bracket"] and copies(store) == []


def test_a_session_start_hook_as_a_child_says_it_and_exits_0(store, tmp_path):
    store.write_bytes(DAMAGES["not-utf8"])
    env = dict(os.environ, HOME=str(tmp_path / "home"), SYNAPT_RECALL_ROOT=str(store.parent.parent.parent))
    (tmp_path / "home").mkdir()
    code = "import sys; sys.argv = ['synapt', 'hook', 'session-start']; from synapt.recall.cli import main; main()"
    p = subprocess.run([sys.executable, "-c", code], input='{"source": "startup"}', capture_output=True, text=True,
                       env=env, cwd=store.parent.parent.parent, timeout=300, encoding="utf-8")
    assert p.returncode == 0, p.stderr
    said = [x for x in p.stdout.splitlines() if "reminders file" in x]
    assert len(said) == 1 and "cannot be read" in said[0]
    assert "Traceback" not in p.stdout + p.stderr
    assert store.read_bytes() == DAMAGES["not-utf8"]


def test_an_empty_file_holds_nothing_to_keep(store, capsys):
    store.write_bytes(b"")
    rc, out, _ = remind(capsys, "--list")
    assert rc == 0 and out.strip() == "No reminders."
    R.add_reminder("a made-up note", path=store)
    assert copies(store) == []
    assert [r.text for r in R.load_reminders(store)] == ["a made-up note"]


def test_a_file_that_cannot_be_opened_is_said_and_nothing_is_written(store, capsys):
    store.mkdir()  # a folder where the file should be: reading it is an OSError, not damage
    rc, out, err = remind(capsys, "--list")
    assert rc == 1 and "could not be read" in err and "No reminders" not in out
    rc, out, err = remind(capsys, "a made-up note")
    assert rc == 1 and "Added" not in out and "could not be read" in err
    rc, out, _ = remind(capsys, "--pending")
    assert rc == 0 and len(out.splitlines()) == 1
    assert store.is_dir() and list(store.iterdir()) == [] and copies(store) == []


def test_no_text_of_a_reminder_in_a_log_or_an_error(store, capsys, caplog):
    caplog.set_level(logging.DEBUG)
    store.write_bytes(DAMAGES["missing-bracket"])
    seen = [remind(capsys, "--list"), remind(capsys, "--pending"), R_tool(action="list")]
    R.add_reminder("a made-up note", path=store)  # no caller to show it: the log says where
    assert "kept as" in caplog.text
    store.write_bytes(DAMAGES["not-utf8"])
    seen += [remind(capsys, "a made-up note"), remind(capsys, "--clear", "zzzz9999")]
    words = ("ferns", "shed")
    assert all(w not in str(seen) + caplog.text for w in words)


# --- B: entries that cannot be read, keys this version does not know -----------------------------------------------


@pytest.mark.parametrize("step", ["add", "pop_pending", "mark_shown", "clear-id", "clear-all"])
def test_b_entries_that_are_no_reminder_go_back_as_they_were(store, step):
    store.write_text(json.dumps(ODD, indent=2), encoding="utf-8")
    if step == "add":
        R.add_reminder("a made-up note", path=store)
    elif step == "pop_pending":
        R.pop_pending(store)
    elif step == "mark_shown":
        R.mark_shown(["aaaa1111"], store)
    elif step == "clear-id":
        R.clear_reminder("aaaa1111", store)
    else:
        R.clear_reminder(None, store)
    items = json.loads(store.read_text(encoding="utf-8"))
    for odd in ODD[1:5]:
        assert items.count(odd) == 1, odd
    colour = [i for i in items if isinstance(i, dict) and i.get("id") == "bbbb2222"]
    if step != "clear-all":
        assert len(colour) == 1 and colour[0]["colour"] == "green"


@pytest.mark.parametrize("by", ["command", "tool"])
def test_b_list_says_how_many_entries_could_not_be_read(store, capsys, by):
    store.write_text(json.dumps(ODD, indent=2), encoding="utf-8")
    if by == "command":
        rc, out, _ = remind(capsys, "--list")
        assert rc == 0
    else:
        out = R_tool(action="list")
    assert "aaaa1111" in out and "bbbb2222" in out
    assert "4 entries in the file could not be read as a reminder" in out


def test_b_a_good_file_is_written_byte_for_byte_as_today(store):
    store.write_text(json.dumps([ONE, TWO], indent=2), encoding="utf-8")
    r = R.add_reminder("a made-up note", path=store)
    # The writer opens the file in text mode, so its line ends are the system's own: two bytes on Windows.
    whole = json.dumps([ONE, TWO, r.to_dict()], indent=2).replace("\n", os.linesep)
    assert store.read_bytes() == whole.encode()
    assert list(r.to_dict()) == ["id", "text", "created_at", "sticky", "shown_count"]
    R.pop_pending(store)
    assert store.read_bytes() == b"[]"


# --- C: import --merge ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("damage", ["missing-bracket", "not-a-list", "not-utf8"])
def test_c_this_stores_unreadable_file_is_kept_before_the_merge_writes(tmp_path, damage):
    src, dst = tmp_path / "in.json", tmp_path / "reminders.json"
    src.write_text(json.dumps([TWO]), encoding="utf-8")
    dst.write_bytes(DAMAGES[damage])
    said = _merge_reminders(src, dst)
    (kept,) = copies(dst)
    assert kept.read_bytes() == DAMAGES[damage] and said == {"reminders_kept": str(kept)}
    assert [i["id"] for i in json.loads(dst.read_text(encoding="utf-8"))] == ["bbbb2222"]
    (note,) = [n for n in import_notes(said) if "reminders" in n]
    assert str(kept) in note and "mended by hand" in note


@pytest.mark.parametrize("damage", ["missing-bracket", "not-a-list", "not-utf8"])
def test_c_an_imported_file_that_cannot_be_read_is_named(tmp_path, damage):
    src, dst = tmp_path / "in.json", tmp_path / "reminders.json"
    src.write_bytes(DAMAGES[damage])
    dst.write_text(GOOD, encoding="utf-8")
    said = _merge_reminders(src, dst)
    assert said == {"reminders_unread": True}
    assert dst.read_text(encoding="utf-8") == GOOD and copies(dst) == []
    assert any("in the archive could not be read" in n for n in import_notes(said))


def test_c_entries_of_this_store_without_an_id_go_back(tmp_path):
    src, dst = tmp_path / "in.json", tmp_path / "reminders.json"
    src.write_text(json.dumps([TWO]), encoding="utf-8")
    dst.write_text(json.dumps(ODD), encoding="utf-8")
    _merge_reminders(src, dst)
    items = json.loads(dst.read_text(encoding="utf-8"))
    for odd in ODD[2:5]:
        assert items.count(odd) == 1, odd


@pytest.mark.parametrize("side", ["local", "imported"])
def test_c_the_whole_import_merge_says_it(tmp_path, side):
    sys.path.insert(0, str(Path(__file__).parent))
    from test_archive import _seed_recall_project
    from synapt.recall.archive import export_recall_archive, import_recall_archive

    local, other = tmp_path / "local", tmp_path / "other"
    for root, tag in ((local, "local"), (other, "other")):
        root.mkdir()
        _seed_recall_project(root, session_id=f"sess-{tag}", chunk_id=f"sess-{tag}:t0", knowledge_id=f"know-{tag}",
                             journal_focus=f"{tag} focus", channel_id=f"msg-{tag}", reminder_id=f"rem-{tag}")
    damaged = (local if side == "local" else other) / ".synapt" / "recall" / "reminders.json"
    damaged.write_bytes(DAMAGES["not-utf8"])
    archive = tmp_path / "x.synapt-archive"
    export_recall_archive(other, archive)
    summary = import_recall_archive(local, archive, mode="merge")
    mine = local / ".synapt" / "recall" / "reminders.json"
    notes = [n for n in import_notes(summary) if "reminders" in n]
    assert len(notes) == 1
    if side == "local":
        (kept,) = copies(mine)
        assert kept.read_bytes() == DAMAGES["not-utf8"] and str(kept) in notes[0]
        assert [i["id"] for i in json.loads(mine.read_text(encoding="utf-8"))] == ["rem-other"]
    else:
        assert "in the archive could not be read" in notes[0]
        assert [i["id"] for i in json.loads(mine.read_text(encoding="utf-8"))] == ["rem-local"]


def test_c_the_kept_copy_is_not_exported(tmp_path):
    import tarfile

    sys.path.insert(0, str(Path(__file__).parent))
    from test_archive import _seed_recall_project
    from synapt.recall.archive import export_recall_archive

    root = tmp_path / "p"
    root.mkdir()
    _seed_recall_project(root, session_id="s", chunk_id="s:t0", knowledge_id="k", journal_focus="f", channel_id="m",
                         reminder_id="r")
    store = root / ".synapt" / "recall" / "reminders.json"
    store.write_bytes(DAMAGES["missing-bracket"])
    R.add_reminder("a made-up note", path=store)
    assert copies(store)
    archive = tmp_path / "x.synapt-archive"
    export_recall_archive(root, archive)
    with tarfile.open(archive) as t:
        names = t.getnames()
    assert any(n.endswith("reminders.json") for n in names)
    assert not any("damaged" in n for n in names)


# --- D: --clear ----------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("by", ["command", "tool"])
def test_d_clear_with_a_wrong_id_says_so_and_how_many_stand(store, capsys, by):
    store.write_text(json.dumps([ONE, TWO], indent=2), encoding="utf-8")
    before = os.stat(store)
    if by == "command":
        rc, out, _ = remind(capsys, "--clear", "zzzz9999")
        assert rc == 0
    else:
        out = R_tool(action="clear", reminder_id="zzzz9999")
    assert "No reminder has the id zzzz9999; 2 stand." in out and "No reminders to clear" not in out
    assert os.stat(store).st_ino == before.st_ino, "a clear that removed nothing wrote the file"


def test_d_clear_all_clears_what_can_be_read_and_keeps_the_rest(store, capsys):
    store.write_text(json.dumps(ODD), encoding="utf-8")
    rc, out, _ = remind(capsys, "--clear")
    assert rc == 0 and "Cleared 2 reminder(s)." in out and "4 entries" in out
    assert json.loads(store.read_text(encoding="utf-8")) == ODD[1:5]


def test_d_clear_on_an_unreadable_file_writes_nothing(store, capsys):
    store.write_bytes(DAMAGES["missing-bracket"])
    rc, out, err = remind(capsys, "--clear")
    assert rc == 1 and "cannot be read" in err
    assert store.read_bytes() == DAMAGES["missing-bracket"] and copies(store) == []


# --- E: an entry with a wrong kind of value in one of its fields ---------------------------------------------------

WRONG = [
    ("id", 7), ("id", None), ("id", ""), ("id", ["x"]),
    ("text", 7), ("text", None), ("text", {"a": 1}),
    ("created_at", 1767225600), ("created_at", None), ("created_at", True),
    ("sticky", "true"), ("sticky", 1), ("sticky", 0), ("sticky", None),
    ("shown_count", "2"), ("shown_count", True), ("shown_count", False), ("shown_count", 1.0), ("shown_count", None),
]


def wrong(name, value) -> dict:
    return {**ONE, "id": "cccc3333", "text": "a made-up call", name: value}


def once_as_it_was(path: Path, entry: dict, sort_keys: bool = False) -> bool:
    """The entry is in the file once, its keys in their order and every value of its own kind.

    The merge writes every entry with its keys sorted, as it always has: *sort_keys* compares it that way.
    """
    items = json.loads(path.read_text(encoding="utf-8"))
    return [json.dumps(i, sort_keys=sort_keys) for i in items].count(json.dumps(entry, sort_keys=sort_keys)) == 1


@pytest.mark.parametrize("name,value", WRONG, ids=[f"{n}={v!r}" for n, v in WRONG])
@pytest.mark.parametrize("step", ["list", "pending", "add", "clear-id", "session-start"])
def test_e_an_entry_with_a_wrong_kind_stops_nothing_and_stays_as_it_was(store, capsys, step, name, value):
    from unittest.mock import patch

    bad = wrong(name, value)
    store.write_text(json.dumps([ONE, bad, TWO], indent=2), encoding="utf-8")
    one = "1 entry in the file could not be read as a reminder"
    if step == "list":
        rc, out, _ = remind(capsys, "--list")
        assert rc == 0 and "aaaa1111" in out and "bbbb2222" in out and one in out
    elif step == "pending":
        rc, out, _ = remind(capsys, "--pending")
        assert rc == 0 and PRIVATE in out and TWO["text"] in out
    elif step == "add":
        rc, out, _ = remind(capsys, "a made-up note")
        assert rc == 0 and "Added reminder" in out
        assert [r.text for r in R.load_reminders(store)] == [PRIVATE, TWO["text"], "a made-up note"]
    elif step == "clear-id":
        rc, out, _ = remind(capsys, "--clear", "aaaa1111")
        assert rc == 0 and "Cleared 1 reminder(s)." in out and one in out
        assert [r.id for r in R.load_reminders(store)] == ["bbbb2222"]
    else:
        with patch("synapt.recall.journal._get_branch", return_value=None):
            out = "\n".join(cli.generate_startup_context(store.parent.parent.parent, include_continuity=False))
        assert PRIVATE in out and TWO["text"] in out
    assert "a made-up call" not in out
    assert once_as_it_was(store, bad) and copies(store) == []


def test_e_a_missing_sticky_or_shown_count_takes_its_default(store, capsys):
    plain = {k: ONE[k] for k in ("id", "text", "created_at")}
    store.write_text(json.dumps([plain]), encoding="utf-8")
    got = R.read_reminders(store)
    assert got.unread == [] and [(r.sticky, r.shown_count) for r in got.reminders] == [(False, 0)]
    rc, out, _ = remind(capsys, "--pending")
    assert rc == 0 and PRIVATE in out and json.loads(store.read_text(encoding="utf-8")) == []


def test_e_an_imported_entry_with_an_id_and_a_wrong_kind_goes_in_and_out_as_it_was(tmp_path):
    bad = wrong("shown_count", "2")
    src, dst, out = tmp_path / "in.json", tmp_path / "reminders.json", tmp_path / "out.json"
    src.write_text(json.dumps([bad]), encoding="utf-8")
    dst.write_text(GOOD, encoding="utf-8")
    _merge_reminders(src, dst)
    assert once_as_it_was(dst, bad, sort_keys=True) and R.read_reminders(dst).unread == [bad]
    _merge_reminders(dst, out)
    assert once_as_it_was(out, bad, sort_keys=True)


# --- the installed command, nothing patched ------------------------------------------------------------------------


def test_real_defaults_an_editor_drops_a_bracket_and_the_first_words_stay_on_disk(tmp_path):
    synapt = Path(sys.executable).parent / ("synapt.exe" if os.name == "nt" else "synapt")
    if not synapt.exists():
        pytest.skip("no installed synapt command beside this python")
    project, home = tmp_path / "proj", tmp_path / "home"
    project.mkdir()
    home.mkdir()
    env = {k: v for k, v in os.environ.items() if k not in ("SYNAPT_RECALL_ROOT", "GRIPSPACE_ROOT")}
    env.update(HOME=str(home), TMPDIR=str(tmp_path))

    def run(*argv):
        return subprocess.run([str(synapt), "recall", "remind", *argv], cwd=project, env=env, capture_output=True,
                              text=True, timeout=300, encoding="utf-8")

    first = run("first made-up words about tulips")
    assert first.returncode == 0, first.stderr
    path = project / ".synapt" / "recall" / "reminders.json"
    text = path.read_text(encoding="utf-8")
    path.write_text(text[: text.rindex("]")], encoding="utf-8")  # an editor drops the closing bracket
    second = run("second made-up words")
    assert second.returncode == 0, second.stderr
    listed = run("--list")
    kept = copies(path)
    assert len(kept) == 1 and "first made-up words about tulips" in kept[0].read_text(encoding="utf-8")
    assert str(kept[0]) in second.stdout
    assert "second made-up words" in listed.stdout and "first made-up" not in listed.stdout


def test_real_defaults_a_count_written_as_text_stops_nothing_and_stays_on_disk(tmp_path):
    synapt = Path(sys.executable).parent / ("synapt.exe" if os.name == "nt" else "synapt")
    if not synapt.exists():
        pytest.skip("no installed synapt command beside this python")
    project, home = tmp_path / "proj", tmp_path / "home"
    project.mkdir()
    home.mkdir()
    env = {k: v for k, v in os.environ.items() if k not in ("SYNAPT_RECALL_ROOT", "GRIPSPACE_ROOT")}
    env.update(HOME=str(home), TMPDIR=str(tmp_path))

    def run(*argv):
        return subprocess.run([str(synapt), "recall", "remind", *argv], cwd=project, env=env, capture_output=True,
                              text=True, timeout=300, encoding="utf-8")

    first = run("first made-up words about tulips")
    assert first.returncode == 0, first.stderr
    path = project / ".synapt" / "recall" / "reminders.json"
    items = json.loads(path.read_text(encoding="utf-8"))
    items[0]["shown_count"] = "2"  # a count written as text, by hand
    path.write_text(json.dumps(items, indent=2), encoding="utf-8")
    bad = items[0]
    second = run("second made-up words")
    assert second.returncode == 0, second.stderr
    listed = run("--list")
    assert listed.returncode == 0, listed.stderr
    assert "second made-up words" in listed.stdout and "1 entry in the file could not be read" in listed.stdout
    pending = run("--pending")
    assert pending.returncode == 0 and "Traceback" not in pending.stdout + pending.stderr, pending.stderr
    assert "second made-up words" in pending.stdout and "tulips" not in pending.stdout
    assert once_as_it_was(path, bad) and copies(path) == []

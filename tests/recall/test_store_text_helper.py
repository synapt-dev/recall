"""Rows for the test helper in ``_store_text``: they test the helper, not recall."""

from __future__ import annotations

import gzip
import io
import json
import os
import sqlite3
import tarfile
import unicodedata
import zipfile

import pytest

import _store_text
from _store_text import ALSO_IN, HARMLESS_WORD, STEP_NAMES, StoreOutsideFolder, files_holding, made_up_store

PLAIN = "Quillfeather-Orbit-7731"
ACCENTED = "Brombeer-Zaunkönig-5520"
ABSENT = "marrowstone-ledger-4410"
FILLER = b"a line about nothing in particular\n" * 20


def _gz(data: bytes) -> bytes:
    return gzip.compress(data, mtime=0)


def _half(data: bytes) -> bytes:
    return data[:len(data) // 2]


def _tar(entries: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w", format=tarfile.USTAR_FORMAT) as archive:
        for name, data in entries.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    return buffer.getvalue()


def _zip(entries: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in entries.items():
            archive.writestr(name, data)
    return buffer.getvalue()


# name -> (file bytes for a text, the form the helper must name)
FORMS = {
    "utf-8.txt": (lambda t: FILLER + t.encode("utf-8") + FILLER, "utf-8"),
    "lower.txt": (lambda t: FILLER + t.lower().encode("utf-8") + FILLER, "lower"),
    "utf-16-le.txt": (lambda t: f"\ufefflabel {t}\r\n".encode("utf-16-le"), "utf-16"),
    "utf-16-be.txt": (lambda t: f"label {t}".encode("utf-16-be"), "utf-16"),
    "json.jsonl": (lambda t: (json.dumps({"said": t}) + "\n").encode("ascii"), "json"),
    "part.txt": (lambda t: FILLER + t[4:-4].encode("utf-8") + FILLER, "part"),
}


@pytest.mark.parametrize("name", FORMS)
def test_each_form_is_found_and_named(tmp_path, name):
    make, form = FORMS[name]
    text = ACCENTED if form == "json" else PLAIN
    (tmp_path / name).write_bytes(make(text))
    (tmp_path / "other.txt").write_bytes(FILLER)

    holding = files_holding(tmp_path, text)

    assert dict(holding) == {name: (form,)}
    assert holding.files_read == 2 and holding.unreadable == {}


def _packed(text: str) -> dict[str, tuple[bytes, tuple[str, ...]]]:
    """name -> (file bytes, forms the helper must name), one per kind of packing."""
    said = FILLER + text.encode("utf-8") + FILLER
    first = _gz(FILLER)
    later = b"not gzip at all\n" + first
    return {
        "one.gz": (_gz(said), ("gzip@0/utf-8",)),
        "second-member.gz": (first + _gz(said), (f"gzip@{len(first)}/utf-8",)),
        "member-in-the-middle.bin": (later + _gz(said) + FILLER, (f"gzip@{len(later)}/utf-8",)),
        "a.zip": (_zip({"notes/a.txt": said, "b.txt": FILLER}), ("zip:notes/a.txt/utf-8",)),
        # A plain tar holds its members' bytes as they are, and zip finds an archive past a prefix.
        "a.tar": (_tar({"notes/a.txt": said, "b.txt": FILLER}), ("utf-8", "tar:notes/a.txt/utf-8")),
        "a.tar.gz": (_gz(_tar({"a.txt": said})), ("gzip@0/utf-8", "gzip@0/tar:a.txt/utf-8")),
        "zip-in-tar.tar": (_tar({"in.zip": _zip({"a.txt": said})}),
                           ("zip:a.txt/utf-8", "tar:in.zip/zip:a.txt/utf-8")),
    }


@pytest.mark.parametrize("name", list(_packed(PLAIN)))
def test_each_kind_of_packing_is_opened(tmp_path, name):
    data, forms = _packed(PLAIN)[name]
    (tmp_path / name).write_bytes(data)

    holding = files_holding(tmp_path, PLAIN)

    assert dict(holding) == {name: forms}
    assert holding.files_read == 1 and holding.unreadable == {}


def test_a_sqlite_file_and_its_wal_are_read_as_bytes(tmp_path):
    db = sqlite3.connect(tmp_path / "s.db")
    try:
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("PRAGMA wal_autocheckpoint=0")
        db.execute("CREATE TABLE t (said TEXT)")
        db.commit()
        db.execute("INSERT INTO t VALUES (?)", (PLAIN,))
        db.commit()
        # Read while the connection still holds the -wal open, before any checkpoint.
        holding = files_holding(tmp_path, PLAIN)
    finally:
        db.close()

    assert holding["s.db-wal"] == ("utf-8",)
    assert "s.db" not in holding


def _plant_everything(folder):
    for name, (make, form) in FORMS.items():
        (folder / "forms").mkdir(exist_ok=True)
        (folder / "forms" / name).write_bytes(make(ACCENTED if form == "json" else PLAIN))
    for name, (data, _) in _packed(PLAIN).items():
        (folder / "packed").mkdir(exist_ok=True)
        (folder / "packed" / name).write_bytes(data)
    return len(FORMS) + len(_packed(PLAIN))


def test_the_same_folder_without_the_text_gives_nothing_and_says_what_it_read(tmp_path):
    count = _plant_everything(tmp_path)

    holding = files_holding(tmp_path, ABSENT)

    assert dict(holding) == {} and holding.unreadable == {}
    assert holding.files_read == count > 0
    assert holding.clean


def test_an_empty_or_missing_folder_is_not_clean(tmp_path):
    empty = files_holding(tmp_path, PLAIN)
    missing = files_holding(tmp_path / "no-such-folder", PLAIN)

    assert empty.files_read == 0 and not empty.clean
    assert missing.files_read == 0 and "." in missing.unreadable and not missing.clean


def test_a_file_that_cannot_be_read_is_named(tmp_path, monkeypatch):
    _plant_everything(tmp_path)
    real = _store_text._read

    def _refuse_one(path):
        if path.name == "a.zip":
            raise PermissionError(13, "Permission denied", str(path))
        return real(path)

    monkeypatch.setattr(_store_text, "_read", _refuse_one)

    holding = files_holding(tmp_path, PLAIN)

    assert list(holding.unreadable) == ["packed/a.zip"]
    assert "PermissionError" in holding.unreadable["packed/a.zip"]
    assert "packed/a.tar" in holding and not holding.clean


@pytest.mark.skipif(os.name == "nt" or os.geteuid() == 0, reason="needs POSIX modes and a user they bind")
def test_a_file_without_read_permission_is_named(tmp_path):
    shut = tmp_path / "shut.txt"
    shut.write_bytes(PLAIN.encode())
    shut.chmod(0)
    try:
        holding = files_holding(tmp_path, ABSENT)
    finally:
        shut.chmod(0o600)

    assert list(holding.unreadable) == ["shut.txt"] and holding.files_read == 0


def test_the_text_is_an_argument(tmp_path):
    (tmp_path / "a.txt").write_bytes(PLAIN.encode())
    (tmp_path / "b.txt").write_bytes(ABSENT.encode())

    assert list(files_holding(tmp_path, PLAIN)) == ["a.txt"]
    assert list(files_holding(tmp_path, ABSENT)) == ["b.txt"]
    with pytest.raises(ValueError):
        files_holding(tmp_path, "")


def test_a_text_too_short_to_answer_for_is_an_error(tmp_path):
    (tmp_path / "a.txt").write_bytes(PLAIN.encode())

    with pytest.raises(ValueError, match="at least 11 letters, got 10"):
        files_holding(tmp_path, PLAIN[:10])
    assert list(files_holding(tmp_path, PLAIN[:11])) == ["a.txt"]


# name -> the bytes a cut is made in, and the text they are a form of
CUT_FORMS = {
    "utf-8": (PLAIN.encode("utf-8"), PLAIN),
    "utf-8-accented": (ACCENTED.encode("utf-8"), ACCENTED),
    "lower": (ACCENTED.lower().encode("utf-8"), ACCENTED),
    "json": (json.dumps(ACCENTED)[1:-1].encode("ascii"), ACCENTED),
}


@pytest.mark.parametrize("form", CUT_FORMS)
def test_a_text_cut_in_any_one_place_is_found_as_a_part(tmp_path, form):
    whole, text = CUT_FORMS[form]
    missed = []
    for cut in range(1, len(whole)):
        (tmp_path / "cut.txt").write_bytes(FILLER + whole[:cut] + b"\n--\n" + whole[cut:] + FILLER)
        holding = files_holding(tmp_path, text)
        if dict(holding) != {"cut.txt": ("part",)}:
            missed.append((cut, dict(holding)))

    assert missed == []


def test_a_run_shorter_than_half_the_text_is_not_a_part(tmp_path):
    half = (len(PLAIN) + 1) // 2
    (tmp_path / "a.txt").write_bytes(FILLER + PLAIN[:half - 1].encode() + b"\n" + PLAIN[-(half - 1):].encode())

    assert files_holding(tmp_path, PLAIN).clean


def test_a_long_value_sqlite_spreads_over_two_pages_is_found_as_a_part(tmp_path):
    db_path = tmp_path / "s.db"
    # The text is 23 letters, so the leads that put it across a page end come 22 in a row; a step of 16 lands on one.
    for lead in range(0, 2048, 16):
        db_path.unlink(missing_ok=True)
        db = sqlite3.connect(db_path)
        try:
            db.execute("PRAGMA page_size=512")
            db.execute("CREATE TABLE t (said TEXT)")
            db.execute("INSERT INTO t VALUES (?)", ("a" * lead + PLAIN + "z" * 3000,))
            db.commit()
        finally:
            db.close()
        if PLAIN.encode() not in db_path.read_bytes():
            break
    else:
        pytest.fail("no lead put the text across a page end")

    assert PLAIN.encode() not in db_path.read_bytes()
    assert dict(files_holding(tmp_path, PLAIN)) == {"s.db": ("part",)}


@pytest.mark.parametrize("where", ["at the start", "in the middle"])
def test_a_gzip_member_longer_than_the_limit_is_named(tmp_path, monkeypatch, where):
    monkeypatch.setattr(_store_text, "_INFLATE_LIMIT", 4096)
    member = _gz(FILLER * 20 + PLAIN.encode())
    (tmp_path / "big.bin").write_bytes(member if where == "at the start" else FILLER + member)

    holding = files_holding(tmp_path, PLAIN)

    assert dict(holding) == {}
    assert "past 4096 bytes" in holding.unreadable["big.bin"] and not holding.clean


# name -> bytes that begin as gzip, or follow a whole member, and are not whole
NOT_WHOLE_GZIP = {
    "cut.gz": lambda: _half(_gz(FILLER * 4)),
    "cut-second-member.gz": lambda: _gz(FILLER) + _half(_gz(FILLER * 4)),
    "broken.gz": lambda: _gz(FILLER)[:10] + b"\xff" * 64,
}


@pytest.mark.parametrize("name", NOT_WHOLE_GZIP)
def test_a_gzip_member_that_is_not_whole_is_named(tmp_path, name):
    (tmp_path / name).write_bytes(NOT_WHOLE_GZIP[name]())

    holding = files_holding(tmp_path, ABSENT)

    assert list(holding.unreadable) == [name] and not holding.clean


def test_bytes_that_only_look_like_a_packing_start_raise_no_alarm(tmp_path):
    looks = b"\x1f\x8b\x08\x00 not deflate at all \xff\xff"
    (tmp_path / "a.bin").write_bytes(FILLER + looks + FILLER + b"PK\x03\x04 nor a zip" + FILLER)
    (tmp_path / "b.bin").write_bytes(FILLER + _half(_gz(FILLER * 4)) + FILLER[:10])

    holding = files_holding(tmp_path, ABSENT)

    assert holding.unreadable == {} and holding.clean


@pytest.mark.parametrize("data", [b"PK\x03\x04" + FILLER, b"PK\x05\x06" + b"\0" * 10],
                         ids=["entry-start", "end-record"])
def test_a_file_that_begins_as_a_zip_and_does_not_open_is_named(tmp_path, data):
    (tmp_path / "broken.zip").write_bytes(data)

    holding = files_holding(tmp_path, ABSENT)

    assert "BadZipFile" in holding.unreadable["broken.zip"] and not holding.clean


@pytest.mark.parametrize("kind", ["gzip", "zip", "tar"])
def test_a_packing_below_the_layers_read_is_named(tmp_path, kind):
    said = FILLER + PLAIN.encode() + FILLER
    inner = {"gzip": _gz(said), "zip": _zip({"a.txt": said}), "tar": _tar({"a.txt": said})}[kind]
    # Three layers by default: gzip, tar and gzip are opened, and the packing in them is a fourth.
    deep = _gz(_tar({"in": _gz(inner)}))
    (tmp_path / "deep.tar.gz").write_bytes(deep)

    holding = files_holding(tmp_path, ABSENT)

    assert f"begins as {kind}, below the layers read" in holding.unreadable["deep.tar.gz"]
    assert files_holding(tmp_path, ABSENT, layers=5).clean


def test_links_are_not_followed_but_listed(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "a.txt").write_bytes(PLAIN.encode())
    folder = tmp_path / "folder"
    (folder / "sub").mkdir(parents=True)
    (folder / "sub" / "b.txt").write_bytes(FILLER)
    try:
        (folder / "sub" / "to-file").symlink_to(outside / "a.txt")
        (folder / "to-folder").symlink_to(outside, target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"no links here: {exc}")

    holding = files_holding(folder, PLAIN)

    assert sorted(holding.links) == ["sub/to-file", "to-folder"]
    assert dict(holding) == {} and holding.files_read == 1 and not holding.clean


@pytest.mark.parametrize("kind", ["file", "folder", "empty folder"])
def test_a_name_that_holds_the_text_is_found(tmp_path, kind):
    (tmp_path / "a.txt").write_bytes(FILLER)
    named = tmp_path / f"note-{PLAIN}"
    if kind == "file":
        named.write_bytes(FILLER)
    else:
        named.mkdir()
        if kind == "folder":
            (named / "b.txt").write_bytes(FILLER)

    holding = files_holding(tmp_path, PLAIN)

    assert dict(holding) == {f"note-{PLAIN}": ("name:utf-8",)} and not holding.clean


def test_a_file_with_the_text_in_its_name_and_its_bytes_names_both(tmp_path):
    (tmp_path / f"note-{PLAIN}").write_bytes(FILLER + PLAIN.encode() + FILLER)

    assert dict(files_holding(tmp_path, PLAIN)) == {f"note-{PLAIN}": ("name:utf-8", "utf-8")}


@pytest.mark.parametrize("spelling", ["NFC", "NFD"])
def test_an_accented_name_is_found_in_either_spelling(tmp_path, spelling):
    # Most systems keep a name as given; some keep the accented letter as the letter and a mark after it.
    (tmp_path / "a.txt").write_bytes(FILLER)
    (tmp_path / unicodedata.normalize(spelling, f"note-{ACCENTED}")).write_bytes(FILLER)
    kept = next(name for name in os.listdir(tmp_path) if name != "a.txt")

    holding = files_holding(tmp_path, ACCENTED)

    form = "name:utf-8" if unicodedata.is_normalized("NFC", kept) else "name:nfd-utf-8"
    assert dict(holding) == {kept: (form,)} and not holding.clean


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs a named pipe")
def test_a_file_that_is_not_regular_is_named_and_not_read(tmp_path):
    (tmp_path / "a.txt").write_bytes(FILLER)
    os.mkfifo(tmp_path / "pipe")

    holding = files_holding(tmp_path, PLAIN)

    assert holding.unreadable == {"pipe": "not a regular file"} and not holding.clean


# ---------------------------------------------------------------------------
# The made-up store
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("variable", ["SYNAPT_RECALL_ROOT", "CLAUDE_CONFIG_DIR"])
def test_the_store_refuses_a_store_or_sessions_outside_its_folder(tmp_path, variable):
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    folder = tmp_path / "store"

    with pytest.raises(StoreOutsideFolder, match="elsewhere"):
        made_up_store(folder, PLAIN, extra_env={variable: str(elsewhere)})

    assert list(elsewhere.rglob("*")) == []
    assert files_holding(folder, PLAIN).files_read == 0


def test_the_store_moves_home_and_keeps_the_rest_of_recall_at_its_defaults(tmp_path):
    store = made_up_store(tmp_path, PLAIN, stop_after="build")
    env = store.env()

    assert env["HOME"] == env["USERPROFILE"] == str(store.home)
    assert not set(env) & {*_store_text.AMBIENT_PROCESS_ENV_VARS, "SYNAPT_ROOM_MAP"}
    assert [s.name for s in store.steps] == ["where", "build"]
    assert store.steps[-1].argv[-2:] == ["build", "--no-embeddings"]


@pytest.fixture(scope="module")
def whole_store(tmp_path_factory):
    """One whole store for the rows that read it (about one megabyte, under two seconds here)."""
    return made_up_store(tmp_path_factory.mktemp("made-up"), PLAIN)


def test_every_step_runs_and_keeps_its_exit_code(whole_store):
    assert [s.name for s in whole_store.steps] == ["where", *STEP_NAMES]
    assert {s.name: s.returncode for s in whole_store.steps} == {s.name: 0 for s in whole_store.steps}


def test_the_whole_store_is_read_with_nothing_unreadable_and_no_link(whole_store):
    holding = files_holding(whole_store.folder, PLAIN)

    assert holding.files_read > 0 and holding.unreadable == {} and holding.links == []
    assert "garden.synapt-archive" in holding


def _steps_carrying(store, text):
    return [s.name for s in store.steps if any(text in a for a in s.argv) or text in (s.stdin or "")]


@pytest.mark.parametrize("also_in", [(), *[(name,) for name in ALSO_IN], tuple(ALSO_IN)], ids=repr)
def test_also_in_puts_the_text_in_the_named_steps_and_no_other(tmp_path, also_in):
    store = made_up_store(tmp_path, PLAIN, also_in=also_in, stop_after="journal")

    assert _steps_carrying(store, PLAIN) == [ALSO_IN[name] for name in ALSO_IN if name in also_in]
    assert [s.returncode for s in store.steps] == [0] * 5, [s.stderr for s in store.steps]


@pytest.mark.parametrize("also_in", [("facts",), "fact", ("session",)], ids=repr)
def test_also_in_refuses_a_name_it_does_not_know(tmp_path, also_in):
    with pytest.raises(ValueError, match="also_in takes names from"):
        made_up_store(tmp_path / "store", PLAIN, also_in=also_in)

    assert not (tmp_path / "store").exists()


def test_a_harmless_word_of_the_session_is_found_after_a_build(tmp_path):
    store = made_up_store(tmp_path, PLAIN, stop_after="build")

    assert store.steps[-1].returncode == 0, store.steps[-1].stderr
    found = files_holding(store.store, HARMLESS_WORD)
    assert found and found.files_read > len(found) and not found.unreadable

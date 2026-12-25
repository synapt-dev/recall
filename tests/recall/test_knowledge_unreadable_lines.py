"""A line of knowledge.jsonl that cannot be read stops nothing, and no rewrite of the file loses it."""

import json
import logging
import os
import tarfile

import pytest

from synapt.recall import knowledge as K
from synapt.recall.archive import _write_knowledge_jsonl, export_recall_archive, import_recall_archive
from synapt.recall.core import project_index_dir
from synapt.recall.storage import RecallDB

BAD = b'{"id":"kx","content":"caf\xff"}'
NOT_JSON = b"this is not json {  "


def node(text, nid, **kw):
    n = K.KnowledgeNode.create(content=text, category="fact", node_id=nid)
    for k, v in kw.items():
        setattr(n, k, v)
    return n


def rec(text, nid, **kw):
    return json.dumps(node(text, nid, **kw).to_dict()).encode()


def store(path, lines, tail=b"\n"):
    """Write the file in bytes, so a test that compares bytes compares what it wrote on every platform."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\n".join(lines) + tail)
    return path


def lines_of(path):
    return path.read_bytes().split(b"\n")


def ended_lines_of(path):
    """The lines without the end a save gives them: a save ends a cut last line first, on Windows with "\\r\\n"."""
    end = os.linesep.encode()
    return [line.removesuffix(end[:-1]) for line in lines_of(path)]


@pytest.fixture
def kn(tmp_path):
    return tmp_path / "recall" / "knowledge.jsonl"


def test_save_beside_a_line_that_is_not_utf8(kn):
    store(kn, [rec("alpha", "k1"), BAD])
    K.append_node(node("gamma", "k3"), kn)
    assert sorted(n.id for n in K.read_nodes(kn)) == ["k1", "k3"]
    assert lines_of(kn).count(BAD) == 1


def test_listing_beside_a_line_that_is_not_utf8(kn):
    store(kn, [rec("alpha", "k1"), BAD, rec("beta", "k2")])
    assert sorted(n.id for n in K.read_nodes(kn)) == ["k1", "k2"]


def test_update_beside_a_line_that_is_not_utf8(kn):
    store(kn, [rec("alpha", "k1"), BAD])
    assert K.update_node("k1", {"status": "archived"}, kn) is True
    assert [n.status for n in K.read_nodes(kn)] == ["archived"]


def test_compact_keeps_a_line_that_is_not_utf8(kn):
    store(kn, [rec("alpha", "k1"), BAD, rec("beta", "k2"), rec("beta", "k2")])
    assert K.compact_knowledge(kn) == 1
    assert lines_of(kn).count(BAD) == 1
    assert sorted(n.id for n in K.read_nodes(kn)) == ["k1", "k2"]


def test_compact_keeps_a_line_that_is_not_json_byte_for_byte(kn):
    store(kn, [rec("alpha", "k1"), NOT_JSON, rec("alpha", "k1")])
    assert K.compact_knowledge(kn) == 1
    assert NOT_JSON in lines_of(kn)


def test_compact_of_a_healthy_file_writes_what_it_wrote_before(kn):
    nodes = [node("alpha", "k1"), node("beta", "k2"), node("beta", "k2")]
    store(kn, [json.dumps(n.to_dict()).encode() for n in nodes])
    assert K.compact_knowledge(kn) == 1
    expected = sorted(K._dedup_nodes(nodes), key=lambda n: n.created_at)
    assert kn.read_bytes() == "".join(json.dumps(n.to_dict()) + "\n" for n in expected).encode("utf-8")


def test_dedup_pass_keeps_lines_it_could_not_read(tmp_path, monkeypatch):
    monkeypatch.setenv("SYNAPT_NO_EMBED", "1")
    kn = K._knowledge_path(tmp_path)
    store(kn, [rec("Always use A100 GPUs for training 8B models", "d1", created_at="2026-01-01T00:00:00+00:00"),
               BAD, NOT_JSON,
               rec("Always use A100 GPUs for training the 8B models", "d2", created_at="2026-01-02T00:00:00+00:00")])
    assert K.dedup_knowledge_nodes(project_dir=tmp_path) == 1
    assert BAD in lines_of(kn) and NOT_JSON in lines_of(kn)


def test_revision_counts_only_readable_records(kn):
    store(kn, [rec("alpha", "k1"), b'{"id":"k1","revision":7,"content":"caf\xff"}'])
    K.append_node(node("alpha two", "k1"), kn)
    assert [n.revision for n in K.read_nodes(kn)] == [1]


def test_a_carriage_return_inside_a_kept_line_stays(kn):
    odd = b'{"id":"ky","content":"x\xff\ry"}\r'
    store(kn, [rec("alpha", "k1"), odd, rec("alpha", "k1")])
    assert K.compact_knowledge(kn) == 1
    assert odd in lines_of(kn)


def test_one_warning_for_one_damaged_file(kn, caplog):
    store(kn, [rec("alpha", "k1"), BAD, NOT_JSON])
    with caplog.at_level(logging.WARNING, logger=K.__name__):
        K.read_nodes(kn)
        K.read_nodes(kn)
    said = [r.getMessage() for r in caplog.records if r.name == K.__name__]
    assert len(said) == 1 and "2 line(s)" in said[0] and "line 2" in said[0]


def test_no_warning_for_a_healthy_file(kn, caplog):
    store(kn, [rec("alpha", "k1")])
    with caplog.at_level(logging.WARNING, logger=K.__name__):
        K.read_nodes(kn)
    assert not [r for r in caplog.records if r.name == K.__name__]


# JSON that is no fact. Each holds "k1", so the revision reader of a save of k1 parses it too.
NO_FACT = [b"{}", b"[]", b"null", b"5", b'["k1"]', b'"k1"', b'{"content":"k1"}',
           b'{"id":5,"content":"k1","category":"fact","confidence":0.5}',
           b'{"id":"","content":"k1","category":"fact","confidence":0.5}',
           b"[" * 100000 + b'"k1"']


@pytest.mark.parametrize("line", NO_FACT, ids=lambda b: b[:24].decode())
def test_json_that_is_no_fact_stops_nothing_and_is_kept(kn, line):
    store(kn, [rec("alpha", "k1"), line, rec("beta", "k2"), rec("beta", "k2")])
    K.append_node(node("alpha two", "k1"), kn)
    assert sorted(n.id for n in K.read_nodes(kn)) == ["k1", "k2"]
    assert K.compact_knowledge(kn) == 2
    assert lines_of(kn).count(line) == 1


HALF = b'{"id":"k2","content":"half \\ud800 pair","category":"fact","confidence":0.5}'


def test_compact_of_a_fact_with_half_a_character_pair(kn):
    store(kn, [rec("alpha", "k1"), HALF, rec("alpha", "k1")])
    assert K.compact_knowledge(kn) == 1
    assert [n.content for n in K.read_nodes(kn) if n.id == "k2"] == ["half \ud800 pair"]


def test_compact_in_place_keeps_unreadable_lines_and_leaves_nothing_after(kn, monkeypatch):
    """The rewrite Windows takes, run on every platform: the file is written over under the lock, not renamed."""
    from synapt.recall import journal

    monkeypatch.setattr(journal, "_RENAME_OVER_OPEN", False)
    store(kn, [rec("alpha", "k1"), BAD, rec("beta", "k2"), NOT_JSON, rec("beta", "k2"), rec("beta", "k2")])
    assert K.compact_knowledge(kn) == 2
    after = lines_of(kn)
    assert after[-1] == b"", "the file ends in the middle of a line: bytes of the longer old file are left"
    assert sorted(n.id for n in K.read_nodes(kn)) == ["k1", "k2"]
    assert after.count(BAD) == 1 and after.count(NOT_JSON) == 1
    assert len(after) == 5


def test_a_rewrite_that_fails_leaves_the_old_file_whole(kn, monkeypatch):
    store(kn, [rec("alpha", "k1"), BAD, HALF, rec("alpha", "k1")])
    before = kn.read_bytes()
    real = K.KnowledgeNode.to_dict
    monkeypatch.setattr(K.KnowledgeNode, "to_dict", lambda self: (_ for _ in ()).throw(
        UnicodeEncodeError("utf-8", "\ud800", 0, 1, "surrogates not allowed")) if self.id == "k2" else real(self))
    with pytest.raises(UnicodeEncodeError):
        K.compact_knowledge(kn)
    assert kn.read_bytes() == before


def test_archive_writer_that_fails_leaves_the_old_file_whole(kn, monkeypatch):
    store(kn, [rec("alpha", "k1"), BAD])
    before = kn.read_bytes()
    with pytest.raises(TypeError, match="JSON serializable"):
        _write_knowledge_jsonl([{"id": "k1"}, {"id": "k2", "bad": object()}], kn, keep=[BAD])
    assert kn.read_bytes() == before


# --- import --merge -------------------------------------------------------------------------------------------------

def _stores(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    for root, ids in ((a, ("a1", "a2")), (b, ("b1",))):
        root.mkdir()
        for i in ids:
            K.save_knowledge_node(node(f"fact {i} text", i), K._knowledge_path(root), project_index_dir(root))
    return a, b


def _archive_with(tmp_path, a, extra):
    """An archive of *a* whose knowledge.jsonl ends with the lines *extra*."""
    out, _ = export_recall_archive(a, tmp_path / "a.synapt-archive")
    ex = tmp_path / "ex"
    with tarfile.open(out) as t:
        # Python before 3.10.12 has no extraction filter; the archive is one this row just made.
        t.extractall(ex, **({"filter": "data"} if hasattr(tarfile, "data_filter") else {}))
    with open(ex / "knowledge.jsonl", "ab") as f:
        f.write(b"".join(x + b"\n" for x in extra))
    bad = tmp_path / "a-bad.synapt-archive"
    with tarfile.open(bad, "w:gz") as t:
        for child in ex.iterdir():
            t.add(child, arcname=child.name)
    return bad


def test_merge_into_a_store_whose_file_holds_unreadable_lines(tmp_path):
    a, b = _stores(tmp_path)
    out, _ = export_recall_archive(a, tmp_path / "a.synapt-archive")
    bp = K._knowledge_path(b)
    with open(bp, "ab") as f:
        f.write(BAD + b"\n" + NOT_JSON + b"\n")
    import_recall_archive(b, out, mode="merge")
    assert sorted(n.id for n in K.read_nodes(bp)) == ["a1", "a2", "b1"]
    assert lines_of(bp).count(BAD) == 1 and lines_of(bp).count(NOT_JSON) == 1


def test_merge_of_an_archive_whose_file_holds_an_unreadable_line(tmp_path):
    a, b = _stores(tmp_path)
    arch_bad = b'{"id":"ax","content":"arch\xff"}'
    summary = import_recall_archive(b, _archive_with(tmp_path, a, [arch_bad]), mode="merge")
    bp = K._knowledge_path(b)
    assert sorted(n.id for n in K.read_nodes(bp)) == ["a1", "a2", "b1"]
    assert lines_of(bp).count(arch_bad) == 1
    assert summary["saved_lines_unreadable"] == 1


def test_the_same_archive_merged_twice_adds_its_unreadable_lines_once(tmp_path):
    a, b = _stores(tmp_path)
    arch = [b'{"id":"ax","content":"arch\xff"}', b"archive not json"]
    bad = _archive_with(tmp_path, a, arch)
    import_recall_archive(b, bad, mode="merge")
    import_recall_archive(b, bad, mode="merge")
    bp = K._knowledge_path(b)
    assert [lines_of(bp).count(x) for x in arch] == [1, 1]


def test_merge_with_half_a_character_pair_in_the_store(tmp_path):
    a, b = _stores(tmp_path)
    out, _ = export_recall_archive(a, tmp_path / "a.synapt-archive")
    bp = K._knowledge_path(b)
    with open(bp, "ab") as f:
        f.write(HALF + b"\n")
    before = bp.read_bytes()
    # The merged index refuses it (SQLite takes no half pair), so the merge stops before it writes the file.
    # This pins that the stop leaves the file whole; a fix in the index turns this row on purpose.
    with pytest.raises(UnicodeEncodeError):
        import_recall_archive(b, out, mode="merge")
    assert bp.read_bytes() == before


def _open_here(path):
    """How many files this process holds open that are the file at *path* (Mac and Linux)."""
    want, held = os.stat(path), 0
    for fd in os.listdir("/dev/fd"):
        try:
            have = os.fstat(int(fd))
        except OSError:  # the handle listdir itself used
            continue
        held += (have.st_dev, have.st_ino) == (want.st_dev, want.st_ino)
    return held


def test_the_index_file_is_let_go_after_a_fact_it_refuses(tmp_path):
    db = RecallDB(tmp_path / "recall.db")
    with pytest.raises(UnicodeEncodeError) as refused:
        db.save_knowledge_nodes([json.loads(HALF)])
    if os.name != "nt":
        assert _open_here(tmp_path / "recall.db") > 0  # the count sees an open file
    db.close()
    # While the error is held, as an import holds it when it clears its folder away.
    if os.name == "nt":
        os.unlink(tmp_path / "recall.db")
    else:
        assert _open_here(tmp_path / "recall.db") == 0
    assert refused.value.object == "half \ud800 pair"


def _empty_store(root, extra):
    """A store with no readable fact: its knowledge.jsonl holds only the lines *extra*."""
    store(K._knowledge_path(root), extra)
    return root


def test_merge_where_neither_side_has_a_fact_keeps_the_archive_lines(tmp_path):
    a = _empty_store(tmp_path / "a", [b"only archive not json"])
    b = _empty_store(tmp_path / "b", [b"only store not json"])
    out, _ = export_recall_archive(a, tmp_path / "a.synapt-archive")
    summary = import_recall_archive(b, out, mode="merge")
    bp = K._knowledge_path(b)
    assert lines_of(bp).count(b"only store not json") == 1
    assert lines_of(bp).count(b"only archive not json") == 1
    assert summary["saved_lines_unreadable"] == 2


# --- a cut last line, then more writes ------------------------------------------------------------------------------

def test_save_after_a_cut_last_line(kn):
    full = rec("alpha", "k1")
    cut = rec("beta", "k2")[:-15]
    store(kn, [full, cut], tail=b"")
    K.append_node(node("gamma", "k3"), kn)
    assert sorted(n.id for n in K.read_nodes(kn)) == ["k1", "k3"]
    assert cut in ended_lines_of(kn)


def test_update_of_several_facts_after_a_cut_last_line(kn):
    cut = rec("beta", "k9")[:-15]
    store(kn, [rec("alpha", "k1"), rec("gamma", "k3"), cut], tail=b"")
    assert K.batch_update_nodes({"k1": {"status": "archived"}, "k3": {"status": "archived"}}, kn) == 2
    assert {n.id: n.status for n in K.read_nodes(kn)} == {"k1": "archived", "k3": "archived"}
    assert cut in ended_lines_of(kn)


# --- the caller's own path, with its defaults ------------------------------------------------------------------------

def test_the_real_save_listing_and_compact_beside_a_bad_line(tmp_path, monkeypatch):
    from synapt.recall.server import recall_save

    monkeypatch.chdir(tmp_path)
    # This row saves for real, so it owns its store itself: the override wins over whatever the shell sets.
    monkeypatch.setenv("SYNAPT_RECALL_ROOT", str(tmp_path))
    kn = K._knowledge_path()
    assert tmp_path.resolve() in kn.resolve().parents
    assert "Error" not in recall_save(content="the nightly backup runs at two")
    assert kn.is_file()
    with open(kn, "ab") as f:
        f.write(BAD + b"\n")
    assert [n.content for n in K.read_nodes()] == ["the nightly backup runs at two"]
    assert "Error" not in recall_save(content="the staging box is rebuilt on mondays")
    K.compact_knowledge()
    contents = sorted(n.content for n in K.read_nodes())
    assert contents == ["the nightly backup runs at two", "the staging box is rebuilt on mondays"]
    assert BAD in lines_of(kn)


# --- bytes that json.loads(bytes) would let through ------------------------------------------------------------------

HALF_RAW = b"\xed\xa0\x80"  # half a character pair, written raw: no UTF-8
RAW_HALF_LINE = b'{"id":"kh","content":"raw ' + HALF_RAW + b' half","category":"fact","confidence":0.5}'


def test_a_raw_half_pair_line_is_unreadable_and_kept(kn):
    store(kn, [rec("alpha", "k1"), RAW_HALF_LINE, rec("alpha", "k1")])
    K.append_node(node("gamma", "k3"), kn)
    assert sorted(n.id for n in K.read_nodes(kn)) == ["k1", "k3"]
    assert K.compact_knowledge(kn) == 1
    assert lines_of(kn).count(RAW_HALF_LINE) == 1


def test_revision_passes_over_a_raw_half_pair_line(kn):
    store(kn, [rec("alpha", "k1"), b'{"id":"k1","revision":7,"content":"' + HALF_RAW + b'"}'])
    K.append_node(node("alpha two", "k1"), kn)
    assert [n.revision for n in K.read_nodes(kn)] == [1]


def test_merge_into_a_store_with_a_raw_half_pair_line(tmp_path):
    a, b = _stores(tmp_path)
    out, _ = export_recall_archive(a, tmp_path / "a.synapt-archive")
    bp = K._knowledge_path(b)
    with open(bp, "ab") as f:
        f.write(RAW_HALF_LINE + b"\n")
    import_recall_archive(b, out, mode="merge")
    assert sorted(n.id for n in K.read_nodes(bp)) == ["a1", "a2", "b1"]
    assert lines_of(bp).count(RAW_HALF_LINE) == 1


def test_a_byte_order_mark_before_the_first_fact_is_read(kn):
    store(kn, [b"\xef\xbb\xbf" + rec("alpha", "k1"), rec("beta", "k2")])
    assert sorted(n.id for n in K.read_nodes(kn)) == ["k1", "k2"]
    assert K._newest_records(kn)[1] == 0


@pytest.mark.parametrize("line", [b"\xff\xfe" + '{"id":"ku","content":"x","category":"fact","confidence":0.5}'.encode("utf-16-le"),
                                  '{"id":"ku","content":"x","category":"fact","confidence":0.5}'.encode("utf-16-be")], ids=["utf16le-bom", "utf16be"])
def test_a_utf16_line_is_unreadable_and_kept(kn, line):
    store(kn, [rec("alpha", "k1"), line, rec("alpha", "k1")])
    assert [n.id for n in K.read_nodes(kn)] == ["k1"]
    assert K.compact_knowledge(kn) == 1
    assert lines_of(kn).count(line) == 1


# --- a sweep: every byte of a small store, made 0xff or cut there ---------------------------------------------------

def _sweep_store():
    """Four lines, one with letters outside ASCII written as UTF-8. The first two are one fact, so compact rewrites
    whenever both are whole, and every cut after them reaches the rewrite."""
    return [rec("gamma fact", "s3"), rec("gamma fact", "s3", revision=1),
            json.dumps(node("café über naïve", "s2").to_dict(), ensure_ascii=False).encode("utf-8"),
            rec("alpha fact", "s1")]


def _sweep_cases(lines):
    whole = b"\n".join(lines) + b"\n"
    inside, quoted, escaped = [], False, False
    for b in whole:
        inside.append(quoted)  # True when a byte put in before this one lands inside a JSON string
        if quoted and escaped:
            escaped = False
        elif quoted and b == 0x5C:
            escaped = True
        elif b == 0x22 or (quoted and b == 0x0A):
            quoted = not quoted
    for pos in range(len(whole)):
        yield "ff", pos, whole[:pos] + b"\xff" + whole[pos + 1:]
        yield "cut", pos, whole[:pos]
        if inside[pos]:
            yield "half", pos, whole[:pos] + HALF_RAW + whole[pos:]


def sweep(root, step=1):
    """Run every case; return (cases, failures, rewrites): a failure names the case and the broken promise."""
    lines = _sweep_store()
    ids = ["s3", "s3", "s2", "s1"]
    assert any(b > 0x7f for b in lines[2])
    cases, failures, rewrites = 0, [], 0
    for n, (kind, pos, data) in enumerate(_sweep_cases(lines)):
        if n % step:
            continue
        cases += 1
        kn = root / f"{kind}{pos}" / "knowledge.jsonl"
        store(kn, [data], tail=b"")
        got = data.split(b"\n")
        untouched = [i for i, line in zip(ids, lines) if line in got]
        damaged = [g for g in got if g.strip() and g not in lines]
        try:
            nodes = K.read_nodes(kn)
            listed = {x.id for x in nodes}
            if not set(untouched) <= listed:
                failures.append((kind, pos, "listing"))
            if any("\\ud800" in json.dumps(x.to_dict()) for x in nodes):
                failures.append((kind, pos, "half pair read as a fact"))
            rewrites += K.compact_knowledge(kn) > 0
            after = kn.read_bytes().split(b"\n")
            if any(after.count(g) < damaged.count(g) for g in damaged):
                failures.append((kind, pos, "kept"))
        except Exception as e:
            failures.append((kind, pos, type(e).__name__))
    return cases, failures, rewrites


def test_sweep_of_every_byte(tmp_path):
    cases, failures, rewrites = sweep(tmp_path, step=7)
    assert cases > 100 and rewrites > 50
    assert failures == []

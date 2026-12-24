"""Rows for the redact path: remove one value from every row of a knowledge node.

Every row drives the real CLI in a subprocess against a FIXTURE store in its own root (never a live
store). The value is a fake address; it is passed only as a file, and the rows check it never appears
in the command's argv or output. A refusal row asserts the command's own exit code and message, not
"nonzero": with the command absent argparse exits 2, which a bare "nonzero" row would read as a pass.
"""
from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from synapt.recall import redact as R
from synapt.recall.storage import RecallDB

VALUE = "x@example.test"
SRC = str(Path(__file__).resolve().parents[2] / "src")


def _node(nid, content, rev, extra=None):
    d = {"id": nid, "content": content, "category": "workflow", "confidence": 0.5,
         "source_sessions": ["s1"], "created_at": "2026-12-01T00:00:00Z", "updated_at": "2026-12-01T00:00:00Z",
         "status": "active", "superseded_by": "", "contradiction_note": "", "tags": ["t"],
         "valid_from": None, "valid_until": None, "version": 1, "lineage_id": nid, "revision": rev}
    d.update(extra or {})
    return d


@pytest.fixture
def store(tmp_path):
    root = tmp_path / "gs" / ".synapt" / "recall"
    idx = root / "index"
    idx.mkdir(parents=True)
    rows = [
        _node("aaaaaaaaaaaa", f"deploy notes, contact {VALUE} for the key", 0),
        _node("aaaaaaaaaaaa", f"deploy notes, contact {VALUE} for the key (v2)", 1, {"tags": [VALUE, "t"]}),
        _node("aaaaaaaaaaaa", "deploy notes, contact [removed] for the key (v3, saved over)", 2),
        _node("bbbbbbbbbbbb", "deploy notes for y@example.test, same domain, a different person", 0),
    ]
    (root / "knowledge.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    db = RecallDB(idx / "recall.db")
    db.save_knowledge_nodes([rows[1], rows[3]])
    db._conn.execute(
        "INSERT INTO pending_contradictions (old_node_id, new_content, category, reason, detected_at) "
        "VALUES (?, ?, 'workflow', ?, '2026-12-01T00:00:00Z')", ("aaaaaaaaaaaa", f"claims {VALUE} owns it", "co-retrieval"))
    db._conn.commit()
    db.close()
    vf = tmp_path / "value.txt"
    vf.write_text(VALUE + "\n", encoding="utf-8")
    return {"root": root, "idx": idx, "jsonl": root / "knowledge.jsonl", "db": idx / "recall.db", "vf": vf}


def run(store, node, vfile=None, extra=()):
    argv = ["redact", "--id", node, "--value-file", str(vfile or store["vf"]), "--index", str(store["idx"]), *extra]
    code = "import sys; sys.argv = ['synapt'] + sys.argv[1:]; from synapt.recall.cli import main; main()"
    env = dict(os.environ, PYTHONPATH=SRC)
    p = subprocess.run([sys.executable, "-c", code, *argv], capture_output=True, text=True, env=env)
    return p, argv


def count_everywhere(store):
    t = store["jsonl"].read_text(encoding="utf-8")
    con = sqlite3.connect(str(store["db"]))
    k = con.execute("select count(*) from knowledge where instr(content,?)>0 or instr(tags,?)>0", (VALUE, VALUE)).fetchone()[0]
    p = con.execute("select count(*) from pending_contradictions where instr(new_content,?)>0", (VALUE,)).fetchone()[0]
    f = con.execute("select count(*) from knowledge_fts where knowledge_fts match ?", ('"x@example.test"',)).fetchone()[0]
    con.close()
    return t.count(VALUE), k, p, f


def test_r0_the_command_exists():
    p = subprocess.run([sys.executable, "-c", "import sys; sys.argv=['synapt','redact','--help']; "
                        "from synapt.recall.cli import main; main()"], capture_output=True, text=True,
                       env=dict(os.environ, PYTHONPATH=SRC))
    assert p.returncode == 0 and "--value-file" in p.stdout


def test_r1_value_is_gone_from_every_row_and_index_and_the_node_is_still_found(store):
    before = count_everywhere(store)
    assert before[0] == 3 and before[1] == 1 and before[2] == 1, before  # content x2 and one tag in the jsonl; one table row; one pending quote
    p, _ = run(store, "aaaaaaaaaaaa")
    assert p.returncode == 0, p.stdout + p.stderr
    assert count_everywhere(store) == (0, 0, 0, 0)
    con = sqlite3.connect(str(store["db"]))
    hit = con.execute("select k.id from knowledge_fts f join knowledge k on k.rowid=f.rowid where knowledge_fts match 'deploy' "
                      "and k.id='aaaaaaaaaaaa'").fetchall()
    con.close()
    assert hit, "the node is no longer found by its other words"
    assert "left in knowledge.jsonl: 0" in p.stdout


def test_r2_another_node_with_the_same_domain_is_untouched_byte_for_byte(store):
    before_line = [l for l in store["jsonl"].read_text().splitlines(True) if "bbbbbbbbbbbb" in l]
    con = sqlite3.connect(str(store["db"]))
    before_row = con.execute("select * from knowledge where id='bbbbbbbbbbbb'").fetchall()
    con.close()
    p, _ = run(store, "aaaaaaaaaaaa")
    assert p.returncode == 0
    assert [l for l in store["jsonl"].read_text().splitlines(True) if "bbbbbbbbbbbb" in l] == before_line
    con = sqlite3.connect(str(store["db"]))
    assert con.execute("select * from knowledge where id='bbbbbbbbbbbb'").fetchall() == before_row
    con.close()


def test_r3_the_value_is_never_in_argv_or_any_output_success_or_miss(store):
    p, argv = run(store, "aaaaaaaaaaaa")
    assert VALUE not in " ".join(argv) and VALUE not in p.stdout and VALUE not in p.stderr
    p2, argv2 = run(store, "nonexistent00")
    assert p2.returncode == 4 and "no row for node nonexistent00" in p2.stderr
    assert VALUE not in p2.stdout and VALUE not in p2.stderr


def test_r4_exit_3_names_the_counts_when_another_row_still_holds_the_value(store):
    rows = store["jsonl"].read_text().splitlines(True)
    rows.append(json.dumps(_node("cccccccccccc", f"also {VALUE} here", 0)) + "\n")
    store["jsonl"].write_text("".join(rows))
    p, _ = run(store, "aaaaaaaaaaaa")
    assert p.returncode == 3, p.stdout + p.stderr
    assert "left in knowledge.jsonl: 1" in p.stdout and "still held" in p.stderr
    assert VALUE not in p.stdout and VALUE not in p.stderr


def test_r5_a_failed_swap_leaves_the_original_and_no_temp_file(store, monkeypatch):
    original = store["jsonl"].read_bytes()
    def boom(a, b): raise OSError("simulated crash at the swap")
    monkeypatch.setattr(R.os, "replace", boom)
    with pytest.raises(OSError):
        R.redact_jsonl(store["jsonl"], "aaaaaaaaaaaa", VALUE)
    assert store["jsonl"].read_bytes() == original
    assert not list(store["root"].glob("*.redact.tmp"))


def test_r6_a_missing_node_writes_nothing_not_even_a_backup(store):
    before = store["jsonl"].read_bytes()
    p, _ = run(store, "nonexistent00")
    assert p.returncode == 4
    assert store["jsonl"].read_bytes() == before
    assert not (store["root"] / "redact-backups").exists()


def test_r7_control_a_node_that_never_held_the_value_changes_nothing(store):
    before = store["jsonl"].read_bytes()
    vf = store["vf"].parent / "other.txt"
    vf.write_text("nobody@nowhere.test\n")
    p, _ = run(store, "bbbbbbbbbbbb", vfile=vf)
    assert p.returncode == 0, p.stdout + p.stderr
    assert store["jsonl"].read_bytes() == before and "rewrote 0 row(s)" in p.stdout


def test_r8_the_masked_backup_and_the_store_both_count_zero(store):
    """After a redact, the store AND its masked backup both count 0 for the value."""
    p, _ = run(store, "aaaaaaaaaaaa")
    assert p.returncode == 0, p.stdout + p.stderr
    bdirs = list((store["root"] / "redact-backups").iterdir())
    assert len(bdirs) == 1
    assert R.count_backup_left(bdirs[0], VALUE) == 0
    assert count_everywhere(store) == (0, 0, 0, 0)
    # the backup is still a backup: the other node's text is restorable from it
    assert "y@example.test" in (bdirs[0] / "knowledge.jsonl").read_text()
    assert f"in the masked backup ({bdirs[0]}): 0" in p.stdout


def test_r9_an_empty_value_is_refused_before_any_read(store):
    vf = store["vf"].parent / "empty.txt"
    vf.write_text("\n")
    p, _ = run(store, "aaaaaaaaaaaa", vfile=vf)
    assert p.returncode == 5 and "the value is empty" in p.stderr
    assert not (store["root"] / "redact-backups").exists()


def _every_text_column_hits(db_path, value):
    """A direct count over EVERY text column of both tables, read from the schema: the instrument the command must not be able to fool."""
    con = sqlite3.connect(str(db_path))
    hits = {}
    for table in ("knowledge", "pending_contradictions"):
        cols = [r[1] for r in con.execute(f"PRAGMA table_info({table})") if "TEXT" in (r[2] or "").upper()]
        for c in cols:
            n = con.execute(f"select count(*) from {table} where instr({c}, ?) > 0", (value,)).fetchone()[0]
            if n:
                hits[f"{table}.{c}"] = n
    con.close()
    return hits


def test_r10_a_manual_contradiction_quoting_the_value_is_redacted_and_counted(store):
    """A free-text contradiction keeps its claim in its own column; exit 0 must not leave it behind."""
    con = sqlite3.connect(str(store["db"]))
    con.execute("INSERT INTO pending_contradictions (old_node_id, new_content, category, reason, claim_text, detected_at) "
                "VALUES (NULL, 'unrelated text', 'workflow', 'manual', ?, '2026-12-01T00:00:00Z')", (f"the owner is {VALUE}",))
    con.commit()
    con.close()
    assert _every_text_column_hits(store["db"], VALUE).get("pending_contradictions.claim_text") == 1  # control: it is there
    p, _ = run(store, "aaaaaaaaaaaa")
    assert p.returncode == 0, p.stdout + p.stderr
    assert _every_text_column_hits(store["db"], VALUE) == {}


def test_r10b_the_counter_reads_the_same_columns_so_a_leftover_cannot_print_zero(store):
    """Plant the value in a text column of the node's own row AFTER the redact would run: the counter must see it (exit 3), not print 0."""
    con = sqlite3.connect(str(store["db"]))
    con.execute("UPDATE pending_contradictions SET claim_text = ? WHERE id = (SELECT min(id) FROM pending_contradictions)", (f"kept {VALUE}",))
    con.commit()
    con.close()
    left = R.count_left(store["jsonl"], store["db"], VALUE)
    assert left[1] >= 1, left


def test_r11_the_masked_backup_keeps_its_keys_when_the_value_is_a_key_name(store):
    """Masking replaces values only: with the value 'content' every backup row still parses and still has its keys."""
    vf = store["vf"].parent / "key.txt"
    vf.write_text("content\n")
    rows = store["jsonl"].read_text().splitlines(True)
    rows[0] = json.dumps(_node("aaaaaaaaaaaa", "deploy notes, the content of the key", 0)) + "\n"
    store["jsonl"].write_text("".join(rows))
    run(store, "aaaaaaaaaaaa", vfile=vf)   # exit code is not the point here: the key name in the live file keeps the raw count above 0
    bdirs = list((store["root"] / "redact-backups").iterdir())
    assert len(bdirs) == 1
    for line in (bdirs[0] / "knowledge.jsonl").read_text().splitlines():
        rec = json.loads(line)
        assert "content" in rec and "id" in rec, "a key was masked: the backup cannot be restored"


def _raw_forms_in_cells(db_path, value):
    """Direct scan of every TEXT cell of both tables for the value in any stored form (raw, and JSON-escaped), read from the schema."""
    forms = R._forms(value)
    con = sqlite3.connect(str(db_path))
    hits = 0
    for table in ("knowledge", "pending_contradictions"):
        cols = [r[1] for r in con.execute(f"PRAGMA table_info({table})") if "TEXT" in (r[2] or "").upper()]
        for row in con.execute(f"select {','.join(cols)} from {table}"):
            hits += sum(1 for c in row if isinstance(c, str) and any(f in c for f in forms))
    con.close()
    return hits


def test_r12_a_value_stored_json_escaped_in_tags_is_redacted_from_the_index_and_the_backup(store):
    """A non-ASCII character and a quote sit in knowledge.tags as JSON escapes; a replace on the raw text never matches them."""
    value = 'José "Ñandú"'
    rows = store["jsonl"].read_text().splitlines(True)
    node = _node("aaaaaaaaaaaa", f"deploy notes, owner {value}", 3, {"tags": [value, "t"]})
    rows.append(json.dumps(node) + "\n")
    store["jsonl"].write_text("".join(rows))
    db = RecallDB(store["db"])
    db.save_knowledge_nodes([node])
    db.close()
    assert _raw_forms_in_cells(store["db"], value) >= 1   # control: the escaped form is in the index before the run
    vf = store["vf"].parent / "esc.txt"
    vf.write_text(value + "\n", encoding="utf-8")
    p, _ = run(store, "aaaaaaaaaaaa", vfile=vf)
    assert p.returncode == 0, p.stdout + p.stderr
    assert _raw_forms_in_cells(store["db"], value) == 0
    bdirs = list((store["root"] / "redact-backups").iterdir())
    assert R.count_backup_left(bdirs[0], value) == 0
    assert _raw_forms_in_cells(bdirs[0] / "tables.db", value) == 0
    con = sqlite3.connect(str(store["db"]))
    tags = json.loads(con.execute("select tags from knowledge where id='aaaaaaaaaaaa'").fetchone()[0])
    con.close()
    assert tags == ["[redacted]", "t"], tags


def test_r12b_the_counter_sees_an_escaped_leftover_in_another_nodes_tags(store):
    """Another node's tags (index only, not the jsonl) still hold the escaped value: the command must exit 3 and count it, not print 0."""
    value = 'José "Ñandú"'
    other = _node("bbbbbbbbbbbb", "deploy notes for someone else", 1, {"tags": [value]})
    db = RecallDB(store["db"])
    db.save_knowledge_nodes([other])
    db.close()
    mine = _node("aaaaaaaaaaaa", f"deploy notes, owner {value}", 3, {"tags": [value, "t"]})
    store["jsonl"].write_text(store["jsonl"].read_text() + json.dumps(mine) + "\n")
    vf = store["vf"].parent / "esc2.txt"
    vf.write_text(value + "\n", encoding="utf-8")
    p, _ = run(store, "aaaaaaaaaaaa", vfile=vf)
    assert p.returncode == 3, p.stdout + p.stderr
    assert "in the index tables: 1" in p.stdout, p.stdout
    assert value not in p.stdout and value not in p.stderr


def _store_bytes(store):
    """Everything a refusal must leave alone: the jsonl bytes, a dump of both tables, and the absence of any backup dir."""
    con = sqlite3.connect(str(store["db"]))
    dump = [list(con.execute(f"select * from {t} order by 1")) for t in ("knowledge", "pending_contradictions")]
    con.close()
    return store["jsonl"].read_bytes(), repr(dump), (store["root"] / "redact-backups").exists()


def _refused(store, value, plant):
    """Plant ``value`` in a structural place, run the command, and require exit 6 with the store untouched."""
    plant(store)
    vf = store["vf"].parent / "struct.txt"
    vf.write_text(value + "\n", encoding="utf-8")
    before = _store_bytes(store)
    p, _ = run(store, "aaaaaaaaaaaa", vfile=vf)
    assert p.returncode == 6, p.stdout + p.stderr
    assert "structural field" in p.stderr, p.stderr
    assert value not in p.stdout and value not in p.stderr
    assert _store_bytes(store) == before
    assert before[2] is False
    return p


def test_r13_a_value_in_source_sessions_is_refused_and_nothing_is_written(store):
    def plant(st):
        rows = st["jsonl"].read_text().splitlines(True)
        rows.append(json.dumps(_node("aaaaaaaaaaaa", "deploy notes", 3, {"source_sessions": ["sess-unique-77"]})) + "\n")
        st["jsonl"].write_text("".join(rows))
    p = _refused(store, "sess-unique-77", plant)
    assert "source_sessions" in p.stderr


def test_r14_a_year_that_sits_in_the_dates_is_refused_not_rewritten(store):
    p = _refused(store, "2026", lambda st: None)
    assert "created_at" in p.stderr or "updated_at" in p.stderr


def test_r15_a_value_that_is_a_pending_rows_status_is_refused_even_on_another_nodes_row(store):
    def plant(st):
        con = sqlite3.connect(str(st["db"]))
        con.execute("UPDATE pending_contradictions SET status = 'zq-state-9'")
        con.commit()
        con.close()
    p = _refused(store, "zq-state-9", plant)
    assert "pending_contradictions.status" in p.stderr


def test_r16_escaped_tags_are_read_back_decoded_from_the_index_and_the_backup_by_an_independent_read(store):
    """Decode every JSON cell of the index and the backup and look at each string leaf: the command's own exit code is not the witness."""
    value = 'José "Ñandú"'
    node = _node("aaaaaaaaaaaa", f"owner {value}", 3, {"tags": [value, "t"]})
    store["jsonl"].write_text(store["jsonl"].read_text() + json.dumps(node) + "\n")
    db = RecallDB(store["db"])
    db.save_knowledge_nodes([node])
    db.close()
    vf = store["vf"].parent / "esc3.txt"
    vf.write_text(value + "\n", encoding="utf-8")
    p, _ = run(store, "aaaaaaaaaaaa", vfile=vf)
    assert p.returncode == 0, p.stdout + p.stderr
    bdir = next((store["root"] / "redact-backups").iterdir())
    for path in (store["db"], bdir / "tables.db"):
        con = sqlite3.connect(str(path))
        for (cell,) in con.execute("select tags from knowledge"):
            assert value not in "".join(R._leaves(json.loads(cell))), path
        con.close()


def test_r17_a_value_in_another_nodes_structural_field_stays_in_the_backup_and_exits_3(store):
    """The backup masks content fields only; another node's id quoted in this node's content is counted in the backup, as the docstring says."""
    vf = store["vf"].parent / "idval.txt"
    vf.write_text("bbbbbbbbbbbb\n", encoding="utf-8")
    rows = store["jsonl"].read_text().splitlines(True)
    rows.append(json.dumps(_node("aaaaaaaaaaaa", "see node bbbbbbbbbbbb for the key", 3)) + "\n")
    store["jsonl"].write_text("".join(rows))
    p, _ = run(store, "aaaaaaaaaaaa", vfile=vf)
    assert p.returncode == 3, p.stdout + p.stderr
    bdir = next((store["root"] / "redact-backups").iterdir())
    assert R.count_backup_left(bdir, "bbbbbbbbbbbb") > 0
    assert "bbbbbbbbbbbb" not in p.stdout and "bbbbbbbbbbbb" not in p.stderr


def test_r18_a_content_that_is_json_text_is_not_re_encoded_so_the_index_and_the_jsonl_agree_byte_for_byte(store):
    """Only tags is JSON by the schema: a content cell whose text parses as JSON (a non-ASCII character in it) gets a plain replace.
    Its own node and its own value, so no other row of the fixture holds the value."""
    val = "ana@example.test"
    content = json.dumps(["café", val], ensure_ascii=False)
    node = _node("cccccccccccc", content, 0)
    store["jsonl"].write_text(store["jsonl"].read_text() + json.dumps(node, ensure_ascii=False) + "\n", encoding="utf-8")
    db = RecallDB(store["db"])
    db.save_knowledge_nodes([node])
    db.close()
    vf = store["vf"].parent / "ana.txt"
    vf.write_text(val + "\n", encoding="utf-8")
    p, _ = run(store, "cccccccccccc", vfile=vf)
    assert p.returncode == 0, p.stdout + p.stderr
    last = [json.loads(l) for l in store["jsonl"].read_text(encoding="utf-8").splitlines() if '"cccccccccccc"' in l][-1]
    con = sqlite3.connect(str(store["db"]))
    idx = con.execute("select content from knowledge where id='cccccccccccc'").fetchone()[0]
    con.close()
    assert idx == last["content"] == '["café", "[redacted]"]', (idx, last["content"])
    bdir = next((store["root"] / "redact-backups").iterdir())
    con = sqlite3.connect(str(bdir / "tables.db"))
    assert con.execute("select content from knowledge where id='cccccccccccc'").fetchone()[0] == idx
    con.close()


def _save_again_as_0_30_did(store, content, tags):
    """Replace the row of a fact, which left the words of the earlier row in the word index. Older stores hold such."""
    con = sqlite3.connect(str(store["db"]))
    names = [name for _, name, *_ in con.execute("pragma table_info(knowledge)") if name != "rowid"]
    row = dict(zip(names, con.execute(f"select {','.join(names)} from knowledge where id = 'aaaaaaaaaaaa'").fetchone()))
    row |= {"content": content, "tags": json.dumps(tags), "embedding": None}
    con.execute(f"insert or replace into knowledge ({','.join(names)}) values ({','.join('?' * len(names))})",
                [row[name] for name in names])
    con.commit()
    con.close()


@pytest.mark.parametrize("content,tags", [
    (f"deploy notes, contact {VALUE} for the key (v2)", [VALUE, "t"]),
    ("deploy notes, contact nobody for the key", ["t"]),
], ids=["the same words", "other words"])
def test_r19_a_fact_saved_again_leaves_no_words_behind_in_the_word_index(store, content, tags):
    _save_again_as_0_30_did(store, content, tags)
    # The state this row is about: more matches in the word index than rows that carry the value.
    _, rows, _, matches = count_everywhere(store)
    assert matches == rows + 1
    p, _ = run(store, "aaaaaaaaaaaa")
    assert p.returncode == 0, p.stderr
    assert count_everywhere(store) == (0, 0, 0, 0)
    con = sqlite3.connect(str(store["db"]))
    assert con.execute("select count(*) from knowledge_fts where knowledge_fts match 'deploy'").fetchone()[0] == 2
    con.execute("insert into knowledge_fts(knowledge_fts, rank) values('integrity-check', 1)")   # raises when they differ
    con.close()


def test_r20_a_store_without_the_word_index_is_still_redacted_and_says_it_could_not_check(store):
    con = sqlite3.connect(str(store["db"]))
    for name in ("knowledge_ai", "knowledge_ad", "knowledge_au"):
        con.execute(f"drop trigger if exists {name}")
    con.execute("drop table knowledge_fts")
    con.commit()
    con.close()
    p, _ = run(store, "aaaaaaaaaaaa")
    assert p.returncode == 3 and "in knowledge_fts: -1" in p.stdout, p.stdout + p.stderr
    assert VALUE not in store["jsonl"].read_text(encoding="utf-8")
    con = sqlite3.connect(str(store["db"]))
    assert con.execute("select count(*) from knowledge where instr(content,?)>0 or instr(tags,?)>0", (VALUE, VALUE)).fetchone()[0] == 0
    con.close()

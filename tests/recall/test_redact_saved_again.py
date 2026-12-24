"""A saved fact that was written again keeps the words of its earlier row in the word index; redact takes them out too."""
import json
import sqlite3

import pytest

import synapt.recall.redact as redact
from synapt.recall.storage import RecallDB

VALUE = "quillfeatherword"


def _node(content):
    return {"id": "aaaaaaaaaaaa", "content": content, "category": "workflow", "confidence": 0.8, "status": "active", "tags": ["t"]}


@pytest.mark.parametrize("second", [f"notes {VALUE} here", "notes without it"], ids=["same words", "other words"])
def test_redact_finishes_for_a_fact_saved_again(tmp_path, second):
    jsonl, db_path = tmp_path / "knowledge.jsonl", tmp_path / "recall.db"
    first = _node(f"notes {VALUE} here")
    jsonl.write_text("".join(json.dumps(n) + "\n" for n in (first, _node(second))), encoding="utf-8")
    db = RecallDB(db_path)
    db.save_knowledge_nodes([first])
    db.save_knowledge_nodes([_node(second)])
    db.close()
    res = redact.redact_node_value("aaaaaaaaaaaa", VALUE, jsonl, db_path)
    assert (res.jsonl_left, res.db_left, res.fts_left) == (0, 0, 0)
    con = sqlite3.connect(db_path)
    try:
        assert con.execute("SELECT count(*) FROM knowledge_fts WHERE knowledge_fts MATCH 'notes'").fetchone()[0] == 1
        con.execute("INSERT INTO knowledge_fts(knowledge_fts, rank) VALUES('integrity-check', 1)")
    finally:
        con.close()

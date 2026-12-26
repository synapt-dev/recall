"""Copies are lines that read the same and lost the same in reading."""
import json

import synapt.recall.journal as journal_mod
from synapt.recall.journal import JournalEntry, compact_journal


def _line(**kw) -> str:
    d = {"timestamp": "2026-01-01T10:00:00+00:00", "session_id": "s1", "focus": "f"}
    d.update(kw)
    return json.dumps(d)


def _tidy(tmp_path, lines):
    path = tmp_path / "journal.jsonl"
    path.write_text("".join(l + "\n" for l in lines), encoding="utf-8")
    compact_journal(path)
    return path.read_text(encoding="utf-8").splitlines()


def test_lines_differing_only_in_an_unknown_key_both_stay(tmp_path):
    a, b = _line(later=1), _line(later=2)
    left = _tidy(tmp_path, [a, b, _line(), _line()])
    assert a in left and b in left


def test_lines_differing_only_in_a_value_read_as_empty_both_stay(tmp_path):
    a, b = _line(focus=5), _line(focus="")
    left = _tidy(tmp_path, [a, b, _line(), _line()])
    assert a in left and b in left


def test_lines_differing_only_in_a_flag_read_as_false_all_stay(tmp_path):
    odd = [_line(auto="false"), _line(auto="true"), _line(auto=1), _line(auto=[1])]
    left = _tidy(tmp_path, odd + [_line(), _line()])
    assert all(l in left for l in odd)


def test_same_unknown_key_and_value_is_a_copy(tmp_path):
    a = _line(later=1)
    left = _tidy(tmp_path, [a, a])
    assert left == [a]


def test_long_form_with_defaults_is_a_copy_of_the_short_line(tmp_path):
    short = _line()
    long = json.dumps(JournalEntry.from_dict(json.loads(short)).to_dict())
    assert long != short
    left = _tidy(tmp_path, [short, long])
    assert len(left) == 1


def test_lost_in_reading_names_unknown_keys_and_wrong_types():
    line = _line(later=1, focus=5).encode()
    entries, _, _ = journal_mod._parse_journal_bytes(line)
    assert json.loads(journal_mod._lost_in_reading(entries[0], line)) == {"later": 1, "focus": 5}

"""compact_journal keeps every manual checkpoint a session writes.

A long session writes several manual journal entries (scheduled checkpoints).
compact_journal used to keep one entry per session_id, so each checkpoint was
replaced by the next write. Storage now removes only exact duplicate rows and
auto entries; the one-entry-per-session READ view is unchanged, because the
newest write's next_steps are the handoff.
"""

import json
import tempfile
import unittest
from pathlib import Path

from synapt.recall.journal import (
    JournalEntry,
    append_entry,
    compact_journal,
    pending_next_steps,
)


class TestCompactKeepsCheckpoints(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.path = Path(self.tmpdir.name) / "journal.jsonl"

    def tearDown(self):
        self.tmpdir.cleanup()

    def _stored(self) -> list[dict]:
        with open(self.path, encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]

    def test_r1_two_manual_entries_in_one_session_both_survive(self):
        append_entry(JournalEntry(
            timestamp="2026-12-14T19:03:00+00:00", session_id="s1",
            focus="checkpoint one", done=["idea one"],
        ), self.path)
        append_entry(JournalEntry(
            timestamp="2026-12-14T23:03:00+00:00", session_id="s1",
            focus="checkpoint two", done=["idea two"],
        ), self.path)

        self.assertEqual(compact_journal(self.path), 0)
        self.assertEqual(
            [row["focus"] for row in self._stored()],
            ["checkpoint one", "checkpoint two"],
        )

    def test_r2_auto_entry_dropped_when_session_has_a_manual_one(self):
        append_entry(JournalEntry(
            timestamp="2026-12-14T18:00:00+00:00", session_id="s2",
            focus="auto stub", auto=True,
        ), self.path)
        append_entry(JournalEntry(
            timestamp="2026-12-14T19:00:00+00:00", session_id="s2",
            focus="manual", done=["x"],
        ), self.path)
        append_entry(JournalEntry(
            timestamp="2026-12-14T20:00:00+00:00", session_id="s2",
            files_modified=["a.py"], auto=True,
        ), self.path)

        self.assertEqual(compact_journal(self.path), 2)
        self.assertEqual([row["focus"] for row in self._stored()], ["manual"])

    def test_r3_auto_only_session_keeps_the_newest_auto(self):
        append_entry(JournalEntry(
            timestamp="2026-12-14T18:00:00+00:00", session_id="s3",
            focus="older auto", auto=True,
        ), self.path)
        append_entry(JournalEntry(
            timestamp="2026-12-14T19:00:00+00:00", session_id="s3",
            focus="newer auto", auto=True,
        ), self.path)

        self.assertEqual(compact_journal(self.path), 1)
        self.assertEqual([row["focus"] for row in self._stored()], ["newer auto"])

    def test_r4_byte_identical_rows_collapse_to_one(self):
        entry = JournalEntry(
            timestamp="2026-12-14T19:03:00+00:00", session_id="s4",
            focus="merged twice", done=["d"],
        )
        append_entry(entry, self.path)
        append_entry(entry, self.path)  # an archive merge appends the same row
        append_entry(JournalEntry(
            timestamp="2026-12-14T21:00:00+00:00", session_id="s4",
            focus="later checkpoint", done=["e"],
        ), self.path)

        self.assertEqual(compact_journal(self.path), 1)
        self.assertEqual(
            [row["focus"] for row in self._stored()],
            ["merged twice", "later checkpoint"],
        )

    def test_r5_step_dropped_by_a_later_checkpoint_is_not_pending(self):
        append_entry(JournalEntry(
            timestamp="2026-12-14T19:03:00+00:00", session_id="s5",
            focus="checkpoint one", next_steps=["step kept", "step dropped"],
        ), self.path)
        append_entry(JournalEntry(
            timestamp="2026-12-14T23:03:00+00:00", session_id="s5",
            focus="checkpoint two", next_steps=["step kept"],
        ), self.path)

        compact_journal(self.path)
        self.assertEqual(len(self._stored()), 2)
        self.assertEqual(pending_next_steps(self.path), ["step kept"])


if __name__ == "__main__":
    unittest.main()

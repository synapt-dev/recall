"""consolidate --dry-run prints each entry the run would consider, whole, with its source.

The dry run used to print `e.focus[:60]` for entries
with a focus only, per cluster, so a cluster could not be read whole from it:
a long focus was cut, a no-focus entry printed nothing, an entry in no cluster
printed nothing, and no line said where an entry lives.
"""
from __future__ import annotations

import contextlib
import io
import json
import re
from pathlib import Path

from synapt.recall.consolidate import cluster_journal_entries, consolidate
from synapt.recall.journal import _dedup_entries, _read_all_entries

LONG_FOCUS = "lighthouse " * 13 + "keeper"  # 149 characters
ENTRY = re.compile(r"^    - #(\d+) (.*)$")
SOURCE = re.compile(r"^      \[source: (.*) timestamp=(.*) session=(.*)\]$")
CLUSTER = re.compile(r"^  Cluster (\d+): (\d+) entries")
UNCLUSTERED = re.compile(r"^  Unclustered \(not consolidated\): (\d+)$")


def _row(ts, sid, focus="", files=(), done=()):
    return {"timestamp": ts, "session_id": sid, "focus": focus,
            "files_modified": list(files), "done": list(done)}


def _write(path: Path, rows: list[dict]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def _dry_run(tmp_path: Path, rows: list[dict], capsys):
    journal = _write(tmp_path / "journal.jsonl", rows)
    consolidate(project_dir=tmp_path, dry_run=True, force=True, min_entries=1,
                explicit_journal_path=journal,
                explicit_knowledge_path=tmp_path / "knowledge.jsonl")
    out = capsys.readouterr().out.splitlines()
    rich = [e for e in _dedup_entries(_read_all_entries(journal)) if e.has_rich_content()]
    return journal, out, rich


def _sections(out: list[str]):
    """Return [(header kind, header N, [(i, text, source line)])] in print order."""
    sections, cur = [], None
    for k, line in enumerate(out):
        m = CLUSTER.match(line) or UNCLUSTERED.match(line)
        if m:
            n = int(m.group(2)) if CLUSTER.match(line) else int(m.group(1))
            cur = ("cluster" if CLUSTER.match(line) else "unclustered", n, [])
            sections.append(cur)
            continue
        m = ENTRY.match(line)
        if m:
            assert cur is not None, f"entry line outside a section: {line!r}"
            src = out[k + 1] if k + 1 < len(out) else ""
            cur[2].append((int(m.group(1)), m.group(2), src))
    return sections


def _main_rows():
    a = ("a.py",)
    return [
        # five sharing a.py: one cluster of 5, split into overlapping windows
        _row("2026-12-01T00:00:01Z", "s1", LONG_FOCUS, a),
        _row("2026-12-01T00:00:02Z", "s2", "first line\nsecond line", a),
        _row("2026-12-01T00:00:03Z", "s3", "before\x85after", a),
        _row("2026-12-01T00:00:04Z", "s4", "", a, done=["tidied the parser"]),
        _row("2026-12-01T00:00:05Z", "s5", "fifth shared entry", a),
        # a singleton: its own file, no shared words
        _row("2026-12-01T00:00:06Z", "s6", "zebra quartz", ("z.py",)),
        # two no-session entries, one timestamp, different focus and files
        _row("2026-12-01T00:00:07Z", "", "orchid", ("p.py",)),
        _row("2026-12-01T00:00:07Z", "", "tungsten", ("q.py",)),
        # two no-session entries equal in every field
        _row("2026-12-01T00:00:08Z", "", "twin", ("t.py",)),
        _row("2026-12-01T00:00:08Z", "", "twin", ("t.py",)),
    ]


def test_preconditions_the_fixture_has_each_shape(tmp_path):
    """The fixture holds an overlap, a singleton, a no-focus entry and an equal pair."""
    journal = _write(tmp_path / "journal.jsonl", _main_rows())
    rich = [e for e in _dedup_entries(_read_all_entries(journal)) if e.has_rich_content()]
    clusters = cluster_journal_entries(rich)
    counts = {}
    for c in clusters:
        for e in c:
            counts[id(e)] = counts.get(id(e), 0) + 1
    assert any(v > 1 for v in counts.values()), "no entry sits in two clusters"
    assert any(id(e) not in counts for e in rich), "no unclustered entry"
    assert any(not e.focus for e in rich), "no no-focus entry"
    twins = [e for e in rich if e.focus == "twin"]
    assert len(twins) == 2 and twins[0] == twins[1] and twins[0] is not twins[1]


def test_r1_a_long_focus_prints_whole(tmp_path, capsys):
    _, out, _ = _dry_run(tmp_path, _main_rows(), capsys)
    texts = [t for _, _, items in _sections(out) for _, t, _ in items]
    assert len(LONG_FOCUS) > 60
    assert any(t == LONG_FOCUS or t.startswith(LONG_FOCUS + " (also") for t in texts)


def test_r2_each_entry_names_its_journal_timestamp_and_session(tmp_path, capsys):
    journal, out, rich = _dry_run(tmp_path, _main_rows(), capsys)
    rows = journal.read_text(encoding="utf-8").splitlines()
    seen = 0
    for _, _, items in _sections(out):
        for i, _, src in items:
            m = SOURCE.match(src)
            assert m, f"no source line after entry #{i}: {src!r}"
            path, ts, sid = m.groups()
            assert Path(path) == journal
            e = rich[i]
            assert ts == e.timestamp and sid == e.session_id
            in_file = sum(1 for r in rows if json.loads(r)["timestamp"] == ts)
            in_rich = sum(1 for x in rich if x.timestamp == ts)
            assert in_file == in_rich, (ts, in_file, in_rich)
            seen += 1
    assert seen >= len(rich)


def test_r3_every_entry_prints_and_each_cluster_prints_its_n(tmp_path, capsys):
    _, out, rich = _dry_run(tmp_path, _main_rows(), capsys)
    sections = _sections(out)
    printed = {i for _, _, items in sections for i, _, _ in items}
    assert printed == set(range(len(rich)))
    for kind, n, items in sections:
        assert len(items) == n, (kind, n, [i for i, _, _ in items])


def test_r3_the_two_equal_entries_print_two_positions(tmp_path, capsys):
    _, out, rich = _dry_run(tmp_path, _main_rows(), capsys)
    twins = [i for i, e in enumerate(rich) if e.focus == "twin"]
    printed = [i for _, _, items in _sections(out) for i, t, _ in items if t.startswith("twin")]
    assert set(printed) == set(twins) and len(twins) == 2


def test_r3_an_overlap_entry_prints_in_each_cluster_marked(tmp_path, capsys):
    _, out, _ = _dry_run(tmp_path, _main_rows(), capsys)
    clusters = [items for kind, _, items in _sections(out) if kind == "cluster"]
    where = {}
    for c, items in enumerate(clusters, 1):
        for i, t, _ in items:
            where.setdefault(i, []).append((c, t))
    overlaps = {i: v for i, v in where.items() if len(v) > 1}
    assert overlaps, "the file-sharing cluster of 5 gave no overlap"
    for i, places in overlaps.items():
        for c, t in places:
            others = [str(o) for o, _ in places if o != c]
            assert t.endswith(f"(also in cluster {', '.join(others)})"), (i, c, t)


def test_r4_line_breaks_print_on_one_line(tmp_path, capsys):
    _, out, _ = _dry_run(tmp_path, _main_rows(), capsys)
    texts = [t for _, _, items in _sections(out) for _, t, _ in items]
    assert any(t.startswith("first line\\nsecond line") for t in texts)
    assert any(t.startswith("before\\x85after") for t in texts)
    assert not any("\x85" in line for line in out)


def test_r3_a_no_focus_entry_prints(tmp_path, capsys):
    _, out, rich = _dry_run(tmp_path, _main_rows(), capsys)
    no_focus = [i for i, e in enumerate(rich) if not e.focus]
    texts = {i: t for _, _, items in _sections(out) for i, t, _ in items}
    assert no_focus and all(texts[i].startswith("(no focus)") for i in no_focus)


def test_the_temporal_fallback_overlap_is_marked(tmp_path, capsys):
    words = ["amber", "basalt", "cobalt", "dune", "ember", "fjord", "garnet"]
    rows = [_row(f"2026-12-02T00:00:0{k}Z", f"t{k}", w) for k, w in enumerate(words, 1)]
    _, out, rich = _dry_run(tmp_path, rows, capsys)
    sections = _sections(out)
    clusters = [items for kind, _, items in sections if kind == "cluster"]
    assert len(clusters) == 3, out
    where = {}
    for c, items in enumerate(clusters, 1):
        for i, t, _ in items:
            where.setdefault(i, []).append((c, t))
    overlaps = {i: v for i, v in where.items() if len(v) > 1}
    assert len(overlaps) == 2, overlaps
    for i, places in overlaps.items():
        for c, t in places:
            other = [o for o, _ in places if o != c][0]
            assert t.endswith(f"(also in cluster {other})"), (i, c, t)
    assert {i for i in where} == set(range(len(rich)))


def test_one_entry_prints_under_unclustered(tmp_path, capsys):
    _, out, rich = _dry_run(tmp_path, [_row("2026-12-03T00:00:01Z", "u1", "solitary")], capsys)
    assert "  Clusters found: 0" in out
    assert "  Unclustered (not consolidated): 1" in out
    sections = _sections(out)
    assert [(k, n, [i for i, _, _ in items]) for k, n, items in sections] == [("unclustered", 1, [0])]
    assert len(rich) == 1


# --- the MCP tool: the listing is captured, returned, capped, and stdout is restored ---

import sys  # noqa: E402

import synapt.recall.consolidate as consolidate_mod  # noqa: E402
from synapt.recall import server  # noqa: E402


def _patch_consolidate(monkeypatch, tmp_path, rows):
    journal = _write(tmp_path / "journal.jsonl", rows)
    real = consolidate_mod.consolidate

    def fixture_consolidate(**kw):
        kw.pop("model", None)
        return real(project_dir=tmp_path, min_entries=1, explicit_journal_path=journal,
                    explicit_knowledge_path=tmp_path / "knowledge.jsonl",
                    **{k: v for k, v in kw.items() if k in ("dry_run", "force")})

    monkeypatch.setattr(consolidate_mod, "consolidate", fixture_consolidate)
    return journal


def test_mcp_dry_run_writes_nothing_to_stdout_and_returns_the_listing(tmp_path, monkeypatch, capfd):
    _patch_consolidate(monkeypatch, tmp_path, _main_rows())
    out = server.recall_consolidate(dry_run=True, force=True)
    captured = capfd.readouterr()
    assert captured.out == ""
    rich_n = 10
    assert out.startswith(f"Dry run: {rich_n} entries, ")
    printed = {int(m.group(1)) for m in map(ENTRY.match, out.splitlines()) if m}
    assert printed == set(range(rich_n))


def test_mcp_dry_run_over_the_cap_is_cut_with_a_counted_notice(tmp_path, monkeypatch):
    rows = [_row(f"2026-12-04T00:{k // 60:02d}:{k % 60:02d}Z", f"c{k}", f"capword{k} " + "x" * 300, ("cap.py",))
            for k in range(200)]
    _patch_consolidate(monkeypatch, tmp_path, rows)
    monkeypatch.setattr(server, "_DRY_RUN_RETURN_CAP", 5_000)
    out = server.recall_consolidate(dry_run=True, force=True)
    head, _, rest = out.partition("\n")
    notice = out.rstrip("\n").splitlines()[-1]
    m = re.match(r"^(\d+) more entry lines not shown \((\d+) entries not shown above\); the whole listing: "
                 r"synapt recall consolidate --dry-run$", notice)
    assert m, notice
    body = rest[: rest.rfind(notice)]
    assert len(body) <= 5_000
    # the full listing, counted the other way
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        consolidate_mod.consolidate(dry_run=True, force=True)
    full_entry_lines = [ln for ln in buf.getvalue().splitlines() if ENTRY.match(ln)]
    returned_entry_lines = [ln for ln in body.splitlines() if ENTRY.match(ln)]
    assert int(m.group(1)) == len(full_entry_lines) - len(returned_entry_lines)
    assert int(m.group(1)) > 0
    returned_ids = {ENTRY.match(ln).group(1) for ln in returned_entry_lines}
    cut_ids = {ENTRY.match(ln).group(1) for ln in full_entry_lines[len(returned_entry_lines):]}
    assert int(m.group(2)) == len(cut_ids - returned_ids)
    # every kept entry line keeps its source line
    lines = body.splitlines()
    for k, ln in enumerate(lines):
        if ENTRY.match(ln):
            assert k + 1 < len(lines) and SOURCE.match(lines[k + 1]), ln
    assert returned_ids


def test_cap_notice_counts_an_overlap_entry_shown_above_the_cut_as_shown():
    """Entry 3 prints in cluster 1 (kept) and again in cluster 2 (cut): it is not 'not shown'."""
    def entry(i):
        return f"    - #{i} focus {i}\n      [source: j.jsonl timestamp=t{i} session=s{i}]\n"
    kept = "  Cluster 1: 2 entries\n" + entry(2) + entry(3)
    cut = "  Cluster 2: 3 entries\n" + entry(3) + entry(4) + entry(5)
    out = server._cap_dry_run_listing(kept + cut, cap=len(kept))
    assert out.splitlines()[-1].startswith(
        "3 more entry lines not shown (2 entries not shown above); ")


def test_r4b_every_str_splitlines_break_is_escaped():
    """Derive the break set from the language, not from a typed list: one entry, one line."""
    breaks = [chr(cp) for cp in range(0x110000) if len(("a" + chr(cp) + "b").splitlines()) == 2]
    assert len(breaks) >= 9, breaks
    for ch in breaks + ["\r\n"]:
        assert len(consolidate_mod._one_line("a" + ch + "b").splitlines()) == 1, repr(ch)


def test_r4c_each_break_has_its_own_visible_escape():
    """CRLF prints as \\r\\n, not \\n; other breaks print their code point."""
    one = consolidate_mod._one_line
    assert one("a\r\nb") == "a\\r\\nb"
    assert one("a\nb") == "a\\nb"
    assert one("a\rb") == "a\\rb"
    assert one("a\x1cb") == "a\\x1cb"
    assert one("a\u2028b") == "a\\u2028b"


def test_r2b_timestamp_and_session_print_on_the_source_line(capsys):
    """A break inside the timestamp or the session id stays on the one source line."""
    from types import SimpleNamespace
    e = SimpleNamespace(focus="f", timestamp="t1\nt2", session_id="s1\u2028s2")
    consolidate_mod._print_dry_run([e], [[e]], Path("j.jsonl"))
    out = capsys.readouterr().out
    src = [ln for ln in out.splitlines() if ln.startswith("      [source:")]
    assert src == ["      [source: j.jsonl timestamp=t1\\nt2 session=s1\\u2028s2]"]


def test_cap_never_keeps_an_entry_line_without_its_source_line():
    """A cap that fits the entry line but not its source line cuts before the entry."""
    head = "  Cluster 1: 1 entries\n"
    i = 0
    ent = f"    - #{i} focus {i}\n"
    src = "      [source: j.jsonl timestamp=t0 session=s0]\n"
    out = server._cap_dry_run_listing(head + ent + src + "tail\n", cap=len(head + ent))
    assert out.splitlines()[0] == head.rstrip("\n")
    assert not out.splitlines()[1].startswith("    - #")
    assert out.splitlines()[-1].startswith("1 more entry lines not shown (1 entries not shown above); ")


def test_mcp_dry_run_restores_stdout_when_consolidate_raises(monkeypatch):
    orig = sys.stdout

    def boom(**kw):
        print("partial line")
        raise RuntimeError("journal unreadable")

    monkeypatch.setattr(consolidate_mod, "consolidate", boom)
    out = server.recall_consolidate(dry_run=True)
    assert out == "Consolidation failed: journal unreadable"
    assert sys.stdout is orig

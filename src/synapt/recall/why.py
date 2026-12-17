"""``recall why FILE:LINE``: who last wrote these lines, and which recorded sessions touched the file around then.

A join of two things the index already has and nothing more: ``git blame`` for the range (commit, author, date) and
``TranscriptIndex.lookup_files`` for the sessions whose ``files_touched`` match the path inside a window around each
blame commit. No ranking and no classification: within a window the sessions come back newest first, exactly as
``recall_files`` returns them, so what is printed is what the index holds and the reader judges the relevance.

An empty window is printed as empty. "No recorded session matched this path near that commit" is an answer; a
guess that fills the gap would not be. The match is the index's partial-path match (``repair.py`` also matches
``src/graph/repair.py``), so the printed lines say "match this path", never "touched this file".
"""
from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

from synapt.recall import code_git

# How far either side of a blame commit a session may sit to be shown beside it. A named constant, not a tuning claim.
WINDOW_HOURS = 48

_TARGET = re.compile(r"^(?P<path>.+?):(?P<start>\d+)(?:-(?P<end>\d+))?$")


def parse_target(target: str) -> tuple[str, int, int]:
    """``path:LINE`` or ``path:START-END`` -> (path, start, end). Raises ValueError on anything else."""
    match = _TARGET.match(target.strip())
    if not match:
        raise ValueError(f"expected FILE:LINE or FILE:START-END, got {target!r}")
    start = int(match["start"])
    end = int(match["end"]) if match["end"] else start
    if start < 1 or end < start:
        raise ValueError(f"line range {start}-{end} is not valid (1-based, start <= end)")
    return match["path"], start, end


def _iso(epoch: int, delta_hours: int) -> str:
    moment = datetime.fromtimestamp(epoch, tz=timezone.utc) + timedelta(hours=delta_hours)
    return moment.strftime("%Y-%m-%dT%H:%M:%SZ")


def why(index, repo_root: str | Path, target: str, *, window_hours: int = WINDOW_HOURS, max_chunks: int = 3,
        max_tokens: int = 500) -> str:
    """The text of one answer. ``index`` is a loaded TranscriptIndex (or None when no index exists)."""
    if window_hours < 0:
        raise ValueError(f"window hours must be 0 or more, got {window_hours}")
    path, start, end = parse_target(target)
    root = Path(repo_root)
    absolute = Path(path)
    relative = str(absolute.resolve().relative_to(root.resolve())) if absolute.is_absolute() else path
    spans = code_git.blame_range(root, relative, start, end)

    spans = sorted(spans, key=lambda span: span.timestamp, reverse=True)
    lines = [f"why {relative}:{start}-{end}  ({len(spans)} blame commit{'s' if len(spans) != 1 else ''})"]
    for span in spans:
        when = datetime.fromtimestamp(span.timestamp, tz=timezone.utc).strftime("%Y-%m-%d %H:%M")
        lines.append("")
        lines.append(f"{span.sha[:8]}  {when} UTC  {span.author}  lines {span.line_start}-{span.line_end}")
        if index is None:
            lines.append("  no session index here, so no sessions to show; run `synapt recall setup`")
            continue
        found = index.lookup_files(
            relative,
            max_chunks=max_chunks,
            max_tokens=max_tokens,
            after=_iso(span.timestamp, -window_hours),
            before=_iso(span.timestamp, window_hours),
        )
        if found:
            lines.append(f"  recorded sessions whose touched files match this path, within {window_hours} h of the commit, newest first:")
            lines.extend("  " + row for row in found.splitlines())
        else:
            lines.append(f"  no recorded session with a touched file matching this path within {window_hours} h of the commit")
    return "\n".join(lines)

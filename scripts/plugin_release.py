"""Hold the Claude Code and Codex plugins to their numbers.

A client keeps the copy of a plugin it has until the plugin's version changes, however many files changed under it.
So a plugin whose files differ from the last release needs a higher version than the last release had.

`tests/fixtures/plugin-release.json` records what the last release shipped: recall's version and, for each plugin,
its version and a hash of each file. CI checks out no tags, so the record stands in for the tag.

    python scripts/plugin_release.py check           say what is wrong, exit 1; quiet and 0 when all is well
    python scripts/plugin_release.py record 0.32.0   check, then record the plugins as shipped in that recall release

`scripts/bump-version.sh` runs both. `record` refuses what `check` refuses: it would otherwise hide the fault.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RECORD = Path("tests") / "fixtures" / "plugin-release.json"
MANIFESTS = {
    "claude-plugin": Path(".claude-plugin") / "plugin.json",
    "codex-plugin": Path(".codex-plugin") / "plugin.json",
}
LITTER = {".DS_Store", "__pycache__", "Thumbs.db"}


def files(folder: Path) -> dict[str, str]:
    """Each file of a plugin folder with its hash, line ends made alike so a Windows checkout reads the same."""
    found = {}
    for path in sorted(folder.rglob("*")):
        inside = path.relative_to(folder)
        if path.is_file() and not LITTER.intersection(inside.parts):
            found[inside.as_posix()] = hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    return found


def state(root: Path) -> dict[str, dict]:
    """The plugins as they stand in this checkout."""
    return {
        name: {
            "version": json.loads((root / name / manifest).read_text(encoding="utf-8"))["version"],
            "files": files(root / name),
        }
        for name, manifest in MANIFESTS.items()
    }


def _number(version: str) -> tuple[int, ...] | None:
    return tuple(map(int, version.split("."))) if re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", version) else None


def problems(now: dict[str, dict], shipped: dict[str, dict]) -> list[str]:
    """One line for each plugin whose files changed since the record and whose version is not higher."""
    out = []
    for name, plugin in now.items():
        if name not in shipped:
            out.append(f"{name} has no entry in {RECORD.as_posix()}")
            continue
        before = shipped[name]
        changed = sorted(
            path
            for path in plugin["files"].keys() | before["files"].keys()
            if plugin["files"].get(path) != before["files"].get(path)
        )
        if not changed:
            continue
        new, old = _number(plugin["version"]), _number(before["version"])
        if new is None or old is None:
            out.append(f"{name}: version {plugin['version']!r} after {before['version']!r} is not three numbers")
        elif new <= old:
            out.append(
                f"{name}: {', '.join(changed)} changed since recall's last release, and the version is "
                f"{plugin['version']} (the release had {before['version']}); raise it in "
                f"{name}/{MANIFESTS[name].as_posix()}, or people who have the plugin keep the old files"
            )
    return out


def main(argv: list[str], root: Path = ROOT) -> int:
    if not (argv == ["check"] or (len(argv) == 2 and argv[0] == "record")):
        print(__doc__, file=sys.stderr)
        return 2
    now = state(root)
    found = problems(now, json.loads((root / RECORD).read_text(encoding="utf-8"))["plugins"])
    for line in found:
        print(f"Error: {line}", file=sys.stderr)
    if found:
        return 1
    if argv[0] == "record":
        text = json.dumps({"recall": argv[1], "plugins": now}, indent=2, sort_keys=True) + "\n"
        (root / RECORD).write_bytes(text.encode("utf-8"))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

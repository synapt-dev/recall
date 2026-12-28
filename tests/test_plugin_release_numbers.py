"""A plugin that changed since recall's last release carries a higher version than that release had.

Clients keep the copy of a plugin they have until its version changes. The start hooks of both plugins changed after
0.31.2 and both versions stayed, so nobody who had the plugin would have got the new hook. What the last release
shipped is recorded in `tests/fixtures/plugin-release.json`; `scripts/bump-version.sh` writes it.
"""

from __future__ import annotations

import importlib.util
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RECORD = "tests/fixtures/plugin-release.json"

_spec = importlib.util.spec_from_file_location("plugin_release", ROOT / "scripts" / "plugin_release.py")
plugin_release = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(plugin_release)


def _recall_version(root: Path) -> str:
    return re.search(r'^version = "(.+)"$', (root / "pyproject.toml").read_text(encoding="utf-8"), re.M).group(1)


def _manifest(root: Path, name: str) -> Path:
    return root / name / plugin_release.MANIFESTS[name]


def _set_version(root: Path, name: str, version: str) -> None:
    path = _manifest(root, name)
    path.write_text(json.dumps({**json.loads(path.read_text(encoding="utf-8")), "version": version}), encoding="utf-8")


@pytest.fixture
def shipped(tmp_path):
    """A copy of the repository's plugins in the moment after a release: the record says what stands there."""
    for part in ("claude-plugin", "codex-plugin"):
        shutil.copytree(ROOT / part, tmp_path / part)
    for part in ("scripts/plugin_release.py", "scripts/bump-version.sh", "pyproject.toml", "server.json",
                 "src/synapt/recall/__init__.py", RECORD):
        (tmp_path / part).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / part, tmp_path / part)
    for name in plugin_release.MANIFESTS:
        _set_version(tmp_path, name, "0.9.9")
    record = {"recall": _recall_version(tmp_path), "plugins": plugin_release.state(tmp_path)}
    (tmp_path / RECORD).write_text(json.dumps(record), encoding="utf-8")
    assert plugin_release.main(["check"], tmp_path) == 0
    return tmp_path


def test_a_plugin_that_changed_since_the_last_release_has_a_higher_version():
    record = json.loads((ROOT / RECORD).read_text(encoding="utf-8"))
    assert plugin_release.problems(plugin_release.state(ROOT), record["plugins"]) == []


def test_the_record_is_of_the_release_this_checkout_stands_on():
    assert json.loads((ROOT / RECORD).read_text(encoding="utf-8"))["recall"] == _recall_version(ROOT)


def test_every_plugin_folder_is_held_to_its_number():
    assert {path.name for path in ROOT.glob("[!.]*-plugin") if path.is_dir()} == set(plugin_release.MANIFESTS)


@pytest.mark.parametrize("name", sorted(plugin_release.MANIFESTS))
@pytest.mark.parametrize("change", ["edit", "add", "remove", "manifest"])
def test_a_changed_file_without_a_higher_version_is_refused(shipped, capsys, name, change):
    hooks = shipped / name / "hooks" / "hooks.json"
    if change == "edit":
        hooks.write_text(hooks.read_text(encoding="utf-8").replace("|compact", ""), encoding="utf-8")
        path = "hooks/hooks.json"
    elif change == "add":
        (shipped / name / "hooks" / "new.json").write_text("{}", encoding="utf-8")
        path = "hooks/new.json"
    elif change == "remove":
        (shipped / name / ".mcp.json").unlink()
        path = ".mcp.json"
    else:
        manifest = _manifest(shipped, name)
        manifest.write_text(manifest.read_text(encoding="utf-8").replace("Persistent", "Lasting"), encoding="utf-8")
        path = plugin_release.MANIFESTS[name].as_posix()
    assert plugin_release.main(["check"], shipped) == 1
    said = capsys.readouterr().err
    assert name in said and path in said and "0.9.9" in said, said
    _set_version(shipped, name, "0.9.8")
    assert plugin_release.main(["check"], shipped) == 1
    _set_version(shipped, name, "0.10.0")
    assert plugin_release.main(["check"], shipped) == 0


def test_the_record_is_not_written_over_a_forgotten_number(shipped):
    (shipped / "codex-plugin" / "hooks" / "new.json").write_text("{}", encoding="utf-8")
    before = (shipped / RECORD).read_bytes()
    assert plugin_release.main(["record", "9.8.7"], shipped) == 1
    assert (shipped / RECORD).read_bytes() == before


def test_a_version_that_is_not_three_numbers_is_refused(shipped, capsys):
    _set_version(shipped, "codex-plugin", "0.10")
    assert plugin_release.main(["check"], shipped) == 1
    assert "'0.10'" in capsys.readouterr().err


def test_windows_line_ends_and_litter_are_no_change(shipped):
    for path in [p for name in plugin_release.MANIFESTS for p in (shipped / name).rglob("*") if p.is_file()]:
        path.write_bytes(path.read_bytes().replace(b"\n", b"\r\n"))
    (shipped / "claude-plugin" / ".DS_Store").write_bytes(b"x")
    assert plugin_release.main(["check"], shipped) == 0


def _bump(root: Path, version: str) -> subprocess.CompletedProcess:
    return subprocess.run(["bash", str(root / "scripts" / "bump-version.sh"), version],
                          capture_output=True, text=True, timeout=60)


# The script edits with BSD `sed -i ''`, which GNU sed reads as a file name, so it runs on macOS only.
@pytest.mark.skipif(sys.platform != "darwin", reason="bump-version.sh uses BSD sed -i ''")
def test_a_release_records_what_it_ships_so_the_next_change_needs_a_new_number(shipped):
    hooks = shipped / "claude-plugin" / "hooks" / "hooks.json"
    hooks.write_text(hooks.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    _set_version(shipped, "claude-plugin", "0.10.0")
    ran = _bump(shipped, "9.8.7")
    assert ran.returncode == 0, ran.stdout + ran.stderr
    record = json.loads((shipped / RECORD).read_text(encoding="utf-8"))
    assert record == {"recall": "9.8.7", "plugins": plugin_release.state(shipped)}
    hooks.write_text(hooks.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    assert plugin_release.main(["check"], shipped) == 1


@pytest.mark.skipif(sys.platform != "darwin", reason="bump-version.sh uses BSD sed -i ''")
def test_a_release_with_a_forgotten_number_stops_before_it_writes(shipped):
    hooks = shipped / "claude-plugin" / "hooks" / "hooks.json"
    hooks.write_text(hooks.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    kept = {path: path.read_bytes() for path in shipped.rglob("*") if path.is_file()}
    ran = _bump(shipped, "9.8.7")
    assert ran.returncode != 0 and "claude-plugin: hooks/hooks.json changed" in ran.stderr, ran.stdout + ran.stderr
    assert {path: path.read_bytes() for path in shipped.rglob("*") if path.is_file()} == kept

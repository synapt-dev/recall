"""`server.json` is the MCP registry entry; a version bump has to move it, or the registry names a release that is gone.

`scripts/bump-version.sh` moved `pyproject.toml` and `__init__.py` and never touched `server.json`, so the file sat at
0.21.0 while the package reached 0.30.1, and the registry could not list the current release. These rows pin that the
script now moves both version fields in `server.json` and leaves the rest of the file alone, and that the committed
file keeps the two fields equal on the current schema.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCHEMA = "https://static.modelcontextprotocol.io/schemas/2025-12-11/server.schema.json"


def _server() -> dict:
    return json.loads((ROOT / "server.json").read_text(encoding="utf-8"))


def test_server_json_names_one_version_twice_on_the_current_schema():
    data = _server()
    assert data["$schema"] == SCHEMA
    assert data["version"] == data["packages"][0]["version"]
    assert data["packages"][0]["registryType"] == "pypi" and data["packages"][0]["identifier"] == "synapt"


# The script edits with BSD `sed -i ''`, which GNU sed reads as a file name, so it runs on macOS only.
@pytest.mark.skipif(sys.platform != "darwin", reason="bump-version.sh uses BSD sed -i ''")
def test_a_version_bump_moves_server_json_and_nothing_else_in_it(tmp_path):
    (tmp_path / "scripts").mkdir()
    (tmp_path / "src" / "synapt" / "recall").mkdir(parents=True)
    shutil.copy(ROOT / "scripts" / "bump-version.sh", tmp_path / "scripts" / "bump-version.sh")
    shutil.copy(ROOT / "scripts" / "plugin_release.py", tmp_path / "scripts" / "plugin_release.py")
    for part in ("claude-plugin", "codex-plugin", "tests/fixtures"):
        shutil.copytree(ROOT / part, tmp_path / part)
    shutil.copy(ROOT / "pyproject.toml", tmp_path / "pyproject.toml")
    shutil.copy(ROOT / "server.json", tmp_path / "server.json")
    shutil.copy(ROOT / "src" / "synapt" / "recall" / "__init__.py", tmp_path / "src" / "synapt" / "recall" / "__init__.py")
    before = json.loads((tmp_path / "server.json").read_text(encoding="utf-8"))
    ran = subprocess.run(["bash", str(tmp_path / "scripts" / "bump-version.sh"), "9.8.7"],
                         capture_output=True, text=True, timeout=60)
    assert ran.returncode == 0, ran.stdout + ran.stderr
    after = json.loads((tmp_path / "server.json").read_text(encoding="utf-8"))
    assert after["version"] == "9.8.7" and after["packages"][0]["version"] == "9.8.7", after
    for key in ("$schema", "name", "description", "repository"):
        assert after[key] == before[key], key
    assert {k: v for k, v in after["packages"][0].items() if k != "version"} == \
           {k: v for k, v in before["packages"][0].items() if k != "version"}
    assert "server.json" in ran.stdout, ran.stdout

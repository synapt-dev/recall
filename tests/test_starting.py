"""Another program is started so that the folder recall works in cannot stand in for it."""

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from synapt import starting
from synapt.recall import cli

SOURCE = Path(starting.__file__).parent


def told(command, folder, **how):
    done = subprocess.run(command, cwd=folder, capture_output=True, encoding="utf-8", timeout=60, **how)
    assert done.returncode == 0, done.stderr
    return done.stdout


def test_our_module_runs_as_python_m_runs_it(tmp_path):
    """Same words out, for a command of ours, as the plain call gives from an empty folder."""
    plain = told([sys.executable, "-m", "synapt.recall.cli", "journal", "--help"], tmp_path)
    assert "usage:" in plain
    assert told(starting.own_python("synapt.recall.cli", "journal", "--help"), tmp_path) == plain


def test_the_child_leaves_out_the_folder_it_is_started_in(tmp_path):
    ask = "; import json; print(json.dumps([sys.path, sys.argv]))"
    path, argv = json.loads(told([sys.executable, "-c", starting.WITHOUT_THE_FOLDER + ask, "a b"], tmp_path))
    assert argv == ["-c", "a b"]
    assert "" not in path and str(tmp_path) not in path
    whole, _ = json.loads(told([sys.executable, "-c", "import sys" + ask, "a b"], tmp_path))
    assert whole[0] == "" and whole[1:] == path  # that place, and nothing else


@pytest.mark.skipif(sys.version_info < (3, 11), reason="-P is known from Python 3.11 on")
def test_nothing_more_is_left_out_when_python_leaves_the_folder_out_itself(tmp_path):
    ask = "; import json; print(json.dumps(sys.path))"
    whole = told([sys.executable, "-P", "-c", "import sys" + ask], tmp_path)
    assert told([sys.executable, "-P", "-c", starting.WITHOUT_THE_FOLDER + ask], tmp_path) == whole


def test_the_background_refresh_begins_by_leaving_the_folder_out():
    assert cli._BACKGROUND_COLD_REFRESH_SCRIPT.splitlines()[0] == starting.WITHOUT_THE_FOLDER


def test_every_python_we_start_is_started_by_one_of_four_lines():
    """A new place that starts a Python goes through own_python, or is read and added here."""
    lines = [f"{file.relative_to(SOURCE).as_posix()}: {line.strip()}"
             for file in sorted(SOURCE.rglob("*.py")) for line in file.read_text(encoding="utf-8").splitlines()
             if re.search(r"\bsys\.executable\b", line) and not line.strip().startswith("#")]
    assert lines == [
        "recall/cli.py: [sys.executable, \"-c\", _BACKGROUND_COLD_REFRESH_SCRIPT, str(store_root), str(project_dir),",
        "recall/embeddings.py: self._cmd = cmd or [sys.executable, \"-I\", \"-m\", \"synapt.recall.embed_child\"]",
        "recall/server.py: os.execv(sys.executable, [sys.executable] + sys.argv)",
        "starting.py: return [sys.executable, \"-c\", _RUN, module, *args]",
    ]


def test_no_model_is_loaded_with_leave_to_run_code_of_its_own():
    text = "".join(file.read_text(encoding="utf-8") for file in sorted((SOURCE / "_models").glob("*.py")))
    assert re.findall(r"trust_remote_code\W+(\w+)", text) == ["False"] * 3


def test_a_program_is_found_in_the_full_folders_of_path_only(tmp_path, monkeypatch):
    here, there, last = tmp_path / "here", tmp_path / "the re", tmp_path / "last"
    for folder in (here, there, last):
        folder.mkdir()
        (folder / "git.exe").write_text("")
    monkeypatch.chdir(here)
    path = os.pathsep.join(["", ".", str(tmp_path / "none"), f'"{there}"', str(last)])
    assert starting.on_path("git.exe", path) == str(there / "git.exe")
    with pytest.raises(FileNotFoundError):
        starting.on_path("git.exe", os.pathsep.join(["", "."]))


def test_a_program_is_started_by_its_full_path_on_windows_and_by_its_name_elsewhere():
    if os.name == "nt":
        assert Path(starting.program("git")).is_absolute()
    else:
        assert starting.program("git") == "git"

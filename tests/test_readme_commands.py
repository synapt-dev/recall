"""Every `synapt ...` line in a README shell block is a command the CLI accepts.

A stranger copies these lines first. On 2026-12-16 a clean install of 0.30.1
ran `synapt recall files` and `synapt recall timeline` from the README and got
rc 2, because both are MCP tools with no CLI verb. This row runs each README
command's subcommand path with --help, so a line naming a verb the CLI does not
have fails here instead of on a stranger's machine.

The paste rows cover the shell the lines land in. An interactive zsh, the
default on a Mac, does not treat `#` as a comment, so a note after a command is
passed to it as words; and it reads an unquoted `synapt[openai]` as a file
pattern and stops with "no matches found".
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import textwrap
from html import unescape
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"
_FENCE_OPEN = re.compile(r"^```(bash|sh|shell|console)\s*$")
_STOP = tuple("\"'-<>|&;$(`")


def readme_commands(text: str) -> list[list[str]]:
    """The subcommand path of each `synapt` line inside a shell fence: `synapt`
    and the words after it, stopping at the first quote, flag, comment or shell
    operator. Any other word is kept, so a misspelt verb (`recall Files`) reaches
    the parser and fails there instead of being dropped."""
    found: list[list[str]] = []
    inside = False
    for line in text.splitlines():
        if not inside:
            inside = bool(_FENCE_OPEN.match(line.strip()))
            continue
        if line.strip().startswith("```"):
            inside = False
            continue
        words = line.split("#", 1)[0].split()
        if not words or words[0] != "synapt":
            continue
        path = []
        for word in words[1:]:
            if word.startswith(_STOP):
                break
            path.append(word)
        if path not in found:
            found.append(path)
    return found


def test_the_readme_names_at_least_one_command():
    assert readme_commands(README.read_text(encoding="utf-8")), "no synapt line found in a README shell block"


def test_the_parser_sees_a_line_naming_a_verb_the_cli_lacks():
    """Control for the row below: the extractor keeps the verb it would test."""
    text = "```bash\nsynapt recall files \"src/auth.py\"\n```\n"
    assert readme_commands(text) == [["recall", "files"]]


def test_a_misspelt_verb_is_kept_so_the_parser_rejects_it():
    text = "```bash\nsynapt recall Files x\nsynapt recall files_x\nsynapt recall search \"q\" | head\n```\n"
    assert readme_commands(text) == [["recall", "Files", "x"], ["recall", "files_x"], ["recall", "search"]]


@pytest.mark.parametrize(
    "path", readme_commands(README.read_text(encoding="utf-8")), ids=lambda p: " ".join(["synapt", *p])
)
def test_each_readme_command_is_accepted_by_the_cli(path):
    proc = subprocess.run(
        [sys.executable, "-c", "import sys; from synapt.cli import main; sys.argv = ['synapt', *sys.argv[1:]]; main()", *path, "--help"],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, f"`synapt {' '.join(path)} --help` exited {proc.returncode}:\n{proc.stderr[-800:]}"


PASTE_PAGES = [README, ROOT / "langchain-synapt" / "README.md", *sorted((ROOT / "docs").rglob("*.md")), *sorted((ROOT / "docs").rglob("*.html"))]
_HTML_CODE = re.compile(r"<code[^>]*>(.*?)</code>", re.S)
_COMMAND = re.compile(r"^\s*(?:\$ )?(?:pip3?|pipx|uvx?|python3?|synapt|claude|npm|npx|brew)\s")
_QUOTED = re.compile(r"\"[^\"]*\"|'[^']*'")


def pasted_lines(text: str, html: bool = False) -> list[str]:
    """The lines a reader pastes into a shell: every line of a shell fence, or,
    on an HTML page, the command lines of a code element and any # line beside
    them (an apostrophe in such a note opens a string and eats the next lines)."""
    if html:
        blocks = [unescape(block).splitlines() for block in _HTML_CODE.findall(text)]
        shell = [block for block in blocks if any(_COMMAND.match(line) for line in block)]
        return [line for block in shell for line in block if _COMMAND.match(line) or line.lstrip().startswith("#")]
    found: list[str] = []
    inside, until = False, ""
    for line in text.splitlines():
        if until:  # a here-document with a quoted end word: the shell reads nothing in it
            until = "" if line.strip() == until else until
            continue
        opened = re.search(r"<<'(\w+)'\s*$", line) if inside else None
        until = opened.group(1) if opened else ""
        if line.strip().startswith("```"):
            inside = not inside and bool(_FENCE_OPEN.match(line.strip()))
        elif inside and line.strip():
            found.append(line)
    return found


def has_note(line: str) -> bool:
    return any(word.startswith("#") for word in _QUOTED.sub("Q", line).split())


def has_bare_bracket(line: str) -> bool:
    return bool(re.search(r"\w\[[^\]\s]+\]", _QUOTED.sub("Q", line)))


def test_the_paste_checks_see_both_faults_and_pass_the_quoted_form():
    """Control for the rows below."""
    text = "```bash\npip install synapt[x]  # note\npip install \"synapt[x]\"\nsynapt say \"see #dev\"\n```\npip install synapt[y] # prose\n"
    lines = pasted_lines(text)
    assert [(has_note(line), has_bare_bracket(line)) for line in lines] == [(True, True), (False, False), (False, False)]
    page = "<pre><code>pip install synapt[x]\nx[0] = 1</code></pre>"
    assert [has_bare_bracket(line) for line in pasted_lines(page, html=True)] == [True]
    alone = "```bash\n# each repo's log\nsynapt init\n```\n"
    assert [has_note(line) for line in pasted_lines(alone)] == [True, False]
    alone = "<pre><code># each repo's log\nsynapt init</code></pre>"
    assert [has_note(line) for line in pasted_lines(alone, html=True)] == [True, False]


def test_the_paste_checks_skip_only_a_quoted_here_document():
    text = "```bash\npython3 - <<'PY'\nx[0] = 1\nPY\npip install synapt[x]\ncat <<PY\ny[0]\nPY\n```\n"
    assert pasted_lines(text) == ["python3 - <<'PY'", "pip install synapt[x]", "cat <<PY", "y[0]", "PY"]


@pytest.mark.skipif(os.name == "nt", reason="the README gives these steps for macOS and Linux")
def test_the_readme_step_takes_out_our_hooks_and_keeps_the_rest(tmp_path, monkeypatch):
    from synapt.recall import cli

    monkeypatch.setenv("HOME", str(tmp_path))
    path = tmp_path / ".claude" / "settings.json"
    path.parent.mkdir()
    mine = {"type": "command", "command": "echo mine"}
    before = {"theme": "dark", "hooks": {"PreCompact": [{"matcher": "", "hooks": [mine]}], "Stop": [{"hooks": [mine]}]}}
    path.write_text(json.dumps(before), encoding="utf-8")
    assert cli._install_global_hooks("/a b/synapt") == 3
    assert path.read_text(encoding="utf-8").count("synapt") == 3
    section = README.read_text(encoding="utf-8").split("## Remove recall and all its data")[1]
    step = re.search(r"python3 - <<'PY'\n(.*?)\n *PY\n", section, re.S).group(1)
    subprocess.run([sys.executable, "-c", textwrap.dedent(step)], check=True, timeout=60)
    assert json.loads(path.read_text(encoding="utf-8")) == before


@pytest.mark.skipif(os.name == "nt", reason="the README gives these steps for macOS and Linux")
def test_a_second_run_of_the_hook_step_keeps_the_first_copy(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    path = tmp_path / ".claude" / "settings.json"
    path.parent.mkdir()
    text = json.dumps({"hooks": {"Stop": [{"hooks": [{"command": "synapt recall hook stop"}]}]}})
    path.write_text(text, encoding="utf-8")
    section = README.read_text(encoding="utf-8").split("## Remove recall and all its data")[1]
    step = textwrap.dedent(re.search(r"python3 - <<'PY'\n(.*?)\n *PY\n", section, re.S).group(1))
    for _ in range(2):
        subprocess.run([sys.executable, "-c", step], check=True, timeout=60)
    assert "synapt" not in path.read_text(encoding="utf-8")
    assert path.with_name("settings.json.before-synapt-removal").read_text(encoding="utf-8") == text


@pytest.mark.skipif(os.name == "nt", reason="the README gives these steps for macOS and Linux")
def test_the_readme_steps_find_and_delete_every_store_also_under_its_older_names(tmp_path):
    home = tmp_path / "a home"
    stores = [".synapt/channels", ".synapse-recall/app", "p1/.synapt/recall", "p2/.synapse-recall", "p 3/.synapse/recall"]
    for store in stores:
        (home / store).mkdir(parents=True)
        (home / store / "chunks.jsonl").write_text("SAID IN A SESSION", encoding="utf-8")
    (home / "p 3/.synapse/other.txt").write_text("not ours", encoding="utf-8")
    section = README.read_text(encoding="utf-8").split("## Remove recall and all its data")[1]
    boxes = [box.strip() for box in re.findall(r"^ *```bash\n(.*?)^ *```", section, re.S | re.M)]
    find, = [box for box in boxes if box.startswith("find ")]
    project, last = [box for box in boxes if box.startswith("rm ")]
    env = {"HOME": str(home), "PATH": "/usr/bin:/bin"}

    def run(command: str) -> str:
        return subprocess.run(["sh", "-c", command], env=env, capture_output=True, text=True, timeout=60, check=True).stdout

    listed = run(find).splitlines()
    assert len(listed) == len(stores)
    for path in listed:
        if Path(path).parent != home:
            assert project.count("/path/to/project/.synapt") == 1
            run(project.replace("/path/to/project/.synapt", path))
    assert sorted(p.name for p in home.iterdir() if p.name.startswith(".")) == [".synapse-recall", ".synapt"]
    run(last)
    assert [p.name for p in home.rglob("*") if p.is_file()] == ["other.txt"]


@pytest.mark.skipif(os.name == "nt", reason="the README gives these steps for macOS and Linux")
def test_the_readme_says_the_search_covers_the_home_only_and_works_for_another_folder(tmp_path):
    home, disk = tmp_path / "home", tmp_path / "disk"
    home.mkdir()
    (disk / "p/.synapt/recall").mkdir(parents=True)
    section = README.read_text(encoding="utf-8").split("## Remove recall and all its data")[1]
    step = re.search(r"^4\. .*?(?=^5\. )", section, re.S | re.M).group(0)
    assert "home folder only" in step and "in place of `~`" in step
    find = re.search(r"^ *(find .*)$", step, re.M).group(1)
    env = {"HOME": str(home), "PATH": "/usr/bin:/bin"}
    listed = [subprocess.run(["sh", "-c", c], env=env, capture_output=True, text=True, timeout=60, check=True).stdout.split()
              for c in (find, find.replace("~", f"'{disk}'", 1))]
    assert listed == [[], [str(disk / "p/.synapt")]]


def deletes_beside_another_command(text: str) -> list[str]:
    """The shell fences that hold an rm -r and one more line: a copy button takes them all, so nobody looks first."""
    fences = re.findall(r"^ *```(?:bash|sh|shell|console|zsh)\n(.*?)^ *```", text, re.S | re.M)
    return [f for f in fences if re.search(r"\brm\s+-\w*r", f) and len(re.split(r"\n|;|&&|\|", f.strip())) > 1]


def test_no_page_deletes_a_folder_in_the_same_box_as_another_command():
    assert deletes_beside_another_command("```bash\nls ~/.x\nrm -rf ~/.x\n```\n")
    assert deletes_beside_another_command("- a\n\n   ```bash\n   cd x && rm -rf .x\n   ```\n")
    assert not deletes_beside_another_command("```bash\nls ~/.x\n```\nThen:\n```bash\nrm -rf ~/.x\n```\n")
    readme = README.read_text(encoding="utf-8")
    assert readme.count("   rm -rf ") == 2
    assert deletes_beside_another_command(readme) == []


def test_the_readme_and_the_docs_pages_give_the_paste_checks_lines_to_read():
    assert len(pasted_lines(README.read_text(encoding="utf-8"))) >= 20
    for name in ("guide.html", "reference.html"):
        assert len(pasted_lines((ROOT / "docs" / name).read_text(encoding="utf-8"), html=True)) >= 5


@pytest.mark.parametrize("page", PASTE_PAGES, ids=lambda p: p.relative_to(ROOT).as_posix())
def test_no_note_follows_a_command_a_reader_pastes(page):
    lines = pasted_lines(page.read_text(encoding="utf-8"), html=page.suffix == ".html")
    assert [line for line in lines if has_note(line)] == []


@pytest.mark.parametrize("page", PASTE_PAGES, ids=lambda p: p.relative_to(ROOT).as_posix())
def test_every_bracketed_install_name_is_quoted(page):
    lines = pasted_lines(page.read_text(encoding="utf-8"), html=page.suffix == ".html")
    assert [line for line in lines if has_bare_bracket(line)] == []

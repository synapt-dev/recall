# Contributing to recall

Thank you for looking at recall. This page takes you from a fork to an open pull request. If a step here does not work, that is a fault in this page, and a pull request that mends it is welcome.

Found a security problem? Please do not open an issue. Write to security@synapt.dev; [SECURITY.md](SECURITY.md) says what to include.

## 1. Fork, then clone your fork

You cannot push to this repository, so work in a copy of your own. Press **Fork** on GitHub, then:

```bash
git clone https://github.com/YOUR-NAME/recall.git
cd recall
git remote add upstream https://github.com/synapt-dev/recall.git
git fetch upstream
git switch -c my-change upstream/dev
```

The last line starts your branch from `dev`, where all new work goes.

## 2. Install and run the tests

You need Python 3.10 or newer. In a fresh virtual environment, from the repository's folder:

```bash
pip install -e ".[test,dashboard,anthropic,openai]"
pytest tests/ -v -m "not network"
```

These are the install and the tests that our checks run on every pull request, on Linux, Windows and macOS with Python 3.10, 3.11, 3.12 and 3.13. You do not need all of those; the checks cover the rest.

To run one file:

```bash
pytest tests/recall/test_core.py -v
```

A few tests are marked `network` because they download packages. They run in a check of their own. Run them only if you changed packaging:

```bash
pytest tests/ -v -m network
```

If a test fails before you have changed anything, tell us in your pull request, with the test's name and your system.

## 3. Make your change

Before your first change is merged, we ask you to agree to the contributor agreement in [CLA.md](CLA.md).

- Use type annotations, and start each new module with `from __future__ import annotations`.
- Keep new dependencies to a minimum.
- Add a test. Tests for recall's features are in `tests/recall/`; tests for top-level modules are in `tests/`.
- Add a line to `CHANGELOG.md`, under **[Unreleased]**, in the group that fits, such as **Fixed**. Say first what changes for the person who uses recall, then why.

## 4. Open the pull request against `dev`

```bash
git push -u origin my-change
```

**Look at the base branch before you press the button.** GitHub suggests `main`. Change it to `dev`. If you opened it against `main` by mistake, press **Edit** next to the title and change the base there; you do not need a new pull request.

Why `dev`: every contribution goes to `dev`. `main` only takes releases.

The form asks for a short summary, the issue you close if there is one, a line called "Premium boundary", and how you tested. For the "Premium boundary" line, a sentence is enough: say that your change belongs in this open repository, and why.

## 5. What happens next

- **The checks do not start at once.** For every pull request from outside, GitHub waits for a maintainer to approve the run. That is expected, and nothing is wrong with your change.
- **A maintainer reads it and merges it.** You do not need to merge or to ask for rights.
- We may ask for changes. Push them to the same branch and the pull request updates itself.

### If the check called `boundary-lint` fails

This check looks through the Python, TOML and YAML files of the repository, tests included, for a short list of names that must not appear here. If it finds one, it prints the file and the line.

To mend it, open that line and rename or remove the name. If you think the check is wrong, say so in the pull request and leave it as it is; a maintainer will look.

## Writing a plugin

A plugin adds tools to recall without changing this repository:

1. Export a function `register_tools(mcp: FastMCP) -> None`.
2. If you like, set `PLUGIN_NAME` and `PLUGIN_VERSION` in the module.
3. Register it in your own `pyproject.toml` under `[project.entry-points."synapt.plugins"]`.

## License

recall is under the [MIT License](LICENSE).

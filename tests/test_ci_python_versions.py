"""Every Python version the package claims to support is one the unit-test jobs run.

pyproject.toml lists supported versions as trove classifiers; .github/workflows/tests.yml
runs the suite on its own list. Nothing tied the two, so 3.13 was claimed for months
while no unit-test job ran it.
"""

import re
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

ROOT = Path(__file__).resolve().parent.parent
CLASSIFIER = re.compile(r"^Programming Language :: Python :: (3\.\d+)$")


def _claimed_versions():
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    found = (CLASSIFIER.match(c) for c in data["project"]["classifiers"])
    return {m.group(1) for m in found if m}


def _unit_test_versions():
    text = (ROOT / ".github" / "workflows" / "tests.yml").read_text(encoding="utf-8")
    job = re.search(r"^  unit-tests:\n(.*?)(?=^  \S)", text, re.M | re.S)
    assert job, "tests.yml has no unit-tests job"
    line = re.search(r"^\s+python-version: \[(.*)\]$", job.group(1), re.M)
    assert line, "unit-tests job has no python-version matrix list"
    return set(re.findall(r'"(3\.\d+)"', line.group(1)))


def test_every_claimed_python_version_runs_in_the_unit_test_jobs():
    claimed = _claimed_versions()
    assert claimed, "pyproject.toml claims no Python 3.x version"
    missing = sorted(claimed - _unit_test_versions(), key=lambda v: int(v.split(".")[1]))
    assert not missing, (
        f"pyproject.toml claims Python {', '.join(missing)} but the unit-tests matrix "
        f"in .github/workflows/tests.yml does not run it"
    )

"""gr1's machine cache at ``$HOME/.grip/cache`` does not make $HOME a gr2 workspace.

gr1 (grip ``src/core/workspace_cache.rs``) keeps a machine-level bare-repo cache at
``$GRIP_CACHE_DIR`` or ``$HOME/.grip/cache``. The walk took that ``.grip`` for gr2's workspace
marker, so every folder under $HOME resolved to $HOME as a gripspace, and with any repo directly
under $HOME (``~/.nvm``) the env-bound marker write planted ``$HOME/.synapt/gripspace-root``.
"""

from pathlib import Path
from unittest.mock import patch

import pytest

from synapt.recall.core import (
    _find_gripspace_root,
    _gripspace_cache,
    _persist_shared_gripspace_root,
    _read_shared_gripspace_root_marker,
    _record_root,
    _recorded_root,
    _worktree_name,
    project_data_dir,
)


def _home_with_gr1_cache(tmp_path: Path) -> tuple[Path, Path]:
    home = tmp_path / "home" / "user"
    (home / ".grip" / "cache" / "example_com_app.git").mkdir(parents=True)
    (home / "dotrepo" / ".git").mkdir(parents=True)  # any repo directly under HOME (~/.nvm)
    project = home / "project"
    project.mkdir()
    return home, project


def test_a_gr1_cache_at_home_is_not_a_workspace(tmp_path):
    home, project = _home_with_gr1_cache(tmp_path)
    with patch("synapt.recall.core.Path.home", return_value=home):
        _gripspace_cache.clear()
        assert _find_gripspace_root(project) is None


def test_no_marker_is_written_into_home_from_a_folder_under_it(tmp_path, monkeypatch):
    home, project = _home_with_gr1_cache(tmp_path)
    team = tmp_path / "team"
    (team / ".grip").mkdir(parents=True)
    monkeypatch.chdir(project)
    with patch("synapt.recall.core.Path.home", return_value=home):
        _gripspace_cache.clear()
        _persist_shared_gripspace_root(team.resolve(), "GRIPSPACE_ROOT")
    assert _recorded_root(home) is None and _recorded_root(project) is None


def _no_env_roots(monkeypatch):
    monkeypatch.delenv("GRIPSPACE_ROOT", raising=False)
    monkeypatch.delenv("SYNAPT_RECALL_ROOT", raising=False)


def test_a_read_from_under_home_does_not_resolve_home(tmp_path, monkeypatch):
    # The read side: no env var and no marker, a plain read from a folder under HOME.
    from synapt.recall.core import project_data_dir

    home, project = _home_with_gr1_cache(tmp_path)
    _no_env_roots(monkeypatch)
    monkeypatch.chdir(project)
    with patch("synapt.recall.core.Path.home", return_value=home):
        _gripspace_cache.clear()
        root = project_data_dir()
    assert home / ".synapt" not in root.parents and root != home / ".synapt" / "recall", root
    assert not (home / ".synapt").exists()


def test_a_marker_already_in_home_does_not_route_a_read(tmp_path, monkeypatch):
    # A marker already planted: $HOME/.synapt/gripspace-root names a team root; a read from under HOME
    # with no env var must not resolve that team's store.
    from synapt.recall.core import project_data_dir

    home, project = _home_with_gr1_cache(tmp_path)
    team = tmp_path / "team"
    (team / ".grip").mkdir(parents=True)
    (team / "member" / ".git").mkdir(parents=True)
    (home / ".synapt").mkdir()
    (home / ".synapt" / "gripspace-root").write_text(f"{team.resolve()}\n")
    _record_root(home, team.resolve())
    _no_env_roots(monkeypatch)
    monkeypatch.chdir(project)
    with patch("synapt.recall.core.Path.home", return_value=home):
        _gripspace_cache.clear()
        root = project_data_dir()
    assert team.resolve() not in root.resolve().parents, root


def test_a_gr2_workspace_at_home_is_still_found(tmp_path):
    home, project = _home_with_gr1_cache(tmp_path)
    (home / ".grip" / "workspace_spec.toml").write_text("")
    with patch("synapt.recall.core.Path.home", return_value=home):
        _gripspace_cache.clear()
        assert _find_gripspace_root(project) == home


def test_a_native_store_at_home_with_only_the_cache_in_grip_is_still_found(tmp_path):
    # grip.toml beside .grip makes HOME a native gr2 store, whatever its .grip holds.
    home, project = _home_with_gr1_cache(tmp_path)
    (home / "grip.toml").write_text("")
    with patch("synapt.recall.core.Path.home", return_value=home):
        _gripspace_cache.clear()
        assert _find_gripspace_root(project) == home


def test_a_dotfile_beside_the_cache_does_not_make_home_a_workspace(tmp_path):
    # macOS Finder writes .DS_Store into ~/.grip; the cache is still only the cache.
    home, project = _home_with_gr1_cache(tmp_path)
    (home / ".grip" / ".DS_Store").write_bytes(b"\0")
    with patch("synapt.recall.core.Path.home", return_value=home):
        _gripspace_cache.clear()
        assert _find_gripspace_root(project) is None


def test_a_non_dot_entry_beside_the_cache_keeps_home_a_workspace(tmp_path):
    home, project = _home_with_gr1_cache(tmp_path)
    (home / ".grip" / "notes.txt").write_text("")
    with patch("synapt.recall.core.Path.home", return_value=home):
        _gripspace_cache.clear()
        assert _find_gripspace_root(project) == home


def test_an_empty_grip_dir_at_home_is_not_a_workspace(tmp_path):
    home = tmp_path / "home" / "user"
    (home / ".grip").mkdir(parents=True)
    project = home / "project"
    project.mkdir()
    with patch("synapt.recall.core.Path.home", return_value=home):
        _gripspace_cache.clear()
        assert _find_gripspace_root(project) is None


# Away from HOME. The cache sits in the REAL home folder, and a process with HOME redirected to a
# scratch folder below it reaches that folder by walking up. ``real_home`` below stands in for it.


@pytest.fixture
def redirected_home(tmp_path, monkeypatch):
    """(real_home, project): real_home holds gr1's cache; HOME and the project are scratch folders under it."""
    real_home = tmp_path / "real_home"
    (real_home / ".grip" / "cache" / "example_com_app.git").mkdir(parents=True)
    home = real_home / "scratch" / "home"
    home.mkdir(parents=True)
    project = real_home / "scratch" / "project"
    project.mkdir()
    _no_env_roots(monkeypatch)
    monkeypatch.delenv("SYNAPT_RECALL_WORKTREE", raising=False)
    _gripspace_cache.clear()
    with patch("synapt.recall.core.Path.home", return_value=home):
        yield real_home, project
    _gripspace_cache.clear()


def test_a_redirected_home_does_not_reach_the_real_homes_store(redirected_home):
    real_home, project = redirected_home
    assert _find_gripspace_root(project) is None
    assert project_data_dir(project) == project / ".synapt" / "recall"
    assert not (real_home / ".synapt").exists()


def test_a_dotfile_beside_the_cache_away_from_home_does_not_make_a_workspace(redirected_home):
    real_home, project = redirected_home
    (real_home / ".grip" / ".DS_Store").write_bytes(b"\0")
    assert _find_gripspace_root(project) is None


@pytest.mark.parametrize("marker", [".grip/workspace_spec.toml", "grip.toml"])
def test_a_real_workspace_with_a_cache_away_from_home_is_still_found(redirected_home, marker):
    real_home, project = redirected_home
    (real_home / marker).write_text("")
    assert _find_gripspace_root(project) == real_home
    assert _worktree_name(project) == "real_home"


def test_an_empty_grip_dir_away_from_home_is_still_a_workspace(redirected_home):
    _, project = redirected_home
    (project / ".grip").mkdir()
    assert _find_gripspace_root(project) == project


def test_the_walk_passes_a_cache_and_finds_the_workspace_above_it(redirected_home):
    # The store and the journal name must agree on the workspace, not on the cache folder.
    real_home, project = redirected_home
    (real_home / ".grip" / "workspace_spec.toml").write_text("")
    (project / ".grip" / "cache" / "repos").mkdir(parents=True)
    child = project / "member"
    child.mkdir()
    assert _find_gripspace_root(child) == real_home
    assert _worktree_name(child) == "real_home"


def test_a_linked_gr1_desk_that_kept_its_own_cache_keeps_its_journal_name(redirected_home):
    # gr1 once cached inside the workspace: `.grip/cache` beside `.gitgrip`. A linked desk shares its
    # parent's store and keeps its own journal name; reading its cache as "no workspace" merges the two.
    _, project = redirected_home
    parent, desk = project / "parent", project / "desk"
    (parent / ".gitgrip").mkdir(parents=True)
    (parent / ".gitgrip" / "griptrees.json").write_text("{}")
    (parent / ".grip" / "cache" / "app.git").mkdir(parents=True)
    worktree = parent / "app" / ".git" / "worktrees" / "desk"
    worktree.mkdir(parents=True)
    (desk / ".gitgrip").mkdir(parents=True)
    (desk / ".gitgrip" / "griptree.json").write_text('{"branch": "desk"}')
    (desk / ".grip" / "cache" / "app.git").mkdir(parents=True)
    (desk / "app").mkdir()
    (desk / "app" / ".git").write_text(f"gitdir: {worktree}\n")
    (worktree / "gitdir").write_text(f"{desk / 'app' / '.git'}\n")
    assert _find_gripspace_root(desk) == parent
    assert _worktree_name(desk) == "desk"


@pytest.mark.parametrize("contents, live", [("cache", False), ("", True), ("workspace_spec.toml", True)])
def test_a_saved_marker_is_followed_only_to_a_workspace(redirected_home, monkeypatch, contents, live):
    real_home, project = redirected_home
    (project / ".grip" / "state").mkdir(parents=True)
    target = real_home / "scratch" / "target"
    (target / ".grip" / contents).mkdir(parents=True)
    _record_root(project, target.resolve())
    monkeypatch.chdir(project)
    expected = (target.resolve(), None) if live else (None, target.resolve())
    assert _read_shared_gripspace_root_marker() == expected

"""Tests for GitGrip gripspace detection in recall path resolution."""

import json
import shutil
import time
from pathlib import Path
from unittest.mock import patch

import pytest

from synapt.recall.core import (
    _find_gripspace_root,
    _gripspace_cache,
    _GRIPSPACE_CACHE_TTL,
    project_data_dir,
    project_slug,
    project_worktree_dir,
    project_transcript_dirs,
)


def _make_gripspace(tmp_path: Path) -> Path:
    """Create a minimal gripspace directory structure."""
    grip = tmp_path / "workspace"
    grip.mkdir()
    (grip / ".gitgrip").mkdir()
    # griptrees.json (plural) marks this as the gripspace root
    (grip / ".gitgrip" / "griptrees.json").write_text('{"griptrees": {}}')
    return grip


def _make_gr2_workspace(tmp_path: Path) -> Path:
    """Create the marker shared by every gr2-managed workspace."""
    workspace = tmp_path / "gr2-workspace"
    (workspace / ".grip").mkdir(parents=True)
    return workspace


def _make_git_repo(parent: Path, name: str) -> Path:
    """Create a directory that looks like a git repo."""
    repo = parent / name
    repo.mkdir()
    (repo / ".git").mkdir()
    return repo


class TestFindGripspaceRoot:
    """Tests for _find_gripspace_root()."""

    def setup_method(self):
        _gripspace_cache.clear()

    def test_finds_gripspace_at_cwd(self, tmp_path):
        grip = _make_gripspace(tmp_path)
        assert _find_gripspace_root(grip) == grip

    def test_finds_gripspace_from_child(self, tmp_path):
        grip = _make_gripspace(tmp_path)
        child = grip / "some-repo"
        child.mkdir()
        assert _find_gripspace_root(child) == grip

    def test_finds_gripspace_from_nested_child(self, tmp_path):
        grip = _make_gripspace(tmp_path)
        deep = grip / "repo" / "src" / "pkg"
        deep.mkdir(parents=True)
        assert _find_gripspace_root(deep) == grip

    def test_finds_gr2_workspace_from_spawned_unit_home(self, tmp_path):
        workspace = _make_gr2_workspace(tmp_path)
        unit_home = workspace / "units" / "u_one" / "home"
        unit_home.mkdir(parents=True)

        assert _find_gripspace_root(unit_home) == workspace

    def test_gr2_units_share_the_workspace_recall_root(self, tmp_path):
        workspace = _make_gr2_workspace(tmp_path)
        first = workspace / "units" / "u_one" / "home"
        second = workspace / "units" / "u_two" / "home"
        first.mkdir(parents=True)
        second.mkdir(parents=True)

        expected = workspace / ".synapt" / "recall"
        assert project_data_dir(first) == expected
        assert project_data_dir(second) == expected

    def test_returns_none_outside_gripspace(self, tmp_path):
        # No .gitgrip anywhere under tmp_path
        plain = tmp_path / "standalone"
        plain.mkdir()
        assert _find_gripspace_root(plain) is None

    def test_returns_none_for_standalone_git_repo(self, tmp_path):
        repo = tmp_path / "myrepo"
        repo.mkdir()
        (repo / ".git").mkdir()
        assert _find_gripspace_root(repo) is None

    def test_finds_standalone_clone_gripspace_via_manifest_marker(self, tmp_path):
        """new-agent-gripspace.sh creates a standalone clone: no
        griptree.json, no griptrees.json, no .grip -- only
        .gitgrip/spaces/main/gripspace.yml. Before this fix, such a
        gripspace was invisible to _find_gripspace_root and every
        recall/channel write fell through to $HOME. Same family as
        recall#974 and recall#936."""
        grip = tmp_path / "standalone-space"
        grip.mkdir()
        spaces_main = grip / ".gitgrip" / "spaces" / "main"
        spaces_main.mkdir(parents=True)
        (spaces_main / "gripspace.yml").write_text("version: 2\nrepos: {}\n")

        assert _find_gripspace_root(grip) == grip

    def test_finds_standalone_clone_gripspace_from_child(self, tmp_path):
        grip = tmp_path / "standalone-space"
        spaces_main = grip / ".gitgrip" / "spaces" / "main"
        spaces_main.mkdir(parents=True)
        (spaces_main / "gripspace.yml").write_text("version: 2\nrepos: {}\n")
        child = grip / "synapt"
        child.mkdir()

        assert _find_gripspace_root(child) == grip

    def test_gitgrip_dir_without_the_manifest_marker_still_returns_none(self, tmp_path):
        """A bare .gitgrip/ with none of the three markers (griptree.json,
        griptrees.json, spaces/main/gripspace.yml) must not match --
        pins the marker to the exact path, not the directory's mere
        existence."""
        repo = tmp_path / "myrepo"
        (repo / ".gitgrip").mkdir(parents=True)
        assert _find_gripspace_root(repo) is None

    def test_linked_griptree_resolves_to_parent_gripspace(self, tmp_path):
        """A linked griptree (griptree.json singular) should resolve
        to the parent gripspace via git worktree pointers."""
        # Create main gripspace
        grip = _make_gripspace(tmp_path)
        main_repo = grip / "my-repo"
        main_repo.mkdir()
        git_dir = main_repo / ".git"
        git_dir.mkdir()
        worktrees_dir = git_dir / "worktrees" / "dev"
        worktrees_dir.mkdir(parents=True)

        # Create linked griptree (sibling of gripspace, NOT a child)
        griptree = tmp_path / "dev-tree"
        griptree.mkdir()
        (griptree / ".gitgrip").mkdir()
        # griptree.json (singular) = linked griptree, NOT a gripspace root
        (griptree / ".gitgrip" / "griptree.json").write_text(
            '{"branch": "dev", "path": "' + str(griptree) + '"}'
        )
        # Sub-repo with .git file pointing to main worktree
        linked_repo = griptree / "my-repo"
        linked_repo.mkdir()
        (linked_repo / ".git").write_text(
            f"gitdir: {worktrees_dir}\n"
        )
        (worktrees_dir / "gitdir").write_text(f"{linked_repo / '.git'}\n")

        result = _find_gripspace_root(griptree)
        assert result == grip

    def test_linked_griptree_data_dir_matches_parent(self, tmp_path):
        """project_data_dir from a linked griptree should match the parent gripspace."""
        grip = _make_gripspace(tmp_path)
        main_repo = grip / "my-repo"
        main_repo.mkdir()
        git_dir = main_repo / ".git"
        git_dir.mkdir()
        worktrees_dir = git_dir / "worktrees" / "dev"
        worktrees_dir.mkdir(parents=True)

        griptree = tmp_path / "dev-tree"
        griptree.mkdir()
        (griptree / ".gitgrip").mkdir()
        (griptree / ".gitgrip" / "griptree.json").write_text(
            '{"branch": "dev", "path": "' + str(griptree) + '"}'
        )
        linked_repo = griptree / "my-repo"
        linked_repo.mkdir()
        (linked_repo / ".git").write_text(
            f"gitdir: {worktrees_dir}\n"
        )
        (worktrees_dir / "gitdir").write_text(f"{linked_repo / '.git'}\n")

        result = project_data_dir(griptree)
        assert result == grip / ".synapt" / "recall"

    def _make_member_carrying_both_markers(self, tmp_path: Path) -> tuple[Path, Path]:
        """A directory that is BOTH a gr2 workspace and a declared member.

        This combination is not hypothetical: a workspace acquires the gr2
        marker when it is managed by gr2, and keeps its membership marker
        because it is still a griptree of a larger gripspace. Every existing
        test in this class builds one marker or the other, which is why the
        suite could not see the ordering between them.
        """
        grip = _make_gripspace(tmp_path)
        main_repo = grip / "my-repo"
        main_repo.mkdir()
        git_dir = main_repo / ".git"
        git_dir.mkdir()
        worktrees_dir = git_dir / "worktrees" / "dev"
        worktrees_dir.mkdir(parents=True)

        member = tmp_path / "dev-tree"
        member.mkdir()
        (member / ".gitgrip").mkdir()
        (member / ".gitgrip" / "griptree.json").write_text(
            '{"branch": "dev", "path": "' + str(member) + '"}'
        )
        linked_repo = member / "my-repo"
        linked_repo.mkdir()
        (linked_repo / ".git").write_text(f"gitdir: {worktrees_dir}\n")
        (worktrees_dir / "gitdir").write_text(f"{linked_repo / '.git'}\n")
        # ...and it is also a gr2-managed workspace.
        (member / ".grip").mkdir()
        return grip, member

    def test_membership_beats_locality(self, tmp_path):
        """Both markers present: resolve to the whole, not to the part.

        The two markers answer different questions. ".grip" asks "am I a
        workspace containing units?"; the griptree marker asks "whose larger
        whole am I part of?". Store resolution needs the second, because a
        member's data belongs to the workspace it is a member of — resolving
        to itself strands that data where no other surface in the workspace
        looks, and reports nothing.
        """
        grip, member = self._make_member_carrying_both_markers(tmp_path)

        assert _find_gripspace_root(member) == grip

    def test_membership_beats_locality_at_the_data_dir(self, tmp_path):
        """The same claim at the level the caller actually consumes.

        Asserting the resolver alone would leave the reader-visible effect
        unproven, and the reader-visible effect is the whole point: this is
        the path a store lands on.
        """
        grip, member = self._make_member_carrying_both_markers(tmp_path)

        assert project_data_dir(member) == grip / ".synapt" / "recall"

    def test_gr2_locality_still_applies_without_a_membership_claim(self, tmp_path):
        """The control for the two above: locality is narrowed, not removed.

        A gr2 workspace with no membership marker must still resolve to
        itself. Without this, the two tests above would also pass if the
        ".grip" branch had simply been deleted.
        """
        workspace = _make_gr2_workspace(tmp_path)
        unit_home = workspace / "units" / "u_one" / "home"
        unit_home.mkdir(parents=True)

        assert _find_gripspace_root(workspace) == workspace
        assert _find_gripspace_root(unit_home) == workspace

    def _make_unresolvable_member(
        self, parent: Path, with_grip: bool, name: str = "member"
    ) -> Path:
        """A directory declaring membership whose parent cannot be resolved.

        It has sub-directories but none carries a `.git` *file*, so the
        worktree-pointer walk that resolves a griptree back to its parent
        finds nothing to follow and reports no parent.
        """
        member = parent / name
        member.mkdir()
        (member / ".gitgrip").mkdir()
        (member / ".gitgrip" / "griptree.json").write_text('{"branch": "dev"}')
        (member / "docs").mkdir()
        if with_grip:
            (member / ".grip").mkdir()
        return member

    def test_unresolvable_membership_falls_back_to_locality(self, tmp_path):
        """THE REGRESSION WITNESS — consulting membership first must not strand.

        Membership is asserted here and cannot be verified. Before the marker
        order changed, such a directory short-circuited on `.grip` and
        resolved to itself; consulting membership first would instead resolve
        it to nothing, and its sub-directories would each land on a store of
        their own. That fragments a store that previously cohered, which is
        the exact failure this function is being changed to prevent.

        So the fall-through is not a nicety: without it this change is a
        regression for this population. Pinned so no later edit can quietly
        re-break it.
        """
        member = self._make_unresolvable_member(tmp_path, with_grip=True)
        deep = member / "docs" / "deep"
        deep.mkdir(parents=True)

        assert _find_gripspace_root(member) == member
        assert _find_gripspace_root(deep) == member
        assert project_data_dir(deep) == member / ".synapt" / "recall"

    def test_unresolvable_membership_without_locality_does_not_walk_upward(
        self, tmp_path
    ):
        """The third case, pinned deliberately UNCHANGED rather than improved.

        Membership asserted, unverifiable, and no locality evidence either.
        There IS a gripspace root above it, so continuing the walk would find
        a better answer than `None` — and that is precisely why this asserts
        `None`. A real improvement here belongs to the change that can bring
        its own evidence for it. Cause 1's claim is that every directory
        either improves or is unchanged and nothing else moves; the moment it
        also improves an unrelated case, that claim stops being checkable.
        """
        grip = _make_gripspace(tmp_path)
        member = self._make_unresolvable_member(grip, with_grip=False)

        assert _find_gripspace_root(member) is None

    def test_linked_griptree_no_subrepos_returns_none(self, tmp_path):
        """A linked griptree with no sub-repos can't resolve — returns None."""
        griptree = tmp_path / "orphan-tree"
        griptree.mkdir()
        (griptree / ".gitgrip").mkdir()
        (griptree / ".gitgrip" / "griptree.json").write_text(
            '{"branch": "dev", "path": "' + str(griptree) + '"}'
        )
        # No sub-repos with .git files
        (griptree / "docs").mkdir()

        result = _find_gripspace_root(griptree)
        assert result is None

    def test_stops_at_home_directory(self, tmp_path):
        """Should not walk above $HOME."""
        # Put a .gitgrip ABOVE the fake $HOME
        fake_root = tmp_path / "root"
        fake_root.mkdir()
        (fake_root / ".gitgrip").mkdir()
        (fake_root / ".gitgrip" / "griptrees.json").write_text('{"griptrees": {}}')

        fake_home = fake_root / "home" / "user"
        fake_home.mkdir(parents=True)

        project = fake_home / "project"
        project.mkdir()

        with patch("synapt.recall.core.Path.home", return_value=fake_home):
            _gripspace_cache.clear()
            result = _find_gripspace_root(project)
        assert result is None

    def test_gripspace_at_home_is_found(self, tmp_path):
        """A gripspace AT $HOME itself should still be found."""
        fake_home = tmp_path / "home" / "user"
        fake_home.mkdir(parents=True)
        (fake_home / ".gitgrip").mkdir()
        (fake_home / ".gitgrip" / "griptrees.json").write_text('{"griptrees": {}}')

        project = fake_home / "project"
        project.mkdir()

        with patch("synapt.recall.core.Path.home", return_value=fake_home):
            _gripspace_cache.clear()
            result = _find_gripspace_root(project)
        assert result == fake_home

    def test_cache_hit(self, tmp_path):
        grip = _make_gripspace(tmp_path)
        child = grip / "repo"
        child.mkdir()

        # First call populates cache
        result1 = _find_gripspace_root(child)
        assert result1 == grip

        # Second call should use cache (even if we remove griptrees.json)
        import shutil
        shutil.rmtree(grip / ".gitgrip")
        result2 = _find_gripspace_root(child)
        assert result2 == grip  # cached result

    def test_cache_miss_returns_none(self, tmp_path):
        plain = tmp_path / "no-grip"
        plain.mkdir()

        result = _find_gripspace_root(plain)
        assert result is None
        # Verify None is cached too (stored as (value, timestamp) tuple)
        assert str(plain) in _gripspace_cache
        value, ts = _gripspace_cache[str(plain)]
        assert value is None

    def test_cache_expires_after_ttl(self, tmp_path):
        """Cache entries expire after TTL, picking up new gripspaces."""
        plain = tmp_path / "workspace"
        plain.mkdir()

        # First call: no gripspace → caches None
        result1 = _find_gripspace_root(plain)
        assert result1 is None

        # Simulate TTL expiry by backdating the cache entry
        cache_key = str(plain.resolve())
        value, _ = _gripspace_cache[cache_key]
        _gripspace_cache[cache_key] = (value, time.monotonic() - _GRIPSPACE_CACHE_TTL - 1)

        # Now add .gitgrip/ with griptrees.json and call again — should find it
        (plain / ".gitgrip").mkdir()
        (plain / ".gitgrip" / "griptrees.json").write_text('{"griptrees": {}}')
        result2 = _find_gripspace_root(plain)
        assert result2 == plain


class TestProjectDataDirGripspace:
    """Tests for gripspace resolution in project_data_dir()."""

    def setup_method(self):
        _gripspace_cache.clear()

    def test_gripspace_root_resolves_to_itself(self, tmp_path):
        grip = _make_gripspace(tmp_path)
        result = project_data_dir(grip)
        assert result == grip / ".synapt" / "recall"

    def test_sub_repo_resolves_to_gripspace_root(self, tmp_path):
        grip = _make_gripspace(tmp_path)
        repo = _make_git_repo(grip, "my-repo")
        result = project_data_dir(repo)
        assert result == grip / ".synapt" / "recall"

    def test_standalone_git_repo_unaffected(self, tmp_path):
        repo = tmp_path / "standalone"
        repo.mkdir()
        (repo / ".git").mkdir()
        result = project_data_dir(repo)
        assert result == repo / ".synapt" / "recall"

    def test_all_sub_repos_share_same_data_dir(self, tmp_path):
        grip = _make_gripspace(tmp_path)
        repo_a = _make_git_repo(grip, "repo-a")
        repo_b = _make_git_repo(grip, "repo-b")

        result_root = project_data_dir(grip)
        result_a = project_data_dir(repo_a)
        result_b = project_data_dir(repo_b)

        assert result_root == result_a == result_b


def test_worktree_bucket_is_stable_below_a_gr2_workspace(tmp_path):
    """A subdirectory must read the workspace's journal, not mint a slice.

    The ``.grip`` marker deliberately holds the data root constant.  Before
    recall#974's fix, only the bucket changed from ``workspace`` to ``server``.
    """
    workspace = _make_gr2_workspace(tmp_path)
    nested = workspace / "server"
    nested.mkdir()

    root_bucket = project_worktree_dir(workspace)
    nested_bucket = project_worktree_dir(nested)

    assert root_bucket == nested_bucket
    assert root_bucket == workspace / ".synapt" / "recall" / "worktrees" / "gr2-workspace"


def test_gr2_workspace_boundary_beats_an_enclosing_git_root(tmp_path):
    """A workspace marker owns its namespace even inside another checkout."""
    (tmp_path / ".git").mkdir()
    workspace = _make_gr2_workspace(tmp_path)
    nested = workspace / "server"
    nested.mkdir()

    assert project_worktree_dir(nested) == (
        workspace / ".synapt" / "recall" / "worktrees" / "gr2-workspace"
    )


def test_constituent_git_repo_inside_a_gr2_workspace_uses_the_workspace_bucket(tmp_path):
    """recall#974 witness: a constituent git repo (with its own .git) inside a
    gr2 (.grip) workspace must resolve to the WORKSPACE bucket, not the repo
    name, so a session standing in the repo and a session standing at the
    workspace root write to the SAME bucket.

    This is the live split-brain: a gr2 workspace ``synapt-dev`` holds a
    constituent repo ``synapt`` (recall's own clone) with a real ``.git``. From
    the workspace root the coordinate derives to ``synapt-dev``; from inside the
    constituent repo it derives to ``synapt`` (the repo basename); with
    SYNAPT_RECALL_WORKTREE set by pane bookkeeping it is a third value. The
    ``.grip`` workspace marker must win over a constituent ``.git`` so the bucket
    is one coordinate regardless of cwd. RED before the fix (the constituent repo
    mints its own ``synapt``-named bucket).

    Distinct from the gr1 contract in
    ``test_worktree_bucket_uses_the_repo_root_beneath_a_gripspace`` below, which
    stays per-repo: that gripspace has no ``.grip`` marker.
    """
    workspace = _make_gr2_workspace(tmp_path)
    repo = _make_git_repo(workspace, "synapt")  # constituent repo WITH .git
    nested = repo / "src" / "synapt"
    nested.mkdir(parents=True)

    expected = workspace / ".synapt" / "recall" / "worktrees" / "gr2-workspace"
    assert project_worktree_dir(workspace) == expected
    assert project_worktree_dir(repo) == expected  # RED on dev: mints .../synapt
    assert project_worktree_dir(nested) == expected


def test_env_coordinate_still_wins_over_gr2_workspace_derivation(tmp_path, monkeypatch):
    """Control for the recall#974 fix: SYNAPT_RECALL_WORKTREE set must STILL win
    over the .grip-workspace derivation, so this fix can never be read later as
    having changed env precedence. The fix only decides what the derivation
    yields when no explicit coordinate is given; the env override is untouched.

    (The env is consulted only when no explicit project_dir is passed — that is
    the resolver's contract — so the env half calls _worktree_name() with no dir,
    and the derivation half passes the workspace explicitly.)
    """
    from synapt.recall.core import _worktree_name

    workspace = _make_gr2_workspace(tmp_path)
    _make_git_repo(workspace, "synapt")

    # Env set, no explicit dir → env wins (unchanged by the fix).
    monkeypatch.setenv("SYNAPT_RECALL_WORKTREE", "explicit-coord")
    assert _worktree_name() == "explicit-coord"

    # Same workspace, env cleared → the fix's derivation yields the workspace.
    monkeypatch.delenv("SYNAPT_RECALL_WORKTREE", raising=False)
    assert _worktree_name(workspace) == "gr2-workspace"


def test_worktree_bucket_uses_the_repo_root_beneath_a_gripspace(tmp_path):
    """Constituent repos share the store but retain distinct stable buckets."""
    grip = _make_gripspace(tmp_path)
    repo = _make_git_repo(grip, "repo-a")
    nested = repo / "src" / "synapt"
    nested.mkdir(parents=True)

    repo_bucket = project_worktree_dir(repo)
    nested_bucket = project_worktree_dir(nested)

    assert repo_bucket == nested_bucket
    assert repo_bucket == grip / ".synapt" / "recall" / "worktrees" / "repo-a"


def test_worktree_bucket_is_stable_below_a_linked_griptree(tmp_path):
    """A linked griptree root is its own bucket even without a root .git."""
    grip = _make_gripspace(tmp_path)
    main_repo = _make_git_repo(grip, "repo-a")
    worktree_dir = main_repo / ".git" / "worktrees" / "dev"
    worktree_dir.mkdir(parents=True)

    griptree = tmp_path / "dev-tree"
    griptree.mkdir()
    (griptree / ".gitgrip").mkdir()
    (griptree / ".gitgrip" / "griptree.json").write_text("{}")
    linked_repo = griptree / "repo-a"
    linked_repo.mkdir()
    (linked_repo / ".git").write_text(f"gitdir: {worktree_dir}\n")
    (worktree_dir / "gitdir").write_text(f"{linked_repo / '.git'}\n")
    nested = griptree / "docs"
    nested.mkdir()

    root_bucket = project_worktree_dir(griptree)
    nested_bucket = project_worktree_dir(nested)

    assert root_bucket == nested_bucket
    assert root_bucket == grip / ".synapt" / "recall" / "worktrees" / "dev-tree"


def test_worktree_bucket_uses_a_linked_repo_file_as_its_root(tmp_path):
    """A linked repository's .git file is a root marker, not a directory."""
    grip = _make_gripspace(tmp_path)
    main_repo = _make_git_repo(grip, "repo-a")
    worktree_dir = main_repo / ".git" / "worktrees" / "dev"
    worktree_dir.mkdir(parents=True)

    griptree = tmp_path / "dev-tree"
    griptree.mkdir()
    (griptree / ".gitgrip").mkdir()
    (griptree / ".gitgrip" / "griptree.json").write_text("{}")
    linked_repo = griptree / "repo-a"
    linked_repo.mkdir()
    (linked_repo / ".git").write_text(f"gitdir: {worktree_dir}\n")
    (worktree_dir / "gitdir").write_text(f"{linked_repo / '.git'}\n")
    nested = linked_repo / "src" / "synapt"
    nested.mkdir(parents=True)

    root_bucket = project_worktree_dir(linked_repo)
    nested_bucket = project_worktree_dir(nested)

    assert root_bucket == nested_bucket
    assert root_bucket == grip / ".synapt" / "recall" / "worktrees" / "repo-a"


def test_gr2_linked_griptree_keeps_its_own_bucket_not_the_parents(tmp_path):
    """recall#974, the gr2-linked case (unwitnessed until now, measured live as
    `synapt` and its linked griptree `synapt-dev` both landing in the `synapt`
    bucket). A linked griptree resolves its STORE to the parent gr2 workspace by
    membership, but its per-worktree journal BUCKET must stay its own name, or two
    distinct desks that share one store collapse into one journal and each reads the
    other's entries.

    The parent is a gr2 gripspace (``.grip`` for the bucket branch AND
    ``.gitgrip/griptrees.json`` so ``_resolve_griptree_parent`` can find it). The
    linked griptree carries its own ``.grip`` and a sub-repo ``.git`` file pointing
    back at the parent's worktree, exactly like a real ``gr tree`` desk.
    """
    parent = tmp_path / "parent"
    (parent / ".grip").mkdir(parents=True)
    (parent / ".gitgrip").mkdir()
    (parent / ".gitgrip" / "griptrees.json").write_text('{"griptrees": {}}')
    main_repo = _make_git_repo(parent, "repo-a")
    worktree_dir = main_repo / ".git" / "worktrees" / "dev"
    worktree_dir.mkdir(parents=True)

    griptree = tmp_path / "dev-tree"
    (griptree / ".grip").mkdir(parents=True)
    (griptree / ".gitgrip").mkdir()
    (griptree / ".gitgrip" / "griptree.json").write_text("{}")
    linked_repo = griptree / "repo-a"
    linked_repo.mkdir()
    (linked_repo / ".git").write_text(f"gitdir: {worktree_dir}\n")
    (worktree_dir / "gitdir").write_text(f"{linked_repo / '.git'}\n")
    nested = griptree / "docs"
    nested.mkdir()

    # STORE-ROOT-UNCHANGED CONTROL: membership resolution is untouched by this fix
    # — the griptree's store still resolves to the parent gripspace.
    assert _find_gripspace_root(griptree) == parent

    parent_bucket = project_worktree_dir(parent)
    griptree_bucket = project_worktree_dir(griptree)
    nested_bucket = project_worktree_dir(nested)

    # Shared store root, distinct buckets — the whole point. Only the bucket LEAF
    # differs; the worktrees/ store root is identical (store-root-unchanged control).
    assert griptree_bucket.parent == parent_bucket.parent == (
        parent / ".synapt" / "recall" / "worktrees"
    )
    assert parent_bucket == parent / ".synapt" / "recall" / "worktrees" / "parent"
    assert griptree_bucket == parent / ".synapt" / "recall" / "worktrees" / "dev-tree"
    assert griptree_bucket != parent_bucket
    # a subdir of the griptree reads the griptree's bucket, not a slice
    assert nested_bucket == griptree_bucket


class TestProjectTranscriptDirsGripspace:
    """Tests for gripspace-aware transcript discovery."""

    def setup_method(self):
        _gripspace_cache.clear()

    def test_discovers_sub_repo_transcripts(self, tmp_path):
        grip = _make_gripspace(tmp_path)
        repo_a = _make_git_repo(grip, "repo-a")
        repo_b = _make_git_repo(grip, "repo-b")

        # Create fake Claude Code transcript dirs
        fake_home = tmp_path / "home"
        slug_a = project_slug(repo_a)
        slug_b = project_slug(repo_b)
        td_a = fake_home / ".claude" / "projects" / slug_a
        td_b = fake_home / ".claude" / "projects" / slug_b
        td_a.mkdir(parents=True)
        td_b.mkdir(parents=True)
        (td_a / "session1.jsonl").write_text("{}")
        (td_b / "session2.jsonl").write_text("{}")

        with patch("synapt.recall.core.Path.home", return_value=fake_home):
            dirs = project_transcript_dirs(grip)

        assert td_a in dirs
        assert td_b in dirs

    def test_deduplicates_cwd_and_sub_repo(self, tmp_path):
        """If CWD is a sub-repo, don't include it twice."""
        grip = _make_gripspace(tmp_path)
        repo = _make_git_repo(grip, "my-repo")

        fake_home = tmp_path / "home"
        slug = project_slug(repo)
        td = fake_home / ".claude" / "projects" / slug
        td.mkdir(parents=True)
        (td / "session.jsonl").write_text("{}")

        with patch("synapt.recall.core.Path.home", return_value=fake_home):
            dirs = project_transcript_dirs(repo)

        # Should appear exactly once
        assert dirs.count(td) == 1

    def test_skips_non_git_children(self, tmp_path):
        """Non-repo directories in gripspace are ignored."""
        grip = _make_gripspace(tmp_path)
        _make_git_repo(grip, "real-repo")
        (grip / "docs").mkdir()  # not a git repo
        (grip / "scripts").mkdir()  # not a git repo

        fake_home = tmp_path / "home"
        fake_home.mkdir(parents=True)

        with patch("synapt.recall.core.Path.home", return_value=fake_home):
            dirs = project_transcript_dirs(grip)

        # Should work without errors; only real-repo would be checked
        assert isinstance(dirs, list)

    def test_includes_gripspace_root_own_transcripts(self, tmp_path):
        """Gripspace root's own transcript dir is included via the CWD slug."""
        grip = _make_gripspace(tmp_path)
        repo = _make_git_repo(grip, "repo-a")

        fake_home = tmp_path / "home"
        # Create transcript dir for the gripspace root itself
        slug_root = project_slug(grip)
        td_root = fake_home / ".claude" / "projects" / slug_root
        td_root.mkdir(parents=True)
        (td_root / "session-root.jsonl").write_text("{}")

        # And for the sub-repo
        slug_repo = project_slug(repo)
        td_repo = fake_home / ".claude" / "projects" / slug_repo
        td_repo.mkdir(parents=True)
        (td_repo / "session-repo.jsonl").write_text("{}")

        with patch("synapt.recall.core.Path.home", return_value=fake_home):
            dirs = project_transcript_dirs(grip)

        assert td_root in dirs
        assert td_repo in dirs

    def test_discovers_linked_worktree_transcripts_from_gripspace_root(self, tmp_path):
        """Gripspace-root discovery should include linked repos under .worktrees/*."""
        grip = _make_gripspace(tmp_path)
        repo = _make_git_repo(grip, "repo-a")

        worktrees_root = grip / ".worktrees"
        worktrees_root.mkdir()
        linked = worktrees_root / "atlas-repo-a"
        linked.mkdir()
        (linked / ".git").write_text(f"gitdir: {repo / '.git' / 'worktrees' / 'atlas'}\n")

        fake_home = tmp_path / "home"
        slug_linked = project_slug(linked)
        td_linked = fake_home / ".claude" / "projects" / slug_linked
        td_linked.mkdir(parents=True)
        (td_linked / "session-linked.jsonl").write_text("{}")

        with patch("synapt.recall.core.Path.home", return_value=fake_home):
            dirs = project_transcript_dirs(grip)

        assert td_linked in dirs

    def test_discovers_declared_sibling_griptree_transcripts(self, tmp_path):
        """Gripspace-root discovery should include griptrees declared in griptrees.json."""
        grip = _make_gripspace(tmp_path)

        sibling = tmp_path / "sibling-tree"
        (sibling / ".gitgrip").mkdir(parents=True)
        (sibling / ".gitgrip" / "griptree.json").write_text("{}")
        # As gr makes it: the .git file of a repo in the tree points back at the root that names the tree.
        (sibling / "app").mkdir()
        (sibling / "app" / ".git").write_text(f"gitdir: {grip / 'app' / '.git' / 'worktrees' / 'app'}")
        (grip / ".gitgrip" / "griptrees.json").write_text(
            json.dumps({"griptrees": {"sibling-tree": {"path": str(sibling)}}})
        )

        fake_home = tmp_path / "home"
        slug_sibling = project_slug(sibling)
        td_sibling = fake_home / ".claude" / "projects" / slug_sibling
        td_sibling.mkdir(parents=True)
        (td_sibling / "session-sibling.jsonl").write_text("{}")

        with patch("synapt.recall.core.Path.home", return_value=fake_home):
            dirs = project_transcript_dirs(grip)

        assert td_sibling in dirs

    def test_standalone_repo_returns_empty_when_no_transcripts(self, tmp_path):
        """Standalone git repo outside any gripspace."""
        repo = tmp_path / "standalone"
        repo.mkdir()
        (repo / ".git").mkdir()

        fake_home = tmp_path / "home"
        fake_home.mkdir(parents=True)

        with patch("synapt.recall.core.Path.home", return_value=fake_home):
            dirs = project_transcript_dirs(repo)

        assert dirs == []


class TestGripspaceEdgeCases:
    """Edge cases for gripspace detection."""

    def setup_method(self):
        _gripspace_cache.clear()

    def test_path_outside_home_does_not_crash(self, tmp_path):
        """Paths outside $HOME don't walk to filesystem root."""
        # tmp_path is typically /tmp/... which is outside $HOME
        project = tmp_path / "outside-home"
        project.mkdir()

        # Fake $HOME that is NOT a parent of tmp_path
        fake_home = tmp_path / "fake-home"
        fake_home.mkdir()

        with patch("synapt.recall.core.Path.home", return_value=fake_home):
            result = _find_gripspace_root(project)
        # Should return None without errors — walks up to / but finds nothing
        assert result is None

    def test_iterdir_permission_error_handled(self, tmp_path):
        """OSError during iterdir() in gripspace doesn't crash discovery."""
        grip = _make_gripspace(tmp_path)

        fake_home = tmp_path / "home"
        fake_home.mkdir(parents=True)

        with patch("synapt.recall.core.Path.home", return_value=fake_home):
            # Mock iterdir to raise PermissionError
            with patch.object(type(grip), "iterdir", side_effect=PermissionError("denied")):
                dirs = project_transcript_dirs(grip)

        # Should return empty list, not crash
        assert isinstance(dirs, list)


# ---------------------------------------------------------------------------
# Explicit root override — SYNAPT_RECALL_ROOT / SYNAPT_RECALL_WORKTREE
#
# A CLI invoked from inside one workspace can be told to use another
# workspace's store. Path inference cannot discover that relationship when the
# two roots are filesystem SIBLINGS (recall#936): walking up from a caller's
# tree can never arrive at a root that does not contain it. So the override is
# EXPLICIT, and only consulted when the caller passes no project_dir.
# ---------------------------------------------------------------------------


def test_env_root_wins_over_gripspace_inference(tmp_path, monkeypatch):
    grip = _make_gripspace(tmp_path)
    repo = _make_git_repo(grip, "repo")
    shared = tmp_path / "shared-workspace"
    shared.mkdir()
    monkeypatch.chdir(repo)
    monkeypatch.setenv("SYNAPT_RECALL_ROOT", str(shared))
    assert project_data_dir(None) == shared / ".synapt" / "recall"


def test_explicit_arg_beats_env_root(tmp_path, monkeypatch):
    """A programmatic caller that names a root is more explicit than the
    environment: tests pass tmp dirs, the server passes resolved dirs, and an
    env var that hijacked those would fail far from its cause."""
    shared = tmp_path / "shared"
    shared.mkdir()
    other = tmp_path / "other"
    other.mkdir()
    monkeypatch.setenv("SYNAPT_RECALL_ROOT", str(shared))
    assert project_data_dir(other) == other / ".synapt" / "recall"


def test_env_root_that_does_not_exist_raises(tmp_path, monkeypatch):
    """A typo'd override must fail loudly, never silently mint a fresh store.

    Silently creating an empty store under a mistyped root is the worst
    failure available here: every read then reports an empty history that
    looks exactly like a real answer (the recall#936 presentation).
    """
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SYNAPT_RECALL_ROOT", str(tmp_path / "typo"))
    with pytest.raises(ValueError, match="SYNAPT_RECALL_ROOT"):
        project_data_dir(None)


def test_empty_env_root_is_ignored(tmp_path, monkeypatch):
    """`VAR=` shell artifacts mean unset, not "use the empty path".

    Run from INSIDE a gripspace, where the two behaviours differ:
    ``Path("").resolve()`` is the cwd, so in a bare tmp dir empty-as-set and
    empty-as-unset produce the same path and the test cannot fail (caught by
    reviewer mutation, 2026-08-06). Inference must win — the gripspace root,
    not the cwd.
    """
    grip = _make_gripspace(tmp_path)
    repo = _make_git_repo(grip, "repo")
    monkeypatch.chdir(repo)
    monkeypatch.setenv("SYNAPT_RECALL_ROOT", "")
    assert project_data_dir(None) == grip / ".synapt" / "recall"


def test_env_worktree_names_the_namespace(tmp_path, monkeypatch):
    """Store location and worktree identity are SEPARATE overrides.

    Redirecting only the root would file the caller's per-worktree data under
    its cwd basename inside the shared store — potentially another workspace's
    namespace. That is cross-attribution (one workspace's journal presented
    under another's name), not sharing.
    """
    shared = tmp_path / "shared"
    shared.mkdir()
    caller = tmp_path / "elsewhere" / "repo"
    caller.mkdir(parents=True)
    monkeypatch.chdir(caller)
    monkeypatch.setenv("SYNAPT_RECALL_ROOT", str(shared))
    monkeypatch.setenv("SYNAPT_RECALL_WORKTREE", "unit-b")
    assert project_worktree_dir(None) == (
        shared / ".synapt" / "recall" / "worktrees" / "unit-b"
    )


def test_env_worktree_unset_falls_back_to_cwd_basename(tmp_path, monkeypatch):
    shared = tmp_path / "shared"
    shared.mkdir()
    caller = tmp_path / "elsewhere" / "repo"
    caller.mkdir(parents=True)
    monkeypatch.chdir(caller)
    monkeypatch.setenv("SYNAPT_RECALL_ROOT", str(shared))
    assert project_worktree_dir(None) == (
        shared / ".synapt" / "recall" / "worktrees" / "repo"
    )


def test_no_override_keeps_inference_unchanged(tmp_path, monkeypatch):
    """Control: with neither variable set, resolution is the pre-seam behavior."""
    monkeypatch.chdir(tmp_path)
    assert project_data_dir(None) == tmp_path / ".synapt" / "recall"


def test_explicit_arg_beats_env_worktree(tmp_path, monkeypatch):
    """The precedence pinned for ROOT holds for WORKTREE too (reviewer
    mutation survived without this: the guard existed, unwitnessed)."""
    explicit = tmp_path / "explicit-dir"
    explicit.mkdir()
    monkeypatch.setenv("SYNAPT_RECALL_WORKTREE", "hijack")
    wt = project_worktree_dir(explicit)
    assert wt.name == "explicit-dir"


def test_env_root_with_legacy_store_migrates(tmp_path, monkeypatch):
    """An overridden root may be a PRE-RENAME workspace (reviewer finding,
    ran with a control on the inference path): the override must flow through
    the same legacy migration, or real history sits stranded in .synapse
    while resume reads an empty .synapt that looks like an empty history.
    """
    shared = tmp_path / "old-workspace"
    legacy = shared / ".synapse" / "recall"
    legacy.mkdir(parents=True)
    (legacy / "marker.txt").write_text("real history")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SYNAPT_RECALL_ROOT", str(shared))

    resolved = project_data_dir(None)
    assert resolved == shared / ".synapt" / "recall"
    assert (resolved / "marker.txt").read_text() == "real history"
    assert not (shared / ".synapse").exists()


def test_env_worktree_rejects_path_components(tmp_path, monkeypatch):
    """The namespace label is one path component, never a path. ".." would
    relocate per-worktree files to the store root."""
    shared = tmp_path / "shared"
    shared.mkdir()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SYNAPT_RECALL_ROOT", str(shared))
    for bad in ("..", ".", "a/b", "a\\b"):
        monkeypatch.setenv("SYNAPT_RECALL_WORKTREE", bad)
        with pytest.raises(ValueError, match="SYNAPT_RECALL_WORKTREE"):
            project_worktree_dir(None)


class TestGripspaceRootEnv:
    """recall honors GRIPSPACE_ROOT (exported by the workspace tool's
    find_workspace_root) so a fresh gripspace whose agent worktree is a
    filesystem SIBLING of the workspace root resolves to the SHARED store
    instead of silently minting one at cwd or $HOME. Walking up from a sibling
    can never reach the workspace, which is the live bug: a fresh session sees
    'no index', an empty shared channel, and no journal entries.

    Ordering: explicit SYNAPT_RECALL_ROOT > GRIPSPACE_ROOT > walk-up > $HOME
    NAMED ERROR. Both env roots are consulted only in the None-branch ('resolve
    like every recall verb'); an explicitly-passed project_dir suppresses them,
    preserving the deliberate export/import --path contract (cli.py:1583).
    """

    def setup_method(self):
        _gripspace_cache.clear()

    def test_gripspace_root_env_resolves_the_shared_store(self, tmp_path, monkeypatch):
        grip = _make_gr2_workspace(tmp_path)  # the workspace root, has .grip
        sibling = tmp_path / "agent-worktree"  # sibling of grip, NOT inside it
        sibling.mkdir()
        monkeypatch.chdir(sibling)
        monkeypatch.delenv("SYNAPT_RECALL_ROOT", raising=False)
        monkeypatch.setenv("GRIPSPACE_ROOT", str(grip))
        assert project_data_dir() == grip / ".synapt" / "recall"

    def test_walk_up_alone_cannot_reach_a_sibling_workspace(self, tmp_path, monkeypatch):
        # The bug, pinned: with no GRIPSPACE_ROOT, a sibling worktree does NOT
        # resolve to the workspace (walk-up misses it).
        grip = _make_gr2_workspace(tmp_path)
        sibling = tmp_path / "agent-worktree"
        sibling.mkdir()
        monkeypatch.chdir(sibling)
        monkeypatch.delenv("SYNAPT_RECALL_ROOT", raising=False)
        monkeypatch.delenv("GRIPSPACE_ROOT", raising=False)
        assert project_data_dir() != grip / ".synapt" / "recall"

    def test_explicit_recall_root_beats_gripspace_root(self, tmp_path, monkeypatch):
        grip = _make_gr2_workspace(tmp_path)
        store = tmp_path / "explicit-store"
        store.mkdir()
        monkeypatch.setenv("SYNAPT_RECALL_ROOT", str(store))
        monkeypatch.setenv("GRIPSPACE_ROOT", str(grip))
        assert project_data_dir() == store / ".synapt" / "recall"

    def test_refuses_nonexistent_gripspace_root(self, tmp_path, monkeypatch):
        monkeypatch.delenv("SYNAPT_RECALL_ROOT", raising=False)
        monkeypatch.setenv("GRIPSPACE_ROOT", str(tmp_path / "does-not-exist"))
        with pytest.raises(ValueError, match="GRIPSPACE_ROOT"):
            project_data_dir()

    def test_home_is_never_a_store_root(self, tmp_path, monkeypatch):
        # No env roots and inference lands on $HOME -> NAMED ERROR, never a mint.
        fake_home = tmp_path / "home"
        fake_home.mkdir()
        monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))
        monkeypatch.chdir(fake_home)
        monkeypatch.delenv("SYNAPT_RECALL_ROOT", raising=False)
        monkeypatch.delenv("GRIPSPACE_ROOT", raising=False)
        with pytest.raises(ValueError, match="(?i)home"):
            project_data_dir()

    def test_explicit_project_dir_suppresses_gripspace_root(self, tmp_path, monkeypatch):
        # The deliberate export/import --path contract: an explicitly-passed
        # project_dir suppresses the env override (cli.py:1583).
        grip = _make_gr2_workspace(tmp_path)
        deliberate = tmp_path / "deliberate-target"
        deliberate.mkdir()
        monkeypatch.setenv("GRIPSPACE_ROOT", str(grip))
        monkeypatch.delenv("SYNAPT_RECALL_ROOT", raising=False)
        assert project_data_dir(deliberate) == deliberate / ".synapt" / "recall"


def _make_named_gripspace(tmp_path: Path, name: str) -> Path:
    """A second, independently self-resolvable gripspace (its own real
    .gitgrip/griptrees.json), distinct from _make_gripspace's default -- for
    tests that need TWO real gripspaces (the agent's own worktree and the
    shared canonical root) rather than one gripspace plus an unmarked dir.

    POPULATED by default (one registered child repo) -- a real gr-spawned
    agent worktree always has at least one member repo, and
    _persist_shared_gripspace_root refuses to persist a marker into a
    gripspace that isn't (recall#1124). Tests that specifically need the
    UNPOPULATED, hand-built-scratch-dir shape use _make_gripspace instead,
    which deliberately has no child repo.
    """
    grip = tmp_path / name
    (grip / ".gitgrip").mkdir(parents=True)
    (grip / ".gitgrip" / "griptrees.json").write_text('{"griptrees": {}}')
    _make_git_repo(grip, "repo")
    return grip


class TestGripspaceRootMarkerPersistence:
    """recall#936, narrowed: GRIPSPACE_ROOT binds an env-carrying process (the
    MCP server, always gr-spawned) to a shared coordinate, but a bare CLI
    invocation from a shell that never inherited that env var self-resolves
    to its OWN worktree's gripspace instead -- correct in isolation, but a
    real divergence when the two are different real, independently
    self-resolvable gripspaces (not the unreachable-sibling shape
    TestGripspaceRootEnv covers, where walk-up cannot even reach the target).

    Fix direction: an env-bound call PERSISTS the resolved shared root to a
    line for the CALLER's own self-resolved gripspace in the person's file
    (~/.synapt/allowed.json); a later env-less call in the same gripspace
    reads that marker and converges on the same coordinate -- "computed once
    and shared" rather than "bound explicitly at launch" (GRIPSPACE_ROOT
    itself already covers the latter).
    """

    def setup_method(self):
        _gripspace_cache.clear()

    def test_env_bound_call_persists_a_marker_in_the_callers_own_gripspace(
        self, tmp_path, monkeypatch
    ):
        agent_ws = _make_named_gripspace(tmp_path, "agent-worktree")
        shared_ws = _make_named_gripspace(tmp_path, "shared-canonical")
        monkeypatch.chdir(agent_ws)
        monkeypatch.delenv("SYNAPT_RECALL_ROOT", raising=False)
        monkeypatch.setenv("GRIPSPACE_ROOT", str(shared_ws))
        assert project_data_dir() == shared_ws / ".synapt" / "recall"
        assert _recorded_root(agent_ws) == shared_ws
        assert not (agent_ws / ".synapt").exists(), "a project's own folder keeps no word on whose store is used"

    def test_bare_cli_with_no_env_converges_via_the_persisted_marker(
        self, tmp_path, monkeypatch
    ):
        agent_ws = _make_named_gripspace(tmp_path, "agent-worktree")
        shared_ws = _make_named_gripspace(tmp_path, "shared-canonical")
        monkeypatch.chdir(agent_ws)
        monkeypatch.delenv("SYNAPT_RECALL_ROOT", raising=False)
        # Earlier call, as the MCP server would make it: env-bound, persists
        # the marker as a side effect.
        monkeypatch.setenv("GRIPSPACE_ROOT", str(shared_ws))
        project_data_dir()
        _gripspace_cache.clear()
        # Later call, as a bare `synapt` CLI invocation would make it: same
        # cwd, same gripspace, but NO env var in this shell.
        monkeypatch.delenv("GRIPSPACE_ROOT", raising=False)
        assert project_data_dir() == shared_ws / ".synapt" / "recall"

    def test_no_marker_and_no_env_falls_back_to_self_resolution_unchanged(
        self, tmp_path, monkeypatch
    ):
        agent_ws = _make_named_gripspace(tmp_path, "agent-worktree")
        monkeypatch.chdir(agent_ws)
        monkeypatch.delenv("SYNAPT_RECALL_ROOT", raising=False)
        monkeypatch.delenv("GRIPSPACE_ROOT", raising=False)
        # No env-bound call has ever run here, so no marker exists -- must
        # behave exactly as before the fix: self-resolve to the agent's own
        # gripspace, and never invent a marker file out of nothing.
        assert project_data_dir() == agent_ws / ".synapt" / "recall"
        assert _recorded_root(agent_ws) is None

    def test_marker_pointing_at_a_no_longer_gripspace_is_ignored_not_followed(
        self, tmp_path, monkeypatch
    ):
        """A moved coordinator tree or a deleted gripspace must not redirect
        a worktree forever. The marker is a CACHED coordinate, not a live
        pointer -- if its recorded target no longer carries its own
        gripspace marker (.gitgrip/.grip), it is stale and must be ignored,
        falling through to self-resolution exactly as if no marker existed.
        """
        agent_ws = _make_named_gripspace(tmp_path, "agent-worktree")
        shared_ws = _make_named_gripspace(tmp_path, "shared-canonical")
        monkeypatch.chdir(agent_ws)
        monkeypatch.delenv("SYNAPT_RECALL_ROOT", raising=False)
        monkeypatch.setenv("GRIPSPACE_ROOT", str(shared_ws))
        project_data_dir()  # persists the marker pointing at shared_ws
        _gripspace_cache.clear()

        # The coordinator tree is gone: its gripspace marker is removed
        # (the directory itself may or may not still exist -- either way it
        # is no longer a gripspace).
        shutil.rmtree(shared_ws / ".gitgrip")

        monkeypatch.delenv("GRIPSPACE_ROOT", raising=False)
        assert project_data_dir() == agent_ws / ".synapt" / "recall"

    def test_marker_pointing_at_a_deleted_directory_is_ignored_not_followed(
        self, tmp_path, monkeypatch
    ):
        agent_ws = _make_named_gripspace(tmp_path, "agent-worktree")
        shared_ws = _make_named_gripspace(tmp_path, "shared-canonical")
        monkeypatch.chdir(agent_ws)
        monkeypatch.delenv("SYNAPT_RECALL_ROOT", raising=False)
        monkeypatch.setenv("GRIPSPACE_ROOT", str(shared_ws))
        project_data_dir()
        _gripspace_cache.clear()

        shutil.rmtree(shared_ws)

        monkeypatch.delenv("GRIPSPACE_ROOT", raising=False)
        assert project_data_dir() == agent_ws / ".synapt" / "recall"

    def test_valid_marker_still_used_when_target_still_a_real_gripspace(
        self, tmp_path, monkeypatch
    ):
        """Control for the two staleness tests above: an unmutated marker
        must still be followed. Without this, a mutation that always
        ignores the marker would pass the staleness tests trivially."""
        agent_ws = _make_named_gripspace(tmp_path, "agent-worktree")
        shared_ws = _make_named_gripspace(tmp_path, "shared-canonical")
        monkeypatch.chdir(agent_ws)
        monkeypatch.delenv("SYNAPT_RECALL_ROOT", raising=False)
        monkeypatch.setenv("GRIPSPACE_ROOT", str(shared_ws))
        project_data_dir()
        _gripspace_cache.clear()

        monkeypatch.delenv("GRIPSPACE_ROOT", raising=False)
        assert project_data_dir() == shared_ws / ".synapt" / "recall"

    def test_unpopulated_scratch_gripspace_refuses_to_persist_the_marker(
        self, tmp_path, monkeypatch, capsys
    ):
        """recall#1124 negative witness, reproducing the 2026-09-05 incident
        shape exactly: a hand-built scratch dir (real .gitgrip marker, but
        NO registered repo -- never gr-spawned, never gr repo add'd) with
        GRIPSPACE_ROOT still live in the shell from an earlier, unrelated
        session, then a bare `synapt build` run from that scratch dir.

        The env-bound call itself still resolves to the real (populated)
        shared root for THIS process -- that resolution is correct and is
        the resolver's own contract (#1123 covers whether the BUILD should
        have run there at all). What must NOT happen is the scratch dir's
        marker getting poisoned with the real root, because that poisoning
        is what made a LATER, entirely env-less call also silently reach
        the real store.
        """
        scratch = _make_gripspace(tmp_path)  # unpopulated: no child repo
        shared_ws = _make_named_gripspace(tmp_path, "shared-canonical")
        before = sorted(str(p.relative_to(shared_ws)) for p in shared_ws.rglob("*"))

        monkeypatch.chdir(scratch)
        monkeypatch.delenv("SYNAPT_RECALL_ROOT", raising=False)
        monkeypatch.setenv("GRIPSPACE_ROOT", str(shared_ws))
        assert project_data_dir() == shared_ws / ".synapt" / "recall"
        _gripspace_cache.clear()

        assert _recorded_root(scratch) is None

        err = capsys.readouterr().err
        assert str(scratch) in err
        assert str(shared_ws) in err
        assert "GRIPSPACE_ROOT" in err

        after = sorted(str(p.relative_to(shared_ws)) for p in shared_ws.rglob("*"))
        assert after == before  # the real store's own tree got no side effect

        # The incident's actual failure mode: a LATER, env-less call from
        # the same scratch dir must resolve to the scratch dir's OWN store,
        # never silently converge on the real one via a marker that was
        # correctly never written.
        monkeypatch.delenv("GRIPSPACE_ROOT", raising=False)
        assert project_data_dir() == scratch / ".synapt" / "recall"

    def test_populated_agent_worktree_control_for_the_refusal(
        self, tmp_path, monkeypatch, capsys
    ):
        """Control for the refusal above: a populated gripspace (the normal
        _make_named_gripspace shape) persists exactly as before, with no
        refusal message on stderr. Without this, a mutation that refuses
        EVERY persist unconditionally would pass the negative witness
        trivially."""
        agent_ws = _make_named_gripspace(tmp_path, "agent-worktree")
        shared_ws = _make_named_gripspace(tmp_path, "shared-canonical")
        monkeypatch.chdir(agent_ws)
        monkeypatch.delenv("SYNAPT_RECALL_ROOT", raising=False)
        monkeypatch.setenv("GRIPSPACE_ROOT", str(shared_ws))
        assert project_data_dir() == shared_ws / ".synapt" / "recall"
        assert _recorded_root(agent_ws) == shared_ws
        assert not (agent_ws / ".synapt").exists(), "a project's own folder keeps no word on whose store is used"
        assert capsys.readouterr().err == ""

    @pytest.mark.parametrize(
        "signal,expect_registered",
        [
            ("declared_griptrees_only", True),
            ("worktrees_only", True),
            ("empty", False),
        ],
    )
    def test_each_registered_repo_signal_is_independently_sufficient(
        self, tmp_path, monkeypatch, signal, expect_registered
    ):
        """R2 survivor on v1 (Stromus, m_8b405299): every test in this file
        registers a repo the SAME way -- _make_named_gripspace's direct
        child .git dir -- so the declared-griptrees.json branch of
        _gripspace_has_registered_repo was never exercised by anything;
        deleting that branch left the whole 79-test file green. Exercise
        each of the three signals _gripspace_has_registered_repo reads
        (declared griptrees.json entries, a direct child .git repo --
        covered elsewhere, and .worktrees/*) in ISOLATION, so a mutation
        that drops any single one of them is caught by exactly this test.
        """
        self_root = tmp_path / "self-root"
        (self_root / ".gitgrip").mkdir(parents=True)
        if signal == "declared_griptrees_only":
            (self_root / ".gitgrip" / "griptrees.json").write_text(
                json.dumps({"griptrees": {"some-repo": {"path": "/anywhere"}}})
            )
        elif signal == "worktrees_only":
            (self_root / ".gitgrip" / "griptrees.json").write_text('{"griptrees": {}}')
            (self_root / ".worktrees").mkdir()
            _make_git_repo(self_root / ".worktrees", "wt1")
        else:
            (self_root / ".gitgrip" / "griptrees.json").write_text('{"griptrees": {}}')

        shared_ws = _make_named_gripspace(tmp_path, "shared-canonical")
        monkeypatch.chdir(self_root)
        monkeypatch.delenv("SYNAPT_RECALL_ROOT", raising=False)
        monkeypatch.setenv("GRIPSPACE_ROOT", str(shared_ws))
        assert project_data_dir() == shared_ws / ".synapt" / "recall"
        assert (_recorded_root(self_root) is not None) == expect_registered


class TestGripspaceRootSourceDisclosure:
    """One word naming which of env:GRIPSPACE_ROOT / env:SYNAPT_RECALL_ROOT /
    marker:<path> / walk-up chose the coordinate -- so a reader of the
    existing store-disclosure lines can see that a marker (rather than a
    live env var) picked the root, per the same visibility discipline as
    the orphaned-store line and the provenance line.
    """

    def setup_method(self):
        _gripspace_cache.clear()

    def test_source_is_gripspace_root_env_when_set(self, tmp_path, monkeypatch):
        from synapt.recall.core import describe_root_source

        shared_ws = _make_named_gripspace(tmp_path, "shared")
        monkeypatch.chdir(shared_ws)
        monkeypatch.delenv("SYNAPT_RECALL_ROOT", raising=False)
        monkeypatch.setenv("GRIPSPACE_ROOT", str(shared_ws))
        assert describe_root_source() == "env:GRIPSPACE_ROOT"

    def test_source_is_synapt_recall_root_env_when_set(self, tmp_path, monkeypatch):
        from synapt.recall.core import describe_root_source

        store = tmp_path / "store"
        store.mkdir()
        monkeypatch.setenv("SYNAPT_RECALL_ROOT", str(store))
        assert describe_root_source() == "env:SYNAPT_RECALL_ROOT"

    def test_source_is_marker_path_when_converging_via_a_persisted_marker(
        self, tmp_path, monkeypatch
    ):
        from synapt.recall.core import describe_root_source

        agent_ws = _make_named_gripspace(tmp_path, "agent-worktree")
        shared_ws = _make_named_gripspace(tmp_path, "shared-canonical")
        monkeypatch.chdir(agent_ws)
        monkeypatch.delenv("SYNAPT_RECALL_ROOT", raising=False)
        monkeypatch.setenv("GRIPSPACE_ROOT", str(shared_ws))
        project_data_dir()
        _gripspace_cache.clear()

        monkeypatch.delenv("GRIPSPACE_ROOT", raising=False)
        assert describe_root_source() == f"marker:{shared_ws}"

    def test_source_is_walk_up_with_no_env_and_no_marker(self, tmp_path, monkeypatch):
        from synapt.recall.core import describe_root_source

        agent_ws = _make_named_gripspace(tmp_path, "agent-worktree")
        monkeypatch.chdir(agent_ws)
        monkeypatch.delenv("SYNAPT_RECALL_ROOT", raising=False)
        monkeypatch.delenv("GRIPSPACE_ROOT", raising=False)
        assert describe_root_source() == "walk-up"

    def test_source_names_the_ignored_stale_marker(self, tmp_path, monkeypatch):
        """A stale marker is not silently indistinguishable from no marker
        at all -- the source string names what was ignored and why."""
        from synapt.recall.core import describe_root_source

        agent_ws = _make_named_gripspace(tmp_path, "agent-worktree")
        shared_ws = _make_named_gripspace(tmp_path, "shared-canonical")
        monkeypatch.chdir(agent_ws)
        monkeypatch.delenv("SYNAPT_RECALL_ROOT", raising=False)
        monkeypatch.setenv("GRIPSPACE_ROOT", str(shared_ws))
        project_data_dir()
        _gripspace_cache.clear()
        shutil.rmtree(shared_ws / ".gitgrip")

        monkeypatch.delenv("GRIPSPACE_ROOT", raising=False)
        source = describe_root_source()
        assert source.startswith("walk-up")
        assert str(shared_ws) in source
        assert "stale" in source.lower()


class TestNearestExistingStoreRoot:
    """A store deliberately initialized at a root NESTED under an agent
    desk is not itself a git worktree or a gripspace boundary, so the
    git/gripspace walk-up used to skip straight past it to the ENCLOSING
    desk's root -- a root nested under a desk is never isolated. These
    tests exercise the ambient (no env override, no
    explicit project_dir) resolution path only; the env-override case is
    covered by test_env_root_wins_over_gripspace_inference et al. above and
    unaffected by this change (env override still runs before this check
    even applies)."""

    def test_nested_store_wins_over_enclosing_gripspace(self, tmp_path, monkeypatch):
        fake_home = tmp_path / "home"
        fake_home.mkdir()
        desk = _make_gr2_workspace(fake_home)
        nested = desk / "nested-store"
        nested_recall = nested / ".synapt" / "recall"
        nested_recall.mkdir(parents=True)
        (nested_recall / "knowledge.jsonl").write_text("")
        monkeypatch.chdir(nested)
        monkeypatch.delenv("SYNAPT_RECALL_ROOT", raising=False)
        monkeypatch.delenv("GRIPSPACE_ROOT", raising=False)
        with patch("synapt.recall.core.Path.home", return_value=fake_home):
            assert project_data_dir(None) == nested / ".synapt" / "recall"

    def test_control_no_nested_store_still_walks_up_to_gripspace(self, tmp_path, monkeypatch):
        """Unaffected case: no store nested below cwd, the enclosing
        gripspace still wins exactly as before this change."""
        fake_home = tmp_path / "home"
        fake_home.mkdir()
        desk = _make_gr2_workspace(fake_home)
        sub = desk / "plain-subdir"
        sub.mkdir()
        monkeypatch.chdir(sub)
        monkeypatch.delenv("SYNAPT_RECALL_ROOT", raising=False)
        monkeypatch.delenv("GRIPSPACE_ROOT", raising=False)
        with patch("synapt.recall.core.Path.home", return_value=fake_home):
            assert project_data_dir(None) == desk / ".synapt" / "recall"

    def test_nearest_existing_store_root_helper_returns_none_when_absent(self, tmp_path):
        from synapt.recall.core import _nearest_existing_store_root

        fake_home = tmp_path / "home"
        bare = fake_home / "bare"
        bare.mkdir(parents=True)
        with patch("synapt.recall.core.Path.home", return_value=fake_home):
            assert _nearest_existing_store_root(bare) is None

    def test_debris_directory_is_not_mistaken_for_an_initialized_store(
        self, tmp_path
    ):
        """The discriminating pair: a bare .synapt/recall directory holding
        only a side-file from an unrelated tool must NOT be treated as an
        initialized store, while the same shape with real store content
        one level further out IS. Measured (Stromus, 2026-09-05): gr spawn
        writes .synapt/recall/spawn_state.json as a side-file under the
        clone it runs from, leaving a directory that exists but was never
        actually used as a recall store; is_dir() alone mistook it for one
        and routed resolution away from the real store to reach it."""
        from synapt.recall.core import _nearest_existing_store_root

        fake_home = tmp_path / "home"
        real_store_root = fake_home / "real-store-root"
        real_recall = real_store_root / ".synapt" / "recall"
        real_recall.mkdir(parents=True)
        (real_recall / "knowledge.jsonl").write_text("")

        debris_root = real_store_root / "debris-clone"
        debris_recall = debris_root / ".synapt" / "recall"
        debris_recall.mkdir(parents=True)
        (debris_recall / "spawn_state.json").write_text("{}")

        deepest = debris_root / "deepest"
        deepest.mkdir()
        with patch("synapt.recall.core.Path.home", return_value=fake_home):
            # The debris directory is skipped entirely -- resolution finds
            # the real store one level further out, not the nearer debris.
            assert _nearest_existing_store_root(deepest) == real_store_root
            # And the debris directory alone, with nothing further out,
            # correctly finds nothing.
            assert _nearest_existing_store_root(debris_root, stop_at=debris_root) is None

    def test_nearest_existing_store_root_stops_at_the_first_one_found(self, tmp_path):
        """Two nested stores: the walk must stop at the NEARER one, never
        continue past it to an ancestor's."""
        from synapt.recall.core import _nearest_existing_store_root

        fake_home = tmp_path / "home"
        outer = fake_home / "outer"
        (outer / ".synapt" / "recall").mkdir(parents=True)
        (outer / ".synapt" / "recall" / "knowledge.jsonl").write_text("")
        inner = outer / "inner"
        (inner / ".synapt" / "recall").mkdir(parents=True)
        (inner / ".synapt" / "recall" / "knowledge.jsonl").write_text("")
        deepest = inner / "deepest"
        deepest.mkdir()
        with patch("synapt.recall.core.Path.home", return_value=fake_home):
            assert _nearest_existing_store_root(deepest) == inner
            assert _nearest_existing_store_root(inner) == inner
            assert _nearest_existing_store_root(outer) == outer

    def test_explicit_project_dir_bypasses_the_nested_store_check(self, tmp_path, monkeypatch):
        """An explicitly-passed project_dir is a deliberate root (matching
        the env-override suppression rule) -- it must not be redirected by
        a nested store the caller did not ask about."""
        fake_home = tmp_path / "home"
        fake_home.mkdir()
        desk = _make_gr2_workspace(fake_home)
        nested = desk / "nested-store"
        nested_recall = nested / ".synapt" / "recall"
        nested_recall.mkdir(parents=True)
        (nested_recall / "knowledge.jsonl").write_text("")
        other = tmp_path / "other-explicit-root"
        other.mkdir()
        monkeypatch.chdir(nested)
        assert project_data_dir(other) == other / ".synapt" / "recall"


class TestIsInitializedStoreEvidenceBranches:
    """_is_initialized_store() claims THREE independent OR-branches of
    evidence: knowledge.jsonl, an index database (recall.db or index.db),
    or a per-worktree journal (worktrees/*/journal.jsonl). Only the
    knowledge.jsonl branch was exercised above (indirectly, through
    _nearest_existing_store_root). Found in R1 review (Sentinel,
    2026-09-05): disabling ONLY the index-db branch left the full suite
    green -- neither the index-db nor the worktree-journal branch had a
    test that would fail if either were silently dropped in a future
    refactor. These call _is_initialized_store() directly, one witness
    per branch, so each branch has its own failure mode."""

    def test_index_database_alone_is_an_initialized_store(self, tmp_path):
        """recall_build writes index/recall.db (or the sharded index.db)
        without ever writing knowledge.jsonl for a build-only store -- that
        alone must be sufficient evidence."""
        from synapt.recall.core import _is_initialized_store

        recall_db_dir = tmp_path / "build-only-recall-db" / ".synapt" / "recall"
        (recall_db_dir / "index").mkdir(parents=True)
        (recall_db_dir / "index" / "recall.db").write_text("")
        assert _is_initialized_store(recall_db_dir) is True

        index_db_dir = tmp_path / "build-only-index-db" / ".synapt" / "recall"
        (index_db_dir / "index").mkdir(parents=True)
        (index_db_dir / "index" / "index.db").write_text("")
        assert _is_initialized_store(index_db_dir) is True

        # Negative control: an index/ directory that holds neither db file
        # must not itself count as evidence.
        empty_index_dir = tmp_path / "empty-index-dir" / ".synapt" / "recall"
        (empty_index_dir / "index").mkdir(parents=True)
        assert _is_initialized_store(empty_index_dir) is False

    def test_per_worktree_journal_alone_is_an_initialized_store(self, tmp_path):
        """recall_journal's first write lands at worktrees/<name>/journal.jsonl
        without ever touching knowledge.jsonl or the index -- that alone
        must be sufficient evidence."""
        from synapt.recall.core import _is_initialized_store

        journal_dir = tmp_path / "journal-only" / ".synapt" / "recall"
        (journal_dir / "worktrees" / "main").mkdir(parents=True)
        (journal_dir / "worktrees" / "main" / "journal.jsonl").write_text("")
        assert _is_initialized_store(journal_dir) is True

        # Negative control: a worktrees/ directory that exists but holds no
        # journal.jsonl anywhere under it (e.g. only a side-file from other
        # tooling) must not count as evidence.
        no_journal_dir = tmp_path / "worktrees-no-journal" / ".synapt" / "recall"
        (no_journal_dir / "worktrees" / "main").mkdir(parents=True)
        (no_journal_dir / "worktrees" / "main" / "spawn_state.json").write_text("{}")
        assert _is_initialized_store(no_journal_dir) is False


class TestRecallSaveHonorsGripspaceRootOverCwd:
    """Direct call-site witness for recall_save, not just project_data_dir in
    isolation. A mutation test (Stromus, 2026-09-05) reverting recall_save's
    ``project = None`` back to ``project = Path.cwd().resolve()`` left 108
    tests passing -- the core bug report (a save from a desk whose cwd holds
    its own store landed there instead of at an explicitly-pinned
    GRIPSPACE_ROOT) was verified only by hand, never by an automated
    regression test bound to recall_save itself. This closes that gap."""

    def test_recall_save_lands_in_gripspace_root_not_cwd_store(
        self, tmp_path, monkeypatch
    ):
        from synapt.recall import server as server_mod

        gripspace_root = tmp_path / "gripspace-root"
        gripspace_root.mkdir()

        desk = tmp_path / "desk"
        desk_recall = desk / ".synapt" / "recall"
        desk_recall.mkdir(parents=True)
        (desk_recall / "knowledge.jsonl").write_text("")

        monkeypatch.chdir(desk)
        monkeypatch.setenv("GRIPSPACE_ROOT", str(gripspace_root))
        monkeypatch.delenv("SYNAPT_RECALL_ROOT", raising=False)

        with patch.object(server_mod, "get_embedding_provider", return_value=None):
            result = server_mod.recall_save(
                content="gripspace-root call-site witness", category="workflow"
            )

        assert "saved" in result.lower(), result
        gripspace_knowledge = gripspace_root / ".synapt" / "recall" / "knowledge.jsonl"
        desk_knowledge = desk_recall / "knowledge.jsonl"
        assert gripspace_knowledge.exists()
        assert "gripspace-root call-site witness" in gripspace_knowledge.read_text()
        # The desk's own store must be untouched -- still the empty file
        # this test created it with, not a second copy of the save.
        assert desk_knowledge.read_text() == ""


# ---------------------------------------------------------------------------
# Inverted gripspace-root marker: a gripspace ROOT must never record a
# shared-root marker pointing at one of its OWN linked griptrees. Following
# that redirect collapses the parent's presence, cursors and per-desk buckets
# onto a child desk (the "one directory, two identities" store collision). A
# hand probe run from the parent desk with GRIPSPACE_ROOT naming a linked child
# planted exactly such a marker; the parent then resolved onto the child store.
# ---------------------------------------------------------------------------

from synapt import allowed as choices  # noqa: E402
from synapt.allowed import allow, allowed  # noqa: E402
from synapt.recall.core import (  # noqa: E402
    _persist_shared_gripspace_root,
    _read_shared_gripspace_root_marker,
    _resolve_root_and_source,
    _marker_target_is_own_child,
    _record_root,
    _recorded_root,
    unfollowed_root_file,
    _INVERTED_MARKER_WARNED,
    _REBIND_REFUSAL_WARNED,
)


def _make_populated_gripspace(tmp_path: Path, name: str = "workspace") -> Path:
    """A gripspace root with a registered member repo (so it counts as
    POPULATED for the marker-persistence guard)."""
    grip = tmp_path / name
    (grip / ".gitgrip").mkdir(parents=True)
    (grip / ".gitgrip" / "griptrees.json").write_text('{"griptrees": {}}')
    member = grip / "member-repo"
    (member / ".git").mkdir(parents=True)  # a registered member => populated
    return grip


def _make_linked_griptree_of(tmp_path: Path, grip: Path, name: str = "dev-tree") -> Path:
    """A linked griptree (griptree.json singular) whose sub-repo git worktree
    pointer resolves its parent back to *grip*. Sibling on disk, exactly like
    a real linked griptree beside its gripspace."""
    worktrees_dir = grip / "member-repo" / ".git" / "worktrees" / "dev"
    worktrees_dir.mkdir(parents=True, exist_ok=True)
    griptree = tmp_path / name
    (griptree / ".gitgrip").mkdir(parents=True)
    (griptree / ".gitgrip" / "griptree.json").write_text(
        '{"branch": "dev", "path": "' + str(griptree) + '"}'
    )
    linked_repo = griptree / "member-repo"
    linked_repo.mkdir()
    (linked_repo / ".git").write_text(f"gitdir: {worktrees_dir}\n")
    (worktrees_dir / "gitdir").write_text(f"{linked_repo / '.git'}\n")
    return griptree


class TestInvertedGripspaceRootMarker:
    def setup_method(self):
        _gripspace_cache.clear()
        _INVERTED_MARKER_WARNED.clear()

    def teardown_method(self):
        _gripspace_cache.clear()
        _INVERTED_MARKER_WARNED.clear()

    def _clear_env(self, monkeypatch):
        monkeypatch.delenv("SYNAPT_RECALL_ROOT", raising=False)
        monkeypatch.delenv("GRIPSPACE_ROOT", raising=False)

    # WITNESS 1 (write): a parent gripspace does NOT plant a marker pointing at
    # its own linked child.
    def test_write_refuses_a_parent_to_own_child_marker(self, tmp_path, monkeypatch, capsys):
        grip = _make_populated_gripspace(tmp_path)
        griptree = _make_linked_griptree_of(tmp_path, grip)
        # precondition: the child truly resolves its parent back to grip
        assert _marker_target_is_own_child(grip, griptree) is True
        self._clear_env(monkeypatch)
        monkeypatch.chdir(grip)
        _gripspace_cache.clear()
        _persist_shared_gripspace_root(griptree.resolve(), "GRIPSPACE_ROOT")
        assert _recorded_root(grip) is None, (
            "parent gripspace planted an inverted marker to its own child"
        )
        assert "own linked griptrees" in capsys.readouterr().err

    # WITNESS 2 (read): an inverted marker already on disk is treated as stale;
    # the resolver walks up (which resolves the parent to ITSELF).
    def test_read_ignores_an_inverted_marker_and_walks_up(self, tmp_path, monkeypatch, capsys):
        grip = _make_populated_gripspace(tmp_path)
        griptree = _make_linked_griptree_of(tmp_path, grip)
        _record_root(grip, griptree.resolve())  # the inverted marker
        self._clear_env(monkeypatch)
        monkeypatch.chdir(grip)
        _gripspace_cache.clear()
        resolved, stale = _read_shared_gripspace_root_marker()
        assert resolved is None
        assert stale == griptree.resolve()
        _gripspace_cache.clear()
        root, source = _resolve_root_and_source()
        assert root is None
        assert source.startswith("walk-up")
        assert "inverted gripspace-root marker" in capsys.readouterr().err

    # WITNESS 3 (regression): the DESIGNED child->parent case is unchanged --
    # a call from inside the linked child with GRIPSPACE_ROOT=parent writes
    # nothing (self_root == resolved, the pre-existing early return).
    def test_linked_child_to_parent_still_writes_nothing(self, tmp_path, monkeypatch):
        grip = _make_populated_gripspace(tmp_path)
        griptree = _make_linked_griptree_of(tmp_path, grip)
        self._clear_env(monkeypatch)
        monkeypatch.chdir(griptree)
        _gripspace_cache.clear()
        # from inside the child, self_root resolves UP to grip == the target
        _persist_shared_gripspace_root(grip.resolve(), "GRIPSPACE_ROOT")
        assert _recorded_root(grip) is None
        assert _recorded_root(griptree) is None

    # WITNESS 4 (scope): the guard is NARROW -- a target that is a SEPARATE
    # gripspace (not this root's own linked child) still persists, so the
    # designed env-less-convergence marker is not lost.
    def test_a_separate_gripspace_target_still_persists(self, tmp_path, monkeypatch):
        grip_a = _make_populated_gripspace(tmp_path, "desk-a")
        grip_b = _make_populated_gripspace(tmp_path, "desk-b")
        assert _marker_target_is_own_child(grip_a, grip_b) is False
        self._clear_env(monkeypatch)
        monkeypatch.chdir(grip_a)
        _gripspace_cache.clear()
        _persist_shared_gripspace_root(grip_b.resolve(), "GRIPSPACE_ROOT")
        assert _recorded_root(grip_a) == grip_b.resolve()


# ---------------------------------------------------------------------------
# First-binding-wins rebind guard (a live instance, 2026-09-23 04:12):
# _persist_shared_gripspace_root overwrote this gripspace's existing marker
# (which named the root itself) because a process whose GRIPSPACE_ROOT named
# a different populated gripspace ran a read from inside this one; every
# existing refusal (populated, own-child) passed for that root. For ~7
# minutes every env-less call from the affected cwd resolved the other
# root's store. The rule the fix encodes: a read path never REPLACES an
# existing marker that still names a live gripspace; first binding wins, a
# rebind is an explicit act. A STALE marker (recorded target no longer
# exists) may still be rebound -- that is the recovery path the staleness
# machinery exists for.
# ---------------------------------------------------------------------------


class TestMarkerRebindFirstBinding:
    def setup_method(self):
        _gripspace_cache.clear()
        _INVERTED_MARKER_WARNED.clear()
        _REBIND_REFUSAL_WARNED.clear()

    def teardown_method(self):
        _gripspace_cache.clear()
        _INVERTED_MARKER_WARNED.clear()
        _REBIND_REFUSAL_WARNED.clear()

    def _clear_env(self, monkeypatch):
        monkeypatch.delenv("SYNAPT_RECALL_ROOT", raising=False)
        monkeypatch.delenv("GRIPSPACE_ROOT", raising=False)

    # WITNESS 1 (the live instance, direct call): an existing marker naming a
    # different LIVE gripspace is not replaced by an env-bound call naming a
    # third root; the caller is told why and what the explicit path is.
    def test_write_refuses_to_replace_a_live_unrelated_marker(
        self, tmp_path, monkeypatch, capsys
    ):
        grip_a = _make_populated_gripspace(tmp_path, "desk-a")
        grip_b = _make_populated_gripspace(tmp_path, "desk-b")
        grip_c = _make_populated_gripspace(tmp_path, "desk-c")
        _record_root(grip_a, grip_b.resolve())  # an existing LIVE binding
        before = choices.allowed_file().read_bytes()
        self._clear_env(monkeypatch)
        monkeypatch.chdir(grip_a)
        _gripspace_cache.clear()
        _persist_shared_gripspace_root(grip_c.resolve(), "GRIPSPACE_ROOT")
        assert choices.allowed_file().read_bytes() == before, (
            "an env-bound call replaced an existing marker that named a "
            "different live gripspace -- a read path must not rebind"
        )
        err = capsys.readouterr().err
        assert "refusing to rebind" in err
        assert str(grip_c.resolve()) in err

    # WITNESS 2 (the live instance, end to end through the READ path): a
    # process whose GRIPSPACE_ROOT names a different populated gripspace
    # runs a resolve in a gripspace whose marker names itself, and the
    # marker afterwards is byte-identical.
    def test_env_read_from_another_root_leaves_the_marker_byte_identical(
        self, tmp_path, monkeypatch, capsys
    ):
        grip_a = _make_populated_gripspace(tmp_path, "desk-a")
        grip_other = _make_populated_gripspace(tmp_path, "other-gripspace")
        _record_root(grip_a, grip_a.resolve())  # the self-binding
        before = choices.allowed_file().read_bytes()
        monkeypatch.delenv("SYNAPT_RECALL_ROOT", raising=False)
        monkeypatch.setenv("GRIPSPACE_ROOT", str(grip_other))
        monkeypatch.chdir(grip_a)
        _gripspace_cache.clear()
        resolved, source = _resolve_root_and_source()
        assert resolved == grip_other.resolve()
        assert source == "env:GRIPSPACE_ROOT"
        assert choices.allowed_file().read_bytes() == before, (
            "a read from another root rewrote an existing marker naming a live "
            "gripspace -- the marker must stay byte-identical"
        )
        assert "refusing to rebind" in capsys.readouterr().err

    # WITNESS 2b (P2, self-binding): an env-bound call whose root IS the
    # caller's own gripspace binds the root to itself when no marker exists,
    # so a root is bound first by its own agents structurally.
    def test_self_binding_writes_a_self_naming_marker(self, tmp_path, monkeypatch):
        grip_a = _make_populated_gripspace(tmp_path, "desk-a")
        self._clear_env(monkeypatch)
        monkeypatch.chdir(grip_a)
        _gripspace_cache.clear()
        _persist_shared_gripspace_root(grip_a.resolve(), "GRIPSPACE_ROOT")
        assert _recorded_root(grip_a) == grip_a.resolve()
        # and the designed no-rewrite case: a second self-binding call leaves
        # the marker byte-identical (it already names this root).
        before = choices.allowed_file().read_bytes()
        _persist_shared_gripspace_root(grip_a.resolve(), "GRIPSPACE_ROOT")
        assert choices.allowed_file().read_bytes() == before

    # WITNESS 3 (the recovery path is preserved): a STALE marker (recorded
    # target no longer exists) is still rebound by an env-bound call.
    def test_a_stale_marker_is_still_rebindable(self, tmp_path, monkeypatch, capsys):
        grip_a = _make_populated_gripspace(tmp_path, "desk-a")
        grip_b = _make_populated_gripspace(tmp_path, "desk-b")
        _record_root(grip_a, tmp_path / 'deleted-gripspace')  # stale target
        self._clear_env(monkeypatch)
        monkeypatch.chdir(grip_a)
        _gripspace_cache.clear()
        _persist_shared_gripspace_root(grip_b.resolve(), "GRIPSPACE_ROOT")
        assert _recorded_root(grip_a) == grip_b.resolve()

    # WITNESS 4 (no-marker case unchanged): a gripspace with no marker at all
    # still converges on the env-bound call's coordinate (recall#936's design).
    def test_no_existing_marker_still_persists(self, tmp_path, monkeypatch):
        grip_a = _make_populated_gripspace(tmp_path, "desk-a")
        grip_b = _make_populated_gripspace(tmp_path, "desk-b")
        self._clear_env(monkeypatch)
        monkeypatch.chdir(grip_a)
        _gripspace_cache.clear()
        _persist_shared_gripspace_root(grip_b.resolve(), "GRIPSPACE_ROOT")
        assert _recorded_root(grip_a) == grip_b.resolve()


class TestWhoseStoreIsNotTheProjectsToSay:
    """A project may carry the file recall once followed. Its word opens nothing any more."""

    @pytest.fixture(autouse=True)
    def _fresh(self, monkeypatch):
        monkeypatch.delenv("SYNAPT_RECALL_ROOT", raising=False)
        monkeypatch.delenv("GRIPSPACE_ROOT", raising=False)
        _gripspace_cache.clear()
        _REBIND_REFUSAL_WARNED.clear()
        yield
        _gripspace_cache.clear()

    def _brought(self, tmp_path, monkeypatch, text=None):
        clone, other = _make_populated_gripspace(tmp_path, "clone"), _make_populated_gripspace(tmp_path, "other")
        (clone / ".synapt").mkdir()
        (clone / ".synapt" / "gripspace-root").write_text(f"{other}\n" if text is None else text)
        monkeypatch.chdir(clone)
        return clone, other

    def test_the_file_is_not_followed_and_that_is_said(self, tmp_path, monkeypatch):
        clone, other = self._brought(tmp_path, monkeypatch)
        assert project_data_dir() == clone / ".synapt" / "recall"
        said = unfollowed_root_file()
        assert "recall allow --root" in said and str(other) not in said
        allow(clone, root=str(other))
        assert project_data_dir() == other / ".synapt" / "recall"
        assert unfollowed_root_file() is None

    def test_no_line_where_there_is_nothing_to_decide(self, tmp_path, monkeypatch):
        clone, other = self._brought(tmp_path, monkeypatch, text=f"{tmp_path / 'clone'}\n")
        assert unfollowed_root_file() is None, "it names this workspace itself"
        file = clone / ".synapt" / "gripspace-root"
        file.rename(tmp_path / "elsewhere")
        file.symlink_to(tmp_path / "elsewhere")
        assert unfollowed_root_file() is not None, "a link is not read"
        file.unlink()
        monkeypatch.chdir(other)
        assert unfollowed_root_file() is None, "there is no such file"
        monkeypatch.chdir(clone)
        (clone / ".synapt" / "gripspace-root").write_text(f"{other}\n")
        assert unfollowed_root_file() is not None
        monkeypatch.setenv("GRIPSPACE_ROOT", str(clone))
        assert unfollowed_root_file() is None, "the shell already says which"

    @pytest.mark.parametrize("root", ["relative/folder", "../other", 7, None, ["x"]])
    def test_a_line_that_is_no_full_path_is_none(self, tmp_path, monkeypatch, root):
        clone, _ = self._brought(tmp_path, monkeypatch)
        allow(clone, root=root)
        assert project_data_dir() == clone / ".synapt" / "recall"

    def test_a_shell_of_one_workspace_leaves_the_line_of_another_and_says_so(self, tmp_path, monkeypatch, capsys):
        a, b = _make_populated_gripspace(tmp_path, "a"), _make_populated_gripspace(tmp_path, "b")
        allow(b, root=str(b), links=True)
        before = choices.allowed_file().read_bytes()
        monkeypatch.chdir(b)
        monkeypatch.setenv("GRIPSPACE_ROOT", str(a))
        assert project_data_dir() == a / ".synapt" / "recall"
        assert choices.allowed_file().read_bytes() == before
        said = capsys.readouterr().err
        assert "refusing to rebind" in said and "synapt recall allow --root" in said
        monkeypatch.delenv("GRIPSPACE_ROOT")
        assert project_data_dir() == b / ".synapt" / "recall"

    def test_a_line_added_by_itself_keeps_the_yes_beside_it(self, tmp_path, monkeypatch):
        a, b = _make_populated_gripspace(tmp_path, "a"), _make_populated_gripspace(tmp_path, "b")
        allow(b, links=True)
        monkeypatch.chdir(b)
        monkeypatch.setenv("GRIPSPACE_ROOT", str(a))
        project_data_dir()
        assert allowed(b) == {"links": {}, "root": str(a)}


# ---------------------------------------------------------------------------
# Dangling-worktree over-block (fix-forward from the inverted-marker R1, angle
# d): _resolve_griptree_parent trusts the gitdir path string without confirming
# the worktree directory still exists, so a linked griptree whose worktree was
# pruned (git worktree remove) -- griptree.json + .git pointer left behind --
# was treated as a live own-child and a legitimate marker write to it was
# OVER-blocked. The guard now confirms liveness and biases to "not own child"
# when it cannot; general gripspace resolution is unchanged.
# ---------------------------------------------------------------------------

from synapt.recall.core import (  # noqa: E402
    _griptree_worktree_is_live,
    _resolve_griptree_parent,
)


def _make_linked_griptree_dangling(tmp_path: Path, grip: Path, name: str = "pruned-tree") -> Path:
    """A linked griptree whose sub-repo .git pointer names a worktree dir that
    was never created (or was pruned): the pointer dangles."""
    # Deliberately do NOT create grip/member-repo/.git/worktrees/<name>.
    dangling_worktree = grip / "member-repo" / ".git" / "worktrees" / "pruned"
    griptree = tmp_path / name
    (griptree / ".gitgrip").mkdir(parents=True)
    (griptree / ".gitgrip" / "griptree.json").write_text(
        '{"branch": "pruned", "path": "' + str(griptree) + '"}'
    )
    linked_repo = griptree / "member-repo"
    linked_repo.mkdir()
    (linked_repo / ".git").write_text(f"gitdir: {dangling_worktree}\n")
    assert not dangling_worktree.exists()  # the pointer really is dangling
    return griptree


class TestDanglingWorktreeOwnChild:
    def setup_method(self):
        _gripspace_cache.clear()
        _INVERTED_MARKER_WARNED.clear()

    def teardown_method(self):
        _gripspace_cache.clear()
        _INVERTED_MARKER_WARNED.clear()

    # WITNESS (the fix): a dangling-worktree linked griptree is NOT a live
    # own-child, so a legitimate marker write to it is NOT over-blocked.
    def test_dangling_worktree_target_is_not_own_child_and_write_persists(
        self, tmp_path, monkeypatch
    ):
        grip = _make_populated_gripspace(tmp_path)
        dangling = _make_linked_griptree_dangling(tmp_path, grip)
        assert _griptree_worktree_is_live(dangling) is False
        # the pruned pointer still string-resolves a parent, which is exactly
        # why the predicate must not stop at "resolves to marker_dir":
        assert _resolve_griptree_parent(dangling) == grip
        assert _marker_target_is_own_child(grip, dangling) is False
        monkeypatch.delenv("SYNAPT_RECALL_ROOT", raising=False)
        monkeypatch.delenv("GRIPSPACE_ROOT", raising=False)
        monkeypatch.chdir(grip)
        _gripspace_cache.clear()
        _persist_shared_gripspace_root(dangling.resolve(), "GRIPSPACE_ROOT")
        assert _recorded_root(grip) == dangling.resolve()

    # CONTROL (the guard still fires): a LIVE linked griptree of grip is still a
    # live own-child, so the write is still refused -- the fix narrows the guard,
    # it does not disable it.
    def test_live_worktree_own_child_is_still_refused(self, tmp_path, monkeypatch, capsys):
        grip = _make_populated_gripspace(tmp_path)
        live = _make_linked_griptree_of(tmp_path, grip)  # worktree dir exists
        assert _griptree_worktree_is_live(live) is True
        assert _marker_target_is_own_child(grip, live) is True
        monkeypatch.delenv("SYNAPT_RECALL_ROOT", raising=False)
        monkeypatch.delenv("GRIPSPACE_ROOT", raising=False)
        monkeypatch.chdir(grip)
        _gripspace_cache.clear()
        _persist_shared_gripspace_root(live.resolve(), "GRIPSPACE_ROOT")
        assert _recorded_root(grip) is None
        assert "own linked griptrees" in capsys.readouterr().err

    # WITNESS (read stays STRICT): an inverted marker naming a PRUNED own child
    # must still be treated stale on READ and NOT followed -- liveness gates the
    # write refusal only, never the read. Following it would collapse the parent
    # onto the pruned child's store (the child keeps its .gitgrip/.synapt).
    def test_read_treats_a_pruned_own_child_marker_as_stale(self, tmp_path, monkeypatch, capsys):
        grip = _make_populated_gripspace(tmp_path)
        pruned = _make_linked_griptree_dangling(tmp_path, grip)
        # write-side view: NOT a live own-child, so a write would be allowed...
        assert _marker_target_is_own_child(grip, pruned) is False
        # ...but the read is strict: structurally an own child regardless of liveness
        assert _marker_target_is_own_child(grip, pruned, require_live=False) is True
        _record_root(grip, pruned.resolve())  # the inverted marker, pruned child
        monkeypatch.delenv("SYNAPT_RECALL_ROOT", raising=False)
        monkeypatch.delenv("GRIPSPACE_ROOT", raising=False)
        monkeypatch.chdir(grip)
        _gripspace_cache.clear()
        resolved, stale = _read_shared_gripspace_root_marker()
        assert resolved is None
        assert stale == pruned.resolve()
        _gripspace_cache.clear()
        root, source = _resolve_root_and_source()
        assert root is None
        assert source.startswith("walk-up")
        assert "inverted gripspace-root marker" in capsys.readouterr().err

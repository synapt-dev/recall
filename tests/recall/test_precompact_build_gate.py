"""The PreCompact rebuild must not start under host memory pressure, and only one
build may run host-wide.

The witnesses drive the REAL ``cmd_hook`` precompact branch rather than the helpers,
so the ordering (gate -> host lock -> build -> release) is what is under test. The
heavy edges are stubbed: the index dir, the invariant assertion, the codex cache
step, the rebuild itself, the sync, and the channel heartbeat; the journal write is
RECORDED rather than stubbed away, because its survival under a refusal is one of
the three things this change must not break.

The host lock is the REAL mechanism, redirected to the test's tmp: witness (b) holds
it and expects the branch to find it held, and witness (c) expects it released
afterwards. Stubbing the lock helper would make both pass for the wrong reason.
"""
from __future__ import annotations

import io
import sys
from pathlib import Path

import pytest

from synapt.recall import cli
from synapt.recall.config import clear_config_cache


@pytest.fixture(autouse=True)
def _isolate_the_config_layer(tmp_path, monkeypatch):
    """These witnesses drive the real gate, and the gate reads the GLOBAL config.

    Without this the suite reads the DEVELOPER'S ``~/.synapt/config.json``. A machine that
    set ``memory.build_min_free_gb`` for itself would fail these witnesses, while CI (no
    config file at all) stays green: the file would be red exactly for the user the setting
    exists to serve, and green where it is watched.

    A scratch HOME, and an explicit cache clear on both sides, because ``load_config``
    memoises into ``_cached_config``: without the clear the first test's config leaks into
    every test after it, and the fixture would look like it works while it does not.
    """
    home = tmp_path / "gate-home"
    (home / ".synapt").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    # Windows: os.path.expanduser reads USERPROFILE, not HOME, so setting HOME alone
    # isolates nothing there and these witnesses read the developer's real config.
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.delenv("SYNAPT_BUILD_MIN_FREE_GB", raising=False)
    clear_config_cache()
    yield home
    clear_config_cache()


_REAL_SYNC = cli._sync_after_rebuild  # taken before the fixture stubs it


class _Recorder:
    """Records the calls this change gates, so the assertions are about what ran."""

    def __init__(self):
        self.built: list[Path] = []
        self.synced: list[Path] = []
        self.journaled: list[Path] = []

    def build(self, project, **kw):
        self.built.append(project)
        return None

    def sync(self, project):
        self.synced.append(project)

    def journal(self, project):
        self.journaled.append(project)


@pytest.fixture
def precompact_env(tmp_path, monkeypatch):
    """cmd_hook(precompact) with only its heavy edges stubbed."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))
    monkeypatch.setattr(cli, "project_transcript_dirs", lambda project: [tmp_path])
    monkeypatch.setattr(cli, "project_index_dir", lambda project: tmp_path / "index")
    monkeypatch.setattr(cli, "_refuse_if_index_disagrees_with_source", lambda *a, **k: None)
    monkeypatch.setattr(cli, "_configure_codex_cwd_cache", lambda *a, **k: None)
    rec = _Recorder()
    monkeypatch.setattr(cli, "_archive_and_build", rec.build)
    monkeypatch.setattr(cli, "_sync_after_rebuild", rec.sync)
    monkeypatch.setattr(cli, "_precompact_journal_write", rec.journal)
    # The heartbeat imports its entry point inside the branch; patch the module
    # attribute so the test never touches a real channel.
    import synapt.recall.channel as channel
    monkeypatch.setattr(channel, "channel_heartbeat", lambda *a, **k: None, raising=False)
    # The host lock must be the REAL mechanism (see the module docstring).
    host = tmp_path / "hostsynapt"
    monkeypatch.setattr(cli, "_host_synapt_dir", lambda: host)
    return rec


def _args(event: str = "precompact"):
    class A:
        pass

    a = A()
    a.event = event
    return a


def test_refuse_skips_the_rebuild_and_still_writes_the_journal(precompact_env, monkeypatch, capsys):
    """W(a): under REFUSE the rebuild and the sync are skipped, the journal is not.

    The journal assertion is the load-bearing half: crash-recovery state is why the
    hook exists, and a gate that also skipped the journal would trade one failure
    for a worse one.
    """
    # low swap on purpose: the free+inactive floor is the only arm, so a refusal
    # here cannot be the swap arm firing.
    monkeypatch.setenv("SYNAPT_RECALL_MEM_FAKE", "100:4096:5.9:9")
    cli.cmd_hook(_args())

    assert precompact_env.built == [], "the rebuild ran under a REFUSE verdict"
    assert precompact_env.synced == [], "the sync ran under a REFUSE verdict"
    assert precompact_env.journaled, "the journal write was skipped along with the rebuild"
    out = capsys.readouterr().err
    assert "REFUSE" in out and "5.9" in out, f"the refusal line does not carry the numbers: {out!r}"
    assert "floor from default" in out, f"the refusal line does not name the floor's source: {out!r}"


def test_a_rejected_setting_is_named_on_the_precompact_refuse_line(precompact_env, monkeypatch, capsys):
    """A REJECTED value returns the constant, so the source reads "default" and the note is the
    only thing left that can say which layer to fix; the precompact line must print it too."""
    monkeypatch.setenv("SYNAPT_BUILD_MIN_FREE_GB", "abc")
    monkeypatch.setenv("SYNAPT_RECALL_MEM_FAKE", "100:4096:5.9:9")
    cli.cmd_hook(_args())
    assert precompact_env.built == []
    out = capsys.readouterr().err
    assert "env SYNAPT_BUILD_MIN_FREE_GB requested 'abc'" in out, (
        f"a deferred user is not told which layer to fix: {out!r}"
    )
    assert "floor from default" not in out, (
        f"the uninformative source was printed instead of the note: {out!r}"
    )


def test_held_host_lock_skips_the_rebuild_and_still_writes_the_journal(
    precompact_env, monkeypatch, capsys
):
    """W(b): with the host lock held elsewhere, the rebuild is skipped, journal kept."""
    monkeypatch.setenv("SYNAPT_RECALL_MEM_FAKE", "100:7168:20.0:9")
    held = cli._acquire_build_lock(cli._host_synapt_dir(), timeout=0, name=cli._HOST_BUILD_LOCK)
    assert held is not None, "could not take the host lock for the fixture"
    try:
        cli.cmd_hook(_args())
    finally:
        cli._release_build_lock(held)

    assert precompact_env.built == [], "the rebuild ran while the host lock was held"
    assert precompact_env.journaled, "the journal write was skipped with the rebuild"
    assert cli._HOST_BUILD_LOCK in capsys.readouterr().err


def test_pass_runs_the_rebuild_and_releases_the_host_lock(precompact_env, monkeypatch):
    """W(c): on a pass the rebuild runs once and the lock is free afterwards.

    The release is asserted by TAKING the lock after the branch returns: a build that
    ran without releasing would leave the next session start unable to build, which is
    a worse outcome than the spike this guards.
    """
    monkeypatch.setenv("SYNAPT_RECALL_MEM_FAKE", "100:7168:20.0:9")
    cli.cmd_hook(_args())

    assert len(precompact_env.built) == 1, f"expected exactly one rebuild, got {precompact_env.built}"
    assert precompact_env.journaled, "the journal write did not run on the pass path"
    after = cli._acquire_build_lock(cli._host_synapt_dir(), timeout=0, name=cli._HOST_BUILD_LOCK)
    assert after is not None, "the host lock was not released after the rebuild"
    cli._release_build_lock(after)


def test_a_refused_sync_still_writes_the_journal(precompact_env, monkeypatch, capsys):
    """The sync runs just before the journal write, so its refusal must not leave the branch."""
    from synapt.recall import archive
    monkeypatch.setenv("SYNAPT_RECALL_MEM_FAKE", "100:7168:20.0:9")
    monkeypatch.setattr(cli, "_sync_after_rebuild", _REAL_SYNC)
    archive.save_sync_config(Path.cwd(), {"sync": {"provider": "hf", "auto_sync": True, "repo_id": "user/repo"}})
    archive.agree_to_upload(Path.cwd(), "user/repo")

    def refuse(*a, **k):
        raise archive.SyncRefused("nothing was uploaded: x")

    monkeypatch.setattr(archive, "upload_to_hf", refuse)
    cli.cmd_hook(_args())
    assert "sync refused. nothing was uploaded: x" in capsys.readouterr().err
    assert precompact_env.journaled, "the journal write was skipped by a refused sync"


def test_cannot_measure_rebuilds_and_says_so(precompact_env, monkeypatch, capsys):
    """An unreadable instrument is not a memory verdict: rebuild, and say why."""
    monkeypatch.setenv("SYNAPT_RECALL_MEM_FAKE", "not-a-measurement")
    cli.cmd_hook(_args())

    assert len(precompact_env.built) == 1, "an unmeasurable host stopped the rebuild"
    assert "could not measure" in capsys.readouterr().err

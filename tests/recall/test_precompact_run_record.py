"""The PreCompact hook leaves a run record, and ``maintenance status`` names the code it ran.

Why this exists: a PreCompact run that PASSED the memory gate left no record at all (only a
refusal wrote a row, to ``build-deferrals.jsonl``) and the run ledger, ``hook-runs.jsonl``,
held ``session-start`` rows only, so "did the gate run on that hook, and how large did it
get" could not be answered afterwards. And two installs of the same version number could
answer ``maintenance status`` differently with nothing saying why.

The witnesses drive the REAL ``cmd_hook`` precompact branch the way
``test_precompact_build_gate.py`` does: only the heavy edges are stubbed, the memory gate,
the host lock and the run ledger are the real mechanisms redirected into the test's tmp.

Two rows (B1 and B2) pin that the record changes NO behaviour: the refusal text and the
pass path's side effects are byte-for-byte what they were before the record existed. They are
written so they pass on the code as it was, and they are the control for the rest.
"""
from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import pytest

from synapt.recall import cli, session_start
from synapt.recall.config import clear_config_cache


@pytest.fixture(autouse=True)
def _isolate_the_config_layer(tmp_path, monkeypatch):
    """The gate reads the GLOBAL config; a developer's own floor must not reach these rows."""
    home = tmp_path / "gate-home"
    (home / ".synapt").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.delenv("SYNAPT_BUILD_MIN_FREE_GB", raising=False)
    clear_config_cache()
    yield home
    clear_config_cache()


class _Recorder:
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
    """cmd_hook(precompact) with only its heavy edges stubbed and the run ledger in tmp."""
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
    import synapt.recall.channel as channel
    monkeypatch.setattr(channel, "channel_heartbeat", lambda *a, **k: None, raising=False)
    monkeypatch.setattr(cli, "_host_synapt_dir", lambda: tmp_path / "hostsynapt")
    # the deferral log goes beside the index; keep it in tmp as well
    monkeypatch.setattr(cli, "project_data_dir", lambda *a, **k: tmp_path / "store")
    # The record belongs in the PROJECT's store (the same directory the deferral row goes to). The ambient
    # resolver is pointed at a DIFFERENT file, so a row written there instead is visible to every test.
    log = tmp_path / "store" / "hook-runs.jsonl"
    ambient = tmp_path / "ambient" / "hook-runs.jsonl"
    monkeypatch.setattr(session_start, "hook_run_log_path", lambda: ambient)
    rec.log = log
    rec.ambient = ambient
    return rec


def _args(event: str = "precompact"):
    class A:
        pass

    a = A()
    a.event = event
    return a


def _rows(log: Path) -> list[dict]:
    if not log.exists():
        return []
    return [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines() if line.strip()]


def _precompact_rows(log: Path) -> list[dict]:
    return [r for r in _rows(log) if r.get("event") == "precompact"]


# --- slice A: the run record ----------------------------------------------------------------


def test_R1_a_refused_run_leaves_a_started_and_a_completed_row_with_the_verdict(precompact_env, monkeypatch):
    monkeypatch.setenv("SYNAPT_RECALL_MEM_FAKE", "100:4096:5.9:9")
    cli.cmd_hook(_args())

    rows = _precompact_rows(precompact_env.log)
    assert [r["status"] for r in rows] == ["started", "completed"], rows
    done = rows[1]
    assert done["run_id"] == rows[0]["run_id"], "the completed row is not bound to its own started row"
    assert done["gate_verdict"] == "refuse", done
    assert "free_inactive_gb=5.90" in done["gate_numbers"], done
    assert precompact_env.built == [] and precompact_env.journaled, "the record changed what the hook did"


def test_R2_a_passed_run_records_the_verdict_the_phases_and_a_numeric_peak_rss(precompact_env, monkeypatch):
    monkeypatch.setenv("SYNAPT_RECALL_MEM_FAKE", "100:7168:20.0:9")
    cli.cmd_hook(_args())

    rows = _precompact_rows(precompact_env.log)
    assert [r["status"] for r in rows] == ["started", "completed"], rows
    done = rows[1]
    assert done["gate_verdict"] == "pass", done
    assert set(done["phases"]) == {"gate", "lock", "build", "journal"}, done["phases"]
    if sys.platform == "win32":   # no resource module there: None, never 0 (R2b pins the pure function on all three names)
        assert done["peak_rss_bytes"] is None, done
    else:
        assert isinstance(done["peak_rss_bytes"], int) and done["peak_rss_bytes"] > 0, done
    assert done["peak_rss_unit"] == "bytes", "the unit must travel in the row"
    assert len(precompact_env.built) == 1, "a pass must still rebuild exactly once"


def test_R2b_peak_rss_is_normalised_to_bytes_so_a_unit_slip_reds_it():
    """macOS reports ru_maxrss in BYTES and Linux in KiB.

    Each value is chosen so that reading it under the OTHER platform's unit is wrong by exactly
    1024, so swapping the two branches fails both assertions.
    """
    assert session_start.peak_rss_bytes(2048, "darwin") == 2048
    assert session_start.peak_rss_bytes(2048, "linux") == 2048 * 1024
    assert session_start.peak_rss_bytes(2048, "linux") != session_start.peak_rss_bytes(2048, "darwin")
    assert session_start.peak_rss_bytes(2048, "win32") is None, "no resource module there: say None, never 0"


def test_R3_an_unmeasurable_host_records_cannot_measure(precompact_env, monkeypatch):
    monkeypatch.setenv("SYNAPT_RECALL_MEM_FAKE", "not-a-measurement")
    cli.cmd_hook(_args())

    done = _precompact_rows(precompact_env.log)[-1]
    assert done["gate_verdict"] == "cannot_measure", done
    assert len(precompact_env.built) == 1, "cannot_measure still rebuilds, as before"


def test_R4_a_hook_that_raises_leaves_a_failed_row_not_a_dangling_started(precompact_env, monkeypatch):
    monkeypatch.setenv("SYNAPT_RECALL_MEM_FAKE", "100:7168:20.0:9")

    def boom(project, **kw):
        raise RuntimeError("the build blew up")

    monkeypatch.setattr(cli, "_archive_and_build", boom)
    with pytest.raises(RuntimeError, match="the build blew up"):
        cli.cmd_hook(_args())

    rows = _precompact_rows(precompact_env.log)
    assert [r["status"] for r in rows] == ["started", "failed"], rows
    assert rows[1]["error"] == "RuntimeError", rows[1]
    assert rows[1]["run_id"] == rows[0]["run_id"]
    assert rows[1]["gate_verdict"] == "pass", "a failed run still says what the gate said"
    after = cli._acquire_build_lock(cli._host_synapt_dir(), timeout=0, name=cli._HOST_BUILD_LOCK)
    assert after is not None, "the host lock was not released on a failed build"
    cli._release_build_lock(after)


def test_R4b_a_system_exit_still_propagates_and_is_recorded(precompact_env, monkeypatch):
    def refuse(*a, **k):
        raise SystemExit(2)

    monkeypatch.setattr(cli, "_refuse_if_index_disagrees_with_source", refuse)
    with pytest.raises(SystemExit) as exc:
        cli.cmd_hook(_args())
    assert exc.value.code == 2, "the record changed the exit the hook produced"
    assert [r["status"] for r in _precompact_rows(precompact_env.log)] == ["started", "failed"]


def test_R5_a_session_start_row_keeps_its_exact_shape(tmp_path):
    """Adding fields to the completed row must not touch a run that adds none."""
    log = tmp_path / "hook-runs.jsonl"
    run = session_start.HookRun("session-start", "startup", log_path=log)
    run.begin()
    run.finish(output_bytes=10)
    done = _rows(log)[-1]
    assert set(done) == {"event", "source", "status", "finished", "pid", "run_id", "total_s", "phases", "output_bytes"}, done


def test_R5c_extra_fields_can_never_replace_a_base_field_of_the_row(tmp_path):
    """The terminal row's own fields (status, run_id, pid, event) are the ledger's identity: an extra that
    names one of them must lose, or a hook could rewrite which run a row belongs to."""
    log = tmp_path / "hook-runs.jsonl"
    run = session_start.HookRun("precompact", "hook", log_path=log)
    run.begin()
    run.finish(output_bytes=0, extra={"status": "forged", "run_id": "forged", "event": "forged", "gate_verdict": "pass"})
    done = _rows(log)[-1]
    assert done["status"] == "completed" and done["run_id"] == run.run_id and done["event"] == "precompact", done
    assert done["gate_verdict"] == "pass", "a field that is NOT a base field must still be added"


def test_R5b_a_precompact_run_does_not_disturb_the_session_start_health_phrase(tmp_path):
    log = tmp_path / "hook-runs.jsonl"
    a = session_start.HookRun("session-start", "startup", log_path=log)
    a.begin()
    a.finish(output_bytes=5)
    p = session_start.HookRun("precompact", "hook", log_path=log)
    p.begin()
    p.finish(output_bytes=0)
    b = session_start.HookRun("session-start", "startup", log_path=log)
    b.begin()
    assert b.health().startswith("previous run ok"), b.health()


# --- B1 and B2: the record changes no behaviour (they pass on the code as it was) -----------


_REFUSE_LINE = (
    "[precompact] rebuild skipped: memory gate REFUSE (free_inactive_gb=5.90 floor_gb=6.0 "
    "swap_used_pct=2.4 (context, not a gate) pressure_level=not_forced; floor from default)\n"
)


def test_B1_the_refusal_text_is_byte_for_byte_what_it_was(precompact_env, monkeypatch, capsys):
    monkeypatch.setenv("SYNAPT_RECALL_MEM_FAKE", "100:4096:5.9:9")
    cli.cmd_hook(_args())
    cap = capsys.readouterr()
    assert cap.err == _REFUSE_LINE, repr(cap.err)
    assert cap.out == ""


def test_B2_the_pass_path_prints_nothing_and_releases_the_lock(precompact_env, monkeypatch, capsys):
    monkeypatch.setenv("SYNAPT_RECALL_MEM_FAKE", "100:7168:20.0:9")
    cli.cmd_hook(_args())
    cap = capsys.readouterr()
    assert cap.err == "" and cap.out == "", (cap.out, cap.err)
    after = cli._acquire_build_lock(cli._host_synapt_dir(), timeout=0, name=cli._HOST_BUILD_LOCK)
    assert after is not None
    cli._release_build_lock(after)


# --- slice B: maintenance status names the code it ran ---------------------------------------


def test_R6_the_record_state_reads_match_then_mismatch_when_the_file_is_edited(tmp_path):
    import base64
    import hashlib

    f = tmp_path / "cli.py"
    f.write_text("original\n", encoding="utf-8")
    digest = "sha256=" + base64.urlsafe_b64encode(hashlib.sha256(f.read_bytes()).digest()).rstrip(b"=").decode()
    assert cli._code_record_state(f, digest) == "match"
    f.write_text("original\nlocal edit\n", encoding="utf-8")
    assert cli._code_record_state(f, digest) == "MISMATCH", "an edited file must not read as a match (the control)"
    assert cli._code_record_state(f, None).startswith("unknown"), "no RECORD entry (editable, source tree) is not a match"


def test_R6b_maintenance_status_prints_the_module_file_the_version_and_the_record_state(capsys, monkeypatch):
    monkeypatch.setenv("SYNAPT_RECALL_MEM_FAKE", "100:7168:20.0:9")

    class A:
        maintenance_action = "status"

    cli.cmd_maintenance(A())
    out = capsys.readouterr().out
    code_lines = [ln for ln in out.splitlines() if ln.startswith("code  ")]
    assert len(code_lines) == 1, out
    assert str(Path(cli.__file__).resolve()) in code_lines[0], code_lines[0]   # the code prints the resolved path; a symlinked checkout differs
    assert "record: " in code_lines[0], code_lines[0]
    assert any(ln.startswith("build_min_free_gb") for ln in out.splitlines()), "the original line must remain"


# --- slice C: a floor of 0 is rejected everywhere, whatever else the config says ----------------
#
# A hand-edited install once took `build_min_free_gb: 0` WITH `build_allow_warning_pressure: true` as "the floor is
# off". The released behaviour is the opposite (a floor of 0 is not a usable number, whatever else the config says), and
# it is pinned here against that exact config through every path that reads the floor.


def _write_global(home: Path, memory: dict) -> None:
    (home / ".synapt" / "config.json").write_text(json.dumps({"memory": memory}), encoding="utf-8")
    clear_config_cache()


_ZERO_FLOOR_AND_WARNING_OK = {"build_min_free_gb": 0, "build_allow_warning_pressure": True}


def test_R7a_the_resolver_rejects_zero_even_with_warning_pressure_allowed(_isolate_the_config_layer):
    _write_global(_isolate_the_config_layer, _ZERO_FLOOR_AND_WARNING_OK)
    value, source, note = cli._resolve_build_min_free_gb()
    assert value == cli.BUILD_MIN_FREE_INACTIVE_GB == 6, (value, source, note)
    assert source == "default" and note.endswith("(not a usable number)"), (source, note)


def test_R7b_the_precompact_hook_still_refuses_a_5_9_gb_host_under_that_config(
    precompact_env, _isolate_the_config_layer, monkeypatch, capsys
):
    _write_global(_isolate_the_config_layer, _ZERO_FLOOR_AND_WARNING_OK)
    monkeypatch.setenv("SYNAPT_RECALL_MEM_FAKE", "100:4096:5.9:9")
    cli.cmd_hook(_args())
    assert precompact_env.built == [], "a 5.9 GB host rebuilt: the zero floor switched the gate off"
    assert "REFUSE" in capsys.readouterr().err
    assert _precompact_rows(precompact_env.log)[-1]["gate_verdict"] == "refuse"


def test_R7c_status_reports_floor_6_and_DEFER_under_that_config(_isolate_the_config_layer, monkeypatch, capsys):
    _write_global(_isolate_the_config_layer, _ZERO_FLOOR_AND_WARNING_OK)
    monkeypatch.setenv("SYNAPT_RECALL_MEM_FAKE", "100:4096:5.9:9")

    class A:
        maintenance_action = "status"

    cli.cmd_maintenance(A())
    first = capsys.readouterr().out.splitlines()[0]
    assert first.startswith("build_min_free_gb  6  -> DEFER"), first
    assert "requested 0" in first, first



# --- where the record lives, and when it is written -----------------------------------------


def test_R8_the_record_sits_beside_the_deferral_row_and_not_in_the_ambient_file(precompact_env, monkeypatch):
    """The ambient resolver (SYNAPT_RECALL_ROOT / GRIPSPACE_ROOT first) can name a different store than the
    project the hook runs in. The deferral row and the index are keyed on the project, so the run record
    must be too, or one run's evidence lands in two stores."""
    monkeypatch.setenv("SYNAPT_RECALL_MEM_FAKE", "100:4096:5.9:9")
    cli.cmd_hook(_args())

    store = precompact_env.log.parent
    assert [r["status"] for r in _precompact_rows(precompact_env.log)] == ["started", "completed"]
    assert (store / "build-deferrals.jsonl").exists(), "the refusal wrote no deferral row beside the record"
    assert not precompact_env.ambient.exists(), "the record went to the ambient file instead of the project's store"


def test_R9_a_run_with_nothing_to_rebuild_leaves_a_row_that_says_so(precompact_env, monkeypatch, capsys):
    """A precompact with nothing to rebuild used to leave no row at all, so a hook that found no transcripts (a
    session that had run `cd sub`, say) could not be told from one that never ran. It now leaves one row saying
    why, in the project's store, and a line on stderr."""
    monkeypatch.setattr(cli, "project_transcript_dirs", lambda project: [])
    cli.cmd_hook(_args())

    rows = _precompact_rows(precompact_env.log)
    assert [r["status"] for r in rows] == ["started", "completed"]
    assert rows[-1]["skipped"] == "no_transcripts"
    assert not precompact_env.ambient.exists()
    assert precompact_env.built == [] and precompact_env.journaled == []
    assert "no transcripts" in capsys.readouterr().err


def test_R9b_a_store_that_refuses_the_row_does_not_fail_the_hook(precompact_env, monkeypatch, capsys):
    monkeypatch.setattr(cli, "project_transcript_dirs", lambda project: [])
    real = cli.project_data_dir
    calls = []

    def _refuses_second(*a, **k):
        calls.append(1)
        if len(calls) > 1:
            raise RuntimeError("store refused for the test")
        return real(*a, **k)

    monkeypatch.setattr(cli, "project_data_dir", _refuses_second)
    cli.cmd_hook(_args())
    err = capsys.readouterr().err
    assert "no transcripts" in err and "store refused for the test" in err

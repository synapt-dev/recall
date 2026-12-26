"""A vector build in a server starts its own embedding helper only when free memory reads enough for it.

Before this, a server whose store needed vectors started a second helper for the build (the build's own, at a
lower priority) beside the one searches use, whatever the memory. On a laptop that was a second model's worth
of memory after one search. Now the build takes its own only when the reading leaves room; else, or when the
memory cannot be read, it shares the search's helper, and says so once. It reads again every 15 seconds while it
holds its own, and gives it back once if memory runs short.

The memory reading is made up in every row but the per-platform real ones: tests replace
``embeddings.available_memory_bytes``. Helpers are the fake child (``RECALL_EMBED_CHILD_FAKE=1``), so no model,
no torch. The 15 seconds pass on a clock the row holds (``embeddings._clock``), never by sleeping.

Rows: R1 plenty: two helpers, the build's at nice 10, nothing said. R2 short, nothing else set: one helper,
every vector, the note names the reading and the floor. R2b the search's helper not loaded yet, memory for one
and not for two: one helper. R3 cannot read: one helper, said. R4 nice 0: one helper, memory not read. R5 short
in the middle: the build's own helper exits, the rest come from the search's, said once. R6 the switched build
leaves the search's helper running. R7 a first build, short: one helper. R8 the readers. R9 two servers on one
stale store, both open before either builds: 2 helpers short, 3 plenty. R10 the second opens it while the first
builds: it starts none. N1 three searches during one build: the note once; N2 not after the build. H1 a memory command that hangs: cannot tell, so share; H2 the commands have absolute paths and a limit.
"""

from __future__ import annotations

import ctypes
import json
import os
import posixpath
import signal
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from synapt.recall import embeddings as emb

_WORKER = Path(__file__).with_name("_build_helper_server.py")
_FAKE = [sys.executable, "-m", "synapt.recall.embed_child"]
MB = 1024 * 1024


def _alive(pid: int) -> bool:
    if sys.platform == "win32":
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        code = ctypes.c_ulong()
        try:
            kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
        finally:
            kernel32.CloseHandle(handle)
        return code.value == 259  # STILL_ACTIVE
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def _kill(pid: int) -> None:
    if _alive(pid):
        os.kill(pid, signal.SIGTERM if sys.platform == "win32" else signal.SIGKILL)


@pytest.fixture(autouse=True)
def _world(tmp_path, monkeypatch):
    """A fresh temp folder with no checkout above, the store resolved in it, and no ambient setting."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "home").mkdir()
    (tmp_path / "root").mkdir()
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "home"))
    monkeypatch.setenv("SYNAPT_RECALL_ROOT", str(tmp_path / "root"))
    monkeypatch.setenv("RECALL_EMBED_CHILD_FAKE", "1")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    for name in ("HF_TOKEN", "RECALL_EMBED_BUILD_NICE", "RECALL_EMBED_SECOND_HELPER_MIN_MB",
                 "RECALL_EMBED_IDLE_S", "RECALL_EMBED_CHILD_EXIT_ONCE"):
        monkeypatch.delenv(name, raising=False)
    from synapt.recall.core import project_index_dir

    print("store:", project_index_dir())
    yield tmp_path


def _serve(tmp_path, case, tag="s", extra_env=None):
    """Start one worker server; returns (process, record folder). Wait with `_finish`."""
    out = tmp_path / f"out-{tag}"
    out.mkdir()
    env = {**os.environ, **(extra_env or {})}
    src = Path(emb.__file__).resolve().parents[2]
    env["PYTHONPATH"] = os.pathsep.join([str(src), env.get("PYTHONPATH", "")])
    proc = subprocess.Popen([sys.executable, str(_WORKER), json.dumps(case), str(out)], cwd=tmp_path, env=env,
                            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    return proc, out


def _starts(out):
    path = out / "starts.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _finish(proc, out):
    """Wait for the worker by pid; whatever happens, no child of it is left. Returns (result, starts)."""
    try:
        stdout, stderr = proc.communicate(timeout=300)
    except subprocess.TimeoutExpired:
        proc.kill()
        stdout, stderr = proc.communicate()
    finally:
        starts = _starts(out)
        left = [s["pid"] for s in starts if _alive(s["pid"])]
        for pid in left:
            _kill(pid)
    print(stdout)
    lines = [line for line in stdout.splitlines() if line.startswith("RESULT ")]
    assert proc.returncode == 0 and lines, f"worker failed ({proc.returncode}):\n{stderr[-3000:]}"
    assert not left, f"helpers left running after the server ended: {left}"
    return json.loads(lines[-1][len("RESULT "):]), starts


def _run(tmp_path, case, extra_env=None):
    return _finish(*_serve(tmp_path, case, extra_env=extra_env))


def _notes(result):
    return [line for reply in result["replies"] for line in reply.splitlines()
            if "embedding helper" in line and line.startswith("[Note:")]


# --- in a server ----------------------------------------------------------------------------------------------

def test_R1_plenty_of_memory_starts_two_helpers_the_builds_at_nice_ten_and_says_nothing(tmp_path):
    result, starts = _run(tmp_path, {"n_vec": 100, "n_new": 300, "reading_mb": 8192, "holds": [0], "after": 1})
    assert len(starts) == 2, starts
    assert sorted(s["nice"] for s in starts) == [0, emb.DEFAULT_BUILD_NICE]
    assert result["batches"] and all(b["nice"] == emb.DEFAULT_BUILD_NICE for b in result["batches"])
    assert result["embedded"] == result["total"]
    assert _notes(result) == []


def test_R2_short_memory_with_nothing_else_set_starts_one_helper_writes_every_vector_and_says_why(tmp_path):
    result, starts = _run(tmp_path, {"n_vec": 100, "n_new": 600, "reading_mb": 512, "holds": [0], "after": 1})
    assert len(starts) == 1, starts
    assert {b["pid"] for b in result["batches"]} == {starts[0]["pid"]}
    assert result["embedded"] == result["total"]
    notes = _notes(result)
    # the build starts as the store opens, before the search's helper is loaded: room for two is asked
    assert len(notes) == 1 and "free memory read 0.5 GB, below the 4.0 GB" in notes[0], result["replies"]


def test_R2b_the_searchs_helper_not_loaded_yet_and_memory_for_one_not_two_starts_one_helper(tmp_path):
    result, starts = _run(tmp_path, {"n_vec": 100, "n_new": 300, "reading_mb": 3072, "holds": [0], "after": 1})
    assert len(starts) == 1, starts
    assert result["embedded"] == result["total"]
    assert "3.0 GB, below the 4.0 GB two helpers need" in _notes(result)[0]


def test_R3_memory_that_cannot_be_read_shares_the_helper_and_says_so(tmp_path):
    result, starts = _run(tmp_path, {"n_vec": 100, "n_new": 300, "reading_mb": None, "holds": [0], "after": 1})
    assert len(starts) == 1, starts
    assert result["embedded"] == result["total"]
    notes = _notes(result)
    assert len(notes) == 1 and "free memory could not be read" in notes[0]


def test_R4_build_nice_zero_shares_as_before_and_never_reads_the_memory(tmp_path):
    result, starts = _run(tmp_path, {"n_vec": 100, "n_new": 300, "reading_mb": 8192, "holds": [0], "after": 1},
                          extra_env={"RECALL_EMBED_BUILD_NICE": "0"})
    assert len(starts) == 1, starts
    assert result["reads"] == 0
    assert _notes(result) == []


_SWITCH = {"n_vec": 100, "n_new": 1000, "reading_mb": 8192, "flip": {"after_batch": 2, "to_mb": 512},
           "holds": [0, 3], "at_hold": [0, 1], "after": 1}


def test_R5_memory_short_in_the_middle_gives_the_builds_helper_back_once_and_loses_nothing(tmp_path):
    result, starts = _run(tmp_path, _SWITCH)
    assert result["holds_not_reached"] == []
    own = [s["pid"] for s in starts if s["nice"]]
    shared = [s["pid"] for s in starts if not s["nice"]]
    assert len(own) == 1 and len(shared) == 1, starts
    assert result["own_left_running"] == []  # closed at the switch, not left to the end of the server
    assert [b["pid"] for b in result["batches"][:2]] == own * 2
    assert result["batches"][2:] and {b["pid"] for b in result["batches"][2:]} == set(shared)
    assert result["embedded"] == result["total"]
    notes = _notes(result)
    assert len(notes) == 1 and "gave back its own embedding helper at 228 of 1100 chunks" in notes[0]
    assert "free memory read 0.5 GB, below the 2.0 GB" in notes[0]


def test_R6_the_switched_build_leaves_the_searchs_helper_running(tmp_path):
    result, starts = _run(tmp_path, _SWITCH)
    shared = [s["pid"] for s in starts if not s["nice"]]
    assert result["shared_pid_after_build"] == shared[0]
    assert result["shared_pid_at_end"] == shared[0]


def test_R7_a_first_build_with_short_memory_starts_one_helper_and_the_search_uses_it_after(tmp_path):
    result, starts = _run(tmp_path, {"n_vec": 0, "n_new": 400, "reading_mb": 512, "holds": [0], "after": 1})
    assert len(starts) == 1, starts
    assert result["embedded"] == result["total"] and result["status"] == "active"
    assert result["shared_pid_at_end"] == starts[0]["pid"]
    assert len(_notes(result)) == 1


def _wait_for(files, servers):
    """Until every file is there, or a server has ended."""
    for _ in range(2400):
        if all(f.exists() for f in files) or any(proc.poll() is not None for proc, _out in servers):
            return
        threading.Event().wait(0.05)


def _stale_store(tmp_path):
    proc, _out = _serve(tmp_path, {"n_vec": 100, "n_new": 300, "make_only": True}, tag="make")
    proc.communicate(timeout=300)
    assert proc.returncode == 0


def _let_go(*servers):
    """Let the build go on in each server and wait for its end."""
    for _proc, out in servers:
        (out / "go").write_text("1", encoding="utf-8")
    return [_finish(*server) for server in servers]


@pytest.mark.parametrize("reading, helpers", [(512, 2), (8192, 3)])
def test_R9_two_servers_on_one_stale_store(tmp_path, reading, helpers):
    """Both open the store before either builds: each loads a search helper, and one builds."""
    _stale_store(tmp_path)
    case = {"n_vec": 100, "n_new": 300, "reading_mb": reading, "store_made": True, "holds": [0], "after": 1}
    a = _serve(tmp_path, {**case, "meet": "a", "claim_with": str(tmp_path / "out-b")}, tag="a")
    b = _serve(tmp_path, {**case, "meet": "b", "claim_with": str(tmp_path / "out-a")}, tag="b")
    try:
        # both have searched before the one build may go on, so each has loaded its own search helper
        _wait_for([a[1] / "searched-a", b[1] / "searched-b"], [a, b])
    finally:
        (ra, sa), (rb, sb) = _let_go(a, b)
    assert [ra["built_here"], rb["built_here"]].count(True) == 1  # the store's claim keeps one build
    assert len(sa) + len(sb) == helpers, (sa, sb)
    assert ra["embedded"] == ra["total"] or rb["embedded"] == rb["total"]


@pytest.mark.parametrize("reading, helpers", [(512, 1), (8192, 2)])
def test_R10_a_server_that_opens_the_store_while_another_builds_starts_no_helper(tmp_path, reading, helpers):
    """Its search answers by words alone, and its status is "building"."""
    _stale_store(tmp_path)
    case = {"n_vec": 100, "n_new": 300, "reading_mb": reading, "store_made": True, "holds": [0], "after": 1}
    first = _serve(tmp_path, {**case, "meet": "a"}, tag="a")
    servers = [first]
    try:
        _wait_for([first[1] / "searched-a"], servers)  # its search has claimed the build, which waits
        # no search after the build: one that comes when the build is done finds vectors and loads a helper
        late = _serve(tmp_path, {**case, "meet": "b", "after": 0}, tag="b")
        servers.append(late)
        _wait_for([late[1] / "searched-b"], servers)
    finally:
        done = _let_go(*servers)
    (ra, sa), (rb, sb) = done
    assert ra["built_here"] and ra["embedded"] == ra["total"]
    assert not rb["built_here"] and rb["status"] == "building" and rb["replies"][0].startswith("Past session context:")
    assert (len(sa), sb) == (helpers, []), (sa, sb)


def test_N1_three_searches_during_one_build_carry_the_note_once(tmp_path):
    result, starts = _run(tmp_path, {"n_vec": 100, "n_new": 300, "reading_mb": 512, "holds": [0], "at_hold": [2],
                                     "after": 1})
    assert len(result["replies"]) == 4
    assert sum("embedding helper" in reply for reply in result["replies"][:3]) == 1
    assert len(_notes(result)) == 1


def test_N2_a_note_left_untaken_when_the_build_ends_is_not_said_after_it():
    from synapt.recall.core import TranscriptIndex

    index = TranscriptIndex.__new__(TranscriptIndex)
    hold = threading.Event()
    index._embedding_build_thread = threading.Thread(target=hold.wait, args=(30,), daemon=True)
    index._embedding_build_thread.start()
    try:
        index._set_embedding_build_note("during")
        assert index.take_embedding_build_note() == "during"
        index._set_embedding_build_note("again")
    finally:
        hold.set()
        index._embedding_build_thread.join(30)
    assert index.take_embedding_build_note() is None


# --- the choice, in this process ------------------------------------------------------------------------------

@pytest.fixture
def shared(monkeypatch):
    child = emb.ChildEmbeddings(cmd=_FAKE)
    monkeypatch.setitem(emb._singleton_cache, True, (True, child))
    made = [child]
    yield made
    for provider in made:
        provider.close()


def _reading(monkeypatch, mb, calls=None):
    def reader():
        if calls is not None:
            calls.append(1)
        return None if mb is None else int(mb * MB)

    monkeypatch.setattr(emb, "available_memory_bytes", reader)


def test_R2b_with_the_searchs_helper_running_memory_for_one_starts_the_builds_own(shared, monkeypatch):
    _reading(monkeypatch, 3072)
    assert emb.get_build_embedding_provider() is shared[0]  # not loaded: room for two is asked
    assert "two helpers need" in emb.take_build_note()
    shared[0].embed(["x"])
    built = emb.get_build_embedding_provider()
    shared.append(built)
    assert built is not shared[0] and built._nice == emb.DEFAULT_BUILD_NICE
    assert emb.take_build_note() is None


def test_R3b_a_reader_that_raises_is_cannot_tell_so_the_build_shares(shared, monkeypatch):
    def broken():
        raise OSError("no such file")

    monkeypatch.setattr(emb, "available_memory_bytes", broken)
    assert emb.get_build_embedding_provider() is shared[0]
    assert "could not be read" in emb.take_build_note()


def test_R3c_a_platform_arm_that_raises_reads_as_cannot_tell(monkeypatch):
    def boom(*args, **kwargs):
        raise PermissionError("not allowed")

    for arm in ("_linux_available", "_darwin_available", "_windows_available"):
        monkeypatch.setattr(emb, arm, boom)
    assert emb.available_memory_bytes() is None


def test_H2_the_memory_commands_have_absolute_paths_and_a_time_limit():
    # macOS commands, so read by its rule on every system: Windows with Python 3.13 calls no path without a drive absolute.
    assert posixpath.isabs(emb._VM_STAT) and posixpath.isabs(emb._SYSCTL)
    assert 0 < emb._MEMORY_COMMAND_TIMEOUT_S < 60


def test_R4b_an_in_process_provider_never_reads_the_memory(monkeypatch):
    calls = []
    _reading(monkeypatch, 512, calls)

    class Plain:
        def embed(self, texts):
            return [[0.0] * 384 for _ in texts]

    plain = Plain()
    monkeypatch.setitem(emb._singleton_cache, True, (True, plain))
    assert emb.get_build_embedding_provider() is plain
    assert calls == []


def test_R5b_the_watch_reads_only_after_the_interval_on_the_held_clock(monkeypatch):
    clock = [100.0]
    monkeypatch.setattr(emb, "_clock", lambda: clock[0])
    calls = []
    _reading(monkeypatch, 512, calls)
    watch = emb.OwnChildWatch()
    clock[0] += emb.MEMORY_RECHECK_S - 0.001
    assert watch.short() is None and calls == []
    clock[0] += 0.001
    assert "below the 2.0 GB" in watch.short() and len(calls) == 1
    assert watch.short() is None and len(calls) == 1  # the next read waits a whole interval again


def test_the_floor_setting_reads_like_the_nice_setting(monkeypatch):
    assert emb.second_helper_min_bytes() == 2048 * MB
    monkeypatch.setenv("RECALL_EMBED_SECOND_HELPER_MIN_MB", "512")
    assert emb.second_helper_min_bytes() == 512 * MB
    monkeypatch.setenv("RECALL_EMBED_SECOND_HELPER_MIN_MB", "lots")
    assert emb.second_helper_min_bytes() == 2048 * MB


# --- R8 the readers -------------------------------------------------------------------------------------------

_MEMINFO = "MemTotal:        8000000 kB\nMemFree:          100000 kB\nMemAvailable:    3000000 kB\n"


def _write(folder, name, text):
    path = folder / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="ascii")
    return path


def test_R8_linux_reads_memavailable_with_no_cgroup_limit(tmp_path):
    meminfo = _write(tmp_path, "meminfo", _MEMINFO)
    assert emb._linux_available(str(meminfo), str(tmp_path / "cg")) == 3000000 * 1024


def test_R8_linux_cgroup_v2_limit_and_max(tmp_path):
    meminfo = _write(tmp_path, "meminfo", _MEMINFO)
    cg = tmp_path / "cg"
    _write(cg, "memory.max", f"{1024 * MB}\n")
    _write(cg, "memory.current", f"{700 * MB}\n")
    assert emb._linux_available(str(meminfo), str(cg)) == 324 * MB
    _write(cg, "memory.max", "max\n")
    assert emb._linux_available(str(meminfo), str(cg)) == 3000000 * 1024


def test_R8_linux_cgroup_v1_huge_limit_is_no_limit_and_a_real_one_counts(tmp_path):
    meminfo = _write(tmp_path, "meminfo", _MEMINFO)
    cg = tmp_path / "cg"
    _write(cg, "memory/memory.limit_in_bytes", "9223372036854771712\n")
    _write(cg, "memory/memory.usage_in_bytes", f"{100 * MB}\n")
    assert emb._linux_available(str(meminfo), str(cg)) == 3000000 * 1024
    _write(cg, "memory/memory.limit_in_bytes", f"{1024 * MB}\n")
    assert emb._linux_available(str(meminfo), str(cg)) == 924 * MB


def _command(tmp_path, name, text):
    """A stand-in for an absolute-path command that prints *text*."""
    if sys.platform == "win32":
        pytest.skip("the stand-in commands are POSIX scripts")
    words = _write(tmp_path, name + ".txt", text)
    script = _write(tmp_path, name, f"#!/bin/sh\nexec cat '{words}'\n")
    script.chmod(0o755)
    return str(script)


@pytest.mark.parametrize("page", [16384, 4096])
def test_R8_mac_vm_stat_free_inactive_speculative_by_page_size(tmp_path, page):
    vm = _command(tmp_path, "vm_stat", f"Mach Virtual Memory Statistics: (page size of {page} bytes)\n"
                                       "Pages free:                               1000.\n"
                                       "Pages active:                             9000.\n"
                                       "Pages inactive:                           2000.\n"
                                       "Pages speculative:                         500.\n")
    level = _command(tmp_path, "sysctl", "1\n")
    assert emb._darwin_available(vm_stat=vm, sysctl=level) == 3500 * page


def test_R8_mac_pressure_above_normal_reads_as_no_room(tmp_path):
    vm = _command(tmp_path, "vm_stat", "Mach Virtual Memory Statistics: (page size of 16384 bytes)\n"
                                       "Pages free: 100000.\nPages inactive: 100000.\n")
    level = _command(tmp_path, "sysctl", "4\n")
    assert emb._darwin_available(vm_stat=vm, sysctl=level) == 0


def test_R8_windows_reads_ullavailphys_from_globalmemorystatusex():
    seen = {}

    class Kernel32:
        def GlobalMemoryStatusEx(self, ref):
            status = ref._obj
            seen["length"] = status.dwLength
            status.ullAvailPhys = 5 * 1024 * MB
            return 1

    assert emb._windows_available(Kernel32()) == 5 * 1024 * MB
    assert seen["length"] == 64  # the size Windows checks: two DWORDs and seven 64-bit counts


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc/meminfo")
def test_R8_real_reading_on_linux():
    assert emb.available_memory_bytes() > 0


@pytest.mark.skipif(sys.platform != "darwin", reason="runs /usr/bin/vm_stat")
def test_R8_real_reading_on_a_mac():
    assert emb.available_memory_bytes() is not None


@pytest.mark.skipif(sys.platform != "win32", reason="calls GlobalMemoryStatusEx")
def test_R8_real_reading_on_windows():
    assert emb.available_memory_bytes() > 0


def test_H1_a_memory_command_that_hangs_is_cannot_tell_and_the_build_shares(tmp_path, shared, monkeypatch):
    if sys.platform == "win32":
        pytest.skip("the hanging command is a POSIX script")
    pidfile = tmp_path / "pids"
    hang = tmp_path / "hang"
    hang.write_text(f"#!/bin/sh\necho $$ >> '{pidfile}'\nexec sleep 600\n", encoding="ascii")
    hang.chmod(0o755)
    monkeypatch.setattr(emb, "available_memory_bytes",
                        lambda: emb._darwin_available(vm_stat=str(hang), sysctl=str(hang), timeout=1))
    got = []
    worker = threading.Thread(  # the note is kept per thread: take it in the thread that asked
        target=lambda: got.append((emb.get_build_embedding_provider(), emb.take_build_note())), daemon=True)
    worker.start()
    worker.join(120)
    hung = worker.is_alive()

    def pids():
        return [int(p) for p in pidfile.read_text().split()] if pidfile.exists() else []

    left = [pid for pid in pids() if _alive(pid)]
    for _ in range(10):  # a reader with no limit runs the next command once the last is killed: kill each one
        for pid in pids():
            _kill(pid)
        worker.join(5)
        if not worker.is_alive():
            break
    assert not hung, "the reader hung"
    assert got[0][0] is shared[0]
    assert "could not be read" in got[0][1]
    assert len(pids()) == 2 and left == []  # both commands killed at the limit, and waited for

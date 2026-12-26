"""On Windows, a read of CURRENT while another handle holds it as the switch does.

``os.replace`` opens the file it swaps with DELETE access. Python's ``open()`` asks without FILE_SHARE_DELETE,
so while such a handle is open the read is refused (a sharing violation, raised as errno 13). The handle here
is opened with ctypes the same way, before the read starts, and a timer thread closes it: the read must wait
for it, and a handle that is never closed in time must end in one plain sentence, not in the raw error."""

from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

import pytest

from synapt.recall import generations

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="holds a file through the Windows API")


class _Held:
    """CURRENT opened with DELETE access and every share, as the switch holds it, until closed."""

    def __init__(self, path: Path) -> None:
        import ctypes
        from ctypes import wintypes

        self._k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        self._k32.CreateFileW.argtypes = [
            wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID, wintypes.DWORD, wintypes.DWORD,
            wintypes.HANDLE,
        ]
        self._k32.CreateFileW.restype = wintypes.HANDLE
        self._k32.CloseHandle.argtypes = [wintypes.HANDLE]
        self._k32.CloseHandle.restype = wintypes.BOOL
        delete, share_all, open_existing = 0x00010000, 0x7, 3
        handle = self._k32.CreateFileW(str(path), delete, share_all, None, open_existing, 0, None)
        if handle is None or handle == wintypes.HANDLE(-1).value:
            raise ctypes.WinError(ctypes.get_last_error())
        self._handle = handle
        self._lock = threading.Lock()

    def close(self) -> None:
        with self._lock:
            if self._handle is not None:
                self._k32.CloseHandle(self._handle)
                self._handle = None


@pytest.fixture
def held(tmp_path):
    """held(after): CURRENT names gen-a and is held; a timer closes the handle *after* seconds from now."""
    made: list[tuple[_Held, threading.Timer]] = []

    def hold(after: float) -> Path:
        path = tmp_path / generations.CURRENT_FILENAME
        path.write_text("gen-a", encoding="utf-8")
        handle = _Held(path)
        # The control: while held, a plain read is refused, so the row below is a row about this refusal.
        with pytest.raises(PermissionError):
            path.read_text(encoding="utf-8")
        timer = threading.Timer(after, handle.close)
        made.append((handle, timer))
        timer.start()
        return path

    yield hold
    for handle, timer in made:
        timer.cancel()
        timer.join(5)
        handle.close()


def test_a_read_while_the_switch_holds_the_pointer_waits_for_it(tmp_path, held):
    held(0.05)
    assert generations.read_current_generation(tmp_path) == "gen-a"


def test_a_pointer_held_past_the_last_try_is_said_in_one_sentence(tmp_path, held):
    path = held(3.0)
    t0 = time.monotonic()
    with pytest.raises(PermissionError) as err:
        generations.read_current_generation(tmp_path)
    waited = time.monotonic() - t0
    assert str(err.value).startswith(f"could not read the index pointer {path} after ")
    assert "tries over" in str(err.value) and "Errno" not in str(err.value)
    assert waited >= 1.0, f"gave up after {waited:.2f} s"

"""Scan TEB+0x1808/+0x1810 of every thread in this process.

ntdll 26100.8875 RtlCleanUpTEBLangLists unconditionally RtlFreeHeap()s a
non-null [TEB+0x1810] when a thread exits. A pointer to arrow.dll static
data in that slot is therefore a deterministic predictor of the analyzer's
0xC0000374 crash at DuckDB connection.close().
"""
from __future__ import annotations

import ctypes
from ctypes import wintypes

ntdll = ctypes.WinDLL("ntdll")
kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

kernel32.GetCurrentThread.restype = wintypes.HANDLE
kernel32.GetCurrentProcessId.restype = wintypes.DWORD
kernel32.OpenThread.restype = wintypes.HANDLE
kernel32.OpenThread.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
kernel32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
kernel32.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
kernel32.GetModuleHandleW.restype = ctypes.c_void_p
kernel32.GetModuleHandleW.argtypes = [wintypes.LPCWSTR]
ntdll.NtQueryInformationThread.restype = ctypes.c_long
ntdll.NtQueryInformationThread.argtypes = [
    wintypes.HANDLE, ctypes.c_ulong, ctypes.c_void_p, ctypes.c_ulong, ctypes.c_void_p
]

TH32CS_SNAPTHREAD = 0x4
THREAD_QUERY_INFORMATION = 0x40


class THREAD_BASIC_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("ExitStatus", ctypes.c_long),
        ("TebBaseAddress", ctypes.c_void_p),
        ("UniqueProcess", ctypes.c_void_p),
        ("UniqueThread", ctypes.c_void_p),
        ("AffinityMask", ctypes.c_void_p),
        ("Priority", ctypes.c_long),
        ("BasePriority", ctypes.c_long),
    ]


class THREADENTRY32(ctypes.Structure):
    _fields_ = [
        ("dwSize", wintypes.DWORD),
        ("cntUsage", wintypes.DWORD),
        ("th32ThreadID", wintypes.DWORD),
        ("th32OwnerProcessID", wintypes.DWORD),
        ("tpBasePri", ctypes.c_long),
        ("tpDeltaPri", ctypes.c_long),
        ("dwFlags", wintypes.DWORD),
    ]


def module_range(name: str) -> tuple[int, int]:
    base = kernel32.GetModuleHandleW(name)
    if not base:
        return (0, 0)
    e_lfanew = ctypes.cast(base + 0x3C, ctypes.POINTER(ctypes.c_uint32)).contents.value
    size = ctypes.cast(base + e_lfanew + 0x50, ctypes.POINTER(ctypes.c_uint32)).contents.value
    return (base, base + size)


def _teb_of(handle: int) -> int | None:
    tbi = THREAD_BASIC_INFORMATION()
    status = ntdll.NtQueryInformationThread(
        handle, 0, ctypes.byref(tbi), ctypes.sizeof(tbi), None
    )
    if status != 0 or not tbi.TebBaseAddress:
        return None
    return tbi.TebBaseAddress


def _read_qword(address: int) -> int:
    return ctypes.cast(address, ctypes.POINTER(ctypes.c_uint64)).contents.value


def scan_all_threads() -> list[dict]:
    """Return slot values for every thread of the current process."""
    pid = kernel32.GetCurrentProcessId()
    snapshot = kernel32.CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0)
    results: list[dict] = []
    try:
        entry = THREADENTRY32()
        entry.dwSize = ctypes.sizeof(entry)
        ok = kernel32.Thread32First(snapshot, ctypes.byref(entry))
        while ok:
            if entry.th32OwnerProcessID == pid:
                handle = kernel32.OpenThread(
                    THREAD_QUERY_INFORMATION, False, entry.th32ThreadID
                )
                if handle:
                    teb = _teb_of(handle)
                    kernel32.CloseHandle(handle)
                    if teb:
                        results.append(
                            {
                                "tid": entry.th32ThreadID,
                                "teb": teb,
                                "slot1808": _read_qword(teb + 0x1808),
                                "slot1810": _read_qword(teb + 0x1810),
                            }
                        )
            ok = kernel32.Thread32Next(snapshot, ctypes.byref(entry))
    finally:
        kernel32.CloseHandle(snapshot)
    return results


def report(stage: str) -> bool:
    """Print any thread with a non-null 0x1810 slot. Returns True if poisoned."""
    arange = module_range("arrow.dll")
    poisoned = False
    rows = scan_all_threads()
    flagged = [r for r in rows if r["slot1810"] != 0 or r["slot1808"] != 0]
    print(f"[teb-scan:{stage}] {len(rows)} threads, {len(flagged)} with non-null slots", flush=True)
    for r in flagged:
        in_arrow = arange[0] <= r["slot1810"] < arange[1] if arange[0] else False
        tag = "  <-- ARROW.DLL STATIC: thread exit WILL crash" if in_arrow else ""
        print(
            f"  tid={r['tid']:#x} slot1808={r['slot1808']:#018x} "
            f"slot1810={r['slot1810']:#018x}{tag}",
            flush=True,
        )
        poisoned = poisoned or in_arrow
    return poisoned

"""Attach cdb to a process and set per-thread hardware write-watchpoints on
every thread's TEB+0x1810 (the slot ntdll fatally frees at thread exit).

On a hit: logs the writing instruction, module, and a 30-frame stack, then
continues execution. The target keeps running at full speed otherwise.

Usage: python watch_driver.py <pid> <logfile>
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import ctypes
from ctypes import wintypes

import teb_scan

def _find_cdb() -> str:
    import glob

    # WindowsApps denies enumeration to non-admin; resolve via Get-AppxPackage.
    try:
        location = subprocess.check_output(
            [
                "powershell.exe", "-NoProfile", "-Command",
                "(Get-AppxPackage Microsoft.WinDbg).InstallLocation",
            ],
            text=True,
        ).strip()
        if location:
            candidate = Path(location) / "amd64" / "cdb.exe"
            if candidate.is_file():
                return str(candidate)
    except (subprocess.CalledProcessError, OSError):
        pass
    for pattern in (
        r"C:\Program Files (x86)\Windows Kits\10\Debuggers\x64\cdb.exe",
        r"C:\Program Files\Windows Kits\10\Debuggers\x64\cdb.exe",
    ):
        candidates = sorted(glob.glob(pattern))
        if candidates:
            return candidates[-1]
    raise FileNotFoundError("cdb.exe not found; install WinDbg from the Store")


CDB = _find_cdb()

TH32CS_SNAPTHREAD = 0x4
THREAD_QUERY_INFORMATION = 0x40


def threads_of(pid: int) -> list[tuple[int, int]]:
    """Return (tid, teb) for every thread of the given pid."""
    k32 = teb_scan.kernel32
    snapshot = k32.CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0)
    out: list[tuple[int, int]] = []
    try:
        entry = teb_scan.THREADENTRY32()
        entry.dwSize = ctypes.sizeof(entry)
        ok = k32.Thread32First(snapshot, ctypes.byref(entry))
        while ok:
            if entry.th32OwnerProcessID == pid:
                handle = k32.OpenThread(THREAD_QUERY_INFORMATION, False, entry.th32ThreadID)
                if handle:
                    teb = teb_scan._teb_of(handle)
                    k32.CloseHandle(handle)
                    if teb:
                        out.append((entry.th32ThreadID, teb))
            ok = k32.Thread32Next(snapshot, ctypes.byref(entry))
    finally:
        k32.CloseHandle(snapshot)
    return out


def main() -> None:
    pid = int(sys.argv[1])
    logfile = sys.argv[2]
    threads = threads_of(pid)
    print(f"[driver] target pid={pid}: {len(threads)} threads", flush=True)

    hit_cmd = (
        '.echo ===WATCHPOINT HIT===; .echo --- thread ---; ~.; '
        '.echo --- writer instruction ---; ub @rip L4; u @rip L2; '
        '.echo --- stack ---; k 30; .echo ===END HIT===; gc'
    )
    script_lines = [f'.logopen "{logfile}"', ".echo driver attached"]
    # Enumerate threads inside cdb itself: a pre-attach snapshot races with
    # thread exit, and one dead TID aborts the whole command block ("Illegal
    # thread error") leaving the debuggee suspended. ~*e iterates only live
    # threads; ~. makes each ba thread-specific (one debug register each).
    script_lines.append(f'~*e ~. ba w8 @$teb+0x1810 "{hit_cmd}"')
    # NOTE: threads created after attach are not watched. All DuckDB workers
    # spawn at duckdb.connect() (store creation), so attaching after
    # store_created covers the entire thread class seen poisoned in the dump.
    script_lines.append("bl")
    script_lines.append(".echo watchpoints armed")
    script_lines.append("g")
    script_path = Path(logfile).with_suffix(".cdbscript")
    script_path.write_text("\n".join(script_lines), encoding="ascii")

    # -G: exit quietly when the debuggee terminates. stdin stays a held-open
    # pipe so an unexpected break never hits EOF (EOF => cdb quits => cdb
    # KILLS the debuggee; a held pipe just leaves it paused for inspection).
    proc = subprocess.Popen(
        [CDB, "-G", "-p", str(pid), "-c", f"$$><{script_path}"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        stdin=subprocess.PIPE,
    )
    print(f"[driver] cdb attached (cdb pid={proc.pid}), log: {logfile}", flush=True)
    proc.wait()
    print(f"[driver] cdb exited with {proc.returncode}", flush=True)


if __name__ == "__main__":
    main()

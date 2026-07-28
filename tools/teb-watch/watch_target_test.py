"""Validation target for the TEB watchpoint driver.

Creates a real DuckDB connection (spawning worker threads), then after a
delay a Python thread writes to ITS OWN TEB+0x1810 (simulating the poison
write), waits, restores 0 (so its exit doesn't crash the process), and
exits. The watchpoint driver attached to this process must log exactly one
hit with a stack showing python/ctypes frames.
"""
from __future__ import annotations

import ctypes
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import teb_scan

import duckdb


def poker() -> None:
    teb = teb_scan._teb_of(teb_scan.kernel32.GetCurrentThread())
    slot = ctypes.cast(teb + 0x1810, ctypes.POINTER(ctypes.c_uint64))
    print(f"[target] poker thread teb={teb:#x}, writing slot in 8s...", flush=True)
    time.sleep(8)
    slot.contents.value = 0xDEADBEEFCAFE0000
    print("[target] slot written", flush=True)
    time.sleep(4)
    slot.contents.value = 0
    print("[target] slot restored to 0, exiting thread", flush=True)


conn = duckdb.connect(":memory:")
conn.execute("SELECT count(*) FROM range(1000000)").fetchall()
print(f"[target] pid={teb_scan.kernel32.GetCurrentProcessId()} duckdb ready", flush=True)

t = threading.Thread(target=poker)
t.start()
t.join()
time.sleep(2)
conn.close()
print("[target] done, exiting", flush=True)

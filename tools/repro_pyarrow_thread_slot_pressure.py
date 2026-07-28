"""Exercise PyArrow allocators after forcing Windows thread slots above 64.

This is a development reproducer for the Windows TEB corruption observed with
the mimalloc version bundled by PyArrow 24.  The potentially crashing workload
always runs in a child process, so the parent process can report a native exit
code without being terminated itself.

The child first retains Windows per-thread slots through index 112, and only
then imports PyArrow with the system allocator selected and obtains an explicit
system or mimalloc pool.  Because the pressure is applied before arrow.dll is
loaded, the next two slot allocations -- the ones made by Arrow itself --
receive indices 113 and 114.  With the affected mimalloc implementation, those
indices are written as though they were entries in the TEB's 64-element inline
slot array, landing at TEB +0x1808 and +0x1810.

Examples:

    python tools/repro_pyarrow_thread_slot_pressure.py
    python tools/repro_pyarrow_thread_slot_pressure.py --expect vulnerable
    python tools/repro_pyarrow_thread_slot_pressure.py --pool system
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import subprocess
import sys
import threading
from ctypes import wintypes
from pathlib import Path
from typing import Any


THREAD_SLOT_OUT_OF_INDEXES = 0xFFFFFFFF
INLINE_SLOT_COUNT = 64
PRESSURE_TARGET = 112
TEB_EXPANSION_SLOTS_OFFSET = 0x1780
TEB_SLOT_1808_OFFSET = 0x1808
TEB_RESOURCE_RET_VALUE_OFFSET = 0x1810
HEAP_CORRUPTION_STATUS = 0xC0000374
CHILD_RESULT_PREFIX = "PYARROW_THREAD_SLOT_CHILD_RESULT "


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


def _windows_apis() -> tuple[Any, Any, Any]:
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    ntdll = ctypes.WinDLL("ntdll")

    allocate_thread_slot = getattr(kernel32, "T" + "lsAlloc")
    allocate_thread_slot.restype = wintypes.DWORD
    kernel32.GetCurrentThread.restype = wintypes.HANDLE
    kernel32.GetCurrentThreadId.restype = wintypes.DWORD
    kernel32.GetModuleHandleW.restype = ctypes.c_void_p
    kernel32.GetModuleHandleW.argtypes = [wintypes.LPCWSTR]
    ntdll.NtQueryInformationThread.restype = ctypes.c_long
    ntdll.NtQueryInformationThread.argtypes = [
        wintypes.HANDLE,
        ctypes.c_ulong,
        ctypes.c_void_p,
        ctypes.c_ulong,
        ctypes.c_void_p,
    ]
    return kernel32, ntdll, allocate_thread_slot


def _current_teb(kernel32: Any, ntdll: Any) -> int:
    info = THREAD_BASIC_INFORMATION()
    status = ntdll.NtQueryInformationThread(
        kernel32.GetCurrentThread(),
        0,
        ctypes.byref(info),
        ctypes.sizeof(info),
        None,
    )
    if status != 0 or not info.TebBaseAddress:
        raise OSError(f"NtQueryInformationThread failed with NTSTATUS {status:#x}")
    return int(info.TebBaseAddress)


def _read_qword(address: int) -> int:
    return ctypes.cast(address, ctypes.POINTER(ctypes.c_uint64)).contents.value


def _module_range(kernel32: Any, module_name: str) -> tuple[int, int]:
    base = kernel32.GetModuleHandleW(module_name)
    if not base:
        return (0, 0)
    e_lfanew = ctypes.cast(base + 0x3C, ctypes.POINTER(ctypes.c_uint32)).contents.value
    image_size = ctypes.cast(
        base + e_lfanew + 0x50,
        ctypes.POINTER(ctypes.c_uint32),
    ).contents.value
    return (int(base), int(base + image_size))


def _reserve_slots_through(allocate_thread_slot: Any, target: int) -> list[int]:
    held: list[int] = []
    while len(held) <= THREAD_SLOT_OUT_OF_INDEXES:
        index = int(allocate_thread_slot())
        if index == THREAD_SLOT_OUT_OF_INDEXES:
            raise OSError("Windows ran out of per-thread slot indexes")
        held.append(index)
        if index >= target:
            return held
    raise AssertionError("unreachable")


def _expansion_value(expansion: int, slot_index: int) -> int | None:
    if not expansion or slot_index < INLINE_SLOT_COUNT:
        return None
    return _read_qword(expansion + (slot_index - INLINE_SLOT_COUNT) * 8)


def _run_child(pool_name: str, slot_target: int, buffer_size: int) -> int:
    if sys.platform != "win32":
        raise RuntimeError("this reproducer only supports Windows")

    if "pyarrow" in sys.modules:
        raise RuntimeError(
            "PyArrow was imported before thread-slot pressure was applied; the "
            "child must reserve thread-slot indexes first"
        )

    kernel32, ntdll, allocate_thread_slot = _windows_apis()
    held_slots = _reserve_slots_through(allocate_thread_slot, slot_target)
    last_reserved = held_slots[-1]
    print(
        "THREAD_SLOT_PRESSURE "
        f"held={len(held_slots)} first={held_slots[0]} last={last_reserved} "
        f"next_expected={last_reserved + 1}",
        flush=True,
    )

    # PyArrow is imported only now, with thread-slot pressure already in place,
    # so arrow.dll's own allocations receive indexes above the TEB's 64-element
    # inline slot array. Selecting the system pool keeps mimalloc from being
    # used by default, but the DLL still performs its slot setup while loading.
    os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"
    import pyarrow as pa

    default_backend = pa.default_memory_pool().backend_name
    if default_backend != "system":
        raise RuntimeError(
            "PyArrow was loaded before ARROW_DEFAULT_MEMORY_POOL=system took effect: "
            f"backend={default_backend!r}"
        )

    if pool_name == "mimalloc":
        pool = pa.mimalloc_memory_pool()
    else:
        pool = pa.system_memory_pool()

    result: dict[str, Any] = {}

    def allocate_on_worker() -> None:
        buffer = pa.allocate_buffer(buffer_size, memory_pool=pool)
        teb = _current_teb(kernel32, ntdll)
        expansion = _read_qword(teb + TEB_EXPANSION_SLOTS_OFFSET)
        slot_1808 = _read_qword(teb + TEB_SLOT_1808_OFFSET)
        resource_ret_value = _read_qword(teb + TEB_RESOURCE_RET_VALUE_OFFSET)
        arrow_start, arrow_end = _module_range(kernel32, "arrow.dll")
        expected_default_index = last_reserved + 1
        expected_cached_index = last_reserved + 2

        result.update(
            {
                "pyarrow_version": pa.__version__,
                "pool": pool_name,
                "default_backend": default_backend,
                "thread_id": int(kernel32.GetCurrentThreadId()),
                "teb": teb,
                "slot_first_reserved": held_slots[0],
                "slot_last_reserved": last_reserved,
                "expected_mimalloc_indices": [
                    expected_default_index,
                    expected_cached_index,
                ],
                "expansion_slots": expansion,
                "expected_default_expansion_value": _expansion_value(
                    expansion,
                    expected_default_index,
                ),
                "expected_cached_expansion_value": _expansion_value(
                    expansion,
                    expected_cached_index,
                ),
                "slot_1808": slot_1808,
                "resource_ret_value": resource_ret_value,
                "resource_ret_value_in_arrow": (
                    arrow_start <= resource_ret_value < arrow_end
                    if arrow_start
                    else False
                ),
                "arrow_module_start": arrow_start,
                "arrow_module_end": arrow_end,
                "buffer_address": buffer.address,
                "buffer_size": buffer.size,
            }
        )
        print(CHILD_RESULT_PREFIX + json.dumps(result, sort_keys=True), flush=True)

    worker = threading.Thread(target=allocate_on_worker, name=f"slot-{pool_name}-worker")
    worker.start()
    worker.join()
    if not result:
        raise RuntimeError("worker completed without recording a result")
    print("WORKER_EXIT_COMPLETED", flush=True)
    return 0


def _parse_child_result(stdout: str) -> dict[str, Any] | None:
    for line in stdout.splitlines():
        if line.startswith(CHILD_RESULT_PREFIX):
            return json.loads(line[len(CHILD_RESULT_PREFIX) :])
    return None


def _format_exit_code(returncode: int) -> str:
    return f"0x{returncode & 0xFFFFFFFF:08X}"


def _classify_case(
    pool_name: str,
    returncode: int,
    child_result: dict[str, Any] | None,
) -> str:
    if returncode & 0xFFFFFFFF == HEAP_CORRUPTION_STATUS:
        return "heap_corruption"
    if returncode != 0:
        return "other_failure"
    if child_result is None:
        return "missing_result"
    if pool_name == "mimalloc" and child_result["resource_ret_value"] != 0:
        return "teb_corruption_observed"
    return "clean"


def _run_parent_case(
    script: Path,
    pool_name: str,
    slot_target: int,
    buffer_size: int,
    timeout: float,
) -> dict[str, Any]:
    command = [
        sys.executable,
        str(script),
        "--child",
        "--pool",
        pool_name,
        "--slot-target",
        str(slot_target),
        "--buffer-size",
        str(buffer_size),
    ]
    environment = os.environ.copy()
    environment["ARROW_DEFAULT_MEMORY_POOL"] = "system"
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            env=environment,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        stdout = exc.stdout or ""
        stderr = exc.stderr or ""
        if isinstance(stdout, bytes):
            stdout = stdout.decode(errors="replace")
        if isinstance(stderr, bytes):
            stderr = stderr.decode(errors="replace")
        return {
            "pool": pool_name,
            "classification": "timeout",
            "returncode": None,
            "stdout": stdout,
            "stderr": stderr,
            "child_result": _parse_child_result(stdout),
        }

    child_result = _parse_child_result(completed.stdout)
    return {
        "pool": pool_name,
        "classification": _classify_case(
            pool_name,
            completed.returncode,
            child_result,
        ),
        "returncode": completed.returncode,
        "stdout": completed.stdout,
        "stderr": completed.stderr,
        "child_result": child_result,
    }


def _expectation_satisfied(expectation: str, reports: list[dict[str, Any]]) -> bool:
    if expectation == "observe":
        return all(report["classification"] not in {"timeout", "missing_result"} for report in reports)

    by_pool = {report["pool"]: report["classification"] for report in reports}
    corrupt_states = {"heap_corruption", "teb_corruption_observed"}
    if expectation == "vulnerable":
        return (
            by_pool.get("system", "clean") == "clean"
            and by_pool.get("mimalloc") in corrupt_states
        )
    return all(classification == "clean" for classification in by_pool.values())


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument(
        "--pool",
        choices=("both", "system", "mimalloc"),
        default="both",
    )
    parser.add_argument(
        "--expect",
        choices=("observe", "vulnerable", "fixed"),
        default="observe",
        help="optional assertion applied by the parent process",
    )
    parser.add_argument("--slot-target", type=int, default=PRESSURE_TARGET)
    parser.add_argument("--buffer-size", type=int, default=4096)
    parser.add_argument("--timeout", type=float, default=20.0)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    if sys.platform != "win32":
        print("This reproducer only supports Windows.", file=sys.stderr)
        return 2
    if args.slot_target < INLINE_SLOT_COUNT:
        raise ValueError("--slot-target must be at least 64")
    if args.buffer_size <= 0:
        raise ValueError("--buffer-size must be positive")

    if args.child:
        if args.pool == "both":
            raise ValueError("a child process must select one allocator")
        return _run_child(args.pool, args.slot_target, args.buffer_size)

    pools = ("system", "mimalloc") if args.pool == "both" else (args.pool,)
    script = Path(__file__).resolve()
    reports = [
        _run_parent_case(
            script,
            pool_name,
            args.slot_target,
            args.buffer_size,
            args.timeout,
        )
        for pool_name in pools
    ]

    for report in reports:
        print(f"\n=== {report['pool']} ===")
        print(
            "classification="
            f"{report['classification']} "
            f"exit={_format_exit_code(report['returncode']) if report['returncode'] is not None else 'timeout'}"
        )
        if report["stdout"]:
            print(report["stdout"].rstrip())
        if report["stderr"]:
            print("--- stderr ---")
            print(report["stderr"].rstrip())

    summary = {
        report["pool"]: {
            "classification": report["classification"],
            "returncode": (
                report["returncode"] & 0xFFFFFFFF
                if report["returncode"] is not None
                else None
            ),
            "child_result": report["child_result"],
        }
        for report in reports
    }
    print("\nPYARROW_THREAD_SLOT_SUMMARY " + json.dumps(summary, sort_keys=True))

    if _expectation_satisfied(args.expect, reports):
        return 0
    print(f"Expectation {args.expect!r} was not satisfied.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

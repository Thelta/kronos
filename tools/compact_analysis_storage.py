"""Losslessly shrink an analysis directory in place.

* ``*.pipeline-trace.json`` -> ``*.pipeline-trace.json.gz``; the gzip file is
  decompressed and compared byte-for-byte before the original is removed.
* ``*.analysis.duckdb`` is rebuilt into a fresh file and every table's contents
  are compared before it replaces the original (see ``duckdb_compaction``).

Do not run this against a directory a batch is currently writing to.

    uv run python tools/compact_analysis_storage.py outputs/youtube/S89/analysis
"""

from __future__ import annotations

import argparse
import gzip
import os
from pathlib import Path
import shutil
import sys
import time
from uuid import uuid4

from kronos_analyzer.duckdb_compaction import compact_in_place


def gzip_trace(path: Path) -> tuple[int, int]:
    target = path.with_name(path.name + ".gz")
    if target.exists():
        raise FileExistsError(f"{target} already exists")
    staging = path.with_name(f".{target.name}.{uuid4().hex}.tmp")
    try:
        with path.open("rb") as source, gzip.GzipFile(
            staging, "wb", compresslevel=6, mtime=0
        ) as sink:
            shutil.copyfileobj(source, sink, length=1 << 22)
        _verify_gzip(path, staging)
        os.replace(staging, target)
    finally:
        staging.unlink(missing_ok=True)
    before = path.stat().st_size
    path.unlink()
    return before, target.stat().st_size


def _verify_gzip(original: Path, compressed: Path) -> None:
    with original.open("rb") as left, gzip.open(compressed, "rb") as right:
        while True:
            a = left.read(1 << 22)
            b = right.read(1 << 22)
            if a != b:
                raise RuntimeError(f"gzip round-trip mismatch for {original}")
            if not a:
                return


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("directory", type=Path)
    parser.add_argument("--skip-traces", action="store_true")
    parser.add_argument("--skip-duckdb", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    directory = args.directory.expanduser().resolve()
    jobs: list[tuple[str, Path]] = []
    if not args.skip_traces:
        jobs += [("trace", p) for p in sorted(directory.glob("*.pipeline-trace.json"))]
    if not args.skip_duckdb:
        jobs += [("duckdb", p) for p in sorted(directory.glob("*.analysis.duckdb"))]
    print(f"{len(jobs)} files in {directory}", flush=True)
    if args.dry_run:
        for kind, path in jobs:
            print(f"would compact {kind}: {path.name} ({path.stat().st_size / 2**20:.1f} MiB)")
        return 0

    totals = {"trace": [0, 0], "duckdb": [0, 0]}
    failures = 0
    for index, (kind, path) in enumerate(jobs, start=1):
        started = time.perf_counter()
        try:
            before, after = gzip_trace(path) if kind == "trace" else compact_in_place(path)
        except Exception as error:  # keep going; the original is untouched
            failures += 1
            print(f"[{index}/{len(jobs)}] FAILED {path.name}: {error!r}", flush=True)
            continue
        totals[kind][0] += before
        totals[kind][1] += after
        print(
            f"[{index}/{len(jobs)}] {kind} {path.name}: "
            f"{before / 2**20:.1f} -> {after / 2**20:.1f} MiB "
            f"in {time.perf_counter() - started:.1f}s",
            flush=True,
        )
    for kind, (before, after) in totals.items():
        if before:
            print(f"{kind}: {before / 2**30:.2f} -> {after / 2**30:.2f} GiB")
    print(f"failures: {failures}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())

"""Human-in-the-loop roster review (L2).

Three layers, one-way:

``L1``  per-video analysis ``.duckdb`` -- immutable, never written here.
``L2``  this package: append-only human decisions plus a snapshot of what each
        automated signal claimed at ingest time.
``L3``  derived statistics, regenerable from L1 + L2. Out of scope.

Phase 0 covers ingest and read-only review. ``truth`` / ``truth_member`` exist
in the schema but stay empty until phase 2.
"""

from __future__ import annotations

TOOL_VERSION = "roster-review-0"

__all__ = ["TOOL_VERSION"]

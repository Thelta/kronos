# Experimental gauge in the analyzer

Video analysis now runs the gauge alongside the existing cost classifier.
`RaidResult.cost_gauge_raw` and `frame_events.cost_gauge_raw` contain the
accepted **unrounded** estimator output. The SQL column is DOUBLE (float64),
and `scene_payload_json` also retains it. Existing `cost` behavior is unchanged.
No integer conversion, tenth rounding, temporal normalization, or substitution
from the badge classifier is applied to this new field. Missing/rejected
readings are NULL.

New databases use schema 10. Normalization preserves that version and the raw
column; readers still accept versions 5–9. Older databases are not rewritten
or backfilled automatically. Season ingestion accepts normalized schema 10.

## Lifetime and execution

The first acquisition waits for two valid battle-timer readings with a positive
countdown decrease. AUTO appearing, a first timer reading, or an unchanged timer
does not start acquisition. Waiting frames report `timer_not_advancing`.
Once countdown has been observed, missing/repeated timer readings do not block
cached reads or reacquisition. Team/scene and frame-size resets rearm this gate.

Acquisition uses existing frame OCR to locate AUTO, then the bounded native
template search to recover full widget bounds. The existing geometry finder
resolves the gauge lattice once. Both the template and full bar reader remain
available. Subsequent frames use cached bounds, pitch and capacity and run only
separator contrast validation and fill measurement. Endpoint support is logged
with `endpoint_check_enabled=false`, but does not reject a reading or increment
the cache failure count. The acquisition reader's endpoint scoring is unchanged.

The cache is cleared by the raid tracker's existing team-timer reset signal,
character-select/result boundaries, and frame-size changes. These are online
signals; final normalized team assignments are produced later. A brief missing
or hidden HUD produces NULL without invoking the full search. Twelve consecutive
failed validations/readings invalidate the cache; acquisition attempts are
limited to one per second until a new match succeeds. Pauses do not themselves
discard the cache.

Only the ordered reduction tracker owns a gauge tracker. The inference
preparation tracker has none, so gauge acquisition and reading are not duplicated.
Profiler span: `cost_gauge.read`. Per-frame evidence is stored under
`scene_diagnostics_json.cost_gauge`, including acquisition/cached method,
geometry, rejection reasons, fill/color confidence, and elapsed time.

Geometry is packaged in `data/cost_gauge.normal.experimental.json`; matching
and retry policy are in `CostGaugeTrackingConfig`. The native texture is packaged
with provenance. The standalone probes remain available for calibration.

## Validation and limits

Repeated reads of the two requested Desktop screenshots take roughly 1–2 ms
after acquisition, versus the previous 410–718 ms full search. Initial
acquisition remains about 0.65–0.77 seconds in this run. These are repeated
still-image measurements, not a completed real-video benchmark.

Tests cover acquisition reuse, missing HUD and retries, reset behavior,
prepare/reduce separation, changing fill with fixed geometry, raw-value DB
round-trip through finalization/normalization, and compatibility readers.

This remains the normal-layout experiment. It inherits the current geometry
reader's capacity/sign limitations; the washed 0012 frame still has weak color
evidence. Caching does not correct an initially mistaken capacity. Sustained
geometry changes can trigger reacquisition, but this is not an independent
capacity-change detector. Use diagnostics and the original cost column when
evaluating agreement before promoting the experimental output.

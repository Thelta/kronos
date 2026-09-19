# Single-frame flash experiment

This experiment is **off by default**. Add `--cost-gauge-flash-experiment` to
your `kronos-analyzer analyze-video` command to enable it for a new analysis.
The Python API accepts `analyze_video(..., cost_gauge_flash_experiment=True)`.
The setting survives the offline reducer's tracker cloning and applies to both
acquisition and cached reads. Geometry and postprocessing are unchanged.

Enabled runs store the selected unrounded measurement in `cost_gauge_raw`.
Gauge diagnostics record `flash_experiment_enabled` and nested `flash_experiment`
evidence including `baseline_raw_value`, the selection, and its reason. Existing
databases are not modified; regenerate into a new output directory to compare.

## What the pixels support

At 467.4 s and 1046.6 s in `samples/drumbarka1.mp4`, a broad orange glow extends
into empty gauge segments. The actual positive fill retains a blue/white core.
The ordinary reader mistakes the orange glow for both negative sign and fill.

The experiment evaluates a separate positive hypothesis from the blue channel
in three horizontal strips, requiring a bright prefix, a sharp local drop, and
agreement within 0.20 cost. It only substitutes when the baseline is negative
and its inferred orange boundary extends beyond this prefix. All other frames
retain the exact baseline result. Diagnostics retain both hypotheses and each
strip's measurements. This is a narrow color-channel experiment, not a
color-independent sign classifier.

## Replay results

Artifacts: `outputs/debug/drumbarka1/gauge_flash_experiment/replay/`.
`comparison.json` records every result; `comparison_1.jpg` through
`comparison_4.jpg` show crops, red baseline fronts, and green strip fronts.

| Frame / time | Baseline replay | Experiment |
|---|---:|---:|
| 28044 / 467.4 s | -2.2118 | +0.6205 |
| 62796 / 1046.6 s | -4.4375 | +3.1979 |

These replacements align with the surviving visible fill and clear neighbors.
They are not precisely labeled ground truth. JPEG replay can differ slightly
from the original decoded analysis frame; `stored_raw` and the same-image
baseline are recorded separately. Comparisons use the latter.

Of 38 replayed frames, exactly these two changed. Twelve neighboring positive
frames and 17 visually inspected orange negative frames were unchanged. The
negative controls are concentrated at 139.2–148.6 s, so this is not evidence
across many different negative battles. Seven automatically selected stable
negative candidates actually lacked a HUD (204.2–206.0 s and 500.8 s); they
also remained unchanged and **must not count as valid negative controls**.
HUD rejection is outside this experiment.

Single-call probe timings were approximately 1.2–3.1 ms after the first call
(15.6 ms including initialization). This includes the baseline read, excludes
image decoding, and is only an indicative local measurement.

Validation: `python -m pytest tests/test_cost_gauge_flash_experiment.py
tests/test_cost_bar_recognition.py -q` — 16 passed, 2 skipped, 28 subtests passed.
The new controls check surviving fill under orange glow, unchanged clear
positive/negative readings, and disagreement between strips.

## Reproduce and disable

```powershell
.venv\Scripts\python.exe tools/cost_gauge_flash_probe.py --db outputs/debug/drumbarka1/profile_ops_9/drumbarka1.analysis.duckdb --video samples/drumbarka1.mp4 --output outputs/debug/drumbarka1/gauge_flash_experiment/replay
```

The database opens read-only. The probe reads each frame independently using
that frame's saved geometry, with no temporal information in the reader.

To disable: omit `--cost-gauge-flash-experiment` (or set the Python argument to
`False`). This restores the baseline reader without deleting or reverting files.
The isolated experiment itself lives in these four files:

- `src/kronos_analyzer/cost_gauge_flash_experiment.py`
- `tools/cost_gauge_flash_probe.py`
- `tests/test_cost_gauge_flash_experiment.py`
- `docs/cost_gauge_flash_experiment.md`

Generated artifacts may be retained or removed independently. Do not reset any
existing files: the worktree contains unrelated work.

## Limits before promotion

Only two real flash failures were used for tuning. A blue/white flash over a
true negative could mimic a surviving positive core; this experiment cannot
rule that out. Completely clipped pixels cannot recover sign. Blue-channel
thresholds need validation across brightness, capture settings, and resolutions.
Existing positive-magnitude failures and bad cached geometry are not addressed.
Unqualified conflicting evidence retains the baseline, even if it is wrong.
Do not treat acceptance/confidence as proof of correctness or use this evidence
to replace the planned postprocessing. Broader held-out flash/negative footage
is required before promotion.

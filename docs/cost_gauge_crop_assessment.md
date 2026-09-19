# AUTO-anchored normal gauge probe

## Correction: native texture and runtime sizing verified

The initial observations below describe the OLD failed mapping. The config has
now been corrected. Full findings, formulas, runtime disassembly interpretation,
and six-frame results are in `docs/cost_gauge_native_geometry.md`.

The 284 x 134 dimensions belong to the complete Auto widget, including transparent
texture margins. Do not calibrate them against the visible white button bounds.
The visible segmented bar is 40 UI units tall, not the 22-unit ThumbProgress
widget. Use the new native-texture probe for calibration; the old example below
deliberately preserves the failed visible-silhouette experiment.

The supplied prefab mapping is implemented in
`config/cost_gauge.normal.experimental.json` and
`src/kronos_analyzer/cost_gauge_localization.py`. It has not been enabled in
the analyzer. Gauge geometry and the OCR-to-artwork calibration are separate.
The uncalibrated sample deliberately rejects OCR input until a multiplier is
provided. Coordinates passed to the probe are source-pixel **XYXY**, not XYWH.

Run a probe with an independently annotated AUTO artwork rectangle:

```powershell
.venv\Scripts\python.exe tools/cost_gauge_crop_probe.py --image samples/frames/raid_01.png --calibrate-artwork 2282 1288 2496 1376 --output outputs/cost_gauge_probe/raid_01
```

With no explicit AUTO box the probe runs CPU RapidOCR through `OCREngine`.
Use `--auto-ocr LEFT TOP RIGHT BOTTOM` to replay a saved OCR box, or
`--auto-artwork LEFT TOP RIGHT BOTTOM` to bypass OCR and test the prefab
mapping directly. Calibration is saved in the report, not silently persisted
to the layout. A calibrated layout JSON can be supplied with `--layout`.

Outputs are `report.json`, `overlay.jpg`, and (for in-bounds proposals)
`crop.png`. Cyan marks the input box, magenta the artwork annotation, yellow
the exact prefab widget, orange the padded reader crop, and green the reader
fit. Proposal `accepted` means only that the crop is calibrated and in bounds;
it does **not** assert that the visible gauge is completely contained. Reader
acceptance is reported separately. There is no change to production cost.

## Initial observations, 2026-09-07

Artwork boxes below are approximate manual bounds of the visible button,
not extracted native asset bounds. Transparent padding, shadows, artwork
definition, or layout differences could affect the comparison.

| Frame | Resolution | Visible AUTO artwork XYXY | OCR width multiplier | Height-scale / width-scale |
|---|---|---|---|---|
| raid_01.png | 2560 × 1440 | 2282, 1288, 2496, 1376 | 1.4175 | 0.8715 |
| aaaa2.png | 747 × 451 | 661, 413, 745, 447 | 1.4237 | 0.8579 |

The width measurements suggest **1.42 as a provisional OCR-to-visible-artwork
multiplier**, with small center offsets. This is two frames, not validation
across aspect ratios or capacities. The height consistency check fails to
match unity by about 13–14%; the measured visible box is not yet established
as equivalent to the prefab's full artwork rectangle.

On raid_01 the supplied formula predicts approximately
`(1712.35, 1347.89, 2269.51, 1364.45)`. The manually observed gauge extends
roughly from x=1634 to x=2252 and y=1342 to y=1374. Even the padded crop
begins at x=1703 and omits the leftmost segment. The experimental reader
nevertheless accepts a 10-capacity fit and returns 3.0. On aaaa2 it also
accepts a truncated proposal, returning 7.2 while the displayed badge is 8.
Integer badge readings are visual observations, not exact fractional labels.

This is an actual false acceptance on a partial gauge despite the existing
synthetic clipped-end test. Agreement on one frame is not sufficient crop
validation. Do not tune the OCR multiplier to hide this mismatch: that would
conflate artwork measurement with gauge geometry.

Next: establish which visible/asset rectangle corresponds to the supplied
284 × 134 artwork; verify the normal layout against full frame annotations;
then add complete-endpoint validation and compare experimental readings with
the production path on the same frames. Other capacities need separately
verified geometry. Current-frame evidence is needed before any tracking is
allowed to reuse a crop.

Validation: five pure-Python localization tests passed. The existing bar
reader suite passed 13 tests with two external calibration tests skipped.

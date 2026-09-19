# Auto-relative cost gauge: corrected geometry

## Current default: OCR

`cost_gauge_native_probe.py` now defaults to OCR. Native template registration
is preserved but runs only with `--localization template`. The default does
not load the texture or run the template scale search, even if old commands
still supply template arguments. Use `--auto-ocr L T R B` to reuse an existing
OCR box without another OCR pass; otherwise the probe obtains AUTO via
`OCREngine`. Missing OCR produces an explicit failure, with no template fallback.

```powershell
.venv\Scripts\python.exe tools/cost_gauge_native_probe.py --image samples/frames/aaaa2.png --output outputs/cost_gauge_ocr_default/aaaa2
```

The shared experimental layout now contains the mean calibration from the
saved raid_01 and aaaa2 **actual OCR** boxes and registered full widgets:
width multiplier 1.5645967506, center offsets (-1.8651981589, -1.1592541453)
in prefab units. This replaces the unset calibration below. It remains a
provisional two-frame calibration, not a per-frame template fit. The corrected
gauge geometry is unchanged. Production analyzer integration remains separate.

The existing benchmark records substantial gauge-reader time as well as
template-search time; disabling template search does not remove reader cost.

The original formula failed because it used the visible Auto silhouette as the
full texture widget and used ThumbProgress's 740 x 22 widget as the visible bar.
Native texture registration and inspection of the compiled client resolve both.
Only the experimental config/probes are changed. Production analyzer integration
and correction of the reader's partial-bar false acceptance are not part of this change.

## Auto texture

JP revision: `r95_1pjjwb27x4peoufj5iyn`.

UIBattle prefab bundle:
`UpdatePatch_v7_Prologue_000/prologgroup-assets-_mx-addressableasset-ui-_mxprolog-2025-07-02_assets_all_2878982872.bundle`.
AutoBtn_NonActive's mTexture is external file 7, path ID `-6933460399878044656`.
The external serialized file is `CAB-3a62511817b825165872d2be775bd87f`, located in
`FullPatch_Prologue_000/prologdepengroup-assets-_mx-addressableasset-uis-_mxprolog-2025-07-02_assets_all_3859671780.bundle`.

The resolved texture is **Ingame_Auto_Off, 256 x 128 RGBA**. Its image is drawn
into a **284 x 134** center-pivot widget under a **1.0008001** scale transform.
Its nonzero-alpha bounds are `(11,0)-(248,119)`; at alpha >=128 they are
`(12,14)-(243,116)`. Faint shadows and compression make a silhouette annotation
threshold-dependent. Neither rectangle is the full widget.

Extracted PNG: `outputs/cost_gauge_native_probe/auto_native.png`.
SHA256: `2517d52954c98e34c826536ac3392911370bb4c1dc0b060f55908a83cb581518`.

The probe resizes the native texture to the widget proportions and matches an
interior text patch. Only Auto pixels determine the fit. The resulting full
widget may extend outside the recording even when its text is visible; no frame
edge is substituted for the widget boundary.

For the two original OCR boxes, the resulting **OCR-to-full-widget width ratios
are 1.5699 and 1.5593**, rather than the old 1.42 visible-silhouette ratio. These
two values are measurements, not a universal OCR constant. Their mean is now the
default OCR calibration described above. Probe calibration_anchor_kind indicates
whether the recorded multiplier is for actual OCR or the native interior patch;
do not reuse a native-interior multiplier as an OCR multiplier.

## Segments and runtime capacity

Normal right layout: Gauge transform X=-263.40015; its Table is X=-787,Y=68.
Thus Table origin relative to BottomSkill_R is **(-1050.40015,68)**.
Padding is (2,0). Original segment widgets are 70 x 40, left-center pivot;
first two X positions are 2 and 76. Front fill widgets are 66 x 36 at X=2.
The segment background and foreground both have inclineAngle=10 degrees.

Inspected the local matching PC binary `D:/ba-repo/jp/BlueArchiveGameFiles/files/GameAssembly.dll`
using the `1.72.452186/dumps/dump.cs` address map:

- UISkillCostGauge.ResizeCostMax: `0x18223A590–0x18223A980`.
- Delayed table reposition coroutine: `0x182229510–0x1822295E0`.
- UIBattleCostGaugeSegment.SetWidth: `0x180F29F20–0x180F29FD0`.
- UIBasicSprite.SimpleIncline: `0x181EFBFB0–0x181EFC1C0`.
- UIBasicSprite.SlicedIncline: `0x181EFCFA0–0x181EFD4F0`.

ResizeCostMax caches initial area = original segment count * (width + 2*padding)
= 10 * (70+4) = **740**. For capacity C, its sizing is equivalent to:

```python
n = ceil(C)
whole = floor(C)
segment_width = round_to_even((740 - 4*n) / C)
partial_width = round_to_even(segment_width * (C - whole))
table_scale_x = 740 / (segment_width*C + 4*n)
# Set full and partial widths, then reposition the table on the following frame.
```

| Capacity | Full segment width | Last partial width | Table X scale |
| --- | ---: | ---: | ---: |
| 10 | 70 | none | 1 |
| 10.5 | 66 | 33 | 740/737 |
| 11 | 63 | none | 740/737 |

Extra capacity compresses the segments into the original area. It does not
extend the bar leftward by one original-width segment. The small corrective
table scaling compensates for integer widths. The runtime trace is from the
PC client; the Android bundle's dimensions and inspected recordings agree,
but this does not prove every client version uses identical code.

Inclination shears bottom vertices left and top vertices right by
`tan(10 degrees) * height/2`, approximately **3.52654 units** at height 40.
Use the 740-unit allocation plus inclination as a capacity-independent crop
envelope, rather than claiming it is the exact alpha silhouette. Extra crop
padding (4 horizontal, 3 vertical units) accommodates rasterization, template
rounding, and the small capacity-dependent table scale correction.

## Corrected crop equation

Given FULL registered Auto widget center `(cx,cy)` and width `aw`, screen Y down:

```python
s = aw / (284 * 1.0008001)
left   = cx - 903.6267596141693 * s
top    = cy + 12.099976 * s
right  = left + 747.0530792283386 * s
bottom = top + 40 * s

# Actual reader crop, rounded outward:
x1, y1 = floor(left - 4*s), floor(top - 3*s)
x2, y2 = ceil(right + 4*s), ceil(bottom + 3*s)
```

This includes the gauge and a small surrounding margin, but excludes Auto,
skill portraits and the COST badge. Normal right-side layout only. The common
parent anchor cancels out of the relative transform. Arbitrarily stretched
recordings require separate X/Y registration; the current probe assumes a
uniform UI scale (after applying the texture-to-widget aspect conversion).

## Validation

Probe: `tools/cost_gauge_native_probe.py`. Example:

```powershell
.venv/Scripts/python.exe tools/cost_gauge_native_probe.py --image samples/frames/raid_01.png --texture outputs/cost_gauge_native_probe/auto_native.png --output outputs/cost_gauge_native_probe/verified/raid_01 --search 2200 1220 2560 1440 --scale-range 0.7 0.95
```

Search rectangles only bound the Auto registration experiment. They are not
gauge crop coordinates or a production Auto locator. The default minimum match
score of 0.85 is a probe rejection threshold, not a calibrated detection guarantee.

| Frame | Resolution | Auto match score | Reader crop XYXY | Reader value |
| --- | --- | ---: | --- | ---: |
| raid_01 | 2560x1440 | .972 | 1631,1339,2262,1378 | 3.8 |
| aaaa2 | 747x451 | .967 | 409,432,654,448 | 8.3 |
| aaaa | 1920x1080 | .991 | 1246,939,1728,969 | 8.3 |
| ree | 1331x631 | .970 | 852,603,1199,625 | 2.1 |
| test | 1505x706 | .967 | 960,677,1351,701 | 2.1 |
| mpv-shot0006 | 1920x1080 | .993 | 1077,837,1509,864 | -1.0 |

Visually inspected all six overlays: both ends and every visible segment are
included. Combined image: `outputs/cost_gauge_native_probe/verified/contact.jpg`.
The reader outputs are not exact fractional ground-truth labels. In particular,
agreement with the integer badge is only a sanity check. Reader endpoint false
acceptance remains a separate issue; it was not used to establish the crops.

The sample collection includes borders, scaled/cropped recordings and different
frame aspect ratios, but is not an exhaustive device/aspect-ratio test. Auto On
and Left layout have not been validated by this native-Off probe.

Tests: `python -m unittest tests.test_cost_gauge_localization tests.test_cost_bar_recognition -q`:
21 run, 19 passed, 2 optional external calibration tests skipped. The canvas-size
unit test checks coordinate invariance only; it is not evidence about game layout.

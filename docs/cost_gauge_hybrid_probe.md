# OCR-guided local AUTO matching experiment

Run the two requested screenshots with fresh OCR:

```powershell
.venv\Scripts\python.exe tools/cost_gauge_hybrid_probe.py --images C:\Users\atilh\Desktop\mpv-shot0013.jpg C:\Users\atilh\Desktop\mpv-shot0012.jpg --output outputs/cost_gauge_hybrid_probe --runs 5
```

The probe estimates scale from OCR height, pads the OCR rectangle by 0.55 OCR
heights on each side, and searches native AUTO interior templates at 13 coarse
scales. It refines the top two peaks and then searches within three widget
pixels of the best scale. Only AUTO pixels determine registration. Geometry
uses the existing corrected normal-gauge config. The original template probe
and default OCR-only path remain unchanged.

These search constants are experimental settings in the standalone probe, not
production layout policy. A failed OCR acquisition has no template fallback.
Both tested frames use the same settings without manual search rectangles.

## Results, 2026-09-07

Median of five timed runs after one warmup per stage, 12 OpenCV threads;
localization includes geometry resolution but excludes OCR and file I/O.
The dense control uses the **same** OCR-derived search region and scale range.

| Screenshot | Hybrid localization | Dense local control | Scales hybrid/dense | Reader output | Reader time |
|---|---:|---:|---:|---:|---:|
| mpv-shot0013 | 18.33 ms | 53.75 ms | 32 / 107 | 3.5 | 410.03 ms |
| mpv-shot0012 | 18.83 ms | 88.15 ms | 33 / 156 | 7.5 | 718.46 ms |

Hybrid and dense matching recovered identical full AUTO widgets on both:
`(1298,998,1436,1063)` and `(1730,971,1915,1058)`, respectively. These also
match the previously saved native-template results. AUTO match scores were
0.9637 and 0.9866. Visual inspection confirms the proposed crop alignment;
the shortcut included in OCR's `A AUTO` on 0013 no longer inflates the widget.

This validates localization on two screenshots, not fractional cost accuracy.
The reader still reports capacity 10 for both; 0012 has very weak fill-color
evidence (color confidence about 0.077). Agreement with previous template
readings is not independent ground truth or a capacity validation.

Fresh full-frame CPU OCR took 1.86 and 2.14 seconds, separately from the timings
above, excluding engine startup. Analyzer use should reuse its existing OCR
results. The reader remains the larger incremental cost after OCR. No video
tracking, production integration, or generalization to other layouts is claimed.

Artifacts: per-frame `detail.png`, `overlay.jpg`, `crop.png`, and `report.json`
under `outputs/cost_gauge_hybrid_probe`; combined `benchmark.json` includes
OCR lines and both matching strategies. Overlay colors: cyan OCR, blue search
region, magenta recovered full widget, yellow padded gauge crop.

The eight existing gauge localization/probe-mode tests also pass.

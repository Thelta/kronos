# Brief: burst sampling as a post-analysis pass

Paste this into a new Claude Code session in `F:\projects\kronos` (same folder, no worktree — it depends on uncommitted native-state and brightness work).

---

Refactor burst sampling in F:\projects\kronos from an in-decode, brightness-triggered sampler into a post-analysis pass. Do NOT commit (the working tree has many uncommitted changes that this depends on). Read AGENTS.md first (config-driven parameters, lazy heavy imports, small pure tests). Leave `src/kronos_analyzer/skill_card_use_inference.py` alone.

## Spec
1. Run the normal analysis at the base rate (5 fps) with NO live burst sampling.
2. When the base pass has fully finished and its work queue has drained, compute dim ends from the stored per-frame brightness and queue a second batch of frames.
3. For each dim end on a raid scene: analyze extra frames at 20 fps covering 600 ms of in-game time after the dim end. Never add frames on non-raid scenes (pause, notification, menus, result, character select, fades).
4. Extra frames go through the same per-frame pipeline (OCR/scene, skill YOLO+recognition, cost) and are stored like base frames with `sampling_reason = 'burst'`.

## What exists today
- `src/kronos_analyzer/burst_sampling.py`: `BrightnessDipDetector`, `AdaptiveFrameSampler`, `frame_luma()`, plus AUTO-button goldness helpers (keep those). `BurstSamplingConfig` in `src/kronos_analyzer/config.py`.
- `src/kronos_analyzer/offline_analyzer.py`, `_run_or_restore_mobile_pass`, `decode()`: reads every frame, computes `frame_luma`, feeds `AdaptiveFrameSampler`, and sends `(frame_index, video_time_ms, luma, auto_goldness)` for every decoded frame to `analysis_store.record_frame_luma` (table `frame_luma`). Keep that recording as is.
- Known problem (CCD session "Skill card detection during burst recognition"): the live sampler can't see the scene; a pause menu opening during a held card looks like a dim ending, so ~36% of burst frames landed on the pause screen. Windows opened ~every 3.3 s, about half not real uses.

## Measured guidance (6wAdicaJYZs, current inference)
- Live burst: 10,649 frames, ~365 s, 186/191 matched, 5 missed, 1 extra. No burst (5 fps): 7,456 frames, 248 s, 184/191. Steady 7 fps without burst: 177/191 — the inference is sensitive to frame spacing.
- Burst-only uses sit 0.03–0.22 s after the dim end; the slot goes blank ~0.2 s after a use (90% within 0.4 s). Simulated 300–500 ms windows scored like 1 s.

## Dim ends (offline)
- Use `frame_luma` (every frame). Dim = luma ≥ ~10 below the normal level; measure the normal level from non-pause, non-dim frames on both sides (a backward-only level was poisoned by a bright PAUSE menu and stuck at ~105). `outputs/reanalysis-luma/work/release_check_full_v4.py` has a working offline detector to borrow ideas from.
- Pause: the PAUSE menu is bright; ignore dim ends caused by pause opening/closing. Use base-pass scenes (`raid_pause`, `raid_notification`) and the battle timer (frozen when paused, ~0.2x while a card is held). Measure the 600 ms in game time; only frames whose nearest base-pass scene is `raid`.

## Done means
- One analysis DB from base + post pass (schema unchanged unless unavoidable — say why).
- Post-pass parameters in config.
- Pure tests for dim-end detection and window planning (pause-opening case, non-raid case).
- Full suite passes except two known failures (`test_cost_gauge_tracker.py::test_database_preserves_raw_double_through_normalization_and_reload`, `test_model.py::ModelTests::test_skill_model_forward_with_empty_head`): `./.venv/Scripts/python.exe -m pytest -q tests/ -p no:cacheprovider --ignore=tests/test_cost_label_recovery.py`
- Verify on 6wAdicaJYZs (background, ~5–8 min):
  `./.venv/Scripts/kronos-analyzer.exe analyze-video --input outputs/youtube/S89/videos/6wAdicaJYZs.mp4 --output outputs/reanalysis-postburst/6wAdicaJYZs --raid-boss "The Library of Lore: Drumbarka" --raid-skill-yolo-model outputs/yolo.onnx --raid-skill-model outputs/kronos_skill_arcface_native.onnx --raid-skill-cache F:/kronos-training/skill_canonical_native/skill_embeddings.duckdb --battle-cost-model outputs/cost2.onnx`
- Score: copy `outputs/roster-review/S89.duckdb` to a work folder (never write the original), `kronos-analyzer review-ingest --corpus <analysis> --store <copy>`, export with `outputs/reanalysis-native/work/export_variant.py --analysis <analysis> --store <copy> --output <dir>/S89/season.duckdb`, then `./.venv/Scripts/python.exe tools/score_skill_uses.py --truth C:/Users/atilh/Downloads/reviewed-export/S89/season.duckdb --candidate postburst=<dir>/S89/season.duckdb --candidate current=outputs/reanalysis-native/work/step-final2/S89/season.duckdb --video-id 6wAdicaJYZs --details`. Never write to `C:/Users/atilh/Downloads/`.
- Report frames, wall time, burst frames on non-raid scenes (should be 0), and the score vs 186/5/1. If it drops, list which uses changed instead of tuning the inference.

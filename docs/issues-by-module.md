# Issues by module

Updated: 2026-09-23. Documentation only; no cleanup, data migration or fixes were performed for this summary.

Status lines marked **(2026-10-30)** were checked against the code on that date. They say whether a code path exists; they do not replay the historical examples unless a test or run is named.

Storage source task re-read on 2026-10-05: the measurements and temporary-copy
verification below match its recorded results. This is not a fresh storage audit
or a revalidation of the implementation status of other modules.

This is the module-level index for the [detailed investigation](roster-and-skill-inference-investigation.md) and [fix list](fix-list.md). Confirmed findings refer to the artifacts and code inspected at the time. Later implementation changes are distinguished from verified fixes on those examples.

## 1. Analysis storage and profiling

**New item: reduce analysis storage without losing evidence.**

Source: task **Reduce YouTube analysis storage**, ID `01a0cee4-a7f4-7540-b68c-ada989a041a2`, inspected on 2026-09-23. That task audited all 186 analyses in `outputs/youtube/S89/analysis`.

| Component | Measured size | Finding / proposed action |
|---|---:|---|
| Performance trace JSON | 13.80 GiB | Three samples compressed by about 91%; gzip could save approximately 12.5 GiB. |
| DuckDB analysis artifacts | 11.41 GiB | Reported 3.49 GiB of unused blocks. Two temporary rebuild trials saved 37% and 48%, with all table contents verified equal. |
| SQLite evidence databases | 3.04 GiB | No free pages reported; retain this evidence. |
| Other files | About 0.07 GiB | Negligible relative to the above. |

Combined compression and compaction could plausibly reduce about 28.3 GiB to roughly 12 GiB. This is an estimate, not a measured full-corpus result. Originals were unchanged in the source task.

Work to plan:

- Compress existing performance traces losslessly and establish retention/default profiling policy. Omit `--pipeline-profile` for routine runs unless profiling is needed; preserve useful summaries.
- Rebuild DuckDB artifacts into fresh files to reclaim space. The source task found that plain whole-database copying encountered foreign-key ordering trouble; successful trials copied schema first and loaded tables in dependency order.
- Validate every table's contents and preserve schema, constraints, metadata and readers before replacing originals. Row counts alone are insufficient verification.
- Check trace-reader compatibility with compression. Do not treat embeddings, OCR diagnostics, rejected candidates or SQLite evidence as disposable merely because they are large.

Primary modules: `pipeline_profiler.py`, `analysis_store.py`, evidence/checkpoint storage, and future maintenance tooling.

**Status (2026-10-06): fixed and applied to S89.**

- Cause of the dead space: incremental 512-row flushes plus checkpoints rewrite partial row groups and string overflow blocks, and DuckDB never shrinks the file. `duckdb_compaction.py` rebuilds into a fresh file (schema in FK order, then views). It compares column types and runs `EXCEPT ALL` both ways on every table before replacing the original. `VideoAnalysisStore.finalize` and recovery now compact before promotion and keep the uncompacted artifact if compaction fails.
- Traces are now written as `.pipeline-trace.json.gz`; summaries stay plain JSON.
- `tools/compact_analysis_storage.py` was run on all 186 S89 analyses with 0 failures. Traces went 13.80 → 1.24 GiB and DuckDB 11.41 → 6.88 GiB, leaving about 12 GiB in the directory including SQLite evidence. Each gzip was verified byte-for-byte before the original was removed.
- The slow "DB write" during analysis was normalization (median 44 s, max 161 s per video), not frame writes. DuckDB 1.5.4's `executemany` retries `import pandas` for every bound value (pandas is not installed). Bulk inserts now go through Arrow: median-file normalization dropped from 68 s to 2.7 s, with identical timer and segment tables.

## 2. Scene classification and formation extraction

| Problem | Evidence / example | Status |
|---|---|---|
| Loading tips and menus classified as raid | `cmmmmAZ3nbk`; `6wAdicaJYZs` at 11:18.6 and 15:14.0 | **(2026-10-30)** Implemented: `loading_tip` and `battle_select` blocker rules in `data/scene_definitions.json` win over raid keywords (`scene_detection.py`). Examples not replayed. |
| Ineligible formation accepted | `参加不可` is stripped as name-region noise, without team-level exclusion in inspected paths | **(2026-10-30)** Implemented: per-slot eligibility from configured `ineligible_badge_texts` (`character_select.py`), squads with the badge are excluded from the deployed run (`formation_frames.py`), and review counts the dropped frames. |
| Character-select popups obscure required anchors | Starting-card-order popup can hide anchors/STRIKER while leaving some students visible | **(2026-10-30)** Implemented: OCR lines inside a recognised dialog panel are masked and the panel is treated as a hidden region (`detect_dialog_overlay`). Original popup frames not replayed. |
| Niko missing from L1 formation | Niko exists in identity data | Reported pattern; no specific failing frame reproduced yet. |

Primary modules: scene configuration/classification, `character_select.py`, `name_normalization.py`. Keep keywords and normalized regions in configuration.

## 3. Team, run and sequence segmentation

- **False teams:** menu/tip frames after results can start new segments. `cmmmmAZ3nbk` has a spurious 4:48.2–4:53.0 segment. `6wAdicaJYZs` has short non-gameplay segments mixed with real teams.
- **Restart versus new team:** `cxo1VVQygas` restarts the same team around 4:24.6; timer confirmation at 4:29.0 creates an extra team. Preserve roster identity while representing a new run and resetting run-specific timing/damage. **(2026-10-30) Still open:** no restart handling found in normalization.
- **Old formation reuse:** review evidence can attach the last preceding character-select episode to an unrelated later segment. In `cmmmmAZ3nbk`, the false middle segment inherits the first team's formation.
- **Missing formation screens:** preserve gameplay evidence and explicitly mark missing roster evidence; videos may omit character select. Do not enforce a formation prerequisite by silently deleting real gameplay.

Primary modules: `phase_normalization.py`, `raid_timer_normalization.py`, `analysis_normalization.py`, `roster_review/evidence.py`, sequence handling. These are confirmed historical findings; their examples need replay after boundary changes.

## 4. Roster sources and team association

- **Count mismatch disables association:** two correctly parsed description teams versus three video segments in `cmmmmAZ3nbk`; six correctly reconstructed thumbnail teams versus seven segments in `cxo1VVQygas`. Upstream segmentation causes these particular failures. **(2026-10-30)** Thumbnails no longer need equal counts: each segment takes its closest thumbnail team, so `cxo1VVQygas` pairs all 7 segments (its restarted team covers two). Descriptions use the same rule in `description_signal`: `cmmmmAZ3nbk` now attaches its first team to segment 1, leaves the 288-frame segment 2 unassigned (no evidence), and flags segment 3 as `multiple_teams` because both listed teams appear in it, which points at a merged segment.
- **Thumbnail reading order:** `kNQFLbnrI_I` has printed order down columns, whereas row-first assignment produces 1/2/4/3/5. Equal counts do not prove correct ordering. **(2026-10-30) Fixed:** each segment takes the thumbnail team closest to its L1 cards and character select (`roster_matching.py`, method `roster_overlap`); one team may cover several segments. Weak, tied or evidence-free segments abstain. Reading order is not used to decide but is compared: `kNQFLbnrI_I` pairs 1→1 … 5→5 (overlap 6 each) and its segments 3 and 4 carry an `order_mismatch` flag, shown in review as "thumbnail order differs". Review offers a per-source "use this" picker when sources disagree. Stored S89 L1 assignments and L2 snapshots have not been refreshed.
- **Thumbnail highlighting identity:** the same example uses a row index where the team index is needed, reusing another team's boxes. This is separate from assignment order. **(2026-10-30) Fixed:** `_thumbnail_team` in `roster_review/web.py` reads `team_index`.
- **Description parser reliability:** retain the general reported concern, but do not cite `cmmmmAZ3nbk` as a demonstrated text-parsing failure; its two six-member teams parsed correctly.

Primary modules: `description_parser/`, `roster_review/signals.py`, `thumbnail_analysis_store.py`, `thumbnail_roster.py`, review rendering. Existing L1 thumbnail assignments and L2 snapshots predate the roster-overlap fix and need refreshing to pick it up.

## 5. HP extraction and normalization

**Loading-tip HP poisons subsequent gameplay state.** In `6wAdicaJYZs`, example HP 386,762 / 400,000 is accepted from a tip screen. Real 480,000,000-total readings are then marked `total_hp_changed`. Stored segments 5 and 7 have 1,002 and 1,268 raid samples respectively with no normalized HP, despite usable raw OCR.

Address scene rejection and recovery from a contaminated expected total. Preserve raw rejected evidence for reconstruction. Distinguish genuine missing OCR from validation rejecting an entire team's readings.

Primary modules: `raid.py`, `raid_tracker.py`, `phase_normalization.py`. Status: confirmed in inspected artifact and normalization replay.

**(2026-10-30) Implemented:** `phase_normalization.py` no longer treats `total_hp_changed` as disqualifying when the reading's total equals the team's canonical total (the tracker's held total was stale), and still rejects readings whose total disagrees with it. Loading tips are now a blocker scene (§2). `6wAdicaJYZs` segments 5 and 7 not replayed.

## 6. Card detection and recognition

**Mandatory OCR anchors can prevent the card models from running.**

- `ooemXC2aUhw`: 1,523 first-team raid frames report `named_anchor_roi_unresolved`; AUTO is absent. Card evidence only starts later in the second team.
- `riAdX1OqJOI`: 1,030 raid frames, zero card detections, missing COST anchor. Source visibly contains cards/COST; padding is a possible contributor, not an established cause.

Provide a validated alternate region-location path and distinguish skipped detection from unsuccessful recognition. **(2026-10-30) Still open:** `resolve_raid_skill_roi` (`raid_tracker.py`) still returns no ROI unless COST, AUTO and timer boxes all exist. Identity flicker and form variants also feed inference; retain their evidence rather than converting every label change into a confirmed use.

Primary modules: `raid_skills.py`, region localization, OCR configuration, `roster_skill_recognition.py`.

## 7. Skill-use inference and activation timing

**Status warning:** the September 19 findings describe earlier implementations. Current `docs/skill-use-inference.md` documents a change-first implementation with selection-attempt matching, individual deductions, and no cost-supported replacement horizon. Do not present the old 20-second matcher or the prior one-second deadline as the current implementation.

Historical regression cases to retain:

| Example | Failure to guard against |
|---|---|
| `6wAdicaJYZs`, third actual team, Rena after Kanna | Raised evidence incorrectly attributed to the previous identity; available deduction recovery lost through competing evidence. |
| Same video, Eimi at 12:28.2 versus actual use around 12:43.2 | Canceled selection incorrectly claims a later replacement and overlaps another use's cost evidence. |
| `EqZQpl38p2o`, Toki at 22:14.4 after Erika | Brief raised evidence and overlapping replacements cause a missed consecutive activation. |
| Same video, 23:53.6 versus actual 23:56.2 | Form change/canceled selection emits a false use; true use has delayed replacement evidence. |
| `rbqzD0dlsLU`, Toki at 19:40.4 | Earlier code rejected the transformed-card onset at 19:43.2 because 3.701 seconds of countdown elapsed exceeded its one-second deadline. Raising the cutoff in memory recovered it; this does not validate a global wider cutoff. |

Design direction discussed in this task: find card transitions, then jointly assess outgoing-card position and cost history to determine activation. Treat form changes and recognition flicker as possible non-use transitions. Deduction ownership must be unique without allowing an old canceled selection to capture later evidence. Use in-game time for gameplay duration and retain video time for seeking.

Primary modules: `skill_card_use_inference.py`, `roster_skill_recognition.py`, `reviewed_export.py`. Current implementation is substantially revised; this summary did not re-run these examples or certify them fixed. Toki-specific form behavior is explicitly deferred in the current inference documentation.

## 8. Cost measurement and exported values

- **Late pre-use cost:** `rbqzD0dlsLU`, first skill use, reportedly shows the already-consumed value. Not independently reproduced in this task; compare raw/corrected samples, inference fields, export and UI. Current inference documentation now specifies pre-deduction cost, so regression-check the example before assuming the earlier behavior persists. **(2026-10-30) Covered:** `tests/test_skill_s89_regressions.py` asserts the first use (Eimi, 6.6 s) has `cost_before` 3.96 and `cost_after` 0.08.
- **Popup corruption:** `z8fwjuMFpxA` T1, 3:37.4/frame 6522, accepts -5.91 while the gauge is obscured; preceding value -2.30. Color confidence 0.0735 conflicts with high combined confidence. Another spike appears at frame 6462. **(2026-10-30) Partly addressed:** `resolve_team_costs` interpolates over an isolated, bounded gauge anomaly, but there is still no low-color-confidence gate. Not replayed.
- **Evidence interpretation:** net observed gauge decrease is not necessarily the exact skill price. Keep pre-use, post-use and inferred spend distinct.

Primary modules: gauge localization/recognition, `cost_correction.py`, `downstream.py`, inference and export.

## 9. Review UI, stars and graph inspection

- **Blank stars:** `fJAk_IMj3Ys` had five first-team reviewed NULLs despite available L1 stars. Historical cause: L1 was shown but not used as prefill. Task **Make L1 stars clickable** (`01a0bfd3-d86a-7292-b0d7-3fce3e31867b`) subsequently implemented clickable L1 values and automatic L1 prefill when thumbnail has no value, with saved values taking precedence. Its reported focused tests passed. Existing saved NULLs are a separate data-review concern; this summary did not audit or backfill them.
- **Description stars:** parser stores `star` and `weapon_star`; the fix list records missing propagation and proposal support in review. Validate their mapping and retain source disagreements. **(2026-10-30) Implemented:** `signals.py` carries both fields and `stars.py` maps them to star codes with the uploader's pair as a labelled source. Existing snapshots need re-ingestion.
- **Identical countdown samples:** graph hover may select only the first sample sharing a countdown, hiding others. `z8fwjuMFpxA` frames 6516 and 6522 share 00:09.500. **(2026-10-30) Still open:** hover in `tools/templates/raid_hp_cost_graph.html` keeps the first point on ties.
- **Resolved clarification:** `PdwgOulaYBk` did contain two teams; the user had not saved the first team's review. Do not list this as a missing-team bug. Its separate three-thumbnail/two-gameplay mismatch remains uninvestigated.

Primary modules: `roster_review/web.py`, `stars.py`, `truth.py`, `signals.py`, graph template and export.

## Work grouping

1. **Storage maintenance:** independent lossless space reduction; preserve evidence needed by the other investigations.
2. **Scene and state correctness:** loading/menu rejection, formation eligibility/overlays, restart identity and HP recovery.
3. **Evidence association:** description/thumbnail matching and thumbnail order/highlighting after boundaries are corrected.
4. **Card and activation evidence:** anchor failures, current inference regression checks, Toki transitions and cost timing.
5. **Review and diagnostics:** historical star NULLs, description stars and graph inspectability.

Do not mark historical cases resolved solely because code changed or tests passed elsewhere. Reproduce with the current artifact, reviewed roster, inference version and export path, then record the outcome.

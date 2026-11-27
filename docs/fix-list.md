# Fix list

Module index and current-status notes: [Issues by module](issues-by-module.md).

Status checked against the code on 2026-10-30. "Implemented" means the code
path exists; unless a regression test or a recorded run is named, the original
example has not been replayed with the current analyzer.

Detailed investigation report: [Roster, HP, and skill-use issues](roster-and-skill-inference-investigation.md)
(2026-09-19). Includes false scene boundaries, same-team restarts, roster
association, loading-screen HP contamination, blank reviewed stars, and missed
or false skill uses.

## Open

- [ ] Decouple skill-card detection from mandatory AUTO/COST/timer OCR anchors.
  Still open: `resolve_raid_skill_roi` (`raid_tracker.py`) returns no ROI
  unless all three averaged anchor boxes exist, so the card models never run
  for a team where one anchor is never seen. Confirmed in `ooemXC2aUhw`: team 1
  (07:02.4–12:10.6) has zero skill detections; all 1,523 raid frames report
  `named_anchor_roi_unresolved`, and none has an AUTO anchor. Team 2 begins
  producing cards only at 16:09.2: 240 candidate frames yield 702 detections.
  Additional reproduction: `riAdX1OqJOI` completed analysis with two segments
  but zero card detections. All 1,030 raid frames report
  `named_anchor_roi_unresolved`; COST is absent from every frame's anchors,
  while AUTO is found in 183. At 00:30 the source visibly contains cards and
  the COST label, with padding above and below gameplay. Add a validated
  alternate way to locate the card region when anchors are obscured, and
  distinguish skipped detection from an empty recognition result in review.
  Padding as the underlying cause of the `riAdX1OqJOI` case is not yet
  established.
- [ ] Make graph samples with identical countdown times individually
  inspectable. Still open: hover in `tools/templates/raid_hp_cost_graph.html`
  picks the nearest x with a strict comparison, keeping the first sample on
  ties. In `z8fwjuMFpxA` T1 the samples at frames 6516 and 6522 share stored
  00:09.500, hiding the latter's -5.91 spike from selection.
- [ ] Keep team identity across same-team restarts. Still open: no restart
  handling found in normalization. `cxo1VVQygas` restarts the same team around
  4:24.6; the timer confirmed at 4:29.0 starts another segment
  (`confirmed_timer_reset`) without an intervening character select. Represent
  a new run while preserving roster identity and resetting run-specific timing
  and damage.
- [ ] Reject gauge readings obscured by popup transitions: `z8fwjuMFpxA` T1,
  frame 6522 (video 03:37.4, stored countdown 00:09.500), accepted gauge -5.91
  while a translucent popup covers the gauge. The preceding sample is -2.30
  with badge -3; the popup frame has no badge reading. Gauge color confidence
  is only 0.0735 yet combined confidence is 0.966 and the reading is accepted.
  Another spike occurs at frame 6462 (-6.54). Partly addressed:
  `resolve_team_costs` (`cost_correction.py`) now interpolates over an
  isolated, bounded gauge anomaly with gauge support on both sides, but there
  is still no gate on low color confidence. Replay these frames to confirm.
- [ ] Investigate Niko misses in L1 character select. Niko (`10139`, `ニコ`)
  exists in the committed identity data. Inspect a failing formation frame and
  its raw OCR, name crop, resolved name, and episode association before changing
  matching. The reported pattern has not yet been reproduced on a specific
  Niko frame.

## Done

- [x] Reduce analysis storage losslessly. Applied to all 186 S89 analyses on
  2026-10-06 with 0 failures: traces 13.80 → 1.24 GiB (`.pipeline-trace.json.gz`),
  DuckDB 11.41 → 6.88 GiB via `duckdb_compaction.py` and
  `tools/compact_analysis_storage.py`. Details in
  [Issues by module](issues-by-module.md) §1.
- [x] Late cost capture at skill activation: `rbqzD0dlsLU`, very first skill
  use. Covered by `tests/test_skill_s89_regressions.py`: the Eimi use at
  6.6 s has `cost_before` 3.96 (pre-use) and `cost_after` 0.08.
- [x] Handle popups during character select. `character_select.py` masks OCR
  lines inside a recognised dialog panel (`detect_dialog_overlay`, configured
  in scene definitions) and treats the panel as a hidden region instead of
  rejecting the frame. Not replayed on the original starting-card-order popup
  frames.
- [x] Use description star levels in roster review. `roster_review/signals.py`
  carries `star` and `weapon_star`; `roster_review/stars.py` maps them to star
  codes and shows the uploader's pair as a labelled source. Existing review
  snapshots need re-ingestion to pick this up.
- [x] Thumbnail evidence highlighting for `kNQFLbnrI_I`. `_thumbnail_team`
  (`roster_review/web.py`) now reads `team_index` from the claim evidence
  instead of `row_index`.
- [x] Correct thumbnail team ordering for `kNQFLbnrI_I`.
  `refresh_thumbnail_team_assignments` no longer zips row-first order against
  segments. `roster_matching.py` gives each segment the thumbnail team
  whose students overlap most with the segment's L1-observed roster (skill
  cards plus character select, read by `roster_review/evidence.read_connection`;
  a formation screen counts only for the first segment after it). One team may
  cover several segments (restarts, split teams); the assignment table is now
  keyed on the segment and old artifacts are migrated on refresh. A segment
  abstains below `min_overlap`, within `min_margin` of the runner-up team
  (`multiple_teams` when both are strong, usually a merged segment), or with
  no roster evidence (`RosterAssociationConfig`). Where the played order
  differs from the thumbnail's reading order the segment is flagged
  (`order_mismatch` in `association_json`, carried into the thumbnail claim and
  shown as a "thumbnail order differs" pill in review). Review also shows a
  "sources differ" panel when thumbnail, character select, cards, description
  or l1_roster disagree, with a "use this" button per source that fills the
  verdict form. Before: printed teams 3 and 4 attached to video teams 4 and 3
  with overlap 0. After: 1→1 … 5→5, overlap 6 and margin 6 each, with segments
  3 and 4 flagged for order. Read-only S89 sweep (186 videos, 520 segments in
  the 166 with teams): paired segments 282 → 388, pairing changes in 68
  videos, 53 of 61 former `count_mismatch` videos get pairs, 12 teams cover
  more than one segment (`cxo1VVQygas` now pairs all 7 segments), 10 segments
  abstain as `multiple_teams`, and 4 videos are order-flagged (`JNGa0IPihoM`,
  `kNQFLbnrI_I`, `rbqzD0dlsLU`, `zrGCTSZnXsU`). Existing L1 assignments and L2
  snapshots are **not** refreshed yet.
- [x] Match description teams to segments by roster. `description_signal`
  (`roster_review/signals.py`) used to attach teams in start order only when
  there were several and their count equalled the segment count. It now uses
  the same per-segment rule as the thumbnail (`roster_matching.py`): each
  segment gets the description team closest to its L1 cards and character
  select, one team may cover several segments, weak/tied/evidence-free
  segments abstain, and listing order is only compared (`order_mismatch`,
  shown as "description order differs"). The whole parse is now always kept
  as a video-scoped candidate pool too. Read-only S89 sweep (98 videos with a
  parse, 325 segments): segment claims 160 → 265; all 150 of the old ordinal
  pairs that still match are confirmed, none re-pointed, 10 dropped (no
  evidence or weak overlap); 115 new segment claims come from videos the old
  rule skipped on count mismatch; 6 segments abstain as `multiple_teams` (e.g.
  `cmmmmAZ3nbk` frames 18000–35088). No video is order-flagged. L2 snapshots
  need re-ingesting to pick this up.

# Fix list

- [ ] Investigate late cost capture at skill activation: `rbqzD0dlsLU`, very
  first skill use. User reports that the saved cost shows the value after
  consumption instead of the pre-use value. Verify the activation anchor,
  cost sample timing, and exported/displayed field before identifying the
  cause. Reported example; not yet independently reproduced.

Detailed investigation report: [Roster, HP, and skill-use issues](roster-and-skill-inference-investigation.md)
(2026-09-19). Includes false scene boundaries, same-team restarts, roster
association, loading-screen HP contamination, blank reviewed stars, and missed
or false skill uses. Findings only; implementation remains deferred.

- [ ] Reject gauge readings obscured by popup transitions: `z8fwjuMFpxA` T1,
  frame 6522 (video 03:37.4, stored countdown 00:09.500), accepts gauge -5.91
  while a translucent popup covers the gauge. The preceding sample is -2.30
  with badge -3; the popup frame has no badge reading. Gauge color confidence
  is only 0.0735 yet combined confidence is 0.966 and the reading is accepted.
  Another spike occurs at frame 6462 (-6.54). Validate overlay rejection and
  confidence gating against these frames.
- [ ] Make graph samples with identical countdown times individually
  inspectable. The graph plots by timer and hover picks nearest x only, keeping
  the first sample on ties. In `z8fwjuMFpxA` T1 the samples at frames 6516 and
  6522 share stored 00:09.500, hiding the latter's -5.91 spike from selection.
- [ ] Decouple skill-card detection from mandatory AUTO/COST/timer OCR anchors.
  Confirmed in `ooemXC2aUhw`: team 1 (07:02.4–12:10.6) has zero skill
  detections; all 1,523 raid frames report `named_anchor_roi_unresolved`, and
  none has an AUTO anchor. `resolve_raid_skill_roi` requires all three anchors,
  so the card models never run when AUTO is obscured. Team 2 begins producing
  cards only at 16:09.2: 240 candidate frames yield 702 detections. Add a
  validated alternate way to locate the card region when anchors are obscured,
  and distinguish skipped detection from an empty recognition result in review.
  Additional reproduction: `riAdX1OqJOI` completed analysis with two segments
  but zero card detections. All 1,030 raid frames report
  `named_anchor_roi_unresolved`; COST is absent from every frame's anchors,
  while AUTO is found in 183. At 00:30 the source visibly contains cards and
  the COST label, with padding above and below gameplay. Investigate OCR region
  coverage/scaling for this layout; padding as the underlying cause is not yet
  established.
- [ ] Handle popups during character select, especially the starting-card-order
  popup. Preserve usable visible roster data and formation-episode continuity
  rather than treating an overlay as absence of character select. Current
  `parse_character_select` rejects the entire frame when either boundary anchor
  or the in-boundary STRIKER label is missing; a popup can obscure these while
  leaving useful student data visible. Verify scene classification as well as
  extraction against popup frames. Detect overlay state using configured text
  and normalized regions, exclude popup content from roster slots, and combine
  partial observations only within the same formation episode. Do not infer
  hidden students or mistake starting-card order for formation slot order.
- [ ] Use description star levels in roster review. The parser already stores
  `star` and `weapon_star`, but review ingestion drops `weapon_star` and star
  proposals exclude descriptions. Carry both fields through, verify their
  mapping to the review star states, label the source, expose disagreements,
  and preserve saved human verdicts. Implementation was deferred; existing
  review snapshots will need re-ingestion when this is implemented.
- [ ] Investigate Niko misses in L1 character select. Niko (`10139`, `ニコ`)
  exists in the committed identity data. Inspect a failing formation frame and
  its raw OCR, name crop, resolved name, and episode association before changing
  matching. The reported pattern has not yet been reproduced on a specific
  Niko frame.
- [ ] Correct thumbnail team ordering and evidence highlighting for
  `kNQFLbnrI_I`. Verified against the thumbnail and its L1 assignments: printed
  teams run 1/2/3 down the left column and 4/5 down the right, but
  `refresh_thumbnail_team_assignments` sorts by row then column, assigning
  printed teams 1/2/4/3/5 to video teams 1/2/3/4/5. Equal team counts do not
  establish the reading order; use explicit labels or validated association
  evidence rather than assuming a universal layout. Separately, review
  `_thumbnail_team` reads `row_index` as the team identity despite claims
  carrying `team_index`; this reuses team 2's boxes for video team 3 because
  two thumbnail teams share row 1. Fix the identity lookup and the ordering
  independently, with regression coverage for this five-team layout. Existing
  L1 assignments and L2 snapshots will need refreshing after the fixes.

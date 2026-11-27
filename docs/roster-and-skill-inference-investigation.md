# Roster, HP, and skill-use investigation report

Date: 2026-09-19

2026-09-23 update: see [Issues by module](issues-by-module.md) for the added
analysis-storage investigation and consolidated module-level status. Skill-use
inference and L1-star prefilling have since changed; the findings below remain
historical evidence and regression examples, not claims that the old code is
still current. No fixes or storage cleanup were performed by this report update.

## Scope and evidence

This report consolidates the issues investigated in the roster documentation task. It records findings and proposed acceptance criteria; it does not implement fixes. Findings describe the local artifacts and code inspected during September 14–19, 2026. They should not be read as proof that every newer analysis or export has the same result.

Evidence came from read-only queries of S89 analysis artifacts, description parses and roster-review records, inspection of the saved thumbnail overlay, and in-memory execution of inference functions. The Toki findings for `EqZQpl38p2o` were supplied by the separate task “Investigate missed Toki skill usage,” task ID `01a0b0f6-7355-7631-ab2a-8ac8c716392e`; they are identified below as reported findings. No full corpus benchmark was performed.

Primary local sources:

- `outputs/youtube/S89/analysis/<video_id>.analysis.duckdb`: scene events, raw OCR, diagnostics, normalized timer/team boundaries, card detections and thumbnail assignments.
- `outputs/youtube/S89/thumbnail-analysis/<video_id>.json`: thumbnail recognition artifacts.
- `outputs/youtube/S89/thumbnails/<video_id>/overlay.jpg`: saved recognition overlays where available.
- `outputs/video-discovery/discovery.sqlite3`: source descriptions.
- `outputs/youtube-descriptions/S89.sqlite3`: parsed description teams and traces.
- `outputs/roster-review/S89.duckdb`: review claims and human verdicts.

Times below are video times, not raid countdown times. “Stored segment” means the analyzer's numbered segment. “Actual gameplay team” excludes the menu/loading segments identified during investigation; these two numbering systems can differ.

## Findings overview

| Issue | Example | Finding |
|---|---|---|
| False teams from non-gameplay scenes | `cmmmmAZ3nbk`, `6wAdicaJYZs` | Menus and loading tips classified as raid create additional segments. |
| Same-team restart counted as another team | `cxo1VVQygas` | Confirmed timer reset increments team count without a formation change. |
| Description and thumbnail association | `cmmmmAZ3nbk`, `cxo1VVQygas` | Exact-count association loses all segment assignments when one extra segment exists. |
| Ineligible formation handling | `参加不可` | Text is stripped as name-region noise; inspected paths do not exclude the team. |
| HP disappears for whole gameplay teams | `6wAdicaJYZs` | Loading-tip HP contaminates tracker state; real readings are subsequently rejected. |
| Blank reviewed stars despite available L1 stars | `fJAk_IMj3Ys` | Blank saves NULL and does not accept the displayed L1 reading. |
| Rapid consecutive skill activations missed | `6wAdicaJYZs`, `EqZQpl38p2o` | Identity timing, raised-sample filtering, replacement matching and cost ownership interact. |
| Form/selection changes mistaken for uses | `EqZQpl38p2o` | Raised card plus identity change can emit a use without a cost deduction. |

## 1. Team boundaries and false gameplay segments

### Intended behavior recorded by the user

A team needs actual raid gameplay. A formation screen alone should not create a played team. Subsequent new-team decisions should be tied to character-select team evidence, while same-team restarts preserve the team's identity. Handling videos that omit character select remains a design question: missing formation evidence should be represented explicitly rather than silently losing visible gameplay.

### Current failure mechanism

`phase_normalization.aggregate_observations` can start a segment after a result or a confirmed timer reset without new character-select evidence. It requires an observation classified as `raid`, but that classification is not sufficient proof of gameplay. Menus and tip images can contain boss names, HP and other gameplay-looking text.

The review evidence reader adds another association risk: `roster_review/evidence.py` chooses the last preceding character-select episode. It does not require that this be a fresh episode for the current segment. An extra segment can therefore inherit an older team's formation.

### Reproduction: `cmmmmAZ3nbk`

The artifact contains three segments:

| Stored segment | Video interval | Observation |
|---|---|---|
| 1 | 0:10.6–4:36.4 | First gameplay team. |
| 2 | 4:48.2–4:53.0 | Extra segment containing tip/menu OCR. |
| 3 | 5:00.0–9:44.8 | Second gameplay team. |

At 4:48.2 OCR includes `Tip` and gameplay-like example text. At 4:52.6 it includes battle-selection UI. These observations are classified as `raid`. The extra segment inherits the formation episode at 0:09.2–0:09.8, the same one attached to the first gameplay team.

The description parser correctly produced two teams of six members. This example therefore establishes an upstream segmentation and downstream association failure, not a description text-grouping failure.

### Acceptance criteria

- Tip and battle-selection screens cannot establish a played team.
- An unrelated later segment cannot silently reuse an old formation as fresh evidence.
- Missing character select remains distinguishable from an empty roster or a known team change.
- Validate boundaries before treating roster mismatch as a parser failure.

## 2. Same-team restarts break team counts and thumbnail association

### Reproduction: `cxo1VVQygas`

The inspected thumbnail overlay contains six rows of six slots. The saved thumbnail artifact reconstructs six complete teams. The gameplay artifact contains seven segments, and `thumbnail_team_segment_assignment` is empty.

At 4:24.6 the OCR captures a reset confirmation referring to restarting with the same team. A loading interval follows. Gameplay returns at 4:27.6; the timer becomes readable at 4:29.0 as 04:27.500 and receives `confirmed_start` status. That timer reset starts another segment with transition `confirmed_timer_reset`.

There is no intervening character-select observation between the relevant runs. The stored segments split at 4:28.8/4:29.0, rather than at the first restarted gameplay frame, because the confirmed timer is delayed until 4:29.0.

### Cause and consequence

The model conflates a new run with a new team. `refresh_thumbnail_team_assignments` requires exactly equal thumbnail-team and gameplay-segment counts. Six versus seven produces `count_mismatch` and abstains from every assignment.

This specific thumbnail failure is not a failure to detect its rows. The error occurs when associating those rows with gameplay segments.

### Acceptance criteria

- Preserve team and roster identity across an evidenced same-team restart.
- Represent the restarted run separately so timer and damage histories do not merge incorrectly.
- Avoid counting failed/restarted runs as additional thumbnail teams.
- Keep restart-boundary uncertainty explicit when the timer appears after gameplay begins.

## 3. Description and thumbnail association are brittle

`roster_review/signals.py::description_signal` attaches descriptions by chronological ordinal only when there are multiple description teams and their count equals the number of video segments. Otherwise it retains the description at video scope.

`thumbnail_analysis_store.py::refresh_thumbnail_team_assignments` similarly requires equal counts before ordinal assignment. Consequently, a single extra segment can remove all team-specific thumbnail associations even when recognition succeeded.

Confirmed examples:

- `cmmmmAZ3nbk`: two correctly parsed description teams versus three stored segments.
- `cxo1VVQygas`: six correctly reconstructed thumbnail rows versus seven stored segments.

Count equality is also not, by itself, evidence that ordinal order is correct. A separate investigated thumbnail ordering example, `kNQFLbnrI_I`, is documented in `docs/fix-list.md`; it was not re-investigated for this report.

The earlier general suspicion that missing portrait detections or fixed-size splitting caused the `cxo1VVQygas` failure was not borne out by inspection. Those remain possible layout risks, not its demonstrated cause.

## 4. Ignore ineligible character-select teams

The user requested that teams marked `参加不可` be ignored. In the inspected code, `name_normalization.py` includes that text among UI-chrome patterns removed from student names. No team-level exclusion was found in the character-select, aggregation or review paths inspected.

Removing the string from a name does not preserve its meaning as an eligibility signal. A future implementation needs to retain and scope the signal before cleanup so it can distinguish the affected team from unrelated UI text. No specific frame was inspected to establish the exact geometry or frequency of this failure.

Acceptance criterion: retain evidence of ineligibility and prevent the affected formation from being asserted as the played team, without inventing roster membership from hidden UI.

## 5. Loading screens poison HP state

### Reproduction: `6wAdicaJYZs`

The artifact contains nine stored segments. Four are short non-gameplay segments associated with menus or loading tips. The most severe HP failures affect stored segments 5 and 7, which correspond to the third and fourth actual gameplay teams.

| Stored segment | Interval | Normalized HP result |
|---|---|---|
| 2 | 5:35.0–5:35.4 | All three raid-classified samples have missing HP; menu UI. |
| 4 | 11:18.6–11:23.6 | Tip/example HP accepted as 386,762 / 400,000. |
| 5 | 11:31.0–15:00.8 | All 1,002 raid samples have missing normalized HP. |
| 6 | 15:14.0–15:18.4 | Tip/example HP accepted again. |
| 7 | 15:38.8–19:58.8 | All 1,268 raid samples have missing normalized HP. |
| 8 | 20:12.8–20:13.4 | All four raid-classified samples have missing HP; menu UI. |

### Verified chain

1. At 11:18.6 and 15:14.0, the loading-tip image is classified as raid.
2. Its example HP of 386,762 / 400,000 is accepted into the stateful reader.
3. Real gameplay uses 480,000,000 total HP. The first inspected readings of the following teams are 256,844,414 / 480,000,000 and 199,372,163 / 480,000,000.
4. Raw OCR captures those real values, but the diagnostics flag them `total_hp_changed`; the selected payload retains the tip's HP.
5. The normalizer establishes a 400,000 total for those segments and rejects the real primary evidence. Their normalized timelines contain no accepted HP anchors.

`phase_normalization._hp_candidates` rejects `total_hp_changed` evidence and values incompatible with the established total. That safeguard cannot recover when the established total itself came from a false scene.

### Required behavior

Add a loading/tip scene identifier and exclude such frames from raid processing. Also investigate HP-state recovery across scene transitions; scene classification alone should not be the only defense against a permanently contaminated expected total. Preserve rejected raw readings so later recovery remains possible.

This is not simply missing OCR. The correct readings are present in diagnostics but rejected downstream.

## 6. Blank reviewed stars do not inherit L1 readings

### Reproduction: `fJAk_IMj3Ys`

The first team's saved verdict contains these values:

| Student | Available L1 reading | Saved reviewed star |
|---|---|---|
| Kurumi | Blue 2 | NULL |
| Otogi | Blue 2 | NULL |
| Aris (Armed) | Blue 4 | NULL |
| Nagisa (Swimsuit) | Blue 4 | NULL |
| Himari | Blue 4 | NULL |

The sixth first-team member has Blue 2 saved. All six members of the second team have saved star values.

The user suspected they left these fields blank because the displayed L1 readings were correct. The database pattern is consistent with that explanation, but it cannot establish the historical UI action by itself.

### Cause

`web.py::_star_proposals` uses a saved star or thumbnail star as its prefill; L1 is displayed as reference evidence rather than used as the dropdown fallback. `_submit_truth` stores the submitted star only. A blank dropdown becomes NULL, not “accept L1.” `truth_export` therefore retains the missing value.

The existing star encoding treats NULL as not recorded. Changing its interpretation globally would risk converting genuine unknowns into apparent human confirmation.

### Acceptance criteria

- Make acceptance of an L1 proposal explicit and understandable.
- Distinguish unknown/unrecorded stars from accepted evidence.
- Preserve existing human corrections and source provenance.
- Assess affected saved verdicts before any backfill; do not silently claim that every historical blank endorsed L1.

## 7. Three missed skill uses after the third team's eighth use

### Reproduction: `6wAdicaJYZs`

Here “third team” means the third actual gameplay team, stored segment 5, at 11:31.0–15:00.8. The inference output must be sorted chronologically when numbering uses; the internal helper appends cost-fallback events after raised matches.

The eighth chronological inferred use is at 12:30.0. The investigation reproduced the following subsequent misses using the current inference functions:

| Event | Evidence | Failure |
|---|---|---|
| Raised `CH0305` at 12:32.2, slot 1 | Raised samples through 12:35.6; replacement confirmed at 12:36.6; cost drop at 12:35.8 from 5.20055 to 2.20108. | Identity lookup at anchor minus 1 ms sees `CH0260`, not `CH0305`. A fallback initially recovers the event, then loses cost ownership and is removed. |
| Eimi at 12:43.2, slot 0 | One raised sample; no brightness trigger; cost drops 7.39735 to 3.44734; replacement `CH0307` confirmed at 12:44.2. | Single-sample group is filtered out. The replacement is already claimed by an earlier Eimi selection at 12:28.2. |
| Raised `CH0307` at 12:44.2, slot 0 | Three raised samples at 12:44.2/12:44.4/12:44.6; replacement `CH0260` confirmed at 12:45.4. | Identity lookup immediately before confirmation still returns Eimi. |

### Mechanisms

**Identity confirmation boundary.** `_match_raised` obtains the selected identity from `_state_at(changes, anchor.video_time_ms - 1)`. In both boundary cases above, the new identity is confirmed exactly on the first raised frame. The observed card is already the new identity, but matching uses the old one.

**Single-sample filtering.** `_raised_groups` requires two observations unless a nearby brightness trigger supports the group. The actual Eimi group at 12:43.2 has one observation and no trigger.

**Distant replacement capture.** With the actual Eimi group filtered out, the earlier 12:28.2 raised group matches the 12:44.2 replacement within the 20-second horizon. Its evidence window crosses other activations.

**Cost ownership cascade.** `_match_cost_fallbacks` initially recovers `CH0305` at 12:35.8. `_attach_unique_cost_evidence` clears and reassigns cost episodes, but the long Eimi window also overlaps this drop. Uniqueness fails. Because the fallback has no raised evidence and loses its cost episode, `_infer_team` removes it.

### Acceptance criteria

- Handle an identity confirmed on the activation frame without assigning the outgoing card by default.
- Reconcile short activations using independent evidence while retaining protection against canceled selections.
- Prevent an older selection from claiming a later activation's replacement and cost evidence merely because it lies inside the horizon.
- Expose why an initially recovered fallback was subsequently discarded.

## 8. Reported rapid-activation and false-positive Toki cases

These findings were reported by the separate Toki investigation task; they were not independently replayed in this report-writing turn.

### `EqZQpl38p2o`: missed Toki at 22:14.4

- Erika is raised at 22:13.0–22:13.8.
- Toki `CH0187`, slot 2, is raised in one sample at 22:14.4 with no surrounding brightness trigger.
- Corrected gauge drops 3.10364 to 1.18831.
- Toki's replacement `CH0137` appears at 22:15.0 and is confirmed at 22:15.4. Erika's replacement is confirmed at 22:15.0.
- The default two-observation raised threshold removes Toki's group. Cost fallback rejects it because another slot changes during the evidence interval.
- An in-memory experiment lowering the threshold to one still did not recover it: raised matching also rejected the overlapping Erika replacement during concurrent-change validation.

This requires reconciliation of consecutive activations; changing only the raised threshold is insufficient.

### `EqZQpl38p2o`: false use at 23:53.6

- Inference emits `CH0187Mod` with raised evidence, no brightness evidence, no cost evidence, and `cost_unresolved` status.
- The supposed replacement is `CH0187`, first seen at 23:53.6 and confirmed at 23:54.0.
- Reported frame inspection shows the middle card changing from Armed Toki, cost 5, to normal Toki, cost 2; it is briefly raised/selected, then lowered, without a cost deduction. The user confirmed this is not a use.
- The actual activation at 23:56.2 has a gauge drop from 8.78434 to 6.97783.

The matcher treats changed portrait identity as replacement evidence and permits raised-plus-replacement events without a cost deduction. It therefore conflates form changes or canceled selections with consumption. The precise game mechanic behind this portrait transition remains unconfirmed.

The actual 23:56.2 use also receives `cost_unresolved`: replacement evidence is delayed until 24:09.2 because intervening middle-slot identities are unstable.

Reported diagnostic image: `tmp/toki_2353_diagnostic.jpg`.

### Acceptance criteria

- Distinguish form/identity transitions and canceled selections from activations.
- Preserve genuine rapid consecutive activations despite overlapping replacements.
- Evaluate false positives alongside recovered misses before lowering thresholds.
- Bound replacement uncertainty so unstable identity runs do not consume unrelated later evidence.

## 9. Resolved clarification: `PdwgOulaYBk`

The concern that this video had only one team was not reproduced in segmentation. The saved artifact and review store contain two segments, 0:00–3:24.4 and 3:35.6–7:51.0. The description contains two six-member teams. Only the second team had a saved review verdict at inspection time; the user subsequently confirmed they had forgotten to save.

Do not count this as a demonstrated missing-team segmentation bug. Separately, its thumbnail artifact has three detected teams versus two gameplay segments, so thumbnail association is unavailable. The cause of those three thumbnail detections was not investigated.

## Additional reported issue: cost captured after consumption

Example: `rbqzD0dlsLU`, the very first skill use. The user reports that cost
is sometimes saved too late, so the displayed/saved value already reflects
skill consumption rather than the available cost immediately before use.

Status: reported, not independently reproduced. No exact timestamp or numeric
before/after values have been established. Do not yet attribute this to OCR,
cost correction, inference anchoring, export, or display logic.

Investigation should compare the first activation's video timestamp and raid
countdown with surrounding raw and corrected cost samples, inferred
`cost_before`/`cost_after`, and the value ultimately exported and displayed.
Check whether the wrong sample is selected or a correct post-use field is
being presented as pre-use cost. Pre-use cost must represent evidence before
consumption; missing evidence must not silently become the post-use value.

## Suggested investigation order

1. Separate loading/menu scenes from gameplay and verify HP-state recovery. These errors affect boundaries, roster association and full-team HP traces simultaneously.
2. Represent same-team restarts separately from team identity, then revisit count-dependent associations.
3. Reconcile activation identity, replacements and cost ownership together. Use both missed-use and false-positive examples as regression cases.
4. Clarify star acceptance and assess existing NULL values without rewriting review intent.
5. Validate ineligible-team detection on concrete formation frames.

Any eventual fix should preserve raw evidence and human verdicts. Refreshing derived L1 assignments, L2 snapshots or exports is a separate operation whose necessity depends on where the fix lands. This report authorizes or performs none of those changes.

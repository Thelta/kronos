# How skill-use inference works

`src/kronos_analyzer/skill_card_use_inference.py` turns per-frame card detections and cost readings into a list of skill uses: which card was played, and when. Algorithm version `change-first-v14-free-cards-cannot-pay`.

On `6wAdicaJYZs` it matches **188** of 191 reference uses, misses **3** and adds **0** extra (`tools/score_skill_uses.py`, 400 ms tolerance). v7 scored 187 / 4 / 1. v12 and v13 change nothing there (the same 188 uses and copy flags). On hlRVktpP7mc, v12 changes exactly three uses (Rio copy windows, Step 1). v13 moves Hina's notes onto their cast dims, adds 7:55.13 and 8:01.33, and relabels 7:53.37 as an opening (Step 3b). v14 gives NY Fuuka's 8:04.93 spend back to her (Step 3).

The reference is not fully hand-checked. It is the `simple-card-change-v2` prototype's output, corrected only in ten user-reported windows (see `docs/skill-use-inference-audit.md`): 2:00, 16:11, 16:16, 16:29, 16:45, 17:45, 17:55, 18:21, 21:57 and 24:13. Outside those windows the score measures agreement with the prototype. All three misses are prototype Aris (Armed) entries outside the reviewed windows, and the cost data contradicts them (see Known limits).

## Inputs, per sampled frame

- For each of the 3 card slots: the card's identity (roster-reconciled), similarity, copy probability and native state.
- Whether a card is raised (its box sits clearly above the others).
- The corrected cost value.

## Step 1 — track each slot

Each slot is a sequence of **occupancies**: stretches where the slot shows one card.

| Rule | Why | Example |
|---|---|---|
| A card's identity includes its **copy flag** (on above 0.8, off below 0.2, unchanged in between). | A Rio copy replaced by the original card looks identical otherwise, so the use is invisible. | Haruka (Dress) copy → original at 17:45.6 and 19:36.2 |
| With a reviewed roster, the copy flag is always off unless Rio is on the team. | The copy classifier fires on teams that cannot have copies. | — |
| **Rio copy window:** after a Rio use (a spend claimed in place by her card, Step 3), the first other card in her slot is her copy, whatever its copy probability. The window closes when another card takes the slot, or when the copy was raised and its slot then went blank (it was played; the ally's original may follow in that slot). The slots are then tracked a second time with these windows. | Rio's card is redrawn in place as the copy (`copy_of_ally`). Greyed, held and flashing copies score 0.01–0.48, so the flag flipped or never came on. | hlRVktpP7mc team 1: Iroha copies at 1:23.73 and 1:58.17; copy → original at 3:09.0 |
| Rio's card turning into her copy (the card change into the window's copy) is `rio_copy_transformation`: never a use, never a spend owner. | The transformation flash reads as a raise just before Rio's card "leaves". | hlRVktpP7mc 3:24.40 was a second Rio use |
| A frame whose similarity is below **0.55** is a gap: it can't start a card or extend one. Its raise still counts for the card already in the slot. | Exit animations and glowing, held cards are misread as other roster cards. Roster reconciliation forces them onto a teammate's card, which looks like a real change. | Exit-frame misreads at 21:17, 24:13; glowing held card at 23:58.8 |
| A card counts as present only after it is seen **3 times within 1 s**. | Without it the same video produces 12 false uses (tested). | — |

When a slot switches to a different card, that is a **card change** (`transition`): the old card left.

**Stateful cards** (`stateful_families`, default `aris_armed`, `hina_dress`, `toki`, `rio`, `kisaki_swimsuit`, `ibuki_swimsuit`; data in `src/kronos_analyzer/data/stateful_cards.json`): all versions of one family count as one card in the slot. A switch between CH0334 and CH0334_01 (or Toki's Mod and base) is therefore not a card change. Which version was used is decided in Step 5.

## Step 2 — find spends

A **spend** (`deduction`) is a drop of at least 0.75 between consecutive trusted cost readings in the same continuity run. Each reading comes from the cost gauge (fractional, e.g. 3.24) or, on frames where the gauge cannot be read, from the badge (whole numbers only). Which readings are trusted:

- **Gauge readings** are trusted when safe, or when their only flag is the switch from the badge (`source_barrier`).
- **Badge-only readings** are combined with the previous real gauge value g (whole = floor(g), frac = g - whole): badge = whole gives g (cost barely moved); badge = whole + 1 gives the badge (rolled over); badge < whole gives badge + frac (a spend, fraction kept). Anything else (a jump of 2 or more up, or no earlier gauge) is not trusted. These synthesized values never become the "previous gauge".
- Every other unsafe reading (unresolved, rejected, other flags) is skipped.

A skipped reading ends the run, and so does a gap of more than `cost_max_gap_ms` (1000 ms; readings arrive about every 83-200 ms) between trusted readings, so a drop is never measured across a long blind stretch.

## Step 3 — give each spend to one card change

**Before ownership, in-place spends are set aside.** A spend belongs to a stateful card that stayed in its slot (Sword of Light, Toki's gear redraw, Hina's opening) when all of these hold:
- The card's family can be redrawn in place.
- The card is still in the slot `in_place_min_persistence_ms` (1500 ms, game time) after the spend. A played card is replaced sooner.
- The card was raised at the spend, raised one sample late, or briefly vanished at the spend.
- That evidence is stronger than any other card change's evidence for the same spend.

These spends are marked `in_place_claim` and skip the ownership below. Without this, the card's eventual departure would compete for every spend made while it sat in the hand.

Spends are processed in time order. For each spend, the candidates are card changes whose outgoing card was present when the spend happened and was gone from its slot within `in_place_min_persistence_ms` (1500 ms, game time) after it. The owner is picked in this order; if the best tier has more than one candidate, nobody gets the spend.

1. **Raised at the spend** — the outgoing card was already raised on the last reading before the cost dropped. If several were, the most recent raise wins.
2. **Raised one sample late** — the raise is first seen up to one sample after the drop (geometry can be detected late). Only used when no card was raised before the drop.
3. **Disappeared at the spend** — the outgoing slot went blank right at the drop.
4. **Only candidate.**

One card change pays for one spend: once a change has won a spend through a raise, it doesn't compete for later ones (a spend split over consecutive readings is still one spend). Without any raise, a change with two separate spends gets neither.

| Rule | Why | Example |
|---|---|---|
| Tier 1 requires the raise to have **started before** the drop. | Right after a card is played, the player often picks the next card within 100–200 ms. That raise must not steal the previous card's spend. | CH0233 played at 22:34.5, CH0187Mod picked 200 ms later |
| A later raise of the same card does **not** cancel an earlier one. | A used card can be selected again, or return as itself. The old "raised → rested → raised = put back" rule threw away real uses. | CH0187 22:10.4, CH0187Mod 24:12.6 |
| One spend per card change. | Otherwise a card that already paid competes for the next card's spend and creates a tie. | Haruka copy and Seia (Swimsuit) leaving together at 17:46.2 |
| A card still in its slot 1.5 s after a spend can't own it. | A played card leaves its slot; a card that was held and put back stays. Without this, the put-back card claims the spend whenever it finally leaves, and the card actually played loses it. On `6wAdicaJYZs` all 159 reviewed normal-card uses were gone within 0.48 s. | hlRVktpP7mc team 9: CH0258 held at 14:50.8–14:53.0 and played at 15:12.1; Hoshino (Swimsuit) team 8 at 13:25.0 |
| A card that the family walk (Step 3b) saw reach a version only ever used for free can't own a spend: Hina's notes and Final Song, Ibuki (Swimsuit)'s first EX. A family's starting state doesn't count, because it is assumed, not seen. If the classifier clearly saw a paid version on that card since the state changed, and never the free one, the card stays a candidate and the spend records it (`free_only_conflict_transition_ids`). | The state machine knows a free card has nothing to pay, while a raise only says it was selected. | hlRVktpP7mc 8:04.93: Hina's queued Final Song was raised at NY Fuuka's 3-cost spend and took it. Now Fuuka owns it (`free_only_transition_ids` lists the excluded card). |

**Cards that pay and stay need no exception here.** Aris, Rio and Toki stay in their slot after paying (17 reviewed uses on `6wAdicaJYZs` stay 2–45 s). Their spends are claimed by the in-place step above, which runs first and uses the same 1.5 s test, so they never reach this rule. History, so this doesn't loop again: commit 207d88e removed the old replacement horizon because, before the in-place step existed, those cards could only be paid by leaving. A later 1.5 s rule was reverted for the same worry. If a stateful card loses a use, fix the in-place step; don't remove this rule. Tests: `test_normal_card_put_back_does_not_pay`, `test_normal_card_that_stays_gets_no_spend` and `test_stateful_card_may_pay_and_stay` in `tests/test_skill_replacement_cutoffs.py`.

## Step 3b — family walk before ownership

Some families' state never depends on who paid what (`cast_dim_families`, default `hina_dress` and `ibuki_swimsuit`). One `FamilyState` per such family walks the team once, before spends are given to cards, on what can be seen directly. The state machine therefore decides some uses itself, instead of only relabelling them afterwards.

| Seen | Effect |
|---|---|
| A spend claimed in place by the card | The paid in-place use (Hina's opening). A cast dim within one base sample of it belongs to it. If the card is at a version only ever used for free, reached by a seen use, the claim is refused (`family_walk.guard`) and the spend goes to ordinary ownership. The classifier can't overrule this: the card shows its previous, paid version for ~2.3 s after an in-place cast. hlRVktpP7mc 7:41.27, a lone gauge misread under note 1. |
| A **cast**: a screen dim on the card (below), while its version's in-place outcome costs 0 | A use with reason `in_place_cast`, stamped at the dim end (`timing_method` `cast_dim`). It counts when a later version is then clearly seen on the card (similarity ≥ 0.85, twice) before it leaves. Hina's notes and Ibuki (Swimsuit)'s first EX. |
| A raise with no cast | Today's rule: the next version clearly arrives by the end of the next raise (`in_place_variant_advance`). AUTO plays, or dims lost to pause frames. |
| The card leaves its slot (a confirmed card replaced by another confirmed card) | For families whose stance ends when the card leaves (a `shuffle_out` timer: Hina), the state returns to `timer.on_expire` whether or not the leave is a use. |
| The leave comes within `timer_expiry_tolerance_ms` (1.5 s) of the timer's expiry | `state_expired`: the card change is not a use (Step 4). With no leave seen, the state resets 1.5 s after expiry. |

**Which card a dim belongs to.** An EX is cast when a dim ends; 181 of 187 uses on `6wAdicaJYZs` land 16–150 ms after a dim end. A dim belongs to the slot raised on most of its samples. If no slot is raised during it, it belongs to the slot raised within one base sample (200 ms) after it ends: a note's slot reads blank under its dim. A tie or no raise means no owner. A dim starting within one base sample of the previous dim's end is that cast's tail, not a new cast. Every dim, with its owner, is in the team diagnostics (`family_walk.casts`).

**Why not the next version's arrival.** Hina's card is redrawn to the next note ~2.3–3.6 s after the cast. Players often raise it again in between, so the arrival-based rule stamped notes 1–3.5 s late, sometimes on the next note's cast (hlRVktpP7mc 4:52, 5:17, 6:24, 6:27).

**Timer.** Hina's stance ends 10.5 s after her last use (`timer` in the data). The timer counts game time outside pauses and outside screen dims, because holding a card to target slows the battle. On S90, every Hina song that outlasted 10.5 s of video did so through 5–8 s holds, with the Final Song cast at the end of the hold.

Step 5 takes these uses and events as they are, so both walks agree.

## Step 4 — decide uses

A card change is a **use** if it owns a spend (timed at the spend), or if its card was raised less than ~1 s of battle time before it left (timed at the raise, no cost). Everything else is not a use. Two card changes are never uses, whatever their evidence, because the family walk (Step 3b) knows they aren't plays: `rio_copy_transformation` (Step 1) and `state_expired` (a card shuffled out by its timer). Every decision, with its reason, is in the diagnostics JSON written next to each reviewed export (`skill-inference/<video>.json`): occupancies, spends with their candidate tiers, and transitions.

## Step 5 — stateful families

With a reviewed roster, a family (including `rio`) is active for a team only when its student is on that team; otherwise its cards are ordinary cards. Without a roster every enabled family is active. The team diagnostics record `active_stateful_families` and `copies_allowed`.

One `FamilyState` per family per team (`stateful_cards.py`) processes these events in time order:

| Event | Becomes |
|---|---|
| An `in_place_claim` spend | A use with reason `in_place_cost`; the card stays in its slot |
| A raise followed by the next version clearly arriving (similarity ≥ 0.85, up to the end of the next raise) | A use with reason `in_place_variant_advance`. This finds Toki uses whose spend wasn't readable. Only for `in_place_label_families` (`hina_dress`, `toki`, `ibuki_swimsuit`): Aris's versions are misread at high similarity, so she always needs a spend. For the families walked in Step 3b, these uses and casts come from that walk instead. |
| A walked family's card leaving without a use, or its timer running out (Step 3b) | `left_without_use` or `state_expired` in the history: the stance ends, never a use |
| A use from Step 4 where the family's card left | Relabelled to the version the state says was played, after a cost check (below) |
| The family's `enter_on` version seen clearly (3 frames at similarity ≥ 0.85) | A conversion (`state_converted` in the history), never a use. The card changed in hand or arrived already converted. Ibuki (Swimsuit)'s bloom. |
| A use of a Rio copy of a family card | Counted as the ally's own use: the copied ally performs the EX. A Toki Mod copy uses up one of her 3 Mod uses. |

The version of every family use comes from the state, not the classifier:
- **Aris:** L0, plus one level per in-place use; leaving resets to L0.
- **Hina:** base → note 1 → note 2 → Final.
- **Toki:** base → Mod, for 3 uses.
- **Kisaki (Swimsuit):** base → 2 stretches → base.
- **Ibuki (Swimsuit):** start → shells (in place); shells → bloom by conversion; bloom is permanent.

**Cost check.** Each use where the card left is marked `paid` in its transition. The value is:
- `true`: it owns a spend.
- `false`: the cost was readable from its raise to its replacement and didn't drop.
- `null`: anything else.

A paid use can't be a 0-cost version, and a free use can't be a paid one. When exactly one other version fits, an earlier use was missed, so the state resynchronises to that version (`cost_resync_from_<v>`). Example: a stretch that left unraised, followed by Kisaki's base paying 2.

The resync is skipped, and `cost_mismatch_at_<v>` recorded instead, when either:
- no other version fits; or
- the classifier clearly saw the current version (3 frames at ≥ 0.85) and never the other. The spend then probably belongs to another card.

A use that the game doesn't allow at that point is still kept, with a `conflict` in the `stateful_families` diagnostics block. Four kinds:
- An in-place use at L2.
- Leaving mid-song, which resyncs to the Final Song.
- `cost_resync_from_<v>`: a cost resync, as above.
- `cost_mismatch_at_<v>`: for example, a Toki Mod card leaving while the cost was flat (a death or a misread).

Measured on the schema-12 analyses (`6wAdicaJYZs` and 5 S90 videos), counting version sequences the game cannot produce:

| | Impossible sequences | Hina uses, 5 S90 videos |
|---|---:|---:|
| v7 (old) | 21 | 49 |
| v8 (new) | 1 | 77 |

The one left is a flagged resync. The new Hina counts form complete songs, except where a battle ends with the Final Song still in hand.

## Known limits

- **Unreviewed Aris reference rows:** three prototype CH0334 entries in the `6wAdicaJYZs` reference contradict the cost data. They are 8:21.6 (no spend), and the pairs 6:47.2/6:46.8 and 11:00.2/10:59.6 (two uses 0.4–0.6 s apart, but only one 4-cost spend each). None of them is in a reviewed window; checking them against the video would settle it.
- **Kisaki (Swimsuit) and Ibuki (Swimsuit) are unvalidated.** They are tested only on synthetic sequences; no analyzed season has reviewed footage of them yet.
- **Ibuki (Swimsuit)'s portraits are missing from `skill_portrait_students.json`.** Roster reconciliation skips cards it can't map to a student, so on a reviewed roster her cards would be pushed onto a teammate's. Regenerate the join (`tools/build_portrait_student_join.py`, which needs the shittim portrait index) before reviewing rosters that include her.
- **A stretch that steals another card's spend** can't be returned to that card (Kisaki isn't walked before ownership, so the free-card rule in Step 3 doesn't cover her; Hina and Ibuki are covered). The cost check only flags it (`cost_mismatch_at_stretch`) when the stretch was clearly seen.
- **Other stateful families** (Mika, Neru, Shun, Noa, Kokoro, Hanako, Hiyori) are in the data file but not enabled. They need timers or footage (see `docs/stateful-card-tracker.md`).
- **Two quick 4-cost spends read as one drop of 8** are still one spend.
- **AUTO**: see below. Off by default.
- Calibrated on one video. Thresholds (similarity 0.55, copy 0.8/0.2, 3 sightings) need checking on S91.

## AUTO (`use_auto_state`, off by default)

The analyzer records the AUTO button colour per decoded frame (`frame_luma.auto_goldness`). With `use_auto_state`, it becomes AUTO stretches: gold readings (≥ 40, `data/auto_button_goldness.json`) less than `auto_min_span_ms` (500 ms) apart are joined, and stretches shorter than that are dropped. Analyses without `frame_luma` get no stretches, so nothing changes for them.

AUTO plays a card without a hold, so a raise may be missing. Inside an AUTO stretch, three extra rules apply:

| Rule | Applies when | Result |
|---|---|---|
| Spend ownership | No candidate was raised or disappeared at the spend | The card change whose replacement appears within `auto_replacement_window_ms` (1000 ms; p95 of spend → replacement on `6wAdicaJYZs`) of the spend owns it, if there is exactly one (`unique_auto_replacement_match`) |
| Card change without a spend | Outgoing and incoming cards are both confirmed, no spend is a candidate, and no cost run watched the change | A use timed at the last outgoing sighting (`auto_change`). If the cost was readable and did not drop, it is not a use (death, misread) |
| In-place spend | No card change can explain the spend at all | The one stateful card that stayed in its slot gets it (`in_place_cost`, tier 3) |

Diagnostics show the team's `auto_spans` and an `auto` flag on each spend.

**Measured on `6wAdicaJYZs`** (S89, analysis `reanalysis-postburst-profile3`, the baseline's rosters): the reviewed reference has 4 AUTO uses: Eimi 11:37.6, CH0247 17:52.4 and 17:59.4, CH0263 20:29.6. All four AUTO stretches end at those uses. The flag changes nothing there (187 uses either way). The card still rises under AUTO, so the existing raise and disappearance rules already credit all four. Two of those raises are seen one sample late. The new rules never fire, and the other AUTO stretches add no uses. They are untested on footage where AUTO plays many cards, or where a raise is never seen.

Not covered: Hina's 0-cost notes under AUTO still need a raise (`in_place_variant_advance`).

## Per-use facts in the release

Each use carries four more facts, written to `skill_card_uses/<video_id>.parquet` (release schema v5; one file per video beside `season.duckdb`, not a table) and to the diagnostics JSON. None of them changes which uses are found. The release file is `team_id UINTEGER, frame_index, video_time_ms, sid INTEGER, skill_card, rio_copy, auto, dim_start_video_time_ms, dim_end_video_time_ms, cost_reduction`: `skill_card` is the card id without `Skill_Portrait_`, and `sid` the student it belongs to (portrait join, then stateful family, base card, unique roster dev name; for a Rio copy the copied ally; NULL plus a `skill_use_sid_unresolved` warning otherwise). A use whose `sid` is not on the reviewed roster is counted in a `skill_use_sid_not_in_team` warning. The diagnostics JSON keeps `skill_card_id`/`character_id` and now names teams by the integer `team_id`.

| Column | Meaning |
|---|---|
| `rio_copy` | The played card was a Rio copy (the copy flag of the occupancy that left). Also true when the copy is credited to the ally's family in Step 5. In-place uses are never copies. |
| `auto` | The use's time is inside an AUTO stretch. Judged from `frame_luma.auto_goldness` whether or not `use_auto_state` is on; the flag only decides whether the stretches steer inference. False without `frame_luma`. |
| `dim_start_video_time_ms`, `dim_end_video_time_ms` | The screen dim the use ended, or null. |
| `cost_reduction` | `inferred_use_cost` when the use owns a spend. `0.0` when it owns none and the cost was one unbroken run of trusted readings, flat, from the raise to `free_use_cost_window_ms` (500 ms) after it (Hina's 0-cost notes, free Kisaki stretches). Null when the cost was not readable. |

**Dims** are not stored in the artifact. A hold's overlay darkens the whole screen, HUD included, and battlefield effects never reach the HUD. So each decoded frame also records the brightness of the in-battle pause button (`frame_luma.hud_luma`, `hud_anchor.py`): the native sprite (`data/hud_pause_native.png`) is template-matched once in a configured top-right region (`data/hud_pause_anchor.json`), then read at that box on every frame (~195 normal, ~74 held on hlRVktpP7mc). The search costs ~80 ms and reruns at most once per second while the button is lost; a read costs ~0.08 ms. When at least `hud_min_coverage` of the eligible frames have it, a dim is a run of frames below `hud_dim_ratio` of the rolling normal level (`detect_hud_dims`). Whole-frame luma, which lighting drift can fool into starting a dim seconds early, is the fallback for analyses without it. `load_dim_spans` (`analysis_reader.py`) rebuilds dims as the burst post pass found them (`burst_sampling.find_dims`): luma and `hud_luma` from `frame_luma`, scenes of the `sampling_reason = 'base'` frames, valid timer readings, and the `BurstSamplingConfig` recorded in `frame_sampling_policy_json` (the default if none). On `6wAdicaJYZs` the rebuilt dim ends account for all 4000 burst frames. A use takes the dim whose end is nearest its time within `dim_match_tolerance_ms` (500 ms), greedily by distance, so a dim belongs to at most one use and vice versa (`match_dims`). A held card dims the screen until the cast, so uses land 16-150 ms after the dim end (181 of 187 on `6wAdicaJYZs`). AUTO plays without a hold and usually has no dim. `infer_video_skill_card_uses_detailed(dims=...)` overrides the rebuilt dims, as `auto_spans` overrides the AUTO stretches.

## Measuring a change

```bash
.venv/Scripts/python.exe tools/score_skill_uses.py --truth <reviewed season.duckdb> --candidate new=<export season.duckdb> --video-id 6wAdicaJYZs --details
```

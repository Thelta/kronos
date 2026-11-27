# Skill-use inference audit — 2026-09-21

**Verdict: the implementation detects many obvious uses, but it still misses an obvious, visually verified real activation.** It recovers every labeled use in the existing excerpt fixtures. A new source-video check finds a missed Haruka (Dress) use, and controlled probes reproduce further missed uses and an incorrect outgoing identity.

This is an analysis of `src/kronos_analyzer/skill_card_use_inference.py`, not a change to the inference algorithm. The source revision is `e8221cd0e88638d86d640171828638e488f39b13`; algorithm version is `change-first-v4-restored-v2-selection-attempts`. The audited file's SHA-256 is `c9d60fcb03153a5fbe55a1593d17192a57eb222210cfb69b21e875b21317c240`.

**Confirmed real miss: Haruka (Dress), `6wAdicaJYZs`, 19:36.2.** Full-resolution frames were extracted from the local source video and visually inspected during this audit:

- At 19:36.0, her card is visibly selected, the targeting tooltip names Haruka (Dress), and the cost display is 6.
- At 19:36.2, the targeting overlay has disappeared and cost is 3. Corrected gauge evidence independently records a safe decrease from 6.4534 to 3.4998.
- At 19:36.6, her matching portrait and skill-activation banner are visible on the left. This confirms execution, rather than merely selecting and canceling a card.
- Current reviewed inference emits no use within two seconds of that execution. The relevant deduction is number 39 in stored team 7 (fourth gameplay team), with reason `no_supported_transition` and `cancelled_selection_transition_ids=[58]`. The same recognized card identity continues in occupancy 60 and is raised again; only its later use at 19:46.0 is emitted.

The failure is specific: lines 253–256 assume that resting and reselecting the same occupancy proves its earlier selection did not consume a card. Lines 422–429 then exclude that earlier selection from cost matching. Combined with one-use-per-identity-transition emission, this loses an actual earlier execution when the recognized identity continues across it. The visual evidence proves the miss; it does not require assuming why the card identity persists or attributing that persistence to a particular game mechanic.

The source frames are `tmp/skill-inference-audit-haruka/6wAdicaJYZs-1176000.jpg` (selection), `6wAdicaJYZs-1176200.jpg` (deduction), and `6wAdicaJYZs-1176600.jpg` (activation banner). `provenance.json` in the same directory records source video, exact decoder times, frame indices, and image dimensions. `replay-comparison.json` preserves the fresh replay comparison, the empty nearby-use result, and complete relevant deduction, transition, and occupancy records.

**What already works.** The seven relevant test files passed: 75 tests and six subtests. The nine saved S89 excerpts contain 12 labeled expected uses, and current inference recovers all 12 at their expected timestamps with their expected cost-evidence flags. Examples include CH0305 at 12:35.8, Eimi at 12:43.2 and CH0307 at 12:44.6 in `6wAdicaJYZs`, plus Toki at 22:14.4 in `EqZQpl38p2o`. Older investigation notes describing those uses as missed do not describe the current code.

Those excerpt tests are not an accuracy benchmark. They assert the presence of specific expected uses, generally without asserting the complete output sequence. Current inference emits 18 uses across the excerpts; the six additional outputs are unlabeled, not established false positives. The audit does not measure corpus-wide precision or recall.

Fresh replays of two complete local source analyses used the current implementation and frozen reviewed rosters. `6wAdicaJYZs` produced 181 uses, matching the existing restored-v4 event tuples exactly: 162 had both cost and position evidence, eight cost only, and 11 position only. All six previously inspected Ritsu/Kei/Aris/Himari/Niko recovery examples were present. `EqZQpl38p2o` produced 194 uses; the Toki uses at 22:14.4 and 23:56.2 both had cost and position support. Its previously reported false form-change use at 23:53.6 is now correctly rejected as `no_use_evidence`. The existing local frame montage was independently inspected during this audit and agrees with those three Toki outcomes. These checks validate specific known examples, not every event in either video.

**The core restriction.** This is replacement-driven inference. `_track_occupancies` creates a transition only when a slot acquires a different recognized `skill_card_id` (lines 230–243). `_infer_team_detailed` emits uses only while iterating those transitions (line 457). A selected card and a safe cost deduction do not independently create a use. Missing, empty and unknown slots remain gaps, and the last occupancy in each slot has no outgoing transition.

For an existing transition, recent raising plus a confirmed replacement can establish position-only use. Cost support needs a uniquely assigned deduction whose time is no later than replacement onset. Three identity observations within 1,000 ms confirm an occupancy by default. Position-only timestamps are estimates, while cost-supported timestamps use the first assigned deduction.

**Reproduced failures.** All scenarios below use 200 ms sampling, normal countdown progression, three card slots, and default configuration. Synthetic cost evidence is explicitly supplied as safe resolved points, so these failures do not depend on OCR or cost correction. `noise` denotes one deliberately corrupted recognition label for a card whose true identity is A in the constructed scenario.

| Scenario | Current result | Mechanism |
|---|---|---|
| Confirmed A raises at 400 ms, vanishes with a 5→1 deduction at 600 ms, and the clip ends before its replacement is identified. | No use. | No identity transition is created; even the disappearance-and-cost evidence has no candidate to support. This is an intentional limitation of the replacement-driven design. |
| A is confirmed for three frames; one frame says `noise`; A returns visibly raised at 800 ms; D then appears and is confirmed. Cost is unavailable. | No use; `outgoing_identity_unconfirmed`. | Every label change starts a new occupancy and resets confirmation (237–250). The returning A loses its earlier established identity; the final support check rejects it (476–478). |
| A is confirmed and raised at 400 ms; its last raised animation sample at 600 ms is mislabeled `noise`; D and a 5→1 deduction appear at 800 ms. | A confirmed use of **`noise` at 800 ms**, rather than A or an unresolved identity. | The A→noise transition ends before the deduction. The one-observation noise→D transition has movement plus cost, which bypasses outgoing confirmation (431–434, 477). The emitted identity comes directly from that occupancy (524–525). |
| A→D is recognized at 600 ms; a safe 5→1 deduction is observed one recognition sample later, at 800 ms; raising was not sampled. | No use. | The deduction must occur at or before replacement onset (417–418). The one-sample allowance for raised geometry does not extend this replacement boundary. |
| A→D occurs with the sole deduction at 600 ms. Another slot remains B until B→E at 6,000 ms. Neither slot has sampled raising. | The earlier A use becomes ambiguous and disappears. With B unchanged throughout, A at 600 ms is detected. | All occupancies spanning the deduction compete, regardless of how much later their replacement occurs (416–441). Future unrelated changes can remove an otherwise accepted earlier use. |
| A has clear raising at 1,600/1,800 ms, a deduction at 1,800 ms, and delayed replacement at 4,000 ms. Add an earlier, movement-free deduction at 600 ms. | The clear 1,800 ms use disappears; `multiple_separate_deductions`. Without the early deduction, it is detected. | The early deduction gets weak temporal ownership. The later deduction has unique position support, but nonconsecutive assigned deductions are all discarded (459–469). The fallback raise is too old to rescue the use. |

These are six deliberately selected failure cases, not six randomly sampled uses. Five controls behaved as expected: clean position-plus-cost use, position-only use, cost-only use, a canceled selection with no use, and the delayed-replacement use without the competing earlier deduction.

**Integration matters.** The reviewed export path supplies roster-reconciled identities, roster-aware corrected costs, and the source analysis FPS (`reviewed_export.py`, lines 395–422). Calling the public inference API directly on an analysis file does not automatically perform that reviewed-roster reconciliation. Its output should not be assumed equivalent to a reviewed export. The legacy season-database path also explicitly selects a different cost policy.

This difference was reproduced on `6wAdicaJYZs`: the direct API produced 179 uses within the same five reviewed teams, compared with 181 using reviewed context. There were eight raw-only and ten reviewed-only event tuples, including differing card identities; the two-use net difference conceals those substitutions. Reviewed roster reconciliation left zero unresolved detections in this replay.

**Recommended order of work.** First separate execution candidates from identity transitions: an observed cost-backed execution must remain possible when the recognized card identity continues, and a later reselection must not automatically erase it. The new Haruka sequence should become a regression fixture. Then preserve the strongest locally matched execution evidence when a weaker temporal candidate competes, rather than discarding both. Handle brief identity excursions without losing the established outgoing identity or confidently naming the excursion as the user of the skill. Finally define explicit behavior for terminal disappearance and cost/replacement sampling skew. Keeping every observed transition in diagnostics is compatible with maintaining a separate stable identity and execution candidate state.

Validation should include complete manually labeled sequences with both uses and non-uses, not only expected-use inclusion checks. In particular, add paired controls for the future-replacement and multiple-deduction failures and shift the existing animation-misread deduction by one sample. A broad replacement timeout alone would conflict with legitimate delayed replacements already covered by tests.

**Reproduction artifacts.** Local, ignored audit files preserve the inputs and complete diagnostics:

- `tmp/audit_obvious_skill_uses.py`: executable pure-Python reproduction of all 11 controlled cases.
- `tmp/audit_obvious_skill_uses.json`: inputs, expected/actual card timestamps, and inference diagnostics from that script.
- `tmp/skill-inference-audit-fixtures.json`: results for all nine saved excerpts, including unlabeled additional outputs.
- `tmp/skill-inference-audit-current/EqZQpl38p2o-reviewed-checks.json`: three asserted Toki checks, provenance, and full event records from the fresh source replay.
- `tmp/skill-inference-audit-current/EqZQpl38p2o.json`: complete current replay diagnostics for that video.
- `tmp/toki_2353_diagnostic.jpg`: existing frame montage independently inspected for the Toki form-change and later execution.
- `tmp/skill-inference-audit-haruka/`: newly extracted source frames and provenance for the confirmed missed Haruka execution.

Run the probes from the repository root:

```powershell
.\.venv\Scripts\python.exe tmp/audit_obvious_skill_uses.py
```

The existing test files exercised were `test_skill_card_use_inference.py`, `test_skill_replacement_cutoffs.py`, `test_skill_s89_regressions.py`, `test_slot_activation_tracking.py`, `test_selection_attempts.py`, `test_roster_skill_recognition.py`, and `test_replay_skill_inference.py` under `tests/`.

## Follow-up: isolated simpler prototype

The subsequent experiment in `tmp/simple_skill_probe/simple_inference.py` tests the user's requested card-change/raise/cost rule while reusing existing geometry and cost extraction. It recovers all 12 earlier labeled fixture uses and both visually verified Haruka executions. It passes 13 cancellation/disappearance controls and four further checks covering two actual executions and two false animation identities. Nine of the eleven original controlled audit probes pass; two identity-noise cases still fail. The first prototype produced two extra false uses; a small position-only identity filter removed those while preserving all 14 original labeled source uses. The baseline and final results are both retained.

See `tmp/simple_skill_probe/README.md` for the exact rule, reproducible commands, retained failures, and sampling/label limitations. These are development examples, not a held-out accuracy benchmark. Production inference was not changed.

## Follow-up: user review of the full-video result

The prototype generated 192 uses across the five reviewed teams in `6wAdicaJYZs`. The user's subsequent ten marked windows exposed errors that the earlier positive fixtures did not cover. Source-frame inspection confirms phantom card identities during EMPTY/exit animations, stolen raise/cost evidence, reversed fallback anchors, and a missed Hoshino spend at a gauge/badge source boundary. A two-observation identity filter does not resolve these errors: bogus animation identities can persist for two samples, and cost-supported candidates bypass that filter.

The reviewed corrections produce 191 uses: seven row edits, two false-use deletions, and one missing-use insertion. These are source-verified data corrections, explicitly recorded separately from the algorithm provenance. They are not algorithm fixes or evidence of held-out accuracy. Source footage supports the existing Haruka → Seia order at approximately 16:45 and 17:45, and the same order after replacing false Rio with Seia at 18:21; those differences from the user's notes were raised explicitly.

The complete observations, source frames, per-window proposals, regression labels, and protected database-update reports are under `tmp/simple_skill_probe/user_review_20260921/`. Its `README.md` lists every reviewed window and explains the remaining algorithm failures. The inference implementation remains unchanged.

## Follow-up: implemented fixes in the simple generator

The next iteration, `tmp/simple_skill_probe/simple_inference_v2.py`, addresses these causes instead of patching output rows: weak classifications cannot replace the outgoing identity or win raise attribution; geometric reference boxes remain usable during rapid chains; pre-spend raised samples outrank later selections; and a separate badge helper admits a tightly corroborated one-sample gauge/badge rounding lag. No unit or timestamp rules were added.

On all 6,649 full-team observations, v2 generates the exact 191 reviewed schema rows without event overrides. The ten reported windows pass all 16 positive labels and nine forbidden-row rules. Earlier 14 source labels, 13 synthetic controls, three additional rapid-chain labels, and 28 focused tests pass. The original stress suite still has two failures with confidently wrong identities (9/11 pass). Similarity cutoffs 0.25–0.50 produce identical full-video rows; this does not establish calibration for other videos.

The reviewed database was re-exported with v2 provenance, retaining previous manual-review history and all other videos. Details and commands are in `tmp/simple_skill_probe/SIMPLE_V2.md`; generated rows and installation verification are under `outputs/simple-skill-whole-video/6wAdicaJYZs/v2-20260921T192929Z/`. Production's original 607-line matcher remains unchanged; these fixes are in the isolated simple generator used for the requested video.

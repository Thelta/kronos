# S89 training export assessment

Assessed 2026-09-20. Scope: planning only; no training samples exported and no review or analysis records changed. “Starts” was clarified to mean star ratings.

## Conclusion

The source media and model evidence are available. Reviews provide a useful candidate queue, but they establish team membership and team attributes, not explicit image-level training labels. Build a candidate export plus crop/box adjudication step before producing training-ready datasets.

## Measured inventory

Read-only inspection of `outputs/roster-review/S89.duckdb` and all 186 referenced analysis databases found:

| Measure | Count |
|---|---:|
| Videos, existing analysis files, existing source videos, existing thumbnail images | 186 each |
| Disabled videos | 25 |
| Latest review verdicts: confirmed / corrected / not a team | 243 / 226 / 49 |
| Current exportable roster members | 2,814 |
| Members with recorded stars / without stars | 2,561 / 253 |
| Current segments marked for re-review | 0 |
| Recorded evidence-wrong exclusions | 0 |

Candidate discrepancies from `deviation_training`, using `signal_status='claimed'` and excluding agreed rows:

| Signal | Extra identities | Missing identities | Segments | Videos |
|---|---:|---:|---:|---:|
| Skill cards | 26 | 16 | 17 | 11 |
| Thumbnail portraits | 59 | 87 | 32 | 21 |

These are roster-level discrepancies, not image counts or paired corrections. One wrong identity can create an extra and a missing row. The card signal also has 36 missing-member rows from abstentions, which must be diagnosed separately.

For thumbnail identities shared by reviewed truth and the frozen claim, a join to latest-ingest claim evidence yielded 1,431 comparisons, 1,418 with reviewed stars, and 89 star mismatches. This is a preliminary queue, not verified star-training truth: the frozen claim does not preserve star evidence or an image pointer, and the reviewed value describes the gameplay team rather than necessarily the thumbnail pixels.

Across all 186 videos, including disabled ones, thumbnail association statuses were 105 exact team-count matches, 61 count mismatches, and 20 without a reconstructable team. Stored reconstructed slots were 2,408 recognized, 43 missing, 80 unresolved, and 1 empty. These totals cannot be substituted for the reviewed error counts: they have different scopes and omit portraits in rows that were never reconstructed.

## Requirements by category

| Category | Available evidence | Required label/work | Training destination |
|---|---|---|---|
| Wrong skill-card identity | `skill_detections`: frame/time, detection index, ROI and box, predicted skill/character IDs, confidence, top matches, selection/rejection state; original video | Extract the exact inference crop, verify actual card identity and form/variant, save corrected `skill_card_id` and `character_id` | Skill retrieval/classification |
| Portrait not found | Original thumbnail, reconstructed rows/slots, missing/unresolved state and rejection reason | Distinguish absent detector proposal, rejected identity, layout failure, and team-association failure. Manually annotate genuinely missed boxes and review all relevant boxes in the image | YOLO for detector misses; portrait classifier for usable rejected crops; regression cases for layout/association |
| Wrong portrait identity | Thumbnail hash/dimensions, analysis ID, team/slot, box, prediction and top matches | Link corrected identity to the particular visible crop; confirm the thumbnail actually depicts the corrected person | Portrait identity head |
| Wrong portrait stars | Same portrait crop and predicted color/count/probabilities; reviewed encoded star | Verify visible star color/count on that exact crop; allow unreadable/unknown independently of identity | Portrait auxiliary star head |

Do not pair extra and missing identities automatically. The card signal uses an aggregate frequency floor (0.02 in the current ingest), so it misses transient errors below the floor and confusion between two students who are both in the correct roster. Mine raw detections for those cases too, but retain them as candidates until verified. Team membership alone does not identify a particular skill variant.

Missing thumbnail slots explicitly have no detection box. A missing roster member therefore cannot simply be exported as an image crop. Conversely, an unresolved slot may already have a useful box. Reconstructed slot counts also do not enumerate completely missed rows.

YOLO annotations must cover all target objects in each training image; labeling just the previously missed portrait would teach the detector that the other visible portraits are background. Review existing boxes before treating them as ground truth. Keep full thumbnails for detector training so their layout, scale, and background survive.

## Review and provenance gaps

1. `truth_claim` freezes identity/rank/confidence and `truth_scan` freezes coverage, but neither freezes the detailed evidence JSON, crop, thumbnail analysis ID, or source analysis hash. Preserve those in the candidate export and flag any ambiguous connection to the reviewed ingest.
2. `deviation_training` handles evidence-wrong exclusions but is not sufficient as the export eligibility gate: apply current-segment, disabled-video, verdict, reattachment and re-review rules consistently with the reviewed exporter. Resolve reattachments explicitly rather than losing inherited truth or using stale segments.
3. There are no evidence-wrong marks in S89. This does not establish that every uploader thumbnail matches gameplay. A correct reading of a misleading thumbnail is not a model error. Existing exclusions are per identity, not specific to star attributes.
4. Of 2,814 exportable members, 653 have `slot_source='form'`; those ordinals are not proven thumbnail positions. Even other signal positions require a verified thumbnail-team association before matching crops by slot.
5. The review uses star codes 11–15 and 21–24. Training uses color/count and a ten-class yellow 1–5 / blue 1–5 representation. Explicitly translate valid reviewed states; never interpret 21 as a count or manufacture blue-5 labels.
6. The portrait training loader currently constructs star targets for nonempty rows using `int(row.star_value)`. Identity-only real crops with unknown stars need per-head label masks and corresponding loss handling, or must be excluded until stars are labeled. Do not invent star labels merely to satisfy the loader. Check other auxiliary-target requirements in the same integration step.

## Proposed export contract

Use one image-grounded annotation manifest with separate predictions and human labels, then adapters for the training formats. Each sample should include:

- Stable sample ID, season/video ID, source media path and hash, analysis fingerprint/ID, model/config provenance, and review verdict sequence.
- Segment frame bounds; skill frame index/time/detection index, or thumbnail team/slot/detection index.
- Original image dimensions, original pixel box plus normalized box, exact crop transform, and exported image checksum. Reuse inference crop rounding/padding rather than assuming a raw rectangle is equivalent.
- Error categories (multiple allowed), original predictions/scores/top matches, independently verified identity and star labels, and per-label validity flags.
- Annotation status, reviewer/time, rejection reason, and split/group ID. Unconfirmed candidates stay outside training-ready manifests.

Produce three training outputs: skill crops, portrait crops with identity/star supervision, and fully labeled thumbnail detection images. A wrong identity plus wrong stars should be one crop with two labels, not duplicated samples.

JSONL plus lossless images is a useful inspectable intermediate. Existing character/skill trainers accept manifests and uncompressed WebDataset shards; adapt verified rows to the shared schemas. YOLO can use its reviewed-real directory workflow or detection WebDataset shards. In WebDataset mode, explicitly include real samples in the shards: the trainer does not also merge the legacy real-data directory.

## Implementation sequence

1. Snapshot reviews and inventory/fingerprint inputs. Export candidate records and diagnostics without changing source stores. Report stale evidence, missing assets, ambiguous identity mappings, and association failures separately.
2. Generate skill contact sheets and thumbnail crop/box review material. Sample temporally distinct skill failures instead of thousands of adjacent nearly identical frames. Include low-frequency and within-roster confusions beyond aggregate discrepancies.
3. Add image-level adjudication: correct skill variant/portrait identity, draw missed boxes, confirm all detector boxes, correct stars, or mark individual labels unknown/source mismatch/not a model error.
4. Export verified datasets, preserving canonical identity mappings and real-data provenance. Implement partial-label support where needed.
5. Deduplicate before splitting. Keep frames from a video and all crops from a thumbnail together; also group duplicate or near-duplicate thumbnails across videos. Freeze a held-out real-data evaluation set and mix training examples with existing synthetic data and verified correct examples.

Acceptance checks should cover crop geometry, hash/provenance validation, star conversion, missing-label masks, disabled/stale/reattached review handling, complete detector labels, stable deduplication, split leakage, and successful loading by the intended trainers. No model training is needed to finish the initial exporter.

## Relevant code

- `src/kronos_analyzer/roster_review/schema.py`: review schema and deviation views.
- `src/kronos_analyzer/roster_review/signals.py`: aggregate card claims and thumbnail slot evidence.
- `src/kronos_analyzer/reviewed_export.py`: current/reattached review interpretation.
- `src/kronos_analyzer/thumbnail_analysis.py`: thumbnail records and missing-box invariant.
- `src/kronos_analyzer/raid_skill_store.py`: frame-level skill evidence.
- `packages/kronos-shared/src/kronos_shared/synthetic.py`: training manifest schemas.
- `packages/kronos-train/src/kronos_train/data.py`: portrait targets and star encoding.

The existing season/review bundle is a release-data exporter, not an image-training exporter; add a distinct training-export path.

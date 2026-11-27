# Training review

Launch one local web app from the Kronos repository:

```powershell
uv run kronos-analyzer skill-review-serve
```

Open <http://127.0.0.1:8732>. Preparation, labeling, progress, cancellation,
and export all happen in that page. The defaults are the S89 roster review
database and `D:/kronos-training/skill_canonical/skill_embeddings.duckdb`.
The server account needs read access to those assets and the source videos.
Use `--workspace` to choose a separate review workspace or `--port` to change
the local port. Do not run two servers against one workspace.

Use the **Review** selector to switch between **Wrong skill cards** and
**Wrong thumbnail identities**, **Wrong thumbnail stars**, or **Missing thumbnail
portraits**. Each mode has its own queue, decisions, settings,
and exports. Thumbnail state lives under `thumbnail-identities/` in the same
workspace. One preparation/export job runs at a time across both modes.

## Skill cards: prepare and review

Click **Prepare review**. The app snapshots eligible reviewed rosters and
fingerprints the analysis artifacts, video paths/size/mtime, canonical cache,
and student mapping. It reads originals without changing them. Video contents
are not fully hashed; extracted crops have SHA-256 checksums.

Preparation scans all eligible teams, including rare conflicting predictions
that did not pass the roster signal's frequency threshold. It uses nonempty
detections outside the roster's viable card set. Within-roster identity or form
confusion and false empty predictions are outside this first version.

For each crop, saved embeddings are compared against every canonical rendering
of every roster-valid card. Each card's score is its best cosine similarity;
the highest-scoring card is preselected. Alternate skill forms remain separate
choices. Invalid embeddings, incomplete roster coverage, and tied winners
remain unresolved. Model, canonical source, and preprocessing incompatibilities
block that video's preparation and appear in diagnostics. No model inference
is run during preparation.

One video is published at a time, after matching and sequential frame decoding.
Refresh the queue to review completed videos while the remaining batch runs.
Cancellation is cooperative; completed videos and decisions survive. Prepare
again to resume. An interrupted video is retried from its beginning.

To reduce repetition, the app keeps the earliest crop per second, team, stable
slot, and original/proposed card pair. Detections without a stable slot are kept
separately. Exact duplicate crops within a team/proposal are collapsed.

The grid shows 24 crops per page with canonical references and ranked alternatives.
Change an incorrect suggestion, or use **Accept page** / **Accept selected**.
Only displayed, resolved, pending crops are bulk-approved. No unseen frames
inherit a decision. Frame context, reject reasons, skip, and undo are available
on each crop. Changing a label returns it to pending for confirmation.

Decisions save immediately in the workspace's separate SQLite database. Changes
to input fingerprints invalidate prior candidates rather than transferring
their approvals to new evidence. The original history remains stored.

## Thumbnail identities

Select **Wrong thumbnail identities**, then **Prepare review**. Defaults use
`outputs/kronos_arcface.onnx` and
`D:/kronos-training/portrait-canonical/portrait_embeddings.duckdb`.
The model and cache must have compatible model hashes and preprocessing.

Only current thumbnail analyses with an exact team-count association
are eligible. Ordinal order is not trusted: rows may be reordered relative to
gameplay. A row must have a unique best overlap with a current reviewed roster,
covering a strict majority of its members (at least three recognized identities).
Unresolved predictions do not anchor alignment. Multiple rows competing for the
same roster, ties, and insufficient overlap are excluded with diagnostics.
Eligible gameplay segments must match current confirmed/corrected bounds.
Teams marked as wrong thumbnail evidence
are excluded. Ambiguous associations and unavailable images appear in diagnostics.
Thumbnail image checksums must still match the original analysis.

The queue mines detected nonempty portrait boxes whose identity is outside the
reviewed team, plus unresolved detections that still have a box. Missing boxes,
empty predictions, and recognized within-roster confusions are not mined.
This does not recover missed portrait detections or correct star ratings.

The app crops the original thumbnail using the saved detector boxes, reruns
the portrait embedding model in CPU batches, and selects the closest canonical
portrait among the reviewed team's identities. References, English names,
natural sorting, page approval, rejection, skip, undo, and source context use the
same UI as skill review. Ties, invalid vectors, and incomplete roster galleries
remain unresolved. Candidates are published per video and preparation resumes
completed videos on subsequent runs.

Thumbnail exports contain `SyntheticClassificationRow` records and
`portrait-real-*.tar` shards. They set `identity_only: true` and leave star labels
unset. The updated portrait trainer learns identity and nonempty status from
these rows; its loader, losses, and evaluation mask unreviewed star/assist
targets. Use this repository's updated trainer when consuming these exports.
Original detections and reviewed rosters are never overwritten.

## Thumbnail stars

Select **Wrong thumbnail stars** and **Prepare review**. This mode needs only the
review database and original thumbnail images; it does not rerun a model or load
a canonical gallery. It uses the same row-to-roster alignment safeguards as
identity review. Only recognized identities that belong to the linked reviewed
team are eligible. A member is matched by student identity, never slot position.

The queue includes model star readings that differ from recorded reviewed stars,
and unknown model readings. Unknown model readings without a reviewed star start
unresolved. Known predictions without a reviewed comparison are not mined.
Each crop shows the model reading and reviewed suggestion separately. Confirm
what is visible in the thumbnail: gameplay stars are a suggestion, not proof.
Use **Model reading is correct** if the thumbnail agrees with the model, choose
another rating, or reject unreadable crops. The selector contains yellow 1–5 and
blue 1–4, with no fabricated blue-5 state. Bulk approval applies only to displayed
resolved pending crops, just as in the other modes.

Star exports use `portrait-stars-*.tar` and `SyntheticClassificationRow` with
`stars_only: true`. They train star color/count and nonempty status, while
identity, assist, and unannotated star-box targets are masked. Evaluation also
uses independent target masks. Consume them with the updated portrait trainer,
alongside synthetic data and the canonical gallery. Export rechecks the image,
row association, and reviewed star values. Star decisions live in the workspace's
`thumbnail-stars/` directory and do not change identity-review decisions.

## Missing thumbnail portraits

Select **Missing thumbnail portraits**, then **Prepare review**. The queue contains
one full thumbnail per eligible reviewed video, including count mismatches and
failed row reconstruction. All eligible thumbnails are included because a fully
missed row may leave no missing-slot record. Missing/unresolved slot counts are
hints, not labels. Unresolved identities that already have good boxes do not
necessarily indicate a detector error.

Existing valid slot boxes are prefilled. Use **Draw missing box** to drag a box
around an entire portrait card. With **Select / move / resize**, click a box to
select it, drag inside to move it, or drag its bottom-right handle to resize.
Delete false detections, use **Undo box edit** for local edits, and zoom to inspect
small portraits. **Save boxes** stores a draft without approving it. Unsaved edits
block queue navigation and trigger the browser's normal leave-page warning.

Inspect the entire image, then tick the completeness confirmation and choose
**Accept complete image**. Acceptance is per image; there is no bulk acceptance
for this mode. All visible target portraits must be labeled, not only previously
missed ones. An explicitly confirmed empty annotation is permitted for an image
with no portrait cards. Skip/reject excludes an image from exports; saved decisions
have undo history. Detector review does not change any source analysis.

Export produces full-resolution PNG images, normalized single-class YOLO labels
(`0: portrait`), a `data.yaml`, provenance, and `portrait-detection-*.tar` shards
with PNG/TXT/JSON components for the existing YOLO WebDataset training path.
Duplicate images share a split and conflicting annotations block export.
Detector shards use train/val (the classifier's two held-out buckets become val).
These are supplemental samples: combine them with synthetic shards; small exports
may lack one split. Full Ultralytics training requires the training environment's
optional dependencies. Annotations are in `thumbnail-detection/` under the app
workspace. Export revalidates source eligibility, thumbnail evidence, and pixels.

## Export (both modes)

**Export accepted** freezes the currently accepted decisions and creates a ZIP
download containing:

- `images/*.png`: unique approved crops, using the inference crop geometry.
- `manifest.jsonl`: classification records for the selected mode's trainer.
- `skill-real-*.tar`, `portrait-real-*.tar`, or `portrait-stars-*.tar`: uncompressed WebDataset shards,
  up to 1,000 samples each.
- `provenance.jsonl`: original predictions, alternatives, crop/source hashes,
  reviewed roster reference, saved decisions, and duplicate provenance.
- `dataset.json`: dataset summary and split groups.

Identical crops with different accepted labels block export. Duplicates are
collapsed, with all approval provenance preserved. Splits hash video groups into
80/10/10 train/validation/test buckets; videos sharing identical accepted crops
are grouped before splitting. Small exports need not contain every split.
An unchanged accepted set produces the same split assignments. Adding a duplicate
that joins previously separate videos can change their group and split; use a
published export as an immutable training version.

These are supplemental real samples. Combine them with existing synthetic data,
empty-card examples, and the canonical gallery. The skill trainer requires empty
examples; this exporter does not invent them. WebDataset mode must explicitly
include both the synthetic and reviewed-real shard patterns.

Export checks current roster/source eligibility again. If inputs have changed,
prepare again before exporting. Canceled or failed exports have no download link;
only a complete bundle is published. During export, review may continue, but
new decisions appear in the next export.

## Validation

`tests/test_skill_review.py` covers ranking and alternate forms, invalid/tied
embeddings, crop geometry, representative sampling, transactional decisions,
stale pages and sources, disabled/reattached rosters, cancellation, resumption,
duplicate grouping, HTTP access controls, and JSONL/WebDataset export readers.

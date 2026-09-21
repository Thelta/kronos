# Skill training review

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

## Prepare and review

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

## Export

**Export accepted** freezes the currently accepted decisions and creates a ZIP
download containing:

- `images/*.png`: unique approved crops, using the inference crop geometry.
- `manifest.jsonl`: `SkillClassificationRow` records for the existing trainer.
- `skill-real-*.tar`: uncompressed WebDataset shards, up to 1,000 samples each.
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

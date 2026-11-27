# Native skill-card state contract

Skill training, ONNX exports, and analysis artifacts now use contract version `1`. The ordered state head is `normal`, `flash`, `dim_gauge`, `disabled_gauge`, `empty`. Copy status is an independent binary head. There are nine valid combinations: each of the four nonempty states with copy false/true, plus empty with copy false.

## Data and training

Each `SkillClassificationRow` accepts optional `native_state` (one of those exact strings) and `native_copy_state` (JSON boolean). Empty rows must not carry a nonempty identity or copy true. Empty rows always get `native_state: empty` and copy false, even when the labels are omitted. Missing state or copy labels remain unsupervised; `render_mode` never supplies a native label. Existing identity-only examples can train the embedding without supervising either new head.

The actual training query split must contain all five labeled states and both nonempty copy classes. Training prints counts for all nine combinations, including zero counts. Gallery selection can remove examples, so check coverage in the resulting query split. The loss is identity cross entropy on nonempty cards plus state cross entropy on labeled cards and copy BCE on labeled nonempty cards. Default weights are `1.0`, `0.2`, `0.2`. Batches without supervision for a head safely contribute zero. Evaluation includes ordered state confusion, per-state support/precision/recall/F1, and copy precision/recall/F1.

Use the updated `packages/kronos-train/configs/skill_arcface_v1.sample.json`; it includes `skill_state_contract_version: 1`, `state_weight` and `copy_weight`. Old `empty_weight` configs and empty-head checkpoints are rejected. Checkpoints record the version and ordered states. Training the new heads requires a fresh native-label training run; old skill checkpoints cannot resume it.

## Export and runtime

ONNX outputs are exactly `embedding`, `identity_logits`, `state_logits`, `copy_logits`. The new head shapes are `(batch, 5)` and `(batch,)`. Metadata contains `skill_state_contract_version: 1` and `native_skill_states` in the fixed order. Runtime rejects missing, reordered, obsolete or malformed contracts.

Runtime uses softmax argmax for state. `empty_probability` is the softmax empty component; `empty_flag` comes only from the argmax, even when empty probability is below 0.5. The former skill empty threshold has been removed. `RaidSkillConfig.copy_probability_threshold` defaults to `0.5`; final copy is always false for empty cards. Native state, ordered probabilities, copy probability and final flag are carried through both single-frame and batch analysis. The viewer displays state and copy status.

Each detection also stores `card_luma`: the mean Rec.601 luma of the middle 60% of its recognition crop, in `skill_detections` and on `RaidSkillResult`. While a card is held to pick a target, the screen dims except that card. On S90 and S89 footage the held card keeps about 0.9–1.0 of its own normal brightness, and the other cards drop to 0.3–0.5. This shows which card is held and when the player switches cards, even when the held card's crop is unreadable. A slot with no detection during a hold is the held card when both other cards are dimmed. Older analyses have no column, and the reader returns None for them.

The convenience flags are derived: `full_color_normal` means normal, `full_color_flash` means flash, `full_color_clock` means dim_gauge, `bw_clock` means disabled_gauge, and `empty` means empty. They are properties and serialized values, not redundant database columns. Skill-use inference continues using its existing rules.

## Regenerating artifacts

1. Regenerate the skill dataset with explicit native labels and check coverage.
2. Retrain the skill model with the updated config, then export the new ONNX model.
3. Regenerate all canonical embedding caches using that model. Existing fingerprint validation rejects caches from the previous model.
4. Re-run video analysis and downstream normalization/season/review preparation. Standalone skill databases now use schema `4`; unified analysis databases use schema `12`.

Old analysis databases and old model/config artifacts are intentionally rejected with regeneration guidance. There is no compatibility mode or schema migration. Other model families, including the character empty head, keep their existing contract.

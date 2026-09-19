# Skill-use inference

Reviewed export constrains saved skill-card evidence to the confirmed or corrected
roster for each eligible team segment before inferring uses. Portrait-to-student
mapping retains distinct card variants. Raw analysis artifacts are not modified.

An in-roster winner in the stored global top matches is also the best roster
match. If no unique match is present, saved embeddings are compared against a
compatible canonical cache, restricted to roster members. The default cache is
`skill_embeddings.duckdb` beside the canonical shard recorded in the matches;
`reconcile_roster_skills` also accepts an explicit cache path. Model and canonical
source hashes must match the analysis. Without supported evidence, the identity
is cleared and reviewed export emits a `roster_skill_unresolved` diagnostic.
Legacy artifacts can retain an existing in-roster identity. Analysis-only
inference has no reviewed roster and continues to use original detections.

Each fixed slot tracks its current card occupancy and pending raised activation.
A replacement closes the outgoing occupancy before the incoming card's raised
geometry is processed. Thus a raised incoming B never extends outgoing A's
activation. A single recognized raised observation followed by replacement is
enough; brightness and positive cost drops are not required. Other slots' identity
changes do not veto that transition. Unknown identities preserve occupancy but
do not extend raised evidence. A raised burst separated from the preceding one
by more than 400 ms of video time replaces the pending burst within that occupancy.

Replacement matching uses at most 400 ms of countdown elapsed time after the
outgoing card's last raised observation, or 4,400 ms for `Skill_Portrait_rio`
(including its mapped `Skill_Portrait_CH0158` alias, but not `Skill_Portrait_rio_battle`). Unraised replacements remain candidates until
a unique cost-drop episode supports them within the same deadline from the drop.
A late raised activation cannot bypass its deadline through cost fallback.
Frozen game time is valid; missing, held, invalid, or increasing timers use recognition
sample count divided by recognition FPS instead. Reviewed export supplies the
artifact's analysis FPS; the standalone configuration defaults to 5 FPS.

Identity confirmation is currently disabled. In `_reconcile_identities`, change
the `if False` branch to `if True` to restore temporal voting and flicker
collapse. Matching then checks the first supporting replacement observation,
even when its identity was confirmed later. No CLI flag is required.

Raised-card uses retain their first raised observation as the reported use
timestamp. A unique cost episode supplies the observed net gauge decrease.
Every emitted use is `confirmed`; `cost_evidence` and nullable cost values record
whether cost could be resolved independently. A flat or rising gauge does not
veto a raised-and-replaced use, and does not imply a known zero skill cost.

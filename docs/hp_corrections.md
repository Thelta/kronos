# HP correction evidence

The downstream HP normalizer repairs OCR evidence without changing the raw
analysis artifact. Each timeline tick retains `raw_boss_remaining_hp` and
records how its normalized value was selected in `hp_evidence_status`.

## Reproduced failures

- `outputs/youtube/S89/analysis/0M9Ve8T_4ZE.analysis.duckdb`, attempt 1,
  team 3, frame 22956 at 382.600 seconds: stored HP changes from `109,255,974`
  to `10,925,564`. The source frame at
  `outputs/youtube/S89/videos/0M9Ve8T_4ZE.mp4` shows a skill popup covering the
  leading HP digits. Primary OCR recovers to `109,210,005` at frame 23064.
- `outputs/youtube/S87/analysis/VvGNaTATPvI.analysis.duckdb`, attempt 1,
  team 2, frame 21768 at 362.800 seconds: stored HP changes from `134,458,452`
  to `34,458,452`. Primary OCR later recovers to `134,381,873` at frame 22164.
- `outputs/youtube/S89/analysis/QXAt13sC1ms.analysis.duckdb`, attempt 1,
  team 2: popup-covered frames around 455.661 seconds contain numeric evidence
  explicitly marked `total_hp_changed`, with totals such as `6,000,000`.
  Frame 10345 at 463.957 seconds reports `32,428 / 2,400,000,001` and has no
  later recovery before the team ends. The source frame in
  `outputs/youtube/S89/videos/QXAt13sC1ms.mp4` visibly shows
  `91,332,426 / 240,000,000`, partly covered by a skill popup. Before the fix,
  the normalized team exit was `32,428`, producing `105,157,106` damage.

Run `python tools/hp_drop_probe.py <analysis-db-or-directory>` to locate similar
decimal-prefix drops and see whether later primary OCR evidence recovers.

## Policy

- A numeric candidate carrying an explicit OCR issue is rejected, except for
  `remaining_hp_increased`. That issue is retained because the upstream reader
  emits it after a truncated value has poisoned its monotonic hold; the raw
  higher values are the evidence that lets the global path recover.
- A candidate total must match the team's consensus total when both exist.
  This prevents unrelated popup text inside the crop from gaining confidence
  merely because it repeats across many frames.
- A drop below 25% of the latest visible HP requires three numeric ticks of
  support. This threshold targets catastrophic digit loss while preserving
  ordinary damage changes. A genuine large burst remains accepted once it is
  sustained; an unconfirmed terminal value is marked
  `rejected_unconfirmed_large_drop`.

## Remaining uncertainty

When a popup covers the HUD until the footage cuts away, the exact ending HP is
not recoverable. The normalizer holds the last defensible value and marks the
bad evidence rather than inventing the hidden damage. For `QXAt13sC1ms`, this
changes the team exit to `102,192,706` and damage to `2,996,828`; the visible
source frame proves some additional real damage occurred, but the sampled OCR
evidence cannot determine its exact endpoint reliably.

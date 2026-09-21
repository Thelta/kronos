# Skill-use inference

`change-first-v4-restored-v2-selection-attempts` records card occupancies and every observed identity transition
before deciding whether a card was used. Short-lived cards are retained; no
one-second flicker collapse deletes intermediate identities. Initial population
is not a use. Unknown, missing, and empty observations remain explicit gaps and
do not create replacements or extend raised evidence.

Reviewed export first restricts saved card evidence to the team's reviewed
roster. Portrait variants remain distinct. Raw analysis and human review decisions
are never rewritten. Supported global matches are reused; saved embeddings can
be re-ranked using a compatible canonical cache when necessary. Unsupported
identities remain unresolved.

The current implementation restores the original v2 badge, geometry, and outgoing-identity fixes and includes the subsequent [selection-attempt fix](selection-attempt-matching.md).

## Evidence and matching

Each slot occupancy retains its recognized observations, confirmation time, and
all raised bursts. Three observations within 1,000 ms confirm an identity by
default. Confirmation determines evidence strength rather than whether a
transition exists. An incoming card's movement never supports its predecessor.
A short, unconfirmed replacement can establish a use only with both compatible
outgoing movement and a uniquely assigned deduction. After initial population,
an unconfirmed outgoing identity also needs both position and cost support;
a brief animation misread cannot establish a position-only use. Raised geometry
compares the highest card with the lowest resting card, so another card lowering
does not hide a new selection.

Cost evidence consists of individual adjacent safe decreases of at least 0.75
units. Unsafe observations split continuity. Deductions are searched within the
outgoing occupancy, including the replacement-onset frame. There is no cost-
supported replacement horizon and no Rio-specific deadline. A raised burst is
compatible when it overlaps the observed interval between the pre-deduction and
deduction samples, allowing geometry to first appear one recognition sample
after the deduction; an old canceled selection cannot claim a later deduction.

A deduction belongs to at most one transition. Compatible outgoing raised
geometry takes precedence, followed by a unique outgoing slot disappearance
(missing or empty immediately around the deduction); otherwise temporal
ownership must be unique.
Competing assignments stay ambiguous. Consecutive uniquely owned decreases can
be combined for one transition. Separated decreases within one occupancy are
not forced into a single use.

Position-only confirmation requires a confirmed incoming identity and a latest
outgoing raised observation within `position_only_proximity_ms` (default 1,000)
of replacement onset. Valid nonincreasing game time is used, including frozen
time. Missing, held, invalid, or increasing timers fall back to recognition
sample count divided by analysis FPS. A distant match remains in diagnostics.
Flat, rising, and unavailable costs do not veto position-supported uses and do
not establish zero spend. Form changes are treated like other transitions;
Toki-specific exceptions are deliberately deferred.

At a gauge-to-badge source barrier, independent adjacent reliable classifier
badge readings can establish a decrease. The lower reading must repeat, the
preceding safe gauge must corroborate the higher integer badge, and the only
correction barrier must be the explicit reliable-fallback source switch.
Unresolved costs and other barriers remain excluded. This never subtracts a
badge from a gauge value. Diagnostics distinguish `reliable_badge` deductions
from `resolved` deductions; the corrected gauge timeline is unchanged.

## Timing and public API

`infer_video_skill_card_uses` retains its tuple return type.
`infer_video_skill_card_uses_detailed` returns `SkillCardUseInferenceResult` with
uses, per-team diagnostics, and the effective config. Both support already-loaded
observations/summaries and externally corrected costs.

Cost-supported timestamps use the first matched deduction frame. `cost_before`
is the preceding safe value in the matched evidence source; `cost_after` is the last grouped deduction
value. `inferred_use_cost` is the observed net gauge or badge decrease, not a claim about
an exact skill price. The timing interval spans the preceding observation through
the deduction sample.

Without cost evidence, the timestamp is the last outgoing raised frame, marked
`position_estimate` in diagnostics. Its interval extends through replacement
onset. Selection-start time is preserved separately. Public uses remain
`confirmed`; their evidence flags and diagnostic timing method distinguish cost
from position support. Consumers requiring exact timing must inspect diagnostics.

## Export and diagnostics

The release database schema is unchanged. Its existing
`skill_use_inference_config_json` records `algorithm_version: change-first-v4-restored-v2-selection-attempts`.
Old incremental season databases with incompatible inference configuration must
be rebuilt rather than mixing algorithms.

Each exported video has `skill-inference/<video_id>.json`, containing the effective
config, uses, exported-team identifiers, occupancies, gaps, all raised bursts,
individual deductions, and every transition decision. Decisions identify
confirmation, ambiguity, or missing evidence, with selection time and execution
bounds. These sidecars are staged and rolled back with the database/timelines and
included in ZIP bundles. Raw observations need not be reprocessed to inspect why
a candidate was excluded.

## Comparing a frozen reviewed release

`tools/replay_skill_inference.py` replays local source artifacts against the exact
rosters and team boundaries in a baseline release. It does not require opening
the live review store. Choose a separate output directory; the baseline is read
only. The replay database retains baseline team/review metadata, replaces uses,
and writes diagnostics plus `comparison.json` and `comparison.md`. It is a
comparison artifact, not a regenerated full release bundle.

```powershell
.\.venv\Scripts\python.exe tools/replay_skill_inference.py `
  --baseline C:/Users/atilh/Downloads/reviewed-export/S89/season.duckdb `
  --analysis-dir outputs/youtube/S89/analysis `
  --output outputs/skill-inference-change-first/S89/season.duckdb
```

Use repeated `--video` arguments for focused replays, or `--compare-only` for an
already generated replay. Comparison uses time-aware chronological alignment: same-card matches within
10 seconds and candidate identity substitutions within one second. Timing
proximity disambiguates repeated card cycles.
Added/removed counts and timing shifts are diagnostics, not accuracy scores.

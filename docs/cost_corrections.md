# Cost timeline correction

`kronos_analyzer.cost_correction` resolves cost independently for each team.
It preserves the raw floating-point gauge and badge/classifier values and emits
a separate resolved value, source, reason, and `safe_for_inference` flag. Passive
regeneration bounds use elapsed battle time, so playback speed and video pauses
do not change the allowed rate. Video time is used only for the maximum repair
and source-gap windows; unknown battle time is called out in the reason.

## Selection policy

1. Use an accepted gauge reading within its observed gauge capacity.
2. Repair only a short, fully observed gauge excursion with valid gauge points
   on both sides. The default maximum span is 1.2 seconds. Missing HUD frames
   and rejected gauge frames are barriers and are never interpolated.
3. Use the badge only when existing diagnostics contain an accepted classifier
   decision with no issue, at least 0.9 magnitude confidence, a usable anchor,
and a second agreeing badge reading within 1.2 seconds. The first badge point
creates a source barrier; later agreeing badge points may be inference-safe.
4. Otherwise leave the resolved value null.

Inference continuity stops at nulls, badge fallback, source changes, long gaps,
and unexplained upward jumps. A later gauge reading cannot create a spend event
across one of those barriers. Gauge endpoints retain full precision; inferred
net spend is rounded to two decimal places to remove floating-point tails.

## Mechanics and uncertainty

The versioned rules in `data/cost_correction_rules.json` contain catalog-backed
student ids and finite upper bounds for normal capacity, passive regeneration,
opening grants, Dress Saori's eight-kill recovery (at most three activations),
New Year Aru's stack recovery, and Swimsuit Nagisa's CostOverload negatives.
Both distinct Swimsuit Shun records remain distinct: `10144` has the conditional
opening grant; `10143` does not.

Roster eligibility only makes a change possible; it does not prove the event
happened. Unknown roster members and unknown skill levels use bounded uncertainty
instead of proving a mechanic absent. A short negative run with possible
CostOverload, or a short excursion with a possible recovery, is left null when
the observations cannot distinguish the mechanic from a visual error.

## Measured replays

On `profile_ops_10/drumbarka1.analysis.duckdb`, the baseline flash readings are
repaired from `-2.191` to `0.620` at 467.4 seconds and from `-4.438` to `3.232`
at 1046.6 seconds. The sustained negative sequence from 139.2–148.6 seconds is
retained for a roster containing Swimsuit Nagisa; its one missing gauge sample
remains null. The popup-contaminated negative readings around frames 6462 and
6522 of `z8fwjuMFpxA` remain unresolved for a complete roster without
CostOverload rather than becoming false spends.

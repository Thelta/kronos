# Selection-attempt matching

Algorithm metadata: `change-first-v4-restored-v2-selection-attempts`.

This focused change fixes the team-2 Himari use at 7:12.4 and Niko use at
8:02.8 in 6wAdicaJYZs. Card identities and variant handling are unchanged.

A positively observed resting card ends its current raised burst. If that same
occupancy is subsequently raised again, the previous burst is marked cancelled
and cannot support a deduction, including through cost-only fallback. This is
not a replacement timeout and does not change the late-geometry allowance.
Lowering alone does not prove cancellation: without a subsequent selection,
the outgoing raise remains eligible through a delayed replacement.

Resting evidence requires three nonempty identified card detections, with the
slot's top within half the configured raised offset of the median card top.
This avoids treating every failed raised detection as a confirmed lowering.
Missing, empty, or unknown observations do not establish rest. The existing gap
tolerance remains available across missing geometry.

Diagnostics retain all raised bursts. `cancelled_raise_indices` identifies
excluded bursts in each occupancy; `cancelled_selection_transition_ids` records
which candidates were excluded for each deduction.

Validation covers separate raises across a short observed lowering, unknown
gaps, delayed replacements, cancelling A then using B, a later cancelled
selection competing for an earlier spend, and exclusion from cost-only fallback.
Two source fixtures include subsequent selections of the competing cards.

This is not a general Aris variant fix or a complete redesign of position-only
inference. The original v2 badge fallback, overlapping geometry, and outgoing
identity support fixes have now been restored alongside this selection change.
The combined suite passes all 109 tests and six subtests, including the seven
regressions that failed when the v2 implementation was missing.

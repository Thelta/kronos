"""Versioned native skill-card supervision and output contract."""
SKILL_STATE_CONTRACT_VERSION = 1
NATIVE_SKILL_STATES = ("normal", "flash", "dim_gauge", "disabled_gauge", "empty")
NATIVE_SKILL_STATE_COUNT = len(NATIVE_SKILL_STATES)
EMPTY_SKILL_STATE_INDEX = NATIVE_SKILL_STATES.index("empty")
NATIVE_SKILL_COMBINATIONS = tuple((state, copy) for state in NATIVE_SKILL_STATES for copy in ((False,) if state == "empty" else (False, True)))


def derived_skill_flags(state: str) -> dict[str, bool]:
    if state not in NATIVE_SKILL_STATES:
        raise ValueError(f"Unknown native skill state: {state!r}")
    return dict(zip(("full_color_normal", "full_color_flash", "full_color_clock", "bw_clock", "empty"), (state == item for item in NATIVE_SKILL_STATES)))

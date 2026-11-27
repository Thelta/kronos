"""The nine-state star field, and how each signal's evidence collapses onto it.

A star is displayed as two things -- a colour and a count -- but the two are not
independent: a student only shows blue stars after the yellow five are full, so
"blue 2" already implies "yellow 5". The owner's ruling is therefore that the
reviewer records ONE ordered value with nine states, which is the progression a
student actually advances along:

    yellow 1 .. yellow 5, blue 1 .. blue 4

Storage is ``truth_member.star``, an INTEGER, encoded ``10 * tier + count`` with
tier 1 = yellow and tier 2 = blue::

    yellow 1-5 -> 11 12 13 14 15
    blue   1-4 -> 21 22 23 24
    NULL       -> not recorded

Why not the obvious 1..9 ordinal: both encodings sort in progression order, but
1..9 fails *quietly* when someone downstream reads ``star`` as a plain star
count -- ``5`` happens to be right for yellow 5 and ``7`` silently becomes
"seven stars" instead of blue 2. 11-24 fails *loudly*: any consumer that treats
it as a count gets an absurd number on the first row it touches. Loud beats
quiet for a column that is about to be filled by hand and read for years. NULL
keeps its own meaning -- nobody recorded a star -- and no encoded value is ever
0 or NULL, so "not recorded" can never be confused with a real state.

Collapsing the signals is asymmetric because the two sources are shaped
differently:

``thumbnail``  carries ``star_value`` (1-5) and ``star_color`` (blue/yellow),
               already one colour and one count. A direct translation.
``l1_roster``  carries ``star_yellow`` AND ``star_blue`` as separate strings and
               sets BOTH on an advanced student (measured: 305 of 454 rows that
               overlap a thumbnail claim have both). Blue therefore wins when it
               is present -- reading yellow first would report every blue
               student as "yellow 5", which is where the corpus's apparent
               one-directional colour bias came from (see the module tests and
               the report: naive yellow-first gives 291 thumbnail-blue /
               l1-yellow rows and zero the other way; blue-first gives 10 and
               24, i.e. a small two-directional disagreement).

``description`` carries ``star`` (the yellow count) and ``weapon_star`` (the
               unique-weapon star, which IS the blue count). Weapon wins when
               present, as blue does for ``l1_roster``. The one reading that is
               not certain is a bare ``star 5``: uploaders routinely omit the
               weapon, so it may be yellow 5 or any blue. It is proposed but
               flagged, and never prefills a box on its own.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

YELLOW = "yellow"
BLUE = "blue"

_TIERS = {YELLOW: 1, BLUE: 2}
_TIER_NAMES = {1: YELLOW, 2: BLUE}

# How far each tier runs. Blue stops at 4 because the fifth advancement is what
# turns the yellow five into blue one; the corpus agrees (no blue 5 in any
# signal's evidence), but the cap is written down rather than inferred so a
# future reading of a blue 5 is rejected instead of silently stored.
_TIER_MAX = {YELLOW: 5, BLUE: 4}


@dataclass(frozen=True, slots=True)
class StarState:
    """One of the nine states, plus the code that goes in the store."""

    color: str
    count: int

    @property
    def code(self) -> int:
        return 10 * _TIERS[self.color] + self.count

    @property
    def label(self) -> str:
        return f"{self.color} {self.count}"


# The dropdown's option list, in progression order. Built once from the tier
# limits so the UI and the validator can never disagree about what exists.
STAR_STATES: tuple[StarState, ...] = tuple(
    StarState(color, count)
    for color in (YELLOW, BLUE)
    for count in range(1, _TIER_MAX[color] + 1)
)

STAR_CODES: frozenset[int] = frozenset(state.code for state in STAR_STATES)

_BY_CODE: dict[int, StarState] = {state.code: state for state in STAR_STATES}


def decode(code: Any) -> StarState | None:
    """``None`` for NULL, a blank, or anything outside the nine states.

    Permissive on the way in on purpose: this parses form input and stored rows
    written by older or hand-rolled callers, and the caller's alternative to a
    ``None`` is a crash that costs the reviewer the roster they were saving.
    """
    if code is None or code == "":
        return None
    try:
        value = int(code)
    except (TypeError, ValueError):
        return None
    return _BY_CODE.get(value)


def encode(color: Any, count: Any) -> int | None:
    """A colour and a count to a stored code, or ``None`` when unreadable."""
    if color is None or count is None or count == "":
        return None
    name = str(color).strip().lower()
    if name not in _TIERS:
        return None
    try:
        value = int(count)
    except (TypeError, ValueError):
        return None
    if not 1 <= value <= _TIER_MAX[name]:
        return None
    return 10 * _TIERS[name] + value


def from_thumbnail(evidence: dict[str, Any]) -> int | None:
    """``thumbnail`` already reports one colour and one count."""
    return encode(evidence.get("star_color"), evidence.get("star_value"))


def from_l1_roster(evidence: dict[str, Any]) -> int | None:
    """``l1_roster`` reports both fields; blue wins when it is present.

    See the module docstring: yellow-first is the reading that manufactures a
    one-directional colour bias out of a signal that is simply reporting both
    halves of the badge.
    """
    blue = evidence.get("star_blue")
    if blue not in (None, ""):
        code = encode(BLUE, blue)
        if code is not None:
            return code
    return encode(YELLOW, evidence.get("star_yellow"))


def from_description(evidence: dict[str, Any]) -> tuple[int | None, bool]:
    """``(code, certain)`` from the uploader's ``star`` / ``weapon_star``.

    A star below 5 next to a weapon star is a contradiction the parser already
    flags (``invalid_star_weapon_combo``); proposing either half would pick a
    side, so it proposes nothing.
    """
    star = evidence.get("star")
    weapon = evidence.get("weapon_star")
    try:
        star = int(star) if star not in (None, "") else None
    except (TypeError, ValueError):
        star = None
    if weapon not in (None, ""):
        if star is not None and star < 5:
            return None, False
        code = encode(BLUE, weapon)
        return code, code is not None
    code = encode(YELLOW, star)
    if code is None:
        return None, False
    return code, star != 5


def raw_description_reading(evidence: dict[str, Any]) -> str:
    """The uploader's ``star`` / ``weapon_star`` pair, for a tooltip."""
    parts = []
    for key in ("star", "weapon_star"):
        if evidence.get(key) not in (None, ""):
            parts.append(f"{key}={evidence[key]}")
    return " ".join(parts)


def raw_l1_reading(evidence: dict[str, Any]) -> str:
    """The untouched ``star_yellow`` / ``star_blue`` pair, for a tooltip.

    The collapse discards the yellow half whenever blue is set, which is right
    for the 5-and-blue-N rows but throws away a genuine oddity on the handful
    that read e.g. yellow 3 with blue 1. Showing the raw pair costs a title
    attribute and keeps the oddity visible instead of laundering it.
    """
    yellow = evidence.get("star_yellow")
    blue = evidence.get("star_blue")
    parts = []
    if yellow not in (None, ""):
        parts.append(f"star_yellow={yellow}")
    if blue not in (None, ""):
        parts.append(f"star_blue={blue}")
    return " ".join(parts)


__all__ = [
    "BLUE",
    "STAR_CODES",
    "STAR_STATES",
    "YELLOW",
    "StarState",
    "decode",
    "encode",
    "from_description",
    "from_l1_roster",
    "from_thumbnail",
    "raw_description_reading",
    "raw_l1_reading",
]

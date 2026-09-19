"""In-team slot ordering for human verdicts.

``truth_member.slot_index`` used to be the order the reviewer happened to click
students in, which is not information -- it is a record of mouse movements. This
module turns it into the team's actual slot position by borrowing the ordering
from whichever signal is best placed to know it.

Precedence: ``thumbnail`` -> ``character_select`` -> ``description``
-------------------------------------------------------------------
Decided by the project owner after inspecting the clashing segments by hand:
"importance should be more like thumbnail >= character_select >>>>>>>>>>
descriptions". The corpus agrees. Measured over the segments where each pair
both have an order:

    thumbnail vs character_select     1 of 90 disagree ( 1.1%)
    thumbnail vs description         10 of 65          (15.4%)
    character_select vs description   4 of 38          (10.5%)

Thumbnail and the formation screen are two independent readings of the game's
own layout and they agree 98.9% of the time; descriptions are hand-typed by
uploaders and are the outlier against both. So description drops to last, and a
thumbnail/character_select clash -- rare, and between two signals that are both
trusted -- is the one worth a reviewer's attention.

The chain is per segment, not per member: the highest-precedence signal that has
*any* opinion about the segment supplies the whole order. Mixing two signals'
positions inside one team would produce an order that no signal ever asserted
and that nothing downstream could attribute.

Discrepancies are reported on striker slots only
------------------------------------------------
Also owner-decided: "special slots position does not mean much, striker is
much more important". :data:`STRIKER_SLOTS` is derived from data, not from
lore -- see the constant.

Nothing here reconciles a disagreement. :func:`order_discrepancy` reports one
so the review page can show it; there is deliberately no code that averages,
merges, or silently prefers when two signals conflict.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

# Owner-decided; see the module docstring. Order matters and is the whole
# contract of this module.
SLOT_PRECEDENCE: tuple[str, ...] = ("thumbnail", "character_select", "description")

# Slots 1..STRIKER_SLOTS are strikers; anything above is a special. NOT taken
# on faith -- measured against SchaleDB `SquadType` (Main = striker, Support =
# special) over every segment-scoped claim in the store. Every claimed sid has
# a SquadType, so there is no unknown bucket:
#
#   thumbnail        slots 1-4: 749 Main / 0 Support   slots 5-6: 0 / 372
#   description      slots 1-4: 353 Main / 2 Support   slots 5-6: 0 / 175
#   character_select slots 1-4: 681 Main / 17 Support  slots 5-6: 7 / 321
#
# thumbnail -- the signal that supplies most orders, and a direct reading of
# the game's own layout -- puts a striker in 1-4 and a special in 5-6 without a
# single exception; its slots 1-4 are also uniformly 1xxxx sids and its 5-6
# uniformly 2xxxx, an independent confirmation of the same boundary. The
# handful of counterexamples belong to the two text-derived signals and are
# misreads, which is the thing this constant exists to help surface.
#
# Known limitation, deliberately not worked around: this is a test on the slot
# a signal *asserted*, not on who the student is. `character_select` sometimes
# numbers a six-student team 1,3,4,5,6,7 when the formation screen's rows do
# not resolve cleanly, which pushes a real striker to slot 5 and drops them out
# of the comparison. That narrows the clash basis; it never invents a clash.
# Classifying by SquadType instead would fix the narrowing, but the owner's
# ruling is about slot *positions* -- "special slots position does not mean
# much" -- and switching the test to identity would quietly answer a different
# question.
STRIKER_SLOTS = 4

# Where each signal starts counting. L1 stores thumbnail slots 0-based (the
# claim's `rank` already carries the +1, but `rank` also carries non-slot
# fallbacks for `description`, so the evidence field is the honest source). The
# description parser and the formation screen are both 1-based. Normalising here
# means every position this module emits means the same thing.
_SLOT_BASE: Mapping[str, int] = {
    "thumbnail": 0,
    "description": 1,
    "character_select": 1,
}

# Members the ordering signal did not name. Recorded rather than left blank so a
# NULL `slot_source` keeps meaning "written before slot ordering existed" -- the
# pre-existing verdicts are never backfilled, and they must stay distinguishable
# from a new verdict whose order simply could not be sourced.
UNSOURCED = "form"


@dataclass(frozen=True, slots=True)
class SlotOrder:
    """One signal's opinion about where each student sat.

    ``positions`` is 1-based and may be sparse: a signal that failed to
    recognise slot 3 names slots 1, 2, 4, 5, 6 and the gap is real information.
    It may also be non-injective -- ``character_select`` emits two students at
    one slot when a display name resolves to two units -- so consumers must
    tolerate a repeated position; :func:`assign_slots` is where that is settled.
    """

    signal: str
    positions: Mapping[str, int] = field(default_factory=dict)

    def sequence(self) -> list[str]:
        """Student ids in slot order, ties broken by sid for determinism."""
        return [sid for sid, _ in sorted(self.positions.items(),
                                         key=lambda item: (item[1], item[0]))]


@dataclass(frozen=True, slots=True)
class SlotAssignment:
    """One truth member's resolved position and where the position came from."""

    sid: str
    slot_index: int
    slot_source: str


@dataclass(frozen=True, slots=True)
class RoleSlotResolution:
    """Publication-safe assignments, or explicit issues that block a team."""

    assignments: tuple[SlotAssignment, ...]
    issues: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class SignalStrikerOrder:
    """One signal's striker order over the students every signal named."""

    signal: str
    order: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class OrderDiscrepancy:
    """Two or more signals disagree about who sat in which *striker* slot.

    Restricted twice over, both times to keep the count readable:

    * To the students every reporting signal named. A student one of them
      missed is a recognition difference, not an ordering one.
    * To striker slots. Owner ruling: "special slots position does not mean
      much, striker is much more important". A swap confined to slots 5-6 is
      not worth interrupting a reviewer for, and folding it in here would bury
      the clashes that are.

    ``orders`` is in :data:`SLOT_PRECEDENCE` order, so the first entry is the
    one a save would actually write. It carries every reporting signal, not
    just the two that differ, because "thumbnail and character_select agree and
    description does not" and "thumbnail and description agree and
    character_select does not" are very different findings under the owner's
    ruling and the page has to be able to show which one happened.
    """

    shared: tuple[str, ...]
    orders: tuple[SignalStrikerOrder, ...]

    @property
    def signals(self) -> tuple[str, ...]:
        return tuple(entry.signal for entry in self.orders)

    def disagree_with_winner(self) -> tuple[str, ...]:
        """Signals whose striker order differs from the one that would be saved."""
        if not self.orders:
            return ()
        winner = self.orders[0].order
        return tuple(entry.signal for entry in self.orders[1:]
                     if entry.order != winner)


def _evidence(member: Mapping[str, Any]) -> dict[str, Any]:
    """Claim-row evidence, whether it arrived as JSON text or already parsed."""
    raw = member.get("evidence")
    if isinstance(raw, dict):
        return raw
    text = member.get("evidence_json")
    if not text:
        return {}
    try:
        return json.loads(text)
    except (TypeError, ValueError):
        # A claim whose evidence cannot be read has no slot to offer. Falling
        # through to the next signal is right; raising would make one corrupt
        # row cost a whole verdict.
        return {}


def signal_positions(
    signal: str,
    members: Iterable[Mapping[str, Any]],
) -> dict[str, int]:
    """``sid`` -> 1-based slot position, for one signal's claim on one segment.

    Empty when the signal carries no slot data, which is what makes it fall
    through to the next signal in the chain.
    """
    base = _SLOT_BASE.get(signal)
    if base is None:
        return {}
    positions: dict[str, int] = {}
    for member in members:
        slot = _evidence(member).get("slot_index")
        if slot is None:
            continue
        try:
            index = int(slot)
        except (TypeError, ValueError):
            continue
        sid = str(member["sid"])
        # First sighting wins: a signal that names one student twice is telling
        # us about its earliest slot, and a later duplicate must not move them.
        positions.setdefault(sid, index - base + 1)
    return positions


def resolve_slot_order(
    claims: Mapping[str, Sequence[Mapping[str, Any]]],
) -> SlotOrder | None:
    """The highest-precedence signal that has an opinion, or ``None``.

    ``claims`` is signal name -> that signal's segment-scoped claim rows, which
    is exactly the shape the review page already builds.
    """
    for signal in SLOT_PRECEDENCE:
        positions = signal_positions(signal, claims.get(signal) or ())
        if positions:
            return SlotOrder(signal=signal, positions=positions)
    return None


def order_discrepancy(
    claims: Mapping[str, Sequence[Mapping[str, Any]]],
) -> OrderDiscrepancy | None:
    """Report a striker-order conflict between signals; never resolve one.

    Every signal in :data:`SLOT_PRECEDENCE` that has striker positions takes
    part, not just a fixed pair: under the owner's ruling the interesting clash
    is between ``thumbnail`` and ``character_select``, but which signals are
    present varies segment by segment and hard-coding a pair would silently
    stop reporting whenever one of them abstained.
    """
    reported: list[tuple[str, dict[str, int]]] = []
    for signal in SLOT_PRECEDENCE:
        positions = signal_positions(signal, claims.get(signal) or ())
        strikers = {sid: slot for sid, slot in positions.items()
                    if slot <= STRIKER_SLOTS}
        if strikers:
            reported.append((signal, strikers))
    if len(reported) < 2:
        # Nothing to disagree with.
        return None

    shared = set.intersection(*(set(strikers) for _signal, strikers in reported))
    if len(shared) < 2:
        # One student in common cannot be out of order with anything.
        return None

    orders = tuple(
        SignalStrikerOrder(
            signal=signal,
            order=tuple(sid for sid in SlotOrder(signal, strikers).sequence()
                        if sid in shared),
        )
        for signal, strikers in reported
    )
    if len({entry.order for entry in orders}) == 1:
        return None
    return OrderDiscrepancy(shared=tuple(sorted(shared)), orders=orders)


def assign_slots(
    submitted: Sequence[str],
    order: SlotOrder | None,
) -> list[SlotAssignment]:
    """Place the reviewer's roster, in the ordering signal's positions.

    Two rules, both about not inventing information:

    * A position the ordering signal did not assert is never filled in. Members
      it did not name go *above* the highest position it used rather than into
      its gaps -- a gap means "slot 3 was not recognised", and dropping a
      hand-added student into it would fabricate the one fact the reviewer was
      unable to supply. Such members carry ``slot_source = 'form'``.
    * Positions are unique within a team. When two submitted students claim one
      position (``character_select`` does this for ambiguous display names), the
      first in submitted order keeps it and the other is treated as unplaced --
      the signal genuinely does not know which of the two sat there.

    Falls back to submitted order, sourced ``'form'``, when no signal had an
    opinion, which is the old behaviour and the only honest one left.
    """
    positions = dict(order.positions) if order is not None else {}
    signal = order.signal if order is not None else UNSOURCED

    wanted = [(positions[sid], index, sid)
              for index, sid in enumerate(submitted) if sid in positions]
    wanted.sort()

    placed: dict[str, int] = {}
    taken: set[int] = set()
    for position, _index, sid in wanted:
        if position in taken:
            continue
        taken.add(position)
        placed[sid] = position

    next_free = max(taken, default=0) + 1
    assignments: list[SlotAssignment] = []
    for sid in submitted:
        if sid in placed:
            assignments.append(SlotAssignment(sid, placed[sid], signal))
            continue
        assignments.append(SlotAssignment(sid, next_free, UNSOURCED))
        next_free += 1
    assignments.sort(key=lambda item: item.slot_index)
    return assignments


def assign_role_slots(
    assignments: Sequence[SlotAssignment],
    roles: Mapping[str, str | None],
) -> RoleSlotResolution:
    """Place strikers in 1..4 and specials in 5..6 without dropping members.

    Existing positions are retained when they are valid for the member's role.
    Invalid, duplicate, or missing positions are assigned deterministically to
    an open slot for that role and marked ``form``. Unknown roles and role
    overflow are returned as issues so publication can exclude the whole team.
    """
    unknown = sorted(item.sid for item in assignments if roles.get(item.sid) not in {"striker", "special"})
    striker_count = sum(roles.get(item.sid) == "striker" for item in assignments)
    special_count = sum(roles.get(item.sid) == "special" for item in assignments)
    issues: list[str] = []
    if unknown:
        issues.append("unknown_role:" + ",".join(unknown))
    if striker_count > STRIKER_SLOTS:
        issues.append(f"striker_overflow:{striker_count}")
    if special_count > 2:
        issues.append(f"special_overflow:{special_count}")
    if issues:
        return RoleSlotResolution((), tuple(issues))

    valid_slots = {"striker": tuple(range(1, 5)), "special": (5, 6)}
    taken: set[int] = set()
    placed: dict[str, SlotAssignment] = {}
    for item in sorted(assignments, key=lambda value: (value.slot_index, value.sid)):
        role = roles.get(item.sid)
        if role is None or item.slot_index not in valid_slots[role] or item.slot_index in taken:
            continue
        taken.add(item.slot_index)
        placed[item.sid] = item

    for item in sorted(assignments, key=lambda value: (value.slot_index, value.sid)):
        if item.sid in placed:
            continue
        role = roles.get(item.sid)
        if role is None:
            continue
        slot = next(value for value in valid_slots[role] if value not in taken)
        taken.add(slot)
        placed[item.sid] = SlotAssignment(item.sid, slot, UNSOURCED)
    return RoleSlotResolution(
        tuple(sorted(placed.values(), key=lambda value: value.slot_index)), ()
    )


__all__ = [
    "OrderDiscrepancy",
    "SLOT_PRECEDENCE",
    "STRIKER_SLOTS",
    "SignalStrikerOrder",
    "SlotAssignment",
    "SlotOrder",
    "RoleSlotResolution",
    "UNSOURCED",
    "assign_slots",
    "assign_role_slots",
    "order_discrepancy",
    "resolve_slot_order",
    "signal_positions",
]

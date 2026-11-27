"""Stateful EX card families and their per-team state machine.

Some EX cards turn into another version of themselves, or come straight back
into the same slot, when used (Aris (Armed) battery levels, Hina (Dress)
notes, Toki's Mod, Kisaki (Swimsuit) stretches, Ibuki (Swimsuit) bloom). The family data is generated from the game tables by the
shittim ``stateful-cards`` tool; see docs/stateful-card-tracker.md.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from importlib.resources import files
import json
from typing import Mapping, Sequence

DATA_FILENAME = "stateful_cards.json"


@dataclass(frozen=True, slots=True)
class Outcome:
    name: str
    cost: float
    # True: back into the same slot; "maybe": only with a hidden charge/gear.
    redraw: bool | str
    next_variant: str
    # Redrawn in place as a copy of an ally's card (Rio).
    copy_of_ally: bool = False

    @property
    def can_redraw(self) -> bool:
        return self.redraw is True or self.redraw == "maybe"


@dataclass(frozen=True, slots=True)
class UseCounter:
    name: str
    start: int
    on_zero: str


@dataclass(frozen=True, slots=True)
class EnterOn:
    """A state entered by something other than an EX use (Noa's auto skill, Ibuki's bloom)."""
    state: str
    # "convert_in_place": a card already in hand changes version without being used.
    card: str


@dataclass(frozen=True, slots=True)
class Timer:
    """A state that ends ``ms`` of game time after the family's last use (``renew_on_use``) or its start."""
    ms: int
    renew_on_use: bool
    on_expire: str
    # "shuffle_out": the card leaves the hand; "revert_in_place": it changes back in hand.
    card: str


@dataclass(frozen=True, slots=True)
class Family:
    name: str
    student_id: str
    initial: str
    card_ids: Mapping[str, str]
    costs: Mapping[str, float]
    on_use: Mapping[str, tuple[Outcome, ...]]
    counter: UseCounter | None = None
    enter_on: EnterOn | None = None
    timer: Timer | None = None

    @property
    def stance_ends_when_card_leaves(self) -> bool:
        """The card leaving the hand ends the state, used or not (Hina's song: Final Song, timeout or CC)."""
        return self.timer is not None and self.timer.card == "shuffle_out"

    def later_variants(self, variant: str) -> tuple[str, ...]:
        """Variants listed after ``variant``: the versions it can only turn into, for Hina and Ibuki."""
        variants = list(self.card_ids)
        return tuple(variants[variants.index(variant) + 1:])

    def in_place_outcomes(self, variant: str) -> tuple[Outcome, ...]:
        return tuple(outcome for outcome in self.on_use[variant] if outcome.can_redraw)

    def leaving_outcomes(self, variant: str) -> tuple[Outcome, ...]:
        return tuple(outcome for outcome in self.on_use[variant] if outcome.redraw is not True)

    @property
    def makes_copies(self) -> bool:
        return any(outcome.copy_of_ally for outcomes in self.on_use.values() for outcome in outcomes)

    def leaves_for(self, variant: str, paid: bool) -> bool:
        """Can this variant leave the hand having paid a spend (``paid``) or nothing?"""
        return any((outcome.cost > 0) == paid for outcome in self.leaving_outcomes(variant))


class StatefulCardCatalog:
    def __init__(self, families: Sequence[Family]):
        self.families = {family.name: family for family in families}
        self._by_card: dict[str, tuple[Family, str]] = {}
        for family in families:
            for variant, card_id in family.card_ids.items():
                if card_id in self._by_card and self._by_card[card_id][0].name != family.name:
                    raise ValueError(f"{card_id} belongs to {self._by_card[card_id][0].name} and {family.name}")
                # Two variants may share a portrait (Kokoro); the first listed wins the lookup.
                self._by_card.setdefault(card_id, (family, variant))

    def lookup(self, card_id: str | None) -> tuple[Family, str] | None:
        return self._by_card.get(card_id) if card_id else None

    def restricted(self, names: Sequence[str]) -> "StatefulCardCatalog":
        unknown = set(names) - self.families.keys()
        if unknown:
            raise ValueError(f"Unknown stateful card families: {sorted(unknown)}")
        return StatefulCardCatalog([self.families[name] for name in names])

    @classmethod
    def from_dict(cls, payload: Mapping) -> "StatefulCardCatalog":
        if payload.get("schema_version") != 1:
            raise ValueError(f"Unsupported stateful card schema: {payload.get('schema_version')!r}")
        return cls([_parse_family(name, raw) for name, raw in payload["families"].items()])

    @classmethod
    def load(cls) -> "StatefulCardCatalog":
        return cls.from_dict(json.loads(
            files("kronos_analyzer").joinpath("data", DATA_FILENAME).read_text(encoding="utf-8")))


def _parse_family(name: str, raw: Mapping) -> Family:
    variants = raw["variants"]
    if raw["initial"] not in variants:
        raise ValueError(f"{name}: unknown initial variant {raw['initial']!r}")
    on_use = {}
    for variant in variants:
        if variant not in raw["on_use"]:
            raise ValueError(f"{name}: variant {variant!r} has no on_use outcomes")
        outcomes = []
        for item in raw["on_use"][variant]:
            if item["next"] not in variants:
                raise ValueError(f"{name}: outcome {item['name']!r} names unknown variant {item['next']!r}")
            outcomes.append(Outcome(item["name"], float(item["cost"]), item["redraw"], item["next"],
                                    bool(item.get("copy_of_ally", False))))
        on_use[variant] = tuple(outcomes)
    counter = None
    if "counter" in raw:
        counter = UseCounter(raw["counter"]["name"], int(raw["counter"]["start"]), raw["counter"]["on_zero"])
        if counter.on_zero not in variants:
            raise ValueError(f"{name}: counter returns to unknown variant {counter.on_zero!r}")
    enter_on = None
    if "enter_on" in raw:
        enter_on = EnterOn(raw["enter_on"]["state"], raw["enter_on"]["card"])
        if enter_on.state not in variants:
            raise ValueError(f"{name}: enter_on names unknown variant {enter_on.state!r}")
    timer = None
    if "timer" in raw:
        spec = raw["timer"]
        timer = Timer(int(spec["ms"]), bool(spec.get("renew_on_use", False)), spec["on_expire"], spec["card"])
        if timer.on_expire not in variants:
            raise ValueError(f"{name}: timer expires to unknown variant {timer.on_expire!r}")
    return Family(
        name, str(raw["student_id"]), raw["initial"],
        {variant: spec["card_id"] for variant, spec in variants.items()},
        {variant: float(spec["cost"]) for variant, spec in variants.items()},
        on_use, counter, enter_on, timer,
    )


@dataclass(slots=True)
class FamilyState:
    """Where one family is during a battle, advanced only by decided uses.

    The variant of every use comes from this state, not from the classifier:
    versions such as CH0334 / _01 / _02 differ by a few pixels, while the
    order of uses is reliable.
    """

    family: Family
    variant: str = ""
    remaining: int | None = None
    history: list[dict] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.variant = self.variant or self.family.initial

    def apply(self, *, in_place: bool, video_time_ms: int, copy: bool = False,
              paid: bool | None = None, votes: Mapping[str, int] | None = None) -> tuple[str, str | None]:
        """Record one use of the current variant. Returns (variant used, conflict reason).

        ``in_place``: the card came back into its slot. A Rio copy (``copy``)
        never stays itself; it advances the ally as their own use would.
        ``paid``: a card that left owned a spend (True) or left while the cost
        was watched and did not drop (False); None when unknown. ``votes``:
        clear classifier sightings of each variant on the card that was used.
        """
        family, used, conflict = self.family, self.variant, None
        if not copy and not in_place and paid is not None and family.leaving_outcomes(used):
            used, conflict = self._check_cost(used, paid, votes or {})
        if copy:
            outcomes = family.on_use[used]
        elif in_place:
            outcomes = family.in_place_outcomes(used)
            if not outcomes:
                # Stayed in place where the game does not allow it: keep the
                # variant and let review decide.
                conflict = f"in_place_use_not_allowed_at_{used}"
                outcomes = (Outcome("unexpected_in_place", 0, True, used),)
        else:
            outcomes = family.leaving_outcomes(used)
            if not outcomes:
                # Only a later variant can leave (Hina's Final Song): earlier
                # in-place uses were missed. Resynchronise on the leaving one.
                variants = list(family.on_use)
                later = [v for v in variants[variants.index(used) + 1:] if family.leaving_outcomes(v)]
                if later:
                    conflict, used = f"resync_from_{used}", later[0]
                    outcomes = family.leaving_outcomes(used)
                else:
                    # Redrawn as something else, e.g. Rio's card replaced by her copy.
                    outcomes = family.on_use[used]
        outcome = outcomes[0]
        next_variant = outcome.next_variant
        counter = family.counter
        if counter is not None:
            if used == counter.on_zero and next_variant != counter.on_zero:
                self.remaining = counter.start
            elif used != counter.on_zero:
                # Entered without a seen trigger (a cost resync, a missed use):
                # assume the count started fresh.
                if self.remaining is None:
                    self.remaining = counter.start
                self.remaining -= 1
                if self.remaining <= 0:
                    next_variant, self.remaining = counter.on_zero, None
        self.history.append({"video_time_ms": video_time_ms, "variant": used, "outcome": outcome.name,
                             "in_place": in_place, "copy": copy, "next": next_variant,
                             "ambiguous_outcome": len(outcomes) > 1, "conflict": conflict})
        self.variant = next_variant
        return used, conflict

    def _check_cost(self, used: str, paid: bool, votes: Mapping[str, int]) -> tuple[str, str | None]:
        """Resynchronise when the spend proves another variant left.

        A use that owned a spend cannot be a 0-cost version, and a use made
        while the cost did not drop cannot be a paid one. When exactly one
        other variant fits, an earlier use was missed (Kisaki's 0-cost stretch
        left unraised): move to it. Unless the classifier clearly saw the
        current variant and never the other: then the spend probably belongs
        to another card, so keep the state and flag it.
        """
        family = self.family
        if family.leaves_for(used, paid):
            return used, None
        fitting = [variant for variant in family.on_use if variant != used and family.leaves_for(variant, paid)]
        if len(fitting) != 1 or (votes.get(used, 0) and not votes.get(fitting[0], 0)):
            return used, f"cost_mismatch_at_{used}"
        if family.counter is not None and fitting[0] != family.counter.on_zero:
            self.remaining = None
        return fitting[0], f"cost_resync_from_{used}"

    def end_stance(self, video_time_ms: int, outcome: str) -> bool:
        """The card left the hand, or its timer ran out, without an EX use. Never a use.

        ``outcome`` is ``state_expired`` (the timer shuffled it out) or
        ``left_without_use`` (CC or a death). Only for families whose state
        ends when the card leaves; returns whether the state moved.
        """
        family = self.family
        if not family.stance_ends_when_card_leaves or self.variant == family.timer.on_expire:
            return False
        self.history.append({"video_time_ms": video_time_ms, "variant": self.variant, "outcome": outcome,
                             "in_place": False, "copy": False, "next": family.timer.on_expire,
                             "ambiguous_outcome": False, "conflict": None})
        self.variant = family.timer.on_expire
        return True

    def convert(self, variant: str, video_time_ms: int) -> bool:
        """The card turned into ``variant`` without an EX use (``enter_on``). Never a use.

        Returns whether the state moved. Only the ``enter_on`` state can be
        entered this way; once there, uses decide where the family goes next.
        """
        enter_on = self.family.enter_on
        if enter_on is None or variant != enter_on.state or self.variant == variant:
            return False
        counter = self.family.counter
        if counter is not None:
            self.remaining = counter.start if variant != counter.on_zero else None
        self.history.append({"video_time_ms": video_time_ms, "variant": self.variant, "outcome": "state_converted",
                             "in_place": False, "copy": False, "next": variant,
                             "ambiguous_outcome": False, "conflict": None})
        self.variant = variant
        return True

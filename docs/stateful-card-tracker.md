# Stateful EX card tracker (design)

Status: implemented for `aris_armed`, `hina_dress`, `toki`, `rio`, `kisaki_swimsuit` and `ibuki_swimsuit` (algorithm `change-first-v10-roster-gated-states`). How it runs, and the measured results, are in `docs/skill-use-inference.md` (Steps 3 and 5). This document is the full design, including the families that aren't enabled yet.

Where the implementation differs from the design below:
- **No reset marker.** A spend in-place use needs the card still in its slot 1.5 s after the spend, plus a raise or a brief vanish at the spend; the disabled/flash frames aren't needed.
- **Labels prove some uses without a spend.** Hina's 0-cost notes, and Hina/Toki uses with unreadable spends, are found from the next version clearly arriving. This applies only to `in_place_label_families`.
- **No Viterbi.** Versions come from counting uses, a spend check on each use that left (resync when exactly one other version fits the spend), and `enter_on` conversions seen clearly by the classifier.
- **Timers:** only `shuffle_out` (Hina), in the family walk before ownership (`docs/skill-use-inference.md`, Step 3b, since `change-first-v13-family-walk`). The timer counts game time outside screen dims. The ±1.5 s `leave` tolerance below is used as designed and is uncalibrated. `revert_in_place` (Neru) is not built.

Some EX cards turn into another card, or come straight back into the hand, when they are used. Today the inference treats every card id as unrelated to the others and sees a use only when a slot changes to a *different* card. This design adds a per-student **state machine** that knows how each of these cards is allowed to change.

**Source of the mechanics: the game's own tables, not wiki text.** The family config is generated in the shittim repo by `app/tools/generate_stateful_cards.py` (also available as the `stateful-cards` Claude Code skill there), using EX skill level 5 only. It reads:

- `SkillExcel`, `CharacterSkillList` and `Costume`
- `LevelSkillData/Student`
- `LogicEffect_PC`

The current output was generated from assdown `r96_kksi5yi57y3zi63nky2h`, by shittim branch `stateful-cards-config` at commit `936794f`. The generator also scans weapon and gear unlocks; only Toki's gear changes card state. Nothing is left on its verify list.

- `F:\projects\shittim\output\stateful_cards\stateful_cards.json`. It is copied here as `src/kronos_analyzer/data/stateful_cards.json`.
- `F:\projects\shittim\output\stateful_cards\stateful_cards_sources.md`, which gives the table row behind every value.

The rules for Rio's copies (`copy_rules` and the `copy` field on each outcome) come from the game code (Android libil2cpp 1.68), not from the tables:

- `SkillCard.SetCopy`, `SkillCard.UseCopyCard` and `SkillCard.GetBaseCost`
- `PlayerSkillCardManager.SwapNewCard` and `PlayerSkillCardManager.UpdateUsedHand`
- `ExSkillCardRedrawGaugeEffect.CheckRedrawSlot`

## 1. What goes wrong today

| Failure | Why it happens | Families | Effect |
|---|---|---|---|
| **Same card redrawn in place is invisible** | The card's identity doesn't change, so its occupancy just continues and the redraw frames become gaps. With no transition, there is no use. | Hanako (Swimsuit), Hiyori (Swimsuit), Mika (Swimsuit) "Night's Falling Star" | Missed use; the spend has no owner (`no_supported_transition`) |
| **0-cost uses have no spend** | Ownership needs a spend, or a raise just before the card leaves. A 0-cost card that is redrawn in place has neither. | Hina (Dress) notes 1–3, Kisaki (Swimsuit) stretches ×2, Mika "Relax a Little", Ibuki (Swimsuit) first EX | Missed use |
| **Versions look alike** | The classifier swaps versions. For example, CH0334 / `_01` / `_02` differ only in eyebrows and mouth. Kokoro's two states use the **same portrait**. | Aris (Armed), Kokoro, probably Toki/Mod and Hina's notes | Wrong card id on the use; all 4 current misses on `6wAdicaJYZs` are this |
| **Card leaves without a use** | A state runs out and the card is shuffled out of the hand. If the card was raised just before, it reads as a `position_only` use. | Shun (Swimsuit) 9 s, Mika (Swimsuit) 30 s, Hina (Dress) 10.5 s | Rare false use |
| **Card changes on its own** | A card already in hand is converted by a timer or by another skill. Today this looks like a new card arriving and can steal a nearby spend. | Neru (School) 70 s revert, Noa (Pajamas) and Ibuki (Swimsuit) conversions | Rare mis-owned spend, wrong version |
| **Copy uses don't move the ally's state** | Using Rio's copy makes the *ally* perform their EX, so it counts toward the ally's state. Today nothing tracks that state. | Rio + any family (e.g. a Toki Mod copy uses up 1 of her 3 Mod uses) | Ally's version predicted wrongly afterwards |

**Toki:**
- Her mod ends after 3 EX uses (`FormConversionEndCondition` = EX uses, argument 3). Your reviewed S89 export follows this: base, Mod ×3, base, Mod ×3.
- With tier-2 gear, her base card can be redrawn in place as Mod. In footage the Mod card appears about 3.7 s after the base use (§5.2).

**Neru (School):** her duel has no use limit and doesn't end when the target dies. It ends only on its 70 s timer. This was traced in the game code, and fits the 6 dueling uses seen in footage.

## 2. How useful it is

- **High:** the first two rows. Those uses are lost completely, not just mislabelled. No threshold tuning can find them, because the identity doesn't change or there is no spend. Only a model that knows the card *should* come back can find them.
- **Medium:** look-alike versions. That is 4 of 191 uses on `6wAdicaJYZs`, and all of the remaining misses there. Counting in-place uses fixes Aris without any pixel work (§5.1). For Kokoro, the state machine is the *only* way to tell her states apart.
- **Low, but cheap once the machine exists:** labelling expiries and conversions. It stops false positives and explains them in the diagnostics.

These students only matter when they are on the team. But Hina (Dress), Hanako (Swimsuit), Aris (Armed), Mika (Swimsuit) and Kisaki (Swimsuit) are common raid picks. **Recommendation: build it, in the phases in §6.**

**Cost:**

- Regenerate the config when the game data changes; the generator makes this cheap.
- Each family needs reviewed footage before it can be trusted.
- New skill-model classes are needed for families the model doesn't know: `CH0368` (Kokoro), and `CH0347`, `CH0347_01`, `CH0347_02` (Ibuki (Swimsuit)).

## 3. Design

There are four parts. All of them are pure Python on top of the observations we already have.

```
observations ─▶ ① card families ─▶ ② occupancy tracking (per family) ─▶ ③ in-place use detector
                                                                              │
                         ④ family state machine ◀── uses / arrivals / leaves ─┘
                                │
                                ├─▶ decoded version (variant) for each occupancy segment
                                ├─▶ expected cost check for each use
                                └─▶ expiry / conversion / ended-early events (not uses)
```

### ① Card families: `src/kronos_analyzer/data/stateful_cards.json`

This is the generated file. Card knowledge stays in config, as AGENTS.md requires. Shape, using Aris (Armed) as the example:

```jsonc
{
  "schema_version": 1,
  "source": { "assdown_version": "r96_kksi5yi57y3zi63nky2h", "ex_level": 5,
              "generator": "app/tools/generate_stateful_cards.py" },
  "families": {
    "aris_armed": {
      "student_id": "10134", "dev_name": "CH0334", "initial": "L0",
      "variants": {
        "L0": { "card_id": "Skill_Portrait_CH0334",    "cost": 4, "skill_group": "CH0334SelectEx01" },
        "L1": { "card_id": "Skill_Portrait_CH0334_01", "cost": 4, "skill_group": "CH0334SelectEx02" },
        "L2": { "card_id": "Skill_Portrait_CH0334_02", "cost": 4, "skill_group": "CH0334Ex03" }
      },
      // Each use picks one outcome; evidence decides which (did the card stay in its slot?).
      "on_use": {
        "L0": [{ "name": "sword_of_light", "skill_group": "CH0334Ex04", "cost": 4, "redraw": true,  "next": "L1" },
               { "name": "supernova",      "skill_group": "CH0334Ex01", "cost": 4, "redraw": false, "next": "L0" }],
        "L1": [{ "name": "sword_of_light", "skill_group": "CH0334Ex05", "cost": 4, "redraw": true,  "next": "L2" },
               { "name": "supernova",      "skill_group": "CH0334Ex02", "cost": 4, "redraw": false, "next": "L0" }],
        "L2": [{ "name": "supernova",      "skill_group": "CH0334Ex03", "cost": 4, "redraw": false, "next": "L0" }]
      }
    }
  }
}
```

Fields:

| Field | Where | Meaning | Used by |
|---|---|---|---|
| `variants.<v>.card_id` | variant | Skill-model label for this version. Two variants **may share** a `card_id`. | all; Kokoro shares one |
| `variants.<v>.cost` | variant | Cost shown on the card (EX level 5) | all |
| `variants.<v>.secondary_cost` | variant | Cost of the other outcome when the outcome depends on the target | Mika base (4 / 2) |
| `on_use.<v>[]` | variant | Possible outcomes of using this version: `name`, `skill_group`, `cost` (actual spend), `redraw`, `next` | all |
| `redraw` | outcome | `true`: the card comes back into the **same slot** right after the use. `"maybe"`: it depends on hidden charges. `false`: the card leaves the slot. | — |
| `redraw_requires` | outcome | When a `"maybe"` redraw can happen: `{gear_tier, condition}`. The analyzer can't see gear, so the condition only tells it which redraws are plausible. | Toki base |
| `cost_ladder` | outcome | Spend for the nth use while in this state; the last value repeats | Mika "Night's Falling Star" |
| `copy_of_ally` | outcome flag + family object | Next card is a copy of the target ally's card. Fields: `uses`, `cost_ratio`, `cost_delta`, `min_cost`, `deduct_redraw_when_original_in_hand` (false). | Rio |
| `copy` | outcome | What happens when a **Rio copy** of this outcome is used. `cost` is Rio's formula applied to the outcome cost; the ladder gets the same treatment, as `copy.cost_ladder`. `redraw` is one of: `false`; `original_from_deck` (the ally's own card is pulled from the deck); `maybe_original_from_deck` (pulled only if a hidden charge is available). | every family except Rio |
| `copy_rules` | top level | How copies work, for all families: `live_link` (the copy follows the ally card's current state); `counts_as_ally_use`; `cost_from: ally_card_current_cost`; `rio_card_returns_in_place: false`; `charges_gauges_as: ally` | Rio |
| `counter` | family | `{name, start, on_zero}`. Counts uses of the non-initial state; at zero the family moves to `on_zero`. | Toki 3, Kisaki 2, Noa 1 |
| `timer` | family | `{ms, renew_on_use, on_expire, card}`, in game time. `card` is `revert_in_place` (the card in hand changes back) or `shuffle_out` (the card leaves the hand). | Neru, Hina, Shun, Mika |
| `may_end_early` | family | The state may end before the timer runs out (CC). An early revert is allowed; a late one is not. | Hina (Neru is `false`) |
| `enter_on` | family | `{state, trigger, card}`. A state entered by something other than an EX use. `convert_in_place` changes a card already in hand. | Noa, Ibuki |
| `verify`, `note` | family | Open question or remark from the generator. Loaded, never interpreted. | Kokoro (`note`); no `verify` left |

The loader ignores `source` and `skill_group`; they are there so the file can be traced back to its table rows.

### ② Occupancy keyed by family

Today `_Identity` is `(skill_card_id, copy)`. For a card in a family it becomes `(family, copy)`, and the version label moves into a per-frame vote list on the occupancy. A flicker between CH0334 and `_01` then no longer opens a new occupancy, so it no longer creates a fake transition. Cards that aren't in any family are unchanged.

### ③ In-place use detector

This is the four-step sequence, made general. Inside one family occupancy, a **cycle** is:

1. **Raise:** the card is raised (`_raised_slot`).
2. **Payment:** a spend that matches the cost of an outcome with `redraw` ≠ `false`. For a 0-cost outcome no spend is needed.
3. **Reset marker:** at least one frame in this slot of `disabled_gauge`, `flash`, `empty`, or a low-similarity gap.
4. **Re-confirmation:** the same family is confirmed again in the same slot (3 sightings within 1 s, as now).

**Guard:** the other two slots must not change during the cycle. This guard is not what tells a redraw apart from a normal use. A used card goes to the back of the deck, so the same student can't come straight back into that slot. The guard rejects frames where the whole hand is misread at once.

**Using cycles in the existing logic:**

- Each cycle splits the occupancy into two **segments** linked by a synthetic `_Transition(old_segment, new_segment)` marked `in_place`.
- Step 3 (spend ownership) and Step 4 (deciding the use) stay as they are.
- One addition: an `in_place` transition of a 0-cost outcome counts as a use, with `timing_method = "variant_advance"`.

### ④ Family state machine

There is one machine per family per team segment, reset at each attempt, so the starting state (`initial`) is always known.

It processes events in game-time order (`active_ms`, which already leaves out pauses):

| Event | Comes from | Effect |
|---|---|---|
| `arrive(slot, segment)` | A family occupancy starts | Checks that the observed version is allowed in the current state |
| `use(segment, outcome)` | A use decided in Step 4. The outcome is the one whose `redraw` matches what happened next (stayed in the same slot or left) and whose `cost` matches the spend. | Applies `next`, decreases `counter`, starts or renews `timer` |
| `convert(slot, segment)` | A version change in hand with no raise and no spend, matching `enter_on`, a timer `revert_in_place`, or `may_end_early` | Labelled `state_converted`, `state_expired` or `state_ended_early`; never a use, and it can't own a spend |
| `copy_use(segment)` | A use of a card with the copy flag on, whose `skill_card_id` belongs to a family | Applied to the **ally's** family, as if the ally had used their card (`copy_rules.counts_as_ally_use`): `next`, counter and timer all apply. The spend is checked against `copy.cost`. With `copy.redraw: original_from_deck`, if the ally's card was in the deck, the slot that held the copy then shows the ally's card in its `next` version. That is an expected arrival, not a misread. Rio's own card never comes back into that slot. |
| `leave(segment)` without a use | A transition that isn't a use | Labelled `state_expired` when a `shuffle_out` timer ended within ±1.5 s, even if the card was raised |
| `tick(t)` | Every observation | Fires timers that have expired |

**Decoding the version.** For each segment, the machine knows which versions are allowed. It picks the one with the most per-frame votes among those. When only one version is allowed, the classifier isn't needed at all. Examples: Aris after counted cycles, or Kokoro, whose two states share a portrait. Across a whole occupancy this is a small Viterbi pass: the states are versions, an illegal step costs −∞, and each frame contributes the classifier's log-probability.

**Conflict.** Sometimes the classifier is confident (> 0.9 on ≥ 3 frames) in a version the machine says is illegal. The machine then does **not** overwrite it. It records `state_conflict`, keeps the classifier's label and flags the use for review. Some triggers are hidden (CC, Toki's gear redraw), and a wrong config should show up rather than quietly corrupt results.

**Diagnostics.** Each team gets a `stateful_families` block:

- the state timeline
- each segment's decoded version, with its vote counts
- the cycles found
- conversion and expiry events
- conflicts

Each `SkillCardUse` gains `family_state_before` and `family_state_after`.

## 4. Where the code goes

| File | Contents |
|---|---|
| `src/kronos_analyzer/data/stateful_cards.json` | Copied from the shittim generator's output (`936794f`); not hand-edited. Regenerate it there and copy it again. |
| `src/kronos_analyzer/stateful_cards.py` | `StatefulCardCatalog` (load and validate the config, map card id → family/variant), `FamilyStateMachine`, `decode_variants()` |
| `skill_card_use_inference.py` | `_Identity` uses the family; `_track_occupancies` records version votes and calls `_split_in_place_cycles`; the machine runs after Step 4. Algorithm version → `change-first-v8-stateful-families`. |
| `tests/test_stateful_cards.py` | Synthetic observation sequences, one per family (§7) |

## 5. Families

Costs are EX level 5 from the generated config. Every family has a row in `stateful_cards_sources.md`.

### 5.1 Aris (Armed): `aris_armed` (10134)

- **Versions:**
  - `CH0334` = L0
  - `_01` = L1
  - `_02` = L2
  - These are battery levels. Every version costs 4.
- **Outcome depends on the target:**
  - **Sword of Light** (L0 and L1 only): the card is redrawn in place and moves up one level.
  - **Supernova:** the card leaves the slot and the level resets to L0.
  - At **L2 the only outcome is Supernova**, so a full-battery card always leaves after use.
- **In hand:** the level only goes up, by exactly one per cycle, and only up to L2. A card that arrives is L0.
- **Fix for the current misses:** within an occupancy, the version is *L0 plus the number of in-place cycles*. The pixel votes never have to separate CH0334 from `_01`.
- **The four-step sequence, applied:** `_01` raised → 4 spent → `disabled_gauge` → `_02` confirmed, with the other slots unchanged. That is one use of `CH0334_01` (Sword of Light), and the state goes L1 → L2.

### 5.2 Toki: `toki` (10062)

- **Versions:** `CH0187` base (2) and `CH0187Mod` (5).
- **Base use:**
  - Starts the mod.
  - It is **not redrawn**: the card leaves and returns later as Mod.
- **Mod:** `counter: mod_uses = 3`, decreased by each Mod use; at zero the family goes back to base.
- **Effect:**
  - While `mod_uses > 0`, a base card can't arrive; at 0, a Mod card can't.
  - The size of the spend (2 vs 5) is an independent check.
- **Gear redraw:**
  - The base outcome is `redraw: "maybe"` with `redraw_requires: {gear_tier: 2, condition: "since Toki's last EX: a Basic+ hit in base form, or her Mod state ended"}`.
  - Tier-2 gear (`CH0187GearPublic01` for the base Basic+ hit, `CH0187GearPublic03` for Mod ending) grants 1 redraw stack. Her next EX use removes it (`CH0187HiddenPassive01`).
  - What happens in Mod (her Basic+ there, or the start of Mod) grants nothing.
- **Footage:** `6wAdicaJYZs` (Drumbarka, team 6) fits this exactly:

  | Base use | Redrawn? | Why (per the condition) | Base card stays in the slot (mostly `disabled_gauge`) | Same slot turns into Mod, with no spend | Gap |
  |---|---|---|---|---|---|
  | 1st (04:09) | no, the card left the slot | no Basic+ hit yet, no Mod ended | — | — | — |
  | 2nd (02:39.9) | yes | Mod had just ended | until 02:36.8 | 02:36.1 | ≈ 3.8 s |
  | 3rd (01:19.1) | yes | Mod had ended | until 01:16.5 | 01:15.6 | ≈ 3.6 s |

  - Both redraws spent −1, a 2-cost card after a discount.
  - The current inference misses both redrawn base uses: the card never leaves the slot, so there's no transition.
- **Detector:** the redrawn Mod card appears about 3.7 s after the use, much later than other redraws. That delay comes from footage, not the tables, so it's a detector setting, not config. For a Toki base cycle, allow the reset marker (stretches of `disabled_gauge` or `flash`) to last up to about 5 s. Other families keep about 1 s.
- **Effect:** a base cycle that becomes Mod in the same slot is one base use (`start_mod`). It isn't a conflict. The next Mod use counts as use 1 of 3.
  - In practice, with tier-2 gear a redraw is expected after every base use except the first. Mod always ends before the next base card can be played, which grants the stack.
  - A base card that leaves its slot normally is still allowed, for players without the gear.

### 5.3 Hina (Dress): `hina_dress` (10086)

- **Versions:**
  - `CH0230` base (6)
  - `_01` note 1 (0)
  - `_02` note 2 (0)
  - `_03` Final Song (0)
  - The order comes from the form indices in `CharacterSkillList`.
- **Uses:**
  - Base: redrawn in place as note 1.
  - Note 1: redrawn in place as note 2.
  - Note 2: redrawn in place as the Final Song.
  - Final Song: the card leaves and the family returns to base.
- **Timer:** `timer: {ms: 10500, renew_on_use: true, on_expire: "base", card: "shuffle_out"}` plus `may_end_early` (CC removes the stance).
- **Effect:**
  - Three 0-cost uses follow each base use. The **step to the next version in the same slot is the evidence**: `_01` → `_02` after a raise is a use of `_01`.
  - If the stance times out while a note is in hand, the card leaves with no use (`state_expired`).

### 5.4 Hanako (Swimsuit) `hanako_swimsuit` (10074) and Hiyori (Swimsuit) `hiyori_swimsuit` (10102)

- **Versions:** one each, `CH0209` (2) and `CH0269` (4).
- **Mechanic:** after a use, if a hidden charge is available, it is spent and the card is redrawn in place. The card doesn't show charges, so `redraw` is `"maybe"`.
  - Hanako: up to 2 charges, from the water gauge.
  - Hiyori: 1 charge.
- **Effect:**
  - This is purely the in-place detector: raise, a spend of 2 (or 4), a reset marker, and the same card back.
  - The machine adds no prediction. It only allows "same card again" as a legal outcome instead of treating it as a misread.

### 5.5 Neru (School): `neru_school` (10111)

- **Versions:** `CH0280` base (1) and `_01` "This'll Hurt, Y'know" (4).
- **Base use:**
  - Gives a 70 s Duel buff.
  - The card is redrawn in place once, as `_01`.
- **`_01`:** used normally (the card leaves); it comes back as `_01` while the buff lasts.
- **Timer:** `timer: {ms: 70000, renew_on_use: false, on_expire: "base", card: "revert_in_place"}`. The tables have `ExSkillCardRedrawInHand`, so a card in hand changes back in place.
- **No other ending:** `may_end_early: false`. There is no use limit (6 dueling uses were seen in one duel), and the duel doesn't end when the target dies.
- **Effect:**
  - `_01` → `CH0280` in a slot with no raise or spend is `state_expired`. It must come about 70 s after the base use; a revert much earlier is a `state_conflict`.
  - The small 1-cost base use gets backup from the in-place cycle.

### 5.6 Shun (Swimsuit): `shun_swimsuit` (10143)

- **Versions:** base `CH0355` (3) and buffed `CH0355_01_01` (3).
  - The base card is the `Costume.TextureSkillCard`, `CH0355`, **not** `CH0355_01`.
  - Make sure the roster/portrait mapping (`skill_portrait_students.json`) and the skill model use `CH0355` for her base card.
- **Uses:**
  - Base: gives a 9 s buff; the card is redrawn in place as the buffed version.
  - Buffed: the card leaves and the family returns to base.
- **Timer:** `timer: {ms: 9000, on_expire: "base", card: "shuffle_out"}`.
- **Effect:** a buffed card leaving about 9 s after the base use, with no spend, is `state_expired`, even if it was raised.
- **Not a family:** Shunling (`CH0355_02`, 10144). All her forms use the same portrait and cost 5, so there is nothing to track.

### 5.7 Kisaki (Swimsuit): `kisaki_swimsuit` (10145)

- **Versions:** `CH0356` base (2) and `_01` stretch (0).
- **Base use:**
  - The card is **not redrawn**.
  - The next **2** EX uses are stretches: `counter: stretches = 2`.
- **Effect:**
  - Stretches are 0-cost and the card leaves, so today they rely entirely on the raise-then-leave rule.
  - The machine knows which version will arrive. It also expects a stretch raise followed by the card leaving, so `position_only` can accept it with a looser proximity limit.
  - The card's label shows how many stretches are left (`FormConversion_Label01_02` / `_01`). This could be checked later.

### 5.8 Mika (Swimsuit): `mika_swimsuit` (10122)

- **Versions:**
  - `CH0294` base: card cost 4, `secondary_cost` 2.
  - `_01` stance (4).
- **Base, outcome depends on the target:**
  - **Silent Resolve** (spend 2): redrawn in place as the stance card; Rapid-fire Stance lasts 30 s.
  - **Unforgettable Memory** (spend 4): the card leaves.
- **Stance:**
  - **Night's Falling Star:** redrawn in place, with `cost_ladder: [4, 4, 6, 6, 10]` (10 repeats).
  - **Relax a Little** (0): ends the stance; the card leaves.
- **Timer:** `timer: {ms: 30000, on_expire: "base", card: "shuffle_out"}`.
- **Effect:**
  - In stance, every cycle is the same card redrawn, which is invisible today.
  - The spend size tells the two base outcomes apart (2 vs 4).
  - The ladder tells which stance use it was, and lets the machine reject a spend that doesn't fit.

### 5.9 Rio: `rio` (20041)

- **Versions:** `CH0158` (2).
- **Use:**
  - The card is redrawn in place as a one-use copy of the targeted ally's card (copy flag on).
  - The copy's cost is `max(0, ally base cost − 1)`, from `copy_of_ally: {uses: 1, cost_ratio: 1.0, cost_delta: -1, min_cost: 0}`.
- **How copies behave** (`copy_rules`, from the game code):
  - The copy is **linked live** to the ally's card. It shows the ally card's current version, and its cost is computed from the ally card's *current* cost.
  - Using the copy makes the **ally** perform their EX. It counts as the ally's use and charges gauges as the ally.
  - After the copy is used, Rio's card does not come back into that slot.
  - For outcomes with `copy.redraw: original_from_deck`, the ally's own card is pulled from the deck into the hand if it's there: Aris Sword of Light, Hina's base and notes 1–2, Neru's base, Shun's base, Mika's Silent Resolve and Night's Falling Star, and Ibuki's first EX. Hanako and Hiyori pull their card only if they have a charge (`maybe_original_from_deck`).
- **Today:** the copy flag already credits a copy use to the copied card's id. Since `change-first-v12-rio-copy-windows`, the card that replaces Rio's in her slot after her use is the copy whatever its copy probability, and the transformation is not a use (`docs/skill-use-inference.md`, Step 1).
- **The machine adds:**
  - A copy can only appear right after a Rio cycle in that same slot. (The first half is built: the copy that does appear there is recognised. Stray copy flags elsewhere are not removed yet.)
  - The copy's spend must match `copy.cost` for the ally's current version.
  - The copy use is applied to the ally's family. A Toki Mod copy uses up one of her 3 Mod uses. A Kisaki stretch copy uses up one stretch.
  - The ally's card being pulled into the slot afterwards is expected.
  - Together these remove stray copy-flag readings (probability between 0.2 and 0.8) everywhere else.

### 5.10 Noa (Pajamas): `noa_pajamas` (10109)

- **Versions:** `CH0285` base (5) and `_01` boosted (3).
- **Entering boosted:**
  - Boosted is entered by her **auto (Public) skill**, not by an EX use: `enter_on: {state: "boosted", trigger: "public_skill", card: "convert_in_place"}`.
  - If her card is in hand at that moment, it changes in place.
- **Leaving boosted:** one boosted use (`counter: boosted_uses = 1`) returns the family to base.
- **Effect:**
  - A base → `_01` change in hand with no raise or spend is `state_converted`, not a use, and it can't own a spend.
  - Without this, the conversion would look like the base card being used.

### 5.11 Kokoro: `kokoro` (10149)

- **Versions:** `surface` and `dived`.
  - Both use `CH0368` and both cost 2. The **same portrait** is used for both states.
- **Uses:** each use toggles the state. The card isn't redrawn: it leaves and returns in the other state.
- **Effect:** the classifier can't tell the states apart. The version comes only from the state machine (the number of uses so far).
- **Blocker:** the skill model needs a `CH0368` class.

### 5.12 Ibuki (Swimsuit): `ibuki_swimsuit` (20060)

- **Versions:**
  - `CH0347` start (0)
  - `_01` shells (3)
  - `_02` bloom (3)
- **Uses:**
  - The first use costs 0: the card is redrawn in place as shells, and the family never returns to start.
  - Bloom is entered when her shell resource reaches 12: `enter_on: {state: "bloom", ..., card: "convert_in_place"}`. Bloom is permanent.
- **Effect:**
  - The start use is a 0-cost in-place cycle.
  - shells → bloom in hand is `state_converted`.
  - She can never go back to an earlier state.
- **Classes:** the skill model has `CH0347`, `CH0347_01` and `CH0347_02` (`skill_cls_native_v2`). `skill_portrait_students.json` doesn't map them to 20060 yet.

### Not families

- **Shunling (10144):** her forms change, but she has one portrait and one cost.
- **Rabu (16018):** her outcome depends on the target (4 or 2), but it's one card with no conversion or redraw. The spend size tells the outcomes apart; there is no state to track.

## 6. Phases

1. **Done:** `aris_armed`, `hina_dress`, `toki` and `rio`, chosen because they are most of S89's stateful uses (3,481 of about 3,700). Hanako and Hiyori were dropped from this phase because S89 has no footage of them.
2. **Done:** `kisaki_swimsuit` (with the spend check) and `ibuki_swimsuit` (with `enter_on` conversions); synthetic tests only. **Next:** `mika_swimsuit` (without her timer).
3. **Timers and conversions.** Covers `neru_school`, `shun_swimsuit`, the Hina and Mika timers, and `noa_pajamas` (`enter_on`).
4. **Kokoro,** after the skill model has her class.

## 7. Tests

These are small pure-Python tests (AGENTS.md). They build `SceneObservation` sequences in the style of the fixtures in `tests/fixtures/skill_inference_team2_selections.json`.

- **Aris:**
  - L0 → cycle → cycle → Supernova, leave: three uses, versions L0, L1, L2, then the next arrival is L0.
  - The same run with classifier votes swapped between L0 and L1 gives the same result.
  - A redraw cycle seen at L2 is a `state_conflict`.
- **Hanako:** the same card redrawn twice gives three uses (today: one or none).
- **Hina:** base plus 3 notes, with no spend on the notes, gives four uses with the right versions. A note still in hand 10.5 s after the last use leaves with no use.
- **Mika:**
  - A base spend of 2 is Silent Resolve; a base spend of 4 is Unforgettable Memory.
  - In stance, spends 4, 4, 6 are three Night's Falling Star uses; a spend of 6 as the first stance use is a conflict.
- **Neru:**
  - A revert at 70 s without a raise is `state_expired`, no use.
  - A revert at 40 s is a `state_conflict`.
  - Six dueling uses within one duel stay `_01`.
- **Toki gear:** a base use where the same slot shows Mod ≈ 3.7 s later, with no spend, gives one base use and no Mod use. A later Mod use counts as use 1 of 3.
- **Rio copy:**
  - Copying Toki in Mod uses up one Mod use, so after 2 more of her own uses she is back to base.
  - Copying Hina's base when her card is in the deck: the copy's slot then shows `_01`, an expected arrival.
  - A copy spend that doesn't match `copy.cost` is a conflict.
- **Shun:** a buffed card raised, then shuffled out at 9 s, is not a use.
- **Noa:** base → `_01` in hand with no raise or spend is `state_converted`, no use, and a spend at the same time goes to another card.
- **Kokoro:** five uses alternate surface/dived, even though every frame has the same label.
- **Conflict:** the classifier is confident in a base Toki card while 2 mod uses remain: `state_conflict`, the label is kept and flagged.
- **Config:** each of these fails at load time:
  - an unknown `next`
  - a variant missing from `on_use`
  - one card id in two families
  - `enter_on` naming an unknown state

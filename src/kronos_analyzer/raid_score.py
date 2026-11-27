"""Total Assault score of a cleared run, from its teams' battle times.

A cleared run scores ``floor(max_points - points_per_ms * total_ms)``, where
``total_ms`` is the battle time of every team that fought in the run, defeated
teams included. The constants are plana's (shittim ``lib/difficulty.py``) and
equal the game's RaidStageExcel ``MaximumAcquisitionScore`` and
``PerSecondMinusScore / 10000``; the difficulty is read from the boss's full HP,
which differs per difficulty. All of it lives in ``data/raid_scores.json``.
"""

from __future__ import annotations

import json
import math
from decimal import Decimal
from functools import lru_cache
from importlib.resources import files
from typing import Any


@lru_cache(maxsize=1)
def _table() -> dict[str, Any]:
    return json.loads(files("kronos_analyzer").joinpath("data/raid_scores.json")
                      .read_text(encoding="utf-8"))


def difficulty_for(boss: str | None, boss_total_hp: int | None) -> str | None:
    """The difficulty whose boss has exactly this full HP, if the boss is mapped."""
    if boss is None or boss_total_hp is None:
        return None
    return (_table()["boss_total_hp"].get(boss) or {}).get(str(boss_total_hp))


def cleared_score(difficulty: str, timer_seconds: int, total_battle_ms: int) -> int | None:
    """Score of a cleared run, or None for a difficulty/timer the table lacks."""
    table = _table()
    constants = table["by_timer_seconds"].get(str(timer_seconds))
    if constants is None or difficulty not in table["difficulties"]:
        return None
    index = table["difficulties"].index(difficulty)
    max_points = constants["max_points"][index]
    # Decimal from the literal: 2.88 * 1_658_366 must floor to ...905, not ...904.
    rate = Decimal(str(constants["points_per_ms"][index]))
    return math.floor(Decimal(max_points) - rate * Decimal(total_battle_ms))


__all__ = ["cleared_score", "difficulty_for"]

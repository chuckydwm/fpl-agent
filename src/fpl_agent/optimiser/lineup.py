"""Lineup risk: automatic substitutions, bench order and the armband handover.

The integer program values a squad by its starters and captain. What FPL
actually pays also depends on who does not play: a starter who misses out is
replaced from the bench in bench order, but only while the formation stays
legal, and the vice-captain takes the armband only when the captain plays no
minutes at all. Those rules are not linear, so they are priced here, after the
solve, by simulating who plays.

Each player plays with his ``p_play`` for the gameweek (independent draws:
a shortcut, since team-mates' rotation is correlated). Given that he plays he
scores his expected points divided by ``p_play``, so the simulation adds no
noise of its own beyond who turns up. The same draws are reused for every
candidate order (common random numbers), so comparisons are not blurred by
sampling noise, and a fixed seed keeps the choice reproducible.
"""

from __future__ import annotations

import itertools
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from fpl_agent.api.models import FORMATION_BOUNDS, XI_SIZE, Element, Position

#: Simulated gameweeks per evaluation. The standard error on a lineup's
#: expected points is then about 0.1, well below the gaps that matter.
SAMPLES = 600
#: Vice-captain candidates tried: the best projected starters after the captain.
VICE_CANDIDATES = 4


@dataclass(frozen=True, slots=True)
class LineupValue:
    #: Expected points with automatic substitutions and the armband rule.
    expected: float
    #: Of which from bench players coming on.
    from_bench: float
    #: Chance the captain plays no minutes.
    captain_absent: float
    #: Chance neither captain nor vice plays: nobody's points are doubled.
    armband_lost: float

    def describe(self) -> str:
        return (
            f"{self.expected:.1f} xP with auto-subs ({self.from_bench:+.1f} from the bench); "
            f"captain misses {self.captain_absent:.0%}, no armband {self.armband_lost:.0%}"
        )


@dataclass(frozen=True, slots=True)
class LineupChoice:
    vice: int
    bench: list[int]
    value: LineupValue


def apply_auto_subs(
    starting_xi: Sequence[int],
    bench: Sequence[int],
    by_id: Mapping[int, Element],
    minutes: Mapping[int, int],
) -> tuple[list[int], list[tuple[int, int]]]:
    """Substitute non-playing starters, respecting formation legality.

    FPL substitutes in bench order and only when the resulting formation is
    still legal — which is exactly why bench *order* is worth getting right.
    """
    final = list(starting_xi)
    subs: list[tuple[int, int]] = []
    available = [p for p in bench if minutes.get(p, 0) > 0]

    for starter in list(final):
        if minutes.get(starter, 0) > 0:
            continue
        starter_position = by_id[starter].position

        for candidate in list(available):
            candidate_position = by_id[candidate].position
            # A keeper can only be replaced by a keeper, and vice versa.
            if (starter_position is Position.GKP) != (candidate_position is Position.GKP):
                continue
            trial = [p for p in final if p != starter] + [candidate]
            if formation_is_legal(trial, by_id):
                final = trial
                available.remove(candidate)
                subs.append((starter, candidate))
                break

    return final, subs


def formation_is_legal(xi: Sequence[int], by_id: Mapping[int, Element]) -> bool:
    if len(xi) != XI_SIZE:
        return False
    for position, (low, high) in FORMATION_BOUNDS.items():
        count = sum(1 for p in xi if by_id[p].position is position)
        if not low <= count <= high:
            return False
    return True


def _draws(
    players: Sequence[int], p_play: Mapping[int, float], samples: int, seed: int
) -> list[frozenset[int]]:
    rng = random.Random(seed)
    return [frozenset(p for p in players if rng.random() < p_play[p]) for _ in range(samples)]


def _value(
    xi: Sequence[int],
    bench: Sequence[int],
    captain: int,
    vice: int,
    by_id: Mapping[int, Element],
    points: Mapping[int, float],
    draws: Sequence[frozenset[int]],
    *,
    chip: str | None,
) -> LineupValue:
    multiplier = 3 if chip == "3xc" else 2
    total = 0.0
    from_bench = 0.0
    lost = 0
    for played in draws:
        if chip == "bboost":
            scorers = [p for p in [*xi, *bench] if p in played]
            on = 0.0
        else:
            minutes = {p: 1 for p in played}
            final, subs = apply_auto_subs(xi, bench, by_id, minutes)
            scorers = [p for p in final if p in played]
            on = sum(points[b] for _, b in subs)
        score = sum(points[p] for p in scorers)
        if captain in played:
            score += (multiplier - 1) * points[captain]
        elif vice in played:
            score += (multiplier - 1) * points[vice]
        else:
            lost += 1
        total += score
        from_bench += on
    n = len(draws) or 1
    return LineupValue(
        expected=round(total / n, 2),
        from_bench=round(from_bench / n, 2),
        captain_absent=0.0,  # filled in by the caller, exact rather than sampled
        armband_lost=round(lost / n, 3),
    )


def best_vice_and_bench(
    xi: Sequence[int],
    bench: Sequence[int],
    captain: int,
    by_id: Mapping[int, Element],
    xp: Mapping[tuple[int, int], float],
    p_play: Mapping[tuple[int, int], float],
    event: int,
    *,
    chip: str | None = None,
    samples: int = SAMPLES,
    seed: int = 0,
) -> LineupChoice:
    """The vice-captain and bench order worth most once absences are priced.

    The XI and captain are kept. The reserve keeper stays first on the bench
    (he can only replace the keeper); the outfield order and the vice are
    searched. The default choice (best projected starter as vice, bench by
    projection) is kept unless another is strictly better on the same draws.
    """
    players = [*xi, *bench]
    chance = {
        p: min(1.0, max(0.0, p_play.get((p, event), 1.0 if xp.get((p, event), 0.0) else 0.0)))
        for p in players
    }
    points = {p: (xp.get((p, event), 0.0) / chance[p] if chance[p] > 0 else 0.0) for p in players}
    draws = _draws(players, chance, samples, seed)

    keepers = [p for p in bench if by_id[p].position is Position.GKP]
    outfield = [p for p in bench if by_id[p].position is not Position.GKP]
    ranked = sorted(
        (p for p in xi if p != captain), key=lambda p: (xp.get((p, event), 0.0), -p), reverse=True
    )
    default = (ranked[0], [*keepers, *outfield])
    candidates = [default] + [
        (vice, [*keepers, *order])
        for vice in ranked[:VICE_CANDIDATES]
        for order in itertools.permutations(outfield)
        if (vice, [*keepers, *order]) != default
    ]

    best: tuple[float, int, list[int], LineupValue] | None = None
    for vice, order in candidates:
        value = _value(xi, order, captain, vice, by_id, points, draws, chip=chip)
        if best is None or value.expected > best[0] + 1e-9:
            best = (value.expected, vice, order, value)
    assert best is not None
    _, vice, order, value = best
    value = LineupValue(
        expected=value.expected,
        from_bench=value.from_bench,
        captain_absent=round(1.0 - chance[captain], 3),
        armband_lost=value.armband_lost,
    )
    return LineupChoice(vice=vice, bench=list(order), value=value)


__all__ = [
    "SAMPLES",
    "LineupChoice",
    "LineupValue",
    "apply_auto_subs",
    "best_vice_and_bench",
    "formation_is_legal",
]

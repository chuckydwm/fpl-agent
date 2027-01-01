"""How much a plan depends on the exact projections.

A deterministic solve treats every expected-points figure as exact. They are
not: a 0.3-point edge between two transfers is well inside the model's error.
``robustness`` re-solves the same problem with each player's projections
scaled by random noise and counts how often each coming-week decision comes
back. A move that survives most perturbed solves is a real edge; one that
appears in a minority is a coin flip the base plan happened to land on.

The noise is one factor per player across the whole horizon (a player the
model over-rates is over-rated every week), drawn as ``max(0, 1 + N(0, noise))``.
Optional correlated scenarios (all off by default, which leaves the plain
check exactly as it was):

* ``team_noise``: one extra factor per club across the horizon, so a club's
  players rise and fall together (team goals, a new manager);
* ``rotation``: for each club and gameweek, the chance the club rotates that
  week; when it does, each of its players is benched with his own chance of
  not starting (``p_start``) and keeps :data:`BENCHED_SHARE` of his projection;
* ``price_change``: the chance each player's price moves one tenth up or
  down before the deadline. Selling prices never exceed the new price. This
  tests whether the moves are still affordable.

Every perturbed plan goes through ``optimise``, so it is validated like any
other; a perturbed solve that fails is counted, not hidden.
"""

from __future__ import annotations

import random
from collections import Counter
from dataclasses import dataclass, field, replace

from fpl_agent.optimiser.squad import OptimiserInput, SolverError, TransferPlan, optimise

#: Relative spread of the per-player noise. FPL projections typically miss by
#: a third or more per gameweek; 0.25 per player over the horizon is a
#: deliberately moderate default.
DEFAULT_NOISE = 0.25
DEFAULT_SAMPLES = 20

#: Share of a projection a benched player keeps in a rotation scenario (a
#: cameo's worth).
BENCHED_SHARE = 0.2

#: Each perturbed solve is a full MIP; keep any one of them short.
SAMPLE_TIME_LIMIT = 20

#: The first-week moves as a sorted (out, in) signature; empty means "hold".
Moves = tuple[tuple[int, ...], tuple[int, ...]]


def first_week_moves(plan: TransferPlan) -> Moves:
    first = plan.first
    return (tuple(sorted(first.transfers_out)), tuple(sorted(first.transfers_in)))


@dataclass(frozen=True, slots=True)
class Scenarios:
    """Correlated perturbations on top of the per-player noise."""

    team_noise: float = 0.0
    rotation: float = 0.0
    price_change: float = 0.0

    def __bool__(self) -> bool:
        return bool(self.team_noise or self.rotation or self.price_change)

    def describe(self) -> str:
        parts = []
        if self.team_noise:
            parts.append(f"±{self.team_noise:.0%} per club")
        if self.rotation:
            parts.append(f"{self.rotation:.0%} chance a club rotates each week")
        if self.price_change:
            parts.append(f"{self.price_change:.0%} of prices move 0.1")
        return ", ".join(parts)


@dataclass(frozen=True, slots=True)
class Robustness:
    samples: int
    failed: int
    noise: float
    scenarios: Scenarios = field(default_factory=Scenarios)
    #: How often each set of coming-week moves came back.
    moves: Counter[Moves] = field(default_factory=Counter)
    #: How often each player was captain in the coming week.
    captains: Counter[int] = field(default_factory=Counter)
    #: How often each player was bought in the coming week (any move set).
    buys: Counter[int] = field(default_factory=Counter)

    @property
    def solved(self) -> int:
        return self.samples - self.failed

    def share(self, count: int) -> float:
        return count / self.solved if self.solved else 0.0

    def describe(self, base: TransferPlan, names: dict[int, str]) -> list[str]:
        """Lines for the CLI: the base plan's support first, then the alternatives."""

        def label(moves: Moves) -> str:
            out, into = moves
            if not out and not into:
                return "hold"
            return (
                f"out {', '.join(str(names.get(o, o)) for o in out)}; "
                f"in {', '.join(str(names.get(i, i)) for i in into)}"
            )

        if not self.solved:
            return [f"Robustness: all {self.samples} perturbed solves failed."]
        base_moves = first_week_moves(base)
        lines = [
            f"Robustness over {self.solved} perturbed solves (±{self.noise:.0%} per player"
            + (f"; {self.scenarios.describe()}" if self.scenarios else "")
            + (f", {self.failed} failed" if self.failed else "")
            + "):",
            f"  this plan's moves ({label(base_moves)}): {self.share(self.moves[base_moves]):.0%}",
        ]
        for moves, count in self.moves.most_common(4):
            if moves != base_moves:
                lines.append(f"  instead {label(moves)}: {self.share(count):.0%}")
        captain = base.first.captain
        lines.append(
            f"  captain {names.get(captain, captain)}: {self.share(self.captains[captain]):.0%}"
            + "".join(
                f" · {names.get(c, c)} {self.share(n):.0%}"
                for c, n in self.captains.most_common(3)
                if c != captain
            )
        )
        return lines


def perturb(
    xp: dict[tuple[int, int], float], rng: random.Random, noise: float
) -> dict[tuple[int, int], float]:
    """Scale every projection of a player by one shared random factor."""
    factor: dict[int, float] = {}
    out: dict[tuple[int, int], float] = {}
    for (element_id, event), value in xp.items():
        if element_id not in factor:
            factor[element_id] = max(0.0, 1.0 + rng.gauss(0.0, noise))
        out[(element_id, event)] = value * factor[element_id]
    return out


def correlate(
    spec: OptimiserInput,
    xp: dict[tuple[int, int], float],
    rng: random.Random,
    scenarios: Scenarios,
    p_start: dict[tuple[int, int], float],
) -> OptimiserInput:
    """The spec with ``xp`` and the correlated scenarios applied. Draws from
    ``rng`` only for the scenarios that are switched on."""
    team_of = {e.id: e.team for e in spec.elements}
    out = dict(xp)
    if scenarios.team_noise:
        factor = {
            team: max(0.0, 1.0 + rng.gauss(0.0, scenarios.team_noise))
            for team in sorted(set(team_of.values()))
        }
        out = {key: value * factor[team_of[key[0]]] for key, value in out.items()}
    if scenarios.rotation:
        rotating = {
            (team, event)
            for team in sorted(set(team_of.values()))
            for event in sorted(spec.events)
            if rng.random() < scenarios.rotation
        }
        for key in sorted(out):
            pid, event = key
            if (team_of[pid], event) in rotating and rng.random() > p_start.get(key, 0.5):
                out[key] *= BENCHED_SHARE
    elements = spec.elements
    sell = spec.sell_price_tenths
    if scenarios.price_change:
        moved = []
        for e in elements:
            if rng.random() < scenarios.price_change:
                step = 1 if rng.random() < 0.5 else -1
                moved.append(e.model_copy(update={"now_cost": max(1, e.now_cost + step)}))
            else:
                moved.append(e)
        elements = moved
        cost = {e.id: e.now_cost for e in elements}
        sell = {pid: min(price, cost.get(pid, price)) for pid, price in sell.items()}
    return replace(spec, xp=out, elements=elements, sell_price_tenths=sell)


def robustness(
    spec: OptimiserInput,
    *,
    samples: int = DEFAULT_SAMPLES,
    noise: float = DEFAULT_NOISE,
    seed: int | None = None,
    time_limit: int = SAMPLE_TIME_LIMIT,
    scenarios: Scenarios | None = None,
    p_start: dict[tuple[int, int], float] | None = None,
) -> Robustness:
    """Re-solve ``spec`` ``samples`` times with perturbed projections.

    ``scenarios`` adds correlated club, rotation and price scenarios;
    ``p_start`` (player, gameweek -> start chance) feeds the rotation one."""
    scenarios = scenarios or Scenarios()
    if samples < 1:
        raise ValueError("samples must be at least 1")
    if noise < 0 or scenarios.team_noise < 0:
        raise ValueError("noise must be non-negative")
    if not (0.0 <= scenarios.rotation <= 1.0 and 0.0 <= scenarios.price_change <= 1.0):
        raise ValueError("rotation and price_change are chances between 0 and 1")
    rng = random.Random(seed)
    moves: Counter[Moves] = Counter()
    captains: Counter[int] = Counter()
    buys: Counter[int] = Counter()
    failed = 0
    limit = min(spec.solver_time_limit, time_limit)
    for _ in range(samples):
        trial = replace(spec, xp=perturb(spec.xp, rng, noise), solver_time_limit=limit, p_play={})
        if scenarios:
            trial = correlate(trial, trial.xp, rng, scenarios, p_start or {})
        try:
            plan = optimise(trial)
        except SolverError:
            failed += 1
            continue
        moves[first_week_moves(plan)] += 1
        captains[plan.first.captain] += 1
        buys.update(plan.first.transfers_in)
    return Robustness(
        samples=samples,
        failed=failed,
        noise=noise,
        scenarios=scenarios,
        moves=moves,
        captains=captains,
        buys=buys,
    )


__all__ = [
    "BENCHED_SHARE",
    "DEFAULT_NOISE",
    "Scenarios",
    "correlate",
    "DEFAULT_SAMPLES",
    "Robustness",
    "first_week_moves",
    "perturb",
    "robustness",
]

"""Rolling out-of-sample evaluation of the projections against simple baselines.

A claim that the model is good needs a yardstick a child could build. For
each origin gameweek ``o`` this rebuilds the pool as it stood before ``o``
(:meth:`HistoryStore.snapshot_before`), projects ``o`` to ``o + H - 1`` the
way the planner would, and scores every forecast once its gameweek is played.
Two baselines get the same inputs:

* **points**: the player's average points per gameweek before ``o``
  (``average``), and his points in the last gameweek before ``o`` (``last``);
* **minutes**: he does what he did in his last match: starts if he started,
  plays those minutes.

Results are grouped by position and by horizon (1 = the coming gameweek).
Only players who had played before the origin are scored: predicting zeros
for the never-used is easy and would flatter every method equally.

:func:`select_xg_weight` is the only sanctioned way to tune a weight: each
fold picks the candidate with the lowest error on forecasts whose outcomes
were known before the fold, then is scored on the fold. The default stays
unless that out-of-sample score says otherwise, and a person changes it.

The reconstruction is approximate in the ways :class:`DataProvenance` lists
(club, team strengths and fixture rounds are today's). Nothing here reads
the network: build the store with ``fetch_history`` first.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

from fpl_agent.api.models import Fixture, Position, Team
from fpl_agent.backtest.history import HistoryStore
from fpl_agent.backtest.replay import BacktestResult
from fpl_agent.models.expected_points import XG_WEIGHT, project_squad
from fpl_agent.models.fixtures import build_fixture_runs
from fpl_agent.models.minutes import MinutesModel
from fpl_agent.models.team_xg import league_xg

CALIBRATION_BANDS = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0001)


@dataclass(frozen=True, slots=True)
class Forecast:
    element: int
    position: Position
    origin: int
    target: int
    xp: float
    p_start: float
    expected_minutes: float
    baseline_average: float
    baseline_last: float
    baseline_started: bool
    baseline_minutes: int
    points: int
    minutes: int
    started: bool

    @property
    def horizon(self) -> int:
        return self.target - self.origin + 1


def rolling_forecasts(
    store: HistoryStore,
    fixtures: Sequence[Fixture],
    teams: dict[int, Team],
    *,
    origins: Iterable[int],
    horizon: int = 1,
    xg_weight: float = XG_WEIGHT,
    settled: Iterable[int] | None = None,
) -> list[Forecast]:
    """Every scoreable forecast made from each origin, with its baselines.

    ``settled`` lists the gameweeks whose results are final; only those are
    scored. Leave it out only when the store holds no gameweek in progress
    (a partial week would be scored as if complete)."""
    played = set(store.events) if settled is None else set(store.events) & set(settled)
    started_in: dict[tuple[int, int], bool] = {}
    for row in store.rows:
        key = (row.element, row.round)
        started_in[key] = started_in.get(key, False) or row.started

    out: list[Forecast] = []
    for origin in origins:
        before = store.events_before(origin)
        if not before:
            continue
        targets = [origin + k for k in range(horizon) if origin + k in played]
        if not targets:
            continue
        pool = [e for e in store.snapshot_before(origin) if e.minutes > 0]
        recent = store.recent_appearances(origin)
        league = league_xg(store.team_xg_rows(origin, fixtures), fixtures)
        runs = build_fixture_runs(
            list(fixtures), teams, events=list(range(origin, origin + horizon)), league=league
        )
        model = MinutesModel(gameweeks_played=len(before), recent=dict(recent))
        projections = project_squad(
            pool, runs, model, list(range(origin, origin + horizon)), xg_weight=xg_weight
        )
        last_event = before[-1]
        for element in pool:
            history = [store.actual_points(element.id, e) for e in before]
            matches = recent.get(element.id, [])
            last_match = matches[-1] if matches else None
            for target in targets:
                projection = projections[(element.id, target)]
                out.append(
                    Forecast(
                        element=element.id,
                        position=element.position,
                        origin=origin,
                        target=target,
                        xp=projection.xp,
                        # Gameweek-level, like the outcome: started at
                        # least once, independent games in a double.
                        p_start=(1.0 - (1.0 - projection.p_start) ** projection.fixtures)
                        if projection.fixtures
                        else 0.0,
                        expected_minutes=projection.expected_minutes,
                        baseline_average=sum(history) / len(history),
                        baseline_last=float(store.actual_points(element.id, last_event)),
                        baseline_started=bool(last_match and last_match.started),
                        baseline_minutes=last_match.minutes if last_match else 0,
                        points=store.actual_points(element.id, target),
                        minutes=store.actual_minutes(element.id, target),
                        started=started_in.get((element.id, target), False),
                    )
                )
    return out


@dataclass(frozen=True, slots=True)
class Scores:
    """One group's scores: model against the two baselines."""

    n: int
    points_mae: float
    points_bias: float
    average_mae: float
    last_mae: float
    minutes_mae: float
    baseline_minutes_mae: float
    start_brier: float
    baseline_start_brier: float

    @property
    def beats_baselines(self) -> bool:
        return self.points_mae < min(self.average_mae, self.last_mae)


def score(forecasts: Sequence[Forecast]) -> Scores | None:
    """Pure. ``None`` for an empty group."""
    n = len(forecasts)
    if not n:
        return None

    def mean(values: Iterable[float]) -> float:
        return round(sum(values) / n, 3)

    return Scores(
        n=n,
        points_mae=mean(abs(f.xp - f.points) for f in forecasts),
        points_bias=mean(f.xp - f.points for f in forecasts),
        average_mae=mean(abs(f.baseline_average - f.points) for f in forecasts),
        last_mae=mean(abs(f.baseline_last - f.points) for f in forecasts),
        minutes_mae=mean(abs(f.expected_minutes - f.minutes) for f in forecasts),
        baseline_minutes_mae=mean(abs(f.baseline_minutes - f.minutes) for f in forecasts),
        start_brier=mean((f.p_start - f.started) ** 2 for f in forecasts),
        baseline_start_brier=mean((f.baseline_started - f.started) ** 2 for f in forecasts),
    )


def by_position_and_horizon(
    forecasts: Sequence[Forecast],
) -> dict[tuple[str, int], Scores]:
    """Scores per (position, horizon), plus ("ALL", horizon)."""
    groups: dict[tuple[str, int], list[Forecast]] = defaultdict(list)
    for f in forecasts:
        groups[(f.position.value, f.horizon)].append(f)
        groups[("ALL", f.horizon)].append(f)
    out: dict[tuple[str, int], Scores] = {}
    for key, members in sorted(groups.items()):
        scored = score(members)
        if scored is not None:
            out[key] = scored
    return out


def calibration(
    forecasts: Sequence[Forecast],
) -> list[tuple[float, float, float, float, int]]:
    """Start chance: ``(band low, band high, predicted mean, observed rate, n)``."""
    bands: list[tuple[float, float, float, float, int]] = []
    for low, high in zip(CALIBRATION_BANDS, CALIBRATION_BANDS[1:], strict=False):
        members = [f for f in forecasts if low <= f.p_start < high]
        if members:
            bands.append(
                (
                    low,
                    high,
                    round(sum(f.p_start for f in members) / len(members), 3),
                    round(sum(f.started for f in members) / len(members), 3),
                    len(members),
                )
            )
    return bands


@dataclass(frozen=True, slots=True)
class TransferValue:
    """Points the players bought scored minus those sold would have, over
    the ``horizon`` gameweeks from the transfer, per transfer."""

    position: str
    horizon: int
    transfers: int
    mean_gain: float


def transfer_value(
    result: BacktestResult,
    store: HistoryStore,
    *,
    horizons: Sequence[int] = (1, 3),
    settled: Iterable[int] | None = None,
) -> list[TransferValue]:
    """Realised value of the replay's transfers, by position and horizon.

    Each week's buys and sales are paired within position (FPL swaps like for
    like), highest price first. Gameweeks past the data are left out of a
    pair's window, so late transfers count over fewer weeks. Hits are not
    subtracted here: the replay total already does. ``settled`` as in
    :func:`rolling_forecasts`."""
    played = set(store.events) if settled is None else set(store.events) & set(settled)
    gains: dict[tuple[str, int], list[float]] = defaultdict(list)
    previous: frozenset[int] | None = None
    template = store.template
    for gw in result.gameweeks:
        if previous is not None and not gw.initial_build:
            bought = sorted(gw.squad - previous)
            sold = sorted(previous - gw.squad)
            for position in Position:
                ins = [p for p in bought if template[p].position is position]
                outs = [p for p in sold if template[p].position is position]
                for in_id, out_id in zip(ins, outs, strict=False):
                    for h in sorted(set(horizons)):
                        window = [e for e in range(gw.event, gw.event + h) if e in played]
                        gain = sum(
                            store.actual_points(in_id, e) - store.actual_points(out_id, e)
                            for e in window
                        )
                        gains[(position.value, h)].append(gain)
        previous = gw.squad
    return [
        TransferValue(position, h, len(values), round(sum(values) / len(values), 2))
        for (position, h), values in sorted(gains.items())
        if values
    ]


@dataclass(frozen=True, slots=True)
class WeightSelection:
    default: float
    #: Per fold: (origin, chosen weight, its MAE, the default's MAE).
    folds: tuple[tuple[int, float, float, float], ...] = field(default_factory=tuple)

    @property
    def chosen_mae(self) -> float:
        return round(sum(f[2] for f in self.folds) / len(self.folds), 3) if self.folds else 0.0

    @property
    def default_mae(self) -> float:
        return round(sum(f[3] for f in self.folds) / len(self.folds), 3) if self.folds else 0.0

    def describe(self) -> list[str]:
        if not self.folds:
            return ["Weight selection: not enough gameweeks for a training window."]
        picks = ", ".join(f"GW{o}: {w:.1f}" for o, w, _, _ in self.folds)
        return [
            f"xG weight chosen on earlier weeks only ({picks}).",
            f"Out-of-sample points MAE: tuned {self.chosen_mae:.3f} vs default "
            f"{self.default:.1f} {self.default_mae:.3f}. Change the default only if the "
            "tuned error is lower across a whole season.",
        ]


def select_xg_weight(
    store: HistoryStore,
    fixtures: Sequence[Fixture],
    teams: dict[int, Team],
    *,
    origins: Sequence[int],
    candidates: Sequence[float] = (0.5, 0.6, 0.7, 0.8, 0.9),
    min_train: int = 3,
    settled: Iterable[int] | None = None,
) -> WeightSelection:
    """Rolling-origin selection of the xG weight, one gameweek ahead."""
    if XG_WEIGHT not in candidates:
        candidates = (*candidates, XG_WEIGHT)
    maes: dict[float, dict[int, float]] = {}
    for weight in candidates:
        rows = rolling_forecasts(
            store, fixtures, teams, origins=origins, xg_weight=weight, settled=settled
        )
        per_origin: dict[int, list[float]] = defaultdict(list)
        for f in rows:
            per_origin[f.origin].append(abs(f.xp - f.points))
        maes[weight] = {o: sum(v) / len(v) for o, v in per_origin.items()}
    folds: list[tuple[int, float, float, float]] = []
    scored = sorted(set().union(*(m.keys() for m in maes.values())))
    for index, origin in enumerate(scored):
        train = scored[:index]
        if len(train) < min_train:
            continue
        best = min(
            candidates,
            key=lambda w: (sum(maes[w][o] for o in train) / len(train), abs(w - XG_WEIGHT)),
        )
        folds.append(
            (origin, best, round(maes[best][origin], 3), round(maes[XG_WEIGHT][origin], 3))
        )
    return WeightSelection(default=XG_WEIGHT, folds=tuple(folds))


__all__ = [
    "Forecast",
    "Scores",
    "TransferValue",
    "WeightSelection",
    "by_position_and_horizon",
    "calibration",
    "rolling_forecasts",
    "score",
    "select_xg_weight",
    "transfer_value",
]

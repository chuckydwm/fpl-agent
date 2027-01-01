"""Rolling out-of-sample evaluation, transfer value, weight selection and
correlated robustness scenarios."""

from __future__ import annotations

import random
from datetime import UTC, datetime, timedelta

import pytest

from fpl_agent.api.models import Element, Fixture, Position
from fpl_agent.backtest.evaluation import (
    Forecast,
    by_position_and_horizon,
    calibration,
    rolling_forecasts,
    score,
    select_xg_weight,
    transfer_value,
)
from fpl_agent.backtest.history import HistoryStore, PlayerGameweek
from fpl_agent.backtest.replay import BacktestResult, GameweekResult
from fpl_agent.optimiser.robust import Scenarios, correlate, robustness
from fpl_agent.optimiser.squad import OptimiserInput

ROUNDS = (1, 2, 3, 4, 5, 6)


def _rows(elements: list[Element], *, bump: dict[tuple[int, int], int] | None = None):
    rows: list[PlayerGameweek] = []
    for element in elements:
        for r in ROUNDS:
            scored = (element.id + r) % 7 + (bump or {}).get((element.id, r), 0)
            rows.append(
                PlayerGameweek(
                    element=element.id,
                    round=r,
                    fixture=element.team * 100 + r,
                    total_points=scored,
                    minutes=0 if (element.id + r) % 5 == 0 else 90,
                    goals_scored=1 if scored > 5 else 0,
                    assists=1 if scored == 4 else 0,
                    value=element.now_cost,
                )
            )
    return rows


@pytest.fixture
def six_rounds(elements: list[Element]) -> HistoryStore:
    return HistoryStore(rows=_rows(elements), template={e.id: e for e in elements})


@pytest.fixture
def season(teams) -> list[Fixture]:
    kick = datetime(2026, 8, 20, tzinfo=UTC)
    out: list[Fixture] = []
    fid = 1
    for r in ROUNDS:
        pairs = [(1, 2), (3, 4), (5, 6)] if r % 2 else [(2, 3), (4, 5), (6, 1)]
        for h, a in pairs:
            out.append(
                Fixture(
                    id=fid, event=r, team_h=h, team_a=a, kickoff_time=kick + timedelta(days=7 * r)
                )
            )
            fid += 1
    return out


class TestRollingForecasts:
    def test_no_forecast_without_history_before_the_origin(self, six_rounds, season, teams):
        assert rolling_forecasts(six_rounds, season, teams, origins=[1]) == []

    def test_horizons_are_scored_separately(self, six_rounds, season, teams):
        rows = rolling_forecasts(six_rounds, season, teams, origins=[3], horizon=3)
        assert {f.horizon for f in rows} == {1, 2, 3}
        assert {f.target for f in rows} == {3, 4, 5}

    def test_only_settled_gameweeks_are_scored(self, six_rounds, season, teams):
        rows = rolling_forecasts(
            six_rounds, season, teams, origins=[4], horizon=3, settled=[1, 2, 3, 4, 5]
        )
        assert {f.target for f in rows} == {4, 5}

    def test_forecasts_do_not_see_the_outcome(self, elements, six_rounds, season, teams):
        """Changing what happens in the target round changes nothing forecast."""
        changed = HistoryStore(
            rows=_rows(elements, bump={(e.id, 4): 9 for e in elements}),
            template={e.id: e for e in elements},
        )
        a = rolling_forecasts(six_rounds, season, teams, origins=[4])
        b = rolling_forecasts(changed, season, teams, origins=[4])
        assert [f.xp for f in a] == [f.xp for f in b]
        assert [f.points for f in a] != [f.points for f in b]

    def test_a_double_is_forecast_as_starting_at_least_once(self, six_rounds, season, teams):
        extra = Fixture(
            id=999,
            event=4,
            team_h=1,
            team_a=3,
            kickoff_time=datetime(2026, 9, 18, tzinfo=UTC),
        )
        single = rolling_forecasts(six_rounds, season, teams, origins=[4])
        double = rolling_forecasts(six_rounds, [*season, extra], teams, origins=[4])
        team_one = {e.id for e in six_rounds.template.values() if e.team == 1}
        one = {f.element: f.p_start for f in single if f.element in team_one}
        two = {f.element: f.p_start for f in double if f.element in team_one}
        for pid, p in one.items():
            assert two[pid] == pytest.approx(1 - (1 - p) ** 2)

    def test_baselines_use_only_earlier_rounds(self, elements, six_rounds, season, teams):
        rows = rolling_forecasts(six_rounds, season, teams, origins=[4])
        f = next(r for r in rows if r.element == elements[0].id)
        history = [six_rounds.actual_points(f.element, e) for e in (1, 2, 3)]
        assert f.baseline_average == pytest.approx(sum(history) / 3)
        assert f.baseline_last == six_rounds.actual_points(f.element, 3)


def _forecast(**kw) -> Forecast:
    base = dict(
        element=1,
        position=Position.MID,
        origin=5,
        target=5,
        xp=4.0,
        p_start=0.9,
        expected_minutes=80.0,
        baseline_average=3.0,
        baseline_last=8.0,
        baseline_started=True,
        baseline_minutes=90,
        points=5,
        minutes=90,
        started=True,
    )
    base.update(kw)
    return Forecast(**base)


class TestScores:
    def test_model_against_both_baselines(self):
        sc = score([_forecast(), _forecast(xp=6.0, points=2)])
        assert sc is not None
        assert sc.points_mae == pytest.approx((1 + 4) / 2)
        assert sc.average_mae == pytest.approx((2 + 1) / 2)
        assert sc.last_mae == pytest.approx((3 + 6) / 2)
        assert sc.start_brier == pytest.approx(0.01)
        assert not sc.beats_baselines

    def test_empty_group_has_no_score(self):
        assert score([]) is None

    def test_grouped_by_position_and_horizon_with_a_total(self):
        groups = by_position_and_horizon([_forecast(), _forecast(position=Position.DEF, target=6)])
        assert set(groups) == {("MID", 1), ("DEF", 2), ("ALL", 1), ("ALL", 2)}

    def test_calibration_bands(self):
        bands = calibration([_forecast(p_start=0.1, started=False), _forecast(p_start=0.9)])
        assert [(b[0], b[3]) for b in bands] == [(0.0, 0.0), (0.8, 1.0)]


class TestTransferValue:
    def test_pairs_buys_and_sales_within_position(self, elements, six_rounds):
        mids = [e.id for e in elements if e.position is Position.MID]
        a, b = mids[0], mids[1]

        def gw(event: int, squad: set[int], build: bool = False) -> GameweekResult:
            return GameweekResult(
                event=event,
                points=0,
                squad=frozenset(squad),
                starting_xi=(),
                hits=0,
                captain=a,
                captain_points=0,
                bench_points=0,
                auto_subs=[],
                transfers=0 if build else 1,
                squad_value=0.0,
                bank_tenths=0,
                initial_build=build,
            )

        result = BacktestResult("t", [gw(2, {a}, build=True), gw(3, {b})])
        values = transfer_value(result, six_rounds, horizons=(1, 2))
        one = next(v for v in values if v.horizon == 1)
        two = next(v for v in values if v.horizon == 2)
        expected_one = six_rounds.actual_points(b, 3) - six_rounds.actual_points(a, 3)
        assert one.position == "MID" and one.transfers == 1
        assert one.mean_gain == expected_one
        assert two.mean_gain == expected_one + (
            six_rounds.actual_points(b, 4) - six_rounds.actual_points(a, 4)
        )
        # `fpl evaluate --horizon 1` asks for (1, 1): still one transfer.
        same = transfer_value(result, six_rounds, horizons=(1, 1))
        assert [v.transfers for v in same] == [1]


class TestWeightSelection:
    def test_each_fold_is_chosen_on_earlier_weeks_only(self, six_rounds, season, teams):
        sel = select_xg_weight(
            six_rounds, season, teams, origins=[2, 3, 4, 5, 6], candidates=(0.5, 0.9), min_train=2
        )
        assert [f[0] for f in sel.folds] == [4, 5, 6]
        assert all(w in (0.5, 0.7, 0.9) for _, w, _, _ in sel.folds)
        assert "earlier weeks only" in sel.describe()[0]

    def test_too_little_history_says_so(self, six_rounds, season, teams):
        sel = select_xg_weight(six_rounds, season, teams, origins=[2, 3], min_train=3)
        assert not sel.folds and "not enough" in sel.describe()[0]


class TestCorrelatedScenarios:
    @pytest.fixture
    def spec(self, elements) -> OptimiserInput:
        return OptimiserInput(
            elements=elements,
            xp={(e.id, g): 3.0 for e in elements for g in (1, 2)},
            events=[1, 2],
            current_squad=set(),
            bank_tenths=1000,
            free_transfers=0,
            sell_price_tenths={elements[0].id: elements[0].now_cost},
        )

    def test_a_club_moves_together(self, spec, elements):
        out = correlate(spec, spec.xp, random.Random(1), Scenarios(team_noise=0.5), {})
        for team in {e.team for e in elements}:
            values = {out.xp[(e.id, g)] for e in elements if e.team == team for g in (1, 2)}
            assert len(values) == 1

    def test_rotation_benches_players_unlikely_to_start(self, spec, elements):
        p_start = {(e.id, g): 0.0 for e in elements for g in (1, 2)}
        out = correlate(spec, spec.xp, random.Random(1), Scenarios(rotation=1.0), p_start)
        assert all(v == pytest.approx(0.6) for v in out.xp.values())
        sure = {k: 1.0 for k in p_start}
        kept = correlate(spec, spec.xp, random.Random(1), Scenarios(rotation=1.0), sure)
        assert set(kept.xp.values()) == {3.0}

    def test_price_moves_keep_selling_prices_at_or_below_the_price(self, spec, elements):
        out = correlate(spec, spec.xp, random.Random(3), Scenarios(price_change=1.0), {})
        before = {e.id: e.now_cost for e in elements}
        assert all(abs(e.now_cost - before[e.id]) == 1 for e in out.elements)
        pid = elements[0].id
        new = next(e.now_cost for e in out.elements if e.id == pid)
        assert out.sell_price_tenths[pid] <= new

    def test_scenarios_reach_every_solve(self, spec, monkeypatch):
        from fpl_agent.optimiser import robust

        calls = []
        real = robust.correlate

        def spy(*args, **kwargs):
            calls.append(1)
            return real(*args, **kwargs)

        monkeypatch.setattr(robust, "correlate", spy)
        robustness(spec, samples=2, seed=5, scenarios=Scenarios(rotation=0.5))
        assert len(calls) == 2
        robustness(spec, samples=2, seed=5)
        assert len(calls) == 2

    def test_no_scenarios_leaves_the_check_as_it_was(self, spec):
        a = robustness(spec, samples=2, noise=0.3, seed=5)
        b = robustness(spec, samples=2, noise=0.3, seed=5, scenarios=Scenarios())
        assert a.moves == b.moves and a.captains == b.captains

    def test_scenarios_are_named_in_the_report(self, spec):
        check = robustness(
            spec, samples=2, seed=5, scenarios=Scenarios(team_noise=0.2, rotation=0.3)
        )
        assert check.scenarios.describe() == "±20% per club, 30% chance a club rotates each week"

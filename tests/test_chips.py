"""Chips in the optimiser and the independent validator, and lineup risk."""

from __future__ import annotations

from dataclasses import replace

import pytest

from fpl_agent.api.models import Element, Position
from fpl_agent.optimiser.lineup import apply_auto_subs, best_vice_and_bench
from fpl_agent.optimiser.squad import (
    BENCH_BOOST,
    FREE_HIT,
    TRIPLE_CAPTAIN,
    WILDCARD,
    OptimiserInput,
    optimise,
    transfer_ledger,
    validate_plan,
)

pytest.importorskip("pulp")

EVENTS = [1, 2]


def _flat_xp(elements: list[Element], events=EVENTS) -> dict[tuple[int, int], float]:
    """Cheap players a little worse, everyone the same every week. The small
    per-player term breaks ties, as real projections do."""
    return {(e.id, g): 2.0 + e.now_cost / 40 + e.id / 997 for e in elements for g in events}


@pytest.fixture
def held(elements: list[Element]) -> set[int]:
    """A legal squad built once, used as the squad going into GW1."""
    plan = optimise(
        OptimiserInput(
            elements=elements,
            xp=_flat_xp(elements, [1]),
            events=[1],
            current_squad=set(),
            bank_tenths=1000,
            free_transfers=0,
        )
    )
    return plan.first.squad


def _spec(elements, held, xp, **kw) -> OptimiserInput:
    base = dict(
        elements=elements,
        xp=xp,
        events=EVENTS,
        current_squad=set(held),
        bank_tenths=20,
        free_transfers=1,
        max_transfers_per_event=1,
        decay=1.0,
    )
    base.update(kw)
    return OptimiserInput(**base)


class TestLedger:
    def test_a_transfer_chip_keeps_the_banked_transfers(self) -> None:
        assert transfer_ledger(False, 2, [0, 6, 1], chips=[None, WILDCARD, None]) == [
            (2, 0),
            (3, 0),
            (4, 0),
        ]
        assert transfer_ledger(False, 1, [1, 9, 3], chips=[None, FREE_HIT, None]) == [
            (1, 0),
            (1, 0),
            (2, 1),
        ]

    def test_other_chips_leave_the_transfer_rules_alone(self) -> None:
        plain = transfer_ledger(False, 1, [2, 1])
        assert transfer_ledger(False, 1, [2, 1], chips=[BENCH_BOOST, TRIPLE_CAPTAIN]) == plain


class TestNoChipPath:
    def test_no_chips_offered_is_the_old_plan(self, elements, held) -> None:
        xp = _flat_xp(elements)
        plan = optimise(_spec(elements, held, xp))
        again = optimise(_spec(elements, held, xp, chips={}))
        assert plan.gameweeks == again.gameweeks
        assert all(gw.chip is None for gw in plan.gameweeks)


class TestPointsChips:
    def test_triple_captain_goes_where_the_captain_scores_most(self, elements, held) -> None:
        xp = _flat_xp(elements)
        star = max(held, key=lambda p: xp[(p, 1)])
        xp[(star, 2)] = 30.0
        plan = optimise(_spec(elements, held, xp, chips={TRIPLE_CAPTAIN: (1, 38)}))
        week = plan.gameweeks[1]
        assert week.chip == TRIPLE_CAPTAIN and week.captain == star
        others = sum(xp[(p, 2)] for p in week.starting_xi)
        assert week.expected_points == pytest.approx(others + 2 * 30.0, abs=0.01)
        assert (
            validate_plan(
                plan_spec := _spec(elements, held, xp, chips={TRIPLE_CAPTAIN: (1, 38)}), plan
            )
            == []
        )
        assert plan_spec.chips

    def test_bench_boost_goes_where_the_bench_scores_most(self, elements, held) -> None:
        xp = _flat_xp(elements)
        base = optimise(_spec(elements, held, xp))
        for pid in base.gameweeks[1].bench:
            xp[(pid, 2)] = 6.0
        plan = optimise(_spec(elements, held, xp, chips={BENCH_BOOST: (1, 38)}))
        assert [gw.chip for gw in plan.gameweeks] == [None, BENCH_BOOST]

    def test_one_chip_per_week(self, elements, held) -> None:
        xp = _flat_xp(elements)
        star = max(held, key=lambda p: xp[(p, 1)])
        xp[(star, 1)] = 30.0
        plan = optimise(
            _spec(elements, held, xp, chips={TRIPLE_CAPTAIN: (1, 1), BENCH_BOOST: (1, 1)})
        )
        assert sum(gw.chip is not None for gw in plan.gameweeks) == 1

    def test_a_chip_is_only_played_inside_its_window(self, elements, held) -> None:
        xp = _flat_xp(elements)
        star = max(held, key=lambda p: xp[(p, 1)])
        xp[(star, 2)] = 30.0
        plan = optimise(_spec(elements, held, xp, chips={TRIPLE_CAPTAIN: (1, 1)}))
        assert plan.gameweeks[1].chip is None

    def test_unknown_chips_are_refused(self, elements, held) -> None:
        with pytest.raises(ValueError, match="unknown chips"):
            optimise(_spec(elements, held, _flat_xp(elements), chips={"4xc": (1, 38)}))


class TestTransferChips:
    def test_wildcard_rebuilds_without_hits_and_keeps_free_transfers(self, elements, held) -> None:
        xp = _flat_xp(elements)
        outsiders = [e.id for e in elements if e.id not in held]
        for pid in outsiders:
            xp[(pid, 2)] = xp[(pid, 2)] + 4.0
        spec = _spec(elements, held, xp, free_transfers=2, chips={WILDCARD: (1, 38)})
        plan = optimise(spec)
        chips = [gw.chip for gw in plan.gameweeks]
        assert WILDCARD in chips
        week = plan.gameweeks[chips.index(WILDCARD)]
        assert week.hits == 0 and len(week.transfers_in) > spec.max_transfers_per_event
        assert validate_plan(spec, plan) == []

    def test_free_hit_is_temporary(self, elements, held) -> None:
        xp = _flat_xp(elements)
        for e in elements:
            if e.id not in held:
                xp[(e.id, 1)] += 5.0
        spec = _spec(elements, held, xp, chips={FREE_HIT: (1, 38)})
        plan = optimise(spec)
        first, second = plan.gameweeks[0], plan.gameweeks[1]
        assert first.chip == FREE_HIT and first.hits == 0
        assert len(first.transfers_in) > spec.max_transfers_per_event
        assert first.bank_tenths == spec.bank_tenths
        # The squad comes back the week after; banked transfers are kept (+1).
        assert second.squad == (set(held) - set(second.transfers_out)) | set(second.transfers_in)
        assert second.free_transfers == 2
        assert validate_plan(spec, plan) == []

    def test_no_transfer_chip_on_a_free_build(self, elements) -> None:
        spec = OptimiserInput(
            elements=elements,
            xp=_flat_xp(elements, [1, 2]),
            events=[1, 2],
            current_squad=set(),
            bank_tenths=1000,
            free_transfers=0,
            chips={WILDCARD: (1, 38), FREE_HIT: (1, 38)},
        )
        assert optimise(spec).first.chip is None


class TestValidator:
    @pytest.fixture
    def played(self, elements, held):
        xp = _flat_xp(elements)
        star = max(held, key=lambda p: xp[(p, 1)])
        xp[(star, 1)] = 30.0
        spec = _spec(elements, held, xp, chips={TRIPLE_CAPTAIN: (1, 38)})
        plan = optimise(spec)
        assert plan.first.chip == TRIPLE_CAPTAIN
        return spec, plan

    def test_catches_an_unavailable_chip(self, played) -> None:
        spec, plan = played
        assert any("not available" in p for p in validate_plan(replace(spec, chips={}), plan))

    def test_catches_a_chip_outside_its_window(self, played) -> None:
        spec, plan = played
        late = replace(spec, chips={TRIPLE_CAPTAIN: (2, 38)})
        assert any("only playable" in p for p in validate_plan(late, plan))

    def test_catches_a_chip_played_twice(self, played) -> None:
        spec, plan = played
        twice = replace(
            plan, gameweeks=[plan.first, replace(plan.gameweeks[1], chip=TRIPLE_CAPTAIN)]
        )
        spec = replace(spec, events=[1, 2])
        assert any("played twice" in p for p in validate_plan(spec, twice))

    def test_catches_an_unaffordable_free_hit(self, elements, held) -> None:
        xp = _flat_xp(elements)
        for e in elements:
            if e.id not in held:
                xp[(e.id, 1)] += 5.0
        spec = _spec(elements, held, xp, chips={FREE_HIT: (1, 38)})
        plan = optimise(spec)
        poorer = replace(spec, bank_tenths=spec.bank_tenths - 400)
        assert any("Free Hit moves cost" in p for p in validate_plan(poorer, plan))

    def test_free_hit_keeps_locked_players(self, elements, held) -> None:
        xp = _flat_xp(elements)
        for e in elements:
            if e.id not in held:
                xp[(e.id, 1)] += 5.0
        locked = min(held, key=lambda p: xp[(p, 1)])
        spec = _spec(elements, held, xp, chips={FREE_HIT: (1, 38)}, locked={locked})
        plan = optimise(spec)
        assert plan.first.chip == FREE_HIT and locked in plan.first.squad
        assert validate_plan(spec, plan) == []

    def test_free_hit_budget_keeps_holdings_at_no_cost(self, elements, held) -> None:
        """Selling prices below today's price must not make keeping a player
        unaffordable: only temporary buys and sales move money."""
        by_id = {e.id: e for e in elements}
        xp = _flat_xp(elements)
        cheap_swap = sorted((e for e in elements if e.id not in held), key=lambda e: e.now_cost)[:3]
        for e in cheap_swap:
            xp[(e.id, 1)] += 20.0
        spec = _spec(
            elements,
            held,
            xp,
            bank_tenths=0,
            chips={FREE_HIT: (1, 38)},
            sell_price_tenths={p: by_id[p].now_cost - 5 for p in held},
        )
        plan = optimise(spec)
        assert plan.first.chip == FREE_HIT
        assert validate_plan(spec, plan) == []


def _squad(elements: list[Element], held: set[int]) -> dict[int, Element]:
    return {e.id: e for e in elements}


class TestLineupRisk:
    def test_the_vice_is_someone_likely_to_play(self, elements, held) -> None:
        by_id = _squad(elements, held)
        plan = optimise(_spec(elements, held, _flat_xp(elements), events=[1]))
        gw = plan.first
        held = gw.squad
        xp = {(p, 1): 5.0 for p in held}
        xp[(gw.captain, 1)] = 8.0
        default_vice = max(
            (p for p in gw.starting_xi if p != gw.captain), key=lambda p: (xp[(p, 1)], -p)
        )
        p_play = {(p, 1): 1.0 for p in held}
        p_play[(gw.captain, 1)] = 0.5
        p_play[(default_vice, 1)] = 0.2
        xp[(default_vice, 1)] = 5.0 * 0.2 + 0.01  # best on paper, rarely plays
        choice = best_vice_and_bench(gw.starting_xi, gw.bench, gw.captain, by_id, xp, p_play, 1)
        assert choice.vice != default_vice
        assert choice.value.captain_absent == pytest.approx(0.5)
        # With the old vice the armband is lost half x 80% of the time.
        assert choice.value.armband_lost < 0.5 * 0.8

    def test_bench_order_follows_who_can_legally_come_on(self, elements, held) -> None:
        by_id = _squad(elements, held)
        plan = optimise(_spec(elements, held, _flat_xp(elements), events=[1]))
        gw = plan.first
        xi, bench = list(gw.starting_xi), list(gw.bench)
        held = gw.squad
        defenders = [p for p in xi if by_id[p].position is Position.DEF]
        if len(defenders) != 3:
            pytest.skip("needs a three-defender XI")
        outfield = [p for p in bench if by_id[p].position is not Position.GKP]
        bench_def = [p for p in outfield if by_id[p].position is Position.DEF]
        if not bench_def:
            pytest.skip("needs a defender on the bench")
        # A starting defender rarely plays; only a defender can replace him.
        xp = {(p, 1): 4.0 for p in held}
        p_play = {(p, 1): 1.0 for p in held}
        p_play[(defenders[0], 1)] = 0.1
        xp[(defenders[0], 1)] = 0.4
        for p in outfield:
            xp[(p, 1)] = 6.0 if p not in bench_def else 3.0
        choice = best_vice_and_bench(xi, bench, gw.captain, by_id, xp, p_play, 1)
        assert choice.value.from_bench > 0

    def test_auto_subs_respect_the_formation(self, elements, held) -> None:
        by_id = _squad(elements, held)
        defs = [p for p in held if by_id[p].position is Position.DEF]
        mids = [p for p in held if by_id[p].position is Position.MID]
        fwds = [p for p in held if by_id[p].position is Position.FWD]
        gks = [p for p in held if by_id[p].position is Position.GKP]
        xi = [gks[0], *defs[:3], *mids[:5], *fwds[:2]]
        bench = [gks[1], fwds[2], defs[3], defs[4]]
        minutes = {p: 90 for p in held}
        minutes[defs[0]] = 0
        final, subs = apply_auto_subs(xi, bench, by_id, minutes)
        assert subs == [(defs[0], defs[3])]

    def test_optimise_uses_lineup_risk_when_given_chances(self, elements, held) -> None:
        xp = _flat_xp(elements, [1])
        p_play = {(p, 1): 0.9 for p in held}
        plan = optimise(_spec(elements, held, xp, events=[1], p_play=p_play))
        assert plan.first.lineup is not None
        assert "auto-subs" in plan.first.lineup.describe()
        plain = optimise(_spec(elements, held, xp, events=[1]))
        assert plain.first.lineup is None


class TestPlannerChips:
    def test_chip_windows_follow_the_halves(self) -> None:
        from fpl_agent.agent.planner import chip_windows

        w = chip_windows({3: "wildcard", 10: "3xc"}, 17)
        assert w[BENCH_BOOST] == (17, 19) and w[FREE_HIT] == (17, 19)
        assert w[WILDCARD] == (20, 38) and w[TRIPLE_CAPTAIN] == (20, 38)

    def test_an_active_free_hit_counts_in_its_own_week(self) -> None:
        from fpl_agent.agent.planner import chip_windows

        # GW19 Free Hit is skipped by the plan, which starts at GW20: the
        # second-half Free Hit must still be offered.
        w = chip_windows({}, 20, coming_chip="freehit", coming_event=19)
        assert w[FREE_HIT] == (20, 38)
        # Before the fix it was booked to GW20 and the second-half copy lost.
        assert FREE_HIT not in chip_windows({}, 20, coming_chip="freehit")

    def test_a_chip_set_for_the_coming_week_counts_as_played(self) -> None:
        from fpl_agent.agent.planner import chip_windows

        w = chip_windows({}, 19, coming_chip="bboost")
        assert w[BENCH_BOOST] == (20, 38) and w[WILDCARD] == (19, 19)

    def test_second_half_chips_lapse_at_the_end(self) -> None:
        from fpl_agent.agent.planner import chip_windows

        assert WILDCARD not in chip_windows({25: "wildcard"}, 30)

    def test_shortlist_keeps_the_squad_and_the_best(self, elements, held) -> None:
        from fpl_agent.agent.planner import shortlist

        spec = _spec(elements, held, _flat_xp(elements))
        short = shortlist(spec)
        kept = {e.id for e in short.elements}
        assert held <= kept and len(kept) < len(elements)
        best = max(elements, key=lambda e: spec.xp[(e.id, 1)])
        assert best.id in kept

    def test_play_chances_cover_doubles_and_blanks(self) -> None:
        from fpl_agent.models.expected_points import ExpectedPoints, play_chances

        chances = play_chances(
            {
                (1, 1): ExpectedPoints(1, 1, 5.0, 0.5, "", fixtures=2, p_appear=0.5),
                (1, 2): ExpectedPoints(1, 2, 0.0, 0.0, "", fixtures=0, p_appear=0.0),
            }
        )
        assert chances[(1, 1)] == pytest.approx(0.75) and chances[(1, 2)] == 0.0

    def test_the_comparison_says_when_no_chip_is_best(self, elements, held) -> None:
        from fpl_agent.agent.planner import ChipComparison

        plan = optimise(_spec(elements, held, _flat_xp(elements)))
        none = ChipComparison(plan, 100.0, 100.0, {BENCH_BOOST: (1, 19)})
        assert "no chip beats" in none.describe()[0]
        assert "none left" in ChipComparison(plan, 1.0, 1.0, {}).describe()[0]

    def test_compare_chips_offers_only_what_is_left(self, elements, held) -> None:
        from fpl_agent.agent.planner import compare_chips

        xp = _flat_xp(elements)
        star = max(held, key=lambda p: xp[(p, 1)])
        xp[(star, 2)] = 30.0
        spec = _spec(elements, held, xp)
        plain = optimise(spec)
        used_tc = compare_chips(spec, plain, {5: TRIPLE_CAPTAIN})
        # This half's copy is gone; the next half's is outside the horizon.
        assert used_tc.offered[TRIPLE_CAPTAIN] == (20, 38)
        assert TRIPLE_CAPTAIN not in {chip for _, chip in used_tc.played}
        fresh = compare_chips(spec, plain, {})
        assert (2, TRIPLE_CAPTAIN) in fresh.played and fresh.gain > 20
        assert "Triple Captain GW2" in fresh.describe()[0]

"""Squad-selection strategies to replay against each other.

A backtest that only measures the optimiser against itself proves nothing. Each
strategy here answers the same question — "given the reconstructed pool before
this gameweek, what is your squad?" — so their scores are directly comparable.
How far that pool really reflects the past is recorded in
:class:`~fpl_agent.backtest.history.DataProvenance`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime
from typing import Any, Protocol

from fpl_agent.api.models import SQUAD_SIZE, Element, Position
from fpl_agent.models.expected_points import play_chances, project_squad
from fpl_agent.models.fixtures import FixtureRun
from fpl_agent.models.minutes import Appearance, MinutesModel
from fpl_agent.models.team_news import load_records
from fpl_agent.optimiser.squad import GameweekPlan, OptimiserInput, optimise


@dataclass(frozen=True, slots=True)
class Decision:
    """What a strategy wants to field in a gameweek."""

    squad: set[int]
    starting_xi: list[int]
    bench: list[int]
    captain: int
    transfers_in: list[int]
    transfers_out: list[int]
    hits: int
    #: Takes the armband if the captain plays no minutes in the gameweek.
    vice_captain: int | None = None


class Strategy(Protocol):
    """Decide a squad for one gameweek from the pool reconstructed before it."""

    name: str
    #: Gameweeks of fixtures the strategy plans over, starting at the current one.
    #: The replay builds fixture coverage for exactly this many.
    horizon: int
    #: Inputs this strategy reads that a reconstructed replay takes from today's
    #: data. Non-empty means its score uses hindsight and is labelled as such.
    uses_present_data: tuple[str, ...]

    def decide(
        self,
        *,
        event: int,
        pool: list[Element],
        runs: dict[tuple[int, int], tuple[FixtureRun, ...]],
        current_squad: set[int],
        bank_tenths: int,
        selling_prices: dict[int, int],
        free_transfers: int,
        gameweeks_played: int,
        recent: dict[int, list[Appearance]] | None = None,
    ) -> Decision: ...


def _legal_xi(squad: list[int], by_id: dict[int, Element], score: dict[int, float]) -> Decision:
    """Pick the best legal XI from a squad, then order the bench for auto-subs.

    Tries every legal formation and keeps the highest-scoring one. With four
    formations and a 15-man squad this is trivially cheap and avoids the classic
    bug of assuming a fixed shape.

    Selection only: the returned decision carries **no transfers and no hits**.
    A caller that also changed the squad must restore its own transfer
    accounting (see :class:`TemplateStrategy`).
    """
    keepers = sorted(
        (p for p in squad if by_id[p].position is Position.GKP),
        key=lambda p: score.get(p, 0.0),
        reverse=True,
    )
    outfield_by_position = {
        position: sorted(
            (p for p in squad if by_id[p].position is position),
            key=lambda p: score.get(p, 0.0),
            reverse=True,
        )
        for position in (Position.DEF, Position.MID, Position.FWD)
    }

    best: tuple[float, list[int]] | None = None
    for defenders in range(3, 6):
        for midfielders in range(2, 6):
            forwards = 10 - defenders - midfielders
            if not 1 <= forwards <= 3:
                continue
            picks = (
                keepers[:1]
                + outfield_by_position[Position.DEF][:defenders]
                + outfield_by_position[Position.MID][:midfielders]
                + outfield_by_position[Position.FWD][:forwards]
            )
            if len(picks) != 11:
                continue
            total = sum(score.get(p, 0.0) for p in picks)
            if best is None or total > best[0]:
                best = (total, picks)

    assert best is not None, "no legal formation from a valid 15-man squad"
    xi = best[1]
    bench_ids = [p for p in squad if p not in set(xi)]
    bench = [p for p in bench_ids if by_id[p].position is Position.GKP] + sorted(
        (p for p in bench_ids if by_id[p].position is not Position.GKP),
        key=lambda p: score.get(p, 0.0),
        reverse=True,
    )
    ranked = sorted(xi, key=lambda p: (score.get(p, 0.0), -p), reverse=True)
    return Decision(set(squad), xi, bench, ranked[0], [], [], 0, vice_captain=ranked[1])


@dataclass
class OptimiserStrategy:
    """The system under test: project, then solve the integer program.

    ``news`` is a list of raw team-news records and ``deadlines`` the deadline
    of each gameweek. A record counts for a gameweek's decision only if it was
    published before that deadline and had not expired, so a replay sees the
    news exactly as it stood. A gameweek with no known deadline uses no news.
    """

    name: str = "optimiser"
    horizon: int = 1
    max_transfers: int = 2
    decay: float = 0.85
    uses_present_data: tuple[str, ...] = ()
    news: Sequence[Mapping[str, Any]] = ()
    deadlines: Mapping[int, datetime] = field(default_factory=dict)
    #: Choose vice-captain and bench order with automatic substitutions and
    #: the armband handover priced in (:mod:`fpl_agent.optimiser.lineup`).
    lineup_risk: bool = False

    def decide(
        self,
        *,
        event: int,
        pool: list[Element],
        runs: dict[tuple[int, int], tuple[FixtureRun, ...]],
        current_squad: set[int],
        bank_tenths: int,
        selling_prices: dict[int, int],
        free_transfers: int,
        gameweeks_played: int,
        recent: dict[int, list[Appearance]] | None = None,
    ) -> Decision:
        events = [event + offset for offset in range(self.horizon)]
        minutes_model = MinutesModel(gameweeks_played=gameweeks_played, recent=dict(recent or {}))
        as_of = self.deadlines.get(event)
        if self.news and as_of is not None:
            book = load_records(
                self.news, as_of=as_of, known_elements=(e.id for e in pool), events=events
            )
            minutes_model.news = dict(book.accepted)
        projections = project_squad(pool, runs, minutes_model, events)
        xp = {key: value.xp for key, value in projections.items()}

        plan = optimise(
            OptimiserInput(
                elements=pool,
                xp=xp,
                events=events,
                current_squad=current_squad,
                bank_tenths=bank_tenths,
                sell_price_tenths=selling_prices,
                free_transfers=free_transfers,
                decay=self.decay,
                max_transfers_per_event=self.max_transfers,
                p_play=play_chances(projections) if self.lineup_risk else {},
            )
        )
        return _from_plan(plan.first)


def _from_plan(gw: GameweekPlan) -> Decision:
    return Decision(
        squad=set(gw.starting_xi) | set(gw.bench),
        starting_xi=gw.starting_xi,
        bench=gw.bench,
        captain=gw.captain,
        vice_captain=gw.vice_captain,
        transfers_in=gw.transfers_in,
        transfers_out=gw.transfers_out,
        hits=gw.hits,
    )


@dataclass
class HoldStrategy:
    """Build once, then never transfer again.

    The honest floor. Any strategy that cannot beat doing nothing is costing
    you points through churn.
    """

    name: str = "hold"
    horizon: int = 1
    uses_present_data: tuple[str, ...] = ()
    _initial: OptimiserStrategy = field(default_factory=lambda: OptimiserStrategy(horizon=1))

    def decide(
        self,
        *,
        event: int,
        pool: list[Element],
        runs: dict[tuple[int, int], tuple[FixtureRun, ...]],
        current_squad: set[int],
        bank_tenths: int,
        selling_prices: dict[int, int],
        free_transfers: int,
        gameweeks_played: int,
        recent: dict[int, list[Appearance]] | None = None,
    ) -> Decision:
        if not current_squad:
            return self._initial.decide(
                event=event,
                pool=pool,
                runs=runs,
                current_squad=current_squad,
                bank_tenths=bank_tenths,
                selling_prices=selling_prices,
                free_transfers=free_transfers,
                gameweeks_played=gameweeks_played,
                recent=recent,
            )
        by_id = {e.id: e for e in pool if e.id in current_squad}
        minutes_model = MinutesModel(gameweeks_played=gameweeks_played, recent=dict(recent or {}))
        projections = project_squad(list(by_id.values()), runs, minutes_model, [event])
        score = {pid: projections[(pid, event)].xp for pid in by_id}
        return _legal_xi(sorted(current_squad), by_id, score)


@dataclass
class TemplateStrategy:
    """Own the most-selected legal squad you can afford.

    Approximates the crowd. Beating it is what actually moves your rank.

    Built with the same integer program as the optimiser, but maximising
    ownership instead of expected points. Reusing the solver rather than a
    greedy fill guarantees a legal squad whenever one exists — a greedy pass
    has to guess how much budget to reserve, and guesses wrong on any pool
    whose price floor differs from the live game's.

    **Hindsight caveat.** The public API only reports ownership as of today, so
    in a reconstructed replay this benchmark picks with end-of-period knowledge
    of who became popular. It is flagged through ``uses_present_data`` and the
    report labels it; do not read it as a fair baseline.
    """

    name: str = "template"
    horizon: int = 1
    uses_present_data: tuple[str, ...] = ("ownership",)

    def decide(
        self,
        *,
        event: int,
        pool: list[Element],
        runs: dict[tuple[int, int], tuple[FixtureRun, ...]],
        current_squad: set[int],
        bank_tenths: int,
        selling_prices: dict[int, int],
        free_transfers: int,
        gameweeks_played: int,
        recent: dict[int, list[Appearance]] | None = None,
    ) -> Decision:
        by_id = {e.id: e for e in pool}
        ownership = {(e.id, event): e.ownership for e in pool}

        plan = optimise(
            OptimiserInput(
                elements=pool,
                xp=ownership,
                events=[event],
                current_squad=current_squad,
                bank_tenths=bank_tenths,
                sell_price_tenths=selling_prices,
                free_transfers=free_transfers,
                max_transfers_per_event=SQUAD_SIZE,
            )
        )
        decision = _from_plan(plan.first)
        # Re-derive the XI by ownership so the captain is the template captain,
        # but keep the solver's transfers, hits and therefore bank accounting:
        # _legal_xi only chooses who starts.
        flat = {e.id: e.ownership for e in pool}
        selection = _legal_xi(sorted(decision.squad), by_id, flat)
        return replace(
            decision,
            starting_xi=selection.starting_xi,
            bench=selection.bench,
            captain=selection.captain,
            vice_captain=selection.vice_captain,
        )

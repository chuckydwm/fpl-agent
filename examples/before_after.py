"""Before and after the audit changes, on fixed data with no network access.

Uses the seeded synthetic season from ``demo_backtest.py`` (the same numbers
every run), because the FPL terms rule out the agent fetching real history
on its own. With real data, run ``fpl evaluate`` and ``fpl plan --chips``.

    python examples/before_after.py
"""

from __future__ import annotations

import sys
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

from rich.console import Console

sys.path.insert(0, str(Path(__file__).parent))

from demo_backtest import GAMEWEEKS, build_universe  # noqa: E402

from fpl_agent.agent.planner import ChipComparison, chip_windows, shortlist  # noqa: E402
from fpl_agent.backtest.evaluation import (  # noqa: E402
    by_position_and_horizon,
    rolling_forecasts,
    transfer_value,
)
from fpl_agent.backtest.replay import replay  # noqa: E402
from fpl_agent.backtest.strategies import OptimiserStrategy  # noqa: E402
from fpl_agent.models.expected_points import play_chances, project_squad  # noqa: E402
from fpl_agent.models.fixtures import build_fixture_runs  # noqa: E402
from fpl_agent.models.minutes import MinutesModel  # noqa: E402
from fpl_agent.models.team_news import load_records  # noqa: E402
from fpl_agent.optimiser.squad import OptimiserInput, optimise  # noqa: E402

ORIGIN = 8
EVENTS = [8, 9, 10]
AS_OF = datetime(2026, 10, 17, 9, 0, tzinfo=UTC)


def main() -> None:
    console = Console()
    elements, teams, fixtures, store = build_universe()
    pool = store.snapshot_before(ORIGIN)
    by_id = {e.id: e for e in pool}
    runs = build_fixture_runs(fixtures, teams, events=EVENTS)
    recent = dict(store.recent_appearances(ORIGIN))
    played = len(store.events_before(ORIGIN))

    def model(**kw: object) -> MinutesModel:
        return MinutesModel(gameweeks_played=played, recent=recent, **kw)  # type: ignore[arg-type]

    fit = project_squad(pool, runs, model(), EVENTS)
    star = max(pool, key=lambda e: fit[(e.id, ORIGIN)].xp)

    # ---- 1 and 2: an injury, the old assumption, the new one, and news ----
    console.rule("1-2. An injured player over three gameweeks")
    injured = star.model_copy(update={"status": "i", "chance_of_playing_next_round": 0})
    hurt_pool = [injured if e.id == star.id else e for e in pool]
    after = project_squad(hurt_pool, runs, model(), EVENTS)
    record = {
        "element": star.id,
        "events": [8, 9],
        "availability": 0.0,
        "confidence": 0.9,
        "source_url": "https://example.com/press-conference",
        "published_at": (AS_OF - timedelta(hours=2)).isoformat(),
        "expires_at": (AS_OF + timedelta(days=10)).isoformat(),
        "note": "hamstring, two games",
    }
    stale = {**record, "expires_at": (AS_OF - timedelta(hours=1)).isoformat()}
    book = load_records([record, stale], as_of=AS_OF, known_elements=by_id, events=EVENTS)
    with_news = project_squad(hurt_pool, runs, model(news=dict(book.accepted)), EVENTS)
    console.print(f"{star.web_name}, flagged injured now. Expected points per gameweek:")
    console.print("  GW       fit   before (back next week)   after (gradual)   after + news")
    for g in EVENTS:
        before = 0.0 if g == ORIGIN else fit[(star.id, g)].xp  # the old rule: back in full
        console.print(
            f"  GW{g:<3} {fit[(star.id, g)].xp:6.2f}   {before:8.2f}                  "
            f"{after[(star.id, g)].xp:8.2f}          {with_news[(star.id, g)].xp:8.2f}"
        )
    for line in book.describe({star.id: star.web_name}):
        console.print(f"  {line}")
    console.print(f"  Reason GW9: {with_news[(star.id, 9)].reason}")

    # ---- 3: chips and lineup risk -----------------------------------------
    console.rule("3. Chips and lineup risk, GW8-10")
    xp = {k: v.xp for k, v in fit.items()}
    build = optimise(
        OptimiserInput(
            elements=pool,
            xp={k: v for k, v in xp.items() if k[1] == ORIGIN},
            events=[ORIGIN],
            current_squad=set(),
            bank_tenths=1000,
            free_transfers=0,
        )
    )
    squad = build.first.squad
    spec = OptimiserInput(
        elements=pool,
        xp=xp,
        events=EVENTS,
        current_squad=set(squad),
        bank_tenths=build.first.bank_tenths,
        free_transfers=1,
    )
    no_chip = optimise(spec)
    offered = chip_windows({}, ORIGIN)
    chipped = optimise(replace(shortlist(spec), chips=offered))
    comparison = ChipComparison(
        chipped,
        sum(gw.expected_points - 4 * gw.hits for gw in chipped.gameweeks),
        sum(gw.expected_points - 4 * gw.hits for gw in no_chip.gameweeks),
        offered,
    )
    console.print("Before: chips were not modelled. After:")
    for line in comparison.describe():
        console.print(f"  {line}")

    risky = optimise(replace(spec, events=[ORIGIN], p_play=play_chances(fit)))
    plain = optimise(replace(spec, events=[ORIGIN]))
    names = {e.id: e.web_name for e in pool}
    console.print(
        f"  Vice before: {names[plain.first.vice_captain]} (best projected starter); "
        f"after: {names[risky.first.vice_captain]} (priced for the captain missing)"
    )
    console.print(f"  Bench before: {', '.join(names[p] for p in plain.first.bench)}")
    console.print(f"  Bench after:  {', '.join(names[p] for p in risky.first.bench)}")
    if risky.first.lineup is not None:
        console.print(f"  {risky.first.lineup.describe()}")

    # ---- 4: evaluation ----------------------------------------------------
    console.rule("4. Out of sample, GW3-12, against baselines")
    forecasts = rolling_forecasts(
        store, fixtures, teams, origins=range(3, GAMEWEEKS + 1), horizon=2
    )
    console.print("  Pos  H     N   xP MAE  Avg MAE  Last MAE  Start Brier  Base Brier")
    for (position, h), sc in by_position_and_horizon(forecasts).items():
        console.print(
            f"  {position:<4} {h} {sc.n:5d}   {sc.points_mae:6.2f}   {sc.average_mae:6.2f}"
            f"    {sc.last_mae:6.2f}      {sc.start_brier:.3f}       {sc.baseline_start_brier:.3f}"
        )
    result = replay(
        store,
        OptimiserStrategy(horizon=2),
        events=list(range(1, GAMEWEEKS + 1)),
        fixtures=fixtures,
        teams=teams,
    )
    for tv in transfer_value(result, store, horizons=(1, 2)):
        console.print(
            f"  Transfers {tv.position} over {tv.horizon} GW: {tv.mean_gain:+.2f} pts each "
            f"({tv.transfers})"
        )
    console.print(
        "[dim]Synthetic data: the numbers show the machinery works, not that the "
        "model beats anyone on the real game.[/dim]"
    )


if __name__ == "__main__":
    main()

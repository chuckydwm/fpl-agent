"""Command line interface.

    fpl deadline                 # when is it, in your timezone
    fpl squad                    # your current picks, with bench order
    fpl plan --horizon 3         # recommended transfers, XI, captain, bench

None of these commands can modify your team.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import UTC, datetime
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from fpl_agent.agent import predictions
from fpl_agent.agent.planner import SquadStateError, run_plan
from fpl_agent.agent.report import format_deadline, render_plan
from fpl_agent.api.client import BASE_URL, FPLClient, manual_dir, manual_filename, source_mode
from fpl_agent.api.endpoints import (
    get_bootstrap,
    get_entry,
    get_fixtures,
    get_picks,
)
from fpl_agent.backtest.history import fetch_history
from fpl_agent.backtest.metrics import compare, render_report
from fpl_agent.backtest.replay import replay
from fpl_agent.backtest.strategies import (
    HoldStrategy,
    OptimiserStrategy,
    Strategy,
    TemplateStrategy,
)
from fpl_agent.config import Settings
from fpl_agent.models.team_news import NewsFileError
from fpl_agent.ops import common
from fpl_agent.ops.common import load_dotenv
from fpl_agent.optimiser.robust import Scenarios, robustness
from fpl_agent.pricing import fmt_money

#: Oldest saved copy the CLI will fall back to after a failed fetch.
STALE_LIMIT = 24 * 3600

app = typer.Typer(add_completion=False, help="An FPL analyst that recommends, never executes.")
console = Console()


def _resolve_entry(settings: Settings, entry_id: int | None) -> int:
    resolved = entry_id or settings.entry_id
    if resolved is None:
        raise typer.BadParameter(
            "No entry id. Pass --entry-id or set FPL_ENTRY_ID in your .env "
            "(it is the number in your team URL)."
        )
    return resolved


@app.callback()
def _root(verbose: bool = typer.Option(False, "--verbose", "-v")) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )
    # The README's setup puts FPL_ENTRY_ID and FPL_TIMEZONE in the repo .env;
    # the scheduled jobs read it, and the CLI must too. Real variables still win.
    load_dotenv()


manual_app = typer.Typer(help="Manual mode: the agent reads files you saved, never FPL itself.")
app.add_typer(manual_app, name="manual")


def manual_paths(entry_id: int | None, event: int | None) -> list[tuple[str, str]]:
    """(API path, why) for everything the planner and the deadline jobs read."""
    paths = [
        ("/bootstrap-static/", "players, prices, teams, deadlines"),
        ("/fixtures/", "fixtures and results"),
    ]
    if entry_id is not None:
        paths += [
            (f"/entry/{entry_id}/", "your team"),
            (f"/entry/{entry_id}/history/", "free transfers and chips"),
            (f"/entry/{entry_id}/transfers/", "transfers made since the last picks"),
        ]
        if event is not None:
            paths.append((f"/entry/{entry_id}/event/{event}/picks/", f"your GW{event} squad"))
    return paths


def _saved_current_event(root: Path) -> int | None:
    import json

    file = root / manual_filename("/bootstrap-static/")
    try:
        events = json.loads(file.read_text(encoding="utf-8"))["events"]
    except (OSError, ValueError, KeyError):
        return None
    current = next((e for e in events if e.get("is_current")), None)
    return int(current["id"]) if current else None


@manual_app.command("urls")
def manual_urls(
    entry_id: int | None = typer.Option(None, "--entry-id"),
    event: int | None = typer.Option(None, "--event", help="Gameweek of the picks to save."),
) -> None:
    """List the pages to open in your browser and the file name to save each as."""
    settings = Settings.from_env()
    root = manual_dir()
    eid = entry_id or settings.entry_id
    gw = event or _saved_current_event(root)
    table = Table(title=f"Save each page into {root}")
    table.add_column("Open in your browser")
    table.add_column("Save as")
    table.add_column("For")
    table.add_column("Saved")
    for path, why in manual_paths(eid, gw):
        file = root / manual_filename(path)
        saved = (
            datetime.fromtimestamp(file.stat().st_mtime, UTC).strftime("%Y-%m-%d %H:%M UTC")
            if file.exists()
            else "missing"
        )
        table.add_row(f"{BASE_URL}{path}", file.name, why, saved)
    console.print(table)
    if eid is None:
        console.print("Set FPL_ENTRY_ID (or pass --entry-id) to list your team's pages.")
    if gw is None:
        console.print("Save bootstrap-static first, then run this again for your picks page.")
    mode = source_mode()
    console.print(
        f"FPL_SOURCE={mode}"
        + ("" if mode == "manual" else " (set FPL_SOURCE=manual so the agent reads these files)")
    )


@app.command()
def deadline() -> None:
    """Show the next deadline in your configured timezone."""

    async def run() -> None:
        settings = Settings.from_env()
        async with FPLClient(cache_ttl=settings.cache_ttl) as client:
            bootstrap = await get_bootstrap(client)
            event = bootstrap.next_event or bootstrap.current_event
            if event is None:
                console.print("[yellow]No upcoming gameweek — season over?[/yellow]")
                return
            console.print(format_deadline(event, settings.timezone))

    asyncio.run(run())


@app.command()
def squad(entry_id: int | None = typer.Option(None, "--entry-id")) -> None:
    """Print your current squad, including bench order."""

    async def run() -> None:
        settings = Settings.from_env()
        resolved = _resolve_entry(settings, entry_id)
        async with FPLClient(cache_ttl=settings.cache_ttl) as client:
            bootstrap = await get_bootstrap(client)
            entry = await get_entry(client, resolved)
            event = bootstrap.current_event or bootstrap.last_settled_event
            if event is None:
                console.print("[yellow]No gameweek has started yet.[/yellow]")
                return

            picks = await get_picks(client, resolved, event.id)
            elements = bootstrap.element_by_id()
            teams = bootstrap.team_by_id()

            table = Table(title=f"{entry.name} — GW{event.id}", header_style="bold")
            for column in ("Slot", "Pos", "Player", "Club", "£", "Role"):
                table.add_column(column)

            for pick in sorted(picks, key=lambda p: p.position):
                element = elements[pick.element]
                role = "C" if pick.is_captain else "VC" if pick.is_vice_captain else ""
                if not pick.is_starter:
                    order = pick.bench_order
                    role = "GK" if order is None else f"SUB {order}"
                table.add_row(
                    str(pick.position),
                    element.position.value,
                    element.web_name,
                    teams[element.team].short_name,
                    f"{element.price:.1f}",
                    role,
                )
            console.print(table)
            console.print(f"Bank £{entry.bank:.1f}m · Squad value £{entry.squad_value:.1f}m")

    asyncio.run(run())


@app.command()
def plan(
    entry_id: int | None = typer.Option(None, "--entry-id"),
    horizon: int | None = typer.Option(None, "--horizon", "-h"),
    max_transfers: int = typer.Option(2, "--max-transfers"),
    snapshot: str | None = typer.Option(
        None,
        "--snapshot",
        help="A squad snapshot JSON (default: $FPL_SQUAD_SNAPSHOT or <config>/squad.json).",
    ),
    robust: int = typer.Option(
        0,
        "--robust",
        min=0,
        help="Re-solve N times with noisy projections and report how often the moves recur.",
    ),
    news: str | None = typer.Option(
        None,
        "--news",
        help="A JSON file of verified team-news records (see models/team_news.py).",
    ),
    team_noise: float = typer.Option(
        0.0, "--team-noise", min=0.0, help="With --robust: extra noise shared by each club."
    ),
    rotation: float = typer.Option(
        0.0,
        "--rotation",
        min=0.0,
        max=1.0,
        help="With --robust: chance a club rotates in a given week.",
    ),
    price_change: float = typer.Option(
        0.0,
        "--price-change",
        min=0.0,
        max=1.0,
        help="With --robust: share of prices that move 0.1 before the deadline.",
    ),
    chips: bool = typer.Option(
        False,
        "--chips",
        help="Also plan with the chips you have left and compare against playing none.",
    ),
) -> None:
    """Recommend transfers, starting XI, captain and bench order."""

    async def run() -> None:
        settings = Settings.from_env()
        resolved = _resolve_entry(settings, entry_id)

        # Advisory: cached or, after a failed fetch, up-to-a-day-old data is
        # acceptable here, and labelled below.
        async with FPLClient(cache_ttl=settings.cache_ttl, max_stale_age=STALE_LIMIT) as client:
            try:
                result = await run_plan(
                    client,
                    resolved,
                    horizon=horizon or settings.horizon,
                    max_transfers=max_transfers,
                    decay=settings.decay,
                    snapshot=Path(snapshot) if snapshot else None,
                    news=Path(news) if news else None,
                    chips=chips,
                )
            except SquadStateError as exc:
                console.print(f"[bold red]Cannot establish your squad:[/bold red] {exc}")
                raise typer.Exit(1) from None
            except NewsFileError as exc:
                console.print(f"[bold red]Team news file:[/bold red] {exc}")
                raise typer.Exit(1) from None
        if result is None:
            console.print("[yellow]No upcoming gameweek to plan for.[/yellow]")
            return

        if result.event.seconds_until_deadline() <= 0:
            console.print(
                "[bold red]The deadline has already passed.[/bold red] "
                "Your team is locked for this gameweek."
            )
        if result.fresh_build:
            console.print(
                "[yellow]No gameweek has locked yet — building a squad from scratch.[/yellow]"
            )
        if result.confidence < 1.0:
            console.print(
                f"[yellow]Only {result.settled} settled gameweek(s) of data — projections are "
                f"blended {1 - result.confidence:.0%} toward FPL's own ep_next. Treat transfer "
                f"suggestions as directional until a few gameweeks have been played."
                f"[/yellow]"
            )

        names = {e.id: e.web_name for e in result.bootstrap.elements}
        style = "bold red" if result.stale else "dim"
        console.print(f"[{style}]{result.freshness}[/{style}]")
        if result.state is not None:
            for line in result.state.describe(names, settings.timezone):
                console.print(f"[dim]{line}[/dim]")
            if not result.state.exact_prices:
                console.print(
                    "[yellow]Affordability is an estimate: some selling prices are not known. "
                    "Check them on the transfer screen or add a squad snapshot.[/yellow]"
                )
        for line in result.news.describe(names):
            console.print(f"[yellow]{line}[/yellow]")
        for pid, ev in sorted(result.news.accepted):
            projection = result.projections.get((pid, ev))
            if projection is not None:
                console.print(
                    f"[dim]  {names.get(pid, pid)} GW{ev}: {projection.xp:.1f} xP, "
                    f"{projection.reason}[/dim]"
                )
        console.print(
            f"[dim]Not buying {len(result.not_bought)} flagged player(s) (policy); "
            "owned flagged players are projected to recover gradually after the coming week "
            "unless a news record gives their gameweeks.[/dim]"
        )
        console.print(
            f"[dim]Solver: {result.plan.status}, {result.plan.quality} · "
            f"objective {result.plan.objective} · {result.free_transfers} free transfer(s) · "
            f"{fmt_money(result.bank_tenths)} in the bank[/dim]"
        )
        if result.versus_hold is not None:
            style = "yellow" if result.versus_hold.marginal else "bold"
            for line in result.versus_hold.describe(names):
                console.print(f"[{style}]{line}[/{style}]")
        if result.plan.first.lineup is not None:
            console.print(
                f"[dim]Lineup risk GW{result.plan.first.event}: "
                f"{result.plan.first.lineup.describe()}[/dim]"
            )
        if result.chips is not None:
            for line in result.chips.describe():
                console.print(f"[bold]{line}[/bold]")
        render_plan(
            result.plan,
            result.bootstrap.element_by_id(),
            teams=result.bootstrap.team_by_id(),
            event=result.event,
            tz=settings.timezone,
            console=console,
        )
        if robust and result.spec is not None:
            console.print(f"[dim]Re-solving {robust} times with noisy projections…[/dim]")
            check = robustness(
                result.spec,
                samples=robust,
                scenarios=Scenarios(team_noise, rotation, price_change),
                p_start={k: v.p_start for k, v in result.projections.items()},
            )
            for line in check.describe(result.plan, names):
                console.print(line)

    asyncio.run(run())


predictions_app = typer.Typer(help="Dated predictions and how they scored.")
app.add_typer(predictions_app, name="predictions")


@predictions_app.command("capture")
def predictions_capture(entry_id: int | None = typer.Option(None, "--entry-id")) -> None:
    """Record the coming gameweek's projections, dated (the deadline job does this too)."""

    async def run() -> None:
        settings = Settings.from_env()
        resolved = _resolve_entry(settings, entry_id)
        async with FPLClient(cache_ttl=0, stale_ok=False) as client:
            result = await run_plan(
                client, resolved, horizon=1, max_transfers=0, decay=settings.decay
            )
        if result is None:
            console.print("[yellow]No upcoming gameweek.[/yellow]")
            return
        rows = predictions.capture_rows(result.projections, result.event.id, datetime.now(UTC))
        predictions.append(common.STATE_DIR / "predictions.jsonl", rows)
        console.print(f"Captured {len(rows)} projections for GW{result.event.id}.")

    asyncio.run(run())


@predictions_app.command("evaluate")
def predictions_evaluate(event: int = typer.Option(..., "--event", "-e")) -> None:
    """Score the last pre-deadline capture for a settled gameweek."""

    async def run() -> None:
        async with FPLClient(cache_ttl=0, stale_ok=False) as client:
            bootstrap = await get_bootstrap(client)
            target = next((e for e in bootstrap.events if e.id == event), None)
            if target is None or not target.is_settled:
                console.print(f"[yellow]GW{event} is not settled yet.[/yellow]")
                return
            live = await client.get_json(f"/event/{event}/live/")
        outcomes = {int(row["id"]): row["stats"] for row in live.get("elements", [])}
        captured = predictions.latest_before(
            common.STATE_DIR / "predictions.jsonl", event, target.deadline_time
        )
        result = predictions.evaluate(event, captured, outcomes)
        if result is None:
            console.print(f"[yellow]No captures for GW{event} made before its deadline.[/yellow]")
            return
        for line in result.describe():
            console.print(line)

    asyncio.run(run())


@app.command()
def now() -> None:
    """Print the current time in UTC and your configured timezone.

    Trivial, and here on purpose: never infer the time from a rendered clock.
    """
    settings = Settings.from_env()
    utc = datetime.now(UTC)
    console.print(f"UTC   {utc:%Y-%m-%d %H:%M:%S}")
    local = utc.astimezone(settings.timezone)
    console.print(f"Local {local:%Y-%m-%d %H:%M:%S} {settings.timezone.key}")


@app.command()
def backtest(
    start: int = typer.Option(1, "--start", help="First gameweek to replay"),
    end: int | None = typer.Option(None, "--end", help="Last gameweek (default: last settled)"),
    horizon: int = typer.Option(1, "--horizon", help="Planning horizon inside the replay"),
    max_transfers: int = typer.Option(2, "--max-transfers"),
    limit: int | None = typer.Option(
        None, "--limit", help="Only consider the N most-owned players (faster)"
    ),
) -> None:
    """Walk forward through past gameweeks and score the optimiser against baselines.

    Player statistics and prices are rebuilt from per-fixture history before each
    gameweek. Club, ownership, team strengths and fixture rounds are today's
    values, so this is an approximate reconstruction, not a lookahead-free test;
    the report says which inputs are approximate.
    """

    async def run() -> None:
        settings = Settings.from_env()
        async with FPLClient(cache_ttl=settings.cache_ttl) as client:
            bootstrap = await get_bootstrap(client)
            fixtures = await get_fixtures(client)

            settled = [e for e in bootstrap.events if e.is_settled]
            if not settled:
                console.print(
                    "[yellow]No settled gameweeks yet — there is nothing to back-test.[/yellow]\n"
                    "[dim]A backtest needs completed gameweeks with final points. Come back "
                    "once a few have been played.[/dim]"
                )
                raise typer.Exit(code=0)

            last = end or max(e.id for e in settled)
            events = [e.id for e in settled if start <= e.id <= last]
            if not events:
                console.print(f"[yellow]No settled gameweeks in range {start}-{last}.[/yellow]")
                raise typer.Exit(code=0)

            pool = bootstrap.elements
            if limit:
                pool = sorted(pool, key=lambda e: e.ownership, reverse=True)[:limit]

            console.print(
                f"[dim]Fetching per-gameweek history for {len(pool)} players "
                f"(cached for 24h)…[/dim]"
            )
            store = await fetch_history(client, pool)
            if limit:
                store.provenance = store.provenance.with_note(
                    f"the pool is the {limit} most-owned players today, for every strategy"
                )

        teams = bootstrap.team_by_id()
        elements = {e.id: e for e in pool}

        strategies: list[Strategy] = [
            OptimiserStrategy(horizon=horizon, max_transfers=max_transfers),
            HoldStrategy(),
            TemplateStrategy(),
        ]

        reports = []
        for strategy in strategies:
            console.print(f"[dim]Replaying {strategy.name}…[/dim]")
            result = replay(store, strategy, events=events, fixtures=fixtures, teams=teams)
            reports.append(compare(result, store, elements))

        averages = {e.id: e.average_entry_score for e in settled if e.id in events}
        render_report(reports, average_scores=averages, console=console)

    asyncio.run(run())


@app.command()
def evaluate(
    start: int = typer.Option(2, "--start", help="First origin gameweek"),
    end: int | None = typer.Option(None, "--end", help="Last gameweek (default: last settled)"),
    horizon: int = typer.Option(3, "--horizon", help="Gameweeks ahead to score"),
    limit: int | None = typer.Option(
        None, "--limit", help="Only the N most-owned players (faster)"
    ),
    tune: bool = typer.Option(
        False, "--tune", help="Also pick the xG weight on earlier weeks only, and score it."
    ),
) -> None:
    """Score the projections out of sample against simple baselines.

    Rolling origins: each gameweek is projected from the data before it and
    scored once played, by position and horizon, with calibration and the
    optimiser's realised transfer value. Same data and caveats as backtest.
    """
    from fpl_agent.backtest.evaluation import (
        by_position_and_horizon,
        calibration,
        rolling_forecasts,
        select_xg_weight,
        transfer_value,
    )

    async def run() -> None:
        settings = Settings.from_env()
        async with FPLClient(cache_ttl=settings.cache_ttl) as client:
            bootstrap = await get_bootstrap(client)
            fixtures = await get_fixtures(client)
            settled = [e.id for e in bootstrap.events if e.is_settled]
            if len(settled) < 2:
                console.print("[yellow]Need at least two settled gameweeks.[/yellow]")
                raise typer.Exit(code=0)
            last = end or max(settled)
            pool = bootstrap.elements
            if limit:
                pool = sorted(pool, key=lambda e: e.ownership, reverse=True)[:limit]
            store = await fetch_history(client, pool)
        teams = bootstrap.team_by_id()
        origins = [e for e in settled if start <= e <= last]
        done = [e for e in settled if e <= last]
        forecasts = rolling_forecasts(
            store, fixtures, teams, origins=origins, horizon=horizon, settled=done
        )
        table = Table(title="Out-of-sample projections vs baselines", header_style="bold")
        for column in (
            "Pos",
            "H",
            "N",
            "xP MAE",
            "Avg MAE",
            "Last MAE",
            "Bias",
            "Min MAE",
            "Base min",
            "Start Brier",
            "Base Brier",
        ):
            table.add_column(column, justify="right")
        for (position, h), sc in by_position_and_horizon(forecasts).items():
            table.add_row(
                position,
                str(h),
                str(sc.n),
                f"{sc.points_mae:.2f}",
                f"{sc.average_mae:.2f}",
                f"{sc.last_mae:.2f}",
                f"{sc.points_bias:+.2f}",
                f"{sc.minutes_mae:.1f}",
                f"{sc.baseline_minutes_mae:.1f}",
                f"{sc.start_brier:.3f}",
                f"{sc.baseline_start_brier:.3f}",
                style="bold" if position == "ALL" else "",
            )
        console.print(table)
        console.print("Start calibration (predicted -> happened):")
        for low, high, predicted, observed, n in calibration(forecasts):
            console.print(
                f"  {low:.1f}-{min(high, 1.0):.1f}: {predicted:.0%} -> {observed:.0%} ({n})"
            )
        events = [e for e in settled if start <= e <= last]
        result = replay(
            store,
            OptimiserStrategy(horizon=horizon),
            events=events,
            fixtures=fixtures,
            teams=teams,
        )
        for tv in transfer_value(result, store, horizons=(1, horizon), settled=done):
            console.print(
                f"Transfers {tv.position} over {tv.horizon} GW: {tv.mean_gain:+.2f} pts each "
                f"({tv.transfers})"
            )
        if tune:
            selection = select_xg_weight(store, fixtures, teams, origins=origins, settled=done)
            for line in selection.describe():
                console.print(line)
        console.print(f"[yellow]{store.provenance.describe()}[/yellow]")

    asyncio.run(run())


if __name__ == "__main__":
    app()

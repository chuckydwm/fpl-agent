"""Recovery after the coming gameweek: gradual by default, explicit with news."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from fpl_agent.api.models import Element, Fixture, Team
from fpl_agent.models.expected_points import project_squad
from fpl_agent.models.fixtures import build_fixture_runs
from fpl_agent.models.minutes import Appearance, MinutesModel, recovery_chance
from fpl_agent.models.team_news import load_records

NOW = datetime(2027, 1, 2, 12, 0, tzinfo=UTC)
STARTER = [Appearance(e, 90, True) for e in range(1, 7)]


def player(**kw: Any) -> Element:
    base: dict[str, Any] = dict(
        id=7, web_name="P", team=1, element_type=3, now_cost=80, minutes=900, status="a"
    )
    base.update(kw)
    return Element(**base)


def news(**kw: Any) -> dict[tuple[int, int], Any]:
    row: dict[str, Any] = {
        "element": 7,
        "events": [11],
        "availability": 0.0,
        "confidence": 1.0,
        "source_url": "https://example.com/x",
        "published_at": (NOW - timedelta(hours=1)).isoformat(),
        "expires_at": (NOW + timedelta(days=9)).isoformat(),
    }
    row.update(kw)
    return dict(load_records([row], as_of=NOW, known_elements=[7]).accepted)


class TestRecoveryChance:
    def test_a_fit_player_has_no_recovery_to_model(self) -> None:
        assert recovery_chance(player(), 1) is None
        assert recovery_chance(player(chance_of_playing_next_round=100), 1) is None

    @pytest.mark.parametrize(("weeks", "chance"), [(1, 0.5), (2, 0.75), (3, 0.875)])
    def test_a_player_ruled_out_now_returns_gradually(self, weeks: int, chance: float) -> None:
        injured = player(status="i", chance_of_playing_next_round=0)
        assert recovery_chance(injured, weeks) == pytest.approx(chance)

    def test_a_doubt_recovers_from_its_published_chance(self) -> None:
        doubt = player(status="d", chance_of_playing_next_round=75)
        assert recovery_chance(doubt, 1) == pytest.approx(0.875)

    def test_suspended_without_a_percentage_counts_as_out_now(self) -> None:
        assert recovery_chance(player(status="s"), 1) == pytest.approx(0.5)


class TestMinutesOverTheHorizon:
    def test_later_weeks_no_longer_assume_a_full_return(self) -> None:
        model = MinutesModel(gameweeks_played=10, recent={7: STARTER})
        injured = player(status="i", chance_of_playing_next_round=0)
        fit = model.probability(player(), next_round=False, weeks_ahead=1)
        now = model.probability(injured)
        one = model.probability(injured, next_round=False, weeks_ahead=1)
        two = model.probability(injured, next_round=False, weeks_ahead=2)
        assert now.p_start == 0.0 < one.p_start < two.p_start < fit.p_start
        assert "assumed" in one.reason and "no gameweek-specific news" in one.reason

    def test_unavailable_stays_out(self) -> None:
        model = MinutesModel(gameweeks_played=10, recent={7: STARTER})
        gone = player(status="u")
        assert model.probability(gone, next_round=False, weeks_ahead=3).p_start == 0.0

    def test_news_for_a_later_week_replaces_the_assumption(self) -> None:
        injured = player(status="i", chance_of_playing_next_round=0)
        model = MinutesModel(
            gameweeks_played=10,
            recent={7: STARTER},
            news=news(events=[11, 12], availability=0.0) | news(events=[13], availability=1.0),
        )
        assert model.probability(injured, next_round=False, event=11, weeks_ahead=1).p_start == 0
        assert model.probability(injured, next_round=False, event=12, weeks_ahead=2).p_start == 0
        back = model.probability(injured, next_round=False, event=13, weeks_ahead=3)
        assert back.p_start > 0.9 and "example.com" in back.reason


def _teams() -> dict[int, Team]:
    return {i: Team(id=i, name=f"C{i}", short_name=f"C{i}") for i in (1, 2, 3)}


def _fixtures() -> list[Fixture]:
    """GW10: club 1 plays once. GW11: club 1 plays twice. GW12: club 1 blanks."""
    kick = datetime(2027, 1, 1, tzinfo=UTC)
    rows = [(10, 1, 2), (11, 1, 2), (11, 3, 1), (12, 2, 3)]
    return [
        Fixture(id=i, event=e, team_h=h, team_a=a, kickoff_time=kick + timedelta(days=i))
        for i, (e, h, a) in enumerate(rows, 1)
    ]


class TestDoublesAndBlanks:
    def project(self, element: Element, model: MinutesModel):
        runs = build_fixture_runs(_fixtures(), _teams(), events=[10, 11, 12])
        return project_squad([element], runs, model, [10, 11, 12])

    def test_recovery_applies_to_both_games_of_a_double(self) -> None:
        injured = player(status="i", chance_of_playing_next_round=0)
        fit = self.project(player(), MinutesModel(gameweeks_played=10, recent={7: STARTER}))
        hurt = self.project(injured, MinutesModel(gameweeks_played=10, recent={7: STARTER}))
        assert hurt[(7, 10)].xp == 0.0
        assert hurt[(7, 11)].fixtures == 2
        assert hurt[(7, 11)].xp == pytest.approx(fit[(7, 11)].xp * 0.5, rel=0.05)

    def test_a_blank_stays_zero_whatever_the_news(self) -> None:
        model = MinutesModel(
            gameweeks_played=10, recent={7: STARTER}, news=news(events=[12], availability=1.0)
        )
        blank = self.project(player(), model)[(7, 12)]
        assert blank.xp == 0.0 and blank.fixtures == 0

    def test_half_a_double_is_expressed_as_half_availability(self) -> None:
        full = self.project(player(), MinutesModel(gameweeks_played=10, recent={7: STARTER}))
        half = self.project(
            player(),
            MinutesModel(
                gameweeks_played=10,
                recent={7: STARTER},
                news=news(events=[11], availability=0.5),
            ),
        )
        assert half[(7, 11)].xp == pytest.approx(full[(7, 11)].xp * 0.5, rel=0.05)
        assert half[(7, 10)].xp == full[(7, 10)].xp

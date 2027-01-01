"""Verified team news: validation, conflicts, point in time, and its effect."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from fpl_agent.api.models import Element
from fpl_agent.backtest.strategies import OptimiserStrategy
from fpl_agent.models.expected_points import project, project_squad
from fpl_agent.models.fixtures import build_fixture_runs
from fpl_agent.models.minutes import Appearance, MinutesModel
from fpl_agent.models.team_news import (
    MIN_CONFIDENCE,
    NewsFileError,
    load_records,
    read_news,
)

NOW = datetime(2027, 1, 2, 12, 0, tzinfo=UTC)


def record(**overrides: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        "element": 7,
        "events": [20],
        "availability": 0.0,
        "confidence": 1.0,
        "source_url": "https://example.com/presser",
        "published_at": (NOW - timedelta(hours=3)).isoformat(),
        "expires_at": (NOW + timedelta(days=5)).isoformat(),
        "note": "hamstring",
    }
    row.update(overrides)
    return row


def book(*rows: dict[str, Any], as_of: datetime = NOW, events: list[int] | None = None):
    return load_records(rows, as_of=as_of, known_elements=range(1, 200), events=events)


def player(**kw: Any) -> Element:
    base: dict[str, Any] = dict(
        id=7, web_name="P", team=1, element_type=3, now_cost=80, minutes=900, status="a"
    )
    base.update(kw)
    return Element(**base)


STARTER = [Appearance(e, 90, True) for e in range(12, 18)]


class TestValidation:
    def test_a_valid_record_is_accepted_for_each_gameweek(self) -> None:
        b = book(record(events=[20, 21]))
        assert set(b.accepted) == {(7, 20), (7, 21)}
        assert not b.rejected and not b.conflicts

    @pytest.mark.parametrize(
        ("change", "reason"),
        [
            ({"source_url": "http://example.com/x"}, "https"),
            ({"source_url": "not a url"}, "https"),
            ({"source_url": "https://[example.com/news"}, "https"),
            ({"published_at": "2027-01-02T09:00:00"}, "time zone"),
            ({"expires_at": (NOW - timedelta(days=9)).isoformat()}, "after published_at"),
            ({"confidence": MIN_CONFIDENCE - 0.01}, "below"),
            ({"confidence": 1.5}, "confidence"),
            ({"availability": 1.2}, "0 to 1"),
            ({"p_start": 0.5}, "exactly one"),
            ({"events": []}, "non-empty"),
            ({"events": [20, 20]}, "distinct"),
            ({"events": [40]}, "between 1 and 38"),
            ({"element": "7"}, "player id"),
            ({"element": 999}, "unknown player"),
        ],
    )
    def test_invalid_records_are_refused_with_a_reason(
        self, change: dict[str, Any], reason: str
    ) -> None:
        b = book(record(**change))
        assert not b.accepted
        assert len(b.rejected) == 1 and reason in b.rejected[0].reason

    def test_free_text_alone_never_becomes_a_probability(self) -> None:
        """A scraped snippet with no structure is refused, not scored."""
        b = book({"element": 7, "note": "Pep: he's a doubt for the weekend"})
        assert not b.accepted and b.rejected

    def test_a_stale_record_is_refused(self) -> None:
        stale = record(
            published_at=(NOW - timedelta(days=8)).isoformat(),
            expires_at=(NOW - timedelta(days=1)).isoformat(),
        )
        b = book(stale)
        assert not b.accepted and "stale" in b.rejected[0].reason

    def test_a_record_from_the_future_is_invisible_not_refused(self) -> None:
        later = record(published_at=(NOW + timedelta(hours=1)).isoformat())
        b = book(later)
        assert not b.accepted and not b.rejected and b.not_yet_published == 1

    def test_records_for_other_gameweeks_are_ignored(self) -> None:
        assert not book(record(events=[25]), events=[20, 21]).accepted

    def test_as_of_must_carry_a_time_zone(self) -> None:
        with pytest.raises(ValueError):
            load_records([], as_of=datetime(2027, 1, 1), known_elements=[])


class TestConflicts:
    def test_the_newer_record_wins_and_the_conflict_is_reported(self) -> None:
        old = record(availability=1.0, published_at=(NOW - timedelta(hours=9)).isoformat())
        new = record(availability=0.0, source_url="https://club.example/news")
        b = book(new, old)
        assert b.accepted[(7, 20)].availability == 0.0
        assert len(b.conflicts) == 1
        assert "club.example" in b.conflicts[0].describe({7: "P"})

    def test_a_tie_keeps_the_cautious_reading(self) -> None:
        b = book(record(availability=1.0), record(availability=0.25))
        assert b.accepted[(7, 20)].availability == 0.25 and b.conflicts

    def test_close_agreement_is_not_a_conflict(self) -> None:
        old = record(availability=0.8, published_at=(NOW - timedelta(hours=9)).isoformat())
        assert not book(old, record(availability=0.75)).conflicts

    def test_describe_names_accepted_refused_and_conflicts(self) -> None:
        b = book(record(), record(element=999))
        lines = b.describe({7: "Saka"})
        assert any("Saka" in line for line in lines)
        assert any("refused" in line for line in lines)


class TestReadNews:
    def test_missing_path_means_no_records(self) -> None:
        assert read_news(None) == []

    def test_accepts_a_list_or_a_records_object(self, tmp_path) -> None:
        path = tmp_path / "news.json"
        path.write_text(json.dumps({"records": [record()]}))
        assert read_news(path)[0]["element"] == 7

    def test_a_broken_file_is_an_error_not_silence(self, tmp_path) -> None:
        path = tmp_path / "news.json"
        path.write_text("{not json")
        with pytest.raises(NewsFileError):
            read_news(path)


class TestEffectOnMinutes:
    def model(self, *rows: dict[str, Any]) -> MinutesModel:
        return MinutesModel(
            gameweeks_played=10, recent={7: STARTER}, news=dict(book(*rows).accepted)
        )

    def test_without_records_the_statistical_model_is_unchanged(self) -> None:
        plain = MinutesModel(gameweeks_played=10, recent={7: STARTER})
        same = self.model()
        assert plain.probability(player(), event=20) == same.probability(player(), event=20)

    def test_a_record_applies_only_to_its_gameweek(self) -> None:
        m = self.model(record(availability=0.0))
        assert m.probability(player(), event=20).p_start == 0.0
        assert m.probability(player(), event=21).p_start > 0.8
        assert m.probability(player()).p_start > 0.8  # no event named: no news

    def test_confidence_moves_the_projection_part_of_the_way(self) -> None:
        full = self.model(record(availability=0.0)).probability(player(), event=20)
        half = self.model(record(availability=0.0, confidence=0.5)).probability(player(), event=20)
        base = self.model().probability(player(), event=20)
        assert full.p_start == 0.0
        assert half.p_start == pytest.approx(base.p_start / 2, abs=1e-9)

    def test_verified_fitness_replaces_the_injury_flag(self) -> None:
        injured = player(status="i", chance_of_playing_next_round=0)
        m = self.model(record(availability=1.0))
        assert m.probability(injured, event=20).p_start > 0.8

    def test_a_start_record_sets_the_start_chance(self) -> None:
        row = record(p_start=0.3)
        del row["availability"]
        prob = self.model(row).probability(player(), event=20)
        assert prob.p_start == pytest.approx(0.3)
        assert prob.p_appear >= prob.p_start and prob.p_60 <= prob.p_appear

    def test_the_reason_names_the_source_and_the_change(self) -> None:
        reason = self.model(record()).probability(player(), event=20).reason
        assert "example.com" in reason and "hamstring" in reason and "->" in reason

    def test_projection_uses_the_record_for_its_gameweek_only(
        self, elements: list[Element], fixtures, teams
    ) -> None:
        target = elements[20]
        rows = [record(element=target.id, events=[1])]
        runs = build_fixture_runs(fixtures, teams, events=[1, 2])
        with_news = MinutesModel(gameweeks_played=3, news=dict(book(*rows).accepted))
        without = MinutesModel(gameweeks_played=3)
        a = project_squad(elements, runs, with_news, [1, 2])
        b = project_squad(elements, runs, without, [1, 2])
        assert a[(target.id, 1)].xp == 0.0 < b[(target.id, 1)].xp
        assert a[(target.id, 2)].xp == b[(target.id, 2)].xp

    def test_news_also_moves_the_market_blend(
        self, elements: list[Element], fixtures, teams
    ) -> None:
        # Before GW1 the projection is all FPL's figure (weight 0); a record
        # that the player is out must still bring it down.
        target = elements[20]
        runs = build_fixture_runs(fixtures, teams, events=[1])[(target.team, 1)]
        rows = [record(element=target.id, events=[1], confidence=0.9)]
        kwargs: dict[str, Any] = dict(event=1, market=5.0, weight=0.0)
        out = project(target, runs, MinutesModel(0, news=dict(book(*rows).accepted)), **kwargs)
        plain = project(target, runs, MinutesModel(0), **kwargs)
        assert plain.xp == pytest.approx(5.0)
        assert out.xp == pytest.approx(0.5)


class TestBacktestPointInTime:
    def test_a_replay_only_sees_news_published_before_the_deadline(
        self, elements: list[Element], fixtures, teams
    ) -> None:
        runs = build_fixture_runs(fixtures, teams, events=[1])
        deadline = datetime(2026, 8, 29, 10, 0, tzinfo=UTC)
        best = OptimiserStrategy().decide(
            event=1,
            pool=elements,
            runs=runs,
            current_squad=set(),
            bank_tenths=1000,
            selling_prices={},
            free_transfers=0,
            gameweeks_played=3,
        )
        target = best.captain
        rule_out = {
            "element": target,
            "events": [1],
            "availability": 0.0,
            "confidence": 1.0,
            "source_url": "https://example.com/x",
            "expires_at": (deadline + timedelta(days=3)).isoformat(),
        }

        def decide(published: datetime):
            strategy = OptimiserStrategy(
                news=[{**rule_out, "published_at": published.isoformat()}],
                deadlines={1: deadline},
            )
            return strategy.decide(
                event=1,
                pool=elements,
                runs=runs,
                current_squad=set(),
                bank_tenths=1000,
                selling_prices={},
                free_transfers=0,
                gameweeks_played=3,
            )

        assert target not in decide(deadline - timedelta(hours=2)).starting_xi
        assert decide(deadline + timedelta(hours=2)).captain == target

"""Verified team news: structured, opt-in overrides for the minutes model.

News text is never scored. A message in a Telegram channel or a press
conference quote stays a snippet in the brief until a person turns it into a
**record** with a source, a time, an expiry, the gameweeks it covers and how
sure they are. Only records go near the projections, and only after
:func:`load_records` has checked every field.

A record says one of two things about a player for the gameweeks it lists:

* ``availability``: the chance he is fit and selected at all (a 75% knock,
  a suspension = 0). His usual role still applies, so this scales the
  statistical outlook the way FPL's own flag does, and replaces that flag.
* ``p_start``: the chance he starts (a manager naming the team, a confirmed
  rotation). This replaces the start chance outright.

``confidence`` (0 to 1) says how much the record should move the projection:
1 replaces the model's number, 0.5 goes halfway from the model to the record.
A record below :data:`MIN_CONFIDENCE` is refused rather than half-trusted.

Point in time: every check runs against ``as_of``. A record published after
``as_of`` does not exist yet (a backtest cannot see it); one that expired
before it is stale and refused. Nothing here reads the network.

File format (a JSON list, or ``{"records": [...]}``)::

    [{"element": 427, "events": [20, 21], "availability": 0.0,
      "confidence": 0.9, "source_url": "https://...", "published_at":
      "2027-01-02T09:30:00+00:00", "expires_at": "2027-01-09T18:30:00+00:00",
      "note": "hamstring, out two games"}]
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

#: Records less sure than this are refused, not blended in.
MIN_CONFIDENCE = 0.3
#: Two records for the same player and gameweek that differ by more than this
#: (in probability) are a conflict and reported as one.
CONFLICT_GAP = 0.25


class NewsFileError(ValueError):
    """The news file cannot be read at all (not JSON, or not a list of records)."""


@dataclass(frozen=True, slots=True)
class NewsRecord:
    element: int
    events: tuple[int, ...]
    source_url: str
    published_at: datetime
    expires_at: datetime
    confidence: float
    availability: float | None = None
    p_start: float | None = None
    note: str = ""

    @property
    def kind(self) -> str:
        return "p_start" if self.p_start is not None else "availability"

    @property
    def value(self) -> float:
        return self.p_start if self.p_start is not None else float(self.availability or 0.0)

    @property
    def source(self) -> str:
        """Short label for a reason line: host and publication date."""
        host = urlparse(self.source_url).hostname or self.source_url
        return f"{host}, {self.published_at:%d %b %H:%M}"


@dataclass(frozen=True, slots=True)
class Rejected:
    index: int
    element: int | None
    reason: str


@dataclass(frozen=True, slots=True)
class Conflict:
    element: int
    event: int
    kept: NewsRecord
    dropped: NewsRecord

    def describe(self, names: Mapping[int, str]) -> str:
        who = names.get(self.element, str(self.element))
        return (
            f"{who} GW{self.event}: {self.kept.source} says {self.kept.kind} "
            f"{self.kept.value:.0%}, {self.dropped.source} says {self.dropped.kind} "
            f"{self.dropped.value:.0%}; using the newer one"
        )


@dataclass(frozen=True, slots=True)
class NewsBook:
    """The records that passed, per (player, gameweek), and what did not."""

    as_of: datetime | None = None
    accepted: dict[tuple[int, int], NewsRecord] = field(default_factory=dict)
    rejected: tuple[Rejected, ...] = ()
    conflicts: tuple[Conflict, ...] = ()
    #: Records published after ``as_of``: not rejected, just not known yet.
    not_yet_published: int = 0

    def __bool__(self) -> bool:
        return bool(self.accepted or self.rejected or self.conflicts)

    def describe(self, names: Mapping[int, str]) -> list[str]:
        lines: list[str] = []
        players = sorted({pid for pid, _ in self.accepted})
        if players:
            lines.append(
                f"Verified team news: {len(self.accepted)} player-gameweek override(s) for "
                + ", ".join(names.get(p, str(p)) for p in players)
                + "."
            )
        lines.extend(f"News conflict: {c.describe(names)}." for c in self.conflicts)
        for r in self.rejected:
            who = names.get(r.element, str(r.element)) if r.element is not None else "?"
            lines.append(f"News record {r.index} ({who}) refused: {r.reason}.")
        return lines


def read_news(path: Path | None) -> list[dict[str, Any]]:
    """Raw records from a news file; ``[]`` when no file is given."""
    if path is None:
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise NewsFileError(f"cannot read team news file {path}: {exc}") from exc
    if isinstance(data, dict):
        data = data.get("records")
    if not isinstance(data, list):
        raise NewsFileError(f"{path}: expected a list of records or {{'records': [...]}}")
    return [row if isinstance(row, dict) else {"_invalid": row} for row in data]


def load_records(
    raw: Iterable[Mapping[str, Any]],
    *,
    as_of: datetime,
    known_elements: Iterable[int],
    events: Iterable[int] | None = None,
) -> NewsBook:
    """Validate raw records at ``as_of``. Pure.

    ``events`` limits the book to the gameweeks being planned; a record about
    other gameweeks is ignored, not refused. Conflicts keep the most recently
    published record (the lower value on a tie: the cautious reading)."""
    if as_of.tzinfo is None:
        raise ValueError("as_of must be timezone-aware")
    known = set(known_elements)
    wanted = set(events) if events is not None else None
    rejected: list[Rejected] = []
    valid: list[NewsRecord] = []
    future = 0
    for index, row in enumerate(raw):
        record, problem = _parse(row)
        element = _int_or_none(row.get("element"))
        if record is None:
            rejected.append(Rejected(index, element, problem))
            continue
        if record.element not in known:
            rejected.append(Rejected(index, record.element, "unknown player id"))
            continue
        if record.published_at > as_of:
            future += 1
            continue
        if record.expires_at <= as_of:
            rejected.append(
                Rejected(index, record.element, f"stale: expired {record.expires_at:%d %b %H:%M}")
            )
            continue
        valid.append(record)

    accepted: dict[tuple[int, int], NewsRecord] = {}
    conflicts: list[Conflict] = []
    for record in sorted(valid, key=lambda r: (r.published_at, -r.value)):
        for event in record.events:
            if wanted is not None and event not in wanted:
                continue
            key = (record.element, event)
            previous = accepted.get(key)
            accepted[key] = record
            if previous is not None and _disagree(previous, record):
                conflicts.append(Conflict(record.element, event, record, previous))
    return NewsBook(
        as_of=as_of,
        accepted=accepted,
        rejected=tuple(rejected),
        conflicts=tuple(conflicts),
        not_yet_published=future,
    )


def _disagree(a: NewsRecord, b: NewsRecord) -> bool:
    return a.kind != b.kind or abs(a.value - b.value) > CONFLICT_GAP


def _parse(row: Mapping[str, Any]) -> tuple[NewsRecord | None, str]:
    """A record, or ``None`` and the first problem found."""
    if "_invalid" in row:
        return None, "not an object"
    element = _int_or_none(row.get("element"))
    if element is None:
        return None, "element must be a player id"

    events_raw = row.get("events")
    if not isinstance(events_raw, list) or not events_raw:
        return None, "events must be a non-empty list of gameweeks"
    events = tuple(sorted({e for e in (_int_or_none(v) for v in events_raw) if e is not None}))
    if len(events) != len(events_raw) or any(not 1 <= e <= 38 for e in events):
        return None, "events must be distinct gameweeks between 1 and 38"

    url = row.get("source_url")
    try:
        parsed = urlparse(url) if isinstance(url, str) else None
        host = parsed.hostname if parsed is not None else None
    except ValueError:  # e.g. an unbalanced "[" in the host
        parsed, host = None, None
    if parsed is None or parsed.scheme != "https" or not host:
        return None, "source_url must be an https link"

    published = _time(row.get("published_at"))
    expires = _time(row.get("expires_at"))
    if published is None or expires is None:
        return None, "published_at and expires_at must be ISO times with a time zone"
    if expires <= published:
        return None, "expires_at must be after published_at"

    confidence = _probability(row.get("confidence"))
    if confidence is None:
        return None, "confidence must be a number from 0 to 1"
    if confidence < MIN_CONFIDENCE:
        return None, f"confidence {confidence:.2f} is below {MIN_CONFIDENCE}"

    has_avail, has_start = "availability" in row, "p_start" in row
    if has_avail == has_start:
        return None, "give exactly one of availability or p_start"
    value = _probability(row.get("availability" if has_avail else "p_start"))
    if value is None:
        return None, "availability / p_start must be a number from 0 to 1"

    note = row.get("note", "")
    return (
        NewsRecord(
            element=element,
            events=events,
            source_url=str(url),
            published_at=published,
            expires_at=expires,
            confidence=confidence,
            availability=value if has_avail else None,
            p_start=value if has_start else None,
            note=str(note)[:200] if note else "",
        ),
        "",
    )


def _int_or_none(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def _probability(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    number = float(value)
    return number if 0.0 <= number <= 1.0 else None


def _time(value: Any) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    return parsed if parsed.tzinfo is not None else None


__all__ = [
    "CONFLICT_GAP",
    "MIN_CONFIDENCE",
    "Conflict",
    "NewsBook",
    "NewsFileError",
    "NewsRecord",
    "Rejected",
    "load_records",
    "read_news",
]

"""Structured machine-readable fact schemas for TraffiQ Knowledge Representation."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class Fact:
    """Generic derived or asserted symbolic fact in working memory."""
    predicate: str
    args: dict[str, Any] = field(default_factory=dict)
    source: str = "system"

    def to_dict(self) -> dict[str, Any]:
        return {"predicate": self.predicate, "args": self.args, "source": self.source}


@dataclass(frozen=True)
class TrafficPredictionFact:
    city: str
    area: str
    datetime_str: str
    condition: str  # LOW | NEUTRAL | HIGH | UNAVAILABLE
    predicted_value: float | None
    unit: str
    model_name: str
    model_version: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ActiveIncidentFact:
    incident_id: int
    affected_location: str
    affected_road: str | None
    category: str
    severity: str
    valid_from: str
    valid_until: str | None
    diversion_details: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class HolidayFact:
    date: str
    name: str | None
    region: str
    is_holiday: bool
    is_long_weekend: bool
    long_weekend_length: int = 0
    is_weekend: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class MetroConnectionFact:
    source_station: str
    destination_station: str
    line: str
    line_colour: str
    distance_km: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

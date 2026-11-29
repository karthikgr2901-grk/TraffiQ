"""Explicit Traffic Knowledge Base storing entities, semantic relationships, and working memory facts."""
from __future__ import annotations

from typing import Any

from app.ai.facts import ActiveIncidentFact, Fact, HolidayFact, TrafficPredictionFact


class TrafficKnowledgeBase:
    """Symbolic knowledge representation for urban traffic, calendar, incident, and transit intelligence."""

    ENTITY_TYPES = [
        "City",
        "Area",
        "Road",
        "TrafficCondition",
        "HistoricalTrafficPattern",
        "CongestionHotspot",
        "Holiday",
        "TrafficIncident",
        "RoadClosure",
        "BusStop",
        "BusRoute",
        "MetroStation",
        "MetroLine",
        "Journey",
        "Advisory",
    ]

    RELATIONSHIP_SCHEMA = [
        ("Area", "belongs_to", "City"),
        ("Road", "located_in", "Area"),
        ("TrafficIncident", "affects", "Area"),
        ("TrafficIncident", "affects", "Road"),
        ("Holiday", "applicable_to", "Region"),
        ("MetroStation", "belongs_to", "MetroLine"),
        ("MetroStation", "connects_to", "MetroStation"),
        ("MetroStation", "interchange_with", "MetroStation"),
        ("BusRoute", "serves", "BusStop"),
        ("Journey", "uses", "Road"),
        ("Journey", "uses", "MetroLine"),
        ("TrafficPrediction", "describes", "Area"),
        ("Advisory", "based_on", "TrafficPrediction"),
        ("Advisory", "based_on", "TrafficIncident"),
    ]

    def __init__(self) -> None:
        self.facts: list[Fact] = []
        self.relations: list[tuple[str, str, str]] = []
        self.prediction: TrafficPredictionFact | None = None
        self.incidents: list[ActiveIncidentFact] = []
        self.holiday: HolidayFact | None = None
        self.context: dict[str, Any] = {}

    def assert_fact(self, predicate: str, args: dict[str, Any] | None = None, source: str = "system") -> bool:
        """Add a fact if an identical predicate+args binding does not already exist."""
        new_f = Fact(predicate=predicate, args=args or {}, source=source)
        for existing in self.facts:
            if existing.predicate == new_f.predicate and existing.args == new_f.args:
                return False
        self.facts.append(new_f)
        return True

    def add_relation(self, subj: str, rel: str, obj: str) -> None:
        triple = (subj, rel, obj)
        if triple not in self.relations:
            self.relations.append(triple)

    def has_fact(self, predicate: str) -> bool:
        return any(f.predicate == predicate for f in self.facts)

    def get_facts(self, predicate: str) -> list[Fact]:
        return [f for f in self.facts if f.predicate == predicate]

    def populate_from_query(
        self,
        city_id: str,
        city_name: str,
        area_name: str,
        road_name: str | None,
        prediction: TrafficPredictionFact,
        holiday: HolidayFact,
        incidents: list[ActiveIncidentFact],
        best_departure_window: str | None = None,
        best_window_lower: bool = False,
        metro_available: bool = False,
        bus_available: bool = False,
        alternative_road_available: bool = True,
        holiday_evidence_supported: bool = False,
        transit_disruptions: list[ActiveIncidentFact] | None = None,
    ) -> None:
        """Ground the symbolic knowledge base with verified ML, calendar, incident, and transit facts."""
        self.prediction = prediction
        self.holiday = holiday
        self.incidents = list(incidents)
        self.context = {
            "city_id": city_id,
            "city_name": city_name,
            "area_name": area_name,
            "road_name": road_name,
            "best_departure_window": best_departure_window,
            "best_window_lower": best_window_lower,
            "metro_available": metro_available,
            "bus_available": bus_available,
            "alternative_road_available": alternative_road_available,
            "holiday_evidence_supported": holiday_evidence_supported,
            "transit_disruptions": transit_disruptions or [],
        }

        # Populate semantic relations
        self.add_relation(area_name, "belongs_to", city_name)
        if road_name:
            self.add_relation(road_name, "located_in", area_name)
        self.add_relation(f"Prediction({prediction.condition})", "describes", area_name)

        # Assert base facts
        self.assert_fact(
            "traffic_prediction",
            {
                "city": city_name,
                "area": area_name,
                "datetime": prediction.datetime_str,
                "condition": prediction.condition,
                "predicted_value": prediction.predicted_value,
                "unit": prediction.unit,
            },
            source=f"{prediction.model_name} ({prediction.model_version})",
        )

        if prediction.condition == "UNAVAILABLE":
            self.assert_fact("model_support_unavailable", {"area": area_name}, source="model_registry")

        if holiday.is_holiday:
            self.add_relation(holiday.name or "Holiday", "applicable_to", holiday.region)
            self.assert_fact(
                "verified_holiday",
                {"date": holiday.date, "name": holiday.name, "region": holiday.region},
                source="holiday_calendar",
            )
        if holiday.is_long_weekend:
            self.assert_fact(
                "verified_long_weekend",
                {"date": holiday.date, "length_days": holiday.long_weekend_length},
                source="holiday_calendar",
            )
        if holiday_evidence_supported:
            self.assert_fact("holiday_effect_evidence_available", {"city": city_id}, source="historical_eda")

        for inc in incidents:
            self.add_relation(f"Incident#{inc.incident_id}({inc.category})", "affects", inc.affected_location)
            self.assert_fact("active_incident", inc.to_dict(), source="verified_incidents_db")
            if inc.category == "Road Closure":
                self.assert_fact("verified_road_closure", inc.to_dict(), source="verified_incidents_db")
            elif inc.category == "Road Construction":
                self.assert_fact("verified_road_construction", inc.to_dict(), source="verified_incidents_db")
            elif inc.category == "Traffic Accident":
                self.assert_fact("verified_traffic_accident", inc.to_dict(), source="verified_incidents_db")

        for td in (transit_disruptions or []):
            self.assert_fact("relevant_transit_disruption", td.to_dict(), source="verified_incidents_db")

        if alternative_road_available:
            self.assert_fact("valid_alternative_route_exists", {"city": city_id}, source="road_routing_adapter")
        if metro_available:
            self.assert_fact("valid_metro_journey_exists", {"city": city_id, "area": area_name}, source="bmrcl_graph")
        if bus_available:
            self.assert_fact("valid_bus_journey_exists", {"city": city_id, "area": area_name}, source="bmtc_network")
        if best_window_lower and best_departure_window:
            self.assert_fact(
                "lower_traffic_departure_window",
                {"window": best_departure_window},
                source="hourly_profile_estimator",
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "entity_types": self.ENTITY_TYPES,
            "relationship_schema": [
                {"subject": s, "predicate": p, "object": o} for s, p, o in self.RELATIONSHIP_SCHEMA
            ],
            "active_relations": [
                {"subject": s, "predicate": p, "object": o} for s, p, o in self.relations
            ],
            "facts": [f.to_dict() for f in self.facts],
        }

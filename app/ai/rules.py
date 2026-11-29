"""Declarative traffic reasoning rules (R01-R13) with explicit priority conflict resolution."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from app.ai.knowledge_base import TrafficKnowledgeBase


@dataclass(frozen=True)
class Rule:
    rule_id: str
    name: str
    priority: int  # Lower number = higher priority in conflict resolution
    description: str
    condition: Callable[[TrafficKnowledgeBase], bool]
    action: Callable[[TrafficKnowledgeBase], tuple[str, dict]]


def _pred_cond(kb: TrafficKnowledgeBase) -> str:
    return kb.prediction.condition if kb.prediction else "UNAVAILABLE"


RULES: list[Rule] = [
    Rule(
        rule_id="R12",
        name="Closure Overrides Favourable Prediction",
        priority=1,
        description="IF verified_road_closure exists AND predicted_traffic = LOW THEN prioritise closure warning.",
        condition=lambda kb: kb.has_fact("verified_road_closure") and _pred_cond(kb) == "LOW",
        action=lambda kb: (
            "closure_override_warning",
            {"message": "Verified road closure affects this location despite a LOW baseline forecast; follow diversions."},
        ),
    ),
    Rule(
        rule_id="R04",
        name="Verified Road Closure Restriction Warning",
        priority=1,
        description="IF verified_road_closure exists THEN derive route_restriction_warning.",
        condition=lambda kb: kb.has_fact("verified_road_closure"),
        action=lambda kb: (
            "route_restriction_warning",
            {"count": len(kb.get_facts("verified_road_closure")), "message": "Active verified road closure detected; avoid restricted segment."},
        ),
    ),
    Rule(
        rule_id="R04B",
        name="Construction & Accident Safety Warning",
        priority=2,
        description="IF verified_road_construction OR verified_traffic_accident THEN derive incident_safety_advisory.",
        condition=lambda kb: kb.has_fact("verified_road_construction") or kb.has_fact("verified_traffic_accident"),
        action=lambda kb: (
            "incident_safety_advisory",
            {"message": "Verified construction or traffic accident affects this area; expect lane merges or delays."},
        ),
    ),
    Rule(
        rule_id="R10",
        name="Public Transport Disruption Warning",
        priority=3,
        description="IF relevant_transit_disruption exists THEN derive public_transport_warning.",
        condition=lambda kb: kb.has_fact("relevant_transit_disruption"),
        action=lambda kb: (
            "public_transport_warning",
            {"message": "Active metro or bus service disruption advisory reported in this city."},
        ),
    ),
    Rule(
        rule_id="R01",
        name="High Traffic Warning",
        priority=4,
        description="IF predicted_traffic = HIGH THEN derive high_traffic_warning.",
        condition=lambda kb: _pred_cond(kb) == "HIGH",
        action=lambda kb: (
            "high_traffic_warning",
            {"area": kb.prediction.area if kb.prediction else "", "message": "HIGH traffic congestion intensity predicted."},
        ),
    ),
    Rule(
        rule_id="R02",
        name="Alternative Road Route Recommendation",
        priority=5,
        description="IF (high_traffic_warning OR route_restriction_warning) AND valid_alternative_route_exists THEN derive alternative_route_recommendation.",
        condition=lambda kb: (kb.has_fact("high_traffic_warning") or kb.has_fact("route_restriction_warning"))
        and kb.has_fact("valid_alternative_route_exists"),
        action=lambda kb: (
            "alternative_route_recommendation",
            {"message": "Compare alternative road routes in Journey Planner to reduce exposure."},
        ),
    ),
    Rule(
        rule_id="R03",
        name="Namma Metro Alternative Available",
        priority=5,
        description="IF high_traffic_warning exists AND valid_metro_journey_exists THEN derive metro_alternative_available.",
        condition=lambda kb: kb.has_fact("high_traffic_warning") and kb.has_fact("valid_metro_journey_exists"),
        action=lambda kb: (
            "metro_alternative_available",
            {"message": "Operational Namma Metro stations serve this area; rail travel avoids surface road jams."},
        ),
    ),
    Rule(
        rule_id="R05",
        name="Verified Alternative Bypass Recommendation",
        priority=5,
        description="IF route_restriction_warning exists AND valid_alternative_route_exists THEN recommend checking unaffected alternative.",
        condition=lambda kb: kb.has_fact("route_restriction_warning") and kb.has_fact("valid_alternative_route_exists"),
        action=lambda kb: (
            "verified_alternative_advisory",
            {"message": "Seek an unaffected road or metro route bypassing the verified closure."},
        ),
    ),
    Rule(
        rule_id="R08",
        name="Better Departure Time Recommendation",
        priority=5,
        description="IF lower_traffic_departure_window exists THEN derive better_departure_recommendation.",
        condition=lambda kb: kb.has_fact("lower_traffic_departure_window"),
        action=lambda kb: (
            "better_departure_recommendation",
            {
                "window": kb.context.get("best_departure_window"),
                "message": f"Shifting departure to {kb.context.get('best_departure_window')} shows lower estimated congestion.",
            },
        ),
    ),
    Rule(
        rule_id="R06",
        name="Verified Regional Holiday Context",
        priority=6,
        description="IF verified_holiday exists THEN derive holiday_context.",
        condition=lambda kb: kb.has_fact("verified_holiday"),
        action=lambda kb: (
            "holiday_context",
            {"holiday_name": kb.holiday.name if kb.holiday else "", "message": f"Official holiday: {kb.holiday.name if kb.holiday else ''}."},
        ),
    ),
    Rule(
        rule_id="R07",
        name="Long Weekend Travel Context",
        priority=6,
        description="IF verified_long_weekend exists THEN derive long_weekend_context.",
        condition=lambda kb: kb.has_fact("verified_long_weekend"),
        action=lambda kb: (
            "long_weekend_context",
            {"days": kb.holiday.long_weekend_length if kb.holiday else 3, "message": "Selected date falls within an official long-weekend period."},
        ),
    ),
    Rule(
        rule_id="R13",
        name="Grounded Holiday Evidence Guard",
        priority=6,
        description="IF holiday_context exists THEN attach empirical evidence note without fabricating artificial multipliers.",
        condition=lambda kb: kb.has_fact("holiday_context"),
        action=lambda kb: (
            "supported_calendar_insight",
            {
                "message": (
                    "Historical holiday patterns are incorporated in the Bengaluru model."
                    if kb.has_fact("holiday_effect_evidence_available")
                    else "Historical data for this dataset is insufficient to quantify a festival multiplier; holiday is shown as informational context."
                )
            },
        ),
    ),
    Rule(
        rule_id="R09",
        name="Relatively Favourable Traffic Advisory",
        priority=7,
        description="IF predicted_traffic = LOW AND NOT route_restriction_warning THEN derive relatively_favourable_advisory.",
        condition=lambda kb: _pred_cond(kb) == "LOW" and not kb.has_fact("route_restriction_warning"),
        action=lambda kb: (
            "relatively_favourable_advisory",
            {"message": "Relatively favourable traffic conditions predicted; clear roads are not guaranteed."},
        ),
    ),
    Rule(
        rule_id="R11",
        name="Insufficient Data / Unsupported Forecast Warning",
        priority=7,
        description="IF model_support_unavailable THEN derive insufficient_data_warning.",
        condition=lambda kb: kb.has_fact("model_support_unavailable"),
        action=lambda kb: (
            "insufficient_data_warning",
            {"message": "Validated ML model support is unavailable for the requested city or location."},
        ),
    ),
]

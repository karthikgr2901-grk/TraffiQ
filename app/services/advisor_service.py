"""Explainable AI Traffic Advisor: rule-based decision engine grounded in ML models, analytics, calendar & incidents."""
from __future__ import annotations

import re
from datetime import date, datetime
from typing import Any

from app.db import get_db
from app.services.incident_service import list_incidents
from app.services.prediction_service import get_hourly_profile_and_best_time, predict_for_city_location


def generate_advisory(
    city_id: str,
    area_name: str,
    date_str: str | None = None,
    hour: int = 9,
    road_name: str | None = None,
) -> dict[str, Any]:
    """Evaluate Rules 1..12 over grounded ML forecasts, calendar context, and verified incidents."""
    target_date = date.fromisoformat(str(date_str)[:10]) if date_str else date.today()
    db = get_db()
    city = db.execute("SELECT * FROM cities WHERE id = ?", (city_id,)).fetchone()
    if not city:
        return {
            "title": "Prediction Unavailable — Unknown City",
            "city_id": city_id,
            "location": area_name,
            "category": "UNAVAILABLE",
            "explanation": f"City '{city_id}' is not registered in TraffiQ.",
            "recommended_actions": ["Select a validated supported city."],
            "rules_triggered": ["RULE_11_UNSUPPORTED"],
            "timestamp": datetime.now().isoformat(),
        }

    try:
        pred = predict_for_city_location(
            city_id=city_id,
            area_name=area_name,
            road_name=road_name,
            date_str=target_date.isoformat(),
            hour=hour,
        )
    except Exception as exc:
        return {
            "title": "Prediction Unavailable for Selected Location",
            "city_id": city_id,
            "location": area_name,
            "category": "UNAVAILABLE",
            "explanation": str(exc),
            "recommended_actions": ["Choose one of the validated areas or corridors for this city."],
            "rules_triggered": ["RULE_11_UNSUPPORTED"],
            "timestamp": datetime.now().isoformat(),
        }

    # Evaluate hourly best-time window
    hourly_info = get_hourly_profile_and_best_time(
        city_id=city_id, area_name=area_name, date_str=target_date.isoformat(), road_name=road_name
    )

    cat = pred["category"]
    cal = pred.get("calendar") or {}
    incidents = pred.get("relevant_incidents") or []
    city_incidents = list_incidents(city_id=city_id, status="active")

    rules_triggered: list[str] = []
    warnings: list[str] = []
    actions: list[str] = []

    has_closure = any(i["category"] == "Road Closure" for i in incidents)
    has_construction = any(i["category"] == "Road Construction" for i in incidents)
    has_accident = any(i["category"] == "Traffic Accident" for i in incidents)
    has_transit_disruption = any(
        i["category"] in {"Metro Service Disruption", "Bus Service Disruption"} for i in city_incidents
    )

    # RULE 12: Closure conflicts with favourable prediction -> prioritize closure warning
    if has_closure and cat == "LOW":
        rules_triggered.append("RULE_12_CLOSURE_OVERRIDE")
        warnings.append("Verified road closure affects this area despite a lower historical baseline; plan a detour.")

    if has_closure:
        rules_triggered.append("RULE_5_CLOSURE_WARNING")
        warnings.append("Active Road Closure reported in verified alerts. Check diversion details before departing.")
        actions.append("Compare Alternative Routes in Journey Planner")

    if has_construction:
        rules_triggered.append("RULE_4_CONSTRUCTION_ADVISORY")
        warnings.append("Road construction / roadwork activity is active in this area.")

    if has_accident:
        rules_triggered.append("RULE_6_ACCIDENT_WARNING")
        warnings.append("Verified traffic accident reported near this area; expect lane delays.")

    if has_transit_disruption:
        rules_triggered.append("RULE_8_TRANSIT_DISRUPTION")
        warnings.append("Active public transport disruption advisory in this city; verify metro/bus status.")

    # RULE 1 / 2 / 3
    if cat == "HIGH":
        rules_triggered.append("RULE_1_HIGH_TRAFFIC")
        title = f"Heavy Congestion Expected in {area_name}"
        base_msg = (
            f"The {pred.get('model_name')} model forecasts HIGH traffic for {area_name} "
            f"(score {pred.get('predicted_congestion_level')}%, historical mean {pred.get('historical_summary', {}).get('mean_congestion', 'N/A')}%)."
        )
        actions.append(f"Shift departure to recommended lower-traffic window: {hourly_info['recommended_departure_window']}")
        actions.append("Compare road and alternative routes")
    elif cat == "NEUTRAL":
        rules_triggered.append("RULE_2_NEUTRAL_TRAFFIC")
        title = f"Moderate Traffic Expected in {area_name}"
        base_msg = (
            f"Moderate (NEUTRAL) traffic conditions are predicted for {area_name} "
            f"(score {pred.get('predicted_congestion_level')}%). Allow standard buffer time."
        )
        actions.append(f"Lowest predicted congestion window today: {hourly_info['recommended_departure_window']}")
    else:
        rules_triggered.append("RULE_3_LOW_TRAFFIC")
        title = f"Relatively Favourable Conditions in {area_name}"
        base_msg = (
            f"Predicted traffic intensity is LOW ({pred.get('predicted_congestion_level')}%) with no guarantee of completely clear roads."
        )

    # RULE 10: Better departure time
    if hourly_info.get("lowest_period") and hourly_info["lowest_period"]["hour"] != hour:
        rules_triggered.append("RULE_10_BETTER_DEPARTURE_TIME")

    # RULE 9: Calendar / Holiday / Long weekend context (truthfully bounded to dataset support)
    cal_notes = []
    if cal.get("is_holiday"):
        rules_triggered.append("RULE_9_HOLIDAY_CONTEXT")
        cal_notes.append(f"Official holiday: {cal.get('holiday_name')}.")
    if cal.get("is_long_weekend"):
        rules_triggered.append("RULE_9_LONG_WEEKEND_CONTEXT")
        cal_notes.append(f"Part of a {cal.get('long_weekend_length')}-day official long weekend.")
    elif cal.get("is_possible_extended_weekend"):
        cal_notes.append("Adjacent to a public holiday (possible extended weekend if leave is taken).")

    if city_id != "bengaluru" and (cal.get("is_holiday") or cal.get("is_long_weekend")):
        cal_notes.append(
            f"Note: {city['name']}'s corridor speed model lacks multi-year holiday training rows; calendar context is informational."
        )

    return {
        "title": title,
        "city_id": city_id,
        "city_name": city["name"],
        "location": area_name,
        "road_name": pred.get("road_name"),
        "date": target_date.isoformat(),
        "hour": hour,
        "predicted_category": cat,
        "predicted_congestion_level": pred.get("predicted_congestion_level"),
        "hourly_junction_jam_share_pct": pred.get("hourly_junction_jam_share_pct"),
        "historical_evidence": pred.get("historical_summary", {}),
        "relevant_incidents": incidents,
        "calendar_context": cal,
        "calendar_notes": cal_notes,
        "recommended_departure_window": hourly_info.get("recommended_departure_window"),
        "morning_peak": hourly_info.get("morning_peak"),
        "evening_peak": hourly_info.get("evening_peak"),
        "warnings": warnings,
        "recommended_actions": actions,
        "explanation": " ".join([base_msg] + cal_notes + warnings),
        "rules_triggered": rules_triggered,
        "source": f"{pred.get('model_name')} ({pred.get('model_version')}) + Verified Incidents & Holidays",
        "limitations": pred.get("limitations", []),
        "timestamp": datetime.now().isoformat(),
    }


def answer_natural_query(city_id: str, question: str, date_str: str | None = None, hour: int = 9) -> dict[str, Any]:
    """Grounded natural-language Q&A using actual database locations, ML models, and verified incidents."""
    q = (question or "").strip()
    if not q:
        raise ValueError("Please enter a travel or traffic question.")

    db = get_db()
    locs = db.execute(
        "SELECT DISTINCT name FROM traffic_locations WHERE city_id = ? ORDER BY name ASC",
        (city_id,),
    ).fetchall()
    loc_names = [r["name"] for r in locs]

    matched_area = None
    q_low = q.lower()
    for name in sorted(loc_names, key=len, reverse=True):
        if name.lower() in q_low:
            matched_area = name
            break
    if not matched_area and loc_names:
        matched_area = loc_names[0]

    # Check if user specifically asks about metro/bus disruptions or construction
    if any(k in q_low for k in ["metro", "bus", "disruption", "construction", "closure", "accident", "alert"]):
        incidents = list_incidents(city_id=city_id, status="active")
        if any(k in q_low for k in ["metro", "bus"]):
            transit_inc = [i for i in incidents if i["category"] in {"Metro Service Disruption", "Bus Service Disruption"}]
            summary = (
                f"Found {len(transit_inc)} verified public transport disruption(s) in {city_id.title()}."
                if transit_inc
                else f"No active verified metro or bus service disruptions are currently recorded for {city_id.title()}."
            )
            return {
                "question": q,
                "city_id": city_id,
                "matched_location": matched_area,
                "answer": summary,
                "incidents": transit_inc,
                "advisory": generate_advisory(city_id, matched_area, date_str, hour) if matched_area else None,
            }

    if not matched_area:
        return {
            "question": q,
            "city_id": city_id,
            "matched_location": None,
            "answer": f"No supported locations found for {city_id}.",
        }

    adv = generate_advisory(city_id, matched_area, date_str, hour)
    if any(k in q_low for k in ["best time", "when", "peak", "avoid"]):
        mp = adv.get("morning_peak") or {}
        ep = adv.get("evening_peak") or {}
        answer = (
            f"For {matched_area} on {adv['date']}, the recommended departure window is {adv['recommended_departure_window']}. "
            f"Morning peak reaches around {mp.get('label', 'N/A')} ({mp.get('score', 'N/A')}) and evening peak around "
            f"{ep.get('label', 'N/A')} ({ep.get('score', 'N/A')})."
        )
    elif any(k in q_low for k in ["why", "explain"]):
        answer = (
            f"{adv['title']}. {adv['explanation']} "
            f"Note: ML predictions reflect historical statistical associations in the validated dataset rather than proven causal guarantees."
        )
    else:
        answer = f"{adv['title']}. {adv['explanation']}"

    return {
        "question": q,
        "city_id": city_id,
        "matched_location": matched_area,
        "answer": answer,
        "advisory": adv,
    }

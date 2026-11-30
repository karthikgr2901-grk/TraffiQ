"""Explainable AI Traffic Advisor powered by TrafficKnowledgeBase, Forward Chaining, and Backward Chaining."""
from __future__ import annotations

from datetime import date, datetime
from typing import Any

from app.ai.facts import ActiveIncidentFact, HolidayFact, TrafficPredictionFact
from app.ai.inference_engine import BackwardChainingEngine, ForwardChainingEngine
from app.ai.knowledge_base import TrafficKnowledgeBase
from app.db import get_db
from app.providers.transit import inspect_gtfs_availability
from app.services.incident_service import list_incidents
from app.services.prediction_service import get_hourly_profile_and_best_time, predict_for_city_location


def generate_advisory(
    city_id: str,
    area_name: str,
    date_str: str | None = None,
    hour: int = 9,
    road_name: str | None = None,
    period: str = "all_day",
) -> dict[str, Any]:
    """Populate the Knowledge Base with real ML/calendar/incident/transit facts and execute Forward & Backward Chaining."""
    target_date = date.fromisoformat(str(date_str)[:10]) if date_str else date.today()
    db = get_db()
    city = db.execute("SELECT * FROM cities WHERE id = ?", (city_id,)).fetchone()
    kb = TrafficKnowledgeBase()

    if not city:
        pred_fact = TrafficPredictionFact(
            city=city_id, area=area_name, datetime_str=f"{target_date.isoformat()} {hour:02d}:00",
            condition="UNAVAILABLE", predicted_value=None, unit="%", model_name="None", model_version="N/A",
        )
        hol_fact = HolidayFact(date=target_date.isoformat(), name=None, region="IN", is_holiday=False, is_long_weekend=False)
        kb.populate_from_query(
            city_id=city_id, city_name=city_id, area_name=area_name, road_name=road_name,
            prediction=pred_fact, holiday=hol_fact, incidents=[], alternative_road_available=False,
        )
        trace = ForwardChainingEngine().run(kb)
        return {
            "title": "Prediction Unavailable — Unknown City",
            "city_id": city_id,
            "location": area_name,
            "predicted_category": "UNAVAILABLE",
            "explanation": f"City '{city_id}' is not registered in TraffiQ.",
            "recommended_actions": ["Select a validated supported city."],
            "rules_triggered": trace["rules_fired"],
            "reasoning_trace": trace,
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
        pred_fact = TrafficPredictionFact(
            city=city["name"], area=area_name, datetime_str=f"{target_date.isoformat()} {hour:02d}:00",
            condition="UNAVAILABLE", predicted_value=None, unit="%", model_name="None", model_version="N/A",
        )
        hol_fact = HolidayFact(date=target_date.isoformat(), name=None, region=city["holiday_region"], is_holiday=False, is_long_weekend=False)
        kb.populate_from_query(
            city_id=city_id, city_name=city["name"], area_name=area_name, road_name=road_name,
            prediction=pred_fact, holiday=hol_fact, incidents=[], alternative_road_available=False,
        )
        trace = ForwardChainingEngine().run(kb)
        return {
            "title": "Prediction Unavailable for Selected Location",
            "city_id": city_id,
            "city_name": city["name"],
            "location": area_name,
            "predicted_category": "UNAVAILABLE",
            "explanation": str(exc),
            "recommended_actions": ["Choose one of the validated areas or corridors for this city."],
            "rules_triggered": trace["rules_fired"],
            "reasoning_trace": trace,
            "timestamp": datetime.now().isoformat(),
        }

    hourly_info = get_hourly_profile_and_best_time(
        city_id=city_id,
        area_name=area_name,
        date_str=target_date.isoformat(),
        road_name=road_name,
        period=period,
    )

    cat = pred["category"]
    cal = pred.get("calendar") or {}
    incidents = pred.get("relevant_incidents") or []
    city_incidents = list_incidents(city_id=city_id, status="active")

    # Build structured Knowledge Base Facts
    pred_fact = TrafficPredictionFact(
        city=city["name"],
        area=area_name,
        datetime_str=f"{target_date.isoformat()} {hour:02d}:00",
        condition=cat,
        predicted_value=pred.get("predicted_congestion_level"),
        unit="%",
        model_name=str(pred.get("model_name") or "Model"),
        model_version=str(pred.get("model_version") or "v1.0.0"),
    )
    hol_fact = HolidayFact(
        date=target_date.isoformat(),
        name=cal.get("holiday_name"),
        region=city["holiday_region"],
        is_holiday=bool(cal.get("is_holiday")),
        is_long_weekend=bool(cal.get("is_long_weekend")),
        long_weekend_length=int(cal.get("long_weekend_length") or 0),
        is_weekend=bool(cal.get("is_weekend")),
    )
    inc_facts = [
        ActiveIncidentFact(
            incident_id=int(i["id"]),
            affected_location=str(i["affected_area"]),
            affected_road=i.get("affected_road"),
            category=str(i["category"]),
            severity=str(i["severity"]),
            valid_from=str(i["start_datetime"]),
            valid_until=i.get("end_datetime"),
            diversion_details=i.get("diversion_details") or i.get("recommended_alt_route"),
        )
        for i in incidents
    ]
    transit_dis_facts = [
        ActiveIncidentFact(
            incident_id=int(i["id"]),
            affected_location=str(i["affected_area"]),
            affected_road=i.get("affected_road"),
            category=str(i["category"]),
            severity=str(i["severity"]),
            valid_from=str(i["start_datetime"]),
            valid_until=i.get("end_datetime"),
            diversion_details=i.get("diversion_details"),
        )
        for i in city_incidents
        if i["category"] in {"Metro Service Disruption", "Bus Service Disruption"}
    ]

    transit_avail = inspect_gtfs_availability(city_id)
    best_win = hourly_info.get("recommended_departure_window")
    lowest_slot = hourly_info.get("lowest_period") or {}
    best_lower = bool(lowest_slot and lowest_slot.get("hour") != hour)

    kb.populate_from_query(
        city_id=city_id,
        city_name=city["name"],
        area_name=area_name,
        road_name=pred.get("road_name"),
        prediction=pred_fact,
        holiday=hol_fact,
        incidents=inc_facts,
        best_departure_window=best_win,
        best_window_lower=best_lower,
        metro_available=transit_avail["metro_available"],
        bus_available=transit_avail["bus_available"],
        alternative_road_available=True,
        holiday_evidence_supported=(city_id == "bengaluru"),
        transit_disruptions=transit_dis_facts,
    )

    # Execute Forward Chaining & Backward Chaining
    fc_trace = ForwardChainingEngine().run(kb)
    bc_alt = BackwardChainingEngine().prove(kb, "is_suitable_alternative_available")

    rules_fired = fc_trace["rules_fired"]
    conclusions = fc_trace["derived_conclusions"]
    warnings = [c["message"] for c in conclusions if c["priority"] <= 3]
    actions = [c["message"] for c in conclusions if c["priority"] == 5]
    cal_notes = [c["message"] for c in conclusions if c["priority"] == 6]

    if cat == "HIGH":
        title = f"Heavy Congestion Expected in {area_name}"
        base_msg = (
            f"Heavy congestion is expected around {area_name} for {hour:02d}:00 "
            f"(index {pred.get('predicted_congestion_level')}%, corridor historical mean {pred.get('historical_summary', {}).get('mean_congestion', 'N/A')}%)."
        )
    elif cat == "NEUTRAL":
        title = f"Moderate Traffic Expected in {area_name}"
        base_msg = (
            f"Moderate traffic conditions are expected in {area_name} around {hour:02d}:00 "
            f"(index {pred.get('predicted_congestion_level')}%). Allow normal commuter buffer time."
        )
    else:
        title = f"Relatively Smooth Conditions in {area_name}"
        base_msg = (
            f"Expected traffic intensity around {area_name} at {hour:02d}:00 is LOW ({pred.get('predicted_congestion_level')}%), "
            f"offering smoother travel than rush hours."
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
        "recommended_departure_window": best_win,
        "alternative_departure_window": hourly_info.get("alternative_departure_window"),
        "recommendation_reason": hourly_info.get("recommendation_reason"),
        "morning_peak": hourly_info.get("morning_peak"),
        "evening_peak": hourly_info.get("evening_peak"),
        "warnings": warnings,
        "recommended_actions": actions,
        "explanation": " ".join([base_msg] + cal_notes + warnings),
        "rules_triggered": rules_fired,
        "reasoning_trace": fc_trace,
        "backward_chaining": bc_alt,
        "source": "TraffiQ Bengaluru Forecast & Travel Guidance",
        "limitations": pred.get("limitations", []),
        "timestamp": datetime.now().isoformat(),
    }


def answer_natural_query(city_id: str, question: str, date_str: str | None = None, hour: int = 9) -> dict[str, Any]:
    """Grounded natural-language Q&A backed by Knowledge Base, Forward Chaining, ML models, and verified incidents."""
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

    if any(k in q_low for k in ["metro", "bus", "disruption", "construction", "closure", "accident", "alert"]):
        incidents = list_incidents(city_id=city_id, status="active")
        if any(k in q_low for k in ["metro", "bus"]) and "disruption" in q_low:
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
    elif any(k in q_low for k in ["why", "explain", "reason"]):
        answer = (
            f"{adv['title']}. {adv['explanation']} "
            f"Predictions reflect historical Bengaluru traffic patterns and calendar/incident factors rather than live guarantees."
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

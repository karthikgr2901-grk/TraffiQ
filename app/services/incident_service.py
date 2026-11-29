"""Verified traffic incident & news lifecycle service."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from app.db import db_transaction, get_db, row_to_dict
from app.security import sanitize_text, validate_external_url


INCIDENT_CATEGORIES = [
    "Road Construction",
    "Road Closure",
    "Traffic Accident",
    "Accident-Prone Area",
    "Public Rally",
    "Procession",
    "Public Event",
    "Traffic Diversion",
    "Official VIP Traffic Restriction",
    "Metro Service Disruption",
    "Bus Service Disruption",
    "Weather-Related Disruption",
    "Other Verified Traffic Advisory",
]

INCIDENT_SEVERITIES = ["LOW", "MEDIUM", "HIGH", "CRITICAL"]
INCIDENT_STATUSES = ["draft", "scheduled", "active", "resolved", "expired", "cancelled", "archived"]


def compute_effective_status(row: dict[str, Any], now_iso: str | None = None) -> str:
    """Compute effective incident status from time bounds and publication state."""
    st = row.get("status", "draft")
    if st in {"draft", "resolved", "cancelled", "archived"}:
        return st
    now = now_iso or datetime.now(timezone.utc).isoformat()
    start = row.get("start_datetime") or ""
    end = row.get("end_datetime") or ""
    if end and end < now:
        return "expired"
    if start and start > now and st == "active":
        return "scheduled"
    if start and start <= now and st == "scheduled":
        return "active"
    return st


def sync_incident_statuses(city_id: str | None = None) -> None:
    """Update expired/scheduled->active statuses in DB based on current UTC/local time."""
    db = get_db()
    now_iso = datetime.now().strftime("%Y-%m-%dT%H:%M")
    sql = "SELECT id, status, start_datetime, end_datetime FROM traffic_incidents WHERE status IN ('active', 'scheduled')"
    params: tuple[Any, ...] = ()
    if city_id:
        sql += " AND city_id = ?"
        params = (city_id,)
    rows = db.execute(sql, params).fetchall()
    with db_transaction(db):
        for r in rows:
            eff = compute_effective_status(dict(r), now_iso)
            if eff != r["status"]:
                db.execute("UPDATE traffic_incidents SET status = ?, updated_at = ? WHERE id = ?", (eff, now_iso, r["id"]))


def list_incidents(
    city_id: str | None = None,
    status: str | None = None,
    category: str | None = None,
    severity: str | None = None,
    area: str | None = None,
    search: str | None = None,
    include_non_public: bool = False,
    limit: int = 100,
) -> list[dict[str, Any]]:
    sync_incident_statuses(city_id)
    db = get_db()
    clauses = ["1=1"]
    params: list[Any] = []
    if city_id:
        clauses.append("city_id = ?")
        params.append(city_id)
    if status:
        clauses.append("status = ?")
        params.append(status)
    elif not include_non_public:
        clauses.append("status IN ('active', 'scheduled', 'resolved')")
    if category:
        clauses.append("category = ?")
        params.append(category)
    if severity:
        clauses.append("severity = ?")
        params.append(severity)
    if area:
        clauses.append("affected_area LIKE ?")
        params.append(f"%{area}%")
    if search:
        clauses.append("(title LIKE ? OR description LIKE ? OR affected_area LIKE ? OR affected_road LIKE ?)")
        s = f"%{search}%"
        params.extend([s, s, s, s])

    sql = f"""
        SELECT * FROM traffic_incidents
        WHERE {' AND '.join(clauses)}
        ORDER BY
            CASE status WHEN 'active' THEN 0 WHEN 'scheduled' THEN 1 ELSE 2 END,
            CASE severity WHEN 'CRITICAL' THEN 0 WHEN 'HIGH' THEN 1 WHEN 'MEDIUM' THEN 2 ELSE 3 END,
            created_at DESC
        LIMIT ?
    """
    params.append(limit)
    rows = db.execute(sql, tuple(params)).fetchall()
    return [row_to_dict(r) for r in rows]


def get_incident(incident_id: int) -> dict[str, Any] | None:
    db = get_db()
    row = db.execute("SELECT * FROM traffic_incidents WHERE id = ?", (incident_id,)).fetchone()
    return row_to_dict(row)


def create_incident(payload: dict[str, Any], admin_id: int, admin_username: str) -> dict[str, Any]:
    city_id = str(payload.get("city_id") or "").strip()
    title = sanitize_text(payload.get("title"), 200)
    category = str(payload.get("category") or "").strip()
    description = sanitize_text(payload.get("description"), 2000)
    affected_area = sanitize_text(payload.get("affected_area"), 150)
    affected_road = sanitize_text(payload.get("affected_road"), 150)
    severity = str(payload.get("severity") or "MEDIUM").upper()
    status = str(payload.get("status") or "draft").lower()
    start_dt = str(payload.get("start_datetime") or "").strip()
    end_dt = str(payload.get("end_datetime") or "").strip() or None
    source_name = sanitize_text(payload.get("source_name") or "Administrator Verified", 150)
    diversion = sanitize_text(payload.get("diversion_details"), 600)
    is_blackspot = 1 if payload.get("is_accident_blackspot") else 0

    if not city_id or not title or not affected_area or not start_dt:
        raise ValueError("city_id, title, affected_area, and start_datetime are required.")
    if category not in INCIDENT_CATEGORIES:
        raise ValueError(f"Unsupported incident category '{category}'.")
    if severity not in INCIDENT_SEVERITIES:
        raise ValueError(f"Unsupported severity '{severity}'.")
    if status not in INCIDENT_STATUSES:
        raise ValueError(f"Unsupported status '{status}'.")

    ok_url, safe_url = validate_external_url(payload.get("source_url"), allow_empty=True)
    if not ok_url:
        raise ValueError(f"Invalid source_url: {safe_url}")

    lat = float(payload["latitude"]) if payload.get("latitude") not in (None, "") else None
    lon = float(payload["longitude"]) if payload.get("longitude") not in (None, "") else None

    now_iso = datetime.now(timezone.utc).isoformat()
    pub_at = now_iso if status in {"active", "scheduled"} else None

    db = get_db()
    with db_transaction(db):
        cur = db.execute(
            """
            INSERT INTO traffic_incidents
            (city_id, title, category, description, affected_area, affected_road, latitude, longitude,
             severity, status, start_datetime, end_datetime, source_name, source_url, verification_status,
             diversion_details, is_accident_blackspot, created_by, created_at, updated_at, published_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'verified', ?, ?, ?, ?, ?, ?)
            """,
            (
                city_id, title, category, description, affected_area, affected_road, lat, lon,
                severity, status, start_dt, end_dt, source_name, safe_url,
                diversion, is_blackspot, admin_id, now_iso, now_iso, pub_at,
            ),
        )
        inc_id = cur.lastrowid
        db.execute(
            """
            INSERT INTO admin_audit_log (admin_user_id, admin_username, action, entity_type, entity_id, change_summary, outcome, timestamp)
            VALUES (?, ?, 'create_incident', 'traffic_incident', ?, ?, 'success', ?)
            """,
            (admin_id, admin_username, str(inc_id), f"Created {status} incident '{title}' in {city_id}", now_iso),
        )
    return get_incident(inc_id)


def update_incident_status(incident_id: int, new_status: str, admin_id: int, admin_username: str) -> dict[str, Any]:
    if new_status not in INCIDENT_STATUSES:
        raise ValueError(f"Invalid status '{new_status}'.")
    db = get_db()
    existing = get_incident(incident_id)
    if not existing:
        raise ValueError("Incident not found.")
    now_iso = datetime.now(timezone.utc).isoformat()
    pub_at = existing.get("published_at") or (now_iso if new_status in {"active", "scheduled"} else None)
    with db_transaction(db):
        db.execute(
            "UPDATE traffic_incidents SET status = ?, updated_at = ?, published_at = ? WHERE id = ?",
            (new_status, now_iso, pub_at, incident_id),
        )
        db.execute(
            """
            INSERT INTO admin_audit_log (admin_user_id, admin_username, action, entity_type, entity_id, change_summary, outcome, timestamp)
            VALUES (?, ?, 'update_incident_status', 'traffic_incident', ?, ?, 'success', ?)
            """,
            (admin_id, admin_username, str(incident_id), f"Status {existing['status']} -> {new_status}", now_iso),
        )
    return get_incident(incident_id)

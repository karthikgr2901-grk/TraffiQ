"""Secure administrator authentication, dataset validation, model lifecycle, and audit service."""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.config import ARTIFACTS_DIR, DATA_DIR
from app.db import db_transaction, get_db, row_to_dict
from app.security import (
    check_login_rate_limit,
    clear_failed_logins,
    hash_password,
    record_failed_login,
    sanitize_text,
    verify_enrollment_key,
    verify_password,
)
from ml.inference import activate_model_version, list_city_models
from ml.inspect_dataset import inspect_geojson_file, inspect_tabular_file


def enroll_admin(username: str, email: str, password: str, enrollment_key: str) -> dict[str, Any]:
    """Enroll an individual administrator account requiring the protected server-side access key."""
    if not verify_enrollment_key(enrollment_key):
        raise PermissionError("Invalid administrator access key.")
    uname = re.sub(r"[^a-zA-Z0-9_.-]", "", (username or "").strip())
    mail = (email or "").strip().lower()
    if len(uname) < 3 or "@" not in mail or len(password or "") < 8:
        raise ValueError("Username (>=3 chars), valid email, and password (>=8 chars) are required.")

    db = get_db()
    existing = db.execute("SELECT id FROM admin_users WHERE username = ? OR email = ?", (uname, mail)).fetchone()
    if existing:
        raise ValueError("An administrator with that username or email already exists.")

    now_iso = datetime.now(timezone.utc).isoformat()
    pw_hash = hash_password(password)
    with db_transaction(db):
        cur = db.execute(
            """
            INSERT INTO admin_users (username, email, password_hash, role, active, created_at)
            VALUES (?, ?, ?, 'admin', 1, ?)
            """,
            (uname, mail, pw_hash, now_iso),
        )
        uid = cur.lastrowid
        db.execute(
            """
            INSERT INTO admin_audit_log (admin_user_id, admin_username, action, entity_type, entity_id, change_summary, outcome, timestamp)
            VALUES (?, ?, 'enroll_admin', 'admin_user', ?, ?, 'success', ?)
            """,
            (uid, uname, str(uid), f"Enrolled administrator '{uname}'", now_iso),
        )
    return {"id": uid, "username": uname, "email": mail, "role": "admin"}


def authenticate_admin(username: str, password: str, enrollment_key: str, client_ip: str) -> dict[str, Any]:
    """Authenticate an administrator using rate limiting, individual password hash, and private access key."""
    rate_key = f"{client_ip}:{username.lower()}"
    allowed, retry_sec = check_login_rate_limit(rate_key)
    if not allowed:
        raise PermissionError(f"Too many failed login attempts. Retry after {retry_sec} seconds.")

    if not verify_enrollment_key(enrollment_key):
        record_failed_login(rate_key)
        raise PermissionError("Invalid administrator credentials or access key.")

    db = get_db()
    user = db.execute(
        "SELECT * FROM admin_users WHERE (username = ? OR email = ?) AND active = 1",
        (username.strip(), username.strip().lower()),
    ).fetchone()
    if not user or not verify_password(user["password_hash"], password):
        record_failed_login(rate_key)
        raise PermissionError("Invalid administrator credentials or access key.")

    clear_failed_logins(rate_key)
    now_iso = datetime.now(timezone.utc).isoformat()
    with db_transaction(db):
        db.execute("UPDATE admin_users SET last_login = ? WHERE id = ?", (now_iso, user["id"]))
        db.execute(
            """
            INSERT INTO admin_audit_log (admin_user_id, admin_username, action, entity_type, entity_id, change_summary, outcome, timestamp)
            VALUES (?, ?, 'admin_login', 'session', ?, 'Administrator signed in', 'success', ?)
            """,
            (user["id"], user["username"], str(user["id"]), now_iso),
        )
    return {"id": user["id"], "username": user["username"], "email": user["email"], "role": user["role"]}


def log_admin_action(admin_id: int, admin_username: str, action: str, entity_type: str, entity_id: str, summary: str, outcome: str = "success") -> None:
    db = get_db()
    now_iso = datetime.now(timezone.utc).isoformat()
    with db_transaction(db):
        db.execute(
            """
            INSERT INTO admin_audit_log (admin_user_id, admin_username, action, entity_type, entity_id, change_summary, outcome, timestamp)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (admin_id, admin_username, action, entity_type, entity_id, sanitize_text(summary, 500), outcome, now_iso),
        )


def list_audit_logs(limit: int = 80) -> list[dict[str, Any]]:
    db = get_db()
    rows = db.execute("SELECT * FROM admin_audit_log ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    return [dict(r) for r in rows]


def add_or_update_city(payload: dict[str, Any], admin_id: int, admin_username: str) -> dict[str, Any]:
    cid = re.sub(r"[^a-z0-9_-]", "", str(payload.get("id") or "").strip().lower())
    name = sanitize_text(payload.get("name"), 100)
    region = sanitize_text(payload.get("region"), 100)
    country = sanitize_text(payload.get("country") or "India", 80)
    tz = sanitize_text(payload.get("timezone") or "Asia/Kolkata", 60)
    hreg = sanitize_text(payload.get("holiday_region") or "KA", 16)
    status = str(payload.get("availability_status") or "pending_dataset").strip()
    if not cid or not name or not region:
        raise ValueError("id, name, and region are required.")
    lat = float(payload.get("center_lat"))
    lon = float(payload.get("center_lon"))
    zoom = int(payload.get("default_zoom") or 12)

    caps = payload.get("capabilities") or {
        "historical_analytics": False,
        "traffic_prediction": False,
        "area_prediction": False,
        "road_routing": True,
        "public_transport_routing": False,
        "official_feed_registry": True,
        "granularity_note": "Awaiting validated dataset & trained model before enabling predictions.",
    }
    now_iso = datetime.now(timezone.utc).isoformat()
    db = get_db()
    existing = db.execute("SELECT id FROM cities WHERE id = ?", (cid,)).fetchone()
    with db_transaction(db):
        if existing:
            db.execute(
                """
                UPDATE cities SET name=?, region=?, country=?, timezone=?, center_lat=?, center_lon=?,
                    default_zoom=?, holiday_region=?, capabilities_json=?, availability_status=?
                WHERE id=?
                """,
                (name, region, country, tz, lat, lon, zoom, hreg, json.dumps(caps), status, cid),
            )
            action = "update_city"
        else:
            db.execute(
                """
                INSERT INTO cities (id, name, region, country, timezone, center_lat, center_lon, default_zoom, holiday_region, capabilities_json, availability_status, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (cid, name, region, country, tz, lat, lon, zoom, hreg, json.dumps(caps), status, now_iso),
            )
            action = "create_city"
        db.execute(
            """
            INSERT INTO admin_audit_log (admin_user_id, admin_username, action, entity_type, entity_id, change_summary, outcome, timestamp)
            VALUES (?, ?, ?, 'city', ?, ?, 'success', ?)
            """,
            (admin_id, admin_username, action, cid, f"{action} '{name}' ({status})", now_iso),
        )
    return row_to_dict(db.execute("SELECT * FROM cities WHERE id = ?", (cid,)).fetchone(), ("capabilities_json",))


def validate_uploaded_city_dataset(city_id: str, filename: str, file_bytes: bytes, admin_id: int, admin_username: str) -> dict[str, Any]:
    """Validate and inspect an uploaded CSV/GeoJSON dataset safely without executing code."""
    ext = Path(filename).suffix.lower()
    if ext not in {".csv", ".geojson", ".json"}:
        raise ValueError("Only .csv and .geojson/.json datasets are supported for upload.")
    safe_name = re.sub(r"[^a-zA-Z0-9_.-]", "_", Path(filename).name)
    raw_dir = DATA_DIR / "raw" / city_id
    raw_dir.mkdir(parents=True, exist_ok=True)
    dest = raw_dir / safe_name
    dest.write_bytes(file_bytes)

    if ext == ".csv":
        report = inspect_tabular_file(dest, city_id, source=f"Admin Upload ({safe_name})")
    else:
        report = inspect_geojson_file(dest, city_id, "segment_speeds_geojson", source=f"Admin Upload ({safe_name})")

    now_iso = datetime.now(timezone.utc).isoformat()
    ver = f"upload_{datetime.now().strftime('%Y%m%d%H%M%S')}"
    db = get_db()
    with db_transaction(db):
        db.execute(
            """
            INSERT INTO datasets (city_id, filename, source_name, version, temporal_coverage, quality_report_json, validation_status, created_at)
            VALUES (?, ?, ?, ?, ?, ?, 'validated', ?)
            """,
            (
                city_id, safe_name, f"Admin Upload by {admin_username}", ver,
                json.dumps(report.get("date_range") or "GeoJSON features"), json.dumps(report), now_iso,
            ),
        )
        db.execute(
            """
            INSERT INTO admin_audit_log (admin_user_id, admin_username, action, entity_type, entity_id, change_summary, outcome, timestamp)
            VALUES (?, ?, 'upload_validate_dataset', 'dataset', ?, ?, 'success', ?)
            """,
            (admin_id, admin_username, f"{city_id}/{safe_name}", f"Validated {safe_name} ({ver})", now_iso),
        )
    return {"version": ver, "report": report}


def admin_activate_or_rollback_model(city_id: str, model_key: str, version: str, admin_id: int, admin_username: str) -> dict[str, Any]:
    """Activate or roll back a validated local model version and sync DB metadata."""
    meta = activate_model_version(city_id, model_key, version, ARTIFACTS_DIR)
    now_iso = datetime.now(timezone.utc).isoformat()
    db = get_db()
    with db_transaction(db):
        db.execute(
            "UPDATE model_metadata SET activation_status = 'inactive' WHERE city_id = ? AND model_key = ?",
            (city_id, model_key),
        )
        db.execute(
            "UPDATE model_metadata SET activation_status = 'active' WHERE city_id = ? AND model_key = ? AND version = ?",
            (city_id, model_key, version),
        )
        db.execute(
            """
            INSERT INTO admin_audit_log (admin_user_id, admin_username, action, entity_type, entity_id, change_summary, outcome, timestamp)
            VALUES (?, ?, 'activate_model_version', 'model', ?, ?, 'success', ?)
            """,
            (admin_id, admin_username, f"{city_id}/{model_key}", f"Activated model version {version}", now_iso),
        )
    return meta


def add_holiday_record(payload: dict[str, Any], admin_id: int, admin_username: str) -> dict[str, Any]:
    region = sanitize_text(payload.get("region"), 16)
    hname = sanitize_text(payload.get("holiday_name"), 150)
    hdate = str(payload.get("holiday_date") or "").strip()[:10]
    cat = sanitize_text(payload.get("category") or "Local / Regional Holiday", 80)
    src = sanitize_text(payload.get("source") or "Administrator Verified", 120)
    if not region or not hname or not hdate:
        raise ValueError("region, holiday_name, and holiday_date are required.")
    now_iso = datetime.now(timezone.utc).isoformat()
    db = get_db()
    with db_transaction(db):
        cur = db.execute(
            """
            INSERT OR REPLACE INTO holidays (region, holiday_name, holiday_date, category, source, verification_status)
            VALUES (?, ?, ?, ?, ?, 'verified')
            """,
            (region, hname, hdate, cat, src),
        )
        hid = cur.lastrowid
        db.execute(
            """
            INSERT INTO admin_audit_log (admin_user_id, admin_username, action, entity_type, entity_id, change_summary, outcome, timestamp)
            VALUES (?, ?, 'upsert_holiday', 'holiday', ?, ?, 'success', ?)
            """,
            (admin_id, admin_username, str(hid), f"Added holiday '{hname}' on {hdate} ({region})", now_iso),
        )
    return row_to_dict(db.execute("SELECT * FROM holidays WHERE id = ?", (hid,)).fetchone())

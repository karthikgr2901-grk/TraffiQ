"""Verified traffic news & incident lifecycle service with image upload and Asia/Kolkata auto-expiry."""
from __future__ import annotations

import io
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from flask import current_app
from PIL import Image, UnidentifiedImageError
from werkzeug.datastructures import FileStorage

from app.db import db_transaction, get_db, row_to_dict
from app.security import sanitize_text, validate_external_url


IST = ZoneInfo("Asia/Kolkata")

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


def parse_to_utc_iso(dt_str: str | None) -> str | None:
    """Parse an ISO/datetime-local string (assumed Asia/Kolkata if naive) into timezone-aware UTC ISO string."""
    if not dt_str or not str(dt_str).strip():
        return None
    raw = str(dt_str).strip()
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    dt = datetime.fromisoformat(raw)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=IST)
    return dt.astimezone(timezone.utc).isoformat()


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def save_news_image(file_storage: FileStorage | None) -> str | None:
    """Validate JPEG/PNG/WebP image via Pillow, strip EXIF metadata, enforce 5 MB cap, and save with UUID name."""
    if not file_storage or not file_storage.filename:
        return None

    raw_bytes = file_storage.read()
    max_bytes = int(current_app.config.get("MAX_NEWS_IMAGE_BYTES", 5 * 1024 * 1024))
    if not raw_bytes:
        return None
    if len(raw_bytes) > max_bytes:
        raise ValueError(f"Uploaded image exceeds {max_bytes // (1024 * 1024)} MB limit.")

    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            fmt = (img.format or "").upper()
            if fmt not in {"JPEG", "PNG", "WEBP"}:
                raise ValueError("Unsupported image format. Upload a valid JPEG, PNG, or WebP image.")
            img.verify()
        # Re-open cleanly to strip EXIF/metadata and re-encode safely
        with Image.open(io.BytesIO(raw_bytes)) as clean_img:
            ext_map = {"JPEG": "jpg", "PNG": "png", "WEBP": "webp"}
            ext = ext_map[fmt]
            if fmt == "JPEG" and clean_img.mode not in {"RGB", "L"}:
                clean_img = clean_img.convert("RGB")
            upload_dir = Path(current_app.config["NEWS_UPLOAD_DIR"])
            upload_dir.mkdir(parents=True, exist_ok=True)
            fname = f"{uuid.uuid4().hex}.{ext}"
            dest = upload_dir / fname
            save_kwargs: dict[str, Any] = {"format": fmt}
            if fmt == "JPEG":
                save_kwargs.update({"quality": 95, "subsampling": 0, "optimize": True})
            elif fmt == "WEBP":
                save_kwargs.update({"quality": 95, "method": 4})
            elif fmt == "PNG":
                save_kwargs.update({"optimize": True})
            clean_img.save(dest, **save_kwargs)
            return f"uploads/news/{fname}"
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError(f"Invalid or corrupted image file: {exc}") from exc


def remove_unreferenced_image(image_path: str | None) -> None:
    """Delete an uploaded news image from disk only if no remaining record references it."""
    if not image_path or not image_path.startswith("uploads/news/"):
        return
    db = get_db()
    cnt = db.execute("SELECT COUNT(*) AS c FROM traffic_incidents WHERE image_path = ?", (image_path,)).fetchone()["c"]
    if cnt > 0:
        return
    full_path = Path(current_app.config["NEWS_UPLOAD_DIR"]).parent.parent / image_path
    if full_path.exists() and full_path.is_file():
        full_path.unlink(missing_ok=True)


def compute_effective_status(row: dict[str, Any], now_utc: datetime | None = None) -> str:
    """Compute effective status comparing timezone-aware UTC datetimes."""
    st = row.get("status", "draft")
    if st in {"draft", "resolved", "cancelled", "archived"}:
        return st
    now = now_utc or datetime.now(timezone.utc)
    start_iso = parse_to_utc_iso(row.get("start_datetime"))
    end_iso = parse_to_utc_iso(row.get("end_datetime"))
    if end_iso and datetime.fromisoformat(end_iso) <= now:
        return "expired"
    if start_iso and datetime.fromisoformat(start_iso) > now and st == "active":
        return "scheduled"
    if start_iso and datetime.fromisoformat(start_iso) <= now and st == "scheduled":
        return "active"
    return st


def cleanup_expired_news(now_dt: datetime | None = None) -> dict[str, int]:
    """Delete expired temporary traffic news records and any unreferenced uploaded images."""
    now = now_dt or datetime.now(timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=IST)
    now_utc = now.astimezone(timezone.utc)

    db = get_db()
    rows = db.execute(
        """
        SELECT id, status, start_datetime, end_datetime, image_path, expiry_cleanup_eligible
        FROM traffic_incidents
        WHERE end_datetime IS NOT NULL AND end_datetime != ''
        """
    ).fetchall()

    deleted_ids: list[int] = []
    candidate_images: list[str] = []
    with db_transaction(db):
        for r in rows:
            end_iso = parse_to_utc_iso(r["end_datetime"])
            if not end_iso:
                continue
            if datetime.fromisoformat(end_iso) <= now_utc:
                if r["expiry_cleanup_eligible"]:
                    deleted_ids.append(r["id"])
                    if r["image_path"]:
                        candidate_images.append(r["image_path"])
                    db.execute("DELETE FROM traffic_incidents WHERE id = ?", (r["id"],))
                elif r["status"] in {"active", "scheduled"}:
                    db.execute("UPDATE traffic_incidents SET status = 'expired', updated_at = ? WHERE id = ?", (now_utc.isoformat(), r["id"]))
            else:
                eff = compute_effective_status(dict(r), now_utc)
                if eff != r["status"]:
                    db.execute("UPDATE traffic_incidents SET status = ?, updated_at = ? WHERE id = ?", (eff, now_utc.isoformat(), r["id"]))

    for img_p in set(candidate_images):
        remove_unreferenced_image(img_p)

    if deleted_ids:
        from app.services.prediction_service import invalidate_prediction_cache
        invalidate_prediction_cache()

    return {"deleted_expired_count": len(deleted_ids)}


def list_incidents(
    city_id: str | None = None,
    status: str | None = None,
    category: str | None = None,
    severity: str | None = None,
    area: str | None = None,
    search: str | None = None,
    include_non_public: bool = False,
    limit: int = 100,
    now_dt: datetime | None = None,
) -> list[dict[str, Any]]:
    """List incidents while guaranteeing request-time exclusion of expired temporary news."""
    now = now_dt or datetime.now(timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=IST)
    now_utc = now.astimezone(timezone.utc)

    # Run deterministic cleanup on public reads so expired news is removed cleanly
    cleanup_expired_news(now_utc)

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

    results = []
    for r in rows:
        rd = row_to_dict(r)
        eff = compute_effective_status(rd, now_utc)
        if status == "active" and eff != "active":
            continue
        if not include_non_public and eff == "expired":
            continue
        rd["effective_status"] = eff
        results.append(rd)
    return results


def get_incident(incident_id: int) -> dict[str, Any] | None:
    db = get_db()
    row = db.execute("SELECT * FROM traffic_incidents WHERE id = ?", (incident_id,)).fetchone()
    return row_to_dict(row)


def create_incident(
    payload: dict[str, Any],
    admin_id: int,
    admin_username: str,
    image_file: FileStorage | None = None,
) -> dict[str, Any]:
    city_id = str(payload.get("city_id") or "bengaluru").strip() or "bengaluru"
    title = sanitize_text(payload.get("title"), 200)
    category = str(payload.get("category") or "").strip()
    description = sanitize_text(payload.get("description"), 2000)
    affected_area = sanitize_text(payload.get("affected_area"), 150)
    affected_road = sanitize_text(payload.get("affected_road"), 150)
    severity = str(payload.get("severity") or "MEDIUM").upper()
    status = str(payload.get("status") or "active").lower()
    start_utc = parse_to_utc_iso(payload.get("start_datetime"))
    end_utc = parse_to_utc_iso(payload.get("end_datetime"))
    source_name = sanitize_text(payload.get("source_name") or "Administrator Verified", 150)
    diversion = sanitize_text(payload.get("diversion_details"), 600)
    rec_alt = sanitize_text(payload.get("recommended_alt_route") or diversion, 600)
    is_blackspot = 1 if payload.get("is_accident_blackspot") else 0
    cleanup_eligible = 0 if (is_blackspot and not end_utc) else 1

    if not city_id or not title or not affected_area or not start_utc:
        raise ValueError("city_id, title, affected_area, and start_datetime are required.")
    if end_utc and datetime.fromisoformat(end_utc) <= datetime.fromisoformat(start_utc):
        raise ValueError("Expiry date/time must be strictly later than start date/time.")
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

    image_path = save_news_image(image_file) if image_file else sanitize_text(payload.get("image_path"), 300) or None

    now_iso = utc_now_iso()
    eff_initial = compute_effective_status({"status": status, "start_datetime": start_utc, "end_datetime": end_utc})
    pub_at = now_iso if eff_initial in {"active", "scheduled"} else None

    db = get_db()
    with db_transaction(db):
        cur = db.execute(
            """
            INSERT INTO traffic_incidents
            (city_id, title, category, description, affected_area, affected_road, latitude, longitude,
             severity, status, start_datetime, end_datetime, source_name, source_url, verification_status,
             diversion_details, recommended_alt_route, image_path, is_accident_blackspot, expiry_cleanup_eligible,
             created_by, created_at, updated_at, published_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'verified', ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                city_id, title, category, description, affected_area, affected_road, lat, lon,
                severity, eff_initial, start_utc, end_utc, source_name, safe_url,
                diversion, rec_alt, image_path, is_blackspot, cleanup_eligible,
                admin_id, now_iso, now_iso, pub_at,
            ),
        )
        inc_id = cur.lastrowid
        db.execute(
            """
            INSERT INTO admin_audit_log (admin_user_id, admin_username, action, entity_type, entity_id, change_summary, outcome, timestamp)
            VALUES (?, ?, 'create_incident', 'traffic_incident', ?, ?, 'success', ?)
            """,
            (admin_id, admin_username, str(inc_id), f"Created {eff_initial} news/incident '{title}' in {city_id}", now_iso),
        )
    from app.services.prediction_service import invalidate_prediction_cache
    invalidate_prediction_cache()
    return get_incident(inc_id)


def update_incident(
    incident_id: int,
    payload: dict[str, Any],
    admin_id: int,
    admin_username: str,
    image_file: FileStorage | None = None,
) -> dict[str, Any]:
    existing = get_incident(incident_id)
    if not existing:
        raise ValueError("Incident not found.")

    title = sanitize_text(payload.get("title") or existing["title"], 200)
    category = str(payload.get("category") or existing["category"]).strip()
    description = sanitize_text(payload.get("description") or existing["description"], 2000)
    affected_area = sanitize_text(payload.get("affected_area") or existing["affected_area"], 150)
    affected_road = sanitize_text(payload.get("affected_road") if "affected_road" in payload else existing.get("affected_road"), 150)
    severity = str(payload.get("severity") or existing["severity"]).upper()
    start_utc = parse_to_utc_iso(payload.get("start_datetime")) or existing["start_datetime"]
    end_utc = parse_to_utc_iso(payload.get("end_datetime")) if "end_datetime" in payload else existing.get("end_datetime")
    source_name = sanitize_text(payload.get("source_name") or existing["source_name"], 150)
    rec_alt = sanitize_text(payload.get("recommended_alt_route") if "recommended_alt_route" in payload else existing.get("recommended_alt_route"), 600)

    if end_utc and datetime.fromisoformat(end_utc) <= datetime.fromisoformat(start_utc):
        raise ValueError("Expiry date/time must be strictly later than start date/time.")

    ok_url, safe_url = validate_external_url(payload.get("source_url") if "source_url" in payload else existing.get("source_url"), allow_empty=True)
    if not ok_url:
        raise ValueError(f"Invalid source_url: {safe_url}")

    old_img = existing.get("image_path")
    new_img = old_img
    if payload.get("remove_image"):
        new_img = None
    if image_file and image_file.filename:
        new_img = save_news_image(image_file)

    now_iso = utc_now_iso()
    db = get_db()
    with db_transaction(db):
        db.execute(
            """
            UPDATE traffic_incidents
            SET title=?, category=?, description=?, affected_area=?, affected_road=?, severity=?,
                start_datetime=?, end_datetime=?, source_name=?, source_url=?,
                diversion_details=?, recommended_alt_route=?, image_path=?, updated_at=?
            WHERE id=?
            """,
            (
                title, category, description, affected_area, affected_road, severity,
                start_utc, end_utc, source_name, safe_url,
                rec_alt, rec_alt, new_img, now_iso, incident_id,
            ),
        )
        db.execute(
            """
            INSERT INTO admin_audit_log (admin_user_id, admin_username, action, entity_type, entity_id, change_summary, outcome, timestamp)
            VALUES (?, ?, 'update_incident', 'traffic_incident', ?, ?, 'success', ?)
            """,
            (admin_id, admin_username, str(incident_id), f"Updated news/incident '{title}'", now_iso),
        )
    if old_img and old_img != new_img:
        remove_unreferenced_image(old_img)
    from app.services.prediction_service import invalidate_prediction_cache
    invalidate_prediction_cache()
    return get_incident(incident_id)


def update_incident_status(incident_id: int, new_status: str, admin_id: int, admin_username: str) -> dict[str, Any]:
    if new_status not in INCIDENT_STATUSES:
        raise ValueError(f"Invalid status '{new_status}'.")
    db = get_db()
    existing = get_incident(incident_id)
    if not existing:
        raise ValueError("Incident not found.")
    now_iso = utc_now_iso()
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
    from app.services.prediction_service import invalidate_prediction_cache
    invalidate_prediction_cache()
    return get_incident(incident_id)


def delete_incident(incident_id: int, admin_id: int, admin_username: str) -> bool:
    existing = get_incident(incident_id)
    if not existing:
        raise ValueError("Incident not found.")
    old_img = existing.get("image_path")
    now_iso = utc_now_iso()
    db = get_db()
    with db_transaction(db):
        db.execute("DELETE FROM traffic_incidents WHERE id = ?", (incident_id,))
        db.execute(
            """
            INSERT INTO admin_audit_log (admin_user_id, admin_username, action, entity_type, entity_id, change_summary, outcome, timestamp)
            VALUES (?, ?, 'delete_incident', 'traffic_incident', ?, ?, 'success', ?)
            """,
            (admin_id, admin_username, str(incident_id), f"Deleted news/incident '{existing['title']}'", now_iso),
        )
    if old_img:
        remove_unreferenced_image(old_img)
    from app.services.prediction_service import invalidate_prediction_cache
    invalidate_prediction_cache()
    return True

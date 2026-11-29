"""Official Traffic Feed management & feed-to-incident conversion service."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from app.db import db_transaction, get_db, row_to_dict
from app.providers.social import get_platform_access_status, refresh_rss_source
from app.security import sanitize_text, validate_external_url
from app.services.incident_service import create_incident


def list_feed_sources(city_id: str | None = None, enabled_only: bool = True) -> list[dict[str, Any]]:
    db = get_db()
    clauses = ["1=1"]
    params: list[Any] = []
    if city_id:
        clauses.append("city_id = ?")
        params.append(city_id)
    if enabled_only:
        clauses.append("enabled = 1")
    rows = db.execute(
        f"SELECT * FROM feed_sources WHERE {' AND '.join(clauses)} ORDER BY city_id, organisation_name",
        tuple(params),
    ).fetchall()
    return [dict(r) for r in rows]


def list_feed_items(
    city_id: str | None = None,
    source_id: int | None = None,
    platform: str | None = None,
    category: str | None = None,
    limit: int = 40,
) -> list[dict[str, Any]]:
    db = get_db()
    clauses = ["fs.enabled = 1"]
    params: list[Any] = []
    if city_id:
        clauses.append("fs.city_id = ?")
        params.append(city_id)
    if source_id:
        clauses.append("fi.source_id = ?")
        params.append(source_id)
    if platform:
        clauses.append("fs.platform = ?")
        params.append(platform)
    if category:
        clauses.append("fi.traffic_category = ?")
        params.append(category)
    rows = db.execute(
        f"""
        SELECT fi.*, fs.organisation_name, fs.platform, fs.city_id, fs.account_url, fs.verified_handle, fs.attribution
        FROM feed_items fi
        JOIN feed_sources fs ON fs.id = fi.source_id
        WHERE {' AND '.join(clauses)}
        ORDER BY fi.publication_datetime DESC
        LIMIT ?
        """,
        tuple(params + [limit]),
    ).fetchall()
    return [dict(r) for r in rows]


def get_feed_status(city_id: str | None = None) -> dict[str, Any]:
    sources = list_feed_sources(city_id=city_id, enabled_only=False)
    items = list_feed_items(city_id=city_id, limit=5)
    return {
        "platform_capabilities": get_platform_access_status(),
        "sources_count": len(sources),
        "enabled_sources_count": sum(1 for s in sources if s["enabled"]),
        "stored_items_count": len(items),
        "sources": sources,
    }


def add_feed_source(payload: dict[str, Any], admin_id: int, admin_username: str) -> dict[str, Any]:
    city_id = str(payload.get("city_id") or "").strip()
    org = sanitize_text(payload.get("organisation_name"), 150)
    platform = sanitize_text(payload.get("platform") or "Official Portal", 60)
    category = sanitize_text(payload.get("category") or "Traffic Police", 60)
    itype = str(payload.get("integration_type") or "official_portal").strip()
    ok_u, safe_url = validate_external_url(payload.get("account_url"), allow_empty=False)
    if not ok_u:
        raise ValueError(f"Invalid account_url: {safe_url}")
    ok_c, safe_cfg = validate_external_url(payload.get("configuration_reference"), allow_empty=True)
    if not ok_c:
        raise ValueError(f"Invalid configuration_reference: {safe_cfg}")
    if not city_id or not org:
        raise ValueError("city_id and organisation_name are required.")

    now_iso = datetime.now(timezone.utc).isoformat()
    db = get_db()
    with db_transaction(db):
        cur = db.execute(
            """
            INSERT INTO feed_sources
            (city_id, organisation_name, platform, account_url, verified_handle, integration_type, configuration_reference, category, attribution, enabled, last_status)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 1, 'configured')
            """,
            (city_id, org, platform, safe_url, sanitize_text(payload.get("verified_handle"), 100), itype, safe_cfg, category, f"Official source: {org}"),
        )
        sid = cur.lastrowid
        db.execute(
            """
            INSERT INTO admin_audit_log (admin_user_id, admin_username, action, entity_type, entity_id, change_summary, outcome, timestamp)
            VALUES (?, ?, 'add_feed_source', 'feed_source', ?, ?, 'success', ?)
            """,
            (admin_id, admin_username, str(sid), f"Added {platform} source '{org}' for {city_id}", now_iso),
        )
    return row_to_dict(db.execute("SELECT * FROM feed_sources WHERE id = ?", (sid,)).fetchone())


def add_curated_official_post(payload: dict[str, Any], admin_id: int, admin_username: str) -> dict[str, Any]:
    """Allow an administrator to attach a verified official post URL & permitted summary."""
    source_id = int(payload.get("source_id"))
    ok_u, safe_url = validate_external_url(payload.get("canonical_post_url"), allow_empty=False)
    if not ok_u:
        raise ValueError(f"Invalid post URL: {safe_url}")
    preview = sanitize_text(payload.get("permitted_preview"), 500)
    pub_dt = str(payload.get("publication_datetime") or datetime.now(timezone.utc).isoformat())[:32]
    tcat = sanitize_text(payload.get("traffic_category") or "Advisory", 60)
    if not preview:
        raise ValueError("permitted_preview is required.")
    now_iso = datetime.now(timezone.utc).isoformat()
    db = get_db()
    with db_transaction(db):
        cur = db.execute(
            """
            INSERT INTO feed_items
            (source_id, canonical_post_url, publication_datetime, permitted_preview, traffic_category, retrieval_datetime, availability_status)
            VALUES (?, ?, ?, ?, ?, ?, 'available')
            """,
            (source_id, safe_url, pub_dt, preview, tcat, now_iso),
        )
        fid = cur.lastrowid
        db.execute(
            """
            INSERT INTO admin_audit_log (admin_user_id, admin_username, action, entity_type, entity_id, change_summary, outcome, timestamp)
            VALUES (?, ?, 'curate_feed_item', 'feed_item', ?, ?, 'success', ?)
            """,
            (admin_id, admin_username, str(fid), f"Curated official post URL for source {source_id}", now_iso),
        )
    return row_to_dict(db.execute("SELECT * FROM feed_items WHERE id = ?", (fid,)).fetchone())


def convert_feed_item_to_incident(feed_item_id: int, incident_payload: dict[str, Any], admin_id: int, admin_username: str) -> dict[str, Any]:
    """Workflow G: Convert a verified official feed item into a structured traffic incident."""
    db = get_db()
    item = db.execute(
        """
        SELECT fi.*, fs.organisation_name, fs.city_id
        FROM feed_items fi JOIN feed_sources fs ON fs.id = fi.source_id
        WHERE fi.id = ?
        """,
        (feed_item_id,),
    ).fetchone()
    if not item:
        raise ValueError("Feed item not found.")
    merged = dict(incident_payload)
    merged.setdefault("city_id", item["city_id"])
    merged.setdefault("source_name", item["organisation_name"])
    merged.setdefault("source_url", item["canonical_post_url"])
    merged.setdefault("description", item["permitted_preview"])
    return create_incident(merged, admin_id=admin_id, admin_username=admin_username)

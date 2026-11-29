"""Official Traffic Feed provider adapter (RSS/Atom, official APIs, and verified portal links; zero fabrication)."""
from __future__ import annotations

import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from typing import Any

from flask import current_app

from app.db import db_transaction, get_db, row_to_dict
from app.providers.base import http_get_json
from app.security import sanitize_text, validate_external_url


def refresh_rss_source(source_id: int) -> dict[str, Any]:
    """Fetch and sanitize permitted RSS/Atom items for a verified official source."""
    db = get_db()
    src = row_to_dict(db.execute("SELECT * FROM feed_sources WHERE id = ?", (source_id,)).fetchone())
    if not src:
        return {"ok": False, "error": "Feed source not found."}

    if src["integration_type"] not in {"rss", "atom"}:
        return {
            "ok": False,
            "error": (
                f"Source uses '{src['integration_type']}' integration; automatic fetching requires an official API "
                "credential or RSS/Atom endpoint."
            ),
        }

    valid, safe_url = validate_external_url(src.get("configuration_reference") or src["account_url"], allow_empty=False)
    if not valid:
        return {"ok": False, "error": f"Blocked feed URL: {safe_url}"}

    ok, raw_xml, err = http_get_json(safe_url, timeout=6.0)
    now_iso = datetime.now(timezone.utc).isoformat()
    if not ok or not isinstance(raw_xml, str):
        with db_transaction(db):
            db.execute("UPDATE feed_sources SET last_status = ? WHERE id = ?", (f"unavailable: {err}", source_id))
        return {"ok": False, "error": err or "Feed unavailable."}

    try:
        root = ET.fromstring(raw_xml)
    except ET.ParseError as exc:
        return {"ok": False, "error": f"Invalid RSS/Atom XML: {exc}"}

    inserted = 0
    items = root.findall(".//item") or root.findall(".//{http://www.w3.org/2005/Atom}entry")
    with db_transaction(db):
        for item in items[:20]:
            title = sanitize_text(item.findtext("title") or item.findtext("{http://www.w3.org/2005/Atom}title") or "", 300)
            desc = sanitize_text(item.findtext("description") or item.findtext("{http://www.w3.org/2005/Atom}summary") or "", 500)
            link = item.findtext("link") or ""
            if not link:
                link_el = item.find("{http://www.w3.org/2005/Atom}link")
                if link_el is not None:
                    link = link_el.attrib.get("href", "")
            ok_link, safe_link = validate_external_url(link, allow_empty=False)
            if not ok_link:
                continue
            pub_dt = sanitize_text(item.findtext("pubDate") or item.findtext("{http://www.w3.org/2005/Atom}updated") or now_iso, 80)
            preview = f"{title}: {desc}".strip(": ")
            db.execute(
                """
                INSERT OR IGNORE INTO feed_items
                (source_id, external_post_id, canonical_post_url, publication_datetime, permitted_preview, traffic_category, retrieval_datetime, availability_status)
                VALUES (?, ?, ?, ?, ?, ?, ?, 'available')
                """,
                (source_id, safe_link, safe_link, pub_dt, preview[:500], src["category"], now_iso),
            )
            inserted += 1

        db.execute(
            "UPDATE feed_sources SET last_successful_refresh = ?, last_status = 'ok' WHERE id = ?",
            (now_iso, source_id),
        )
    return {"ok": True, "inserted": inserted, "refreshed_at": now_iso}


def get_platform_access_status() -> dict[str, Any]:
    """Report truthfully which social/feed integrations have active credentials."""
    has_x = bool(current_app.config.get("X_BEARER_TOKEN"))
    has_social = bool(current_app.config.get("SOCIAL_FEED_API_KEY"))
    return {
        "x_api_configured": has_x,
        "social_api_configured": has_social,
        "rss_supported": True,
        "curated_official_links_supported": True,
        "note": (
            "External social networks (X, Instagram, Facebook) require official developer API keys or approved embeds; "
            "TraffiQ never scrapes authenticated social pages or fabricates posts."
        ),
    }

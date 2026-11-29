"""City registry and location lookup service."""
from __future__ import annotations

from typing import Any

from app.db import get_db, row_to_dict


def list_cities(include_inactive: bool = False) -> list[dict[str, Any]]:
    db = get_db()
    sql = "SELECT * FROM cities"
    if not include_inactive:
        sql += " WHERE availability_status = 'active'"
    sql += " ORDER BY CASE WHEN id = 'bengaluru' THEN 0 ELSE 1 END, name ASC"
    rows = db.execute(sql).fetchall()
    return [row_to_dict(r, ("capabilities_json",)) for r in rows]


def get_city(city_id: str) -> dict[str, Any] | None:
    db = get_db()
    row = db.execute("SELECT * FROM cities WHERE id = ?", (city_id,)).fetchone()
    return row_to_dict(row, ("capabilities_json",))


def get_city_locations(city_id: str, limit: int = 200) -> list[dict[str, Any]]:
    db = get_db()
    rows = db.execute(
        """
        SELECT id, city_id, dataset_location_id, name, road_name, location_type,
               latitude, longitude, coordinate_source, prediction_supported
        FROM traffic_locations
        WHERE city_id = ?
        ORDER BY name ASC, road_name ASC
        LIMIT ?
        """,
        (city_id, limit),
    ).fetchall()
    return [dict(r) for r in rows]


def get_city_dataset_info(city_id: str) -> list[dict[str, Any]]:
    db = get_db()
    rows = db.execute(
        "SELECT * FROM datasets WHERE city_id = ? ORDER BY created_at DESC",
        (city_id,),
    ).fetchall()
    return [row_to_dict(r, ("schema_mapping_json", "quality_report_json")) for r in rows]

"""SQLite database layer with normalized relational schema, indexes, and parameterized helpers."""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from flask import current_app, g


SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS cities (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    region TEXT NOT NULL,
    country TEXT NOT NULL DEFAULT 'India',
    timezone TEXT NOT NULL DEFAULT 'Asia/Kolkata',
    center_lat REAL NOT NULL,
    center_lon REAL NOT NULL,
    default_zoom INTEGER NOT NULL DEFAULT 12,
    geographic_boundary TEXT,
    holiday_region TEXT NOT NULL,
    capabilities_json TEXT NOT NULL,
    availability_status TEXT NOT NULL DEFAULT 'active',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS datasets (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    city_id TEXT NOT NULL REFERENCES cities(id) ON DELETE CASCADE,
    filename TEXT NOT NULL,
    source_name TEXT NOT NULL,
    source_url TEXT,
    version TEXT NOT NULL,
    schema_mapping_json TEXT,
    temporal_coverage TEXT,
    quality_report_json TEXT,
    validation_status TEXT NOT NULL DEFAULT 'validated',
    created_at TEXT NOT NULL,
    UNIQUE(city_id, filename, version)
);

CREATE TABLE IF NOT EXISTS traffic_locations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    city_id TEXT NOT NULL REFERENCES cities(id) ON DELETE CASCADE,
    dataset_location_id TEXT NOT NULL,
    name TEXT NOT NULL,
    road_name TEXT,
    location_type TEXT NOT NULL,
    latitude REAL NOT NULL,
    longitude REAL NOT NULL,
    coordinate_source TEXT NOT NULL,
    prediction_supported INTEGER NOT NULL DEFAULT 1,
    UNIQUE(city_id, dataset_location_id, name, road_name)
);

CREATE INDEX IF NOT EXISTS idx_locations_city ON traffic_locations(city_id);

CREATE TABLE IF NOT EXISTS model_metadata (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    city_id TEXT NOT NULL REFERENCES cities(id) ON DELETE CASCADE,
    dataset_id INTEGER REFERENCES datasets(id) ON DELETE SET NULL,
    model_key TEXT NOT NULL,
    model_name TEXT NOT NULL,
    version TEXT NOT NULL,
    target_definition TEXT NOT NULL,
    feature_schema_json TEXT NOT NULL,
    evaluation_metrics_json TEXT NOT NULL,
    forecast_horizon TEXT NOT NULL,
    supported_locations_json TEXT,
    training_date TEXT NOT NULL,
    activation_status TEXT NOT NULL DEFAULT 'active',
    UNIQUE(city_id, model_key, version)
);

CREATE INDEX IF NOT EXISTS idx_models_city_status ON model_metadata(city_id, activation_status);

CREATE TABLE IF NOT EXISTS traffic_incidents (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    city_id TEXT NOT NULL REFERENCES cities(id) ON DELETE CASCADE,
    location_id INTEGER REFERENCES traffic_locations(id) ON DELETE SET NULL,
    title TEXT NOT NULL,
    category TEXT NOT NULL,
    description TEXT NOT NULL,
    affected_area TEXT NOT NULL,
    affected_road TEXT,
    latitude REAL,
    longitude REAL,
    affected_geometry TEXT,
    severity TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'draft',
    start_datetime TEXT NOT NULL,
    end_datetime TEXT,
    source_name TEXT NOT NULL,
    source_url TEXT,
    verification_status TEXT NOT NULL DEFAULT 'verified',
    diversion_details TEXT,
    is_accident_blackspot INTEGER NOT NULL DEFAULT 0,
    created_by INTEGER REFERENCES admin_users(id) ON DELETE SET NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    published_at TEXT
);

CREATE INDEX IF NOT EXISTS idx_incidents_city_status ON traffic_incidents(city_id, status);

CREATE TABLE IF NOT EXISTS holidays (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    region TEXT NOT NULL,
    holiday_name TEXT NOT NULL,
    holiday_date TEXT NOT NULL,
    category TEXT NOT NULL,
    source TEXT NOT NULL,
    verification_status TEXT NOT NULL DEFAULT 'verified',
    UNIQUE(region, holiday_date, holiday_name)
);

CREATE INDEX IF NOT EXISTS idx_holidays_region_date ON holidays(region, holiday_date);

CREATE TABLE IF NOT EXISTS public_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    city_id TEXT NOT NULL REFERENCES cities(id) ON DELETE CASCADE,
    location_id INTEGER REFERENCES traffic_locations(id) ON DELETE SET NULL,
    event_name TEXT NOT NULL,
    description TEXT,
    affected_area TEXT,
    start_datetime TEXT NOT NULL,
    end_datetime TEXT NOT NULL,
    source_url TEXT,
    status TEXT NOT NULL DEFAULT 'scheduled'
);

CREATE TABLE IF NOT EXISTS feed_sources (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    city_id TEXT NOT NULL REFERENCES cities(id) ON DELETE CASCADE,
    organisation_name TEXT NOT NULL,
    platform TEXT NOT NULL,
    account_url TEXT NOT NULL,
    verified_handle TEXT,
    integration_type TEXT NOT NULL,
    configuration_reference TEXT,
    category TEXT NOT NULL DEFAULT 'Traffic Police',
    attribution TEXT,
    enabled INTEGER NOT NULL DEFAULT 1,
    last_successful_refresh TEXT,
    last_status TEXT DEFAULT 'configured',
    UNIQUE(city_id, organisation_name, platform)
);

CREATE TABLE IF NOT EXISTS feed_items (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_id INTEGER NOT NULL REFERENCES feed_sources(id) ON DELETE CASCADE,
    external_post_id TEXT,
    canonical_post_url TEXT NOT NULL,
    publication_datetime TEXT NOT NULL,
    permitted_preview TEXT NOT NULL,
    permitted_media_reference TEXT,
    traffic_category TEXT DEFAULT 'Advisory',
    retrieval_datetime TEXT NOT NULL,
    availability_status TEXT NOT NULL DEFAULT 'available',
    UNIQUE(source_id, canonical_post_url)
);

CREATE INDEX IF NOT EXISTS idx_feed_items_source ON feed_items(source_id, publication_datetime);

CREATE TABLE IF NOT EXISTS admin_users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT NOT NULL UNIQUE,
    email TEXT NOT NULL UNIQUE,
    password_hash TEXT NOT NULL,
    role TEXT NOT NULL DEFAULT 'admin',
    active INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL,
    last_login TEXT
);

CREATE TABLE IF NOT EXISTS admin_audit_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    admin_user_id INTEGER REFERENCES admin_users(id) ON DELETE SET NULL,
    admin_username TEXT,
    action TEXT NOT NULL,
    entity_type TEXT NOT NULL,
    entity_id TEXT,
    change_summary TEXT NOT NULL,
    outcome TEXT NOT NULL DEFAULT 'success',
    timestamp TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_audit_time ON admin_audit_log(timestamp DESC);
"""


def get_db_path() -> Path:
    return Path(current_app.config["DATABASE_PATH"])


def connect_db(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), detect_types=sqlite3.PARSE_DECLTYPES)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def get_db() -> sqlite3.Connection:
    if "db" not in g:
        g.db = connect_db(get_db_path())
    return g.db


def close_db(_exc: BaseException | None = None) -> None:
    db = g.pop("db", None)
    if db is not None:
        db.close()


def init_db(db_path: Path) -> None:
    conn = connect_db(db_path)
    try:
        conn.executescript(SCHEMA_SQL)
        # Safe additive migrations for existing databases
        cols = {r["name"] for r in conn.execute("PRAGMA table_info(traffic_incidents)").fetchall()}
        if "image_path" not in cols:
            conn.execute("ALTER TABLE traffic_incidents ADD COLUMN image_path TEXT")
        if "recommended_alt_route" not in cols:
            conn.execute("ALTER TABLE traffic_incidents ADD COLUMN recommended_alt_route TEXT")
        if "expiry_cleanup_eligible" not in cols:
            conn.execute("ALTER TABLE traffic_incidents ADD COLUMN expiry_cleanup_eligible INTEGER NOT NULL DEFAULT 1")
        conn.commit()
    finally:
        conn.close()


@contextmanager
def db_transaction(conn: sqlite3.Connection | None = None) -> Iterator[sqlite3.Connection]:
    c = conn or get_db()
    try:
        yield c
        c.commit()
    except Exception:
        c.rollback()
        raise


def row_to_dict(row: sqlite3.Row | None, json_fields: tuple[str, ...] = ()) -> dict[str, Any] | None:
    if row is None:
        return None
    d = dict(row)
    for jf in json_fields:
        if jf in d and isinstance(d[jf], str):
            try:
                d[jf] = json.loads(d[jf])
            except json.JSONDecodeError:
                pass
    return d

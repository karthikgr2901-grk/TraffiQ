"""TraffiQ server-side configuration (never exposes secrets to client JS)."""
from __future__ import annotations

import os
import secrets
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent
INSTANCE_DIR = BASE_DIR / "instance"
DATA_DIR = BASE_DIR / "Data"
ARTIFACTS_DIR = BASE_DIR / "ml" / "artifacts"


def _load_dotenv(env_path: Path) -> None:
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        os.environ.setdefault(k, v)


def _get_or_create_instance_secret(filename: str) -> str:
    INSTANCE_DIR.mkdir(parents=True, exist_ok=True)
    path = INSTANCE_DIR / filename
    if path.exists():
        val = path.read_text(encoding="utf-8").strip()
        if len(val) >= 24:
            return val
    token = secrets.token_urlsafe(32)
    path.write_text(token, encoding="utf-8")
    return token


_load_dotenv(BASE_DIR / ".env")


class Config:
    SECRET_KEY = os.environ.get("SECRET_KEY") or _get_or_create_instance_secret("flask_secret.key")
    DATABASE_PATH = Path(os.environ.get("TRAFFIQ_DB_PATH") or (INSTANCE_DIR / "traffiq.db"))
    APP_TIMEZONE = os.environ.get("APP_TIMEZONE", "Asia/Kolkata")
    MAX_CONTENT_LENGTH = 25 * 1024 * 1024  # 25 MB upload guard
    MAX_NEWS_IMAGE_BYTES = int(os.environ.get("MAX_NEWS_IMAGE_BYTES", str(5 * 1024 * 1024)))
    NEWS_UPLOAD_DIR = BASE_DIR / "app" / "static" / "uploads" / "news"

    # Session security
    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = "Lax"
    SESSION_COOKIE_SECURE = os.environ.get("SESSION_COOKIE_SECURE", "false").lower() == "true"

    # External provider adapters (all configurable via environment variables)
    MAP_PROVIDER = os.environ.get("MAP_PROVIDER", "leaflet_osm").lower()
    GOOGLE_MAPS_BROWSER_KEY = os.environ.get("GOOGLE_MAPS_BROWSER_KEY", "").strip()
    GOOGLE_MAPS_SERVER_KEY = os.environ.get("GOOGLE_MAPS_SERVER_KEY", "").strip()
    MAP_TILE_URL = os.environ.get("MAP_TILE_URL", "https://tile.openstreetmap.org/{z}/{x}/{y}.png")
    MAP_TILE_ATTRIBUTION = os.environ.get("MAP_TILE_ATTRIBUTION", "&copy; OpenStreetMap contributors")

    GEOCODING_API_URL = os.environ.get("GEOCODING_API_URL", "https://nominatim.openstreetmap.org/search")
    PHOTON_GEOCODER_URL = os.environ.get("PHOTON_GEOCODER_URL", "https://photon.komoot.io")
    GEOCODING_PROVIDER = os.environ.get("GEOCODING_PROVIDER", "photon").lower()
    GEOCODING_API_KEY = os.environ.get("GEOCODING_API_KEY", "")
    GEOCODING_USER_AGENT = os.environ.get("GEOCODING_USER_AGENT", "TraffiQ-Mobility-Platform/1.0")
    METRO_MAX_WALK_KM = float(os.environ.get("METRO_MAX_WALK_KM", "2.0"))

    ROAD_ROUTING_API_URL = os.environ.get("ROAD_ROUTING_API_URL", "https://routing.openstreetmap.de")
    ROAD_ROUTING_API_KEY = os.environ.get("ROAD_ROUTING_API_KEY", "")
    ROAD_ROUTING_PROVIDER = os.environ.get("ROAD_ROUTING_PROVIDER", "osrm_multimode")

    TRANSIT_ROUTING_API_URL = os.environ.get("TRANSIT_ROUTING_API_URL", "")
    TRANSIT_GTFS_DIR = Path(os.environ.get("TRANSIT_GTFS_DIR") or (DATA_DIR / "transit"))

    SOCIAL_FEED_API_KEY = os.environ.get("SOCIAL_FEED_API_KEY", "")
    X_BEARER_TOKEN = os.environ.get("X_BEARER_TOKEN", "")

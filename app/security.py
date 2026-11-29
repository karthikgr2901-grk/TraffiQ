"""Security controls: password hashing, CSRF protection, rate limiting, SSRF & XSS validation."""
from __future__ import annotations

import hmac
import html
import ipaddress
import secrets
import socket
import time
from collections import defaultdict, deque
from functools import wraps
from typing import Callable
from urllib.parse import urlparse

from flask import current_app, jsonify, request, session
from werkzeug.security import check_password_hash, generate_password_hash


# In-memory sliding window login rate limiter (per IP + username)
_LOGIN_ATTEMPTS: dict[str, deque[float]] = defaultdict(deque)
RATE_LIMIT_MAX_ATTEMPTS = 5
RATE_LIMIT_WINDOW_SEC = 300


def hash_password(password: str) -> str:
    return generate_password_hash(password, method="scrypt")


def verify_password(password_hash: str, password: str) -> bool:
    return check_password_hash(password_hash, password)


def verify_enrollment_key(provided_key: str) -> bool:
    expected = current_app.config.get("ADMIN_ENROLLMENT_SECRET", "")
    if not expected or not provided_key:
        return False
    return hmac.compare_digest(expected.encode("utf-8"), provided_key.encode("utf-8"))


def get_csrf_token() -> str:
    token = session.get("_csrf_token")
    if not token:
        token = secrets.token_urlsafe(32)
        session["_csrf_token"] = token
    return token


def validate_csrf() -> bool:
    session_token = session.get("_csrf_token")
    if not session_token:
        return False
    req_token = (
        request.headers.get("X-CSRF-Token")
        or (request.get_json(silent=True) or {}).get("csrf_token")
        or request.form.get("csrf_token")
        or ""
    )
    return hmac.compare_digest(str(session_token), str(req_token))


def csrf_protected(fn: Callable) -> Callable:
    @wraps(fn)
    def wrapper(*args, **kwargs):
        if request.method in {"POST", "PUT", "PATCH", "DELETE"}:
            if not validate_csrf():
                return jsonify({"error": "Invalid or missing CSRF token."}), 403
        return fn(*args, **kwargs)

    return wrapper


def admin_required(fn: Callable) -> Callable:
    @wraps(fn)
    def wrapper(*args, **kwargs):
        admin_id = session.get("admin_user_id")
        if not admin_id:
            return jsonify({"error": "Administrator authentication required."}), 401
        return fn(*args, **kwargs)

    return wrapper


def check_login_rate_limit(identifier: str) -> tuple[bool, int]:
    """Return (allowed, retry_after_seconds)."""
    now = time.monotonic()
    q = _LOGIN_ATTEMPTS[identifier]
    while q and now - q[0] > RATE_LIMIT_WINDOW_SEC:
        q.popleft()
    if len(q) >= RATE_LIMIT_MAX_ATTEMPTS:
        retry_after = int(RATE_LIMIT_WINDOW_SEC - (now - q[0])) + 1
        return False, max(retry_after, 1)
    return True, 0


def record_failed_login(identifier: str) -> None:
    _LOGIN_ATTEMPTS[identifier].append(time.monotonic())


def clear_failed_logins(identifier: str) -> None:
    _LOGIN_ATTEMPTS.pop(identifier, None)


def sanitize_text(value: str | None, max_len: int = 2000) -> str:
    """Escape HTML/script payloads and trim untrusted third-party or user text."""
    if value is None:
        return ""
    cleaned = str(value).strip()[:max_len]
    return html.escape(cleaned, quote=True)


def validate_external_url(url: str | None, allow_empty: bool = True) -> tuple[bool, str]:
    """Validate an external URL against SSRF risks (blocks private, loopback, link-local, non-http/s)."""
    if not url or not str(url).strip():
        return (True, "") if allow_empty else (False, "URL is required.")
    raw = str(url).strip()
    try:
        parsed = urlparse(raw)
    except Exception:
        return False, "Malformed URL."
    if parsed.scheme not in {"http", "https"}:
        return False, "Only http and https URLs are permitted."
    host = (parsed.hostname or "").lower()
    if not host or host in {"localhost", "127.0.0.1", "0.0.0.0", "::1"}:
        return False, "Localhost and loopback addresses are blocked for SSRF protection."

    # Reject literal private/link-local IP addresses
    try:
        ip = ipaddress.ip_address(host)
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
            return False, "Private or internal IP addresses are blocked."
    except ValueError:
        # Hostname: optionally check DNS only if resolvable without blocking offline
        try:
            resolved = socket.gethostbyname(host)
            ip = ipaddress.ip_address(resolved)
            if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved:
                return False, "Target hostname resolves to a restricted internal IP."
        except OSError:
            # Offline/DNS unavailable: allow valid public domain format while checking obvious local suffixes
            if host.endswith((".local", ".internal", ".localhost")):
                return False, "Internal domain suffixes are blocked."
    return True, raw

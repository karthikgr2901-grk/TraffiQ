"""Shared HTTP helper with timeouts, User-Agent, and safe error handling."""
from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any


def http_get_json(url: str, headers: dict[str, str] | None = None, timeout: float = 6.0) -> tuple[bool, Any, str | None]:
    """Perform a safe HTTP GET returning (ok, parsed_json_or_text, error_message)."""
    req = urllib.request.Request(url, headers=headers or {"User-Agent": "TraffiQ-Mobility-Platform/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            ctype = resp.headers.get("Content-Type", "")
            if "json" in ctype or raw.lstrip().startswith(("{", "[")):
                return True, json.loads(raw), None
            return True, raw, None
    except urllib.error.HTTPError as exc:
        return False, None, f"Upstream HTTP {exc.code}: {exc.reason}"
    except urllib.error.URLError as exc:
        return False, None, f"Network unreachable: {exc.reason}"
    except TimeoutError:
        return False, None, "External provider timed out."
    except Exception as exc:
        return False, None, f"Provider error: {exc}"

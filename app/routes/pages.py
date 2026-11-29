"""HTML Page routes serving all 17 required TraffiQ pages."""
from __future__ import annotations

from flask import Blueprint, redirect, render_template, session, url_for

from app.security import get_csrf_token
from app.services.admin_service import has_admin_account
from app.services.city_service import list_cities


pages_bp = Blueprint("pages", __name__)


def _common_ctx(active_page: str, page_title: str) -> dict:
    return {
        "active_page": active_page,
        "page_title": page_title,
        "cities": list_cities(),
        "csrf_token": get_csrf_token(),
        "is_admin": bool(session.get("admin_user_id")),
        "admin_username": session.get("admin_username"),
    }


@pages_bp.get("/")
def overview():
    return render_template("overview.html", **_common_ctx("overview", "Operational Overview"))


@pages_bp.get("/map")
def traffic_map():
    return render_template("map.html", **_common_ctx("map", "Traffic Map"))


@pages_bp.get("/prediction")
def prediction():
    return render_template("prediction.html", **_common_ctx("prediction", "Traffic Prediction"))


@pages_bp.get("/journey")
def journey():
    return render_template("journey.html", **_common_ctx("journey", "Multimodal Journey Planner"))


@pages_bp.get("/peak-hours")
def peak_hours():
    return render_template("peak_hours.html", **_common_ctx("peak_hours", "Peak Hours & Best Time"))


@pages_bp.get("/calendar")
def traffic_calendar():
    return render_template("calendar.html", **_common_ctx("calendar", "Traffic Calendar"))


@pages_bp.get("/feed")
def traffic_feed():
    return render_template("feed.html", **_common_ctx("feed", "Official Traffic Feed"))


@pages_bp.get("/news")
def traffic_news():
    return render_template("news.html", **_common_ctx("news", "Traffic News & Incident Alerts"))


@pages_bp.get("/analytics")
def analytics():
    return render_template("analytics.html", **_common_ctx("analytics", "Traffic Analytics"))


@pages_bp.get("/advisor")
def advisor():
    return render_template("advisor.html", **_common_ctx("advisor", "AI Traffic Advisor"))


@pages_bp.get("/management")
def management():
    return render_template("management.html", **_common_ctx("management", "Traffic Management Dashboard"))


@pages_bp.get("/models")
def models_info():
    return render_template("models_info.html", **_common_ctx("models", "Data & Model Information"))


@pages_bp.get("/about")
def about():
    return render_template("about.html", **_common_ctx("about", "About TraffiQ"))


@pages_bp.get("/admin/login")
def admin_login_page():
    if session.get("admin_user_id"):
        return redirect(url_for("pages.admin_dashboard"))
    return render_template("admin/login.html", admin_exists=has_admin_account(), **_common_ctx("admin", "Administrator Access"))


@pages_bp.get("/admin")
def admin_dashboard():
    if not session.get("admin_user_id"):
        return redirect(url_for("pages.admin_login_page"))
    return render_template("admin/dashboard.html", **_common_ctx("admin", "Administrator Portal"))


@pages_bp.get("/privacy")
def privacy():
    return render_template("legal/privacy.html", **_common_ctx("privacy", "Privacy Policy"))


@pages_bp.get("/terms")
def terms():
    return render_template("legal/terms.html", **_common_ctx("terms", "Terms of Use"))

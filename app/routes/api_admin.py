"""Protected Administrator REST API endpoints (session auth, CSRF, rate limiting, audit logs)."""
from __future__ import annotations

from flask import Blueprint, jsonify, request, session

from app.providers.social import refresh_rss_source
from app.security import admin_required, csrf_protected, get_csrf_token
from app.services.admin_service import (
    add_holiday_record,
    add_or_update_city,
    admin_activate_or_rollback_model,
    authenticate_admin,
    enroll_admin,
    list_audit_logs,
    log_admin_action,
    validate_uploaded_city_dataset,
)
from app.services.city_service import list_cities
from app.services.feed_service import (
    add_curated_official_post,
    add_feed_source,
    convert_feed_item_to_incident,
    list_feed_sources,
)
from app.services.incident_service import (
    cleanup_expired_news,
    create_incident,
    delete_incident,
    list_incidents,
    update_incident,
    update_incident_status,
)


api_admin = Blueprint("api_admin", __name__, url_prefix="/api/admin")


@api_admin.get("/csrf")
def admin_csrf():
    return jsonify({"csrf_token": get_csrf_token()})


@api_admin.post("/enroll")
@csrf_protected
def admin_enroll():
    data = request.get_json(silent=True) or {}
    try:
        user = enroll_admin(
            username=str(data.get("username") or ""),
            email=str(data.get("email") or ""),
            password=str(data.get("password") or ""),
        )
        session["admin_user_id"] = user["id"]
        session["admin_username"] = user["username"]
        session["admin_role"] = user["role"]
        return jsonify({"ok": True, "admin": user}), 201
    except PermissionError as exc:
        return jsonify({"error": str(exc)}), 403
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400


@api_admin.post("/login")
@csrf_protected
def admin_login():
    data = request.get_json(silent=True) or {}
    ip = request.remote_addr or "unknown"
    try:
        user = authenticate_admin(
            username=str(data.get("username") or ""),
            password=str(data.get("password") or ""),
            client_ip=ip,
        )
        session["admin_user_id"] = user["id"]
        session["admin_username"] = user["username"]
        session["admin_role"] = user["role"]
        return jsonify({"ok": True, "admin": user})
    except PermissionError as exc:
        code = 429 if "Too many failed" in str(exc) else 401
        return jsonify({"error": str(exc)}), code


@api_admin.post("/logout")
@csrf_protected
@admin_required
def admin_logout():
    uid = session.get("admin_user_id")
    uname = session.get("admin_username", "admin")
    log_admin_action(uid, uname, "admin_logout", "session", str(uid), "Administrator signed out")
    session.pop("admin_user_id", None)
    session.pop("admin_username", None)
    session.pop("admin_role", None)
    return jsonify({"ok": True})


@api_admin.get("/me")
def admin_me():
    uid = session.get("admin_user_id")
    if not uid:
        return jsonify({"authenticated": False}), 401
    return jsonify({
        "authenticated": True,
        "admin": {
            "id": uid,
            "username": session.get("admin_username"),
            "role": session.get("admin_role"),
        },
    })


@api_admin.get("/overview")
@admin_required
def admin_overview():
    return jsonify({
        "cities": list_cities(include_inactive=True),
        "incidents": list_incidents(include_non_public=True, limit=100),
        "feed_sources": list_feed_sources(enabled_only=False),
        "audit_logs": list_audit_logs(limit=60),
    })


@api_admin.post("/cities")
@csrf_protected
@admin_required
def admin_save_city():
    data = request.get_json(silent=True) or {}
    try:
        c = add_or_update_city(data, session["admin_user_id"], session["admin_username"])
        return jsonify({"ok": True, "city": c})
    except (ValueError, TypeError) as exc:
        return jsonify({"error": str(exc)}), 400


@api_admin.post("/datasets/upload")
@csrf_protected
@admin_required
def admin_upload_dataset():
    city_id = str(request.form.get("city_id") or "").strip()
    file = request.files.get("file")
    if not city_id or not file or not file.filename:
        return jsonify({"error": "city_id and dataset file are required."}), 400
    try:
        res = validate_uploaded_city_dataset(
            city_id=city_id,
            filename=file.filename,
            file_bytes=file.read(),
            admin_id=session["admin_user_id"],
            admin_username=session["admin_username"],
        )
        return jsonify({"ok": True, "validation": res})
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400


@api_admin.post("/models/activate")
@csrf_protected
@admin_required
def admin_activate_model():
    data = request.get_json(silent=True) or {}
    try:
        meta = admin_activate_or_rollback_model(
            city_id=str(data.get("city_id") or ""),
            model_key=str(data.get("model_key") or ""),
            version=str(data.get("version") or ""),
            admin_id=session["admin_user_id"],
            admin_username=session["admin_username"],
        )
        return jsonify({"ok": True, "model": meta})
    except (FileNotFoundError, KeyError, ValueError) as exc:
        return jsonify({"error": str(exc)}), 400


@api_admin.post("/news")
@api_admin.post("/incidents")
@csrf_protected
@admin_required
def admin_create_incident():
    if request.content_type and "multipart/form-data" in request.content_type:
        data = request.form.to_dict()
        image_file = request.files.get("image")
    else:
        data = request.get_json(silent=True) or {}
        image_file = None
    data.setdefault("city_id", "bengaluru")
    if not str(data.get("city_id") or "").strip():
        data["city_id"] = "bengaluru"
    try:
        inc = create_incident(data, session["admin_user_id"], session["admin_username"], image_file=image_file)
        return jsonify({"ok": True, "incident": inc}), 201
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400


@api_admin.put("/news/<int:inc_id>")
@csrf_protected
@admin_required
def admin_update_news(inc_id: int):
    if request.content_type and "multipart/form-data" in request.content_type:
        data = request.form.to_dict()
        image_file = request.files.get("image")
    else:
        data = request.get_json(silent=True) or {}
        image_file = None
    data.setdefault("city_id", "bengaluru")
    if not str(data.get("city_id") or "").strip():
        data["city_id"] = "bengaluru"
    try:
        inc = update_incident(inc_id, data, session["admin_user_id"], session["admin_username"], image_file=image_file)
        return jsonify({"ok": True, "incident": inc})
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400


@api_admin.delete("/news/<int:inc_id>")
@csrf_protected
@admin_required
def admin_delete_news(inc_id: int):
    try:
        delete_incident(inc_id, session["admin_user_id"], session["admin_username"])
        return jsonify({"ok": True})
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400


@api_admin.post("/news/cleanup")
@csrf_protected
@admin_required
def admin_cleanup_news():
    res = cleanup_expired_news()
    return jsonify({"ok": True, **res})


@api_admin.patch("/incidents/<int:inc_id>/status")
@csrf_protected
@admin_required
def admin_incident_status(inc_id: int):
    data = request.get_json(silent=True) or {}
    new_status = str(data.get("status") or "").strip()
    try:
        inc = update_incident_status(inc_id, new_status, session["admin_user_id"], session["admin_username"])
        return jsonify({"ok": True, "incident": inc})
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400


@api_admin.post("/feed/sources")
@csrf_protected
@admin_required
def admin_add_feed_source():
    data = request.get_json(silent=True) or {}
    try:
        src = add_feed_source(data, session["admin_user_id"], session["admin_username"])
        return jsonify({"ok": True, "source": src}), 201
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400


@api_admin.post("/feed/sources/<int:source_id>/refresh")
@csrf_protected
@admin_required
def admin_refresh_feed(source_id: int):
    res = refresh_rss_source(source_id)
    return jsonify(res), (200 if res.get("ok") else 400)


@api_admin.post("/feed/items")
@csrf_protected
@admin_required
def admin_curate_feed_item():
    data = request.get_json(silent=True) or {}
    try:
        item = add_curated_official_post(data, session["admin_user_id"], session["admin_username"])
        return jsonify({"ok": True, "item": item}), 201
    except (ValueError, TypeError) as exc:
        return jsonify({"error": str(exc)}), 400


@api_admin.post("/feed/items/<int:item_id>/convert-incident")
@csrf_protected
@admin_required
def admin_convert_feed(item_id: int):
    data = request.get_json(silent=True) or {}
    try:
        inc = convert_feed_item_to_incident(item_id, data, session["admin_user_id"], session["admin_username"])
        return jsonify({"ok": True, "incident": inc}), 201
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400


@api_admin.post("/holidays")
@csrf_protected
@admin_required
def admin_add_holiday():
    data = request.get_json(silent=True) or {}
    try:
        hol = add_holiday_record(data, session["admin_user_id"], session["admin_username"])
        return jsonify({"ok": True, "holiday": hol}), 201
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400


@api_admin.get("/audit-logs")
@admin_required
def admin_audit_logs():
    return jsonify({"audit_logs": list_audit_logs(limit=100)})

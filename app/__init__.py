"""TraffiQ Flask application factory."""
from __future__ import annotations

from pathlib import Path
from flask import Flask, jsonify

from app.config import Config
from app.db import close_db
from app.routes.api_admin import api_admin
from app.routes.api_mobility import api_mobility
from app.routes.api_public import api_public
from app.routes.pages import pages_bp
from app.seed import seed_database


def create_app(test_config: dict | None = None) -> Flask:
    app = Flask(__name__, template_folder="templates", static_folder="static")
    app.config.from_object(Config)
    if test_config:
        app.config.update(test_config)

    db_path = Path(app.config["DATABASE_PATH"])
    seed_database(db_path)

    app.teardown_appcontext(close_db)
    app.register_blueprint(pages_bp)
    app.register_blueprint(api_public)
    app.register_blueprint(api_mobility)
    app.register_blueprint(api_admin)

    @app.errorhandler(404)
    def not_found(_err):
        return jsonify({"error": "Resource not found."}), 404

    @app.errorhandler(500)
    def internal_error(_err):
        return jsonify({"error": "Internal server error."}), 500

    return app

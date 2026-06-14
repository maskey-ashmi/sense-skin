from flask_sqlalchemy import SQLAlchemy
from flask_bcrypt import Bcrypt
from flask_login import LoginManager
from flask import jsonify, request

db = SQLAlchemy()
bcrypt = Bcrypt()
login_manager = LoginManager()


def init_extensions(app):
    """Initialize Flask extensions with the app."""
    db.init_app(app)
    bcrypt.init_app(app)
    login_manager.init_app(app)

    login_manager.login_view = "auth.login"
    login_manager.login_message_category = "info"

    @login_manager.unauthorized_handler
    def _unauthorized():
        # For AJAX/API calls, return JSON instead of redirecting to HTML login page.
        if request.headers.get("X-Requested-With") == "XMLHttpRequest" or request.path.startswith("/api/"):
            return jsonify({"error": "Session expired. Please log in again."}), 401
        return None


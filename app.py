import os

from flask import Flask, session
from sqlalchemy.exc import SQLAlchemyError

from config import config_by_name
from database.db import bcrypt, init_extensions, db
from database import user_models, doctor_models  # noqa: F401
from database.doctor_models import Doctor
from database.user_models import User
from routes.auth_routes import auth_bp
from routes.main_routes import main_bp
from routes.prediction_routes import prediction_bp
from routes.admin_routes import admin_bp


DEFAULT_DOCTORS = [
    {
        "name": "Dr. Maya Sharma",
        "specialization": "Dermatologist",
        "location": "Kathmandu Skin Center",
        "experience_years": 11,
        "rating": 4.9,
    },
    {
        "name": "Dr. Aarav Singh",
        "specialization": "Acne Specialist",
        "location": "City Care Clinic",
        "experience_years": 8,
        "rating": 4.8,
    },
    {
        "name": "Dr. Nisha Karki",
        "specialization": "Skin and Laser Specialist",
        "location": "Glow Derm Studio",
        "experience_years": 9,
        "rating": 4.7,
    },
]


def seed_default_doctors():
    if Doctor.query.count() > 0:
        return

    try:
        for doctor_data in DEFAULT_DOCTORS:
            db.session.add(Doctor(**doctor_data))
        db.session.commit()
    except SQLAlchemyError:
        db.session.rollback()


def seed_default_admin():
    admin_email = os.environ.get("ADMIN_EMAIL", "admin@skinsense.ai")
    admin_password = os.environ.get("ADMIN_PASSWORD", "admin123")

    existing_admin = User.query.filter(
        (User.role == "admin") | (User.email == admin_email)
    ).first()
    if existing_admin is not None:
        return

    admin_user = User(
        name="SkinSense Admin",
        email=admin_email,
        password_hash=bcrypt.generate_password_hash(admin_password).decode("utf-8"),
        age=30,
        skin_type="combination",
        role="admin",
    )
    try:
        db.session.add(admin_user)
        db.session.commit()
    except SQLAlchemyError:
        db.session.rollback()


def create_app(config_name: str | None = None) -> Flask:
    if config_name is None:
        config_name = os.environ.get("FLASK_CONFIG", "development")

    app = Flask(__name__)
    app.config.from_object(config_by_name[config_name])

    # Enhanced session configuration
    app.config.update(
        PERMANENT_SESSION_LIFETIME=3600,  # 1 hour
        SESSION_COOKIE_HTTPONLY=True,
        SESSION_COOKIE_SAMESITE='Lax',
        SESSION_COOKIE_SECURE=False,  # Set to False for HTTP in development
    )

    # Ensure upload folder exists
    os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)

    # Init extensions and database
    init_extensions(app)

    with app.app_context():
        db.create_all()
        seed_default_doctors()
        seed_default_admin()

    # Register blueprints
    app.register_blueprint(auth_bp)
    app.register_blueprint(main_bp)
    app.register_blueprint(prediction_bp)
    app.register_blueprint(admin_bp)

    # Session management
    @app.before_request
    def make_session_permanent():
        session.permanent = True

    return app


if __name__ == "__main__":
    app = create_app()
    app.run(debug=True, port=5000)

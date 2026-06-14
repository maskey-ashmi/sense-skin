import os
from pathlib import Path
import pymysql

pymysql.install_as_MySQLdb()


class Config:
    """Base Flask configuration."""

    # SECURITY
    SECRET_KEY = os.environ.get("SECRET_KEY", "change-this-secret-key")
    
    # SESSION SETTINGS
    PERMANENT_SESSION_LIFETIME = 3600  # 1 hour in seconds
    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = 'Lax'

    # DATABASE (MySQL)
    DB_USER = os.environ.get("DB_USER", "root")
    DB_PASSWORD = os.environ.get("DB_PASSWORD", "root")
    DB_HOST = os.environ.get("DB_HOST", "localhost")
    DB_PORT = os.environ.get("DB_PORT", "3306")
    DB_NAME = os.environ.get("DB_NAME", "skin_analysis")
    DATABASE_URL = os.environ.get("DATABASE_URL")

    BASE_DIR = Path(__file__).resolve().parent
    
    # Use MySQL instead of SQLite
    SQLALCHEMY_DATABASE_URI = DATABASE_URL or f"mysql+pymysql://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}"
    SQLALCHEMY_TRACK_MODIFICATIONS = False
    SQLALCHEMY_ENGINE_OPTIONS = {
        "pool_pre_ping": True,
        "pool_recycle": 3600,
    }

    # FILE UPLOADS
    UPLOAD_FOLDER = str(BASE_DIR / "static" / "uploads")
    MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 16 MB
    APP_TIMEZONE = os.environ.get("APP_TIMEZONE", "Asia/Kathmandu")


class DevelopmentConfig(Config):
    DEBUG = True


class ProductionConfig(Config):
    DEBUG = False
    SESSION_COOKIE_SECURE = True


config_by_name = {
    "development": DevelopmentConfig,
    "production": ProductionConfig,
}


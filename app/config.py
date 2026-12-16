"""Application configuration.

All secrets come from environment variables (see .env.example).
"""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
INSTANCE_DIR = BASE_DIR / "instance"


def _bool(name, default=False):
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


class Config:
    SECRET_KEY = os.environ.get("SECRET_KEY", "dev-only-change-me")
    SQLALCHEMY_DATABASE_URI = os.environ.get(
        "DATABASE_URL", f"sqlite:///{INSTANCE_DIR / 'smartfood.db'}"
    )
    SQLALCHEMY_TRACK_MODIFICATIONS = False

    # Uploads are stored OUTSIDE the static folder and served through an
    # authenticated route that checks ownership.
    UPLOAD_DIR = Path(os.environ.get("UPLOAD_DIR", INSTANCE_DIR / "uploads"))
    MAX_CONTENT_LENGTH = int(os.environ.get("MAX_UPLOAD_MB", "10")) * 1024 * 1024
    ALLOWED_IMAGE_EXTENSIONS = {"jpg", "jpeg", "png"}
    MAX_IMAGE_PIXELS_SIDE = 6000
    MIN_IMAGE_PIXELS_SIDE = 32

    # Session / cookie security
    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = "Lax"
    SESSION_COOKIE_SECURE = _bool("SESSION_COOKIE_SECURE", False)  # True behind HTTPS
    REMEMBER_COOKIE_HTTPONLY = True
    WTF_CSRF_TIME_LIMIT = None

    # Localisation (English first; French/Arabic ready through Flask-Babel)
    BABEL_DEFAULT_LOCALE = "en"
    SUPPORTED_LOCALES = ["en", "fr", "ar"]
    DEFAULT_TIMEZONE = os.environ.get("DEFAULT_TIMEZONE", "Africa/Tunis")

    # Machine learning artifacts exported from the Colab notebook
    MODEL_DIR = Path(os.environ.get("MODEL_DIR", BASE_DIR / "ml" / "artifacts"))

    # OCR: "easyocr", "tesseract" or "auto" (try EasyOCR, then Tesseract)
    OCR_ENGINE = os.environ.get("OCR_ENGINE", "auto")
    OCR_LANGUAGES = os.environ.get("OCR_LANGUAGES", "en,fr").split(",")

    # Reminders
    SCHEDULER_ENABLED = _bool("SCHEDULER_ENABLED", True)
    REMINDER_CHECK_MINUTES = int(os.environ.get("REMINDER_CHECK_MINUTES", "15"))
    DEFAULT_REMINDER_OFFSETS = "3,1,0"   # days before the stored date
    DEFAULT_REMINDER_HOUR = 9            # local hour at which reminders become due
    # The test-run endpoint (incl. "simulate date") is meant for demos only.
    ALLOW_REMINDER_TEST_RUN = _bool("ALLOW_REMINDER_TEST_RUN", True)


class TestingConfig(Config):
    TESTING = True
    SECRET_KEY = "test-secret"
    SQLALCHEMY_DATABASE_URI = "sqlite:///:memory:"
    WTF_CSRF_ENABLED = False
    SCHEDULER_ENABLED = False
    ALLOW_REMINDER_TEST_RUN = True

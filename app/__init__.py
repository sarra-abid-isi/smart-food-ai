"""SmartFood AI -- Flask application factory."""
import logging
import os
from datetime import datetime

import click
from flask import Flask, jsonify, redirect, request, session, url_for, flash
from flask_babel import gettext as _
from flask_login import current_user
from flask_wtf.csrf import CSRFError

from app.config import Config, INSTANCE_DIR
from app.extensions import babel, csrf, db, login_manager

log = logging.getLogger(__name__)


def _select_locale():
    if current_user and current_user.is_authenticated:
        return current_user.language
    return session.get("lang", "en")


def create_app(config_class=Config):
    app = Flask(__name__, instance_path=str(INSTANCE_DIR))
    app.config.from_object(config_class)
    os.makedirs(app.instance_path, exist_ok=True)

    if app.config["SECRET_KEY"] == "dev-only-change-me" and not app.config.get("TESTING"):
        log.warning("SECRET_KEY is not set: using an insecure development key.")

    db.init_app(app)
    csrf.init_app(app)
    babel.init_app(app, locale_selector=_select_locale)
    login_manager.init_app(app)
    login_manager.login_view = "auth.login"
    login_manager.login_message = None

    from app.models import User

    @login_manager.user_loader
    def load_user(user_id):
        return db.session.get(User, int(user_id))

    @login_manager.unauthorized_handler
    def unauthorized():
        if request.path.startswith("/api/"):
            return jsonify({"ok": False, "error": "Authentication required."}), 401
        flash(_("Please log in to continue."), "info")
        return redirect(url_for("auth.login", next=request.path))

    from app.routes.auth_routes import bp as auth_bp
    from app.routes.main_routes import bp as main_bp
    from app.routes.inventory_routes import bp as inventory_bp
    from app.routes.recognition_routes import bp as recognition_bp
    from app.routes.ocr_routes import bp as ocr_bp
    from app.routes.reminder_routes import bp as reminder_bp
    from app.routes.recipe_routes import bp as recipe_bp
    for bp in (auth_bp, main_bp, inventory_bp, recognition_bp, ocr_bp, reminder_bp, recipe_bp):
        app.register_blueprint(bp)

    _register_error_handlers(app)
    _register_template_helpers(app)
    _register_cli(app)

    with app.app_context():
        _enable_sqlite_foreign_keys()
        db.create_all()

    # The reminder scheduler is started by run.py (the web server only), never by
    # CLI commands such as "flask init-db" or by the tests.
    return app


def start_scheduler(app):
    """Start the background reminder check once per server process."""
    if not app.config["SCHEDULER_ENABLED"] or app.config.get("TESTING"):
        return None
    if "scheduler" in app.extensions:
        return app.extensions["scheduler"]
    return _start_scheduler(app)


def _enable_sqlite_foreign_keys():
    """SQLite ignores foreign keys unless this PRAGMA is set on each connection."""
    from sqlalchemy import event

    engine = db.engine
    if engine.dialect.name != "sqlite":
        return

    @event.listens_for(engine, "connect")
    def _fk_pragma(dbapi_connection, _record):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()


def _register_error_handlers(app):
    def _json_or_page(status, message):
        if request.path.startswith("/api/"):
            return jsonify({"ok": False, "error": message}), status
        from flask import render_template
        return render_template("error.html", status=status, message=message), status

    @app.errorhandler(404)
    def not_found(_e):
        return _json_or_page(404, _("Not found."))

    @app.errorhandler(413)
    def too_large(_e):
        mb = app.config["MAX_CONTENT_LENGTH"] // (1024 * 1024)
        return _json_or_page(413, _("File too large. Maximum size is %(mb)s MB.", mb=mb))

    @app.errorhandler(CSRFError)
    def csrf_error(_e):
        return _json_or_page(400, _("Your session expired. Please reload the page and try again."))

    @app.errorhandler(500)
    def server_error(_e):
        return _json_or_page(500, _("Something went wrong. Please try again."))


def _register_template_helpers(app):
    from app.labels import all_labels
    from app.models import CATEGORIES, DATE_TYPES, STORAGE_LOCATIONS, UNITS

    @app.template_filter("qty")
    def format_quantity(value):
        """1.0 -> '1', 1.5 -> '1.5', 0.333 -> '0.33'"""
        try:
            return f"{round(float(value), 2):g}"
        except (TypeError, ValueError):
            return value

    @app.template_filter("localtime")
    def localtime(value, fmt="%Y-%m-%d %H:%M"):
        """Stored UTC datetime -> user's local time string."""
        if value is None:
            return ""
        from datetime import timezone as _tz
        from app.services.expiry_service import get_zone
        tz = current_user.timezone if current_user and current_user.is_authenticated else "UTC"
        return value.replace(tzinfo=_tz.utc).astimezone(get_zone(tz)).strftime(fmt)

    @app.context_processor
    def inject_globals():
        unread = 0
        locale = "en"
        if current_user and current_user.is_authenticated:
            from app.models import Reminder
            unread = Reminder.query.filter_by(user_id=current_user.id, status="sent").count()
            locale = current_user.language
        else:
            locale = session.get("lang", "en")
        return {
            "L": all_labels(), "CATEGORIES": CATEGORIES, "UNITS": UNITS,
            "STORAGE_LOCATIONS": STORAGE_LOCATIONS, "DATE_TYPES": DATE_TYPES,
            "unread_count": unread, "current_locale": locale,
            "text_direction": "rtl" if locale == "ar" else "ltr",
        }


def _register_cli(app):
    @app.cli.command("init-db")
    def init_db():
        """Create all tables."""
        db.create_all()
        click.echo("Database ready.")

    @app.cli.command("seed-demo")
    @click.option("--reset", is_flag=True, help="Delete the demo user's data first.")
    def seed_demo(reset):
        """Create a demo user, demo items and the curated recipes."""
        from app.seed import seed
        click.echo(seed(reset=reset))

    @app.cli.command("check-reminders")
    def check_reminders():
        """Run the reminder check once (useful with an OS scheduler / cron)."""
        from app.services.reminder_service import run_reminder_check
        click.echo(f"Reminders sent: {run_reminder_check()}")


def _start_scheduler(app):
    from apscheduler.schedulers.background import BackgroundScheduler

    from app.services.reminder_service import run_reminder_check
    from app.services.upload_service import cleanup_temp

    def job():
        with app.app_context():
            try:
                sent = run_reminder_check()
                cleanup_temp()
                if sent:
                    app.logger.info("Reminder check: %s reminder(s) sent", sent)
            except Exception:                    # keep the scheduler alive
                app.logger.exception("Reminder check failed")
                db.session.rollback()

    scheduler = BackgroundScheduler(daemon=True)
    # First check right after start-up (catches reminders missed while the app
    # was stopped), then every REMINDER_CHECK_MINUTES minutes.
    scheduler.add_job(job, "interval", minutes=app.config["REMINDER_CHECK_MINUTES"],
                      id="reminder_check", next_run_time=datetime.now(), coalesce=True,
                      max_instances=1, replace_existing=True)
    scheduler.start()
    app.extensions["scheduler"] = scheduler
    return scheduler

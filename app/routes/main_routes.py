from zoneinfo import available_timezones

from flask import (Blueprint, abort, current_app, flash, redirect, render_template,
                   request, send_file, session, url_for)
from flask_babel import gettext as _
from flask_login import current_user, login_required, logout_user

from app.extensions import db
from app.net import lan_url, qr_svg
from app.models import (ActivityLog, FoodItem, OcrLog, RecognitionLog, Reminder, User)
from app.routes.helpers import owned_item_or_404, user_today
from app.services import upload_service
from app.services.expiry_service import compute_expiry, sort_key
from app.services.reminder_service import resync_user, unread_notifications

bp = Blueprint("main", __name__)

OFFSET_CHOICES = [7, 3, 2, 1, 0]


@bp.route("/")
def index():
    if current_user.is_authenticated:
        return redirect(url_for("main.dashboard"))
    return render_template("index.html")


@bp.post("/language")
def set_language():
    lang = request.form.get("lang", "en")
    if lang in current_app.config["SUPPORTED_LOCALES"]:
        session["lang"] = lang
        if current_user.is_authenticated:
            current_user.language = lang
            db.session.commit()
    return redirect(request.referrer or url_for("main.index"))


@bp.route("/dashboard")
@login_required
def dashboard():
    today = user_today()
    window = current_user.reminder_window_days
    items = current_user.items.filter_by(status="available").all()
    items.sort(key=lambda it: sort_key(it, today, window))
    states = {it.id: compute_expiry(it, today, window) for it in items}

    counts = {s: 0 for s in ("expired", "due_today", "due_soon", "upcoming", "no_date")}
    for info in states.values():
        counts[info.state] += 1

    attention = [it for it in items if states[it.id].state in {"expired", "due_today", "due_soon"}]
    upcoming = [it for it in items if states[it.id].state == "upcoming"][:5]
    activity = (ActivityLog.query.filter_by(user_id=current_user.id)
                .order_by(ActivityLog.created_at.desc()).limit(8).all())
    return render_template("dashboard.html", total=len(items), counts=counts,
                           attention=attention, upcoming=upcoming, states=states,
                           activity=activity, today=today,
                           notifications=unread_notifications(current_user.id, 5))


@bp.route("/history")
@login_required
def history():
    finished = (current_user.items.filter(FoodItem.status.in_(["consumed", "discarded"]))
                .order_by(FoodItem.status_changed_at.desc()).all())
    activity = (ActivityLog.query.filter_by(user_id=current_user.id)
                .order_by(ActivityLog.created_at.desc()).limit(100).all())
    recognitions = (RecognitionLog.query.filter_by(user_id=current_user.id)
                    .order_by(RecognitionLog.created_at.desc()).limit(30).all())
    ocr_logs = (OcrLog.query.filter_by(user_id=current_user.id)
                .order_by(OcrLog.created_at.desc()).limit(30).all())
    consumed = sum(1 for it in finished if it.status == "consumed")
    return render_template("history.html", finished=finished, activity=activity,
                           recognitions=recognitions, ocr_logs=ocr_logs,
                           consumed=consumed, discarded=len(finished) - consumed)


@bp.route("/settings", methods=["GET", "POST"])
@login_required
def settings():
    errors = {}
    if request.method == "POST":
        name = (request.form.get("name") or "").strip()
        tz = request.form.get("timezone") or "UTC"
        lang = request.form.get("language") or "en"
        offsets = sorted({int(o) for o in request.form.getlist("offsets")
                          if o.isdigit() and int(o) in OFFSET_CHOICES}, reverse=True)
        try:
            hour = int(request.form.get("reminder_hour", 9))
        except ValueError:
            hour = -1
        if not name:
            errors["name"] = _("Name is required.")
        if tz not in available_timezones():
            errors["timezone"] = _("Unknown timezone.")
        if lang not in current_app.config["SUPPORTED_LOCALES"]:
            errors["language"] = _("Unsupported language.")
        if not offsets:
            errors["offsets"] = _("Choose at least one reminder.")
        if not 0 <= hour <= 23:
            errors["reminder_hour"] = _("Hour must be between 0 and 23.")
        if not errors:
            current_user.name = name[:120]
            current_user.timezone = tz
            current_user.language = lang
            session["lang"] = lang
            current_user.reminder_offsets = ",".join(str(o) for o in offsets)
            current_user.reminder_hour = hour
            resync_user(current_user)
            db.session.commit()
            flash(_("Settings saved."), "success")
            return redirect(url_for("main.settings"))
    return render_template("settings.html", errors=errors, offset_choices=OFFSET_CHOICES,
                           timezones=sorted(available_timezones()))


@bp.post("/settings/delete-account")
@login_required
def delete_account():
    if not current_user.check_password(request.form.get("password") or ""):
        flash(_("Incorrect password. Your account was not deleted."), "danger")
        return redirect(url_for("main.settings"))
    user = db.session.get(User, current_user.id)
    uid = user.id
    for model in (Reminder, RecognitionLog, OcrLog, ActivityLog):
        model.query.filter_by(user_id=uid).delete()
    db.session.delete(user)              # cascades to food items
    db.session.commit()
    upload_service.delete_user_files(uid)
    logout_user()
    flash(_("Your account and all your data have been deleted."), "info")
    return redirect(url_for("main.index"))


@bp.route("/phone")
@login_required
def phone():
    """Page with a QR code to open the app on a phone on the same Wi-Fi."""
    port = current_app.config.get("PORT") or request.host.rsplit(":", 1)[-1]
    try:
        port = int(port)
    except ValueError:
        port = 5000
    url = lan_url(port)
    opened_from_lan = request.host.split(":")[0] not in {"127.0.0.1", "localhost"}
    return render_template("phone.html", url=url, qr=qr_svg(url) if url else None, port=port,
                           lan_mode=current_app.config.get("LAN_MODE") or opened_from_lan)


@bp.route("/uploads/item/<int:item_id>")
@login_required
def item_image(item_id):
    """Serve an item photo only to its owner."""
    item = owned_item_or_404(item_id)
    path = upload_service.absolute_path(item.image_path)
    if not path:
        abort(404)
    return send_file(path, mimetype="image/jpeg", max_age=3600)

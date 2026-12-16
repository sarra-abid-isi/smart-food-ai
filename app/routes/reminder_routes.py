from datetime import date, datetime, time
from zoneinfo import ZoneInfo

from flask import (Blueprint, abort, current_app, flash, redirect, render_template, request,
                   url_for)
from flask_babel import gettext as _
from flask_login import current_user, login_required

from app.extensions import db
from app.models import Reminder
from app.routes.helpers import fail, ok, request_data
from app.routes.main_routes import OFFSET_CHOICES
from app.services.expiry_service import get_zone
from app.services.reminder_service import resync_user, run_reminder_check

bp = Blueprint("reminders", __name__)


def _reminder_dict(r: Reminder):
    return {"id": r.id, "item_id": r.food_item_id, "item_name": r.item.name,
            "offset_days": r.offset_days, "status": r.status,
            "remind_at_utc": r.remind_at.isoformat() + "Z",
            "sent_at_utc": r.sent_at.isoformat() + "Z" if r.sent_at else None,
            "date_value": r.item.date_value.isoformat() if r.item.date_value else None,
            "date_type": r.item.date_type}


def _test_run(simulate_date: str | None):
    """Run the check for the current user, optionally 'as if' it were another day."""
    if not current_app.config["ALLOW_REMINDER_TEST_RUN"]:
        abort(404)
    now = None
    if simulate_date:
        day = date.fromisoformat(simulate_date)          # ValueError -> caller
        # End of that day in the user's timezone -> every reminder of that day is due
        now = datetime.combine(day, time(23, 59), tzinfo=get_zone(current_user.timezone))
    return run_reminder_check(now, user_id=current_user.id)


@bp.route("/reminders")
@login_required
def reminders():
    base = Reminder.query.filter_by(user_id=current_user.id)
    return render_template(
        "reminders.html",
        sent=base.filter_by(status="sent").order_by(Reminder.sent_at.desc()).all(),
        pending=base.filter_by(status="pending").order_by(Reminder.remind_at).limit(50).all(),
        dismissed=base.filter_by(status="dismissed").order_by(Reminder.sent_at.desc())
        .limit(30).all(),
        zone=get_zone(current_user.timezone), offset_choices=OFFSET_CHOICES,
        allow_test=current_app.config["ALLOW_REMINDER_TEST_RUN"])


@bp.post("/reminders/<int:reminder_id>/dismiss")
@login_required
def dismiss(reminder_id):
    rem = Reminder.query.filter_by(id=reminder_id, user_id=current_user.id).first_or_404()
    if rem.status == "sent":
        rem.status = "dismissed"
        db.session.commit()
    return redirect(request.referrer or url_for("reminders.reminders"))


@bp.post("/reminders/dismiss-all")
@login_required
def dismiss_all():
    Reminder.query.filter_by(user_id=current_user.id, status="sent").update(
        {"status": "dismissed"})
    db.session.commit()
    return redirect(request.referrer or url_for("reminders.reminders"))


@bp.post("/reminders/test-run")
@login_required
def test_run_page():
    try:
        sent = _test_run(request.form.get("simulate_date") or None)
    except ValueError:
        flash(_("Invalid date."), "danger")
        return redirect(url_for("reminders.reminders"))
    flash(_("Reminder check finished: %(n)s new notification(s).", n=sent), "info")
    return redirect(url_for("reminders.reminders"))


# ------------------------------- JSON API --------------------------------- #
@bp.get("/api/reminders")
@login_required
def api_list():
    status = request.args.get("status")
    query = Reminder.query.filter_by(user_id=current_user.id)
    if status:
        query = query.filter_by(status=status)
    return ok([_reminder_dict(r) for r in query.order_by(Reminder.remind_at).all()])


@bp.put("/api/reminders/preferences")
@login_required
def api_preferences():
    data = request_data(request)
    offsets = data.get("offsets", current_user.offsets)
    tz = data.get("timezone", current_user.timezone)
    hour = data.get("reminder_hour", current_user.reminder_hour)
    try:
        offsets = sorted({int(o) for o in offsets}, reverse=True)
        hour = int(hour)
        ZoneInfo(tz)                      # raises if the timezone is unknown
    except Exception:
        return fail(_("Invalid preferences."), 400)
    if not offsets or any(o not in OFFSET_CHOICES for o in offsets) or not 0 <= hour <= 23:
        return fail(_("Invalid preferences."), 400)
    current_user.reminder_offsets = ",".join(map(str, offsets))
    current_user.timezone = tz
    current_user.reminder_hour = hour
    resync_user(current_user)
    db.session.commit()
    return ok({"offsets": current_user.offsets, "timezone": tz, "reminder_hour": hour})


@bp.post("/api/reminders/test-run")
@login_required
def api_test_run():
    try:
        sent = _test_run(request_data(request).get("simulate_date"))
    except ValueError:
        return fail(_("simulate_date must be YYYY-MM-DD."), 400)
    return ok({"sent": sent})


@bp.post("/api/reminders/<int:reminder_id>/dismiss")
@login_required
def api_dismiss(reminder_id):
    rem = Reminder.query.filter_by(id=reminder_id, user_id=current_user.id).first_or_404()
    if rem.status == "sent":
        rem.status = "dismissed"
        db.session.commit()
    return ok(_reminder_dict(rem))

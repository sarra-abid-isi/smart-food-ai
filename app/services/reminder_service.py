"""Reminder creation and checking.

How it works
1. Whenever an item is saved, `sync_item_reminders` creates one Reminder row per
   configured offset (e.g. 3, 1 and 0 days before the date). Each row has a
   UNIQUE `unique_key` = "<item id>:<offset>:<date>", so duplicates are impossible.
2. `run_reminder_check(now)` marks due reminders (remind_at <= now) as "sent".
   "Sent" reminders are the in-app notifications. Running the check again does
   nothing new -> no duplicate notifications on refresh or on scheduler restart.
3. If the date changes or the item is consumed/discarded, pending reminders are
   cancelled (kept for history, never shown).

Limitation (documented in the report): APScheduler runs inside the Flask
process. If the server is stopped, no check runs; missed reminders are sent at
the next check after restart (they are still due), not at the exact time.
"""
from __future__ import annotations

from datetime import datetime, time, timedelta, timezone

from sqlalchemy.exc import IntegrityError

from app.extensions import db
from app.models import FoodItem, Reminder, User
from app.services.expiry_service import get_zone, local_today


def _utc_naive(dt: datetime) -> datetime:
    return dt.astimezone(timezone.utc).replace(tzinfo=None)


def make_unique_key(item_id: int, offset: int, date_value) -> str:
    return f"{item_id}:{offset}:{date_value.isoformat()}"


def compute_remind_at(date_value, offset_days: int, user: User) -> datetime:
    """Local reminder hour, `offset_days` before the date -> naive UTC datetime."""
    local_day = date_value - timedelta(days=offset_days)
    local_dt = datetime.combine(local_day, time(hour=user.reminder_hour or 9),
                                tzinfo=get_zone(user.timezone))
    return _utc_naive(local_dt)


def cancel_pending(item: FoodItem) -> int:
    count = 0
    for rem in item.reminders.filter_by(status="pending").all():
        rem.status = "cancelled"
        count += 1
    return count


def sync_item_reminders(item: FoodItem, user: User | None = None) -> list[Reminder]:
    """Make the item's pending reminders match its current date and status."""
    user = user or db.session.get(User, item.user_id)
    if item.id is None:
        db.session.flush()

    if item.status != "available" or item.date_value is None:
        cancel_pending(item)
        return []

    wanted = {make_unique_key(item.id, off, item.date_value): off for off in user.offsets}

    # cancel pending reminders that belong to an old date or removed offset
    for rem in item.reminders.filter_by(status="pending").all():
        if rem.unique_key not in wanted:
            rem.status = "cancelled"

    existing = {r.unique_key: r for r in item.reminders.all()}
    created = []
    today = local_today(user.timezone)
    for key, offset in wanted.items():
        if item.date_value - timedelta(days=offset) < today:
            continue          # that reminder day is already over: don't notify late

        if key in existing:
            old = existing[key]
            if old.status == "cancelled":       # date changed back, or item restored
                old.status = "pending"
                old.remind_at = compute_remind_at(item.date_value, offset, user)
            continue          # pending, sent or dismissed: never duplicate
        rem = Reminder(user_id=item.user_id, food_item_id=item.id, offset_days=offset,
                       remind_at=compute_remind_at(item.date_value, offset, user),
                       unique_key=key, status="pending")
        db.session.add(rem)
        created.append(rem)
    try:
        db.session.flush()
    except IntegrityError:      # concurrent creation: the unique key protects us
        db.session.rollback()
        return []
    return created


def resync_user(user: User) -> None:
    """Rebuild pending reminders after preferences (offsets/hour/timezone) change."""
    for item in user.items.filter_by(status="available").all():
        # Pending reminders were never shown, so they can simply be deleted and
        # re-created with the new times. Sent/dismissed ones are kept, and their
        # unique keys stop the same notification from being sent twice.
        for rem in item.reminders.filter_by(status="pending").all():
            db.session.delete(rem)
        db.session.flush()
        sync_item_reminders(item, user)


def run_reminder_check(now_utc: datetime | None = None, user_id: int | None = None) -> int:
    """Mark due pending reminders as sent. Returns how many were sent.

    `user_id` limits the check to one user (used by the demo test-run endpoint).
    """
    now_utc = now_utc or datetime.now(timezone.utc)
    now = _utc_naive(now_utc) if now_utc.tzinfo else now_utc

    query = (Reminder.query.join(FoodItem, Reminder.food_item_id == FoodItem.id)
             .filter(Reminder.status == "pending", Reminder.remind_at <= now))
    if user_id is not None:
        query = query.filter(Reminder.user_id == user_id)

    # If several reminders of the same item are due together (e.g. the app was
    # stopped for a few days), only the most recent one is shown; the older ones
    # are cancelled so the user is not flooded with notifications for one item.
    latest: dict[int, Reminder] = {}
    for rem in query.order_by(Reminder.remind_at).all():
        if rem.item.status != "available":
            rem.status = "cancelled"
            continue
        if rem.food_item_id in latest:
            latest[rem.food_item_id].status = "cancelled"
        latest[rem.food_item_id] = rem

    for rem in latest.values():
        rem.status = "sent"
        rem.sent_at = now
    db.session.commit()
    return len(latest)


def unread_notifications(user_id: int, limit: int = 20):
    return (Reminder.query.filter_by(user_id=user_id, status="sent")
            .order_by(Reminder.sent_at.desc()).limit(limit).all())

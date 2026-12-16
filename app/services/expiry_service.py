"""Expiry-state logic (pure functions, easy to unit-test).

States
  no_date    : no confirmed date -- never fabricate one
  expired    : stored date is in the past
  due_today  : stored date == today (user's local date)
  due_soon   : within the user's reminder window (1..window_days days left)
  upcoming   : later than the window
  inactive   : item consumed or discarded (not tracked any more)
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timezone
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

STATE_ORDER = {"expired": 0, "due_today": 1, "due_soon": 2, "upcoming": 3,
               "no_date": 4, "inactive": 5}


@dataclass
class ExpiryInfo:
    state: str
    days_remaining: int | None


def get_zone(tz_name: str | None) -> ZoneInfo:
    try:
        return ZoneInfo(tz_name or "UTC")
    except (ZoneInfoNotFoundError, ValueError):
        return ZoneInfo("UTC")


def local_today(tz_name: str | None, now_utc: datetime | None = None) -> date:
    """Today's date in the user's timezone."""
    now_utc = now_utc or datetime.now(timezone.utc)
    if now_utc.tzinfo is None:
        now_utc = now_utc.replace(tzinfo=timezone.utc)
    return now_utc.astimezone(get_zone(tz_name)).date()


def compute_state(date_value: date | None, today: date, window_days: int = 3,
                  item_status: str = "available") -> ExpiryInfo:
    if item_status != "available":
        return ExpiryInfo("inactive", None)
    if date_value is None:
        return ExpiryInfo("no_date", None)
    days = (date_value - today).days
    if days < 0:
        return ExpiryInfo("expired", days)
    if days == 0:
        return ExpiryInfo("due_today", 0)
    if days <= max(1, window_days):
        return ExpiryInfo("due_soon", days)
    return ExpiryInfo("upcoming", days)


def compute_expiry(item, today: date | None = None, window_days: int = 3) -> ExpiryInfo:
    if today is None:
        today = date.today()
    return compute_state(item.date_value, today, window_days, item.status)


def sort_key(item, today: date, window_days: int = 3):
    """Most urgent first, then nearest date, then name."""
    info = compute_expiry(item, today, window_days)
    return (STATE_ORDER[info.state],
            item.date_value or date.max,
            item.name.lower())


def state_message(state: str, date_type: str) -> str:
    """Neutral wording. The app never says that food is (un)safe to eat."""
    if state == "expired":
        if date_type == "use_by":
            return ("The use-by date has passed. Follow the label and official "
                    "food-safety guidance.")
        if date_type == "best_before":
            return ("The best-before date has passed. This date relates to quality; "
                    "check the label and official guidance before deciding.")
        return "The stored date has passed. Check the label and official guidance."
    return ""

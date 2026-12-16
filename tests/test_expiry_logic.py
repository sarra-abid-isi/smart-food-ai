from datetime import date, datetime, timezone

from app.services.expiry_service import compute_state, local_today

TODAY = date(2027, 3, 10)


def state(days, window=3, status="available"):
    dv = None if days is None else date.fromordinal(TODAY.toordinal() + days)
    return compute_state(dv, TODAY, window, status)


def test_expired():
    info = state(-1)
    assert info.state == "expired" and info.days_remaining == -1


def test_due_today():
    assert state(0).state == "due_today"


def test_one_day_left_is_due_soon():
    assert state(1).state == "due_soon"


def test_window_boundary():
    assert state(3, window=3).state == "due_soon"
    assert state(4, window=3).state == "upcoming"


def test_window_zero_still_flags_tomorrow():
    assert state(1, window=0).state == "due_soon"


def test_no_date_never_fabricated():
    info = state(None)
    assert info.state == "no_date" and info.days_remaining is None


def test_consumed_item_is_inactive():
    assert state(-5, status="consumed").state == "inactive"
    assert state(2, status="discarded").state == "inactive"


def test_month_boundary():
    info = compute_state(date(2027, 3, 1), date(2027, 2, 28), 3)
    assert info.days_remaining == 1 and info.state == "due_soon"


def test_local_today_depends_on_timezone():
    now = datetime(2027, 3, 10, 23, 30, tzinfo=timezone.utc)
    assert local_today("UTC", now) == date(2027, 3, 10)
    assert local_today("Africa/Tunis", now) == date(2027, 3, 11)       # UTC+1
    assert local_today("America/New_York", now) == date(2027, 3, 10)

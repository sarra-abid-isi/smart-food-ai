from datetime import date, datetime, timedelta, timezone

from app.extensions import db
from app.models import FoodItem, Reminder, User
from app.services.reminder_service import (compute_remind_at, run_reminder_check,
                                           sync_item_reminders)


def _item(app, uid, days=3, date_type="use_by"):
    with app.app_context():
        user = db.session.get(User, uid)
        today = date(2027, 3, 10)
        item = FoodItem(user_id=uid, name="Milk", date_type=date_type,
                        date_value=today + timedelta(days=days))
        db.session.add(item)
        db.session.flush()
        sync_item_reminders(item, user)
        db.session.commit()
        return item.id


def test_one_reminder_per_offset(app, alice):
    item_id = _item(app, alice)
    with app.app_context():
        rems = Reminder.query.filter_by(food_item_id=item_id).all()
        assert sorted(r.offset_days for r in rems) == [0, 1, 3]
        # syncing again does not duplicate
        item = db.session.get(FoodItem, item_id)
        sync_item_reminders(item)
        db.session.commit()
        assert Reminder.query.filter_by(food_item_id=item_id).count() == 3


def test_remind_at_uses_user_timezone(app, alice):
    with app.app_context():
        user = db.session.get(User, alice)
        user.timezone = "Africa/Tunis"      # UTC+1, no DST
        user.reminder_hour = 9
        at = compute_remind_at(date(2027, 3, 13), 3, user)
        assert at == datetime(2027, 3, 10, 8, 0)    # 09:00 Tunis = 08:00 UTC


def test_check_sends_once_no_duplicates(app, alice):
    item_id = _item(app, alice, days=3)
    with app.app_context():
        user = db.session.get(User, alice)
        user.timezone = "UTC"
        now = datetime(2027, 3, 10, 12, 0, tzinfo=timezone.utc)
        assert run_reminder_check(now) == 1            # the "3 days before" reminder
        assert run_reminder_check(now) == 0            # refresh / second run: nothing new
        sent = Reminder.query.filter_by(food_item_id=item_id, status="sent").all()
        assert len(sent) == 1 and sent[0].sent_at is not None


def test_scheduler_restart_catches_up_without_duplicates(app, alice):
    _item(app, alice, days=3)
    with app.app_context():
        later = datetime(2027, 3, 13, 12, 0, tzinfo=timezone.utc)   # app was down 3 days
        assert run_reminder_check(later) == 1          # only the most recent one is shown
        assert run_reminder_check(later) == 0
        sent = Reminder.query.filter_by(status="sent").one()
        assert sent.offset_days == 0
        assert Reminder.query.filter_by(status="cancelled").count() == 2


def test_dismissed_reminder_is_not_resent(app, alice):
    item_id = _item(app, alice, days=3)
    with app.app_context():
        run_reminder_check(datetime(2027, 3, 10, 12, 0, tzinfo=timezone.utc))
        rem = Reminder.query.filter_by(food_item_id=item_id, status="sent").first()
        rem.status = "dismissed"
        db.session.commit()
        item = db.session.get(FoodItem, item_id)
        sync_item_reminders(item)
        db.session.commit()
        assert run_reminder_check(datetime(2027, 3, 10, 13, 0, tzinfo=timezone.utc)) == 0
        assert db.session.get(Reminder, rem.id).status == "dismissed"


def test_consumed_item_cancels_reminders(app, client, alice):
    item_id = _item(app, alice, days=1)
    r = client.post(f"/api/items/{item_id}/status", json={"status": "consumed"})
    assert r.status_code == 200
    with app.app_context():
        assert run_reminder_check(datetime(2027, 3, 20, tzinfo=timezone.utc)) == 0
        assert Reminder.query.filter_by(food_item_id=item_id, status="pending").count() == 0


def test_date_change_replaces_pending_reminders(app, client, alice):
    item_id = _item(app, alice, days=3)
    r = client.put(f"/api/items/{item_id}", json={"date_value": "2027-04-30"})
    assert r.status_code == 200, r.json
    with app.app_context():
        pending = Reminder.query.filter_by(food_item_id=item_id, status="pending").all()
        assert len(pending) == 3
        assert all(r.unique_key.endswith("2027-04-30") for r in pending)
        assert Reminder.query.filter_by(food_item_id=item_id, status="cancelled").count() == 3


def test_item_without_date_has_no_reminders(app, client, alice):
    r = client.post("/api/items", json={"name": "Apple", "date_type": "none"})
    assert r.status_code == 201
    with app.app_context():
        assert Reminder.query.count() == 0


def test_test_run_endpoint_with_simulated_date(app, client, alice):
    _item(app, alice, days=3)
    r = client.post("/api/reminders/test-run", json={"simulate_date": "2027-03-13"})
    assert r.status_code == 200 and r.json["data"]["sent"] == 1
    r = client.post("/api/reminders/test-run", json={"simulate_date": "2027-03-13"})
    assert r.json["data"]["sent"] == 0
    assert client.post("/api/reminders/test-run", json={"simulate_date": "bad"}).status_code == 400


def test_test_run_requires_login(client):
    assert client.post("/api/reminders/test-run", json={}).status_code == 401


def test_preferences_update_resyncs(app, client, alice):
    item_id = _item(app, alice, days=10)
    r = client.put("/api/reminders/preferences", json={"offsets": [7, 2], "timezone": "UTC",
                                                      "reminder_hour": 8})
    assert r.status_code == 200
    with app.app_context():
        offs = sorted(r.offset_days for r in
                      Reminder.query.filter_by(food_item_id=item_id, status="pending"))
        assert offs == [2, 7]
    assert client.put("/api/reminders/preferences",
                      json={"offsets": [5]}).status_code == 400
    assert client.put("/api/reminders/preferences",
                      json={"timezone": "Mars/Olympus"}).status_code == 400


def test_no_reminders_for_days_already_over(app, alice):
    from app.services.expiry_service import local_today
    with app.app_context():
        user = db.session.get(User, alice)
        today = local_today(user.timezone)
        item = FoodItem(user_id=alice, name="Yoghurt", date_type="use_by",
                        date_value=today + timedelta(days=1))
        db.session.add(item)
        db.session.flush()
        sync_item_reminders(item, user)
        db.session.commit()
        # offset 3 would be 2 days ago -> not created; offsets 1 and 0 are
        offs = sorted(r.offset_days for r in Reminder.query.filter_by(food_item_id=item.id))
        assert offs == [0, 1]

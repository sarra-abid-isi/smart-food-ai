from app.extensions import db
from app.models.user import utcnow

# pending  -> not yet due
# sent     -> due; shown as an in-app notification
# dismissed-> the user closed it
# cancelled-> item consumed/discarded/deleted or its date changed
REMINDER_STATUSES = ["pending", "sent", "dismissed", "cancelled"]


class Reminder(db.Model):
    __tablename__ = "reminders"

    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=False, index=True)
    food_item_id = db.Column(db.Integer, db.ForeignKey("food_items.id"), nullable=False,
                             index=True)
    remind_at = db.Column(db.DateTime, nullable=False, index=True)  # UTC, naive
    offset_days = db.Column(db.Integer, nullable=False)
    reminder_type = db.Column(db.String(16), nullable=False, default="in_app")
    status = db.Column(db.String(16), nullable=False, default="pending", index=True)
    sent_at = db.Column(db.DateTime, nullable=True)
    # item id + offset + target date -> one reminder per (item, offset, date).
    # The UNIQUE constraint makes duplicate reminders impossible at DB level.
    unique_key = db.Column(db.String(64), unique=True, nullable=False)
    created_at = db.Column(db.DateTime, default=utcnow, nullable=False)

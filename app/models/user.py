from datetime import datetime, timezone

from flask_login import UserMixin
from werkzeug.security import check_password_hash, generate_password_hash

from app.extensions import db


def utcnow():
    """Timezone-aware UTC now; all timestamps are stored in UTC."""
    return datetime.now(timezone.utc).replace(tzinfo=None)


class User(UserMixin, db.Model):
    __tablename__ = "users"

    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(120), nullable=False)
    email = db.Column(db.String(255), unique=True, nullable=False, index=True)
    password_hash = db.Column(db.String(255), nullable=False)
    created_at = db.Column(db.DateTime, default=utcnow, nullable=False)

    # Preferences
    timezone = db.Column(db.String(64), nullable=False, default="Africa/Tunis")
    language = db.Column(db.String(8), nullable=False, default="en")
    reminder_offsets = db.Column(db.String(32), nullable=False, default="3,1,0")
    reminder_hour = db.Column(db.Integer, nullable=False, default=9)

    items = db.relationship("FoodItem", backref="owner", lazy="dynamic",
                            cascade="all, delete-orphan")

    def set_password(self, password: str) -> None:
        # Werkzeug uses scrypt by default (salted, slow hash).
        self.password_hash = generate_password_hash(password)

    def check_password(self, password: str) -> bool:
        return check_password_hash(self.password_hash, password)

    @property
    def offsets(self) -> list[int]:
        """Reminder offsets in days, e.g. [3, 1, 0]."""
        values = []
        for part in (self.reminder_offsets or "").split(","):
            part = part.strip()
            if part.isdigit():
                values.append(int(part))
        return sorted(set(values), reverse=True)

    @property
    def reminder_window_days(self) -> int:
        """'Due soon' window = largest reminder offset (at least 1 day)."""
        return max(self.offsets or [1]) or 1

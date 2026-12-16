from app.extensions import db
from app.models.user import utcnow

CATEGORIES = ["fruit", "vegetable", "dairy", "bakery", "meat", "fish", "eggs",
              "drinks", "canned", "frozen", "snacks", "other"]
UNITS = ["pcs", "g", "kg", "ml", "l", "pack"]
STORAGE_LOCATIONS = ["fridge", "freezer", "pantry", "counter", "other"]
# use_by  = safety-related date ("use by", "à consommer jusqu'au", DLC)
# best_before = quality date ("best before", "à consommer de préférence avant", DDM)
# none = no date confirmed (the app never invents one)
DATE_TYPES = ["use_by", "best_before", "none"]
ITEM_STATUSES = ["available", "consumed", "discarded"]


class FoodItem(db.Model):
    __tablename__ = "food_items"

    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=False, index=True)
    name = db.Column(db.String(120), nullable=False)
    category = db.Column(db.String(32), nullable=False, default="other")
    quantity = db.Column(db.Float, nullable=False, default=1)
    unit = db.Column(db.String(16), nullable=False, default="pcs")
    storage_location = db.Column(db.String(32), nullable=False, default="fridge")
    purchase_date = db.Column(db.Date, nullable=True)
    date_value = db.Column(db.Date, nullable=True, index=True)   # stored as ISO date
    date_type = db.Column(db.String(16), nullable=False, default="none")
    status = db.Column(db.String(16), nullable=False, default="available", index=True)
    image_path = db.Column(db.String(255), nullable=True)        # relative to UPLOAD_DIR
    notes = db.Column(db.String(500), nullable=True)
    created_at = db.Column(db.DateTime, default=utcnow, nullable=False)
    updated_at = db.Column(db.DateTime, default=utcnow, onupdate=utcnow, nullable=False)
    status_changed_at = db.Column(db.DateTime, nullable=True)

    reminders = db.relationship("Reminder", backref="item", lazy="dynamic",
                                cascade="all, delete-orphan")

    def to_dict(self, today=None, window_days=3):
        from app.services.expiry_service import compute_expiry
        info = compute_expiry(self, today=today, window_days=window_days)
        return {
            "id": self.id,
            "name": self.name,
            "category": self.category,
            "quantity": self.quantity,
            "unit": self.unit,
            "storage_location": self.storage_location,
            "purchase_date": self.purchase_date.isoformat() if self.purchase_date else None,
            "date_value": self.date_value.isoformat() if self.date_value else None,
            "date_type": self.date_type,
            "status": self.status,
            "has_image": bool(self.image_path),
            "notes": self.notes,
            "expiry_state": info.state,
            "days_remaining": info.days_remaining,
            "created_at": self.created_at.isoformat() + "Z",
        }


class RecognitionLog(db.Model):
    __tablename__ = "recognition_logs"

    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=False, index=True)
    food_item_id = db.Column(db.Integer, db.ForeignKey("food_items.id", ondelete="SET NULL"),
                             nullable=True)
    predicted_label = db.Column(db.String(120), nullable=True)
    score = db.Column(db.Float, nullable=True)        # raw softmax score, NOT calibrated
    uncertain = db.Column(db.Boolean, default=False)
    model_version = db.Column(db.String(64), nullable=True)
    upload_token = db.Column(db.String(64), nullable=True)
    created_at = db.Column(db.DateTime, default=utcnow, nullable=False)


class OcrLog(db.Model):
    __tablename__ = "ocr_logs"

    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=False, index=True)
    food_item_id = db.Column(db.Integer, db.ForeignKey("food_items.id", ondelete="SET NULL"),
                             nullable=True)
    engine = db.Column(db.String(32), nullable=True)
    raw_text = db.Column(db.Text, nullable=True)
    parsed_date_candidate = db.Column(db.String(32), nullable=True)
    parser_status = db.Column(db.String(32), nullable=True)
    confirmed_by_user = db.Column(db.Boolean, default=False, nullable=False)
    created_at = db.Column(db.DateTime, default=utcnow, nullable=False)


class ActivityLog(db.Model):
    __tablename__ = "activity_logs"

    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=False, index=True)
    food_item_id = db.Column(db.Integer, db.ForeignKey("food_items.id", ondelete="SET NULL"),
                             nullable=True)
    item_name = db.Column(db.String(120), nullable=True)  # kept if the item is deleted
    action = db.Column(db.String(32), nullable=False)
    note = db.Column(db.String(255), nullable=True)
    created_at = db.Column(db.DateTime, default=utcnow, nullable=False, index=True)


def log_activity(user_id, action, item=None, note=None):
    db.session.add(ActivityLog(
        user_id=user_id,
        food_item_id=item.id if item is not None else None,
        item_name=item.name if item is not None else None,
        action=action,
        note=note,
    ))

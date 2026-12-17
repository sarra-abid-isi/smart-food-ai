from flask import Blueprint, current_app, flash, redirect, render_template, request, url_for
from flask_babel import gettext as _
from flask_login import current_user, login_required

from app.extensions import db
from app.labels import ITEM_STATUS_LABELS
from app.models import (ITEM_STATUSES, FoodItem, OcrLog, RecognitionLog, log_activity, utcnow)
from app.routes.helpers import fail, ok, owned_item_or_404, request_data, user_today
from app.services import food_classifier, inventory_service, upload_service
from app.services.expiry_service import compute_expiry, sort_key, state_message
from app.services.reminder_service import cancel_pending, sync_item_reminders

bp = Blueprint("inventory", __name__)


# --------------------------------------------------------------------------- #
# Shared logic
# --------------------------------------------------------------------------- #
def _owned_log(model, log_id):
    try:
        log_id = int(log_id)
    except (TypeError, ValueError):
        return None
    return model.query.filter_by(id=log_id, user_id=current_user.id).first()


def create_item(data: dict):
    """Create an item from user-CONFIRMED data. Returns (item, errors)."""
    clean, errors = inventory_service.validate_item(data)

    ocr_log = _owned_log(OcrLog, data.get("ocr_log_id"))
    confirmed = str(data.get("ocr_date_confirmed", "")).lower() in {"1", "true", "on", "yes"}
    if ocr_log and clean.get("date_value") and not confirmed:
        errors["ocr_date_confirmed"] = _("Please confirm the date read from the label.")
    if errors:
        return None, errors

    item = inventory_service.apply(FoodItem(user_id=current_user.id, status="available"), clean)
    db.session.add(item)
    db.session.flush()

    rel = upload_service.attach_temp_image(current_user.id, data.get("upload_token"))
    if rel:
        item.image_path = rel
    rec_log = _owned_log(RecognitionLog, data.get("recognition_log_id"))
    if rec_log and rec_log.food_item_id is None:
        rec_log.food_item_id = item.id
    if ocr_log and ocr_log.food_item_id is None:
        ocr_log.food_item_id = item.id
        ocr_log.confirmed_by_user = bool(clean.get("date_value")) and confirmed

    log_activity(current_user.id, "created", item)
    sync_item_reminders(item, current_user)
    db.session.commit()
    return item, {}


def update_item(item: FoodItem, data: dict):
    # Merge with current values so a partial update is validated as a whole.
    current = {
        "name": item.name, "category": item.category, "quantity": item.quantity,
        "unit": item.unit, "storage_location": item.storage_location,
        "purchase_date": item.purchase_date.isoformat() if item.purchase_date else "",
        "date_value": item.date_value.isoformat() if item.date_value else "",
        "date_type": item.date_type, "notes": item.notes or "",
    }
    current.update({k: v for k, v in data.items() if k in current})
    clean, errors = inventory_service.validate_item(current)
    if errors:
        return errors
    inventory_service.apply(item, clean)
    log_activity(current_user.id, "updated", item)
    sync_item_reminders(item, current_user)
    db.session.commit()
    return {}


def set_status(item: FoodItem, status: str):
    if status not in ITEM_STATUSES:
        return False
    item.status = status
    item.status_changed_at = utcnow()
    if status == "available":
        sync_item_reminders(item, current_user)
    else:
        cancel_pending(item)
    log_activity(current_user.id, status, item)
    db.session.commit()
    return True


def delete_item(item: FoodItem):
    image = item.image_path
    log_activity(current_user.id, "deleted", item)
    db.session.flush()
    db.session.delete(item)
    db.session.commit()
    upload_service.delete_image(image)


def filtered_items(args):
    """Search / filter / sort the current user's items."""
    today = user_today()
    window = current_user.reminder_window_days
    query = current_user.items
    item_status = args.get("item_status", "available")
    if item_status in ITEM_STATUSES:
        query = query.filter_by(status=item_status)
    if args.get("category"):
        query = query.filter_by(category=args["category"])
    if args.get("location"):
        query = query.filter_by(storage_location=args["location"])
    q = (args.get("q") or "").strip()
    if q:
        query = query.filter(FoodItem.name.ilike(f"%{q}%"))
    items = query.all()

    state = args.get("state")
    if state == "attention":
        items = [it for it in items
                 if compute_expiry(it, today, window).state in {"expired", "due_today", "due_soon"}]
    elif state:
        items = [it for it in items if compute_expiry(it, today, window).state == state]

    sort = args.get("sort", "date")
    if sort == "name":
        items.sort(key=lambda it: it.name.lower())
    elif sort == "added":
        items.sort(key=lambda it: it.created_at, reverse=True)
    else:
        items.sort(key=lambda it: sort_key(it, today, window))
    return items, today, window


# --------------------------------------------------------------------------- #
# HTML pages
# --------------------------------------------------------------------------- #
@bp.route("/inventory")
@login_required
def inventory():
    items, today, window = filtered_items(request.args)
    states = {it.id: compute_expiry(it, today, window) for it in items}
    return render_template("inventory.html", items=items, states=states, args=request.args)


@bp.route("/items/new", methods=["GET", "POST"])
@login_required
def add_item():
    # A new item is usually bought today: prefill the purchase date (user's timezone).
    errors, form = {}, {"purchase_date": user_today().isoformat()}
    if request.method == "POST":
        form = request.form.to_dict()
        item, errors = create_item(form)
        if item:
            flash(_("%(name)s added to your inventory.", name=item.name), "success")
            return redirect(url_for("inventory.item_detail", item_id=item.id))
        flash(_("Please correct the highlighted fields."), "danger")
    return render_template("add_food.html", errors=errors, form=form,
                           # wait=False: the page never waits for the model to load.
                           classifier=food_classifier.status(current_app.config["MODEL_DIR"], wait=False))


@bp.route("/items/<int:item_id>")
@login_required
def item_detail(item_id):
    item = owned_item_or_404(item_id)
    today = user_today()
    info = compute_expiry(item, today, current_user.reminder_window_days)
    reminders = item.reminders.order_by(db.text("remind_at")).all()
    return render_template("item_detail.html", item=item, info=info, reminders=reminders,
                           warning=state_message(info.state, item.date_type))


@bp.route("/items/<int:item_id>/edit", methods=["GET", "POST"])
@login_required
def edit_item(item_id):
    item = owned_item_or_404(item_id)
    errors = {}
    if request.method == "POST":
        errors = update_item(item, request.form.to_dict())
        if not errors:
            flash(_("Changes saved."), "success")
            return redirect(url_for("inventory.item_detail", item_id=item.id))
    return render_template("edit_food.html", item=item, errors=errors,
                           form=request.form if request.method == "POST" else None)


@bp.post("/items/<int:item_id>/status")
@login_required
def change_status(item_id):
    item = owned_item_or_404(item_id)
    status = request.form.get("status", "")
    if set_status(item, status):
        flash(_("%(name)s: %(status)s.", name=item.name,
                status=ITEM_STATUS_LABELS[status]), "success")
    return redirect(request.referrer or url_for("inventory.inventory"))


@bp.post("/items/<int:item_id>/delete")
@login_required
def remove_item(item_id):
    item = owned_item_or_404(item_id)
    name = item.name
    delete_item(item)
    flash(_("%(name)s deleted.", name=name), "info")
    return redirect(url_for("inventory.inventory"))


@bp.post("/items/<int:item_id>/delete-image")
@login_required
def remove_image(item_id):
    item = owned_item_or_404(item_id)
    upload_service.delete_image(item.image_path)
    item.image_path = None
    db.session.commit()
    flash(_("Photo deleted."), "info")
    return redirect(url_for("inventory.item_detail", item_id=item.id))


# --------------------------------------------------------------------------- #
# JSON API
# --------------------------------------------------------------------------- #
@bp.get("/api/items")
@login_required
def api_list():
    items, today, window = filtered_items(request.args)
    return ok([it.to_dict(today, window) for it in items])


@bp.post("/api/items")
@login_required
def api_create():
    item, errors = create_item(request_data(request))
    if not item:
        return fail(_("Validation failed."), 400, errors)
    return ok(item.to_dict(user_today(), current_user.reminder_window_days), 201)


@bp.get("/api/items/<int:item_id>")
@login_required
def api_get(item_id):
    item = owned_item_or_404(item_id)
    return ok(item.to_dict(user_today(), current_user.reminder_window_days))


@bp.put("/api/items/<int:item_id>")
@login_required
def api_update(item_id):
    item = owned_item_or_404(item_id)
    errors = update_item(item, request_data(request))
    if errors:
        return fail(_("Validation failed."), 400, errors)
    return ok(item.to_dict(user_today(), current_user.reminder_window_days))


@bp.delete("/api/items/<int:item_id>")
@login_required
def api_delete(item_id):
    delete_item(owned_item_or_404(item_id))
    return ok()


@bp.post("/api/items/<int:item_id>/status")
@login_required
def api_status(item_id):
    item = owned_item_or_404(item_id)
    status = request_data(request).get("status", "")
    if not set_status(item, status):
        return fail(_("Status must be one of: available, consumed, discarded."), 400)
    return ok(item.to_dict(user_today(), current_user.reminder_window_days))

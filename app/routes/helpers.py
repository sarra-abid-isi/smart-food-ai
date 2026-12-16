"""Small helpers shared by the route modules."""
from flask import jsonify
from flask_login import current_user

from app.models import FoodItem
from app.services.expiry_service import local_today


def ok(data=None, status=200, **extra):
    body = {"ok": True}
    if data is not None:
        body["data"] = data
    body.update(extra)
    return jsonify(body), status


def fail(message, status=400, errors=None):
    body = {"ok": False, "error": message}
    if errors:
        body["errors"] = errors
    return jsonify(body), status


def owned_item_or_404(item_id: int) -> FoodItem:
    """Ownership check on EVERY access: another user's item looks 'not found'."""
    return FoodItem.query.filter_by(id=item_id, user_id=current_user.id).first_or_404()


def user_today():
    return local_today(current_user.timezone)


def request_data(req) -> dict:
    """JSON body for API calls, form fields otherwise."""
    if req.is_json:
        return req.get_json(silent=True) or {}
    return req.form.to_dict()

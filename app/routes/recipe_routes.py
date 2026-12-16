from flask import Blueprint, render_template, request
from flask_login import current_user, login_required

from app.models import FoodItem
from app.routes.helpers import ok, user_today
from app.services.recipe_service import suggest

bp = Blueprint("recipes", __name__)


def _selection(args):
    available = current_user.items.filter_by(status="available").order_by(FoodItem.name).all()
    ids = {int(i) for i in args.getlist("ingredients") if i.isdigit()}
    selected = [it for it in available if it.id in ids] if ids else available
    excluded = {e.strip() for e in args.get("exclude", "").split(",") if e.strip()}
    return available, selected, excluded


@bp.route("/recipes")
@login_required
def recipes():
    available, selected, excluded = _selection(request.args)
    results = suggest(selected, user_today(), current_user.reminder_window_days, excluded)
    return render_template("recipes.html", available=available,
                           selected_ids={it.id for it in selected},
                           exclude=request.args.get("exclude", ""), results=results)


@bp.get("/api/recipes/suggestions")
@login_required
def api_suggestions():
    _available, selected, excluded = _selection(request.args)
    return ok(suggest(selected, user_today(), current_user.reminder_window_days, excluded))

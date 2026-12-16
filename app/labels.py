"""Human-readable labels for stored codes.

Codes (e.g. "use_by") are stored in the database; labels are what the user sees.
Every label goes through lazy_gettext so French/Arabic translations can be added
with Flask-Babel without touching the templates (see README > Localization).
"""
from flask_babel import lazy_gettext as _l

CATEGORY_LABELS = {
    "fruit": _l("Fruit"), "vegetable": _l("Vegetable"), "dairy": _l("Dairy"),
    "bakery": _l("Bakery"), "meat": _l("Meat"), "fish": _l("Fish"), "eggs": _l("Eggs"),
    "drinks": _l("Drinks"), "canned": _l("Canned food"), "frozen": _l("Frozen food"),
    "snacks": _l("Snacks"), "other": _l("Other"),
}
UNIT_LABELS = {"pcs": _l("pcs"), "g": "g", "kg": "kg", "ml": "ml", "l": "L", "pack": _l("pack")}
STORAGE_LABELS = {"fridge": _l("Fridge"), "freezer": _l("Freezer"), "pantry": _l("Pantry"),
                  "counter": _l("Counter"), "other": _l("Other")}
DATE_TYPE_LABELS = {"use_by": _l("Use-by / expiry"), "best_before": _l("Best before"),
                    "none": _l("No date")}
ITEM_STATUS_LABELS = {"available": _l("Available"), "consumed": _l("Consumed"),
                      "discarded": _l("Discarded")}
EXPIRY_STATE_LABELS = {
    "expired": _l("Date passed"), "due_today": _l("Due today"), "due_soon": _l("Due soon"),
    "upcoming": _l("Upcoming"), "no_date": _l("No date"), "inactive": _l("Inactive"),
}
EXPIRY_STATE_BADGES = {
    "expired": "danger", "due_today": "warning", "due_soon": "warning",
    "upcoming": "success", "no_date": "secondary", "inactive": "light",
}
ACTION_LABELS = {
    "created": _l("Added"), "updated": _l("Edited"), "deleted": _l("Deleted"),
    "consumed": _l("Marked consumed"), "discarded": _l("Marked discarded"),
    "available": _l("Marked available"),
}

# Map classifier class names to an inventory category (used to pre-fill the form).
# Extend this when you add classes to the model.
CLASS_TO_CATEGORY = {
    "apple": "fruit", "banana": "fruit", "orange": "fruit", "lemon": "fruit",
    "pear": "fruit", "strawberry": "fruit", "grape": "fruit", "kiwi": "fruit",
    "peach": "fruit", "mango": "fruit", "pineapple": "fruit", "watermelon": "fruit",
    "tomato": "vegetable", "potato": "vegetable", "onion": "vegetable",
    "cucumber": "vegetable", "carrot": "vegetable", "pepper": "vegetable",
    "eggplant": "vegetable", "cauliflower": "vegetable", "cabbage": "vegetable",
    "zucchini": "vegetable", "corn": "vegetable", "ginger": "vegetable",
    "bread": "bakery", "milk": "dairy", "cheese": "dairy", "yoghurt": "dairy",
    "yogurt": "dairy", "egg": "eggs",
}


def all_labels():
    return {
        "category": CATEGORY_LABELS, "unit": UNIT_LABELS, "storage": STORAGE_LABELS,
        "date_type": DATE_TYPE_LABELS, "item_status": ITEM_STATUS_LABELS,
        "state": EXPIRY_STATE_LABELS, "badge": EXPIRY_STATE_BADGES, "action": ACTION_LABELS,
    }

"""Validation and update helpers shared by the HTML pages and the JSON API."""
from __future__ import annotations

from datetime import date

from app.models import (CATEGORIES, DATE_TYPES, STORAGE_LOCATIONS, UNITS, FoodItem)


def _parse_date(value, field, errors):
    if value in (None, ""):
        return None
    if isinstance(value, date):
        return value
    try:
        return date.fromisoformat(str(value).strip())
    except ValueError:
        errors[field] = "Use the format YYYY-MM-DD."
        return None


def validate_item(data: dict, partial: bool = False) -> tuple[dict, dict]:
    """Return (clean_values, errors). `partial=True` for PUT with some fields."""
    clean, errors = {}, {}

    def present(key):
        return (not partial) or key in data

    if present("name"):
        name = (data.get("name") or "").strip()
        if not name:
            errors["name"] = "Name is required."
        elif len(name) > 120:
            errors["name"] = "Name is too long (max 120 characters)."
        clean["name"] = name

    for key, allowed, default in (("category", CATEGORIES, "other"),
                                  ("unit", UNITS, "pcs"),
                                  ("storage_location", STORAGE_LOCATIONS, "fridge"),
                                  ("date_type", DATE_TYPES, "none")):
        if present(key):
            value = (data.get(key) or default).strip()
            if value not in allowed:
                errors[key] = f"Choose one of: {', '.join(allowed)}."
            clean[key] = value

    if present("quantity"):
        try:
            qty = float(data.get("quantity", 1) or 1)
            if qty <= 0 or qty > 100000:
                raise ValueError
            clean["quantity"] = qty
        except (TypeError, ValueError):
            errors["quantity"] = "Quantity must be a positive number."

    if present("purchase_date"):
        clean["purchase_date"] = _parse_date(data.get("purchase_date"), "purchase_date", errors)
    if present("date_value"):
        clean["date_value"] = _parse_date(data.get("date_value"), "date_value", errors)

    if present("notes"):
        notes = (data.get("notes") or "").strip()
        clean["notes"] = notes[:500] or None

    # Consistency between the date and its type
    dv = clean.get("date_value")
    dt = clean.get("date_type")
    if not partial or ("date_value" in clean and "date_type" in clean):
        if dv is not None and dt == "none":
            errors["date_type"] = "Choose whether this date is a use-by or a best-before date."
        if dv is None and dt in {"use_by", "best_before"} and "date_value" not in errors:
            errors["date_value"] = "Enter the date, or set the date type to 'No date'."
    pd = clean.get("purchase_date")
    if pd and pd > date.today():
        errors["purchase_date"] = "Purchase date cannot be in the future."
    return clean, errors


def apply(item: FoodItem, clean: dict) -> FoodItem:
    for key, value in clean.items():
        setattr(item, key, value)
    if item.date_value is None:
        item.date_type = "none"
    return item

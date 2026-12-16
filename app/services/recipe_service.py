"""Transparent recipe suggestions (no generative AI).

score = (required ingredients available / required ingredients)
        + 0.15 x (number of matched items that are due today or due soon)
Items whose date has passed are NOT used to boost recipes.
"""
from __future__ import annotations

import unicodedata

from app.models import Recipe
from app.services.expiry_service import compute_expiry

URGENCY_BONUS = 0.15


def normalise(name: str) -> str:
    name = unicodedata.normalize("NFKD", name or "")
    name = "".join(ch for ch in name if not unicodedata.combining(ch)).lower().strip()
    words = []
    for w in name.replace("-", " ").split():
        if w.endswith("ies") and len(w) > 4:
            w = w[:-3] + "y"
        elif w.endswith("oes") and len(w) > 4:
            w = w[:-2]
        elif w.endswith("s") and not w.endswith("ss") and len(w) > 3:
            w = w[:-1]
        words.append(w)
    return " ".join(words)


def ingredient_matches(ingredient: str, item_name: str) -> bool:
    ing, item = normalise(ingredient), normalise(item_name)
    if not ing or not item:
        return False
    return ing == item or ing in item.split() or (" " in ing and ing in item)


def suggest(items, today, window_days=3, excluded: set[str] | None = None, limit=10):
    """items: available FoodItem objects selected by the user."""
    excluded = {normalise(e) for e in (excluded or set())}
    usable = [it for it in items if normalise(it.name) not in excluded]
    states = {it.id: compute_expiry(it, today, window_days).state for it in usable}

    results = []
    for recipe in Recipe.query.order_by(Recipe.title).all():
        required = [i for i in recipe.ingredients if not i.optional]
        if not required:
            continue
        rows, matched_required, urgent = [], 0, 0
        for ing in recipe.ingredients:
            match = next((it for it in usable if ingredient_matches(ing.ingredient_name, it.name)),
                         None)
            state = states.get(match.id) if match else None
            rows.append({"name": ing.ingredient_name, "quantity": ing.quantity_text,
                         "optional": ing.optional, "available": match is not None,
                         "item_id": match.id if match else None,
                         "item_name": match.name if match else None,
                         "item_state": state})
            if match and not ing.optional:
                matched_required += 1
            if match and state in {"due_today", "due_soon"}:
                urgent += 1
        if matched_required == 0:
            continue
        coverage = matched_required / len(required)
        results.append({
            "id": recipe.id, "title": recipe.title, "instructions": recipe.instructions,
            "preparation_minutes": recipe.preparation_minutes,
            "tags": [t for t in (recipe.tags or "").split(",") if t],
            "ingredients": rows,
            "missing": [r["name"] for r in rows if not r["available"] and not r["optional"]],
            "coverage": round(coverage, 2),
            "urgent_items_used": urgent,
            "score": round(coverage + URGENCY_BONUS * urgent, 3),
        })
    results.sort(key=lambda r: (-r["score"], r["preparation_minutes"], r["title"]))
    return results[:limit]

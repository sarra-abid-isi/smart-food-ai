"""Demo data: a demo account, items with dates around 'today', and curated recipes.

Run:  flask --app run.py seed-demo          (add --reset to start over)
Login: demo@smartfood.local / demo12345   (change or remove before any real deployment)
"""
from datetime import timedelta

from app.extensions import db
from app.models import (ActivityLog, FoodItem, OcrLog, Recipe, RecipeIngredient,
                        RecognitionLog, Reminder, User, log_activity)
from app.services.expiry_service import local_today
from app.services.reminder_service import sync_item_reminders

DEMO_EMAIL = "demo@smartfood.local"
DEMO_PASSWORD = "demo12345"

# (title, minutes, tags, [(ingredient, quantity, optional)], instructions)
# Short original instructions written for this project.
RECIPES = [
    ("Shakshuka", 25, "vegetarian,tunisian",
     [("tomato", "4", False), ("onion", "1", False), ("egg", "3-4", False),
      ("pepper", "1", True)],
     "Soften the chopped onion (and pepper) in oil. Add chopped tomatoes, salt and spices; "
     "simmer 10 minutes. Make small wells, crack in the eggs, cover and cook until set."),
    ("Tomato and cucumber salad", 10, "vegetarian,vegan,quick",
     [("tomato", "2", False), ("cucumber", "1", False), ("onion", "1/2", False),
      ("lemon", "1/2", True)],
     "Dice everything finely, season with salt, olive oil and lemon juice. Serve fresh."),
    ("Banana smoothie", 5, "vegetarian,quick",
     [("banana", "2", False), ("milk", "250 ml", False), ("yoghurt", "1 pot", True)],
     "Blend the banana with the milk (and yoghurt) until smooth. Serve immediately."),
    ("French toast", 15, "vegetarian",
     [("bread", "4 slices", False), ("egg", "2", False), ("milk", "100 ml", False)],
     "Whisk eggs and milk. Soak the bread slices briefly and cook in a hot pan "
     "until golden on both sides."),
    ("Potato omelette", 30, "vegetarian",
     [("potato", "3", False), ("egg", "4", False), ("onion", "1", True)],
     "Cook thin potato slices (and onion) in oil until tender. Pour beaten eggs over, "
     "cook gently, then flip with a plate to finish the other side."),
    ("Cheese toast", 10, "vegetarian,quick",
     [("bread", "2 slices", False), ("cheese", "50 g", False), ("tomato", "1", True)],
     "Top the bread with cheese (and tomato slices). Toast in the oven or a pan "
     "until the cheese melts."),
    ("Carrot salad", 10, "vegan,quick",
     [("carrot", "3", False), ("lemon", "1/2", False)],
     "Grate the carrots, add lemon juice, olive oil, salt and a pinch of cumin."),
    ("Fruit salad", 10, "vegan,quick",
     [("apple", "1", False), ("banana", "1", False), ("orange", "1", False)],
     "Cut the fruit into pieces, mix, and add a little orange juice so the apple "
     "does not brown."),
    ("Yoghurt fruit bowl", 5, "vegetarian,quick",
     [("yoghurt", "1 pot", False), ("banana", "1", True), ("apple", "1", True)],
     "Pour the yoghurt into a bowl and top with sliced fruit."),
    ("Roasted vegetables", 40, "vegan",
     [("potato", "3", False), ("carrot", "2", False), ("onion", "1", False)],
     "Cut the vegetables into chunks, toss with oil and salt, roast at 200 °C "
     "for about 35 minutes, turning once."),
    ("Vegetable soup", 35, "vegan",
     [("potato", "2", False), ("carrot", "2", False), ("onion", "1", False),
      ("tomato", "2", True)],
     "Sweat the onion, add the chopped vegetables and cover with water. Simmer "
     "25 minutes, season and blend if you like."),
    ("Mashed potatoes", 25, "vegetarian",
     [("potato", "4", False), ("milk", "100 ml", False)],
     "Boil peeled potatoes until soft, drain, and mash with warm milk, salt and butter."),
]

# (name, category, qty, unit, location, days_from_today or None, date_type, days_since_purchase)
DEMO_ITEMS = [
    ("Milk", "dairy", 1, "l", "fridge", 0, "use_by", 4),
    ("Yoghurt", "dairy", 4, "pcs", "fridge", 1, "use_by", 5),
    ("Tomato", "vegetable", 6, "pcs", "fridge", 2, "best_before", 2),
    ("Bread", "bakery", 1, "pcs", "counter", -1, "best_before", 3),
    ("Egg", "eggs", 10, "pcs", "fridge", 12, "best_before", 3),
    ("Cheese", "dairy", 200, "g", "fridge", 10, "use_by", 2),
    ("Banana", "fruit", 5, "pcs", "counter", 3, "best_before", 2),
    ("Apple", "fruit", 4, "pcs", "fridge", None, "none", 1),
    ("Onion", "vegetable", 1, "kg", "pantry", None, "none", 6),
    ("Potato", "vegetable", 2, "kg", "pantry", 20, "best_before", 6),
    ("Carrot", "vegetable", 500, "g", "fridge", 6, "best_before", 2),
]


def seed_recipes() -> int:
    created = 0
    for title, minutes, tags, ingredients, instructions in RECIPES:
        if Recipe.query.filter_by(title=title).first():
            continue
        recipe = Recipe(title=title, preparation_minutes=minutes, tags=tags,
                        instructions=instructions)
        for name, qty, optional in ingredients:
            recipe.ingredients.append(RecipeIngredient(ingredient_name=name, quantity_text=qty,
                                                       optional=optional))
        db.session.add(recipe)
        created += 1
    db.session.commit()
    return created


def _clear_user(user):
    for model in (Reminder, RecognitionLog, OcrLog, ActivityLog):
        model.query.filter_by(user_id=user.id).delete()
    for item in user.items.all():
        db.session.delete(item)
    db.session.commit()


def seed(reset: bool = False) -> str:
    recipes = seed_recipes()
    user = User.query.filter_by(email=DEMO_EMAIL).first()
    if user and reset:
        _clear_user(user)
    if not user:
        user = User(name="Demo user", email=DEMO_EMAIL)
        user.set_password(DEMO_PASSWORD)
        db.session.add(user)
        db.session.commit()
    if user.items.count():
        return (f"Recipes added: {recipes}. Demo user already has items "
                f"(use --reset to recreate). Login: {DEMO_EMAIL} / {DEMO_PASSWORD}")

    today = local_today(user.timezone)
    for name, cat, qty, unit, loc, days, dtype, bought in DEMO_ITEMS:
        item = FoodItem(user_id=user.id, name=name, category=cat, quantity=qty, unit=unit,
                        storage_location=loc, date_type=dtype, status="available",
                        purchase_date=today - timedelta(days=bought),
                        date_value=today + timedelta(days=days) if days is not None else None)
        db.session.add(item)
        db.session.flush()
        log_activity(user.id, "created", item, note="demo data")
        sync_item_reminders(item, user)
    db.session.commit()
    return (f"Recipes added: {recipes}. Demo items: {len(DEMO_ITEMS)}. "
            f"Login: {DEMO_EMAIL} / {DEMO_PASSWORD}")

from datetime import date, timedelta

from app.services.recipe_service import ingredient_matches, normalise


def test_normalise_plurals_and_accents():
    assert normalise("Tomatoes") == "tomato"
    assert normalise("Œufs") != ""      # accents removed safely
    assert normalise("Strawberries") == "strawberry"


def test_ingredient_matching():
    assert ingredient_matches("milk", "Milk carton")
    assert ingredient_matches("egg", "Eggs")
    assert not ingredient_matches("egg", "Eggplant")


def test_suggestions_rank_by_availability_and_urgency(app, client, alice):
    with app.app_context():
        from app.seed import seed_recipes
        seed_recipes()
    soon = (date.today() + timedelta(days=1)).isoformat()
    for name in ("Potato", "Egg", "Onion"):
        client.post("/api/items", json={"name": name, "date_value": soon,
                                        "date_type": "best_before"})
    results = client.get("/api/recipes/suggestions").json["data"]
    assert results[0]["title"] == "Potato omelette"
    assert results[0]["coverage"] == 1.0 and results[0]["missing"] == []
    excluded = client.get("/api/recipes/suggestions?exclude=egg").json["data"]
    assert all(r["title"] != "Potato omelette" or r["missing"] for r in excluded)

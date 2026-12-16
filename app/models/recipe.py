from app.extensions import db


class Recipe(db.Model):
    __tablename__ = "recipes"

    id = db.Column(db.Integer, primary_key=True)
    title = db.Column(db.String(160), nullable=False, unique=True)
    instructions = db.Column(db.Text, nullable=False)
    preparation_minutes = db.Column(db.Integer, nullable=False, default=15)
    tags = db.Column(db.String(160), nullable=True)  # comma-separated, e.g. "vegetarian,quick"

    ingredients = db.relationship("RecipeIngredient", backref="recipe", lazy="joined",
                                  cascade="all, delete-orphan")


class RecipeIngredient(db.Model):
    __tablename__ = "recipe_ingredients"

    id = db.Column(db.Integer, primary_key=True)
    recipe_id = db.Column(db.Integer, db.ForeignKey("recipes.id"), nullable=False, index=True)
    ingredient_name = db.Column(db.String(80), nullable=False)   # normalised, e.g. "tomato"
    quantity_text = db.Column(db.String(60), nullable=True)      # e.g. "2 medium"
    optional = db.Column(db.Boolean, default=False, nullable=False)

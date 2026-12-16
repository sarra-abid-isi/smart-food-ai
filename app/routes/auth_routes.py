import re
from urllib.parse import urlparse

from flask import Blueprint, flash, redirect, render_template, request, url_for
from flask_babel import gettext as _
from flask_login import current_user, login_required, login_user, logout_user

from app.extensions import db
from app.models import User
from app.routes.helpers import fail, ok, request_data

bp = Blueprint("auth", __name__)

EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def _register(data):
    name = (data.get("name") or "").strip()
    email = (data.get("email") or "").strip().lower()
    password = data.get("password") or ""
    confirm = data.get("confirm_password", password)
    errors = {}
    if not name:
        errors["name"] = _("Name is required.")
    if not EMAIL_RE.match(email):
        errors["email"] = _("Enter a valid email address.")
    elif User.query.filter_by(email=email).first():
        errors["email"] = _("An account with this email already exists.")
    if len(password) < 8:
        errors["password"] = _("Password must be at least 8 characters.")
    elif password != confirm:
        errors["confirm_password"] = _("Passwords do not match.")
    if errors:
        return None, errors
    user = User(name=name[:120], email=email)
    user.set_password(password)
    db.session.add(user)
    db.session.commit()
    return user, {}


def _authenticate(data):
    email = (data.get("email") or "").strip().lower()
    user = User.query.filter_by(email=email).first()
    if user and user.check_password(data.get("password") or ""):
        return user
    return None


def _safe_next(target):
    """Only allow redirects to local paths (prevents open redirects)."""
    if target and urlparse(target).netloc == "" and target.startswith("/") \
            and not target.startswith("//"):
        return target
    return url_for("main.dashboard")


# ----------------------------- HTML pages --------------------------------- #
@bp.route("/register", methods=["GET", "POST"])
def register():
    if current_user.is_authenticated:
        return redirect(url_for("main.dashboard"))
    errors, form = {}, {}
    if request.method == "POST":
        form = request.form.to_dict()
        user, errors = _register(form)
        if user:
            login_user(user)
            flash(_("Welcome to SmartFood AI, %(name)s!", name=user.name), "success")
            return redirect(url_for("main.dashboard"))
    form.pop("password", None)
    form.pop("confirm_password", None)
    return render_template("register.html", errors=errors, form=form)


@bp.route("/login", methods=["GET", "POST"])
def login():
    if current_user.is_authenticated:
        return redirect(url_for("main.dashboard"))
    error = None
    if request.method == "POST":
        user = _authenticate(request.form)
        if user:
            login_user(user, remember=bool(request.form.get("remember")))
            return redirect(_safe_next(request.args.get("next")))
        error = _("Incorrect email or password.")
    return render_template("login.html", error=error,
                           email=request.form.get("email", ""))


@bp.route("/logout", methods=["POST"])
@login_required
def logout():
    logout_user()
    flash(_("You have been logged out."), "info")
    return redirect(url_for("main.index"))


# ------------------------------- JSON API --------------------------------- #
@bp.post("/api/auth/register")
def api_register():
    user, errors = _register(request_data(request))
    if not user:
        return fail(_("Registration failed."), 400, errors)
    login_user(user)
    return ok({"id": user.id, "name": user.name, "email": user.email}, 201)


@bp.post("/api/auth/login")
def api_login():
    user = _authenticate(request_data(request))
    if not user:
        return fail(_("Incorrect email or password."), 401)
    login_user(user)
    return ok({"id": user.id, "name": user.name, "email": user.email})


@bp.post("/api/auth/logout")
@login_required
def api_logout():
    logout_user()
    return ok()

from app.extensions import db
from app.models import User
from tests.conftest import login, make_user


def test_register_hashes_password(app, client):
    r = client.post("/api/auth/register", json={"name": "Bob", "email": "Bob@Example.com",
                                                "password": "longpassword"})
    assert r.status_code == 201
    with app.app_context():
        user = User.query.filter_by(email="bob@example.com").one()
        assert user.password_hash != "longpassword"
        assert user.check_password("longpassword")


def test_register_validation(client):
    r = client.post("/api/auth/register", json={"name": "", "email": "nope", "password": "123"})
    assert r.status_code == 400
    assert set(r.json["errors"]) >= {"name", "email", "password"}


def test_duplicate_email_rejected(app, client):
    make_user(app)
    r = client.post("/api/auth/register", json={"name": "A", "email": "alice@example.com",
                                                "password": "password123"})
    assert r.status_code == 400 and "email" in r.json["errors"]


def test_login_wrong_password(app, client):
    make_user(app)
    assert login(client, password="wrong-pass").status_code == 401


def test_login_logout(app, client):
    make_user(app)
    assert login(client).status_code == 200
    assert client.get("/api/items").status_code == 200
    assert client.post("/api/auth/logout").status_code == 200
    assert client.get("/api/items").status_code == 401


def test_protected_page_redirects_to_login(client):
    r = client.get("/dashboard")
    assert r.status_code == 302 and "/login" in r.location


def test_html_register_and_login_flow(app, client):
    r = client.post("/register", data={"name": "Carl", "email": "carl@example.com",
                                       "password": "password123",
                                       "confirm_password": "password123"})
    assert r.status_code == 302
    client.post("/logout")
    r = client.post("/login?next=/inventory", data={"email": "carl@example.com",
                                                    "password": "password123"})
    assert r.status_code == 302 and r.location.endswith("/inventory")


def test_open_redirect_blocked(app, client):
    make_user(app)
    r = client.post("/login?next=https://evil.example.com",
                    data={"email": "alice@example.com", "password": "password123"})
    assert r.location.endswith("/dashboard")


def test_delete_account_removes_everything(app, client, alice):
    client.post("/api/items", json={"name": "Milk", "date_value": "2030-01-01",
                                    "date_type": "use_by"})
    r = client.post("/settings/delete-account", data={"password": "password123"})
    assert r.status_code == 302
    with app.app_context():
        assert db.session.get(User, alice) is None

import io
import sys
from pathlib import Path

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import create_app  # noqa: E402
from app.config import TestingConfig  # noqa: E402
from app.extensions import db  # noqa: E402
from app.models import User  # noqa: E402


@pytest.fixture()
def app(tmp_path):
    class Cfg(TestingConfig):
        UPLOAD_DIR = tmp_path / "uploads"
        MODEL_DIR = tmp_path / "no_model"      # no model -> manual-entry path

    application = create_app(Cfg)
    yield application
    with application.app_context():
        db.session.remove()
        db.drop_all()


@pytest.fixture()
def client(app):
    return app.test_client()


def make_user(app, email="alice@example.com", password="password123", **kwargs):
    with app.app_context():
        user = User(name=kwargs.pop("name", "Alice"), email=email, **kwargs)
        user.set_password(password)
        db.session.add(user)
        db.session.commit()
        return user.id


def login(client, email="alice@example.com", password="password123"):
    return client.post("/api/auth/login", json={"email": email, "password": password})


@pytest.fixture()
def alice(app, client):
    uid = make_user(app)
    assert login(client).status_code == 200
    return uid


def image_bytes(fmt="PNG", size=(64, 64), color=(200, 30, 30)):
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, fmt)
    buf.seek(0)
    return buf

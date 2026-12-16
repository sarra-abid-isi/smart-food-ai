"""Phone access (Wi-Fi) and mobile layout."""
from app import start_scheduler
from app.net import lan_ip, qr_svg


def test_phone_page_requires_login(client):
    assert client.get("/phone").status_code == 302


def test_phone_page_shows_qr_and_lan_hint(client, alice, monkeypatch):
    monkeypatch.setattr("app.routes.main_routes.lan_url", lambda port: f"http://192.168.1.50:{port}/")
    r = client.get("/phone")
    assert r.status_code == 200
    assert b"http://192.168.1.50:" in r.data
    assert b"<svg" in r.data                       # QR code rendered inline
    assert b"python run.py --lan" in r.data        # not started in LAN mode in tests


def test_qr_svg_and_lan_ip_helpers():
    assert qr_svg("http://192.168.1.50:5000/").startswith("<svg")
    ip = lan_ip()
    assert ip is None or not ip.startswith("127.")


def test_pages_have_iphone_meta_and_local_assets(client, alice):
    html = client.get("/dashboard").data
    assert b"viewport-fit=cover" in html
    assert b"apple-touch-icon" in html
    assert b"vendor/bootstrap/bootstrap.min.css" in html
    assert b"cdn.jsdelivr" not in html             # works on a Wi-Fi without internet
    assert b"sf-tabbar" in html                    # bottom tab bar for phones
    for path in ("/static/manifest.json", "/static/icons/apple-touch-icon.png",
                 "/static/vendor/bootstrap-icons/fonts/bootstrap-icons.woff2"):
        assert client.get(path).status_code == 200, path


def test_create_app_does_not_start_scheduler(app):
    # CLI commands and tests must not start background threads
    assert "scheduler" not in app.extensions
    assert start_scheduler(app) is None            # disabled by TestingConfig

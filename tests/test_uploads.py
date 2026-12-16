import io

from tests.conftest import image_bytes


def post_image(client, url, data, name):
    return client.post(url, data={"image": (data, name)}, content_type="multipart/form-data")


def test_valid_png_and_jpg(client, alice):
    assert post_image(client, "/api/recognition/predict", image_bytes("PNG"), "a.png").status_code == 200
    assert post_image(client, "/api/recognition/predict", image_bytes("JPEG"), "a.jpg").status_code == 200


def test_wrong_extension(client, alice):
    r = post_image(client, "/api/recognition/predict", image_bytes("PNG"), "a.gif")
    assert r.status_code == 400 and "JPG or PNG" in r.json["error"]


def test_fake_image_with_image_extension(client, alice):
    r = post_image(client, "/api/recognition/predict", io.BytesIO(b"not an image"), "a.jpg")
    assert r.status_code == 400


def test_corrupt_truncated_image(client, alice):
    data = image_bytes("JPEG", size=(200, 200)).getvalue()[:300]
    r = post_image(client, "/api/recognition/predict", io.BytesIO(data), "a.jpg")
    assert r.status_code == 400


def test_other_real_format_renamed_to_png(client, alice):
    r = post_image(client, "/api/recognition/predict", image_bytes("GIF"), "a.png")
    assert r.status_code == 400


def test_too_small_image(client, alice):
    r = post_image(client, "/api/recognition/predict", image_bytes(size=(10, 10)), "a.png")
    assert r.status_code == 400


def test_oversized_file(app, client, alice):
    big = io.BytesIO(b"0" * (app.config["MAX_CONTENT_LENGTH"] + 10))
    r = post_image(client, "/api/recognition/predict", big, "big.jpg")
    assert r.status_code == 413


def test_missing_file(client, alice):
    r = client.post("/api/recognition/predict", data={}, content_type="multipart/form-data")
    assert r.status_code == 400


def test_upload_requires_login(client):
    r = post_image(client, "/api/recognition/predict", image_bytes(), "a.png")
    assert r.status_code == 401


def test_ocr_without_engine_reports_clearly(client, alice, monkeypatch):
    from app.services import ocr_service

    def boom(*_a, **_k):
        raise ocr_service.OcrUnavailable("No OCR engine available.")
    monkeypatch.setattr(ocr_service, "read_text", boom)
    r = post_image(client, "/api/ocr/scan-date", image_bytes(), "label.png")
    assert r.status_code == 503 and "OCR" in r.json["error"]


def test_ocr_returns_candidates_but_saves_nothing(app, client, alice, monkeypatch):
    from app.services import ocr_service
    monkeypatch.setattr(ocr_service, "read_text", lambda *a, **k: ("BEST BEFORE 03/04/2027", "fake"))
    r = post_image(client, "/api/ocr/scan-date", image_bytes(), "label.png")
    data = r.json["data"]
    assert data["parser_status"] == "needs_clarification"
    assert data["requires_confirmation"] is True
    assert client.get("/api/items").json["data"] == []

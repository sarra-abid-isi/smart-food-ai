from app.extensions import db
from app.models import ActivityLog, FoodItem, OcrLog
from tests.conftest import image_bytes, login, make_user

MILK = {"name": "Milk", "category": "dairy", "quantity": 1, "unit": "l",
        "storage_location": "fridge", "date_value": "2030-01-10", "date_type": "use_by"}


def test_crud_flow(client, alice):
    r = client.post("/api/items", json=MILK)
    assert r.status_code == 201
    item_id = r.json["data"]["id"]
    assert r.json["data"]["date_value"] == "2030-01-10"

    assert client.get(f"/api/items/{item_id}").json["data"]["name"] == "Milk"
    r = client.put(f"/api/items/{item_id}", json={"quantity": 2})
    assert r.status_code == 200 and r.json["data"]["quantity"] == 2

    r = client.post(f"/api/items/{item_id}/status", json={"status": "consumed"})
    assert r.json["data"]["status"] == "consumed"
    assert client.get("/api/items").json["data"] == []           # default: available only
    assert len(client.get("/api/items?item_status=consumed").json["data"]) == 1

    assert client.delete(f"/api/items/{item_id}").status_code == 200
    assert client.get(f"/api/items/{item_id}").status_code == 404


def test_validation_errors(client, alice):
    r = client.post("/api/items", json={"name": "", "quantity": -1, "category": "rocks",
                                        "date_value": "31/12/2030"})
    assert r.status_code == 400
    assert {"name", "quantity", "category", "date_value"} <= set(r.json["errors"])


def test_date_requires_type_and_type_requires_date(client, alice):
    r = client.post("/api/items", json={"name": "Milk", "date_value": "2030-01-01",
                                        "date_type": "none"})
    assert "date_type" in r.json["errors"]
    r = client.post("/api/items", json={"name": "Milk", "date_type": "use_by"})
    assert "date_value" in r.json["errors"]


def test_sort_by_nearest_date_and_filters(client, alice):
    for name, d in [("Late", "2031-01-01"), ("Soon", "2030-01-01"), ("NoDate", "")]:
        client.post("/api/items", json={"name": name, "date_value": d,
                                        "date_type": "best_before" if d else "none"})
    names = [i["name"] for i in client.get("/api/items").json["data"]]
    assert names == ["Soon", "Late", "NoDate"]
    assert [i["name"] for i in client.get("/api/items?q=soo").json["data"]] == ["Soon"]
    assert [i["name"] for i in client.get("/api/items?state=no_date").json["data"]] == ["NoDate"]


def test_cross_user_access_is_blocked(app, client, alice):
    item_id = client.post("/api/items", json=MILK).json["data"]["id"]
    client.post("/api/auth/logout")
    make_user(app, email="mallory@example.com", name="Mallory")
    login(client, "mallory@example.com")
    assert client.get(f"/api/items/{item_id}").status_code == 404
    assert client.put(f"/api/items/{item_id}", json={"name": "x"}).status_code == 404
    assert client.delete(f"/api/items/{item_id}").status_code == 404
    assert client.post(f"/api/items/{item_id}/status", json={"status": "consumed"}).status_code == 404
    assert client.get(f"/items/{item_id}").status_code == 404
    assert client.get(f"/uploads/item/{item_id}").status_code == 404
    assert client.get("/api/items").json["data"] == []


def test_invalid_id(client, alice):
    assert client.get("/api/items/999999").status_code == 404


def test_unauthenticated_api_returns_401(client):
    assert client.get("/api/items").status_code == 401
    assert client.post("/api/items", json=MILK).status_code == 401


def test_ocr_date_requires_explicit_confirmation(app, client, alice):
    with app.app_context():
        log = OcrLog(user_id=alice, raw_text="EXP 10/01/2030", parser_status="single_candidate")
        db.session.add(log)
        db.session.commit()
        log_id = log.id
    data = dict(MILK, ocr_log_id=log_id)
    r = client.post("/api/items", json=data)
    assert r.status_code == 400 and "ocr_date_confirmed" in r.json["errors"]
    r = client.post("/api/items", json=dict(data, ocr_date_confirmed=True))
    assert r.status_code == 201
    with app.app_context():
        log = db.session.get(OcrLog, log_id)
        assert log.confirmed_by_user is True and log.food_item_id == r.json["data"]["id"]


def test_photo_from_prediction_is_attached_and_private(app, client, alice):
    r = client.post("/api/recognition/predict",
                    data={"image": (image_bytes(), "food.png")},
                    content_type="multipart/form-data")
    assert r.status_code == 200
    token = r.json["data"]["upload_token"]
    assert r.json["data"]["available"] is False              # no model in tests
    item = client.post("/api/items", json=dict(MILK, upload_token=token)).json["data"]
    assert item["has_image"] is True
    img = client.get(f"/uploads/item/{item['id']}")
    assert img.status_code == 200 and img.mimetype == "image/jpeg"


def test_forged_upload_token_is_ignored(client, alice):
    item = client.post("/api/items", json=dict(MILK, upload_token="../../etc/passwd")).json["data"]
    assert item["has_image"] is False


def test_add_form_prefills_purchase_date_with_today(app, client, alice):
    from app.models import User
    from app.services.expiry_service import local_today
    with app.app_context():
        today = local_today(db.session.get(User, alice).timezone).isoformat()
    page = client.get("/items/new").get_data(as_text=True)
    assert f'name="purchase_date" value="{today}"' in page
    # After a failed save, the form shows what the user submitted, not today.
    page = client.post("/items/new", data={**MILK, "name": "", "purchase_date": "2020-05-01"}).get_data(as_text=True)
    assert 'name="purchase_date" value="2020-05-01"' in page


def test_html_add_and_status_pages(app, client, alice):
    r = client.post("/items/new", data=MILK)
    assert r.status_code == 302
    with app.app_context():
        item = FoodItem.query.one()
        assert ActivityLog.query.filter_by(action="created").count() == 1
    assert client.get(f"/items/{item.id}").status_code == 200
    r = client.post(f"/items/{item.id}/status", data={"status": "discarded"})
    assert r.status_code == 302
    assert b"Milk" in client.get("/history").data

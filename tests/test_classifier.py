"""Integration test of the Flask classifier with an exported model.

Builds a tiny random model in the same format as the Colab export
(state_dict + class_names.json + model_config.json). Skipped if PyTorch
is not installed.
"""
import json
import os
import time

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from PIL import Image  # noqa: E402

from app.services import food_classifier  # noqa: E402


@pytest.fixture()
def model_dir(tmp_path):
    names = ["apple", "banana", "tomato"]
    model = food_classifier.build_model("mobilenet_v3_small", len(names))
    torch.save(model.state_dict(), tmp_path / "model.pth")
    (tmp_path / "class_names.json").write_text(json.dumps(names))
    (tmp_path / "model_config.json").write_text(json.dumps({
        "model_version": "test-1", "architecture": "mobilenet_v3_small", "num_classes": 3,
        "preprocessing": {"resize": 256, "crop": 224, "mean": [0.485, 0.456, 0.406],
                          "std": [0.229, 0.224, 0.225]},
        "thresholds": {"min_top_score": 0.99, "min_margin": 0.5}}))
    return tmp_path


def test_predict_returns_top_k_and_flags_uncertain(model_dir):
    result = food_classifier.predict(Image.new("RGB", (300, 200), (200, 30, 30)), model_dir)
    assert len(result["predictions"]) == 3
    scores = [p["score"] for p in result["predictions"]]
    assert scores == sorted(scores, reverse=True)
    assert result["uncertain"] is True            # thresholds are very strict here
    assert result["model_version"] == "test-1"


def test_mismatched_class_file_is_rejected(model_dir):
    (model_dir / "class_names.json").write_text(json.dumps(["only_one"]))
    food_classifier._cache.clear()
    status = food_classifier.status(model_dir)
    assert status["available"] is False


def _wait_for_warm_up(timeout=60):
    deadline = time.monotonic() + timeout
    while food_classifier._warming and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not food_classifier._warming, "background model load did not finish"


def test_status_without_wait_loads_model_in_background(model_dir):
    food_classifier._cache.clear()
    status = food_classifier.status(model_dir, wait=False)
    assert status == {"available": True, "loading": True}     # returned before loading
    _wait_for_warm_up()
    status = food_classifier.status(model_dir, wait=False)
    assert status["available"] is True and status["model_version"] == "test-1"
    assert "loading" not in status


def test_status_without_wait_reports_missing_files_without_loading(tmp_path):
    status = food_classifier.status(tmp_path, wait=False)
    assert status["available"] is False and "model.pth" in status["message"]
    assert not food_classifier._warming


def test_failed_background_load_is_reported_until_files_change(model_dir):
    names_file = model_dir / "class_names.json"
    names_file.write_text(json.dumps(["only_one"]))
    food_classifier._cache.clear()
    assert food_classifier.status(model_dir, wait=False)["loading"] is True
    _wait_for_warm_up()
    status = food_classifier.status(model_dir, wait=False)
    assert status["available"] is False and "does not match" in status["message"]
    assert not food_classifier._warming                        # no retry on every page view

    names_file.write_text(json.dumps(["apple", "banana", "tomato"]))
    later = names_file.stat().st_mtime + 5
    os.utime(names_file, (later, later))                       # make sure the mtime changes
    assert food_classifier.status(model_dir, wait=False)["loading"] is True
    _wait_for_warm_up()
    assert food_classifier.status(model_dir, wait=False)["available"] is True


def test_api_predict_with_model(app, client, alice, model_dir):
    app.config["MODEL_DIR"] = model_dir
    food_classifier._cache.clear()
    from tests.conftest import image_bytes
    r = client.post("/api/recognition/predict", data={"image": (image_bytes(), "a.png")},
                    content_type="multipart/form-data")
    data = r.json["data"]
    assert r.status_code == 200 and data["available"] is True
    assert data["recognition_log_id"] and data["predictions"][0]["suggested_category"] in {
        "fruit", "vegetable"}

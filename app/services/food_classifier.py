"""Food-image classifier used by Flask.

Loads the artifacts exported by ml/notebooks/smartfood_training.ipynb:
  ml/artifacts/model.pth          state_dict of the selected model
  ml/artifacts/class_names.json   list of class names, index = model output
  ml/artifacts/model_config.json  architecture, preprocessing, thresholds, version

The preprocessing here MUST be identical to the notebook's evaluation transform:
Resize(resize) -> CenterCrop(crop) -> ToTensor -> Normalize(mean, std).

Scores are raw softmax outputs. They are NOT calibrated probabilities, so the UI
calls them "model score" and asks the user to choose manually when the result is
uncertain (low top score or small gap between the two best classes).
If PyTorch or the artifacts are missing, the app still works: the user simply
selects the food manually.
"""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path

_lock = threading.Lock()
_cache: dict = {}


class ClassifierUnavailable(RuntimeError):
    pass


def build_model(architecture: str, num_classes: int):
    """Same function as in the notebook (keep both in sync)."""
    import torch.nn as nn
    from torchvision import models

    if architecture == "efficientnet_b0":
        model = models.efficientnet_b0(weights=None)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    elif architecture == "mobilenet_v3_small":
        model = models.mobilenet_v3_small(weights=None)
        model.classifier[3] = nn.Linear(model.classifier[3].in_features, num_classes)
    elif architecture == "resnet18":
        model = models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    else:
        raise ClassifierUnavailable(f"Unknown architecture '{architecture}'.")
    return model


def _load(model_dir: Path) -> dict:
    try:
        import torch
        from torchvision import transforms
    except ImportError as exc:
        raise ClassifierUnavailable(
            "PyTorch is not installed. Install requirements-ml.txt to enable recognition."
        ) from exc

    weights = model_dir / "model.pth"
    names_file = model_dir / "class_names.json"
    config_file = model_dir / "model_config.json"
    for f in (weights, names_file, config_file):
        if not f.is_file():
            raise ClassifierUnavailable(
                f"Model file missing: {f.name}. Train the model in Colab and copy the "
                f"artifacts into {model_dir}."
            )

    class_names = json.loads(names_file.read_text(encoding="utf-8"))
    config = json.loads(config_file.read_text(encoding="utf-8"))
    if len(class_names) != config.get("num_classes", len(class_names)):
        raise ClassifierUnavailable("class_names.json does not match model_config.json.")

    model = build_model(config["architecture"], len(class_names))
    state = torch.load(weights, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()

    pre = config["preprocessing"]
    transform = transforms.Compose([
        transforms.Resize(pre["resize"]),
        transforms.CenterCrop(pre["crop"]),
        transforms.ToTensor(),
        transforms.Normalize(pre["mean"], pre["std"]),
    ])
    return {"model": model, "transform": transform, "class_names": class_names,
            "config": config, "torch": torch, "mtime": weights.stat().st_mtime}


def get_classifier(model_dir: Path) -> dict:
    model_dir = Path(model_dir)
    key = str(model_dir.resolve())
    with _lock:
        cached = _cache.get(key)
        weights = model_dir / "model.pth"
        if cached and weights.is_file() and weights.stat().st_mtime == cached["mtime"]:
            return cached
        _cache[key] = _load(model_dir)
        return _cache[key]


def status(model_dir: Path) -> dict:
    try:
        clf = get_classifier(model_dir)
        return {"available": True, "model_version": clf["config"].get("model_version"),
                "architecture": clf["config"].get("architecture"),
                "classes": clf["class_names"]}
    except ClassifierUnavailable as exc:
        return {"available": False, "message": str(exc)}


def predict(image, model_dir: Path, top_k: int = 3) -> dict:
    """image: PIL RGB image (already validated and EXIF-rotated)."""
    clf = get_classifier(model_dir)
    torch = clf["torch"]
    cfg = clf["config"]
    tensor = clf["transform"](image).unsqueeze(0)

    start = time.perf_counter()
    with torch.inference_mode():
        scores = torch.softmax(clf["model"](tensor), dim=1)[0]
    latency_ms = (time.perf_counter() - start) * 1000

    k = min(top_k, len(clf["class_names"]))
    values, indices = torch.topk(scores, k)
    preds = [{"label": clf["class_names"][int(i)], "score": round(float(v), 4)}
             for v, i in zip(values, indices)]

    thresholds = cfg.get("thresholds", {})
    min_score = float(thresholds.get("min_top_score", 0.6))
    min_margin = float(thresholds.get("min_margin", 0.15))
    margin = preds[0]["score"] - (preds[1]["score"] if len(preds) > 1 else 0.0)
    uncertain = preds[0]["score"] < min_score or margin < min_margin

    return {
        "predictions": preds,
        "uncertain": uncertain,
        "message": ("The model is not sure. Please choose the food manually."
                    if uncertain else
                    "This is an estimate. Please check it before saving."),
        "model_version": cfg.get("model_version"),
        "latency_ms": round(latency_ms, 1),
        "note": "Scores are raw model outputs, not calibrated probabilities.",
    }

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

import importlib.util
import json
import logging
import threading
import time
from pathlib import Path

log = logging.getLogger(__name__)

# Importing PyTorch and loading the model can take many seconds (34 s measured on
# Windows on a cold start), so it happens once per process, ideally in the
# background (warm_up) before anyone needs it.
_lock = threading.Lock()            # held while a model loads, so it loads only once
_cache: dict = {}                   # model dir -> loaded classifier
_errors: dict = {}                  # model dir -> (artifact mtimes, message) of a failed load
_warming: set = set()               # model dirs being loaded by warm_up()
_warming_lock = threading.Lock()

ARTIFACT_FILES = ("model.pth", "class_names.json", "model_config.json")
NO_TORCH = "PyTorch is not installed. Install requirements-ml.txt to enable recognition."


class ClassifierUnavailable(RuntimeError):
    pass


def _missing_file(model_dir: Path) -> str | None:
    for name in ARTIFACT_FILES:
        if not (model_dir / name).is_file():
            return (f"Model file missing: {name}. Train the model in Colab and copy the "
                    f"artifacts into {model_dir}.")
    return None


def _mtime(path: Path) -> float | None:
    return path.stat().st_mtime if path.is_file() else None


def _signature(model_dir: Path) -> tuple:
    """Changes whenever one of the artifact files changes."""
    return tuple(_mtime(model_dir / name) for name in ARTIFACT_FILES)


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
        raise ClassifierUnavailable(NO_TORCH) from exc

    problem = _missing_file(model_dir)
    if problem:
        raise ClassifierUnavailable(problem)
    weights = model_dir / "model.pth"
    names_file = model_dir / "class_names.json"
    config_file = model_dir / "model_config.json"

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


def _cached(model_dir: Path) -> dict | None:
    """The loaded classifier, if it is loaded and model.pth has not changed since."""
    cached = _cache.get(str(model_dir.resolve()))
    if cached and _mtime(model_dir / "model.pth") == cached["mtime"]:
        return cached
    return None


def get_classifier(model_dir: Path) -> dict:
    model_dir = Path(model_dir)
    key = str(model_dir.resolve())
    with _lock:
        cached = _cached(model_dir)
        if cached:
            return cached
        try:
            _cache[key] = _load(model_dir)
        except Exception as exc:
            _errors[key] = (_signature(model_dir), str(exc))
            raise
        _errors.pop(key, None)
        return _cache[key]


def warm_up(model_dir: Path) -> None:
    """Load the model in a background thread, so no request has to wait for it."""
    model_dir = Path(model_dir)
    key = str(model_dir.resolve())
    with _warming_lock:
        if key in _warming:
            return
        _warming.add(key)

    def run():
        try:
            get_classifier(model_dir)
        except ClassifierUnavailable:
            pass                                    # shown to the user by status()
        except Exception:
            log.exception("Could not load the food recognition model from %s", model_dir)
        finally:
            with _warming_lock:
                _warming.discard(key)

    threading.Thread(target=run, name="classifier-warm-up", daemon=True).start()


def _describe(clf: dict) -> dict:
    return {"available": True, "model_version": clf["config"].get("model_version"),
            "architecture": clf["config"].get("architecture"),
            "classes": clf["class_names"]}


def status(model_dir: Path, wait: bool = True) -> dict:
    """Whether recognition works. wait=False never blocks on loading the model:
    while it is still loading, the answer is {"available": True, "loading": True}
    (predict() then waits for the load); cheap checks still catch a missing
    PyTorch or missing artifact files."""
    model_dir = Path(model_dir)
    if not wait:
        clf = _cached(model_dir)
        if clf:
            return _describe(clf)
        if importlib.util.find_spec("torch") is None or importlib.util.find_spec("torchvision") is None:
            return {"available": False, "message": NO_TORCH}
        problem = _missing_file(model_dir)
        if problem:
            return {"available": False, "message": problem}
        failed = _errors.get(str(model_dir.resolve()))
        if failed and failed[0] == _signature(model_dir):
            return {"available": False, "message": failed[1]}
        warm_up(model_dir)
        return {"available": True, "loading": True}
    try:
        return _describe(get_classifier(model_dir))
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

from flask import Blueprint, current_app, request
from flask_babel import gettext as _
from flask_login import current_user, login_required

from app.extensions import db
from app.labels import CLASS_TO_CATEGORY
from app.models import RecognitionLog
from app.routes.helpers import fail, ok
from app.services import food_classifier, upload_service

bp = Blueprint("recognition", __name__)


@bp.get("/api/recognition/status")
@login_required
def model_status():
    return ok(food_classifier.status(current_app.config["MODEL_DIR"]))


@bp.post("/api/recognition/predict")
@login_required
def predict():
    try:
        image = upload_service.load_image(request.files.get("image"))
    except upload_service.UploadError as exc:
        return fail(str(exc), 400)

    # The photo is kept (as a temp upload) so it can be attached to the item.
    token = upload_service.save_temp_image(current_user.id, image)

    try:
        result = food_classifier.predict(image, current_app.config["MODEL_DIR"])
    except food_classifier.ClassifierUnavailable as exc:
        return ok({"available": False, "upload_token": token,
                   "message": str(exc) + " " + _("Please enter the food manually.")})

    for pred in result["predictions"]:
        key = pred["label"].lower().split()[0]
        pred["suggested_category"] = CLASS_TO_CATEGORY.get(key, "other")

    top = result["predictions"][0]
    log = RecognitionLog(user_id=current_user.id, predicted_label=top["label"],
                         score=top["score"], uncertain=result["uncertain"],
                         model_version=result["model_version"], upload_token=token)
    db.session.add(log)
    db.session.commit()
    result.update({"available": True, "upload_token": token, "recognition_log_id": log.id})
    return ok(result)

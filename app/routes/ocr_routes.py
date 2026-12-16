from flask import Blueprint, current_app, request
from flask_login import current_user, login_required

from app.extensions import db
from app.models import OcrLog
from app.routes.helpers import fail, ok
from app.services import ocr_service, upload_service
from app.services.date_parser import parse_ocr_text

bp = Blueprint("ocr", __name__)


@bp.post("/api/ocr/scan-date")
@login_required
def scan_date():
    """Return raw OCR text + candidate dates. NOTHING is saved to the item here:
    the user must confirm (or correct) the date in the form."""
    try:
        image = upload_service.load_image(request.files.get("image"))
    except upload_service.UploadError as exc:
        return fail(str(exc), 400)

    try:
        raw_text, engine = ocr_service.read_text(
            image, current_app.config["OCR_ENGINE"], current_app.config["OCR_LANGUAGES"])
    except ocr_service.OcrUnavailable as exc:
        return fail(str(exc), 503)

    day_first = request.form.get("day_first", "1") != "0"
    parsed = parse_ocr_text(raw_text, day_first=day_first)
    first = parsed["candidates"][0] if parsed["candidates"] else None
    log = OcrLog(user_id=current_user.id, engine=engine, raw_text=raw_text[:5000],
                 parsed_date_candidate=(first or {}).get("date") or (first or {}).get("text"),
                 parser_status=parsed["parser_status"], confirmed_by_user=False)
    db.session.add(log)
    db.session.commit()
    parsed.update({"ocr_log_id": log.id, "engine": engine})
    return ok(parsed)


@bp.post("/api/ocr/parse-text")
@login_required
def parse_text():
    """Run only the date parser on text typed by the user (handy for demos/tests)."""
    data = request.get_json(silent=True) or request.form
    text = (data.get("text") or "")[:2000]
    return ok(parse_ocr_text(text))

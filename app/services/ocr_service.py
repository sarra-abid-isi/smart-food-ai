"""OCR for date labels -- kept separate from the food classifier.

Engine choice
* EasyOCR (default): pure pip install, works on Windows/Linux/macOS without a
  system binary, good on short printed strings. Downloads its models (~100 MB)
  on first use, then runs offline. Slower on CPU (a few seconds per image).
* Tesseract (fallback): very fast, but needs the tesseract program installed on
  the computer (plus pytesseract). Weaker on curved/low-contrast packaging.
Both run locally: no photo is sent to a third-party service.
"""
from __future__ import annotations

import threading

from PIL import Image, ImageFilter, ImageOps

_lock = threading.Lock()
_easyocr_reader = None


class OcrUnavailable(RuntimeError):
    pass


def preprocess(image: Image.Image) -> Image.Image:
    """Grayscale, upscale small crops, boost contrast, light sharpening."""
    img = ImageOps.grayscale(image)
    w, h = img.size
    if max(w, h) < 1000:                      # small date crops read better larger
        scale = 1000 / max(w, h)
        img = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
    img = ImageOps.autocontrast(img, cutoff=2)
    img = img.filter(ImageFilter.SHARPEN)
    return img


def _easyocr_read(img: Image.Image, languages: list[str]) -> str:
    global _easyocr_reader
    try:
        import easyocr
        import numpy as np
    except ImportError as exc:
        raise OcrUnavailable("EasyOCR is not installed.") from exc
    with _lock:
        if _easyocr_reader is None:
            _easyocr_reader = easyocr.Reader(languages, gpu=False, verbose=False)
    lines = _easyocr_reader.readtext(np.array(img), detail=0, paragraph=False)
    return "\n".join(lines)


def _tesseract_read(img: Image.Image) -> str:
    try:
        import pytesseract
    except ImportError as exc:
        raise OcrUnavailable("pytesseract is not installed.") from exc
    try:
        # psm 6 = a single uniform block of text (typical label crop)
        return pytesseract.image_to_string(img, lang="eng", config="--psm 6")
    except pytesseract.TesseractNotFoundError as exc:
        raise OcrUnavailable("The Tesseract program is not installed.") from exc


def read_text(image: Image.Image, engine: str = "auto",
              languages: list[str] | None = None) -> tuple[str, str]:
    """Return (raw_text, engine_used). Raises OcrUnavailable if no engine works."""
    languages = languages or ["en", "fr"]
    img = preprocess(image)
    errors = []
    order = {"easyocr": ["easyocr"], "tesseract": ["tesseract"]}.get(
        engine, ["easyocr", "tesseract"])
    for name in order:
        try:
            if name == "easyocr":
                return _easyocr_read(img, languages), "easyocr"
            return _tesseract_read(img), "tesseract"
        except OcrUnavailable as exc:
            errors.append(str(exc))
    raise OcrUnavailable("No OCR engine available: " + " ".join(errors) +
                         " You can still enter the date manually.")

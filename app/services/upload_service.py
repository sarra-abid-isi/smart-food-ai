"""Safe image upload handling.

* checks extension, decoded format (JPEG/PNG only), dimensions and integrity
* never trusts the client filename: files get a random token name
* re-encodes to JPEG -> strips EXIF metadata (e.g. GPS location of phone photos)
* stores files outside /static; they are served by an authenticated route
"""
from __future__ import annotations

import re
import secrets
import shutil
import time
from pathlib import Path

from flask import current_app
from PIL import Image, ImageOps, UnidentifiedImageError

# Protection against "decompression bomb" images
Image.MAX_IMAGE_PIXELS = 40_000_000

TOKEN_RE = re.compile(r"^[a-f0-9]{32}$")


class UploadError(ValueError):
    """Raised with a user-friendly message."""


def _upload_root() -> Path:
    root = Path(current_app.config["UPLOAD_DIR"])
    root.mkdir(parents=True, exist_ok=True)
    return root


def load_image(file_storage) -> Image.Image:
    """Validate an uploaded file and return an RGB, correctly-oriented image."""
    if file_storage is None or not file_storage.filename:
        raise UploadError("Please choose an image file.")

    ext = file_storage.filename.rsplit(".", 1)[-1].lower() if "." in file_storage.filename else ""
    if ext not in current_app.config["ALLOWED_IMAGE_EXTENSIONS"]:
        raise UploadError("Unsupported file type. Please upload a JPG or PNG image.")

    try:
        file_storage.stream.seek(0)
        probe = Image.open(file_storage.stream)
        probe.verify()                       # detects truncated / corrupt files
        file_storage.stream.seek(0)
        image = Image.open(file_storage.stream)
        fmt = image.format
        image.load()
    except (UnidentifiedImageError, OSError, SyntaxError, Image.DecompressionBombError):
        raise UploadError("This file is not a valid image or is damaged.")

    if fmt not in {"JPEG", "PNG"}:
        raise UploadError("Only real JPG or PNG images are accepted.")

    w, h = image.size
    max_side = current_app.config["MAX_IMAGE_PIXELS_SIDE"]
    min_side = current_app.config["MIN_IMAGE_PIXELS_SIDE"]
    if max(w, h) > max_side:
        raise UploadError(f"Image is too large ({w}x{h}). Maximum side is {max_side} px.")
    if min(w, h) < min_side:
        raise UploadError(f"Image is too small ({w}x{h}). Minimum side is {min_side} px.")

    image = ImageOps.exif_transpose(image)   # phone photos: apply rotation flag
    return image.convert("RGB")


def save_temp_image(user_id: int, image: Image.Image) -> str:
    """Save a validated image in the user's temp folder; return its token."""
    token = secrets.token_hex(16)
    folder = _upload_root() / "tmp" / str(int(user_id))
    folder.mkdir(parents=True, exist_ok=True)
    img = image.copy()
    img.thumbnail((1600, 1600))              # keep storage small
    img.save(folder / f"{token}.jpg", "JPEG", quality=88)   # no EXIF written
    return token


def attach_temp_image(user_id: int, token: str | None) -> str | None:
    """Move a temp upload to permanent storage; return the relative path."""
    if not token or not TOKEN_RE.match(token):
        return None
    src = _upload_root() / "tmp" / str(int(user_id)) / f"{token}.jpg"
    if not src.is_file():
        return None
    dest_dir = _upload_root() / "items" / str(int(user_id))
    dest_dir.mkdir(parents=True, exist_ok=True)
    shutil.move(str(src), dest_dir / f"{token}.jpg")
    return f"items/{int(user_id)}/{token}.jpg"


def absolute_path(relative: str) -> Path | None:
    """Resolve a stored relative path, refusing anything outside UPLOAD_DIR."""
    if not relative:
        return None
    root = _upload_root().resolve()
    path = (root / relative).resolve()
    if root not in path.parents or not path.is_file():
        return None
    return path


def delete_image(relative: str | None) -> None:
    path = absolute_path(relative) if relative else None
    if path:
        path.unlink(missing_ok=True)


def delete_user_files(user_id: int) -> None:
    for sub in ("tmp", "items"):
        shutil.rmtree(_upload_root() / sub / str(int(user_id)), ignore_errors=True)


def cleanup_temp(max_age_hours: int = 24) -> int:
    """Delete temporary uploads that were never attached to an item."""
    removed = 0
    limit = time.time() - max_age_hours * 3600
    for file in (_upload_root() / "tmp").glob("*/*.jpg"):
        if file.stat().st_mtime < limit:
            file.unlink(missing_ok=True)
            removed += 1
    return removed

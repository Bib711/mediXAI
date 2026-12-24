"""Validation for uploaded limb/joint X-ray images (JPEG and PNG only)."""
from io import BytesIO
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

from app.core.errors import (
    DocumentPayloadTooLargeError,
    InputValidationError,
    UnsupportedDocumentTypeError,
)

ALLOWED_XRAY_EXTENSIONS = {".png", ".jpg", ".jpeg"}
ALLOWED_XRAY_MIME_BY_EXT: dict[str, set[str]] = {
    ".png": {"image/png"},
    ".jpg": {"image/jpeg"},
    ".jpeg": {"image/jpeg"},
}

MAX_XRAY_FILE_SIZE_BYTES = 25 * 1024 * 1024  # 25 MB
MAX_XRAY_IMAGE_PIXELS = 25_000_000


def detect_xray_magic_mime(payload: bytes) -> str | None:
    """Detect PNG or JPEG image container from leading magic bytes."""
    if len(payload) >= 8 and payload.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if len(payload) >= 3 and payload.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    return None


def validate_osteology_upload(filename: str | None, payload: bytes) -> str:
    """Validate extension, magic signature, byte limits, and JPEG/PNG decodability."""
    if not payload:
        raise InputValidationError("Uploaded X-ray image is empty.")

    if len(payload) > MAX_XRAY_FILE_SIZE_BYTES:
        limit_mb = int(MAX_XRAY_FILE_SIZE_BYTES / (1024 * 1024))
        raise DocumentPayloadTooLargeError(
            f"Uploaded image exceeds the maximum allowed size of {limit_mb} MB."
        )

    ext = Path(filename).suffix.lower() if filename else ""
    if ext and ext not in ALLOWED_XRAY_EXTENSIONS:
        raise UnsupportedDocumentTypeError(
            f"Unsupported image format '{ext}'. Upload a JPEG (.jpg, .jpeg) or PNG (.png) X-ray."
        )

    detected_mime = detect_xray_magic_mime(payload)
    if not detected_mime:
        raise UnsupportedDocumentTypeError(
            "Unsupported or invalid file content. Upload a valid JPEG (.jpg, .jpeg) or PNG (.png) X-ray."
        )

    if ext and detected_mime not in ALLOWED_XRAY_MIME_BY_EXT[ext]:
        raise UnsupportedDocumentTypeError(
            f"File content signature does not match its '{ext}' extension."
        )

    try:
        with Image.open(BytesIO(payload)) as img:
            if img.format not in {"PNG", "JPEG"}:
                raise UnsupportedDocumentTypeError(
                    "Unsupported image container. Only JPEG and PNG images are accepted."
                )
            if getattr(img, "n_frames", 1) > 1:
                raise InputValidationError(
                    "Multi-frame animated images are not supported for X-ray inference."
                )
            width, height = img.size
            if width <= 0 or height <= 0:
                raise InputValidationError("Uploaded image has invalid zero dimensions.")
            if width * height > MAX_XRAY_IMAGE_PIXELS:
                raise DocumentPayloadTooLargeError(
                    f"Image dimensions ({width}x{height}) exceed safe pixel limits."
                )
            img.verify()

        with Image.open(BytesIO(payload)) as decoded:
            decoded.load()
    except (UnsupportedDocumentTypeError, DocumentPayloadTooLargeError, InputValidationError):
        raise
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, Exception) as exc:
        raise InputValidationError(
            "Uploaded image could not be decoded or is corrupted. Please provide a valid JPEG or PNG X-ray."
        ) from exc

    return detected_mime


def inspect_xray_quality(payload: bytes) -> dict[str, Any]:
    """Compute lightweight image quality indicators for limb/joint X-ray uploads."""
    with Image.open(BytesIO(payload)) as img:
        width, height = img.size
        gray = np.asarray(img.convert("L"), dtype=np.uint8)

    std_val = float(gray.std())
    mean_val = float(gray.mean())
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    aspect = round(float(width) / max(1.0, float(height)), 2)

    warnings: list[str] = []
    if min(width, height) < 160:
        warnings.append(f"Low resolution ({width}×{height}px); results may be less reliable.")
    if aspect > 2.5 or aspect < 0.4:
        warnings.append(f"Unusual aspect ratio ({aspect}:1); verify cropping of the target bone/joint.")
    if std_val < 18.0:
        warnings.append("Very low image contrast detected.")
    if lap_var < 20.0:
        warnings.append("Image appears soft or blurred; check radiograph focus.")
    if mean_val < 20.0 or mean_val > 235.0:
        warnings.append("Extreme exposure (too dark or washed out).")

    return {
        "width": int(width),
        "height": int(height),
        "aspect_ratio": aspect,
        "mean_intensity": round(mean_val, 1),
        "contrast_std": round(std_val, 1),
        "sharpness_laplacian": round(lap_var, 1),
        "status": "warning" if warnings else "ok",
        "warnings": warnings,
    }

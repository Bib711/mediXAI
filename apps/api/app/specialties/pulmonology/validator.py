"""Validation for uploaded chest X-ray images (JPEG and PNG only)."""
from io import BytesIO
from pathlib import Path

from PIL import Image, UnidentifiedImageError

from app.core.errors import (
    DocumentPayloadTooLargeError,
    InputValidationError,
    UnsupportedDocumentTypeError,
)

ALLOWED_CXR_EXTENSIONS = {".png", ".jpg", ".jpeg"}
ALLOWED_CXR_MIME_BY_EXT: dict[str, set[str]] = {
    ".png": {"image/png"},
    ".jpg": {"image/jpeg"},
    ".jpeg": {"image/jpeg"},
}
SUPPORTED_CXR_MIME_TYPES = ("image/jpeg", "image/png")

MAX_CXR_FILE_SIZE_BYTES = 25 * 1024 * 1024  # 25 MB
MAX_CXR_IMAGE_PIXELS = 25_000_000


def detect_cxr_magic_mime(payload: bytes) -> str | None:
    """Detect PNG or JPEG image container from leading magic bytes."""
    if len(payload) >= 8 and payload.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if len(payload) >= 3 and payload.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    return None


def validate_cxr_upload(filename: str | None, payload: bytes) -> str:
    """Validate extension, magic signature, byte limits, and JPEG/PNG decodability.

    Never includes uploaded filenames, pixel data, or patient details in raised errors.
    """
    if not payload:
        raise InputValidationError("Uploaded chest X-ray image is empty.")

    if len(payload) > MAX_CXR_FILE_SIZE_BYTES:
        limit_mb = int(MAX_CXR_FILE_SIZE_BYTES / (1024 * 1024))
        raise DocumentPayloadTooLargeError(
            f"Uploaded image exceeds the maximum allowed size of {limit_mb} MB."
        )

    ext = Path(filename).suffix.lower() if filename else ""
    if ext and ext not in ALLOWED_CXR_EXTENSIONS:
        raise UnsupportedDocumentTypeError(
            f"Unsupported image format '{ext}'. Upload a JPEG (.jpg, .jpeg) or PNG (.png) chest X-ray."
        )

    detected_mime = detect_cxr_magic_mime(payload)
    if not detected_mime:
        raise UnsupportedDocumentTypeError(
            "Unsupported or invalid file content. Upload a valid JPEG (.jpg, .jpeg) or PNG (.png) chest X-ray."
        )

    if ext and detected_mime not in ALLOWED_CXR_MIME_BY_EXT[ext]:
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
                    "Multi-frame animated images are not supported for chest X-ray inference."
                )
            width, height = img.size
            if width <= 0 or height <= 0:
                raise InputValidationError("Uploaded image has invalid zero dimensions.")
            if width * height > MAX_CXR_IMAGE_PIXELS:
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
            "Uploaded image could not be decoded or is corrupted. Please provide a valid JPEG or PNG chest X-ray."
        ) from exc

    return detected_mime

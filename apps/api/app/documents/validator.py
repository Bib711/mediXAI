"""Security and structural validation for uploaded medical documents."""
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
import re

from PIL import Image, UnidentifiedImageError
import pypdf
from pypdf.errors import PdfReadError

from app.core.errors import (
    DocumentPayloadTooLargeError,
    DocumentProcessingError,
    UnsupportedDocumentTypeError,
)

ALLOWED_EXTENSIONS = {".pdf", ".jpg", ".jpeg", ".png"}
ALLOWED_MIME_BY_EXT: dict[str, set[str]] = {
    ".pdf": {"application/pdf"},
    ".jpg": {"image/jpeg"},
    ".jpeg": {"image/jpeg"},
    ".png": {"image/png"},
}
SUPPORTED_MIME_TYPES = ["application/pdf", "image/jpeg", "image/png"]

MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024  # 10 MB
MAX_FILES_PER_BATCH = 5
MAX_PDF_PAGES = 20
MAX_IMAGE_PIXELS = 25_000_000  # ~5000 x 5000 cap against decompression bombs

_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._ -]+")


@dataclass(frozen=True, slots=True)
class ValidatedUpload:
    """Validated document payload ready for shared text/OCR extraction."""

    filename: str
    mime_type: str
    size_bytes: int
    page_count: int
    payload: bytes


def sanitize_filename(filename: str | None) -> str:
    """Strip directory traversal components and normalize an uploaded filename."""
    base = Path(filename or "uploaded_report").name.strip()
    cleaned = _SAFE_FILENAME_RE.sub("_", base).strip(" .")
    if not cleaned:
        return "uploaded_report"
    return cleaned[:120]


def detect_magic_mime(payload: bytes) -> str | None:
    """Inspect leading file signature bytes to determine true container type."""
    if len(payload) >= 8 and payload.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if len(payload) >= 3 and payload.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if b"%PDF-" in payload[:1024]:
        return "application/pdf"
    return None


def validate_upload_bytes(
    filename: str | None,
    payload: bytes,
    max_file_size_bytes: int = MAX_FILE_SIZE_BYTES,
    max_pdf_pages: int = MAX_PDF_PAGES,
) -> ValidatedUpload:
    """Validate extension, magic bytes, file size, and structural integrity."""
    safe_name = sanitize_filename(filename)
    size_bytes = len(payload)

    if size_bytes == 0:
        raise DocumentProcessingError(f"Uploaded file '{safe_name}' is empty.")

    if size_bytes > max_file_size_bytes:
        limit_mb = round(max_file_size_bytes / (1024 * 1024), 1)
        raise DocumentPayloadTooLargeError(
            f"File '{safe_name}' exceeds the maximum allowed size of {limit_mb} MB."
        )

    ext = Path(safe_name).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise UnsupportedDocumentTypeError(
            f"File '{safe_name}' has unsupported extension '{ext or 'none'}'. "
            "Supported formats: PDF, JPG, JPEG, PNG."
        )

    detected_mime = detect_magic_mime(payload)
    if not detected_mime or detected_mime not in ALLOWED_MIME_BY_EXT[ext]:
        raise UnsupportedDocumentTypeError(
            f"File '{safe_name}' does not match a valid {ext.lstrip('.').upper()} file signature."
        )

    if detected_mime == "application/pdf":
        page_count = _validate_pdf_structure(safe_name, payload, max_pdf_pages)
    else:
        _validate_image_structure(safe_name, payload)
        page_count = 1

    return ValidatedUpload(
        filename=safe_name,
        mime_type=detected_mime,
        size_bytes=size_bytes,
        page_count=page_count,
        payload=payload,
    )


def _validate_pdf_structure(filename: str, payload: bytes, max_pages: int) -> int:
    """Verify PDF readability, encryption status, and page limit."""
    try:
        reader = pypdf.PdfReader(BytesIO(payload), strict=False)
    except (PdfReadError, Exception) as exc:
        raise DocumentProcessingError(
            f"Unable to parse PDF '{filename}'. Ensure the file is not corrupted."
        ) from exc

    if reader.is_encrypted:
        raise DocumentProcessingError(
            f"PDF '{filename}' is encrypted or password-protected and cannot be processed."
        )

    page_count = len(reader.pages)
    if page_count == 0:
        raise DocumentProcessingError(f"PDF '{filename}' contains zero pages.")
    if page_count > max_pages:
        raise DocumentProcessingError(
            f"PDF '{filename}' has {page_count} pages, exceeding the limit of {max_pages} pages."
        )
    return page_count


def _validate_image_structure(filename: str, payload: bytes) -> None:
    """Verify image integrity and enforce pixel dimensions against decompression bombs."""
    try:
        with Image.open(BytesIO(payload)) as img:
            width, height = img.size
            if width <= 0 or height <= 0:
                raise DocumentProcessingError(f"Image '{filename}' has invalid dimensions.")
            if width * height > MAX_IMAGE_PIXELS:
                raise DocumentPayloadTooLargeError(
                    f"Image '{filename}' resolution ({width}x{height}) exceeds safe pixel limits."
                )
            img.verify()
    except (DocumentProcessingError, DocumentPayloadTooLargeError):
        raise
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, Exception) as exc:
        raise DocumentProcessingError(
            f"Unable to decode image '{filename}'. Ensure the image file is valid."
        ) from exc

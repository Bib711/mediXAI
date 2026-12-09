"""Shared digital PDF text extraction and selective OCR engine."""
from io import BytesIO
from statistics import median
import threading
from typing import Any

import numpy as np
from PIL import Image, ImageOps
import pypdf
import pypdfium2 as pdfium

from app.documents.contracts import (
    ExtractionMethod,
    OCRProvider,
    PageTextResult,
    RawDocumentContent,
)
from app.documents.validator import ValidatedUpload

MIN_DIGITAL_ALNUM_CHARS = 18
PDF_RENDER_DPI = 200
MIN_IMAGE_SHORT_EDGE_PX = 650


def _reconstruct_ocr_lines(raw_results: list[Any] | None) -> tuple[str, float | None]:
    """Group bounding boxes into visual reading lines and compute mean OCR confidence."""
    if not raw_results:
        return "", None

    items: list[tuple[float, float, float, str, float]] = []
    heights: list[float] = []

    for entry in raw_results:
        if not isinstance(entry, (list, tuple)) or len(entry) < 3:
            continue
        box, text, score = entry[0], str(entry[1]).strip(), float(entry[2])
        if not text:
            continue
        ys = [float(pt[1]) for pt in box]
        xs = [float(pt[0]) for pt in box]
        y_center = (min(ys) + max(ys)) / 2.0
        height = max(1.0, max(ys) - min(ys))
        x_min = min(xs)
        heights.append(height)
        items.append((y_center, x_min, height, text, score))

    if not items:
        return "", None

    line_threshold = max(8.0, 0.55 * float(median(heights)))
    items.sort(key=lambda item: (item[0], item[1]))

    rows: list[list[tuple[float, float, float, str, float]]] = []
    row_anchor_ys: list[float] = []

    for item in items:
        y_center = item[0]
        if rows and abs(y_center - row_anchor_ys[-1]) <= line_threshold:
            rows[-1].append(item)
            row_anchor_ys[-1] = sum(x[0] for x in rows[-1]) / len(rows[-1])
        else:
            rows.append([item])
            row_anchor_ys.append(y_center)

    lines: list[str] = []
    for row in rows:
        row.sort(key=lambda item: item[1])
        lines.append("  ".join(item[3] for item in row))

    mean_conf = round(sum(item[4] for item in items) / len(items), 4)
    return "\n".join(lines), mean_conf


class RapidOCROCRProvider:
    """Lazy-initialized thread-safe OCR provider backed by RapidOCR ONNX Runtime."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._engine: Any = None

    def _get_engine(self) -> Any:
        if self._engine is None:
            with self._lock:
                if self._engine is None:
                    from rapidocr_onnxruntime import RapidOCR

                    self._engine = RapidOCR()
        return self._engine

    def extract_text(self, image_rgb: np.ndarray) -> tuple[str, float | None]:
        """Run OCR on an RGB numpy array and return reading-order text and confidence."""
        engine = self._get_engine()
        result, _elapsed = engine(image_rgb)
        return _reconstruct_ocr_lines(result)


_default_ocr_provider = RapidOCROCRProvider()


def get_default_ocr_provider() -> RapidOCROCRProvider:
    """Return shared lazy-loaded RapidOCR provider instance."""
    return _default_ocr_provider


class SharedContentExtractor:
    """Extracts page-indexed text from PDFs (digital-first, OCR fallback) and images."""

    def __init__(self, ocr_provider: OCRProvider | None = None) -> None:
        self._ocr_provider: OCRProvider = ocr_provider or _default_ocr_provider

    def extract(self, upload: ValidatedUpload) -> RawDocumentContent:
        """Dispatch PDF or image upload to the appropriate extraction strategy."""
        if upload.mime_type == "application/pdf":
            return self._extract_pdf(upload)
        return self._extract_image(upload)

    def _extract_pdf(self, upload: ValidatedUpload) -> RawDocumentContent:
        reader = pypdf.PdfReader(BytesIO(upload.payload), strict=False)
        pages: list[PageTextResult] = []
        warnings: list[str] = []

        pdf_doc: Any = None
        try:
            for page_idx, pdf_page in enumerate(reader.pages, start=1):
                digital_text = (pdf_page.extract_text() or "").strip()
                if _is_meaningful_digital_text(digital_text):
                    pages.append(
                        PageTextResult(
                            page=page_idx,
                            text=digital_text,
                            method="digital_text",
                            char_count=len(digital_text),
                            mean_ocr_confidence=None,
                        )
                    )
                    continue

                if pdf_doc is None:
                    pdf_doc = pdfium.PdfDocument(upload.payload)

                rgb_array = _render_pdfium_page(pdf_doc, page_idx - 1)
                ocr_text, ocr_conf = self._ocr_provider.extract_text(rgb_array)
                pages.append(
                    PageTextResult(
                        page=page_idx,
                        text=ocr_text.strip(),
                        method="ocr",
                        char_count=len(ocr_text.strip()),
                        mean_ocr_confidence=ocr_conf,
                    )
                )
        finally:
            if pdf_doc is not None:
                pdf_doc.close()

        methods = {p.method for p in pages}
        if methods == {"digital_text"}:
            overall_method: ExtractionMethod = "digital_text"
        elif methods == {"ocr"}:
            overall_method = "ocr"
        else:
            overall_method = "hybrid"

        if all(p.char_count == 0 for p in pages):
            warnings.append("No readable text could be detected in any PDF page.")

        return RawDocumentContent(
            filename=upload.filename,
            mime_type=upload.mime_type,
            size_bytes=upload.size_bytes,
            page_count=len(pages),
            extraction_method=overall_method,
            pages=pages,
            warnings=warnings,
        )

    def _extract_image(self, upload: ValidatedUpload) -> RawDocumentContent:
        warnings: list[str] = []
        with Image.open(BytesIO(upload.payload)) as img:
            oriented = ImageOps.exif_transpose(img).convert("RGB")
            width, height = oriented.size
            short_edge = min(width, height)
            if 0 < short_edge < MIN_IMAGE_SHORT_EDGE_PX:
                scale = min(2.5, MIN_IMAGE_SHORT_EDGE_PX / short_edge)
                oriented = oriented.resize(
                    (int(width * scale), int(height * scale)),
                    Image.Resampling.BICUBIC,
                )
            rgb_array = np.asarray(oriented)

        ocr_text, ocr_conf = self._ocr_provider.extract_text(rgb_array)
        cleaned = ocr_text.strip()
        if not cleaned:
            warnings.append("No readable text could be extracted from the uploaded image.")

        return RawDocumentContent(
            filename=upload.filename,
            mime_type=upload.mime_type,
            size_bytes=upload.size_bytes,
            page_count=1,
            extraction_method="ocr",
            pages=[
                PageTextResult(
                    page=1,
                    text=cleaned,
                    method="ocr",
                    char_count=len(cleaned),
                    mean_ocr_confidence=ocr_conf,
                )
            ],
            warnings=warnings,
        )


def _is_meaningful_digital_text(text: str) -> bool:
    """Return True when embedded PDF text has sufficient alphanumeric content to skip OCR."""
    alnum_count = sum(1 for ch in text if ch.isalnum())
    return alnum_count >= MIN_DIGITAL_ALNUM_CHARS


def _render_pdfium_page(pdf_doc: Any, page_index: int) -> np.ndarray:
    """Render a zero-indexed PDF page to an RGB numpy array at PDF_RENDER_DPI."""
    page = pdf_doc[page_index]
    try:
        bitmap = page.render(scale=PDF_RENDER_DPI / 72.0)
        try:
            pil_image = bitmap.to_pil().convert("RGB")
            return np.asarray(pil_image)
        finally:
            bitmap.close()
    finally:
        page.close()

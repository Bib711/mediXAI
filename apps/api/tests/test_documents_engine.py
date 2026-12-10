"""Unit tests for the shared multi-specialty Document Intelligence engine."""
from io import BytesIO
from unittest.mock import MagicMock

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import pytest

from app.core.errors import (
    DocumentPayloadTooLargeError,
    DocumentProcessingError,
    SpecialtyNotFoundError,
    UnsupportedDocumentTypeError,
)
from app.documents.contracts import (
    DocumentTypeDescriptor,
    ExtractedField,
    FieldDefinitionDescriptor,
    ProcessedDocument,
    RawDocumentContent,
    SpecialtyDocumentExtractor,
    SpecialtyDocumentProfile,
    ValidationStatus,
)
from app.documents.extractor import SharedContentExtractor
from app.documents.normalizer import (
    cholesterol_to_mg_dl,
    glucose_to_binary_fbs,
    glucose_to_mg_dl,
)
from app.documents.pipeline import DocumentProcessingPipeline
from app.documents.registry import DocumentExtractorRegistry
from app.documents.validator import sanitize_filename, validate_upload_bytes


def build_digital_pdf_bytes(pages_lines: list[list[str]]) -> bytes:
    """Create a valid multi-page PDF with real embedded Helvetica text (no OCR needed)."""
    objects: list[bytes] = []

    def add_obj(body: str) -> int:
        objects.append(body.encode("latin-1"))
        return len(objects)

    catalog_id = add_obj("<< /Type /Catalog /Pages 2 0 R >>")
    assert catalog_id == 1
    pages_id = add_obj("<< /Type /Pages /Kids [] /Count 0 >>")
    assert pages_id == 2
    font_id = add_obj("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    page_ids: list[int] = []
    for lines in pages_lines:
        stream_cmds = ["BT", "/F1 11 Tf", "48 760 Td", "15 TL"]
        for line in lines:
            escaped = (
                line.replace("\\", "\\\\")
                .replace("(", "\\(")
                .replace(")", "\\)")
            )
            stream_cmds.append(f"({escaped}) Tj T*")
        stream_cmds.append("ET")
        stream_data = "\n".join(stream_cmds)
        content_id = add_obj(f"<< /Length {len(stream_data)} >>\nstream\n{stream_data}\nendstream")
        page_id = add_obj(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 {font_id} 0 R >> >> /Contents {content_id} 0 R >>"
        )
        page_ids.append(page_id)

    kids_str = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects[1] = f"<< /Type /Pages /Kids [{kids_str}] /Count {len(page_ids)} >>".encode("latin-1")

    buf = BytesIO()
    buf.write(b"%PDF-1.4\n")
    offsets: list[int] = []
    for idx, obj in enumerate(objects, start=1):
        offsets.append(buf.tell())
        buf.write(f"{idx} 0 obj\n".encode("ascii"))
        buf.write(obj)
        buf.write(b"\nendobj\n")

    xref_pos = buf.tell()
    buf.write(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode("ascii"))
    for offset in offsets:
        buf.write(f"{offset:010d} 00000 n \n".encode("ascii"))
    buf.write(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii")
    )
    return buf.getvalue()


def build_report_image(lines: list[str], fmt: str = "PNG") -> bytes:
    """Render readable synthetic clinical report image bytes using Pillow."""
    img = Image.new("RGB", (1100, max(360, 120 + len(lines) * 48)), "white")
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=26)
    y = 44
    for line in lines:
        draw.text((48, y), line, fill="black", font=font)
        y += 46
    out = BytesIO()
    img.save(out, format=fmt)
    return out.getvalue()


def build_scanned_pdf_bytes(lines: list[str]) -> bytes:
    """Create an image-only PDF (zero embedded text layer) to exercise OCR fallback."""
    img_bytes = build_report_image(lines, fmt="PNG")
    with Image.open(BytesIO(img_bytes)) as img:
        out = BytesIO()
        img.convert("RGB").save(out, format="PDF", resolution=150.0)
        return out.getvalue()


class _MockNeuroExtractor(SpecialtyDocumentExtractor):
    """Lightweight mock specialty proving engine extensibility without modifying shared code."""

    @property
    def specialty(self) -> str:
        return "neurology"

    def get_profile(self) -> SpecialtyDocumentProfile:
        return SpecialtyDocumentProfile(
            specialty="neurology",
            version="0.1.0",
            supported_mime_types=["application/pdf"],
            supported_categories=[
                DocumentTypeDescriptor(
                    category_id="eeg_report",
                    label="EEG Report",
                    description="Electroencephalogram summary",
                )
            ],
            extractable_fields=[
                FieldDefinitionDescriptor(
                    field_name="alpha_hz",
                    display_name="Alpha Rhythm",
                    unit="Hz",
                    expected_type="float",
                    description="Posterior dominant rhythm frequency",
                )
            ],
        )

    def validate_mapped_value(self, field_name: str, value: float | int) -> tuple[ValidationStatus, str | None]:
        return ("valid", None) if 1.0 <= float(value) <= 30.0 else ("out_of_range", "Out of Hz range")

    def get_field_display_name(self, field_name: str) -> str:
        return "Alpha Rhythm" if field_name == "alpha_hz" else field_name

    def classify_and_extract(self, raw_doc: RawDocumentContent, document_id: str) -> ProcessedDocument:
        return ProcessedDocument(
            document_id=document_id,
            filename=raw_doc.filename,
            mime_type=raw_doc.mime_type,
            size_bytes=raw_doc.size_bytes,
            page_count=raw_doc.page_count,
            status="processed",
            document_category="eeg_report",
            category_label="EEG Report",
            classification_confidence=0.9,
            is_relevant_to_specialty=True,
            extraction_method=raw_doc.extraction_method,
            extracted_fields=[
                ExtractedField(
                    field_id=f"{document_id}:alpha_hz:1",
                    field_name="alpha_hz",
                    display_name="Alpha Rhythm",
                    raw_text="Alpha: 10 Hz",
                    extracted_value=10,
                    original_unit="Hz",
                    normalized_value=10,
                    normalized_unit="Hz",
                    source_document_id=document_id,
                    source_filename=raw_doc.filename,
                    page=1,
                    extraction_method="digital_text",
                    confidence=0.95,
                    validation_status="valid",
                )
            ],
        )


def test_validator_rejects_empty_extension_spoofing_and_oversized():
    with pytest.raises(DocumentProcessingError, match="empty"):
        validate_upload_bytes("report.pdf", b"")

    with pytest.raises(UnsupportedDocumentTypeError, match="extension"):
        validate_upload_bytes("notes.txt", b"Plain text notes")

    with pytest.raises(UnsupportedDocumentTypeError, match="signature"):
        validate_upload_bytes("spoofed.pdf", b"<script>alert(1)</script>")

    with pytest.raises(UnsupportedDocumentTypeError, match="signature"):
        jpg_bytes = build_report_image(["Hello"], fmt="JPEG")
        validate_upload_bytes("wrong_ext.png", jpg_bytes)

    with pytest.raises(DocumentPayloadTooLargeError, match="exceeds"):
        validate_upload_bytes("huge.pdf", b"%PDF-1.4\n" + b"0" * 512, max_file_size_bytes=128)


def test_sanitize_filename_strips_paths():
    assert sanitize_filename("../../secret/patient_ecg.pdf") == "patient_ecg.pdf"
    assert sanitize_filename("   ") == "uploaded_report"


def test_normalizer_unit_conversions():
    chol_val, chol_unit, note = cholesterol_to_mg_dl(6.2, "mmol/L")
    assert chol_val == pytest.approx(239.8, abs=0.1)
    assert chol_unit == "mg/dl"
    assert "38.67" in (note or "")

    fbs_mg, fbs_unit, _ = glucose_to_mg_dl(7.5, "mmol/L")
    assert fbs_mg == pytest.approx(135.1, abs=0.2)
    assert fbs_unit == "mg/dl"

    assert glucose_to_binary_fbs(135.1)[0] == 1
    assert glucose_to_binary_fbs(98.0)[0] == 0


def test_shared_extractor_skips_ocr_on_digital_pdf():
    mock_ocr = MagicMock()
    extractor = SharedContentExtractor(ocr_provider=mock_ocr)

    pdf_bytes = build_digital_pdf_bytes([["Cardiology ECG Report", "Max Heart Rate: 168 bpm", "Resting BP: 138/88 mmHg"]])
    validated = validate_upload_bytes("ecg.pdf", pdf_bytes)
    raw = extractor.extract(validated)

    assert raw.extraction_method == "digital_text"
    assert raw.page_count == 1
    assert "Max Heart Rate: 168 bpm" in raw.pages[0].text
    mock_ocr.extract_text.assert_not_called()


def test_shared_extractor_triggers_ocr_only_for_scanned_pages():
    mock_ocr = MagicMock()
    mock_ocr.extract_text.return_value = ("Total Cholesterol: 245 mg/dL", 0.91)
    extractor = SharedContentExtractor(ocr_provider=mock_ocr)

    scanned_pdf = build_scanned_pdf_bytes(["Total Cholesterol: 245 mg/dL"])
    validated = validate_upload_bytes("scan.pdf", scanned_pdf)
    raw = extractor.extract(validated)

    assert raw.extraction_method == "ocr"
    assert mock_ocr.extract_text.call_count == 1
    assert raw.pages[0].mean_ocr_confidence == pytest.approx(0.91)
    call_arg = mock_ocr.extract_text.call_args.args[0]
    assert isinstance(call_arg, np.ndarray) and call_arg.ndim == 3


def test_pipeline_supports_pluggable_specialty_extractors():
    reg = DocumentExtractorRegistry()
    reg.register(_MockNeuroExtractor())
    pipeline = DocumentProcessingPipeline(extractor_registry=reg)

    pdf_bytes = build_digital_pdf_bytes([["EEG Findings: Posterior dominant alpha rhythm 10 Hz"]])
    batch = pipeline.process_batch("neurology", [("eeg.pdf", pdf_bytes)])

    assert batch.specialty == "neurology"
    assert batch.suggested_values == {"alpha_hz": 10}
    assert len(reg.list_profiles()) == 1

    with pytest.raises(SpecialtyNotFoundError):
        pipeline.process_batch("osteology", [("dexa.pdf", pdf_bytes)])

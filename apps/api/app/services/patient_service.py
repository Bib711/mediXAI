"""Patient service — CRUD operations and intake report attachments for patient records."""
from datetime import datetime
from io import BytesIO
import json
import logging
from pathlib import Path
from typing import Any
import uuid

from PIL import Image, ImageOps

from app.core.config import get_settings
from app.core.errors import (
    ForbiddenError,
    InputValidationError,
    ResourceNotFoundError,
)
from app.documents.contracts import ProcessedDocument
from app.documents.pipeline import DocumentProcessingPipeline
from app.documents.registry import document_registry
from app.documents.validator import sanitize_filename
from app.repository.patient_repo import PatientRepository
from app.specialties.osteology.validator import validate_osteology_upload
from app.specialties.pulmonology.validator import validate_cxr_upload

logger = logging.getLogger("medixai")

_API_ROOT = Path(__file__).resolve().parents[2]
_ALLOWED_PULM_SYMPTOM_VALUES = {"present", "absent", "unspecified", ""}
_ALLOWED_PULM_SYMPTOMS = {
    "Cough",
    "Fever",
    "Shortness of breath",
    "Chest pain",
    "Sputum",
}


def _resolve_intake_upload_dir() -> Path:
    raw = Path(get_settings().intake_upload_dir)
    if not raw.is_absolute():
        raw = (_API_ROOT / raw).resolve()
    raw.mkdir(parents=True, exist_ok=True)
    return raw


def _strip_image_metadata_bytes(payload: bytes, mime_type: str) -> bytes:
    """Re-encode PNG/JPEG cleanly without EXIF or text chunks for privacy."""
    with Image.open(BytesIO(payload)) as src:
        transposed = ImageOps.exif_transpose(src)
        target_format = "JPEG" if mime_type == "image/jpeg" else "PNG"
        out_img = transposed
        if target_format == "JPEG" and out_img.mode not in ("RGB", "L"):
            out_img = out_img.convert("RGB")
        buf = BytesIO()
        out_img.save(buf, format=target_format)
        return buf.getvalue()


def _parse_optional_symptoms(raw: str | None) -> dict[str, str]:
    if not raw or not raw.strip():
        return {}
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise InputValidationError("Symptoms payload must be valid JSON.") from exc
    if not isinstance(parsed, dict):
        raise InputValidationError("Symptoms payload must be a JSON object.")

    cleaned: dict[str, str] = {}
    for key, val in parsed.items():
        if key not in _ALLOWED_PULM_SYMPTOMS:
            continue
        ans = str(val or "").strip().lower()
        if ans in _ALLOWED_PULM_SYMPTOM_VALUES and ans not in {"", "unspecified"}:
            cleaned[key] = ans
    return cleaned


class PatientService:
    def __init__(self, patient_repo: PatientRepository):
        self._repo = patient_repo

    async def create_patient(self, data: dict[str, Any], created_by: str | None = None) -> dict[str, Any]:
        if not data.get("patient_code"):
            data["patient_code"] = f"PAT-{uuid.uuid4().hex[:8].upper()}"
        else:
            existing = await self._repo.get_by_code(data["patient_code"])
            if existing:
                raise ValueError(f"Patient code '{data['patient_code']}' already exists.")
        if created_by:
            data["created_by"] = created_by

        # Parse date_of_birth string to datetime if needed
        dob = data.get("date_of_birth")
        if isinstance(dob, str):
            try:
                data["date_of_birth"] = datetime.fromisoformat(dob)
            except ValueError:
                data["date_of_birth"] = None

        patient = await self._repo.create(data)
        logger.info(f"Patient created: {patient.patient_id} ({patient.patient_code})")
        return self._to_dict(patient)

    async def get_patient(self, patient_id: str) -> dict[str, Any] | None:
        patient = await self._repo.get_by_id(patient_id)
        return self._to_dict(patient) if patient else None

    async def list_patients(
        self,
        limit: int = 50,
        offset: int = 0,
        search: str | None = None,
        department: str | None = None,
    ) -> tuple[list[dict[str, Any]], int]:
        patients, total = await self._repo.list_patients(
            limit=limit, offset=offset, search=search, department=department
        )
        return [self._to_dict(p) for p in patients], total

    async def update_patient(self, patient_id: str, data: dict[str, Any]) -> dict[str, Any] | None:
        cleaned = dict(data)
        if "patient_code" in cleaned:
            code = (cleaned.get("patient_code") or "").strip()
            if not code:
                cleaned.pop("patient_code", None)
            else:
                existing = await self._repo.get_by_code(code)
                if existing and existing.patient_id != patient_id:
                    raise ValueError(f"Patient code '{code}' already belongs to another patient.")
                cleaned["patient_code"] = code

        if "date_of_birth" in cleaned:
            dob = cleaned["date_of_birth"]
            if dob is None or (isinstance(dob, str) and not dob.strip()):
                cleaned["date_of_birth"] = None
            elif isinstance(dob, str):
                try:
                    cleaned["date_of_birth"] = datetime.fromisoformat(dob.strip())
                except ValueError as exc:
                    raise ValueError("Invalid date_of_birth format; use YYYY-MM-DD.") from exc

        patient = await self._repo.update(patient_id, cleaned)
        if not patient:
            return None
        logger.info(f"Patient updated: {patient_id}")
        return self._to_dict(patient)

    async def delete_patient(self, patient_id: str) -> dict[str, Any] | None:
        result = await self._repo.delete_cascade(patient_id)
        if result is not None:
            logger.info(
                "Patient cascade-deleted: patient_id=%s assessments=%d",
                patient_id,
                result["deleted_assessments"],
            )
        return result

    async def list_reports(
        self,
        patient_id: str,
        department: str | None = None,
    ) -> list[dict[str, Any]]:
        rows = await self._repo.list_reports(patient_id=patient_id, department=department)
        return [self._report_to_dict(r) for r in rows]

    async def save_extracted_reports(
        self,
        *,
        patient_id: str,
        patient_department: str,
        specialty: str,
        documents: list[dict[str, Any]],
        confirmed_fields: dict[str, Any],
        uploaded_by: str | None,
    ) -> list[dict[str, Any]]:
        norm_spec = specialty.strip().lower()
        norm_patient_dept = patient_department.strip().lower()
        if norm_spec != norm_patient_dept:
            raise ForbiddenError(
                f"Report specialty '{norm_spec}' does not match patient department '{norm_patient_dept}'."
            )

        saved: list[dict[str, Any]] = []
        clean_fields = dict(confirmed_fields or {})
        for raw_doc in documents:
            doc = ProcessedDocument.model_validate(raw_doc)
            record = await self._repo.create_report(
                {
                    "report_id": str(uuid.uuid4()),
                    "patient_id": patient_id,
                    "department": norm_patient_dept,
                    "uploaded_by": uploaded_by,
                    "report_kind": "extracted_document",
                    "filename": sanitize_filename(doc.filename),
                    "mime_type": doc.mime_type,
                    "size_bytes": doc.size_bytes,
                    "page_count": doc.page_count,
                    "document_category": doc.document_category,
                    "category_label": doc.category_label,
                    "extraction_method": doc.extraction_method,
                    "report_date": doc.report_date,
                    "document_payload": doc.model_dump(),
                    "confirmed_fields": clean_fields,
                    "file_path": None,
                }
            )
            saved.append(self._report_to_dict(record))

        logger.info(
            "Patient intake extracted reports saved: patient_id=%s dept=%s count=%d fields=%d",
            patient_id,
            norm_patient_dept,
            len(saved),
            len(clean_fields),
        )
        return saved

    async def upload_intake_report(
        self,
        *,
        patient_id: str,
        patient_department: str,
        filename: str | None,
        payload: bytes,
        uploaded_by: str | None,
        symptoms_raw: str | None = None,
    ) -> dict[str, Any]:
        norm_dept = patient_department.strip().lower()
        safe_name = sanitize_filename(filename)

        if norm_dept == "pulmonology":
            detected_mime = validate_cxr_upload(filename, payload)
            clean_bytes = _strip_image_metadata_bytes(payload, detected_mime)
            symptoms = _parse_optional_symptoms(symptoms_raw)
            report_id = str(uuid.uuid4())
            ext = ".jpg" if detected_mime == "image/jpeg" else ".png"
            upload_dir = _resolve_intake_upload_dir()
            target_path = upload_dir / f"{report_id}{ext}"
            target_path.write_bytes(clean_bytes)

            record = await self._repo.create_report(
                {
                    "report_id": report_id,
                    "patient_id": patient_id,
                    "department": norm_dept,
                    "uploaded_by": uploaded_by,
                    "report_kind": "chest_xray",
                    "filename": safe_name,
                    "mime_type": detected_mime,
                    "size_bytes": len(clean_bytes),
                    "page_count": 1,
                    "document_category": "chest_xray",
                    "category_label": "Chest X-Ray",
                    "extraction_method": "image_upload",
                    "report_date": None,
                    "document_payload": None,
                    "confirmed_fields": {"symptoms": symptoms} if symptoms else {},
                    "file_path": str(target_path),
                }
            )
            logger.info(
                "Patient intake CXR saved: patient_id=%s report_id=%s bytes=%d",
                patient_id,
                report_id,
                len(clean_bytes),
            )
            return {
                "reports": [self._report_to_dict(record)],
                "batch": None,
            }

        if norm_dept == "osteology":
            detected_mime = validate_osteology_upload(filename, payload)
            clean_bytes = _strip_image_metadata_bytes(payload, detected_mime)
            symptoms = _parse_optional_symptoms(symptoms_raw)
            report_id = str(uuid.uuid4())
            ext = ".jpg" if detected_mime == "image/jpeg" else ".png"
            upload_dir = _resolve_intake_upload_dir()
            target_path = upload_dir / f"{report_id}{ext}"
            target_path.write_bytes(clean_bytes)

            record = await self._repo.create_report(
                {
                    "report_id": report_id,
                    "patient_id": patient_id,
                    "department": norm_dept,
                    "uploaded_by": uploaded_by,
                    "report_kind": "limb_xray",
                    "filename": safe_name,
                    "mime_type": detected_mime,
                    "size_bytes": len(clean_bytes),
                    "page_count": 1,
                    "document_category": "limb_xray",
                    "category_label": "Limb / Joint X-Ray",
                    "extraction_method": "image_upload",
                    "report_date": None,
                    "document_payload": None,
                    "confirmed_fields": {"symptoms": symptoms} if symptoms else {},
                    "file_path": str(target_path),
                }
            )
            logger.info(
                "Patient intake Osteology X-ray saved: patient_id=%s report_id=%s bytes=%d",
                patient_id,
                report_id,
                len(clean_bytes),
            )
            return {
                "reports": [self._report_to_dict(record)],
                "batch": None,
            }

        if not document_registry.has(norm_dept):
            raise InputValidationError(
                f"Department '{norm_dept}' does not support report uploads."
            )

        batch = DocumentProcessingPipeline().process_batch(
            specialty=norm_dept,
            files=[(filename, payload)],
        )
        saved_reports = await self.save_extracted_reports(
            patient_id=patient_id,
            patient_department=norm_dept,
            specialty=norm_dept,
            documents=[d.model_dump() for d in batch.documents],
            confirmed_fields=dict(batch.suggested_values),
            uploaded_by=uploaded_by,
        )
        return {
            "reports": saved_reports,
            "batch": batch.model_dump(),
        }

    async def get_report_file(
        self,
        *,
        patient_id: str,
        report_id: str,
    ) -> tuple[bytes, str, str]:
        record = await self._repo.get_report(patient_id, report_id)
        if record is None or not record.file_path:
            raise ResourceNotFoundError(f"Report file '{report_id}' not found.")
        path = Path(record.file_path)
        if not path.is_file():
            raise ResourceNotFoundError(f"Report file '{report_id}' is unavailable on disk.")
        return path.read_bytes(), record.mime_type, record.filename

    async def delete_report(self, *, patient_id: str, report_id: str) -> dict[str, Any]:
        deleted = await self._repo.delete_report(patient_id, report_id)
        if deleted is None:
            raise ResourceNotFoundError(f"Patient report '{report_id}' not found.")
        logger.info("Patient intake report deleted: patient_id=%s report_id=%s", patient_id, report_id)
        return {"report_id": report_id, "patient_id": patient_id}

    @staticmethod
    def _report_to_dict(report) -> dict[str, Any]:
        return {
            "report_id": report.report_id,
            "patient_id": report.patient_id,
            "department": report.department,
            "uploaded_by": report.uploaded_by,
            "report_kind": report.report_kind,
            "filename": report.filename,
            "mime_type": report.mime_type,
            "size_bytes": report.size_bytes,
            "page_count": report.page_count,
            "document_category": report.document_category,
            "category_label": report.category_label,
            "extraction_method": report.extraction_method,
            "report_date": report.report_date,
            "document_payload": report.document_payload,
            "confirmed_fields": report.confirmed_fields or {},
            "has_file": bool(report.file_path),
            "created_at": report.created_at.isoformat() if report.created_at else None,
        }

    @staticmethod
    def _to_dict(patient) -> dict[str, Any]:
        return {
            "patient_id": patient.patient_id,
            "patient_code": patient.patient_code,
            "name": patient.name,
            "date_of_birth": patient.date_of_birth.isoformat() if patient.date_of_birth else None,
            "gender": patient.gender,
            "phone": patient.phone,
            "address": patient.address,
            "medical_history": patient.medical_history,
            "department": patient.department,
            "created_at": patient.created_at.isoformat() if patient.created_at else None,
        }

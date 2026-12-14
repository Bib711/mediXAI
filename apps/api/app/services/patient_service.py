"""Patient service — CRUD operations for patient records."""
import logging
import uuid
from datetime import datetime
from typing import Any

from app.repository.patient_repo import PatientRepository

logger = logging.getLogger("medixai")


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
        self, limit: int = 50, offset: int = 0, search: str | None = None
    ) -> tuple[list[dict[str, Any]], int]:
        patients, total = await self._repo.list_patients(limit=limit, offset=offset, search=search)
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
            "created_at": patient.created_at.isoformat() if patient.created_at else None,
        }

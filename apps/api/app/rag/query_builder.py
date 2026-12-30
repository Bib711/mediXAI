"""Structured retrieval query builder with medical synonym/acronym expansion."""
from __future__ import annotations

from app.rag.sanitizer import sanitize_clinical_context, scrub_pii_text
from app.rag.schemas import ClinicalExplanationRequest

# Medical acronym / canonical label expansion map aligned with MediXAI specialties.
LABEL_EXPANSIONS: dict[str, str] = {
    # Cardiology ECG (cardio14)
    "NORM": "normal ECG sinus rhythm baseline",
    "MI": "myocardial infarction heart attack ischemia ECG",
    "STTC": "ST-segment T-wave changes ischemia repolarization ECG",
    "CD": "conduction disturbance electrical delay ECG",
    "HYP": "ventricular hypertrophy heart enlargement voltage ECG",
    "AFIB": "atrial fibrillation irregular rhythm arrhythmia ECG",
    "STACH": "sinus tachycardia fast heart rate ECG",
    "SBRAD": "sinus bradycardia slow heart rate ECG",
    "LAFB": "left anterior fascicular block hemiblock ECG",
    "1AVB": "first-degree AV block atrioventricular PR interval ECG",
    "CRBBB": "complete right bundle branch block QRS widening ECG",
    "CLBBB": "complete left bundle branch block QRS widening ECG",
    "LVH": "left ventricular hypertrophy ECG voltage criteria",
    "PVC": "premature ventricular contraction ectopic beat ECG",
    # Cardiology Clinical
    "heart_disease": "coronary artery disease angina heart disease risk",
    "no_heart_disease": "coronary artery disease risk factors screening",
    # Pulmonology CXR
    "atelectasis": "atelectasis collapsed lung volume loss chest X-ray",
    "cardiomegaly": "cardiomegaly enlarged heart cardiothoracic ratio chest X-ray",
    "consolidation": "lung consolidation airspace opacity pneumonia chest X-ray",
    "pulmonary_edema": "pulmonary edema fluid lungs heart failure chest X-ray",
    "pleural_effusion": "pleural effusion fluid pleural space chest X-ray",
    "pneumonia": "pneumonia lung infection airspace consolidation chest X-ray",
    "pneumothorax": "pneumothorax collapsed lung air pleural space chest X-ray",
    "infiltration": "pulmonary infiltration lung opacity interstitial chest X-ray",
    "emphysema": "emphysema COPD hyperinflation alveoli chest X-ray",
    "pulmonary_fibrosis": "pulmonary fibrosis interstitial scarring lung chest X-ray",
    "pleural_thickening": "pleural thickening scarring pleura chest X-ray",
    "lung_nodule": "solitary pulmonary nodule lung spot chest X-ray CT follow-up",
    "lung_mass": "lung mass lesion opacity chest X-ray CT evaluation",
    "hernia": "hiatal hernia diaphragm chest X-ray",
    "tuberculosis": "tuberculosis pulmonary TB Mycobacterium chest X-ray",
    # Osteology
    "fracture": "limb bone fracture crack trauma radiograph X-ray",
    "knee_oa": "knee osteoarthritis Kellgren-Lawrence grading radiograph X-ray",
    "bone_tumor": "bone tumor lesion osteosarcoma radiograph MRI biopsy",
    # Neurology
    "brain_tumor": "brain tumor mass MRI",
    "glioma": "glioma brain tumor glial cells MRI",
    "meningioma": "meningioma brain meninges tumor MRI",
    "pituitary_adenoma": "pituitary adenoma pituitary tumor MRI",
    "stroke": "stroke ischemic hemorrhagic brain MRI",
    "alzheimers": "Alzheimer disease dementia brain MRI atrophy",
}

MODALITY_LABELS: dict[str, str] = {
    "clinical": "clinical risk factors tabular assessment",
    "ecg": "12-lead electrocardiogram ECG waveform",
    "chest_xray": "chest X-ray radiograph",
    "bone_xray": "limb joint bone X-ray radiograph",
    "brain_mri": "brain MRI magnetic resonance imaging",
}


def normalize_modality(raw_modality: str, specialty: str) -> str:
    """Map free-form specialty modality labels onto canonical KB filter tags."""
    m = raw_modality.strip().lower().replace("-", "_").replace(" ", "_")
    if "ecg" in m or "ekg" in m or "electrocardiogram" in m:
        return "ecg"
    if "chest" in m or "cxr" in m or "thorax" in m:
        return "chest_xray"
    if "bone" in m or "limb" in m or "joint" in m or "knee" in m or specialty == "osteology":
        return "bone_xray"
    if "mri" in m or "brain" in m or specialty == "neurology":
        return "brain_mri"
    if specialty == "pulmonology":
        return "chest_xray"
    if specialty == "cardiology":
        return "clinical"
    return m


def build_retrieval_queries(
    request: ClinicalExplanationRequest,
) -> tuple[list[str], dict[str, object]]:
    """Generate focused per-finding + aggregate retrieval queries and metadata filters."""
    canonical_modality = normalize_modality(request.modality, request.specialty)
    safe_ctx = sanitize_clinical_context(request.clinical_context)

    prioritized = sorted(
        request.findings,
        key=lambda f: (1 if f.above_threshold else 0, f.score),
        reverse=True,
    )
    flagged = [f for f in prioritized if f.above_threshold][:5]
    targets = flagged if flagged else prioritized[:3]

    queries: list[str] = []
    condition_tags: list[str] = []

    modality_desc = MODALITY_LABELS.get(canonical_modality, canonical_modality)

    for finding in targets:
        expanded = (
            LABEL_EXPANSIONS.get(finding.label_id)
            or LABEL_EXPANSIONS.get(finding.label_id.upper())
            or LABEL_EXPANSIONS.get(finding.label_id.lower())
            or finding.display_name
        )
        condition_tags.append(finding.label_id)
        if finding.label_id.lower() != finding.label_id:
            condition_tags.append(finding.label_id.lower())
        q = f"{expanded} {finding.display_name} {request.specialty} {modality_desc}".strip()
        if q not in queries:
            queries.append(scrub_pii_text(q, max_length=300))

    # Add an aggregate query combining top prediction + key safe context signals
    primary_clean = scrub_pii_text(request.primary_prediction, max_length=120)
    ctx_terms: list[str] = []
    for k in ("symptoms", "symptom_summary", "flagged_labels"):
        val = safe_ctx.get(k)
        if isinstance(val, list) and val:
            ctx_terms.extend(str(x) for x in val[:4])
        elif isinstance(val, str) and val:
            ctx_terms.append(val)
    if canonical_modality == "clinical" and request.specialty == "cardiology":
        ctx_terms.append("coronary artery disease angina blood pressure cholesterol ECG")

    agg_parts = [request.specialty, modality_desc, primary_clean, " ".join(ctx_terms)]
    agg_query = scrub_pii_text(" ".join(p for p in agg_parts if p), max_length=350)
    if agg_query and agg_query not in queries:
        queries.append(agg_query)

    # Deduplicate condition tags preserving order
    unique_tags: list[str] = []
    for t in condition_tags:
        if t and t not in unique_tags:
            unique_tags.append(t)

    filters: dict[str, object] = {
        "specialty": request.specialty,
        "modality": canonical_modality,
        "condition_tags": unique_tags,
    }
    return queries, filters

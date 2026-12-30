"""Reproducible medical knowledge base curator for MediXAI Hybrid RAG.

Fetches ONLY authoritative, properly licensed reference material:
1. NLM MedlinePlus Health Topics Web Service (U.S. Government Public Domain,
   https://wsearch.nlm.nih.gov/ws/query?db=healthTopics — NEVER scrapes A.D.A.M. /ency/).
2. Europe PMC Open-Access REST API (resultType=core, strictly filtered to CC BY / CC0 /
   CC BY-SA peer-reviewed abstracts with explicit PMCID/DOI/license provenance).

Writes versioned JSON documents to ``knowledge_base/medical_kb/docs/`` plus a
checksummed ``knowledge_base/medical_kb/kb_manifest.json`` so every citation
URL, license, and passage is 100% real and auditable.

Usage:
    python scripts/curate_medical_kb.py
"""
from __future__ import annotations

import hashlib
import html
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import xml.etree.ElementTree as ET

import requests

REPO_ROOT = Path(__file__).resolve().parents[1]
KB_ROOT = REPO_ROOT / "knowledge_base" / "medical_kb"
DOCS_DIR = KB_ROOT / "docs"
KB_VERSION = "1.0.0"

ALLOWED_EPMC_LICENSES = {"cc by", "cc0", "cc by-sa"}
USER_AGENT = "MediXAI-KB-Curator/1.0 (academic medical decision-support research)"

# ---------------------------------------------------------------------------
# Curated authoritative queries mapped to MediXAI specialties & label tags
# ---------------------------------------------------------------------------

MEDLINEPLUS_TARGETS: list[dict[str, Any]] = [
    # Cardiology — Clinical & ECG overview
    {
        "doc_id": "mlp_coronary_artery_disease",
        "term": "coronary artery disease",
        "expected_url_substr": "coronaryarterydisease.html",
        "specialty": "cardiology",
        "condition_tags": ["coronary_artery_disease", "heart_disease", "cad", "ischemia"],
        "modality": "clinical",
    },
    {
        "doc_id": "mlp_heart_disease",
        "term": "heart diseases",
        "expected_url_substr": "/heartdiseases.html",
        "specialty": "cardiology",
        "condition_tags": ["heart_disease", "cardiovascular_disease"],
        "modality": "clinical",
    },
    {
        "doc_id": "mlp_heart_health_tests",
        "term": "heart health tests electrocardiogram ECG",
        "expected_url_substr": "hearthealthtests.html",
        "specialty": "cardiology",
        "condition_tags": ["NORM", "MI", "STTC", "CD", "AFIB", "ecg", "electrocardiogram"],
        "modality": "ecg",
    },
    {
        "doc_id": "mlp_heart_attack",
        "term": "heart attack myocardial infarction",
        "expected_url_substr": "heartattack.html",
        "specialty": "cardiology",
        "condition_tags": ["MI", "myocardial_infarction", "ischemia", "STTC"],
        "modality": "ecg",
    },
    {
        "doc_id": "mlp_angina",
        "term": "angina chest pain",
        "expected_url_substr": "angina.html",
        "specialty": "cardiology",
        "condition_tags": ["angina", "cp", "chest_pain", "heart_disease", "ischemia"],
        "modality": "clinical",
    },
    {
        "doc_id": "mlp_atrial_fibrillation",
        "term": "atrial fibrillation",
        "expected_url_substr": "atrialfibrillation.html",
        "specialty": "cardiology",
        "condition_tags": ["AFIB", "atrial_fibrillation", "arrhythmia"],
        "modality": "ecg",
    },
    {
        "doc_id": "mlp_arrhythmia",
        "term": "arrhythmia",
        "expected_url_substr": "arrhythmia.html",
        "specialty": "cardiology",
        "condition_tags": ["arrhythmia", "STACH", "SBRAD", "PVC", "CD", "1AVB", "AFIB", "NORM"],
        "modality": "ecg",
    },
    {
        "doc_id": "mlp_heart_failure",
        "term": "heart failure",
        "expected_url_substr": "heartfailure.html",
        "specialty": "cardiology",
        "condition_tags": ["heart_failure", "cardiomegaly", "pulmonary_edema", "HYP", "LVH"],
        "modality": "clinical",
    },
    {
        "doc_id": "mlp_high_blood_pressure",
        "term": "high blood pressure hypertension",
        "expected_url_substr": "highbloodpressure.html",
        "specialty": "cardiology",
        "condition_tags": ["hypertension", "trestbps", "LVH", "HYP", "heart_disease"],
        "modality": "clinical",
    },
    {
        "doc_id": "mlp_cholesterol",
        "term": "cholesterol",
        "expected_url_substr": "cholesterol.html",
        "specialty": "cardiology",
        "condition_tags": ["cholesterol", "chol", "coronary_artery_disease", "heart_disease"],
        "modality": "clinical",
    },
    {
        "doc_id": "mlp_cardiomyopathy",
        "term": "cardiomyopathy",
        "expected_url_substr": "cardiomyopathy.html",
        "specialty": "cardiology",
        "condition_tags": ["cardiomegaly", "HYP", "LVH", "heart_failure", "heart_disease"],
        "modality": "clinical",
    },
    {
        "doc_id": "mlp_heart_valve_diseases",
        "term": "heart valve diseases",
        "expected_url_substr": "heartvalvediseases.html",
        "specialty": "cardiology",
        "condition_tags": ["heart_disease", "heart_valve"],
        "modality": "clinical",
    },
    # Pulmonology — Chest X-ray findings & TB
    {
        "doc_id": "mlp_pneumonia",
        "term": "pneumonia",
        "expected_url_substr": "pneumonia.html",
        "specialty": "pulmonology",
        "condition_tags": ["pneumonia", "consolidation", "infiltration"],
        "modality": "chest_xray",
    },
    {
        "doc_id": "mlp_pleural_disorders",
        "term": "pleural disorders",
        "expected_url_substr": "pleuraldisorders.html",
        "specialty": "pulmonology",
        "condition_tags": ["pleural_effusion", "pleural_thickening", "pneumothorax"],
        "modality": "chest_xray",
    },
    {
        "doc_id": "mlp_collapsed_lung",
        "term": "collapsed lung pneumothorax atelectasis",
        "expected_url_substr": "collapsedlung.html",
        "specialty": "pulmonology",
        "condition_tags": ["pneumothorax", "atelectasis"],
        "modality": "chest_xray",
    },
    {
        "doc_id": "mlp_pulmonary_edema",
        "term": "pulmonary edema",
        "expected_url_substr": "pulmonaryedema.html",
        "specialty": "pulmonology",
        "condition_tags": ["pulmonary_edema", "edema", "cardiomegaly", "pleural_effusion"],
        "modality": "chest_xray",
    },
    {
        "doc_id": "mlp_lung_diseases",
        "term": "lung diseases chest x-ray",
        "expected_url_substr": "lungdiseases.html",
        "specialty": "pulmonology",
        "condition_tags": ["infiltration", "consolidation", "lung_nodule", "lung_mass", "pulmonary_fibrosis"],
        "modality": "chest_xray",
    },
    {
        "doc_id": "mlp_emphysema",
        "term": "emphysema",
        "expected_url_substr": "emphysema.html",
        "specialty": "pulmonology",
        "condition_tags": ["emphysema", "copd"],
        "modality": "chest_xray",
    },
    {
        "doc_id": "mlp_pulmonary_fibrosis",
        "term": "pulmonary fibrosis",
        "expected_url_substr": "pulmonaryfibrosis.html",
        "specialty": "pulmonology",
        "condition_tags": ["pulmonary_fibrosis", "fibrosis", "interstitial_lung_disease"],
        "modality": "chest_xray",
    },
    {
        "doc_id": "mlp_lung_cancer",
        "term": "lung cancer",
        "expected_url_substr": "lungcancer.html",
        "specialty": "pulmonology",
        "condition_tags": ["lung_nodule", "lung_mass", "nodule", "mass"],
        "modality": "chest_xray",
    },
    {
        "doc_id": "mlp_hiatal_hernia",
        "term": "hiatal hernia",
        "expected_url_substr": "hiatalhernia.html",
        "specialty": "pulmonology",
        "condition_tags": ["hernia", "hiatal_hernia"],
        "modality": "chest_xray",
    },
    {
        "doc_id": "mlp_tuberculosis",
        "term": "tuberculosis",
        "expected_url_substr": "tuberculosis.html",
        "specialty": "pulmonology",
        "condition_tags": ["tuberculosis", "tb", "consolidation", "infiltration", "pleural_effusion"],
        "modality": "chest_xray",
    },
    {
        "doc_id": "mlp_interstitial_lung_diseases",
        "term": "interstitial lung diseases",
        "expected_url_substr": "interstitiallungdiseases.html",
        "specialty": "pulmonology",
        "condition_tags": ["pulmonary_fibrosis", "infiltration", "interstitial_lung_disease"],
        "modality": "chest_xray",
    },
    {
        "doc_id": "mlp_copd",
        "term": "chronic obstructive pulmonary disease COPD",
        "expected_url_substr": "copd.html",
        "specialty": "pulmonology",
        "condition_tags": ["emphysema", "copd"],
        "modality": "chest_xray",
    },
    # Osteology
    {
        "doc_id": "mlp_fractures",
        "term": "fractures broken bone",
        "expected_url_substr": "fractures.html",
        "specialty": "osteology",
        "condition_tags": ["fracture", "limb_fracture"],
        "modality": "bone_xray",
    },
    {
        "doc_id": "mlp_osteoarthritis",
        "term": "osteoarthritis",
        "expected_url_substr": "osteoarthritis.html",
        "specialty": "osteology",
        "condition_tags": ["knee_oa", "osteoarthritis"],
        "modality": "bone_xray",
    },
    {
        "doc_id": "mlp_bone_cancer",
        "term": "bone cancer bone tumor",
        "expected_url_substr": "bonecancer.html",
        "specialty": "osteology",
        "condition_tags": ["bone_tumor", "bone_lesion", "osteosarcoma"],
        "modality": "bone_xray",
    },
    {
        "doc_id": "mlp_osteoporosis",
        "term": "osteoporosis",
        "expected_url_substr": "osteoporosis.html",
        "specialty": "osteology",
        "condition_tags": ["fracture", "bone_density", "osteoporosis"],
        "modality": "bone_xray",
    },
    {
        "doc_id": "mlp_xrays",
        "term": "x-rays diagnostic imaging",
        "expected_url_substr": "xrays.html",
        "specialty": "osteology",
        "condition_tags": ["fracture", "knee_oa", "bone_tumor", "xray"],
        "modality": "bone_xray",
    },
    # Neurology
    {
        "doc_id": "mlp_brain_tumors",
        "term": "brain tumors",
        "expected_url_substr": "braintumors.html",
        "specialty": "neurology",
        "condition_tags": ["brain_tumor", "glioma", "meningioma", "pituitary_adenoma"],
        "modality": "brain_mri",
    },
    {
        "doc_id": "mlp_pituitary_tumors",
        "term": "pituitary tumors",
        "expected_url_substr": "pituitarytumors.html",
        "specialty": "neurology",
        "condition_tags": ["pituitary_adenoma", "brain_tumor"],
        "modality": "brain_mri",
    },
    {
        "doc_id": "mlp_stroke",
        "term": "stroke",
        "expected_url_substr": "stroke.html",
        "specialty": "neurology",
        "condition_tags": ["stroke", "ischemic_stroke", "hemorrhagic_stroke"],
        "modality": "brain_mri",
    },
    {
        "doc_id": "mlp_alzheimers",
        "term": "alzheimer disease",
        "expected_url_substr": "alzheimersdisease.html",
        "specialty": "neurology",
        "condition_tags": ["alzheimers", "dementia", "neurodegeneration"],
        "modality": "brain_mri",
    },
    {
        "doc_id": "mlp_mri_scans",
        "term": "MRI scans magnetic resonance imaging",
        "expected_url_substr": "mriscans.html",
        "specialty": "neurology",
        "condition_tags": ["brain_mri", "brain_tumor", "stroke", "alzheimers"],
        "modality": "brain_mri",
    },
]

# Peer-reviewed Open-Access (CC BY / CC0 / CC BY-SA only) Europe PMC queries
# covering narrow radiographic/ECG concepts missing from MedlinePlus health topics.
EUROPEPMC_TARGETS: list[dict[str, Any]] = [
    # Cardiology 12-lead ECG conduction / hypertrophy / ST-T / ectopy
    {
        "doc_id": "epmc_bundle_branch_block",
        "query": 'TITLE:"bundle branch block"',
        "required_title_terms": ["bundle branch block"],
        "specialty": "cardiology",
        "condition_tags": ["CLBBB", "CRBBB", "CD", "conduction_disturbance"],
        "modality": "ecg",
        "max_docs": 2,
    },
    {
        "doc_id": "epmc_lafb_ecg",
        "query": 'TITLE:"left anterior fascicular block"',
        "required_title_terms": ["fascicular block"],
        "specialty": "cardiology",
        "condition_tags": ["LAFB", "CD", "conduction_disturbance"],
        "modality": "ecg",
        "max_docs": 2,
    },
    {
        "doc_id": "epmc_first_degree_av_block",
        "query": 'TITLE:"first-degree atrioventricular block" OR TITLE:"first-degree AV block"',
        "required_title_terms": ["av block", "atrioventricular block"],
        "specialty": "cardiology",
        "condition_tags": ["1AVB", "CD", "conduction_disturbance"],
        "modality": "ecg",
        "max_docs": 2,
    },
    {
        "doc_id": "epmc_lvh_ecg",
        "query": 'TITLE:"left ventricular hypertrophy" AND (electrocardiogram OR ECG)',
        "required_title_terms": ["left ventricular hypertrophy"],
        "specialty": "cardiology",
        "condition_tags": ["LVH", "HYP", "hypertrophy"],
        "modality": "ecg",
        "max_docs": 2,
    },
    {
        "doc_id": "epmc_sttc_mi_ecg",
        "query": 'TITLE:"ST-segment" AND (ECG OR electrocardiogram OR infarction OR ischemia)',
        "required_title_terms": ["st-segment", "st segment", "myocardial infarction"],
        "specialty": "cardiology",
        "condition_tags": ["STTC", "MI", "NORM", "ischemia"],
        "modality": "ecg",
        "max_docs": 2,
    },
    {
        "doc_id": "epmc_pvc_ecg",
        "query": 'TITLE:"premature ventricular contraction" OR TITLE:"premature ventricular complexes"',
        "required_title_terms": ["premature ventricular"],
        "specialty": "cardiology",
        "condition_tags": ["PVC", "arrhythmia"],
        "modality": "ecg",
        "max_docs": 2,
    },
    {
        "doc_id": "epmc_sinus_tachy_brady",
        "query": 'TITLE:"sinus tachycardia" OR TITLE:"sinus bradycardia"',
        "required_title_terms": ["sinus tachycardia", "sinus bradycardia"],
        "specialty": "cardiology",
        "condition_tags": ["STACH", "SBRAD", "arrhythmia"],
        "modality": "ecg",
        "max_docs": 2,
    },
    {
        "doc_id": "epmc_cad_exercise_ecg",
        "query": 'TITLE:"coronary artery disease" AND (TITLE:exercise OR TITLE:prediction OR TITLE:diagnosis) AND electrocardiogram',
        "required_title_terms": ["coronary artery disease"],
        "specialty": "cardiology",
        "condition_tags": ["coronary_artery_disease", "heart_disease", "oldpeak", "exang", "thalach"],
        "modality": "clinical",
        "max_docs": 2,
    },
    # Pulmonology radiographic signs
    {
        "doc_id": "epmc_cxr_cardiomegaly",
        "query": 'TITLE:cardiomegaly AND ("chest radiograph" OR "chest x-ray" OR cardiothoracic)',
        "required_title_terms": ["cardiomegaly"],
        "specialty": "pulmonology",
        "condition_tags": ["cardiomegaly"],
        "modality": "chest_xray",
        "max_docs": 2,
    },
    {
        "doc_id": "epmc_cxr_atelectasis",
        "query": 'TITLE:atelectasis AND (TITLE:review OR TITLE:diagnosis OR TITLE:radiograph OR TITLE:imaging OR TITLE:detection) NOT TITLE:case',
        "required_title_terms": ["atelectasis"],
        "specialty": "pulmonology",
        "condition_tags": ["atelectasis"],
        "modality": "chest_xray",
        "max_docs": 2,
    },
    {
        "doc_id": "epmc_cxr_consolidation_infiltration",
        "query": '(TITLE:consolidation OR TITLE:infiltrates) AND (TITLE:lung OR TITLE:pulmonary OR TITLE:pneumonia OR "chest x-ray")',
        "required_title_terms": ["consolidation", "infiltrate", "infiltration"],
        "specialty": "pulmonology",
        "condition_tags": ["consolidation", "infiltration", "pneumonia"],
        "modality": "chest_xray",
        "max_docs": 2,
    },
    {
        "doc_id": "epmc_cxr_nodule_mass",
        "query": 'TITLE:"pulmonary nodule" OR TITLE:"lung nodule"',
        "required_title_terms": ["nodule"],
        "specialty": "pulmonology",
        "condition_tags": ["lung_nodule", "lung_mass", "nodule", "mass"],
        "modality": "chest_xray",
        "max_docs": 2,
    },
    {
        "doc_id": "epmc_cxr_pleural_thickening_effusion",
        "query": 'TITLE:"pleural effusion" OR TITLE:"pleural thickening"',
        "required_title_terms": ["pleural effusion", "pleural thickening"],
        "specialty": "pulmonology",
        "condition_tags": ["pleural_thickening", "pleural_effusion"],
        "modality": "chest_xray",
        "max_docs": 2,
    },
    {
        "doc_id": "epmc_cxr_pneumothorax",
        "query": 'TITLE:pneumothorax AND (TITLE:radiograph OR TITLE:"chest x-ray" OR TITLE:diagnosis OR TITLE:review) NOT TITLE:case',
        "required_title_terms": ["pneumothorax"],
        "specialty": "pulmonology",
        "condition_tags": ["pneumothorax"],
        "modality": "chest_xray",
        "max_docs": 2,
    },
    {
        "doc_id": "epmc_cxr_pulmonary_edema",
        "query": 'TITLE:"pulmonary edema" AND (TITLE:radiograph OR TITLE:diagnosis OR TITLE:review OR TITLE:imaging) NOT TITLE:case',
        "required_title_terms": ["pulmonary edema"],
        "specialty": "pulmonology",
        "condition_tags": ["pulmonary_edema", "edema"],
        "modality": "chest_xray",
        "max_docs": 2,
    },
    # Osteology radiographic grading & lesion detection
    {
        "doc_id": "epmc_knee_oa_kl",
        "query": 'TITLE:"Kellgren" AND osteoarthritis',
        "required_title_terms": ["kellgren"],
        "specialty": "osteology",
        "condition_tags": ["knee_oa", "osteoarthritis"],
        "modality": "bone_xray",
        "max_docs": 2,
    },
    {
        "doc_id": "epmc_fracture_xray_detection",
        "query": 'TITLE:fracture AND (TITLE:radiograph OR TITLE:"x-ray" OR TITLE:detection) AND (limb OR wrist OR extremity OR bone)',
        "required_title_terms": ["fracture"],
        "specialty": "osteology",
        "condition_tags": ["fracture", "limb_fracture"],
        "modality": "bone_xray",
        "max_docs": 2,
    },
    {
        "doc_id": "epmc_bone_tumor_radiograph",
        "query": '(TITLE:"bone tumor" OR TITLE:"bone tumors" OR TITLE:osteosarcoma) AND (TITLE:imaging OR TITLE:radiograph OR TITLE:radiology OR TITLE:review OR TITLE:MRI) NOT TITLE:case',
        "required_title_terms": ["bone tumor", "bone tumour", "osteosarcoma"],
        "specialty": "osteology",
        "condition_tags": ["bone_tumor", "bone_lesion", "osteosarcoma"],
        "modality": "bone_xray",
        "max_docs": 2,
    },
    # Neurology MRI subtypes
    {
        "doc_id": "epmc_glioma_mri",
        "query": 'TITLE:glioma AND TITLE:MRI',
        "required_title_terms": ["glioma"],
        "specialty": "neurology",
        "condition_tags": ["glioma", "brain_tumor"],
        "modality": "brain_mri",
        "max_docs": 2,
    },
    {
        "doc_id": "epmc_meningioma_mri",
        "query": 'TITLE:meningioma AND (TITLE:MRI OR TITLE:imaging OR TITLE:diagnosis)',
        "required_title_terms": ["meningioma"],
        "specialty": "neurology",
        "condition_tags": ["meningioma", "brain_tumor"],
        "modality": "brain_mri",
        "max_docs": 2,
    },
    {
        "doc_id": "epmc_pituitary_adenoma_mri",
        "query": 'TITLE:"pituitary adenoma" AND (MRI OR imaging OR diagnosis)',
        "required_title_terms": ["pituitary adenoma"],
        "specialty": "neurology",
        "condition_tags": ["pituitary_adenoma", "brain_tumor"],
        "modality": "brain_mri",
        "max_docs": 2,
    },
    {
        "doc_id": "epmc_stroke_alzheimers_mri",
        "query": 'TITLE:"ischemic stroke" AND TITLE:MRI',
        "required_title_terms": ["stroke"],
        "specialty": "neurology",
        "condition_tags": ["stroke", "ischemic_stroke"],
        "modality": "brain_mri",
        "max_docs": 1,
    },
    {
        "doc_id": "epmc_alzheimers_mri",
        "query": 'TITLE:"Alzheimer" AND TITLE:MRI AND (atrophy OR diagnosis OR biomarker)',
        "required_title_terms": ["alzheimer"],
        "specialty": "neurology",
        "condition_tags": ["alzheimers", "dementia"],
        "modality": "brain_mri",
        "max_docs": 1,
    },
]


def _clean_html_to_text(raw: str) -> str:
    """Strip HTML tags/entities and collapse whitespace safely."""
    text = html.unescape(raw or "")
    text = re.sub(r"<br\s*/?>", "\n", text, flags=re.IGNORECASE)
    text = re.sub(r"</p\s*>", "\n\n", text, flags=re.IGNORECASE)
    text = re.sub(r"</li\s*>", "\n", text, flags=re.IGNORECASE)
    text = re.sub(r"<li[^>]*>", "- ", text, flags=re.IGNORECASE)
    text = re.sub(r"<h[1-6][^>]*>(.*?)</h[1-6]>", r"\n\n### \1\n", text, flags=re.IGNORECASE | re.DOTALL)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _split_medlineplus_sections(raw_html: str) -> list[dict[str, str]]:
    """Convert MedlinePlus FullSummary HTML into clean heading/body sections."""
    unescaped = html.unescape(raw_html or "")
    # Remove query highlight spans inserted by search API
    unescaped = re.sub(r'<span class="qt\d+">(.*?)</span>', r"\1", unescaped, flags=re.DOTALL)
    # Promote MedlinePlus bold/lead headings wrapped right before <p> or <ul>
    unescaped = re.sub(
        r"(?:^|\n|</p>|</ul>)\s*([A-Z][^.?!\n<]{2,80}\??)\s*(?=<(?:p|ul)\b)",
        r"\n\n### \1\n",
        unescaped,
    )
    unescaped = re.sub(
        r"<p[^>]*>\s*<(?:strong|b)>([^<]{2,90})</(?:strong|b)>\s*</p>",
        r"\n\n### \1\n",
        unescaped,
        flags=re.IGNORECASE,
    )
    cleaned = _clean_html_to_text(unescaped)
    blocks = [b.strip() for b in re.split(r"\n\s*\n", cleaned) if b.strip()]
    sections: list[dict[str, str]] = []
    current_heading = "Overview"
    current_lines: list[str] = []

    for block in blocks:
        if block.startswith("### "):
            if current_lines:
                sections.append({"heading": current_heading, "text": "\n\n".join(current_lines)})
                current_lines = []
            current_heading = block[4:].strip()
        elif len(block) < 110 and block.endswith("?") and "\n" not in block:
            if current_lines:
                sections.append({"heading": current_heading, "text": "\n\n".join(current_lines)})
                current_lines = []
            current_heading = block.strip()
        else:
            current_lines.append(block)

    if current_lines:
        sections.append({"heading": current_heading, "text": "\n\n".join(current_lines)})

    return [s for s in sections if len(s["text"]) >= 40]


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _fetch_medlineplus_topic(session: requests.Session, target: dict[str, Any]) -> dict[str, Any] | None:
    params = {"db": "healthTopics", "term": target["term"], "retmax": 12}
    resp = session.get("https://wsearch.nlm.nih.gov/ws/query", params=params, timeout=20)
    resp.raise_for_status()
    root = ET.fromstring(resp.text)

    chosen = None
    expected = target["expected_url_substr"].lower()
    docs = root.findall(".//document")
    for doc in docs:
        url = (doc.attrib.get("url") or "").lower()
        if expected in url:
            chosen = doc
            break
    if chosen is None:
        return None

    url = chosen.attrib.get("url", "").strip()
    if not url.startswith("https://medlineplus.gov/") or "/ency/" in url:
        print(f"  [SKIP] {target['doc_id']}: unexpected URL {url}")
        return None

    fields: dict[str, list[str]] = {}
    for c in chosen.findall("content"):
        name = c.attrib.get("name", "")
        fields.setdefault(name, []).append(c.text or "")

    title = _clean_html_to_text(" ".join(fields.get("title", []))) or target["term"].title()
    org = _clean_html_to_text(" ".join(fields.get("organizationName", []))) or "National Library of Medicine"
    alt_titles = [_clean_html_to_text(t) for t in fields.get("altTitle", []) if t.strip()]
    summary_raw = "\n\n".join(fields.get("FullSummary", []))
    sections = _split_medlineplus_sections(summary_raw)
    if not sections:
        snippet = _clean_html_to_text(" ".join(fields.get("snippet", [])))
        if not snippet:
            return None
        sections = [{"heading": "Overview", "text": snippet}]

    full_text = "\n\n".join(f"{s['heading']}\n{s['text']}" for s in sections)
    return {
        "doc_id": target["doc_id"],
        "kb_version": KB_VERSION,
        "title": title,
        "alt_titles": alt_titles,
        "source_org": f"{org} (MedlinePlus)",
        "source_type": "medlineplus_health_topic",
        "source_url": url,
        "license": "Public Domain (U.S. Government / NLM)",
        "publication_date": "Living Health Topic (NLM)",
        "specialty": target["specialty"],
        "condition_tags": target["condition_tags"],
        "modality": target["modality"],
        "sections": sections,
        "content_sha256": _sha256_text(full_text),
        "retrieved_at": datetime.now(timezone.utc).isoformat(),
    }


def _fetch_europepmc_docs(session: requests.Session, target: dict[str, Any]) -> list[dict[str, Any]]:
    query = f"({target['query']}) AND OPEN_ACCESS:y AND HAS_ABSTRACT:y AND IN_EPMC:y"
    params = {
        "query": query,
        "format": "json",
        "resultType": "core",
        "pageSize": 25,
    }
    resp = session.get("https://www.ebi.ac.uk/europepmc/webservices/rest/search", params=params, timeout=25)
    resp.raise_for_status()
    results = resp.json().get("resultList", {}).get("result", [])

    req_terms = [t.lower() for t in target.get("required_title_terms", [])]
    collected: list[dict[str, Any]] = []
    for item in results:
        if len(collected) >= target.get("max_docs", 2):
            break
        lic = str(item.get("license") or "").strip().lower()
        if lic not in ALLOWED_EPMC_LICENSES:
            continue
        pmcid = str(item.get("pmcid") or "").strip()
        title = _clean_html_to_text(str(item.get("title") or ""))
        abstract = _clean_html_to_text(str(item.get("abstractText") or ""))
        if not pmcid or not title or len(abstract) < 350:
            continue
        title_low = title.lower()
        if req_terms and not any(term in title_low for term in req_terms):
            continue
        # Discard pure veterinary / non-human papers and single-patient case reports
        if re.search(r"\b(canine|feline|equine|porcine|bovine|zebrafish|murine|veterinary|dog|cat|rat|mouse|case report|bisphenol|holothuria|vestibular)\b", title_low):
            continue

        pub_year = str(item.get("pubYear") or "")
        first_pub = str(item.get("firstPublicationDate") or pub_year)
        doi = str(item.get("doi") or "").strip() or None
        pmid = str(item.get("pmid") or "").strip() or None
        journal = str((item.get("journalInfo") or {}).get("journal", {}).get("title") or "").strip()
        authors = str(item.get("authorString") or "").strip()
        url = f"https://pmc.ncbi.nlm.nih.gov/articles/{pmcid}/"

        # Break structured abstracts on uppercase labels like BACKGROUND:, METHODS:, RESULTS:, CONCLUSIONS:
        sections: list[dict[str, str]] = []
        parts = re.split(
            r"\b(BACKGROUND|OBJECTIVE|OBJECTIVES|PURPOSE|INTRODUCTION|METHODS|MATERIALS AND METHODS|RESULTS|FINDINGS|DISCUSSION|CONCLUSION|CONCLUSIONS)\s*:\s*",
            abstract,
            flags=re.IGNORECASE,
        )
        if len(parts) >= 3:
            if parts[0].strip():
                sections.append({"heading": "Overview", "text": parts[0].strip()})
            for idx in range(1, len(parts) - 1, 2):
                heading = parts[idx].strip().title()
                body = parts[idx + 1].strip()
                if len(body) >= 40:
                    sections.append({"heading": heading, "text": body})
        else:
            sections = [{"heading": "Abstract", "text": abstract}]

        if not sections:
            continue

        full_text = "\n\n".join(f"{s['heading']}\n{s['text']}" for s in sections)
        doc_id = f"{target['doc_id']}_{pmcid.lower()}"
        collected.append({
            "doc_id": doc_id,
            "kb_version": KB_VERSION,
            "title": title,
            "alt_titles": [],
            "source_org": journal or "PubMed Central Open Access",
            "source_type": "europepmc_open_access_abstract",
            "source_url": url,
            "license": lic.upper(),
            "publication_date": first_pub or "Unknown",
            "pmcid": pmcid,
            "pmid": pmid,
            "doi": doi,
            "authors": authors[:300] if authors else None,
            "specialty": target["specialty"],
            "condition_tags": target["condition_tags"],
            "modality": target["modality"],
            "sections": sections,
            "content_sha256": _sha256_text(full_text),
            "retrieved_at": datetime.now(timezone.utc).isoformat(),
        })
    return collected


def main() -> None:
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    # Clean previously generated files so removed/off-topic docs never linger
    for stale in DOCS_DIR.glob("*.json"):
        stale.unlink()
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})

    seen_hashes: set[str] = set()
    manifest_docs: list[dict[str, Any]] = []
    errors: list[str] = []

    print(f"Curating MediXAI Medical KB v{KB_VERSION} -> {KB_ROOT}")

    # 1. MedlinePlus Public Domain Health Topics
    for target in MEDLINEPLUS_TARGETS:
        try:
            doc = _fetch_medlineplus_topic(session, target)
            if not doc:
                errors.append(f"medlineplus:{target['doc_id']}: no match")
                print(f"  [MISS] {target['doc_id']}")
                continue
            if doc["content_sha256"] in seen_hashes:
                print(f"  [DUP]  {doc['doc_id']} (skipped duplicate content)")
                continue
            seen_hashes.add(doc["content_sha256"])
            out_path = DOCS_DIR / f"{doc['doc_id']}.json"
            out_path.write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")
            manifest_docs.append({
                "doc_id": doc["doc_id"],
                "file": f"docs/{out_path.name}",
                "specialty": doc["specialty"],
                "modality": doc["modality"],
                "condition_tags": doc["condition_tags"],
                "source_type": doc["source_type"],
                "source_url": doc["source_url"],
                "license": doc["license"],
                "content_sha256": doc["content_sha256"],
                "section_count": len(doc["sections"]),
            })
            print(f"  [OK]   {doc['doc_id']} ({len(doc['sections'])} sections) -> {doc['source_url']}")
            time.sleep(0.25)
        except Exception as exc:
            errors.append(f"medlineplus:{target['doc_id']}: {exc}")
            print(f"  [ERR]  {target['doc_id']}: {exc}")

    # 2. Europe PMC Open Access (CC BY / CC0 / CC BY-SA only)
    for target in EUROPEPMC_TARGETS:
        try:
            docs = _fetch_europepmc_docs(session, target)
            if not docs:
                errors.append(f"europepmc:{target['doc_id']}: 0 CC-BY/CC0 docs found")
                print(f"  [MISS] {target['doc_id']}")
                continue
            for doc in docs:
                if doc["content_sha256"] in seen_hashes:
                    continue
                seen_hashes.add(doc["content_sha256"])
                out_path = DOCS_DIR / f"{doc['doc_id']}.json"
                out_path.write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")
                manifest_docs.append({
                    "doc_id": doc["doc_id"],
                    "file": f"docs/{out_path.name}",
                    "specialty": doc["specialty"],
                    "modality": doc["modality"],
                    "condition_tags": doc["condition_tags"],
                    "source_type": doc["source_type"],
                    "source_url": doc["source_url"],
                    "license": doc["license"],
                    "content_sha256": doc["content_sha256"],
                    "section_count": len(doc["sections"]),
                })
                print(f"  [OK]   {doc['doc_id']} [{doc['license']}] -> {doc['source_url']}")
            time.sleep(0.35)
        except Exception as exc:
            errors.append(f"europepmc:{target['doc_id']}: {exc}")
            print(f"  [ERR]  {target['doc_id']}: {exc}")

    # Summary by specialty
    by_specialty: dict[str, int] = {}
    for d in manifest_docs:
        by_specialty[d["specialty"]] = by_specialty.get(d["specialty"], 0) + 1

    manifest = {
        "kb_version": KB_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_documents": len(manifest_docs),
        "documents_by_specialty": by_specialty,
        "licensing_policy": (
            "Strictly U.S. Government Public Domain (NLM MedlinePlus Health Topics API; "
            "no A.D.A.M. encyclopedia pages) and Europe PMC Open-Access peer-reviewed "
            "abstracts licensed under CC BY, CC0, or CC BY-SA."
        ),
        "errors": errors,
        "documents": manifest_docs,
    }
    (KB_ROOT / "kb_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\nDone: {len(manifest_docs)} verified documents curated. By specialty: {by_specialty}")
    if errors:
        print(f"Warnings/misses ({len(errors)}): {errors}")


if __name__ == "__main__":
    main()

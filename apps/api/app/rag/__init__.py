"""Shared Hybrid Retrieval-Augmented Generation (Hybrid RAG) Clinical Explanation Engine.

Reusable across Cardiology (clinical tabular + 12-lead ECG), Pulmonology (chest X-ray),
Osteology (limb/joint X-ray), and future Neurology (brain MRI) modules without loading
retrieval or reranking models separately per specialty.
"""
from app.rag.engine import ClinicalExplanationEngine, get_explanation_engine

__all__ = ["ClinicalExplanationEngine", "get_explanation_engine"]

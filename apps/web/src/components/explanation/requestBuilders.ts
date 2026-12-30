import { normalizeUnitProbability } from "../../lib/utils";
import type {
  ClinicalExplanationRequest,
  EcgPredictionData,
  ExplanationData,
  OsteologyPredictionData,
  PredictionData,
  PulmonologyPredictionData,
} from "../../api/types";

export function buildCardiologyClinicalRagRequest(params: {
  assessmentId?: string;
  prediction: PredictionData;
  explanation?: ExplanationData | null;
  modelVersion?: string | null;
  inputSummary?: Record<string, unknown> | null;
}): ClinicalExplanationRequest {
  const { assessmentId, prediction, explanation, modelVersion, inputSummary } = params;
  const probUnit = normalizeUnitProbability(prediction.probability_display);
  const thr = normalizeUnitProbability(prediction.flag_threshold ?? 0.5);
  const probs = prediction.probabilities ?? {};
  const positiveEntry = Object.entries(probs).find(
    ([k]) => k.toLowerCase().includes("disease") && !k.toLowerCase().startsWith("no_")
  );
  const posScore = positiveEntry ? normalizeUnitProbability(positiveEntry[1]) : probUnit;

  return {
    assessment_id: assessmentId ?? null,
    specialty: "cardiology",
    modality: "clinical",
    model_name: "Cardiology Random Forest (Platt-Calibrated)",
    model_version: modelVersion || "1.0.0",
    model_limitations: [
      "Trained on a single historical tabular cohort (n=303); performance across diverse populations requires external validation.",
    ],
    primary_prediction: prediction.label,
    probability_display: probUnit,
    is_calibrated: true,
    score_type: "calibrated_probability",
    threshold: thr,
    low_confidence_flag: prediction.low_confidence_flag,
    findings: [
      {
        label_id: "heart_disease",
        display_name: "Coronary Artery / Heart Disease Risk",
        score: posScore,
        threshold: thr,
        above_threshold: posScore >= thr,
        is_calibrated: true,
        score_type: "calibrated_probability",
        category: "tabular_risk",
      },
    ],
    attributions: (explanation?.feature_contributions ?? []).slice(0, 10).map((fc) => ({
      feature: fc.feature,
      display_name: fc.feature,
      value: fc.value,
      direction:
        fc.direction === "positive"
          ? "positive"
          : fc.direction === "negative"
          ? "negative"
          : "neutral",
    })),
    clinical_context: inputSummary ?? {},
  };
}

export function buildCardiologyEcgRagRequest(
  result: EcgPredictionData
): ClinicalExplanationRequest {
  const ranked = result.ranked_findings ?? [];
  const flaggedAbnormal = ranked.filter((f) => f.flagged && f.label_id !== "NORM");
  const lead = flaggedAbnormal[0] ?? ranked[0];
  const primaryLabel =
    flaggedAbnormal.length > 0
      ? `ECG Flagged: ${flaggedAbnormal.slice(0, 3).map((f) => f.display_name).join(", ")}`
      : result.flagged_labels.includes("NORM")
      ? "Normal ECG Pattern"
      : lead
      ? `Below Threshold (${lead.display_name})`
      : "12-Lead ECG Screening";

  return {
    assessment_id: result.assessment_id ?? null,
    specialty: "cardiology",
    modality: "ecg",
    model_name: "Cardiology 12-Lead ECG ResNet1D18",
    model_version: result.model_version,
    model_limitations: [
      "Research-only 12-lead ECG model; waveform digitization from images/PDFs is not supported.",
      "Performance on modern hospital ECG hardware may differ from research evaluation data.",
    ],
    primary_prediction: primaryLabel,
    probability_display: lead ? normalizeUnitProbability(lead.score) : 0,
    is_calibrated: true,
    score_type: "calibrated_probability",
    threshold: lead ? normalizeUnitProbability(lead.threshold) : null,
    low_confidence_flag: result.flagged_labels.length === 0,
    findings: ranked.slice(0, 14).map((f) => ({
      label_id: f.label_id,
      display_name: f.display_name,
      score: normalizeUnitProbability(f.score),
      threshold: normalizeUnitProbability(f.threshold),
      above_threshold: f.flagged,
      is_calibrated: true,
      score_type: "calibrated_probability",
      category: f.category,
    })),
    visual_explanations: result.explanation
      ? [
          {
            method: "integrated_gradients",
            target_label: result.explanation.label_id,
            status: "ok",
            note: "Per-lead temporal sensitivity share across 12 digital leads.",
          },
        ]
      : [],
    clinical_context: {
      source_format: result.source_format,
      sampling_rate_hz_input: result.sampling_rate_hz_input,
      sampling_rate_hz_model: result.sampling_rate_hz_model,
      duration_s: result.duration_s,
      flagged_labels: result.flagged_labels,
      quality_warnings: result.quality_warnings,
    },
  };
}

export function buildPulmonologyRagRequest(
  data: PulmonologyPredictionData
): ClinicalExplanationRequest {
  const ranked = data.ranked_scores?.length ? data.ranked_scores : data.scores;
  const top = data.summary?.top_finding ?? ranked[0];
  const visualExplanations = [];
  if (data.image_explanation) {
    const targetName = top?.display_name ?? data.image_explanation.label_id;
    visualExplanations.push({
      method: "grad_cam",
      target_label: targetName,
      status: data.image_explanation.grad_cam ? ("ok" as const) : ("unavailable" as const),
    });
    visualExplanations.push({
      method: "lime",
      target_label: targetName,
      status:
        data.image_explanation.lime_status === "unreliable"
          ? ("unreliable" as const)
          : data.image_explanation.lime
          ? ("ok" as const)
          : ("unavailable" as const),
      fit_r2: data.image_explanation.lime_fit_r2 ?? null,
      note: data.image_explanation.lime_message ?? null,
    });
  }

  return {
    assessment_id: data.assessment_id ?? null,
    specialty: "pulmonology",
    modality: "chest_xray",
    model_name: `Pulmonology ${data.backbone}`,
    model_version: data.model_version,
    model_limitations: [
      "Frontal chest X-ray screening cannot definitively diagnose pneumonia, malignancy, COPD, or interstitial disease without clinical correlation.",
    ],
    primary_prediction: top ? top.display_name : "Chest X-ray Analysis",
    probability_display: top ? normalizeUnitProbability(top.calibrated_score) : 0,
    is_calibrated: true,
    score_type: "calibrated_probability",
    threshold: top ? normalizeUnitProbability(top.frozen_threshold) : null,
    low_confidence_flag: top ? !top.above_frozen_threshold : true,
    findings: ranked.slice(0, 14).map((s) => ({
      label_id: s.label_id,
      display_name: s.display_name,
      score: normalizeUnitProbability(s.calibrated_score),
      threshold: normalizeUnitProbability(s.frozen_threshold),
      above_threshold: s.above_frozen_threshold,
      is_calibrated: true,
      score_type: "calibrated_probability",
      category: "chest_xray_finding",
    })),
    visual_explanations: visualExplanations,
    clinical_context: {
      modality: "chest_xray",
    },
  };
}

export function buildOsteologyRagRequest(
  data: OsteologyPredictionData
): ClinicalExplanationRequest {
  const primary = data.results[0];
  const visualExplanations = [];
  if (primary?.explanation) {
    visualExplanations.push({
      method: "grad_cam",
      target_label: primary.explanation.target_label,
      status: primary.explanation.grad_cam ? ("ok" as const) : ("unavailable" as const),
    });
    visualExplanations.push({
      method: "lime",
      target_label: primary.explanation.target_label,
      status:
        primary.explanation.lime?.status === "ok"
          ? ("ok" as const)
          : primary.explanation.lime?.status === "unreliable"
          ? ("unreliable" as const)
          : ("unavailable" as const),
      fit_r2: primary.explanation.lime?.local_r2 ?? null,
      note: primary.explanation.lime?.message ?? null,
    });
  }

  return {
    assessment_id: data.assessment_id ?? null,
    specialty: "osteology",
    modality: "bone_xray",
    model_name: `Osteology ${data.backbone} Suite`,
    model_version: data.model_version,
    model_limitations: [
      "Osteology outputs are uncalibrated experimental model scores; bone tumor screening shows lower external generalization.",
    ],
    primary_prediction: primary ? primary.predicted_label : "Limb Radiograph Analysis",
    probability_display: primary ? normalizeUnitProbability(primary.target_score) : 0,
    is_calibrated: false,
    score_type: "uncalibrated_score",
    threshold: primary ? normalizeUnitProbability(primary.threshold) : null,
    low_confidence_flag: primary ? !primary.above_threshold : true,
    findings: data.results.map((r) => ({
      label_id: r.task_id,
      display_name: `${r.display_name} (${r.predicted_label})`,
      score: normalizeUnitProbability(r.target_score),
      threshold: normalizeUnitProbability(r.threshold),
      above_threshold: r.above_threshold,
      is_calibrated: false,
      score_type: "uncalibrated_score",
      category: r.task_id,
    })),
    visual_explanations: visualExplanations,
    clinical_context: {
      task: data.requested_task,
      quality_warnings: data.image_quality?.warnings ?? [],
    },
  };
}

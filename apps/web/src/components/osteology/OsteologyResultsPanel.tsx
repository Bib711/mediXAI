import { motion } from "framer-motion";
import {
  AlertTriangle,
  Bone,
  CheckCircle2,
  Clock,
  Cpu,
  Info,
  Sparkles,
} from "lucide-react";
import { OsteologyReviewCard } from "./OsteologyReviewCard";
import { ClinicalExplanationPanel } from "../explanation/ClinicalExplanationPanel";
import { buildOsteologyRagRequest } from "../explanation/requestBuilders";
import type {
  OsteologyFeedbackData,
  OsteologyFeedbackRequest,
  OsteologyPredictionData,
  OsteologyTaskResult,
  ReviewerSession,
} from "../../api/types";

interface OsteologyResultsPanelProps {
  result: {
    data: OsteologyPredictionData;
    processingTime?: number | null;
  } | null;
  modelVersion?: string | null;
  modelType?: string | null;
  reviewerSession?: ReviewerSession | null;
  recordedReview?: OsteologyFeedbackData | null;
  onSubmitReview?: (payload: OsteologyFeedbackRequest) => Promise<OsteologyFeedbackData>;
  onSignInDemoReviewer?: () => Promise<void> | void;
}

function pct(score: number): string {
  return `${Math.max(0, Math.min(100, score * 100)).toFixed(1)}%`;
}

function TaskResultCard({ task }: { task: OsteologyTaskResult }) {
  const isFlagged = task.above_threshold;
  const lime = task.explanation?.lime ?? null;

  return (
    <div className="rounded-xl border border-border bg-background overflow-hidden">
      {/* Task header */}
      <div className="px-4 py-3 border-b border-border bg-card flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <Bone size={14} className="text-amber-500" />
          <span className="text-xs font-semibold text-foreground">{task.display_name}</span>
        </div>
        <span className="rounded border border-border bg-background px-2 py-0.5 text-[10px] font-mono text-muted-foreground">
          {task.image_size}×{task.image_size}
        </span>
      </div>

      <div className="p-4 space-y-4">
        {/* Prediction headline */}
        <div
          className={`rounded-lg border p-3.5 flex flex-wrap items-center justify-between gap-3 ${
            isFlagged
              ? "border-amber-500/40 bg-amber-500/[0.08]"
              : "border-emerald-500/30 bg-emerald-500/[0.06]"
          }`}
        >
          <div className="space-y-0.5">
            <span className="text-[10px] font-mono uppercase tracking-wider text-muted-foreground">
              Predicted Output
            </span>
            <p className="font-display text-base font-semibold text-foreground">
              {task.predicted_label}
            </p>
            <p className="text-[11px] text-muted-foreground">{task.validation_summary}</p>
          </div>
          <div className="text-right">
            <span className="text-[10px] font-mono uppercase tracking-wider text-muted-foreground block">
              {task.task_id === "knee_oa" ? "Top Probability" : `${task.short_label} Score`}
            </span>
            <span className="font-display text-2xl font-semibold text-foreground tabular-nums">
              {pct(task.target_score)}
            </span>
            <span
              className={`block mt-0.5 text-[10px] font-mono font-semibold uppercase ${
                isFlagged
                  ? "text-amber-600 dark:text-amber-300"
                  : "text-emerald-600 dark:text-emerald-400"
              }`}
            >
              {isFlagged
                ? `Above ${pct(task.threshold)} cutoff`
                : `Below ${pct(task.threshold)} cutoff`}
            </span>
          </div>
        </div>

        {/* Class probability breakdown */}
        <div className="space-y-2">
          <div className="flex items-center justify-between text-[10px] font-mono uppercase tracking-wider text-muted-foreground">
            <span>Class Probability Breakdown</span>
            <span>Uncalibrated</span>
          </div>
          <div className="space-y-2">
            {task.scores.map((s) => (
              <div key={`${task.task_id}-${s.class_index}`} className="space-y-1">
                <div className="flex items-center justify-between text-xs">
                  <span
                    className={
                      s.is_predicted ? "font-semibold text-foreground" : "text-muted-foreground"
                    }
                  >
                    {s.label}
                  </span>
                  <span className="font-mono tabular-nums text-foreground">{pct(s.score)}</span>
                </div>
                <div className="h-1.5 w-full rounded-full bg-muted overflow-hidden">
                  <div
                    className={`h-full rounded-full transition-all ${
                      s.is_predicted ? "bg-amber-500" : "bg-zinc-500/45"
                    }`}
                    style={{ width: `${Math.max(1, Math.min(100, s.score * 100))}%` }}
                  />
                </div>
              </div>
            ))}
          </div>
        </div>

        {/* Grad-CAM & LIME Visual Explanations */}
        {task.explanation && (
          <div className="space-y-2.5 pt-2 border-t border-border">
            <div className="flex items-center justify-between gap-2">
              <span className="text-[10px] font-mono uppercase tracking-wider text-muted-foreground">
                Explainability · Target: {task.explanation.target_label}
              </span>
              <span className="text-[10px] font-mono text-muted-foreground">
                ResNet-18 layer4
              </span>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
              {/* Grad-CAM */}
              <div className="rounded-lg border border-border bg-card p-2.5 space-y-2">
                <div className="flex items-center justify-between">
                  <span className="text-[11px] font-semibold text-foreground">Grad-CAM</span>
                  <span className="text-[9px] font-mono text-muted-foreground">inferno</span>
                </div>
                {task.explanation.grad_cam ? (
                  <img
                    src={task.explanation.grad_cam}
                    alt={`${task.short_label} Grad-CAM heatmap`}
                    className="w-full aspect-square rounded border border-border object-contain bg-black"
                  />
                ) : (
                  <div className="w-full aspect-square rounded border border-border bg-background flex items-center justify-center text-[11px] text-muted-foreground p-3 text-center">
                    Grad-CAM unavailable
                  </div>
                )}
                <p className="text-[10px] text-muted-foreground">
                  Brighter regions had stronger positive activation for {task.explanation.target_label}.
                </p>
              </div>

              {/* LIME */}
              <div className="rounded-lg border border-border bg-card p-2.5 space-y-2">
                <div className="flex items-center justify-between">
                  <span className="text-[11px] font-semibold text-foreground">Superpixel LIME</span>
                  {lime?.local_r2 != null && (
                    <span
                      className={`text-[9px] font-mono px-1.5 py-0.5 rounded border ${
                        lime.status === "ok"
                          ? "border-emerald-500/35 bg-emerald-500/10 text-emerald-600 dark:text-emerald-400"
                          : "border-amber-500/35 bg-amber-500/10 text-amber-600 dark:text-amber-300"
                      }`}
                    >
                      R² {lime.local_r2.toFixed(2)}
                    </span>
                  )}
                </div>
                {lime?.overlay ? (
                  <img
                    src={lime.overlay}
                    alt={`${task.short_label} LIME superpixel overlay`}
                    className="w-full aspect-square rounded border border-border object-contain bg-black"
                  />
                ) : (
                  <div className="w-full aspect-square rounded border border-border bg-background flex items-center justify-center text-[11px] text-muted-foreground p-3 text-center">
                    {lime?.message ?? "LIME unavailable"}
                  </div>
                )}
                <p className="text-[10px] text-muted-foreground">
                  {lime?.message ?? "Green raises score; pink lowers score."}
                </p>
              </div>
            </div>
          </div>
        )}

        {task.task_note && (
          <p className="text-[10px] text-muted-foreground flex items-start gap-1.5">
            <Info size={12} className="shrink-0 mt-0.5" />
            <span>{task.task_note}</span>
          </p>
        )}
      </div>
    </div>
  );
}

export function OsteologyResultsPanel({
  result,
  modelVersion,
  modelType,
  reviewerSession,
  recordedReview,
  onSubmitReview,
  onSignInDemoReviewer,
}: OsteologyResultsPanelProps) {
  if (!result) {
    return (
      <div className="surface-card p-6 space-y-5">
        <div className="flex items-center justify-between border-b border-border pb-3.5">
          <div className="flex items-center gap-2 text-xs font-mono uppercase tracking-wider text-foreground">
            <Sparkles size={14} className="text-amber-500" />
            <span>Osteology Results</span>
          </div>
          <span className="rounded border border-border bg-background px-2 py-0.5 text-[10px] font-mono text-muted-foreground">
            Awaiting X-ray
          </span>
        </div>

        <div className="space-y-2">
          <h3 className="font-display text-base font-semibold text-foreground">
            Ready for limb & joint X-ray analysis
          </h3>
          <p className="text-xs leading-relaxed text-muted-foreground">
            Select a task (Fracture, Knee OA, Bone Tumor, or All 3) and upload a JPEG or PNG
            radiograph to generate ResNet-18 risk scores with Grad-CAM and superpixel LIME
            attributions.
          </p>
        </div>

        <div className="rounded-lg border border-border bg-background p-4 space-y-2.5 text-xs">
          <div className="flex items-start justify-between gap-4">
            <span className="text-muted-foreground shrink-0">Model Pipeline</span>
            <span className="font-mono text-foreground text-right break-all">
              {modelType ?? "PyTorch ResNet-18 Suite"}{" "}
              {modelVersion ? `· ${modelVersion}` : ""}
            </span>
          </div>
          <div className="flex items-center justify-between">
            <span className="text-muted-foreground">Execution Device</span>
            <span className="font-mono text-foreground">CPU (Local Default)</span>
          </div>
          <div className="flex items-center justify-between">
            <span className="text-muted-foreground">Explainability</span>
            <span className="font-mono text-foreground">Grad-CAM + LIME</span>
          </div>
        </div>
      </div>
    );
  }

  const { data, processingTime } = result;

  return (
    <motion.div
      initial={{ opacity: 0, y: 8 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.25 }}
      className="surface-card overflow-hidden"
    >
      {/* Header strip */}
      <div className="px-5 py-3 border-b border-border bg-card flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <CheckCircle2 size={15} className="text-accent-500" />
          <span className="text-xs font-mono font-semibold uppercase tracking-wider text-foreground">
            Osteology X-Ray Analysis
          </span>
        </div>
        <div className="flex items-center gap-2 text-[11px] text-muted-foreground font-mono">
          <span className="inline-flex items-center gap-1 rounded border border-border bg-background px-2 py-0.5 text-[10px]">
            <Cpu size={10} /> {data.backbone} · {data.device.toUpperCase()}
          </span>
          {processingTime != null && (
            <span className="inline-flex items-center gap-1 tabular-nums">
              <Clock size={12} />
              {processingTime.toFixed(0)}ms
            </span>
          )}
        </div>
      </div>

      <div className="p-5 space-y-4">
        {data.image_quality && (
          <div
            className={`rounded-lg border px-3 py-2.5 text-[11px] flex flex-wrap items-center justify-between gap-2 ${
              data.image_quality.status === "warning"
                ? "border-amber-500/35 bg-amber-500/[0.06] text-amber-700 dark:text-amber-300"
                : "border-border bg-background text-muted-foreground"
            }`}
          >
            <span className="font-mono">
              Image Quality: {data.image_quality.width}×{data.image_quality.height}px · Contrast σ{" "}
              {data.image_quality.contrast_std} · Sharpness{" "}
              {data.image_quality.sharpness_laplacian}
            </span>
            <span className="font-mono uppercase font-semibold text-[10px]">
              {data.image_quality.status === "warning" ? "Check Warnings" : "OK"}
            </span>
            {data.image_quality.warnings.length > 0 && (
              <ul className="w-full list-disc list-inside text-[11px] space-y-0.5 mt-1">
                {data.image_quality.warnings.map((w, idx) => (
                  <li key={idx}>{w}</li>
                ))}
              </ul>
            )}
          </div>
        )}

        {data.results.map((taskRes) => (
          <TaskResultCard key={taskRes.task_id} task={taskRes} />
        ))}

        <ClinicalExplanationPanel
          request={buildOsteologyRagRequest(data)}
          resetKey={
            data.review_id ??
            `${data.artifact_hash}-${data.requested_task}-${data.results[0]?.target_score?.toFixed(4) ?? "0"}`
          }
        />

        <OsteologyReviewCard
          reviewId={data.review_id}
          primaryTask={data.results[0] ?? null}
          reviewerSession={reviewerSession}
          recordedReview={recordedReview}
          onSubmitReview={onSubmitReview}
          onSignInDemoReviewer={onSignInDemoReviewer}
        />

        {/* Disclaimers */}
        <div className="rounded-lg border border-amber-500/25 bg-amber-500/[0.05] p-3 space-y-1">
          <div className="flex items-center gap-1.5 text-[10px] font-mono uppercase tracking-wider text-amber-600 dark:text-amber-300">
            <AlertTriangle size={12} /> Clinical Disclaimer
          </div>
          {data.disclaimers.map((text, idx) => (
            <p key={idx} className="text-[11px] text-muted-foreground leading-relaxed">
              {text}
            </p>
          ))}
        </div>
      </div>
    </motion.div>
  );
}

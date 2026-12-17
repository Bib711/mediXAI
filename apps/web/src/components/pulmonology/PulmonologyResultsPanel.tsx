import { useState } from "react";
import { motion } from "framer-motion";
import {
  ArrowUpDown,
  CheckCircle2,
  Clock,
  Cpu,
  Sparkles,
} from "lucide-react";
import { PulmonologyReviewCard } from "./PulmonologyReviewCard";
import { normalizeUnitProbability } from "../../lib/utils";
import type {
  PulmonologyFeedbackData,
  PulmonologyFeedbackRequest,
  PulmonologyPredictionData,
  PulmonologyScoreItem,
  ReviewerSession,
} from "../../api/types";

interface PulmonologyResultsPanelProps {
  result: {
    data: PulmonologyPredictionData;
    processingTime?: number | null;
  } | null;
  modelVersion?: string | null;
  modelType?: string | null;
  labelCount?: number;
  reviewerSession?: ReviewerSession | null;
  onSignOutReviewer?: () => void;
  onSignInDemoReviewer?: () => Promise<void> | void;
  onSubmitReview?: (payload: PulmonologyFeedbackRequest) => Promise<PulmonologyFeedbackData>;
  recordedReview?: PulmonologyFeedbackData | null;
  onReviewRecorded?: (saved: PulmonologyFeedbackData) => void;
}

const PRESERVE_ACRONYMS = new Set(["COPD", "ILD", "TB"]);

export function formatFindingName(displayName: string): string {
  const tokens = displayName.trim().split(/\s+/);
  if (tokens.length === 0) return displayName;
  return tokens
    .map((tok, idx) => {
      const bare = tok.replace(/[()]/g, "");
      if (PRESERVE_ACRONYMS.has(bare.toUpperCase())) return tok;
      if (idx === 0) {
        return tok.charAt(0).toUpperCase() + tok.slice(1).toLowerCase();
      }
      return tok.toLowerCase();
    })
    .join(" ");
}

function formatPctOne(score: number): string {
  return `${(normalizeUnitProbability(score) * 100).toFixed(1)}%`;
}

function formatCutoff(cutoff: number): string {
  if (Math.abs(cutoff * 100 - Math.round(cutoff * 100)) > 1e-4) {
    return cutoff.toFixed(4);
  }
  return cutoff.toFixed(2);
}

function formatVersionLabel(version: string): string {
  return /^\d/.test(version) ? `v${version}` : version;
}

export function PulmonologyResultsPanel({
  result,
  modelVersion,
  modelType,
  labelCount = 14,
  reviewerSession,
  onSignOutReviewer,
  onSignInDemoReviewer,
  onSubmitReview,
  recordedReview,
  onReviewRecorded,
}: PulmonologyResultsPanelProps) {
  const [sortByConfigOrder, setSortByConfigOrder] = useState(false);
  const [brokenOverlays, setBrokenOverlays] = useState<Record<string, boolean>>({});

  if (!result) {
    return (
      <div className="surface-card p-6 space-y-5">
        <div className="flex items-center justify-between border-b border-border pb-3.5">
          <div className="flex items-center gap-2 text-xs font-mono uppercase tracking-wider text-foreground">
            <Sparkles size={14} className="text-blue-500" />
            <span>Pulmonology Results</span>
          </div>
          <span className="rounded border border-border bg-background px-2 py-0.5 text-[10px] font-mono text-muted-foreground">
            Awaiting CXR
          </span>
        </div>

        <div className="space-y-2">
          <h3 className="font-display text-base font-semibold text-foreground">
            Ready for chest X-ray analysis
          </h3>
          <p className="text-xs leading-relaxed text-muted-foreground">
            Upload a JPEG or PNG chest X-ray on the left to compute and rank all {labelCount}{" "}
            calibrated model scores from highest to lowest using DenseNet121.
          </p>
        </div>

        <div className="rounded-lg border border-border bg-background p-4 space-y-2.5 text-xs">
          <div className="flex items-start justify-between gap-4">
            <span className="text-muted-foreground shrink-0">Model Pipeline</span>
            <span className="font-mono text-foreground text-right break-all">
              {modelType ?? "DenseNet121"} {modelVersion ? formatVersionLabel(modelVersion) : ""}
            </span>
          </div>
          <div className="flex items-center justify-between">
            <span className="text-muted-foreground">Execution Device</span>
            <span className="font-mono text-foreground">CPU (Local Default)</span>
          </div>
          <div className="flex items-center justify-between">
            <span className="text-muted-foreground">Patient Record Storage</span>
            <span className="font-mono text-foreground">Disabled (Ephemeral)</span>
          </div>
        </div>
      </div>
    );
  }

  const { data, processingTime } = result;
  const rankedScores: PulmonologyScoreItem[] =
    data.ranked_scores && data.ranked_scores.length === data.scores.length
      ? data.ranked_scores
      : [...data.scores].sort(
          (a, b) => b.calibrated_score - a.calibrated_score || a.label_id.localeCompare(b.label_id)
        );

  const topFinding = data.summary?.top_finding ?? rankedScores[0] ?? null;
  const explanation = data.image_explanation;
  const topMetThreshold = Boolean(topFinding && topFinding.above_frozen_threshold);
  const clearedFindings: PulmonologyScoreItem[] =
    data.summary?.cleared_findings ?? rankedScores.filter((s) => s.above_frozen_threshold);
  const otherCleared: PulmonologyScoreItem[] =
    data.summary?.other_cleared_findings ??
    rankedScores.slice(1).filter((s) => s.above_frozen_threshold);
  const extraCutoffFindings = topMetThreshold ? otherCleared : clearedFindings;

  const displayedScores = sortByConfigOrder ? data.scores : rankedScores;

  return (
    <motion.div
      initial={{ opacity: 0, y: 8 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.25 }}
      className="surface-card overflow-hidden"
    >
      {/* Header strip */}
      <div className="px-5 py-3 border-b border-border bg-card flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-2">
          <CheckCircle2 size={15} className="text-accent-500" />
          <span className="text-xs font-mono font-semibold uppercase tracking-wider text-foreground">
            Chest X-Ray Analysis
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

      <div className="p-5 space-y-5">
        {/* Prominent Highest Score Headline Card */}
        {topFinding && (
          <div
            data-testid="pulmonology-top-card"
            className={
              topMetThreshold
                ? "rounded-xl border border-blue-500/40 bg-blue-500/[0.08] p-4 space-y-2"
                : "rounded-xl border border-border bg-background p-4 space-y-2"
            }
          >
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span
                data-testid="pulmonology-top-label"
                className={
                  topMetThreshold
                    ? "inline-flex items-center gap-1.5 text-[11px] font-mono font-semibold uppercase tracking-wider text-blue-600 dark:text-blue-400"
                    : "inline-flex items-center gap-1.5 text-[11px] font-mono font-semibold uppercase tracking-wider text-muted-foreground"
                }
              >
                {topMetThreshold && <CheckCircle2 size={13} />}
                Highest predicted score
              </span>
              <div className="flex items-center gap-1.5">
                {topMetThreshold ? (
                  <span
                    data-testid="pulmonology-top-cutoff-badge"
                    className="rounded border border-blue-500/40 bg-blue-500/15 px-2 py-0.5 text-[10px] font-mono font-semibold uppercase text-blue-700 dark:text-blue-300"
                  >
                    Above cutoff
                  </span>
                ) : (
                  <span
                    data-testid="pulmonology-top-cutoff-badge"
                    className="rounded border border-border bg-muted px-2 py-0.5 text-[10px] font-mono uppercase text-muted-foreground"
                  >
                    Below cutoff
                  </span>
                )}
              </div>
            </div>

            <p
              data-testid="pulmonology-top-headline"
              className="font-display text-2xl font-semibold tracking-tight text-foreground tabular-nums"
            >
              {formatFindingName(topFinding.display_name)} ·{" "}
              {formatPctOne(topFinding.calibrated_score)}
            </p>
            <p className="text-[11px] font-mono text-muted-foreground tabular-nums">
              {topMetThreshold
                ? `Calibrated score ${topFinding.calibrated_score.toFixed(4)} crossed cutoff ${formatCutoff(topFinding.frozen_threshold)} (${formatPctOne(topFinding.frozen_threshold)})`
                : `Calibrated score ${topFinding.calibrated_score.toFixed(4)} below cutoff ${formatCutoff(topFinding.frozen_threshold)} (${formatPctOne(topFinding.frozen_threshold)})${clearedFindings.length === 0 ? " · No finding above cutoff" : ""}`}
            </p>
          </div>
        )}

        {topFinding && explanation && explanation.label_id === topFinding.label_id && (
          <section
            data-testid="pulmonology-image-explanation"
            className="rounded-xl border border-border p-4 space-y-3"
          >
            <h3 className="font-semibold">
              Image explanation for {formatFindingName(topFinding.display_name)}
            </h3>
            <div className="grid gap-4 sm:grid-cols-2">
              {(() => {
                const gcKey = `${data.artifact_hash}-${explanation.label_id}-grad_cam-${explanation.grad_cam ? explanation.grad_cam.slice(0, 16) : "none"}`;
                const showGradCam = Boolean(explanation.grad_cam) && !brokenOverlays[gcKey];
                const limeKey = `${data.artifact_hash}-${explanation.label_id}-lime-${explanation.lime ? explanation.lime.slice(0, 16) : "none"}`;
                const showLime =
                  Boolean(explanation.lime) &&
                  explanation.lime_status !== "unreliable" &&
                  !brokenOverlays[limeKey];
                const isLimeUnreliable = explanation.lime_status === "unreliable";

                return (
                  <>
                    <figure className="space-y-2">
                      <figcaption className="text-sm font-medium">Grad-CAM</figcaption>
                      {showGradCam ? (
                        <img
                          className="block w-full rounded-md"
                          src={`data:image/png;base64,${explanation.grad_cam}`}
                          alt={`Grad-CAM overlay for ${formatFindingName(topFinding.display_name)}`}
                          onError={() =>
                            setBrokenOverlays((prev) => ({ ...prev, [gcKey]: true }))
                          }
                        />
                      ) : (
                        <p className="text-xs text-muted-foreground">
                          Grad-CAM unavailable for this image.
                        </p>
                      )}
                      {showGradCam && (
                        <p className="text-xs text-muted-foreground">
                          Regions contributing to the finding’s model score.
                        </p>
                      )}
                    </figure>

                    <figure className="space-y-2">
                      <figcaption className="text-sm font-medium">LIME</figcaption>
                      {showLime ? (
                        <>
                          <img
                            className="block w-full rounded-md"
                            src={`data:image/png;base64,${explanation.lime}`}
                            alt={`LIME overlay for ${formatFindingName(topFinding.display_name)}`}
                            onError={() =>
                              setBrokenOverlays((prev) => ({ ...prev, [limeKey]: true }))
                            }
                          />
                          <div
                            data-testid="lime-legend"
                            className="flex flex-wrap items-center gap-x-3 gap-y-1 text-[11px] text-muted-foreground"
                          >
                            <span className="inline-flex items-center gap-1.5">
                              <span
                                aria-hidden="true"
                                className="inline-block h-2.5 w-2.5 rounded-sm border border-[#4ade80] bg-[#16a34a]/40"
                              />
                              <span>Raises score when visible</span>
                            </span>
                            <span className="inline-flex items-center gap-1.5">
                              <span
                                aria-hidden="true"
                                className="inline-block h-2.5 w-2.5 rounded-sm border border-[#fb7185] bg-[#e11d48]/40"
                              />
                              <span>Lowers score when visible</span>
                            </span>
                            <span className="inline-flex items-center gap-1.5">
                              <span
                                aria-hidden="true"
                                className="inline-block h-2.5 w-2.5 rounded-sm border border-zinc-500 bg-zinc-400/20"
                              />
                              <span>Unselected: grayscale</span>
                            </span>
                          </div>
                          <p className="text-xs text-muted-foreground">
                            Outlined superpixel regions show local model influence (relative to a
                            blurred baseline) for this score.
                          </p>
                        </>
                      ) : isLimeUnreliable ? (
                        <div
                          data-testid="lime-unreliable-notice"
                          className="rounded-lg border border-amber-500/35 bg-amber-500/10 p-3 text-xs text-amber-800 dark:text-amber-300"
                        >
                          {explanation.lime_message ??
                            "LIME explanation unreliable for this image"}
                        </div>
                      ) : (
                        <p className="text-xs text-muted-foreground">
                          LIME unavailable for this image.
                        </p>
                      )}
                      {typeof explanation.lime_fit_r2 === "number" && (
                        <p
                          data-testid="lime-surrogate-fit"
                          className="text-[10px] font-mono text-muted-foreground tabular-nums"
                        >
                          Held-out surrogate fit: R²={explanation.lime_fit_r2.toFixed(3)}
                          {typeof explanation.lime_score_range === "number"
                            ? ` · Δscore ${(explanation.lime_score_range * 100).toFixed(1)}%`
                            : ""}
                        </p>
                      )}
                    </figure>
                  </>
                );
              })()}
            </div>
          </section>
        )}

        {topFinding && (
          <PulmonologyReviewCard
            key={data.review_id ?? `${data.artifact_hash}-${topFinding.label_id}`}
            prediction={data}
            topFinding={topFinding}
            formatFindingName={formatFindingName}
            reviewerSession={reviewerSession}
            onSignOutReviewer={onSignOutReviewer}
            onSignInDemoReviewer={onSignInDemoReviewer}
            onSubmitReview={onSubmitReview}
            recordedReview={recordedReview}
            onReviewRecorded={onReviewRecorded}
          />
        )}

        {/* Separate List for Additional Findings Above Cutoff */}
        {extraCutoffFindings.length > 0 && (
          <div
            data-testid="pulmonology-other-cleared"
            className="rounded-lg border border-blue-500/25 bg-background p-3.5 space-y-2"
          >
            <p className="text-[11px] font-mono font-semibold uppercase tracking-wider text-foreground">
              {topMetThreshold
                ? `Other findings above cutoff (${extraCutoffFindings.length})`
                : `Findings above cutoff (${extraCutoffFindings.length})`}
            </p>
            <div className="flex flex-wrap gap-2">
              {extraCutoffFindings.map((item) => (
                <span
                  key={item.label_id}
                  data-testid={`pulmonology-cleared-${item.label_id}`}
                  className="inline-flex items-center gap-1.5 rounded-md border border-blue-500/35 bg-blue-500/10 px-2.5 py-1 text-xs font-medium text-foreground tabular-nums"
                >
                  <span>
                    {formatFindingName(item.display_name)} · {formatPctOne(item.calibrated_score)}
                  </span>
                  <span className="font-mono text-[10px] text-muted-foreground">
                    (cutoff {formatCutoff(item.frozen_threshold)})
                  </span>
                </span>
              ))}
            </div>
          </div>
        )}

        {/* All Calibrated Scores Details */}
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h3 className="text-xs font-mono font-semibold uppercase tracking-wider text-foreground flex items-center gap-1.5">
              <Sparkles size={13} className="text-blue-500" />
              All Calibrated Model Scores ({data.scores.length})
            </h3>
            <p className="text-[11px] text-muted-foreground mt-0.5">
              {sortByConfigOrder
                ? `Displayed in artifact config label order (1–${data.scores.length})`
                : `Ranked highest to lowest calibrated score (1–${data.scores.length})`}
            </p>
          </div>
          <button
            type="button"
            onClick={() => setSortByConfigOrder((prev) => !prev)}
            className="inline-flex items-center gap-1.5 rounded-md border border-border bg-background px-2.5 py-1 text-[11px] font-mono text-muted-foreground hover:text-foreground transition-colors"
          >
            <ArrowUpDown size={11} />
            {sortByConfigOrder ? "Rank High → Low" : "Config Order"}
          </button>
        </div>

        <div className="space-y-2.5" data-testid="pulmonology-scores-list">
          {displayedScores.map((item, rankIdx) => {
            const pct = normalizeUnitProbability(item.calibrated_score) * 100;
            return (
              <div
                key={item.label_id}
                data-testid={`pulmonology-score-${item.label_id}`}
                className="rounded-lg border border-border bg-background px-3.5 py-2.5 space-y-1.5"
              >
                <div className="flex items-center justify-between gap-2">
                  <div className="min-w-0">
                    <span className="font-mono text-[10px] text-muted-foreground mr-1.5">
                      #{rankIdx + 1}
                    </span>
                    <span className="text-xs font-semibold text-foreground">
                      {formatFindingName(item.display_name)}
                    </span>
                    <span className="ml-1.5 font-mono text-[10px] text-muted-foreground">
                      ({item.label_id})
                    </span>
                  </div>
                  <div className="flex items-center gap-2 shrink-0">
                    {item.above_frozen_threshold && (
                      <span className="rounded border border-blue-500/35 bg-blue-500/10 px-1.5 py-0.5 text-[9px] font-mono uppercase text-blue-600 dark:text-blue-400">
                        Above cutoff
                      </span>
                    )}
                    <span className="font-mono text-xs font-semibold text-foreground tabular-nums w-14 text-right">
                      {pct.toFixed(1)}%
                    </span>
                  </div>
                </div>

                <div className="h-1.5 w-full rounded-full bg-muted overflow-hidden">
                  <div
                    style={{ width: `${pct}%` }}
                    className={
                      item.above_frozen_threshold
                        ? "h-full rounded-full bg-blue-500 transition-all duration-500"
                        : "h-full rounded-full bg-zinc-400 dark:bg-zinc-500 transition-all duration-500"
                    }
                  />
                </div>

                <div className="flex flex-wrap items-center justify-between gap-2 text-[10px] font-mono text-muted-foreground tabular-nums">
                  <span>Score: {item.calibrated_score.toFixed(4)}</span>
                  <span>
                    Cutoff: {formatCutoff(item.frozen_threshold)} · T={item.temperature.toFixed(2)} · b=
                    {item.bias.toFixed(2)}
                  </span>
                </div>
              </div>
            );
          })}
        </div>

        {/* Technical Metadata Footer */}
        <div className="rounded-lg border border-border bg-background px-3.5 py-2.5 text-[11px] font-mono text-muted-foreground space-y-1">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span>Version: {formatVersionLabel(data.model_version)}</span>
            <span>
              Preprocess: {data.preprocessing.resolution}×{data.preprocessing.resolution} ·{" "}
              {data.preprocessing.normalization}
            </span>
          </div>
          <div className="truncate">SHA-256: {data.artifact_hash}</div>
        </div>
      </div>
    </motion.div>
  );
}

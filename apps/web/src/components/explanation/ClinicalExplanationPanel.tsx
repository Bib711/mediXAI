import { useEffect, useRef, useState } from "react";
import {
  AlertTriangle,
  BookOpen,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  ExternalLink,
  FileSearch,
  Loader2,
  RefreshCw,
  ShieldCheck,
} from "lucide-react";
import {
  generateAssessmentExplanation,
  generateClinicalExplanation,
} from "../../api/client";
import { cn, normalizeUnitProbability } from "../../lib/utils";
import type {
  ClinicalExplanationData,
  ClinicalExplanationRequest,
  RagSourceCitation,
} from "../../api/types";

interface ClinicalExplanationPanelProps {
  /** Direct structured request from an active workspace result (ephemeral or persisted). */
  request?: ClinicalExplanationRequest | null;
  /** Optional persisted assessment ID (used on /results/:assessmentId). */
  assessmentId?: string | null;
  /** Key identifying the current inference result so stale explanations reset on new runs. */
  resetKey: string;
  /** Auto-trigger generation when rendered (useful on persisted report pages for PDF print). */
  autoLoad?: boolean;
  /** Optional physician verification badge override (e.g., pending / verified). */
  reviewStatusLabel?: string | null;
  /** Callback invoked whenever explanation state updates (e.g. for print/export awareness). */
  onExplanationLoaded?: (data: ClinicalExplanationData | null) => void;
}

function formatModeLabel(mode: ClinicalExplanationData["generation_mode"]): string {
  switch (mode) {
    case "llm_grounded":
      return "Hybrid RAG · LLM Grounded";
    case "deterministic_kb":
      return "Hybrid RAG · Extractive KB Synthesis";
    case "abstained_insufficient_evidence":
      return "Evidence Insufficient · Abstained";
    default:
      return mode;
  }
}

function formatEvidenceBadge(status: "supported" | "limited_evidence" | "abstained") {
  if (status === "supported") {
    return {
      label: "Evidence Supported",
      className:
        "border-emerald-500/35 bg-emerald-500/10 text-emerald-700 dark:text-emerald-300",
    };
  }
  if (status === "limited_evidence") {
    return {
      label: "Limited Evidence",
      className: "border-amber-500/35 bg-amber-500/10 text-amber-700 dark:text-amber-300",
    };
  }
  return {
    label: "Abstained",
    className: "border-zinc-500/35 bg-muted text-muted-foreground",
  };
}

function ReferenceRow({ citation }: { citation: RagSourceCitation }) {
  const [expanded, setExpanded] = useState(false);

  return (
    <div className="rounded-lg border border-border bg-background overflow-hidden print:break-inside-avoid">
      <button
        type="button"
        onClick={() => setExpanded((v) => !v)}
        aria-expanded={expanded}
        className="w-full px-3.5 py-2.5 flex items-start justify-between gap-3 text-left hover:bg-muted/30 transition-colors"
      >
        <div className="min-w-0 space-y-0.5">
          <div className="flex flex-wrap items-center gap-2">
            <span className="inline-flex items-center rounded border border-border bg-muted px-1.5 py-0.5 text-[10px] font-mono font-semibold text-foreground">
              [{citation.citation_id}]
            </span>
            <span className="text-xs font-medium text-foreground">{citation.title}</span>
          </div>
          <p className="text-[11px] text-muted-foreground">
            {citation.source_org} · {citation.section} · {citation.publication_date} ·{" "}
            <span className="font-mono">{citation.license}</span>
          </p>
        </div>
        <span className="no-print shrink-0 text-muted-foreground mt-0.5">
          {expanded ? <ChevronUp size={14} /> : <ChevronDown size={14} />}
        </span>
      </button>

      {/* Collapsed on screen by default, always expanded when printing to PDF */}
      <div
        className={cn(
          "px-3.5 pb-3 pt-2 border-t border-border space-y-2 text-xs",
          expanded ? "block" : "hidden print:block"
        )}
      >
        <p className="text-muted-foreground leading-relaxed">{citation.snippet}</p>
        <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] font-mono text-muted-foreground">
          <div className="flex flex-wrap items-center gap-3">
            {citation.rerank_score != null && (
              <span>Rerank: {citation.rerank_score.toFixed(3)}</span>
            )}
            {citation.rrf_score != null && <span>RRF: {citation.rrf_score.toFixed(4)}</span>}
            {citation.pmcid && <span>{citation.pmcid}</span>}
          </div>
          <a
            href={citation.source_url}
            target="_blank"
            rel="noopener noreferrer"
            className="inline-flex items-center gap-1 text-foreground underline underline-offset-2 hover:opacity-80"
          >
            Source <ExternalLink size={11} />
          </a>
        </div>
      </div>
    </div>
  );
}

export function ClinicalExplanationPanel({
  request,
  assessmentId,
  resetKey,
  autoLoad = false,
  reviewStatusLabel,
  onExplanationLoaded,
}: ClinicalExplanationPanelProps) {
  const [data, setData] = useState<ClinicalExplanationData | null>(null);
  const [isLoading, setIsLoading] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [showRefs, setShowRefs] = useState(true);
  const lastResetRef = useRef<string>("");
  const autoTriggeredRef = useRef<string>("");

  useEffect(() => {
    if (lastResetRef.current !== resetKey) {
      lastResetRef.current = resetKey;
      setData(null);
      setErrorMsg(null);
      setIsLoading(false);
      onExplanationLoaded?.(null);
    }
  }, [resetKey, onExplanationLoaded]);

  const handleGenerate = async (forceRefresh = false) => {
    setErrorMsg(null);
    setIsLoading(true);
    try {
      if (assessmentId && !request) {
        const res = await generateAssessmentExplanation(assessmentId, forceRefresh);
        setData(res.data);
        onExplanationLoaded?.(res.data);
      } else if (request) {
        const res = await generateClinicalExplanation({ ...request, force_refresh: forceRefresh });
        setData(res.data);
        onExplanationLoaded?.(res.data);
      }
    } catch (err) {
      const msg =
        err instanceof Error
          ? err.message
          : "Unable to generate evidence-grounded explanation right now.";
      setErrorMsg(msg);
    } finally {
      setIsLoading(false);
    }
  };

  useEffect(() => {
    if (!autoLoad || !resetKey || autoTriggeredRef.current === resetKey) return;
    if (!request && !assessmentId) return;
    autoTriggeredRef.current = resetKey;
    void handleGenerate(false);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [autoLoad, resetKey, assessmentId]);

  if (!request && !assessmentId) {
    return null;
  }

  const verificationText =
    reviewStatusLabel ||
    (data?.physician_review_status === "pending_physician_review"
      ? "Pending Physician Review"
      : data?.physician_review_status ?? "Pending Physician Review");

  return (
    <section
      data-testid="clinical-explanation-panel"
      aria-label="AI Clinical Explanation Engine"
      className="surface-card overflow-hidden print:break-inside-avoid print:border-slate-300"
    >
      {/* Header */}
      <div className="px-5 py-3.5 border-b border-border bg-card flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2.5">
          <BookOpen size={15} className="text-foreground shrink-0" />
          <div>
            <h3 className="text-xs font-mono font-semibold uppercase tracking-wider text-foreground">
              AI Clinical Explanation Engine
            </h3>
            <p className="text-[11px] text-muted-foreground">
              Evidence-grounded synthesis via Hybrid RAG (BM25 + Semantic Search + RRF + Reranking)
            </p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2 no-print">
          <span className="inline-flex items-center gap-1 rounded border border-border bg-background px-2 py-0.5 text-[10px] font-mono uppercase text-muted-foreground">
            <ShieldCheck size={11} />
            {verificationText}
          </span>
          {data ? (
            <button
              type="button"
              disabled={isLoading}
              onClick={() => void handleGenerate(true)}
              className="btn-secondary text-[11px] py-1 px-2.5"
            >
              {isLoading ? (
                <Loader2 size={12} className="animate-spin" />
              ) : (
                <RefreshCw size={12} />
              )}
              Refresh
            </button>
          ) : (
            <button
              type="button"
              disabled={isLoading}
              onClick={() => void handleGenerate(false)}
              className="btn-primary text-xs py-1.5 px-3"
            >
              {isLoading ? (
                <>
                  <Loader2 size={13} className="animate-spin" />
                  Retrieving Evidence...
                </>
              ) : (
                <>
                  <FileSearch size={13} />
                  Generate Clinical Explanation
                </>
              )}
            </button>
          )}
        </div>
      </div>

      <div className="p-5 space-y-5">
        {errorMsg && (
          <div
            role="alert"
            className="rounded-lg border border-red-500/35 bg-red-500/10 px-3.5 py-2.5 text-xs text-red-700 dark:text-red-300 flex items-start gap-2"
          >
            <AlertTriangle size={14} className="shrink-0 mt-0.5" />
            <span>{errorMsg}</span>
          </div>
        )}

        {!data && !isLoading && !errorMsg && (
          <p className="text-xs text-muted-foreground leading-relaxed">
            Retrieve curated, authoritative medical references (NLM MedlinePlus Public Domain and
            CC-BY Europe PMC open-access literature) aligned with this model&apos;s flagged findings.
            De-identified structured scores only are processed; no patient identifiers are transmitted.
          </p>
        )}

        {isLoading && !data && (
          <div className="flex items-center gap-2.5 text-xs text-muted-foreground py-3">
            <Loader2 size={15} className="animate-spin" />
            <span>
              Running BM25 + semantic retrieval, Reciprocal Rank Fusion, reranking, and citation validation…
            </span>
          </div>
        )}

        {data && (
          <div className="space-y-5">
            {/* Status Strip */}
            <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] font-mono">
              <div className="flex flex-wrap items-center gap-2">
                <span
                  className={cn(
                    "inline-flex items-center gap-1 rounded border px-2 py-0.5 text-[10px] font-semibold uppercase",
                    data.abstained
                      ? "border-amber-500/40 bg-amber-500/10 text-amber-700 dark:text-amber-300"
                      : "border-emerald-500/35 bg-emerald-500/10 text-emerald-700 dark:text-emerald-300"
                  )}
                >
                  {data.abstained ? (
                    <AlertTriangle size={11} />
                  ) : (
                    <CheckCircle2 size={11} />
                  )}
                  {formatModeLabel(data.generation_mode)}
                </span>
                <span className="rounded border border-border bg-background px-2 py-0.5 text-[10px] text-muted-foreground">
                  {data.is_calibrated ? "Calibrated probability" : "Uncalibrated model score"}
                </span>
                {data.generation_mode === "llm_grounded" && data.llm_model && (
                  <span className="rounded border border-border bg-background px-2 py-0.5 text-[10px] text-muted-foreground">
                    {data.llm_provider === "groq" ? "GroqCloud" : data.llm_provider} · {data.llm_model}
                  </span>
                )}
                {data.cache_hit && (
                  <span className="rounded border border-border bg-muted px-2 py-0.5 text-[10px] text-muted-foreground">
                    Cached
                  </span>
                )}
              </div>
              <span className="text-[10px] text-muted-foreground tabular-nums">
                Citations: {data.citation_validation.valid_citations}/
                {data.citation_validation.total_citations_emitted} valid ·{" "}
                {data.retrieval_trace.latency_ms.toFixed(0)} ms
              </span>
            </div>

            {/* Clinical Summary */}
            <div className="space-y-1.5">
              <h4 className="text-[11px] font-mono font-semibold uppercase tracking-wider text-muted-foreground">
                Clinical Summary
              </h4>
              <p
                data-testid="rag-clinical-summary"
                className="text-xs sm:text-sm leading-relaxed text-foreground"
              >
                {data.clinical_summary}
              </p>
            </div>

            {/* Individual Model-Flagged Findings */}
            {data.finding_explanations.length > 0 && (
              <div className="space-y-2.5">
                <h4 className="text-[11px] font-mono font-semibold uppercase tracking-wider text-muted-foreground">
                  Finding-Level Evidence ({data.finding_explanations.length})
                </h4>
                <div className="space-y-2.5">
                  {data.finding_explanations.map((item) => {
                    const badge = formatEvidenceBadge(item.evidence_status);
                    const pct = normalizeUnitProbability(item.score) * 100;
                    return (
                      <div
                        key={item.label_id}
                        className="rounded-lg border border-border bg-background p-3.5 space-y-2 print:break-inside-avoid"
                      >
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <div className="flex flex-wrap items-center gap-2">
                            <span className="text-xs font-semibold text-foreground">
                              {item.display_name}
                            </span>
                            <span className="text-[11px] font-mono text-foreground tabular-nums">
                              {pct.toFixed(1)}%
                            </span>
                            <span className="rounded border border-border bg-muted px-1.5 py-0.5 text-[9px] font-mono text-muted-foreground">
                              {item.is_calibrated ? "Calibrated" : "Uncalibrated"}
                            </span>
                            {item.above_threshold && (
                              <span className="rounded border border-blue-500/35 bg-blue-500/10 px-1.5 py-0.5 text-[9px] font-mono uppercase text-blue-700 dark:text-blue-300">
                                Above Threshold
                              </span>
                            )}
                          </div>
                          <span
                            className={cn(
                              "rounded border px-2 py-0.5 text-[9px] font-mono font-semibold uppercase",
                              badge.className
                            )}
                          >
                            {badge.label}
                          </span>
                        </div>

                        <p className="text-xs leading-relaxed text-foreground">{item.summary}</p>
                        <p className="text-[11px] leading-relaxed text-muted-foreground">
                          <span className="font-semibold text-foreground/90">
                            Potential significance:
                          </span>{" "}
                          {item.clinical_significance}
                        </p>
                        {item.citation_ids.length > 0 && (
                          <div className="flex flex-wrap items-center gap-1.5 pt-0.5">
                            {item.citation_ids.map((cid) => (
                              <span
                                key={cid}
                                className="rounded border border-border bg-muted px-1.5 py-0.5 text-[10px] font-mono text-foreground"
                              >
                                [{cid}]
                              </span>
                            ))}
                          </div>
                        )}
                      </div>
                    );
                  })}
                </div>
              </div>
            )}

            {/* Explainability Interpretation & Overall Significance */}
            <div className="grid grid-cols-1 md:grid-cols-2 gap-3.5">
              <div className="rounded-lg border border-border bg-background p-3.5 space-y-1">
                <h4 className="text-[10px] font-mono font-semibold uppercase tracking-wider text-muted-foreground">
                  Explainability Evidence
                </h4>
                <p className="text-xs leading-relaxed text-muted-foreground">
                  {data.explainability_interpretation}
                </p>
              </div>
              <div className="rounded-lg border border-border bg-background p-3.5 space-y-1">
                <h4 className="text-[10px] font-mono font-semibold uppercase tracking-wider text-muted-foreground">
                  Clinical Interpretation Boundary
                </h4>
                <p className="text-xs leading-relaxed text-muted-foreground">
                  {data.overall_clinical_significance}
                </p>
              </div>
            </div>

            {/* Expandable Supporting Medical References */}
            {data.supporting_references.length > 0 && (
              <div className="space-y-2.5">
                <div className="flex items-center justify-between gap-2">
                  <h4 className="text-[11px] font-mono font-semibold uppercase tracking-wider text-muted-foreground">
                    Supporting Medical References ({data.supporting_references.length})
                  </h4>
                  <button
                    type="button"
                    onClick={() => setShowRefs((v) => !v)}
                    className="no-print text-[11px] font-mono text-muted-foreground hover:text-foreground inline-flex items-center gap-1"
                  >
                    {showRefs ? "Collapse" : "Expand"}
                    {showRefs ? <ChevronUp size={12} /> : <ChevronDown size={12} />}
                  </button>
                </div>
                <div className={cn("space-y-2", showRefs ? "block" : "hidden print:block")}>
                  {data.supporting_references.map((ref) => (
                    <ReferenceRow key={ref.citation_id} citation={ref} />
                  ))}
                </div>
              </div>
            )}

            {/* Uncertainty & Limitations */}
            {data.uncertainty_and_limitations.length > 0 && (
              <div className="rounded-lg border border-amber-500/30 bg-amber-500/[0.05] p-3.5 space-y-1.5 print:break-inside-avoid">
                <h4 className="text-[10px] font-mono font-semibold uppercase tracking-wider text-amber-700 dark:text-amber-300 flex items-center gap-1.5">
                  <AlertTriangle size={12} /> Uncertainty & Model Limitations
                </h4>
                <ul className="space-y-1 list-disc list-inside text-[11px] text-muted-foreground leading-relaxed">
                  {data.uncertainty_and_limitations.map((item, idx) => (
                    <li key={idx}>{item}</li>
                  ))}
                </ul>
              </div>
            )}

            {/* Physician Verification Status Footer */}
            <div className="pt-2 border-t border-border flex flex-wrap items-center justify-between gap-2 text-[11px] font-mono text-muted-foreground">
              <span>Status: {verificationText}</span>
              <span>
                Mode: {data.retrieval_trace.retrieval_mode} · KB v{data.kb_version}
                {data.token_usage?.total_tokens != null
                  ? ` · ${data.token_usage.total_tokens} tok`
                  : ""}
              </span>
            </div>
          </div>
        )}
      </div>
    </section>
  );
}

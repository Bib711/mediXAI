import { useMemo, useState } from "react";
import { Eye, EyeOff, ZoomIn, ZoomOut } from "lucide-react";
import { cn } from "../../lib/utils";
import type { EcgExplanationPayload } from "../../api/types";

interface EcgStripViewerProps {
  leadNames: string[];
  waveformMv: number[][];
  sampleRateHz: number;
  explanation?: EcgExplanationPayload | null;
}

type LeadFilter = "all" | "limb" | "precordial" | string;

const LIMB_LEADS = new Set(["I", "II", "III", "AVR", "AVL", "AVF"]);
const PRECORDIAL_LEADS = new Set(["V1", "V2", "V3", "V4", "V5", "V6"]);

export function EcgStripViewer({
  leadNames,
  waveformMv,
  sampleRateHz,
  explanation,
}: EcgStripViewerProps) {
  const [leadFilter, setLeadFilter] = useState<LeadFilter>("all");
  const [showOverlay, setShowOverlay] = useState(Boolean(explanation));
  const [windowSeconds, setWindowSeconds] = useState<10 | 5>(10);
  const [startSecond, setStartSecond] = useState(0);
  const [gainMmPerMv, setGainMmPerMv] = useState<5 | 10 | 20>(10);

  const totalSamples = waveformMv[0]?.length ?? 0;
  const totalDurationS = sampleRateHz > 0 ? totalSamples / sampleRateHz : 10;
  const maxStart = Math.max(0, totalDurationS - windowSeconds);
  const clampedStart = Math.min(startSecond, maxStart);

  const startIdx = Math.max(0, Math.floor(clampedStart * sampleRateHz));
  const endIdx = Math.min(totalSamples, Math.ceil((clampedStart + windowSeconds) * sampleRateHz));

  const visibleIndices = useMemo(() => {
    const indices: number[] = [];
    for (let i = 0; i < leadNames.length; i++) {
      const name = leadNames[i];
      if (leadFilter === "all") indices.push(i);
      else if (leadFilter === "limb" && LIMB_LEADS.has(name)) indices.push(i);
      else if (leadFilter === "precordial" && PRECORDIAL_LEADS.has(name)) indices.push(i);
      else if (leadFilter === name) indices.push(i);
    }
    return indices.length > 0 ? indices : leadNames.map((_, i) => i);
  }, [leadFilter, leadNames]);

  const rowHeight = leadFilter !== "all" && leadFilter !== "limb" && leadFilter !== "precordial" ? 130 : 72;
  const plotWidth = 960;
  const labelGutter = 56;
  const traceWidth = plotWidth - labelGutter;
  const svgHeight = visibleIndices.length * rowHeight;

  const pixelsPerMv = (gainMmPerMv / 10) * (rowHeight * 0.28);

  return (
    <div className="rounded-lg border border-border bg-card overflow-hidden">
      {/* Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-2 px-3.5 py-2.5 border-b border-border bg-muted/30">
        <div className="flex flex-wrap items-center gap-1.5">
          {[
            { id: "all", label: "All 12" },
            { id: "limb", label: "Limb" },
            { id: "precordial", label: "V1–V6" },
          ].map((opt) => (
            <button
              key={opt.id}
              type="button"
              onClick={() => setLeadFilter(opt.id)}
              className={cn(
                "rounded px-2 py-1 text-[11px] font-mono border transition-colors",
                leadFilter === opt.id
                  ? "bg-foreground text-background border-foreground"
                  : "border-border bg-background text-muted-foreground hover:text-foreground"
              )}
            >
              {opt.label}
            </button>
          ))}
          <select
            aria-label="Focus single lead"
            value={
              leadFilter === "all" || leadFilter === "limb" || leadFilter === "precordial"
                ? ""
                : leadFilter
            }
            onChange={(e) => setLeadFilter(e.target.value || "all")}
            className="rounded border border-border bg-background px-2 py-1 text-[11px] font-mono text-foreground"
          >
            <option value="">Single lead…</option>
            {leadNames.map((name) => (
              <option key={name} value={name}>
                Lead {name}
              </option>
            ))}
          </select>
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          <div className="inline-flex items-center rounded border border-border bg-background overflow-hidden">
            {([5, 10, 20] as const).map((g) => (
              <button
                key={g}
                type="button"
                onClick={() => setGainMmPerMv(g)}
                className={cn(
                  "px-2 py-1 text-[10px] font-mono transition-colors",
                  gainMmPerMv === g
                    ? "bg-muted text-foreground font-semibold"
                    : "text-muted-foreground hover:text-foreground"
                )}
              >
                {g} mm/mV
              </button>
            ))}
          </div>

          <button
            type="button"
            onClick={() => {
              if (windowSeconds === 10) {
                setWindowSeconds(5);
              } else {
                setWindowSeconds(10);
                setStartSecond(0);
              }
            }}
            className="inline-flex items-center gap-1 rounded border border-border bg-background px-2 py-1 text-[11px] font-mono text-foreground hover:bg-muted"
          >
            {windowSeconds === 10 ? <ZoomIn size={12} /> : <ZoomOut size={12} />}
            {windowSeconds === 10 ? "Zoom 5s" : "Full 10s"}
          </button>

          {explanation && (
            <button
              type="button"
              onClick={() => setShowOverlay((v) => !v)}
              className={cn(
                "inline-flex items-center gap-1 rounded border px-2 py-1 text-[11px] font-mono transition-colors",
                showOverlay
                  ? "border-amber-500/50 bg-amber-500/15 text-amber-700 dark:text-amber-300"
                  : "border-border bg-background text-muted-foreground hover:text-foreground"
              )}
            >
              {showOverlay ? <Eye size={12} /> : <EyeOff size={12} />}
              IG Overlay ({explanation.label_id})
            </button>
          )}
        </div>
      </div>

      {/* Horizontal Pan Slider when zoomed */}
      {windowSeconds < totalDurationS && (
        <div className="flex items-center gap-3 px-3.5 py-2 border-b border-border bg-background text-[11px] font-mono text-muted-foreground">
          <span>
            Window: {clampedStart.toFixed(1)}s – {(clampedStart + windowSeconds).toFixed(1)}s
          </span>
          <input
            type="range"
            min={0}
            max={maxStart}
            step={0.5}
            value={clampedStart}
            onChange={(e) => setStartSecond(Number(e.target.value))}
            className="flex-1 accent-foreground"
            aria-label="Pan ECG time window"
          />
        </div>
      )}

      {/* SVG Strip */}
      <div className="overflow-x-auto bg-white dark:bg-[#0b0b0c] p-2">
        <svg
          viewBox={`0 0 ${plotWidth} ${svgHeight}`}
          className="w-full min-w-[680px] h-auto block select-none"
          role="img"
          aria-label="12-lead ECG waveform strip"
        >
          {/* Major time grid (0.2s / 200ms) */}
          {Array.from({ length: Math.ceil(windowSeconds / 0.2) + 1 }).map((_, idx) => {
            const tSec = idx * 0.2;
            const x = labelGutter + (tSec / windowSeconds) * traceWidth;
            const isWholeSec = Math.abs(tSec - Math.round(tSec)) < 0.01;
            return (
              <line
                key={`vg-${idx}`}
                x1={x}
                y1={0}
                x2={x}
                y2={svgHeight}
                stroke={isWholeSec ? "rgba(239,68,68,0.22)" : "rgba(239,68,68,0.09)"}
                strokeWidth={isWholeSec ? 1 : 0.75}
              />
            );
          })}

          {visibleIndices.map((leadIdx, rowPos) => {
            const leadName = leadNames[leadIdx];
            const samples = waveformMv[leadIdx] ?? [];
            const slice = samples.slice(startIdx, endIdx);
            const yTop = rowPos * rowHeight;
            const yMid = yTop + rowHeight / 2;
            const count = Math.max(1, slice.length - 1);

            const pathD = slice
              .map((val, i) => {
                const x = labelGutter + (i / count) * traceWidth;
                const clampedMv = Math.max(-3.0, Math.min(3.0, val));
                const y = yMid - clampedMv * pixelsPerMv;
                return `${i === 0 ? "M" : "L"}${x.toFixed(1)},${y.toFixed(1)}`;
              })
              .join(" ");

            const igRow = explanation?.lead_time_attribution?.[leadIdx];
            const bins = explanation?.bins ?? 0;

            return (
              <g key={leadName}>
                {/* Baseline separator */}
                <line
                  x1={0}
                  y1={yTop + rowHeight}
                  x2={plotWidth}
                  y2={yTop + rowHeight}
                  stroke="rgba(148,163,184,0.22)"
                  strokeWidth={0.75}
                />
                <line
                  x1={labelGutter}
                  y1={yMid}
                  x2={plotWidth}
                  y2={yMid}
                  stroke="rgba(239,68,68,0.12)"
                  strokeWidth={0.75}
                  strokeDasharray="3 3"
                />

                {/* Integrated Gradients attribution shading */}
                {showOverlay && igRow && bins > 0 && (
                  <g>
                    {igRow.map((val, binIdx) => {
                      if (val < 0.12) return null;
                      const binStartS = (binIdx / bins) * totalDurationS;
                      const binEndS = ((binIdx + 1) / bins) * totalDurationS;
                      if (binEndS <= clampedStart || binStartS >= clampedStart + windowSeconds) {
                        return null;
                      }
                      const visStart = Math.max(binStartS, clampedStart);
                      const visEnd = Math.min(binEndS, clampedStart + windowSeconds);
                      const x = labelGutter + ((visStart - clampedStart) / windowSeconds) * traceWidth;
                      const w = Math.max(
                        1,
                        ((visEnd - visStart) / windowSeconds) * traceWidth
                      );
                      const opacity = Math.min(0.45, Math.max(0.06, val * 0.45));
                      return (
                        <rect
                          key={`${leadName}-ig-${binIdx}`}
                          x={x}
                          y={yTop + 2}
                          width={w}
                          height={rowHeight - 4}
                          fill={`rgba(245,158,11,${opacity.toFixed(3)})`}
                        />
                      );
                    })}
                  </g>
                )}

                {/* Lead label */}
                <text
                  x={10}
                  y={yMid + 4}
                  className="fill-slate-800 dark:fill-zinc-200 font-mono text-[11px] font-semibold"
                >
                  {leadName}
                </text>

                {/* Waveform path */}
                <path
                  d={pathD}
                  fill="none"
                  stroke="currentColor"
                  strokeWidth={1.35}
                  strokeLinejoin="round"
                  strokeLinecap="round"
                  className="text-slate-900 dark:text-emerald-300"
                />
              </g>
            );
          })}
        </svg>
      </div>

      {/* Caption & Attribution Note */}
      <div className="px-3.5 py-2 border-t border-border bg-muted/20 flex flex-wrap items-center justify-between gap-2 text-[10px] font-mono text-muted-foreground">
        <span>
          Filtered display (0.5–40 Hz bandpass, 100 Hz) · Gain: {gainMmPerMv} mm/mV · Window:{" "}
          {clampedStart.toFixed(1)}–{(clampedStart + windowSeconds).toFixed(1)}s
        </span>
        {explanation && showOverlay && (
          <span className="text-amber-700 dark:text-amber-300">
            Amber shading = Integrated Gradients sensitivity for {explanation.label_id} (not anatomical causation)
          </span>
        )}
      </div>
    </div>
  );
}

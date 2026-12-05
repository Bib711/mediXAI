import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  Cell,
  ResponsiveContainer,
  ReferenceLine,
} from "recharts";
import type { FeatureContribution } from "../../api/types";

interface FeatureChartProps {
  contributions: FeatureContribution[];
}

export function FeatureChart({ contributions }: FeatureChartProps) {
  const topContributions = contributions.slice(0, 10);
  const data = topContributions.map((c) => ({
    name: c.display_name,
    feature: c.feature,
    value: c.value,
    direction: c.direction,
  }));

  const maxAbs = Math.max(0.04, ...data.map((c) => Math.abs(c.value)));
  const niceMax = Math.ceil(maxAbs * 25) / 25;
  const hasNegative = data.some((c) => c.value < 0);
  const domainMin = hasNegative ? -niceMax : 0;
  const domainMax = niceMax;

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h4 className="text-[11px] font-mono font-semibold uppercase tracking-wider text-muted-foreground print:text-slate-700">
          Top Feature Attributions (SHAP)
        </h4>
        <div className="flex items-center gap-4 text-[11px] text-muted-foreground print:text-slate-700">
          <span className="flex items-center gap-1.5">
            <span className="print-bar-risk h-2 w-2 rounded-sm bg-red-500" />
            Pushes toward risk (+)
          </span>
          <span className="flex items-center gap-1.5">
            <span className="print-bar-safe h-2 w-2 rounded-sm bg-emerald-500" />
            Pushes away from risk (-)
          </span>
        </div>
      </div>

      {/* Screen interactive Recharts visualization themed via Context7 CSS variables */}
      <div
        className="rounded-lg border border-border bg-background p-4 print:hidden"
        aria-label="SHAP feature contribution bar chart"
      >
        <ResponsiveContainer width="100%" height={Math.max(data.length * 34, 210)}>
          <BarChart
            data={data}
            layout="vertical"
            margin={{ top: 4, right: 24, left: 6, bottom: 4 }}
          >
            <XAxis
              type="number"
              domain={[domainMin, domainMax]}
              tick={{ fill: "var(--chart-text)", fontSize: 11 }}
              axisLine={false}
              tickLine={false}
            />
            <YAxis
              type="category"
              dataKey="name"
              tick={{ fill: "var(--chart-text)", fontSize: 11 }}
              axisLine={false}
              tickLine={false}
              width={145}
            />
            <Tooltip
              cursor={{ fill: "hsl(var(--muted) / 0.45)" }}
              contentStyle={{
                background: "var(--chart-tooltip-bg)",
                border: "1px solid var(--chart-tooltip-border)",
                borderRadius: "0.5rem",
                fontSize: "12px",
                color: "var(--chart-tooltip-fg)",
              }}
              labelStyle={{ color: "var(--chart-tooltip-fg)", fontWeight: 600 }}
              formatter={(value) => {
                const num = typeof value === "number" ? value : Number(value ?? 0);
                return [num.toFixed(4), "SHAP value"];
              }}
            />
            <ReferenceLine x={0} stroke="var(--chart-axis)" strokeDasharray="3 3" />
            <Bar dataKey="value" radius={[3, 3, 3, 3]} barSize={14}>
              {data.map((entry, i) => (
                <Cell
                  key={i}
                  fill={entry.direction === "positive" ? "#ef4444" : "#10b981"}
                  fillOpacity={0.9}
                />
              ))}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>

      {/* Print-safe fluid bar visualization */}
      <div className="hidden print:block rounded-lg border border-slate-300 bg-white p-4 print:p-3 space-y-2 print:space-y-1.5">
        {data.map((entry) => {
          const widthPct = Math.max(2, Math.min(100, (Math.abs(entry.value) / niceMax) * 100));
          const isPos = entry.direction === "positive";
          return (
            <div key={entry.feature} className="grid grid-cols-[165px_1fr_78px] items-center gap-3 text-xs">
              <span className="font-medium text-slate-800 truncate">{entry.name}</span>
              <div className="print-bar-track h-3 w-full rounded bg-slate-100 overflow-hidden">
                <div
                  style={{ width: `${widthPct}%` }}
                  className={`h-full rounded ${isPos ? "print-bar-risk bg-red-600" : "print-bar-safe bg-emerald-600"}`}
                />
              </div>
              <span
                className={`font-mono font-semibold text-right tabular-nums ${
                  isPos ? "text-red-700" : "text-emerald-700"
                }`}
              >
                {entry.value >= 0 ? "+" : ""}
                {entry.value.toFixed(4)}
              </span>
            </div>
          );
        })}
      </div>

      {/* Accessible tabular summary on screen (hidden on compact 2-page PDF print) */}
      <div className="grid grid-cols-1 sm:grid-cols-2 print:hidden gap-2">
        {topContributions.slice(0, 6).map((c) => (
          <div
            key={c.feature}
            className="flex items-center justify-between rounded-lg border border-border bg-background px-3 py-2 text-xs"
          >
            <span className="font-medium text-foreground truncate pr-2">{c.display_name}</span>
            <span
              className={`font-mono font-semibold shrink-0 tabular-nums ${
                c.direction === "positive"
                  ? "text-red-500 dark:text-red-400"
                  : "text-emerald-600 dark:text-emerald-400"
              }`}
            >
              {c.value >= 0 ? "+" : ""}
              {c.value.toFixed(4)} ({c.direction === "positive" ? "Risk +" : "Risk -"})
            </span>
          </div>
        ))}
      </div>
    </div>
  );
}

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
import { useTheme } from "../../contexts/ThemeContext";
import type { FeatureContribution } from "../../api/types";

interface FeatureChartProps {
  contributions: FeatureContribution[];
}

export function FeatureChart({ contributions }: FeatureChartProps) {
  const { theme } = useTheme();
  const topContributions = contributions.slice(0, 10);
  const data = topContributions.map((c) => ({
    name: c.display_name,
    feature: c.feature,
    value: c.value,
    direction: c.direction,
  }));

  const maxAbs = Math.max(0.04, ...data.map((c) => Math.abs(c.value)));
  const niceMax = Math.ceil(maxAbs * 25) / 25; // clean multiples of 0.04
  const hasNegative = data.some((c) => c.value < 0);
  const domainMin = hasNegative ? -niceMax : 0;
  const domainMax = niceMax;

  const isDark = theme === "dark";
  const axisTickColor = isDark ? "#94a3b8" : "#475569";

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h4 className="text-xs font-bold uppercase tracking-wider text-slate-500 dark:text-slate-400 print:text-slate-700">
          Top Feature Attributions (SHAP)
        </h4>
        <div className="flex items-center gap-4 text-[11px] text-slate-500 dark:text-slate-400 print:text-slate-700">
          <span className="flex items-center gap-1.5">
            <span className="print-bar-risk h-2.5 w-2.5 rounded-sm bg-red-500" />
            Pushes toward risk (+)
          </span>
          <span className="flex items-center gap-1.5">
            <span className="print-bar-safe h-2.5 w-2.5 rounded-sm bg-accent-500" />
            Pushes away from risk (-)
          </span>
        </div>
      </div>

      {/* Screen interactive Recharts visualization */}
      <div
        className="rounded-xl bg-slate-50/80 dark:bg-slate-900/40 border border-slate-200 dark:border-slate-700/30 p-4 print:hidden"
        aria-label="SHAP feature contribution bar chart"
      >
        <ResponsiveContainer width="100%" height={Math.max(data.length * 36, 220)}>
          <BarChart
            data={data}
            layout="vertical"
            margin={{ top: 4, right: 28, left: 8, bottom: 4 }}
          >
            <XAxis
              type="number"
              domain={[domainMin, domainMax]}
              tick={{ fill: axisTickColor, fontSize: 11 }}
              axisLine={false}
              tickLine={false}
            />
            <YAxis
              type="category"
              dataKey="name"
              tick={{ fill: axisTickColor, fontSize: 11 }}
              axisLine={false}
              tickLine={false}
              width={150}
            />
            <Tooltip
              contentStyle={{
                background: isDark ? "rgba(15, 23, 42, 0.96)" : "#ffffff",
                border: isDark
                  ? "1px solid rgba(51, 65, 85, 0.6)"
                  : "1px solid #cbd5e1",
                borderRadius: "0.75rem",
                fontSize: "12px",
                color: isDark ? "#e2e8f0" : "#0f172a",
              }}
              formatter={(value) => {
                const num = typeof value === "number" ? value : Number(value ?? 0);
                return [num.toFixed(4), "SHAP value"];
              }}
            />
            <ReferenceLine x={0} stroke={isDark ? "#475569" : "#94a3b8"} strokeDasharray="3 3" />
            <Bar dataKey="value" radius={[4, 4, 4, 4]} barSize={16}>
              {data.map((entry, i) => (
                <Cell
                  key={i}
                  fill={entry.direction === "positive" ? "#ef4444" : "#10b981"}
                  fillOpacity={0.85}
                />
              ))}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>

      {/* Print-safe fluid bar visualization (prevents SVG width overflow in PDF pagination) */}
      <div className="hidden print:block rounded-xl border border-slate-300 bg-white p-4 print:p-3 space-y-2 print:space-y-1.5">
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
                className={`font-mono font-semibold text-right ${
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

      {/* Accessible tabular breakdown */}
      <div className="grid grid-cols-1 sm:grid-cols-2 print:hidden gap-2">
        {topContributions.slice(0, 6).map((c) => (
          <div
            key={c.feature}
            className="flex items-center justify-between rounded-lg border border-slate-200/80 dark:border-slate-700/40 print:border-slate-300 bg-slate-50/50 dark:bg-slate-800/30 print:bg-slate-50 px-3 py-2 text-xs"
          >
            <span className="font-medium text-slate-700 dark:text-slate-300 print:text-slate-800 truncate pr-2">
              {c.display_name}
            </span>
            <span
              className={`font-mono font-semibold shrink-0 ${
                c.direction === "positive"
                  ? "text-red-600 dark:text-red-400 print:text-red-700"
                  : "text-accent-600 dark:text-accent-400 print:text-emerald-700"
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

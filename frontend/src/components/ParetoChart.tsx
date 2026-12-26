import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
  ZAxis,
} from "recharts";
import type { BenchmarkSummary } from "../types";

const colorFor = (strategy: string) =>
  strategy.includes("LLMGate") ? "#165b43" : strategy.includes("Fast") ? "#2b4c7e" : "#c85a32";

export function ParetoChart({ items }: { items: BenchmarkSummary[] }) {
  if (!items.length) {
    return <div className="h-[240px] grid place-items-center text-sm text-[#6f6d65]">Loading benchmark…</div>;
  }

  const scatterData = items.map((b) => ({
    name: b.strategy.includes("LLMGate") ? "LLMGate V2" : b.strategy,
    cost: Number(b.cost_per_1k_usd.toFixed(2)),
    quality: Number((b.avg_quality * 100).toFixed(1)),
    savings: b.cost_reduction_pct,
    p50: b.p50_latency_ms,
    size: b.strategy.includes("LLMGate") ? 260 : 140,
    color: colorFor(b.strategy),
  }));

  return (
    <div className="grid grid-cols-1 md:grid-cols-2 gap-8">
      <div>
        <div className="text-xs font-mono text-[#6f6d65] mb-3">COST ($/1K REQ) VS. QUALITY (%)</div>
        <div className="h-[220px] w-full">
          <ResponsiveContainer width="100%" height="100%">
            <ScatterChart margin={{ top: 12, right: 20, bottom: 8, left: -12 }}>
              <CartesianGrid strokeDasharray="3 4" stroke="rgba(20,20,18,0.09)" />
              <XAxis
                type="number"
                dataKey="cost"
                name="Cost"
                unit="$"
                domain={[0, 2.1]}
                tick={{ fontSize: 11, fill: "#6f6d65" }}
              />
              <YAxis
                type="number"
                dataKey="quality"
                name="Quality"
                unit="%"
                domain={[90, 100]}
                tick={{ fontSize: 11, fill: "#6f6d65" }}
              />
              <ZAxis type="number" dataKey="size" range={[120, 280]} />
              <Tooltip
                cursor={{ strokeDasharray: "3 3" }}
                contentStyle={{
                  background: "#141412",
                  border: "none",
                  borderRadius: 10,
                  color: "#f8f5ee",
                  fontSize: 12,
                  fontFamily: '"JetBrains Mono", monospace',
                }}
                formatter={(val: unknown, key: unknown) => [String(val), String(key)]}
              />
              <Scatter data={scatterData}>
                {scatterData.map((entry) => (
                  <Cell key={entry.name} fill={entry.color} />
                ))}
              </Scatter>
            </ScatterChart>
          </ResponsiveContainer>
        </div>
      </div>

      <div>
        <div className="text-xs font-mono text-[#6f6d65] mb-3">MEDIAN LATENCY (P50 MS)</div>
        <div className="h-[220px] w-full">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={scatterData} layout="vertical" margin={{ top: 12, right: 24, bottom: 8, left: 10 }}>
              <CartesianGrid strokeDasharray="3 4" stroke="rgba(20,20,18,0.09)" horizontal={false} />
              <XAxis type="number" unit="ms" tick={{ fontSize: 11, fill: "#6f6d65" }} />
              <YAxis type="category" dataKey="name" width={100} tick={{ fontSize: 11, fill: "#141412" }} />
              <Tooltip
                contentStyle={{
                  background: "#141412",
                  border: "none",
                  borderRadius: 10,
                  color: "#f8f5ee",
                  fontSize: 12,
                  fontFamily: '"JetBrains Mono", monospace',
                }}
              />
              <Bar dataKey="p50" radius={[0, 8, 8, 0]} barSize={22}>
                {scatterData.map((entry) => (
                  <Cell key={entry.name} fill={entry.color} />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>
    </div>
  );
}

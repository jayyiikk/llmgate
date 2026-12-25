import type { BenchmarkSummary } from "../types";

export function ParetoChart({ items }: { items: BenchmarkSummary[] }) {
  if (!items.length) {
    return <div className="h-[225px] grid place-items-center text-sm text-[#6f6d65]">Loading benchmark…</div>;
  }

  const maxCost = Math.max(...items.map((i) => i.cost_per_1k_usd), 2.0) * 1.14;
  const w = 540;
  const h = 225;
  const padL = 46;
  const padR = 26;
  const padT = 22;
  const padB = 36;

  const mapX = (c: number) => padL + (c / maxCost) * (w - padL - padR);
  const mapY = (q: number) => h - padB - ((q - 0.88) / 0.12) * (h - padT - padB);
  const ticks = [0.9, 0.94, 0.98, 1.0];

  return (
    <svg viewBox={`0 0 ${w} ${h}`} className="w-full h-[225px]" role="img" aria-label="Cost vs Quality Frontier">
      {ticks.map((t) => {
        const y = mapY(t);
        return (
          <g key={t}>
            <line
              x1={padL}
              y1={y}
              x2={w - padR}
              y2={y}
              stroke="rgba(22,22,20,0.09)"
              strokeDasharray="3 4"
            />
            <text
              x={padL - 10}
              y={y + 4}
              textAnchor="end"
              fill="#6f6d65"
              fontSize="10.5"
              className="font-mono"
            >
              {(t * 100).toFixed(0)}%
            </text>
          </g>
        );
      })}
      <line x1={padL} y1={h - padB} x2={w - padR} y2={h - padB} stroke="rgba(22,22,20,0.18)" />
      <text x={(padL + w - padR) / 2} y={h - 8} textAnchor="middle" fill="#6f6d65" fontSize="11">
        Cost per 1,000 requests (USD) — lower is better
      </text>

      {items.map((b) => {
        const x = mapX(b.cost_per_1k_usd);
        const y = Math.max(padT, Math.min(h - padB, mapY(b.avg_quality)));
        const isGate = b.strategy.includes("LLMGate");
        const color = isGate ? "#1b6b4f" : b.strategy.includes("Fast") ? "#2b4c7e" : "#c86442";
        const label = isGate ? "LLMGate V2" : b.strategy;
        const anchor = x > w - 145 ? "end" : "start";
        const dx = anchor === "end" ? -14 : 14;

        return (
          <g key={b.strategy}>
            {isGate && <circle cx={x} cy={y} r={15} fill="rgba(27,107,79,0.12)" />}
            <circle cx={x} cy={y} r={isGate ? 6.5 : 5.5} fill={color} />
            <text
              x={x + dx}
              y={y - 2}
              textAnchor={anchor}
              fill="#161614"
              fontSize="12"
              fontWeight={isGate ? 700 : 600}
            >
              {label}
            </text>
            <text
              x={x + dx}
              y={y + 13}
              textAnchor={anchor}
              fill="#6f6d65"
              fontSize="10.5"
              className="font-mono"
            >
              ${b.cost_per_1k_usd.toFixed(2)}/1k · {(b.avg_quality * 100).toFixed(1)}%
            </text>
          </g>
        );
      })}
    </svg>
  );
}

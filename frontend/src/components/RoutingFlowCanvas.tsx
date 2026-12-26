import { useEffect, useRef } from "react";

interface FlowProps {
  cachePct: number;
  fastPct: number;
  frontierPct: number;
  lastTier?: "cache" | "fast" | "frontier" | null;
  pulseSeq: number;
}

interface Particle {
  t: number;
  speed: number;
  lane: 0 | 1 | 2;
  boost: boolean;
}

const LANE_COLORS = ["#165b43", "#2b4c7e", "#c85a32"] as const;
const LANE_LABELS = [
  { name: "Semantic Cache", sub: "$0.00 · <5ms" },
  { name: "Fast Tier", sub: "gemini-2.0-flash" },
  { name: "Frontier Tier", sub: "gemini-2.5-pro" },
] as const;

export function RoutingFlowCanvas({ cachePct, fastPct, frontierPct, lastTier, pulseSeq }: FlowProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const particlesRef = useRef<Particle[]>([]);

  useEffect(() => {
    if (!lastTier || pulseSeq === 0) return;
    const lane: 0 | 1 | 2 = lastTier === "cache" ? 0 : lastTier === "fast" ? 1 : 2;
    for (let i = 0; i < 4; i++) {
      particlesRef.current.push({ t: -i * 0.04, speed: 0.014, lane, boost: true });
    }
  }, [lastTier, pulseSeq]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const W = 540;
    const H = 290;
    canvas.width = W * dpr;
    canvas.height = H * dpr;
    ctx.scale(dpr, dpr);

    const startX = 64;
    const startY = H / 2;
    const hubX = 185;
    const hubY = H / 2;
    const endX = 395;
    const laneYs = [58, H / 2, H - 58];

    const weights = [Math.max(10, cachePct), Math.max(10, fastPct), Math.max(10, frontierPct)];
    const totalW = weights[0] + weights[1] + weights[2];

    const pickLane = (): 0 | 1 | 2 => {
      const r = Math.random() * totalW;
      if (r < weights[0]) return 0;
      if (r < weights[0] + weights[1]) return 1;
      return 2;
    };

    if (!particlesRef.current.length) {
      for (let i = 0; i < 16; i++) {
        particlesRef.current.push({
          t: Math.random(),
          speed: 0.0045 + Math.random() * 0.0035,
          lane: pickLane(),
          boost: false,
        });
      }
    }

    const bezierPoint = (t: number, yEnd: number) => {
      if (t <= 0.32) {
        const u = t / 0.32;
        return { x: startX + (hubX - startX) * u, y: startY };
      }
      const u = (t - 0.32) / 0.68;
      const p0x = hubX, p0y = hubY;
      const p1x = hubX + 85, p1y = hubY;
      const p2x = endX - 85, p2y = yEnd;
      const p3x = endX, p3y = yEnd;
      const mu = 1 - u;
      return {
        x: mu ** 3 * p0x + 3 * mu ** 2 * u * p1x + 3 * mu * u ** 2 * p2x + u ** 3 * p3x,
        y: mu ** 3 * p0y + 3 * mu ** 2 * u * p1y + 3 * mu * u ** 2 * p2y + u ** 3 * p3y,
      };
    };

    let raf = 0;
    const draw = () => {
      ctx.clearRect(0, 0, W, H);

      // Incoming trunk line
      ctx.strokeStyle = "rgba(20,20,18,0.16)";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(startX, startY);
      ctx.lineTo(hubX, hubY);
      ctx.stroke();

      // 3 Bezier branches
      laneYs.forEach((yEnd, idx) => {
        ctx.strokeStyle = "rgba(20,20,18,0.11)";
        ctx.lineWidth = 1.75;
        ctx.beginPath();
        ctx.moveTo(hubX, hubY);
        ctx.bezierCurveTo(hubX + 85, hubY, endX - 85, yEnd, endX, yEnd);
        ctx.stroke();

        // Destination node
        ctx.fillStyle = LANE_COLORS[idx];
        ctx.beginPath();
        ctx.arc(endX, yEnd, 5.5, 0, Math.PI * 2);
        ctx.fill();

        ctx.fillStyle = "#141412";
        ctx.font = '600 12.5px "Plus Jakarta Sans", sans-serif';
        ctx.fillText(LANE_LABELS[idx].name, endX + 14, yEnd - 2);
        ctx.fillStyle = "#6f6d65";
        ctx.font = '400 10.5px "JetBrains Mono", monospace';
        ctx.fillText(LANE_LABELS[idx].sub, endX + 14, yEnd + 13);
      });

      // Entry node & ML Router Hub
      ctx.fillStyle = "#141412";
      ctx.beginPath();
      ctx.arc(startX, startY, 5, 0, Math.PI * 2);
      ctx.fill();
      ctx.font = '500 10.5px "JetBrains Mono", monospace';
      ctx.fillStyle = "#6f6d65";
      ctx.fillText("POST /v1", 12, startY + 24);

      ctx.fillStyle = "#141412";
      ctx.beginPath();
      ctx.roundRect(hubX - 36, hubY - 19, 72, 38, 19);
      ctx.fill();
      ctx.fillStyle = "#f8f5ee";
      ctx.font = '600 11px "JetBrains Mono", monospace';
      ctx.textAlign = "center";
      ctx.fillText("ML Gate", hubX, hubY + 4);
      ctx.textAlign = "left";

      // Animate particles
      for (const p of particlesRef.current) {
        if (!reduced) p.t += p.speed;
        if (p.t >= 1) {
          if (p.boost) {
            p.t = 2;
            continue;
          }
          p.t = 0;
          p.lane = pickLane();
        }
        if (p.t < 0 || p.t > 1) continue;
        const pos = bezierPoint(p.t, laneYs[p.lane]);
        ctx.fillStyle = LANE_COLORS[p.lane];
        ctx.beginPath();
        ctx.arc(pos.x, pos.y, p.boost ? 5.2 : 3.2, 0, Math.PI * 2);
        ctx.fill();
        if (p.boost) {
          ctx.fillStyle = "rgba(200, 90, 50, 0.22)";
          ctx.beginPath();
          ctx.arc(pos.x, pos.y, 10, 0, Math.PI * 2);
          ctx.fill();
        }
      }
      particlesRef.current = particlesRef.current.filter((p) => p.t <= 1.5);

      if (!reduced) {
        raf = requestAnimationFrame(draw);
      }
    };

    draw();
    return () => cancelAnimationFrame(raf);
  }, [cachePct, fastPct, frontierPct]);

  return (
    <div className="relative rounded-2xl bg-[#ede7db] border border-black/8 p-4">
      <div className="flex items-center justify-between px-2 mb-1">
        <span className="font-mono text-[11px] text-[#6f6d65]">LIVE TRAFFIC TOPOLOGY</span>
        <span className="font-mono text-[11px] text-[#165b43]">
          {cachePct.toFixed(0)}% cache · {fastPct.toFixed(0)}% fast · {frontierPct.toFixed(0)}% frontier
        </span>
      </div>
      <canvas ref={canvasRef} className="w-full h-[250px] block" />
    </div>
  );
}

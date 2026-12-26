import { useCallback, useEffect, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import { Activity, ArrowUpRight, RotateCcw, ShieldAlert, Sliders, Sparkles } from "lucide-react";
import { ParetoChart } from "./components/ParetoChart";
import { RoutingFlowCanvas } from "./components/RoutingFlowCanvas";
import type {
  BenchmarkSummary,
  CompletionResult,
  LoadTestResult,
  MetricsPayload,
  RequestLog,
} from "./types";

type ViewName = "studio" | "requests" | "benchmarks";

interface RuntimeConfig {
  frontier_threshold: number;
  similarity_threshold: number;
  max_cache_entries: number;
  fast_model: string;
  frontier_model: string;
}

const PRESETS = [
  { label: "Paraphrase → Cache Hit", prompt: "Explain the difference between HTTP 401 and 403 status codes." },
  { label: "Simple FAQ → Fast Tier", prompt: "What HTTP status code means Not Found?" },
  {
    label: "Distributed Systems → Frontier",
    prompt: "Architect a distributed rate limiter across 3 regions with Redis sharding and explain the consistency tradeoffs.",
  },
];

const pillTone = (kind: string) => {
  if (kind === "cache" || kind === "closed") return "bg-[#165b43]/12 text-[#165b43]";
  if (kind === "fast") return "bg-[#2b4c7e]/12 text-[#2b4c7e]";
  if (kind === "open") return "bg-[#b42318]/12 text-[#b42318]";
  return "bg-[#c85a32]/15 text-[#c85a32]";
};

export default function App() {
  const [view, setView] = useState<ViewName>("studio");
  const [metrics, setMetrics] = useState<MetricsPayload | null>(null);
  const [config, setConfig] = useState<RuntimeConfig | null>(null);
  const [logs, setLogs] = useState<RequestLog[]>([]);
  const [tierFilter, setTierFilter] = useState<string>("");
  const [benchmarks, setBenchmarks] = useState<BenchmarkSummary[]>([]);
  const [promText, setPromText] = useState<string>("");

  const [prompt, setPrompt] = useState(PRESETS[0].prompt);
  const [bypassCache, setBypassCache] = useState(false);
  const [routing, setRouting] = useState(false);
  const [trace, setTrace] = useState<CompletionResult | null>(null);
  const [pulseSeq, setPulseSeq] = useState(0);
  const [loadRunning, setLoadRunning] = useState(false);
  const [loadResult, setLoadResult] = useState<LoadTestResult | null>(null);

  const refresh = useCallback(async () => {
    const [mRes, lRes, cRes] = await Promise.all([
      fetch("/api/metrics"),
      fetch(`/api/logs?limit=40${tierFilter ? `&tier=${encodeURIComponent(tierFilter)}` : ""}`),
      fetch("/api/config"),
    ]);
    if (mRes.ok) setMetrics(await mRes.json());
    if (lRes.ok) setLogs((await lRes.json()).logs || []);
    if (cRes.ok) setConfig(await cRes.json());
  }, [tierFilter]);

  useEffect(() => {
    refresh();
  }, [refresh]);

  useEffect(() => {
    fetch("/api/benchmark")
      .then((r) => r.json())
      .then((d) => setBenchmarks(d.benchmarks || []))
      .catch(() => {});
  }, []);

  useEffect(() => {
    if (view === "benchmarks") {
      fetch("/metrics")
        .then((r) => r.text())
        .then(setPromText)
        .catch(() => {});
    }
  }, [view]);

  const runPrompt = async (customPrompt?: string, customBypass?: boolean) => {
    const text = (customPrompt ?? prompt).trim();
    if (!text) return;
    setRouting(true);
    try {
      const res = await fetch("/api/complete", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ prompt: text, bypass_cache: customBypass ?? bypassCache }),
      });
      const data: CompletionResult = await res.json();
      if (res.ok) {
        setTrace(data);
        setPulseSeq((n) => n + 1);
        await refresh();
      }
    } finally {
      setRouting(false);
    }
  };

  const updatePolicy = async (patch: Partial<Pick<RuntimeConfig, "frontier_threshold" | "similarity_threshold">>) => {
    const res = await fetch("/api/config", {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(patch),
    });
    if (res.ok) setConfig(await res.json());
  };

  const simulateFault = async () => {
    await fetch("/api/fault", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ tier: "fast", failures: 3 }),
    });
    const fallbackPrompt = "What is the default port for MySQL?";
    setPrompt(fallbackPrompt);
    setBypassCache(true);
    setView("studio");
    await runPrompt(fallbackPrompt, true);
  };

  const resetBreakers = async () => {
    await fetch("/api/reset-breakers", { method: "POST" });
    setBypassCache(false);
    await refresh();
  };

  const triggerLoadTest = async () => {
    setLoadRunning(true);
    try {
      const res = await fetch("/api/loadtest", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ requests: 200, concurrency: 20 }),
      });
      if (res.ok) setLoadResult(await res.json());
    } finally {
      setLoadRunning(false);
    }
  };

  const m = metrics?.metrics;
  const rm = metrics?.router_metrics;
  const anyOpen = metrics?.breakers.some((b) => b.state === "open") ?? false;
  const totalReqs = Math.max(1, m?.total_requests ?? 1);
  const cachePct = ((m?.cache_hits ?? 0) / totalReqs) * 100;
  const fastPct = ((m?.fast_routes ?? 0) / totalReqs) * 100;
  const frontierPct = ((m?.frontier_routes ?? 0) / totalReqs) * 100;

  return (
    <div className="min-h-screen bg-[#f8f5ee] text-[#141412]">
      {/* Architectural Editorial Top Bar */}
      <header className="sticky top-0 z-30 bg-[#f8f5ee]/90 backdrop-blur-md border-b border-black/10">
        <div className="max-w-[1240px] mx-auto px-7 h-[68px] flex items-center justify-between gap-4">
          <div className="flex items-center gap-3">
            <span className="w-2.5 h-2.5 rounded-full bg-[#c85a32]" />
            <span className="font-semibold tracking-tight text-[16px]">LLMGate</span>
            <span className="hidden sm:inline font-mono text-xs text-[#6f6d65]">
              OpenAI-Compatible Semantic Router
            </span>
          </div>

          <nav className="relative flex items-center gap-1 bg-[#ede7db] p-1 rounded-full">
            {(
              [
                { id: "studio", label: "Studio" },
                { id: "requests", label: `Requests (${m?.total_requests ?? 0})` },
                { id: "benchmarks", label: "Benchmarks" },
              ] as const
            ).map((t) => (
              <button
                key={t.id}
                type="button"
                onClick={() => setView(t.id)}
                className="relative px-4 py-1.5 rounded-full text-[13px] font-medium cursor-pointer z-10 transition-colors"
              >
                {view === t.id && (
                  <motion.span
                    layoutId="tabIndicator"
                    transition={{ type: "spring", stiffness: 420, damping: 32 }}
                    className="absolute inset-0 bg-white rounded-full shadow-xs -z-10"
                  />
                )}
                <span className={view === t.id ? "text-[#141412]" : "text-[#6f6d65]"}>{t.label}</span>
              </button>
            ))}
          </nav>

          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={simulateFault}
              className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-full border border-black/15 bg-white hover:bg-[#ede7db] text-xs font-medium cursor-pointer transition"
            >
              <ShieldAlert className="w-3.5 h-3.5 text-[#c85a32]" />
              Simulate 429
            </button>
            <a
              href="/metrics"
              target="_blank"
              rel="noreferrer"
              className="hidden md:inline-flex items-center gap-1 px-3.5 py-2 rounded-full bg-[#141412] text-[#f8f5ee] text-xs font-medium hover:opacity-90 transition"
            >
              /metrics <ArrowUpRight className="w-3.5 h-3.5" />
            </a>
          </div>
        </div>
      </header>

      <AnimatePresence mode="wait">
        {view === "studio" && (
          <motion.div
            key="studio"
            initial={{ opacity: 0, y: 8 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0 }}
            transition={{ duration: 0.2 }}
          >
            {/* Asymmetric Editorial Hero + Live Canvas Topology */}
            <section className="max-w-[1240px] mx-auto px-7 pt-12 pb-12">
              <div className="grid grid-cols-1 lg:grid-cols-[1.1fr_1fr] gap-10 items-center">
                <div>
                  <div className="inline-flex items-center gap-2 text-xs font-mono bg-[#ede7db] px-3 py-1 rounded-full mb-5">
                    <span className={`w-2 h-2 rounded-full ${anyOpen ? "bg-[#b42318]" : "bg-[#165b43]"}`} />
                    <span>{anyOpen ? "Circuit breaker failover active" : "All upstream tiers healthy"}</span>
                    <span className="text-[#6f6d65]">·</span>
                    <span>{metrics?.embedder ?? "local-lsa-64d"}</span>
                  </div>
                  <h1 className="font-serif text-[clamp(2.8rem,5vw,4.3rem)] leading-[1.03] tracking-tight">
                    Cut LLM spend by <em className="italic text-[#c85a32]">60%</em> without losing frontier quality.
                  </h1>
                  <p className="text-[16px] text-[#55534c] mt-5 max-w-[50ch] leading-relaxed">
                    Every prompt flows through a dense SQLite semantic cache, a calibrated{" "}
                    <code className="font-mono text-[13.5px] text-[#141412]">scikit-learn</code> complexity router, and
                    per-tier circuit breakers behind a drop-in OpenAI endpoint.
                  </p>
                </div>

                <RoutingFlowCanvas
                  cachePct={cachePct}
                  fastPct={fastPct}
                  frontierPct={frontierPct}
                  lastTier={trace?.tier}
                  pulseSeq={pulseSeq}
                />
              </div>

              {/* Architectural Hairline Ledger (Zero Generic Card Grid!) */}
              <div className="grid grid-cols-2 lg:grid-cols-4 border-y border-black/12 mt-12">
                <div className="py-6 pr-6 lg:border-r border-black/12">
                  <div className="text-xs font-mono text-[#6f6d65]">COST REDUCTION</div>
                  <div className="font-serif text-4xl mt-1.5 text-[#165b43] tabular-nums">
                    {(m?.cost_reduction_pct ?? 0).toFixed(1)}%
                  </div>
                  <div className="font-mono text-xs text-[#6f6d65] mt-1">
                    ${(m?.total_savings_usd ?? 0).toFixed(5)} saved vs frontier
                  </div>
                </div>
                <div className="py-6 lg:px-7 lg:border-r border-black/12">
                  <div className="text-xs font-mono text-[#6f6d65]">SEMANTIC CACHE</div>
                  <div className="font-serif text-4xl mt-1.5 text-[#c85a32] tabular-nums">
                    {((m?.cache_hit_rate ?? 0) * 100).toFixed(1)}%
                  </div>
                  <div className="font-mono text-xs text-[#6f6d65] mt-1">
                    {m?.cache_hits ?? 0} hits · {metrics?.cache_entries ?? 0} dense vectors
                  </div>
                </div>
                <div className="py-6 pr-6 lg:px-7 lg:border-r border-black/12 border-t lg:border-t-0">
                  <div className="text-xs font-mono text-[#6f6d65]">ML ROUTER (5-FOLD CV)</div>
                  <div className="font-serif text-4xl mt-1.5 tabular-nums">{(rm?.roc_auc ?? 0).toFixed(3)}</div>
                  <div className="font-mono text-xs text-[#6f6d65] mt-1">
                    ROC-AUC · F1 {(rm?.f1 ?? 0).toFixed(3)} · Acc {((rm?.accuracy ?? 0) * 100).toFixed(1)}%
                  </div>
                </div>
                <div className="py-6 lg:pl-7 border-t lg:border-t-0">
                  <div className="text-xs font-mono text-[#6f6d65]">MEDIAN LATENCY</div>
                  <div className="font-serif text-4xl mt-1.5 tabular-nums">
                    {(m?.p50_latency_ms ?? 0).toFixed(0)} ms
                  </div>
                  <div className="font-mono text-xs text-[#6f6d65] mt-1">
                    p95 {(m?.p95_latency_ms ?? 0).toFixed(0)} ms · {m?.fallbacks ?? 0} failovers
                  </div>
                </div>
              </div>
            </section>

            {/* Signature High-Contrast Obsidian Band: Live Interactive Studio + Runtime Policy Tuner */}
            <section className="bg-[#141412] text-[#f8f5ee] py-14">
              <div className="max-w-[1240px] mx-auto px-7 grid grid-cols-1 lg:grid-cols-[1.15fr_1fr] gap-10 items-start">
                <div>
                  <div className="flex items-center gap-2 text-xs font-mono text-[#c85a32] mb-2">
                    <Sparkles className="w-3.5 h-3.5" /> LIVE ROUTING STUDIO
                  </div>
                  <h2 className="font-serif text-3xl sm:text-4xl leading-tight mb-5">
                    Test any prompt &amp; tune the ML threshold live.
                  </h2>

                  <div className="flex flex-wrap gap-2 mb-4">
                    {PRESETS.map((p) => (
                      <button
                        key={p.label}
                        type="button"
                        onClick={() => setPrompt(p.prompt)}
                        className="px-3.5 py-1.5 rounded-full border border-white/15 text-xs text-white/80 hover:bg-white hover:text-[#141412] transition cursor-pointer"
                      >
                        {p.label}
                      </button>
                    ))}
                  </div>

                  <textarea
                    value={prompt}
                    onChange={(e) => setPrompt(e.target.value)}
                    className="w-full min-h-[116px] rounded-2xl bg-[#1d1d1a] border border-white/15 p-4 text-sm text-[#f8f5ee] focus:outline-2 focus:outline-[#c85a32]"
                  />

                  <div className="flex flex-wrap items-center justify-between gap-4 mt-4">
                    <label className="inline-flex items-center gap-2 text-xs text-white/70 cursor-pointer">
                      <input
                        type="checkbox"
                        checked={bypassCache}
                        onChange={(e) => setBypassCache(e.target.checked)}
                      />
                      Bypass semantic cache
                    </label>
                    <button
                      type="button"
                      disabled={routing}
                      onClick={() => runPrompt()}
                      className="px-6 py-2.5 rounded-full bg-[#c85a32] text-white text-sm font-medium hover:brightness-110 disabled:opacity-50 cursor-pointer transition"
                    >
                      {routing ? "Routing…" : "Route & Complete"}
                    </button>
                  </div>

                  {/* Runtime Policy Sliders (Live PATCH /api/config) */}
                  {config && (
                    <div className="mt-7 pt-6 border-t border-white/12 grid grid-cols-1 sm:grid-cols-2 gap-6">
                      <div>
                        <div className="flex justify-between text-xs font-mono text-white/75 mb-2">
                          <span className="inline-flex items-center gap-1.5">
                            <Sliders className="w-3 h-3 text-[#c85a32]" /> ML Frontier Cutoff
                          </span>
                          <span>{config.frontier_threshold.toFixed(2)}</span>
                        </div>
                        <input
                          type="range"
                          min={0.15}
                          max={0.85}
                          step={0.05}
                          value={config.frontier_threshold}
                          onChange={(e) => updatePolicy({ frontier_threshold: Number(e.target.value) })}
                          className="w-full accent-[#c85a32] cursor-pointer"
                        />
                      </div>
                      <div>
                        <div className="flex justify-between text-xs font-mono text-white/75 mb-2">
                          <span>Cache Cosine Cutoff</span>
                          <span>{config.similarity_threshold.toFixed(2)}</span>
                        </div>
                        <input
                          type="range"
                          min={0.6}
                          max={0.95}
                          step={0.02}
                          value={config.similarity_threshold}
                          onChange={(e) => updatePolicy({ similarity_threshold: Number(e.target.value) })}
                          className="w-full accent-[#165b43] cursor-pointer"
                        />
                      </div>
                    </div>
                  )}
                </div>

                {/* Live 3-Stage Decision Trace */}
                <div className="rounded-2xl bg-[#1c1c19] border border-white/10 p-6">
                  <div className="flex items-center justify-between pb-4 border-b border-white/10 mb-5">
                    <span className="font-mono text-xs text-white/70">PIPELINE EXECUTION TRACE</span>
                    <span className="font-mono text-xs text-[#c85a32]">
                      {trace ? `${trace.latency_ms.toFixed(1)} ms` : "awaiting prompt"}
                    </span>
                  </div>

                  {!trace ? (
                    <div className="py-12 text-center text-sm text-white/50">
                      Click <strong className="text-white">Route &amp; Complete</strong> to fire a live request and watch
                      the topology beam above.
                    </div>
                  ) : (
                    <div className="space-y-4">
                      <div className="flex items-center justify-between text-xs">
                        <span className="text-white/70">1. Semantic Vector Cache</span>
                        <span className="font-mono text-emerald-400">
                          {trace.cache_hit ? `HIT (sim=${trace.cache_similarity.toFixed(2)})` : "MISS"}
                        </span>
                      </div>
                      <div>
                        <div className="flex items-center justify-between text-xs mb-1.5">
                          <span className="text-white/70">2. ML Complexity Classifier</span>
                          <span className="font-mono">p(complex) = {trace.complexity_score.toFixed(2)}</span>
                        </div>
                        <div className="h-1.5 rounded-full bg-white/10 overflow-hidden">
                          <motion.div
                            initial={{ width: 0 }}
                            animate={{ width: `${Math.round(trace.complexity_score * 100)}%` }}
                            className="h-full rounded-full bg-[#c85a32]"
                          />
                        </div>
                      </div>
                      <div className="flex items-center justify-between text-xs">
                        <span className="text-white/70">3. Routed Model &amp; Savings</span>
                        <span className="font-mono">
                          {trace.model} · <span className="text-emerald-400">saved ${trace.savings_usd.toFixed(5)}</span>
                        </span>
                      </div>
                      <div className="rounded-xl bg-[#141412] border border-white/10 p-4 text-sm text-white/85 leading-relaxed">
                        {trace.content}
                      </div>
                    </div>
                  )}
                </div>
              </div>
            </section>

            {/* Recharts Frontier + Circuit Breakers */}
            <section className="max-w-[1240px] mx-auto px-7 py-14">
              <div className="grid grid-cols-1 lg:grid-cols-[1.5fr_1fr] gap-10 items-start">
                <div>
                  <h2 className="font-serif text-3xl mb-1">60-Query Pareto &amp; Latency Benchmarks</h2>
                  <p className="text-sm text-[#6f6d65] mb-6">
                    Interactive Recharts comparison across Always-Frontier, Always-Fast, and LLMGate V2.
                  </p>
                  <ParetoChart items={benchmarks} />
                </div>

                <div className="border-t lg:border-t-0 lg:border-l border-black/12 pt-8 lg:pt-0 lg:pl-8">
                  <div className="flex items-center justify-between mb-5">
                    <div>
                      <h2 className="font-serif text-3xl">Provider Breakers</h2>
                      <p className="text-sm text-[#6f6d65]">Automatic failover on 429 / 5xx.</p>
                    </div>
                    <button
                      type="button"
                      onClick={resetBreakers}
                      className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-full border border-black/15 text-xs font-medium hover:bg-[#ede7db] cursor-pointer"
                    >
                      <RotateCcw className="w-3 h-3" /> Reset
                    </button>
                  </div>

                  <div className="divide-y divide-black/10 border-y border-black/10">
                    {(metrics?.breakers ?? []).map((b) => (
                      <div key={b.provider} className="py-4 flex items-center justify-between">
                        <div>
                          <div className="font-mono text-sm font-semibold">{b.provider}</div>
                          <div className="font-mono text-xs text-[#6f6d65]">
                            Failures {b.failure_count}/{b.failure_threshold}
                          </div>
                        </div>
                        <span className={`px-3 py-1 rounded-full text-xs font-semibold ${pillTone(b.state)}`}>
                          {b.state.toUpperCase()}
                        </span>
                      </div>
                    ))}
                  </div>
                </div>
              </div>
            </section>
          </motion.div>
        )}

        {view === "requests" && (
          <motion.section
            key="requests"
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            className="max-w-[1240px] mx-auto px-7 py-10"
          >
            <div className="flex flex-wrap items-end justify-between gap-4 pb-6 border-b border-black/12 mb-4">
              <div>
                <h1 className="font-serif text-4xl">Request Ledger</h1>
                <p className="text-sm text-[#6f6d65] mt-1">Persisted in SQLite (WAL mode) with per-request savings.</p>
              </div>
              <div className="flex gap-1.5">
                {[
                  { label: "All", val: "" },
                  { label: "Cache", val: "cache" },
                  { label: "Fast", val: "fast" },
                  { label: "Frontier", val: "frontier" },
                ].map((f) => (
                  <button
                    key={f.label}
                    type="button"
                    onClick={() => setTierFilter(f.val)}
                    className={`px-3.5 py-1.5 rounded-full text-xs font-medium border cursor-pointer transition ${
                      tierFilter === f.val
                        ? "bg-[#141412] text-[#f8f5ee] border-[#141412]"
                        : "border-black/15 text-[#55534c] hover:bg-[#ede7db]"
                    }`}
                  >
                    {f.label}
                  </button>
                ))}
              </div>
            </div>

            <div className="overflow-x-auto">
              <table className="w-full text-left border-collapse text-[13.5px]">
                <thead>
                  <tr className="border-b border-black/15 text-xs font-mono text-[#6f6d65]">
                    <th className="py-3 pr-4">TIER</th>
                    <th className="py-3 px-3">MODEL</th>
                    <th className="py-3 px-3">PROMPT</th>
                    <th className="py-3 px-3">P(COMPLEX)</th>
                    <th className="py-3 px-3">LATENCY</th>
                    <th className="py-3 px-3">COST</th>
                    <th className="py-3 pl-3">SAVED</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-black/8">
                  {logs.map((l) => (
                    <tr key={l.request_id} className="hover:bg-[#ede7db]/50 transition">
                      <td className="py-3 pr-4">
                        <span className={`px-2.5 py-0.5 rounded-full text-xs font-semibold ${pillTone(l.tier)}`}>
                          {l.tier}
                          {l.fallback_used ? " · fallback" : ""}
                        </span>
                      </td>
                      <td className="py-3 px-3 font-mono text-xs">{l.model}</td>
                      <td className="py-3 px-3 max-w-[400px] truncate">{l.prompt}</td>
                      <td className="py-3 px-3 font-mono text-xs">{l.complexity_score.toFixed(2)}</td>
                      <td className="py-3 px-3 font-mono text-xs">{l.latency_ms.toFixed(1)} ms</td>
                      <td className="py-3 px-3 font-mono text-xs">${l.cost_usd.toFixed(5)}</td>
                      <td className="py-3 pl-3 font-mono text-xs text-[#165b43]">${l.savings_usd.toFixed(5)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </motion.section>
        )}

        {view === "benchmarks" && (
          <motion.section
            key="benchmarks"
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            className="max-w-[1240px] mx-auto px-7 py-10 space-y-10"
          >
            <div className="flex flex-wrap items-end justify-between gap-4 pb-6 border-b border-black/12">
              <div>
                <h1 className="font-serif text-4xl">Benchmarks &amp; Telemetry</h1>
                <p className="text-sm text-[#6f6d65] mt-1">
                  Run a live 200-request async concurrency load test or inspect Prometheus `/metrics`.
                </p>
              </div>
              <button
                type="button"
                disabled={loadRunning}
                onClick={triggerLoadTest}
                className="inline-flex items-center gap-2 px-5 py-2.5 rounded-full bg-[#141412] text-[#f8f5ee] text-sm font-medium hover:opacity-90 disabled:opacity-50 cursor-pointer"
              >
                <Activity className="w-4 h-4" />
                {loadRunning ? "Running 200 req…" : "Run 200-Req Load Test"}
              </button>
            </div>

            {loadResult && (
              <div className="rounded-2xl bg-[#141412] text-[#f8f5ee] p-6 font-mono text-sm">
                <span className="text-emerald-400 font-semibold">{loadResult.throughput_rps} req/s</span> (
                {loadResult.total_requests} reqs @ concurrency {loadResult.concurrency} in {loadResult.wall_time_s}s) ·
                Cache hit {(loadResult.cache_hit_rate * 100).toFixed(1)}% · Proxy overhead p50=
                {loadResult.proxy_p50_ms}ms · p95={loadResult.proxy_p95_ms}ms · p99={loadResult.proxy_p99_ms}ms
              </div>
            )}

            <ParetoChart items={benchmarks} />

            <div className="pt-6 border-t border-black/12">
              <h2 className="font-serif text-2xl mb-3">Prometheus Exposition (`GET /metrics`)</h2>
              <pre className="rounded-2xl bg-[#141412] text-[#f8f5ee] p-6 font-mono text-xs overflow-x-auto">
                {promText || "Loading metrics…"}
              </pre>
            </div>
          </motion.section>
        )}
      </AnimatePresence>
    </div>
  );
}

import { useCallback, useEffect, useState } from "react";
import { Activity, ExternalLink, Play, RotateCcw, ShieldAlert } from "lucide-react";
import { ParetoChart } from "./components/ParetoChart";
import type {
  BenchmarkSummary,
  CompletionResult,
  LoadTestResult,
  MetricsPayload,
  RequestLog,
} from "./types";

type ViewName = "overview" | "playground" | "requests" | "benchmarks";

const PRESETS = [
  { label: "Paraphrase (Cache Hit)", prompt: "Explain the difference between HTTP 401 and 403 status codes." },
  { label: "Simple FAQ (Fast Tier)", prompt: "What HTTP status code means Not Found?" },
  {
    label: "System Design (Frontier)",
    prompt: "Architect a distributed rate limiter across 3 regions with Redis sharding and explain the consistency tradeoffs.",
  },
];

const pillClass = (kind: string) => {
  if (kind === "cache" || kind === "closed") return "bg-[#1b6b4f]/10 text-[#1b6b4f]";
  if (kind === "fast") return "bg-[#2b4c7e]/10 text-[#2b4c7e]";
  if (kind === "open") return "bg-[#b42318]/10 text-[#b42318]";
  return "bg-[#c86442]/10 text-[#c86442]";
};

export default function App() {
  const [view, setView] = useState<ViewName>("overview");
  const [metrics, setMetrics] = useState<MetricsPayload | null>(null);
  const [logs, setLogs] = useState<RequestLog[]>([]);
  const [tierFilter, setTierFilter] = useState<string>("");
  const [benchmarks, setBenchmarks] = useState<BenchmarkSummary[]>([]);
  const [promText, setPromText] = useState<string>("");

  const [prompt, setPrompt] = useState(PRESETS[0].prompt);
  const [bypassCache, setBypassCache] = useState(false);
  const [routing, setRouting] = useState(false);
  const [trace, setTrace] = useState<CompletionResult | null>(null);
  const [traceError, setTraceError] = useState<string | null>(null);

  const [loadRunning, setLoadRunning] = useState(false);
  const [loadResult, setLoadResult] = useState<LoadTestResult | null>(null);

  const refresh = useCallback(async () => {
    const [mRes, lRes] = await Promise.all([
      fetch("/api/metrics"),
      fetch(`/api/logs?limit=40${tierFilter ? `&tier=${encodeURIComponent(tierFilter)}` : ""}`),
    ]);
    if (mRes.ok) setMetrics(await mRes.json());
    if (lRes.ok) {
      const d = await lRes.json();
      setLogs(d.logs || []);
    }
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
    setTraceError(null);
    try {
      const res = await fetch("/api/complete", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ prompt: text, bypass_cache: customBypass ?? bypassCache }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Request failed");
      setTrace(data);
      await refresh();
    } catch (err) {
      setTraceError(err instanceof Error ? err.message : "Request failed");
    } finally {
      setRouting(false);
    }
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
    setView("playground");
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
  const gateBench = benchmarks.find((b) => b.strategy.includes("LLMGate"));
  const anyOpen = metrics?.breakers.some((b) => b.state === "open") ?? false;
  const totalReqs = Math.max(1, m?.total_requests ?? 1);
  const cachePct = ((m?.cache_hits ?? 0) / totalReqs) * 100;
  const fastPct = ((m?.fast_routes ?? 0) / totalReqs) * 100;
  const frontierPct = ((m?.frontier_routes ?? 0) / totalReqs) * 100;

  return (
    <div className="min-h-screen bg-[#faf8f4] text-[#161614]">
      <div className="sticky top-0 z-20 bg-[#faf8f4]/90 backdrop-blur-md border-b border-black/10">
        <header className="max-w-[1180px] mx-auto px-7 h-[68px] flex items-center justify-between gap-4">
          <div className="flex items-center gap-2.5 font-semibold text-base tracking-tight">
            <span className="w-2.5 h-2.5 rounded-full bg-[#c86442]" />
            <span>LLMGate</span>
            <span className="font-mono text-xs text-[#6f6d65] font-normal">/ v0.2 · React + TS</span>
          </div>

          <nav className="flex items-center gap-1 bg-[#f1ede4] p-1 rounded-full" aria-label="Primary">
            {(["overview", "playground", "requests", "benchmarks"] as ViewName[]).map((tab) => (
              <button
                key={tab}
                type="button"
                onClick={() => setView(tab)}
                className={`px-4 py-1.5 rounded-full text-[13.5px] font-medium capitalize transition cursor-pointer ${
                  view === tab
                    ? "bg-white text-[#161614] shadow-xs"
                    : "text-[#6f6d65] hover:text-[#161614]"
                }`}
              >
                {tab}
              </button>
            ))}
          </nav>

          <div className="flex items-center gap-2.5">
            <button
              type="button"
              onClick={simulateFault}
              className="inline-flex items-center gap-1.5 px-4 py-2 rounded-full border border-black/15 bg-white hover:bg-[#f1ede4] text-[13px] font-medium transition cursor-pointer"
            >
              <ShieldAlert className="w-3.5 h-3.5 text-[#c86442]" />
              Simulate 429
            </button>
            <button
              type="button"
              onClick={() => setView("playground")}
              className="inline-flex items-center gap-1.5 px-4 py-2 rounded-full bg-[#161614] text-[#faf8f4] hover:bg-[#2c2b28] text-[13px] font-medium transition cursor-pointer"
            >
              <Play className="w-3.5 h-3.5" />
              Test Router
            </button>
          </div>
        </header>
      </div>

      <main className="max-w-[1180px] mx-auto px-7 pt-10 pb-20">
        {view === "overview" && (
          <>
            <section className="grid grid-cols-1 lg:grid-cols-[1.3fr_1fr] gap-8 items-end pb-9 border-b border-black/10 mb-9">
              <h1 className="font-serif text-[clamp(2.4rem,4.2vw,3.5rem)] leading-[1.06] tracking-tight">
                Route every prompt to the <em className="italic text-[#c86442]">right</em> model, at half the cost.
              </h1>
              <div>
                <p className="text-[15.5px] text-[#6f6d65] max-w-[44ch] mb-4">
                  OpenAI-compatible proxy combining a trained{" "}
                  <code className="font-mono text-[13px] text-[#161614]">scikit-learn</code> complexity router,
                  dense SQLite semantic cache, and automatic circuit-breaker failover.
                </p>
                <div className="inline-flex items-center gap-2 text-[13px] bg-[#f1ede4] px-3.5 py-1.5 rounded-full">
                  <span className={`w-2 h-2 rounded-full ${anyOpen ? "bg-[#b42318]" : "bg-[#1b6b4f]"}`} />
                  <span>{anyOpen ? "Failover active" : "All tiers healthy"}</span>
                  <span className="text-[#6f6d65]">·</span>
                  <span className="font-mono text-xs">{metrics?.embedder ?? "local-lsa-64d"}</span>
                </div>
              </div>
            </section>

            <section className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4 mb-7">
              <div className="rounded-2xl bg-[#f1ede4] p-6">
                <div className="text-[13px] text-[#6f6d65] font-medium">Cost Reduction</div>
                <div className="font-serif text-[34px] leading-tight mt-2 text-[#1b6b4f] tabular-nums">
                  {(m?.cost_reduction_pct ?? 0).toFixed(1)}%
                </div>
                <div className="font-mono text-xs text-[#6f6d65] mt-2">
                  Saved ${(m?.total_savings_usd ?? 0).toFixed(5)} vs frontier
                </div>
              </div>

              <div className="rounded-2xl bg-white border border-black/10 p-6">
                <div className="text-[13px] text-[#6f6d65] font-medium">Semantic Cache</div>
                <div className="font-serif text-[34px] leading-tight mt-2 text-[#c86442] tabular-nums">
                  {((m?.cache_hit_rate ?? 0) * 100).toFixed(1)}%
                </div>
                <div className="font-mono text-xs text-[#6f6d65] mt-2">
                  {m?.cache_hits ?? 0} hits · {metrics?.cache_entries ?? 0} vectors
                </div>
              </div>

              <div className="rounded-2xl bg-white border border-black/10 p-6">
                <div className="text-[13px] text-[#6f6d65] font-medium">ML Router (5-Fold CV)</div>
                <div className="font-serif text-[34px] leading-tight mt-2 tabular-nums">
                  {(rm?.roc_auc ?? 0).toFixed(3)}
                </div>
                <div className="font-mono text-xs text-[#6f6d65] mt-2">
                  ROC-AUC · F1 {(rm?.f1 ?? 0).toFixed(3)} · Acc {((rm?.accuracy ?? 0) * 100).toFixed(1)}%
                </div>
              </div>

              <div className="rounded-2xl bg-white border border-black/10 p-6">
                <div className="text-[13px] text-[#6f6d65] font-medium">Median Latency</div>
                <div className="font-serif text-[34px] leading-tight mt-2 tabular-nums">
                  {(m?.p50_latency_ms ?? 0).toFixed(0)} ms
                </div>
                <div className="font-mono text-xs text-[#6f6d65] mt-2">
                  p95 {(m?.p95_latency_ms ?? 0).toFixed(0)} ms · {m?.total_requests ?? 0} requests
                </div>
              </div>
            </section>

            <section className="grid grid-cols-1 lg:grid-cols-[1.35fr_1fr] gap-5">
              <div className="rounded-2xl bg-white border border-black/10 p-7">
                <div className="flex items-start justify-between gap-4 mb-5">
                  <div>
                    <h2 className="font-serif text-2xl leading-tight">Cost vs. Quality Frontier</h2>
                    <p className="text-[13.5px] text-[#6f6d65] mt-1">
                      60-query mixed workload comparing Always-Frontier, Always-Fast, and LLMGate V2.
                    </p>
                  </div>
                  {gateBench && (
                    <span className="px-3 py-1 rounded-full text-xs font-semibold font-mono bg-[#1b6b4f]/10 text-[#1b6b4f] shrink-0">
                      -{gateBench.cost_reduction_pct.toFixed(1)}% cost · {(gateBench.avg_quality * 100).toFixed(1)}% quality
                    </span>
                  )}
                </div>
                <ParetoChart items={benchmarks} />
              </div>

              <div className="rounded-2xl bg-[#f1ede4] p-7">
                <div className="flex items-start justify-between gap-4 mb-5">
                  <div>
                    <h2 className="font-serif text-2xl leading-tight">Provider Resilience</h2>
                    <p className="text-[13.5px] text-[#6f6d65] mt-1">
                      Per-tier circuit breakers with automatic failover.
                    </p>
                  </div>
                  <button
                    type="button"
                    onClick={resetBreakers}
                    className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-full bg-white border border-black/15 text-xs font-medium hover:bg-[#faf8f4] cursor-pointer"
                  >
                    <RotateCcw className="w-3 h-3" />
                    Reset
                  </button>
                </div>

                <div className="space-y-2.5">
                  {(metrics?.breakers ?? []).map((b) => (
                    <div
                      key={b.provider}
                      className="flex items-center justify-between bg-white border border-black/10 rounded-xl px-4 py-3.5"
                    >
                      <div>
                        <div className="font-mono text-[13.5px] font-semibold">{b.provider}</div>
                        <div className="font-mono text-xs text-[#6f6d65]">
                          Failures {b.failure_count}/{b.failure_threshold}
                        </div>
                      </div>
                      <span className={`px-2.5 py-1 rounded-full text-xs font-semibold ${pillClass(b.state)}`}>
                        {b.state.toUpperCase()}
                      </span>
                    </div>
                  ))}
                </div>

                <div className="mt-6">
                  <div className="text-[13px] text-[#6f6d65] font-medium">Routed Traffic Mix</div>
                  <div className="h-3 rounded-full overflow-hidden flex bg-black/10 my-3">
                    <div style={{ width: `${cachePct}%` }} className="bg-[#1b6b4f] transition-all" />
                    <div style={{ width: `${fastPct}%` }} className="bg-[#2b4c7e] transition-all" />
                    <div style={{ width: `${frontierPct}%` }} className="bg-[#c86442] transition-all" />
                  </div>
                  <div className="flex gap-5 text-[12.5px] text-[#3d3c37]">
                    <span className="inline-flex items-center gap-1.5">
                      <i className="w-2.5 h-2.5 rounded-full bg-[#1b6b4f]" /> Cache {cachePct.toFixed(0)}%
                    </span>
                    <span className="inline-flex items-center gap-1.5">
                      <i className="w-2.5 h-2.5 rounded-full bg-[#2b4c7e]" /> Fast {fastPct.toFixed(0)}%
                    </span>
                    <span className="inline-flex items-center gap-1.5">
                      <i className="w-2.5 h-2.5 rounded-full bg-[#c86442]" /> Frontier {frontierPct.toFixed(0)}%
                    </span>
                  </div>
                </div>
              </div>
            </section>
          </>
        )}

        {view === "playground" && (
          <section className="grid grid-cols-1 lg:grid-cols-[1.2fr_1fr] gap-6">
            <div className="rounded-2xl bg-white border border-black/10 p-7">
              <h2 className="font-serif text-2xl">Interactive Routing Playground</h2>
              <p className="text-[13.5px] text-[#6f6d65] mt-1 mb-4">
                Send any prompt to inspect semantic cache similarity, ML complexity probability, and savings.
              </p>
              <div className="flex flex-wrap gap-2 mb-3.5">
                {PRESETS.map((p) => (
                  <button
                    key={p.label}
                    type="button"
                    onClick={() => setPrompt(p.prompt)}
                    className="px-3.5 py-1.5 rounded-full border border-black/15 text-xs font-medium hover:bg-[#161614] hover:text-[#faf8f4] transition cursor-pointer"
                  >
                    {p.label}
                  </button>
                ))}
              </div>
              <textarea
                value={prompt}
                onChange={(e) => setPrompt(e.target.value)}
                className="w-full min-h-[130px] rounded-2xl bg-[#faf8f4] border border-black/15 p-4 text-sm focus:outline-2 focus:outline-[#161614]"
              />
              <div className="flex items-center justify-between mt-4 flex-wrap gap-3">
                <label className="inline-flex items-center gap-2 text-[13.5px] text-[#6f6d65] cursor-pointer">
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
                  className="px-5 py-2.5 rounded-full bg-[#c86442] text-white text-sm font-medium hover:brightness-95 disabled:opacity-50 cursor-pointer"
                >
                  {routing ? "Routing…" : "Route & Complete"}
                </button>
              </div>
            </div>

            <div className="rounded-2xl bg-[#f1ede4] p-7">
              <div className="flex items-center justify-between mb-4">
                <div>
                  <h2 className="font-serif text-2xl">Decision Trace</h2>
                  <p className="text-[13px] text-[#6f6d65]">Live 3-stage pipeline telemetry</p>
                </div>
                <span className="font-mono text-xs text-[#6f6d65]">
                  {trace ? `${trace.latency_ms.toFixed(1)} ms` : "—"}
                </span>
              </div>

              {traceError && (
                <div className="rounded-xl bg-[#b42318]/10 text-[#b42318] p-4 text-sm">{traceError}</div>
              )}

              {!trace && !traceError && (
                <div className="rounded-xl bg-[#faf8f4] border border-black/10 p-9 text-center text-sm text-[#6f6d65]">
                  Choose a preset or enter a prompt on the left to watch LLMGate classify, cache-check, and route it live.
                </div>
              )}

              {trace && (
                <div className="space-y-3">
                  <div className="rounded-xl bg-[#faf8f4] border border-black/10 p-4">
                    <div className="flex justify-between items-center text-[13px] font-semibold">
                      <span>1. Dense Semantic Cache</span>
                      <span className={`px-2.5 py-0.5 rounded-full text-xs ${pillClass(trace.cache_hit ? "cache" : "fast")}`}>
                        {trace.cache_hit ? `HIT · sim ${trace.cache_similarity.toFixed(2)}` : "MISS"}
                      </span>
                    </div>
                    <p className="font-mono text-xs text-[#6f6d65] mt-1.5">
                      {trace.cache_hit
                        ? "Served directly from SQLite dense vector store at $0.00"
                        : "Forwarded to ML complexity classifier"}
                    </p>
                  </div>

                  <div className="rounded-xl bg-[#faf8f4] border border-black/10 p-4">
                    <div className="flex justify-between items-center text-[13px] font-semibold">
                      <span>2. ML Complexity Classifier</span>
                      <span className="font-mono text-xs">p(complex) = {trace.complexity_score.toFixed(2)}</span>
                    </div>
                    <div className="h-2 rounded-full bg-black/10 overflow-hidden mt-2.5">
                      <div
                        style={{ width: `${Math.round(trace.complexity_score * 100)}%` }}
                        className={`h-full rounded-full ${trace.complexity_score >= 0.5 ? "bg-[#c86442]" : "bg-[#2b4c7e]"}`}
                      />
                    </div>
                  </div>

                  <div className="rounded-xl bg-[#faf8f4] border border-black/10 p-4">
                    <div className="flex justify-between items-center text-[13px] font-semibold">
                      <span>3. Selected Tier &amp; Savings</span>
                      <span className={`px-2.5 py-0.5 rounded-full text-xs ${pillClass(trace.tier)}`}>
                        {trace.tier.toUpperCase()}
                        {trace.fallback_used ? " · FALLBACK" : ""}
                      </span>
                    </div>
                    <div className="font-mono text-xs mt-1.5">
                      Model: {trace.model} · Cost: ${trace.cost_usd.toFixed(5)} ·{" "}
                      <strong className="text-[#1b6b4f]">Saved ${trace.savings_usd.toFixed(5)}</strong>
                    </div>
                  </div>

                  <div className="rounded-xl bg-white border border-black/10 p-4 text-sm text-[#3d3c37]">
                    {trace.content}
                  </div>
                </div>
              )}
            </div>
          </section>
        )}

        {view === "requests" && (
          <section className="rounded-2xl bg-white border border-black/10 p-7">
            <div className="flex flex-wrap items-center justify-between gap-4 mb-5">
              <div>
                <h2 className="font-serif text-2xl">Recent Routed Requests</h2>
                <p className="text-[13.5px] text-[#6f6d65]">Persisted in SQLite with exact baseline savings.</p>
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
                    className={`px-3.5 py-1.5 rounded-full text-xs font-medium border transition cursor-pointer ${
                      tierFilter === f.val
                        ? "bg-[#161614] text-[#faf8f4] border-[#161614]"
                        : "border-black/15 text-[#3d3c37] hover:bg-[#f1ede4]"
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
                  <tr className="border-b border-black/15 text-xs text-[#6f6d65]">
                    <th className="py-3 px-3">Tier</th>
                    <th className="py-3 px-3">Model</th>
                    <th className="py-3 px-3">Prompt</th>
                    <th className="py-3 px-3">p(complex)</th>
                    <th className="py-3 px-3">Latency</th>
                    <th className="py-3 px-3">Cost</th>
                    <th className="py-3 px-3">Saved</th>
                  </tr>
                </thead>
                <tbody>
                  {logs.map((l) => (
                    <tr key={l.request_id} className="border-b border-black/8 hover:bg-[#faf8f4]">
                      <td className="py-3 px-3">
                        <span className={`px-2.5 py-0.5 rounded-full text-xs font-semibold ${pillClass(l.tier)}`}>
                          {l.tier}
                          {l.fallback_used ? " · fallback" : ""}
                        </span>
                      </td>
                      <td className="py-3 px-3 font-mono text-xs">{l.model}</td>
                      <td className="py-3 px-3 max-w-[380px] truncate" title={l.prompt}>
                        {l.prompt}
                      </td>
                      <td className="py-3 px-3 font-mono text-xs">{l.complexity_score.toFixed(2)}</td>
                      <td className="py-3 px-3 font-mono text-xs">{l.latency_ms.toFixed(1)} ms</td>
                      <td className="py-3 px-3 font-mono text-xs">${l.cost_usd.toFixed(5)}</td>
                      <td className="py-3 px-3 font-mono text-xs text-[#1b6b4f]">${l.savings_usd.toFixed(5)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        )}

        {view === "benchmarks" && (
          <div className="space-y-6">
            <section className="rounded-2xl bg-white border border-black/10 p-7">
              <div className="flex flex-wrap items-center justify-between gap-4 mb-5">
                <div>
                  <h2 className="font-serif text-2xl">60-Query Pareto &amp; Concurrent Load Benchmark</h2>
                  <p className="text-[13.5px] text-[#6f6d65]">
                    Reproducible cost, quality, and async throughput metrics.
                  </p>
                </div>
                <button
                  type="button"
                  disabled={loadRunning}
                  onClick={triggerLoadTest}
                  className="inline-flex items-center gap-2 px-5 py-2.5 rounded-full bg-[#161614] text-[#faf8f4] text-sm font-medium hover:bg-[#2c2b28] disabled:opacity-50 cursor-pointer"
                >
                  <Activity className="w-4 h-4" />
                  {loadRunning ? "Running 200 req…" : "Run 200-Req Load Test"}
                </button>
              </div>

              <div className="overflow-x-auto">
                <table className="w-full text-left border-collapse text-[13.5px]">
                  <thead>
                    <tr className="border-b border-black/15 text-xs text-[#6f6d65]">
                      <th className="py-3 px-3">Strategy</th>
                      <th className="py-3 px-3">Cache Hits</th>
                      <th className="py-3 px-3">Fast</th>
                      <th className="py-3 px-3">Frontier</th>
                      <th className="py-3 px-3">Avg Quality</th>
                      <th className="py-3 px-3">$/1k Req</th>
                      <th className="py-3 px-3">Savings</th>
                      <th className="py-3 px-3">p50 ms</th>
                    </tr>
                  </thead>
                  <tbody>
                    {benchmarks.map((b) => (
                      <tr key={b.strategy} className="border-b border-black/8">
                        <td className="py-3 px-3 font-semibold">{b.strategy}</td>
                        <td className="py-3 px-3 font-mono">{b.cache_hits}</td>
                        <td className="py-3 px-3 font-mono">{b.fast_routes}</td>
                        <td className="py-3 px-3 font-mono">{b.frontier_routes}</td>
                        <td className="py-3 px-3 font-mono">{(b.avg_quality * 100).toFixed(1)}%</td>
                        <td className="py-3 px-3 font-mono">${b.cost_per_1k_usd.toFixed(2)}</td>
                        <td className="py-3 px-3 font-mono text-[#1b6b4f]">
                          {b.cost_reduction_pct > 0 ? `-${b.cost_reduction_pct.toFixed(1)}%` : "0.0%"}
                        </td>
                        <td className="py-3 px-3 font-mono">{b.p50_latency_ms.toFixed(1)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              {loadResult && (
                <div className="mt-4 rounded-xl bg-[#faf8f4] border border-black/10 p-4 font-mono text-[13px]">
                  <strong className="text-[#1b6b4f]">{loadResult.throughput_rps} req/s</strong> ({loadResult.total_requests}{" "}
                  reqs @ concurrency {loadResult.concurrency} in {loadResult.wall_time_s}s) · Cache hit{" "}
                  {(loadResult.cache_hit_rate * 100).toFixed(1)}% · Proxy overhead: p50={loadResult.proxy_p50_ms}ms · p95=
                  {loadResult.proxy_p95_ms}ms · p99={loadResult.proxy_p99_ms}ms
                </div>
              )}
            </section>

            <section className="rounded-2xl bg-[#f1ede4] p-7">
              <div className="flex items-center justify-between mb-4">
                <div>
                  <h2 className="font-serif text-2xl">Prometheus Exposition</h2>
                  <p className="text-[13px] text-[#6f6d65]">
                    Live metrics served at <code className="font-mono">GET /metrics</code>.
                  </p>
                </div>
                <a
                  href="/metrics"
                  target="_blank"
                  rel="noreferrer"
                  className="inline-flex items-center gap-1.5 px-4 py-2 rounded-full bg-white border border-black/15 text-xs font-medium hover:bg-[#faf8f4]"
                >
                  Open /metrics <ExternalLink className="w-3.5 h-3.5" />
                </a>
              </div>
              <pre className="rounded-xl bg-[#faf8f4] border border-black/10 p-4 font-mono text-xs overflow-x-auto max-h-[260px]">
                {promText || "Loading metrics…"}
              </pre>
            </section>
          </div>
        )}
      </main>
    </div>
  );
}

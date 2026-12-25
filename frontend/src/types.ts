export interface MetricsPayload {
  metrics: {
    total_requests: number;
    cache_hits: number;
    cache_hit_rate: number;
    fast_routes: number;
    frontier_routes: number;
    fallbacks: number;
    total_cost_usd: number;
    baseline_cost_usd: number;
    total_savings_usd: number;
    cost_reduction_pct: number;
    p50_latency_ms: number;
    p95_latency_ms: number;
  };
  cache_entries: number;
  embedder: string;
  router_metrics: {
    cv_folds: number;
    training_samples: number;
    accuracy: number;
    f1: number;
    roc_auc: number;
  };
  breakers: Array<{
    provider: string;
    state: "closed" | "open" | "half_open";
    failure_count: number;
    failure_threshold: number;
    last_error?: string | null;
  }>;
}

export interface RequestLog {
  request_id: string;
  prompt: string;
  tier: "cache" | "fast" | "frontier";
  model: string;
  cache_hit: boolean;
  cache_similarity: number;
  fallback_used: boolean;
  complexity_score: number;
  latency_ms: number;
  cost_usd: number;
  savings_usd: number;
}

export interface BenchmarkSummary {
  strategy: string;
  total_queries: number;
  cache_hits: number;
  fast_routes: number;
  frontier_routes: number;
  avg_quality: number;
  cost_per_1k_usd: number;
  cost_reduction_pct: number;
  p50_latency_ms: number;
  p95_latency_ms: number;
}

export interface CompletionResult {
  request_id: string;
  content: string;
  tier: "cache" | "fast" | "frontier";
  model: string;
  cache_hit: boolean;
  cache_similarity: number;
  fallback_used: boolean;
  complexity_score: number;
  latency_ms: number;
  cost_usd: number;
  savings_usd: number;
}

export interface LoadTestResult {
  total_requests: number;
  concurrency: number;
  wall_time_s: number;
  throughput_rps: number;
  cache_hit_rate: number;
  proxy_p50_ms: number;
  proxy_p95_ms: number;
  proxy_p99_ms: number;
}

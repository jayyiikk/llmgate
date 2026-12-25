from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import FeatureUnion, Pipeline

from llmgate.domain.models import RouteDecision, Tier

# Labeled training corpus: (prompt, label) where 0 = fast/simple, 1 = frontier/complex
TRAINING_CORPUS: list[tuple[str, int]] = [
    # --- Class 0: Simple / Routine (60 samples) ---
    ("What is the default port for PostgreSQL?", 0),
    ("What is the default port for Redis?", 0),
    ("What is the default port for MySQL?", 0),
    ("What is the default port for HTTP and HTTPS?", 0),
    ("What is the difference between HTTP 401 and HTTP 403?", 0),
    ("What HTTP status code indicates Too Many Requests?", 0),
    ("What HTTP status code means Not Found?", 0),
    ("What is the difference between PUT and PATCH?", 0),
    ("Define idempotency in API design in two sentences.", 0),
    ("Define rate limiting in one sentence.", 0),
    ("Define cold start in serverless functions.", 0),
    ("What is a webhook?", 0),
    ("What is a REST API? Summarize in one sentence.", 0),
    ("What does CRUD stand for in web development?", 0),
    ("What is JSON Web Token used for?", 0),
    ("Why does HTTPS use TLS? Summarize in one sentence.", 0),
    ("What is DNS used for?", 0),
    ("What does CORS stand for?", 0),
    ("Define latency vs throughput in one sentence.", 0),
    ("What is a foreign key in SQL?", 0),
    ("Translate 'Order confirmed and shipping soon' into Spanish.", 0),
    ("Translate 'Payment failed, please retry' into French.", 0),
    ("Translate 'Thank you for contacting support' into German.", 0),
    ("Translate 'Your package has been delivered' into Italian.", 0),
    ("Translate 'Password updated successfully' into Portuguese.", 0),
    ("Classify sentiment (positive, neutral, negative): Delivery arrived two days early!", 0),
    ("Classify sentiment (positive, neutral, negative): App crashes when exporting CSV.", 0),
    ("Classify sentiment (positive, neutral, negative): Package arrived on schedule.", 0),
    ("Classify this support ticket as billing, bug, or feature: My invoice PDF is blank.", 0),
    ("Classify this support ticket as billing, bug, or feature: Add dark mode to settings.", 0),
    ("Classify this ticket as urgent or normal: Cannot log into dashboard.", 0),
    ("Extract the email and company name from: Reach Sarah at sarah@acme.io from Acme Corp.", 0),
    ("Extract the date and amount from: Paid $149.00 on 2026-10-12.", 0),
    ("Extract the SKU from: Replacement needed for SKU-KEYBOARD immediately.", 0),
    ("Extract phone number from: Call us at 555-0199 during business hours.", 0),
    ("Extract city and country from: Shipped to Berlin, Germany.", 0),
    ("How do I reset my account password?", 0),
    ("What are your customer support hours?", 0),
    ("Where can I download my monthly invoice?", 0),
    ("How do I cancel my subscription?", 0),
    ("How do I update my billing credit card?", 0),
    ("Hello, what can you help me with?", 0),
    ("Thanks for the quick help!", 0),
    ("List three common HTTP methods.", 0),
    ("Convert 100 USD to cents.", 0),
    ("Format 2026-10-12 as Month Day, Year.", 0),
    ("Give me a short synonym for 'reliable'.", 0),
    ("What is the capital of France?", 0),
    ("What does YAML stand for?", 0),
    ("What does JSON stand for?", 0),
    ("Summarize in one sentence what Docker is.", 0),
    ("Summarize in one sentence what Git is.", 0),
    ("What is a primary key in a database?", 0),
    ("What is an environment variable?", 0),
    ("How do I check my Python version?", 0),
    ("What command lists files in Linux?", 0),
    ("What is a boolean data type?", 0),
    ("Define caching in one sentence.", 0),
    ("What is a reverse proxy?", 0),
    ("What is the difference between HTTP and HTTPS?", 0),
    # --- Class 1: Complex / Frontier (60 samples) ---
    ("Architect a distributed rate limiter across 3 regions with Redis sharding and explain the consistency tradeoffs.", 1),
    ("Debug this deadlock in Python asyncio where two coroutines acquire locks in opposite order: ```python\nasync def a(): ...\n```", 1),
    ("Design a system design for a multi-tenant event-driven billing pipeline with idempotent retries and audit logs.", 1),
    ("Perform a security audit on an LLM agent with SQL execution tools and list concrete mitigations for prompt injection.", 1),
    ("Prove the time complexity of Dijkstra's algorithm with a binary heap vs Fibonacci heap step-by-step.", 1),
    ("Optimize this slow SQL query with 50M rows and explain the composite index strategy: SELECT user_id, SUM(amount) FROM ledger GROUP BY user_id", 1),
    ("Compare and contrast CQRS with event sourcing vs a modular monolith for a high-throughput fintech ledger.", 1),
    ("Write production-ready Python code for a token bucket rate limiter with unit tests and edge cases handled.", 1),
    ("Derive the backpropagation gradient for cross-entropy loss with softmax step-by-step.", 1),
    ("Refactor this legacy monolith into hexagonal architecture with ports and adapters and explain dependency boundaries.", 1),
    ("Analyze the root cause of memory leaks in long-running FastAPI workers using async SQLAlchemy sessions.", 1),
    ("Solve the knapsack problem using dynamic programming, explain space optimization to O(W), and write tests.", 1),
    ("Design a distributed consensus protocol comparison between Raft and Paxos under network partitions.", 1),
    ("Perform a security audit of OAuth2 PKCE flow for single-page apps and identify token exfiltration vectors.", 1),
    ("Architect a low-latency semantic caching layer with TTL eviction and entity guards for production LLM gateways.", 1),
    ("Optimize a PyTorch training loop with gradient accumulation, mixed precision, and deterministic seeding.", 1),
    ("Debug a subtle race condition in a multi-worker job queue where duplicate payments are triggered on timeout.", 1),
    ("Compare and contrast HNSW vs IVF-PQ vector indexing tradeoffs for 10M embeddings under strict p95 latency constraints.", 1),
    ("Design a fault-tolerant Kafka consumer group architecture with exactly-once semantics and dead-letter queues.", 1),
    ("Implement a thread-safe LRU cache in Python with O(1) get and put and write edge-case unit tests.", 1),
    ("Explain the CAP and PACELC theorems with concrete examples from DynamoDB, Spanner, and Cassandra.", 1),
    ("Audit this smart contract / API authorization middleware for privilege escalation and replay attacks.", 1),
    ("Derive Bayes' theorem for continuous distributions and apply it to online A/B test stopping criteria.", 1),
    ("Design a zero-downtime PostgreSQL schema migration strategy for a 500GB table under heavy write traffic.", 1),
    ("Optimize a Spark join suffering from severe key skew using salting and broadcast strategies.", 1),
    ("Write a custom asyncio semaphore with fair FIFO queueing and cancellation safety plus pytest tests.", 1),
    ("Analyze why an LLM RAG pipeline suffers from lost-in-the-middle recall degradation and design a reranking fix.", 1),
    ("Compare gRPC vs GraphQL vs REST for internal microservice communication under strict tail-latency SLAs.", 1),
    ("Design an observability architecture combining OpenTelemetry traces, Prometheus metrics, and structured logs.", 1),
    ("Debug a memory fragmentation issue in a high-throughput Rust/Python FFI worker pool.", 1),
    ("Formulate a multi-armed bandit algorithm (Thompson Sampling vs UCB) for online LLM model routing.", 1),
    ("Design a secure sandbox for executing untrusted LLM-generated Python code using seccomp and cgroups.", 1),
    ("Explain MVCC snapshot isolation vs serializable snapshot isolation in PostgreSQL with write-skew anomalies.", 1),
    ("Refactor a tightly coupled 2,000-line service into clean domain entities, use cases, and repository ports.", 1),
    ("Build a reproducible MLOps training and drift-detection pipeline with data-leakage prevention checks.", 1),
    ("Prove why consistent hashing with virtual nodes minimizes key movement during cluster scaling.", 1),
    ("Design an active-active multi-region failover strategy for a stateful payment processing service.", 1),
    ("Optimize transformer KV-cache memory usage using PagedAttention and grouped-query attention tradeoffs.", 1),
    ("Debug why HTTP/2 head-of-line blocking degrades p99 latency under packet loss compared to QUIC/HTTP3.", 1),
    ("Write a SQL window function query to compute rolling 30-day cohort retention and explain its execution plan.", 1),
    ("Compare LoRA, QLoRA, and full fine-tuning memory footprints and convergence tradeoffs for 7B models.", 1),
    ("Design a real-time fraud detection feature store handling streaming aggregations within 20ms p99.", 1),
    ("Analyze a distributed lock implementation using Redis Redlock and critique its clock-drift assumptions.", 1),
    ("Derive the mathematical relationship between L2 regularization and a Gaussian prior on weights.", 1),
    ("Implement an exponential backoff retry policy with full jitter and circuit breaking in async Python.", 1),
    ("Design a vector + BM25 hybrid search pipeline using Reciprocal Rank Fusion and evaluate NDCG@10.", 1),
    ("Debug a subtle Unicode normalization bug causing bypasses in a prompt-injection guardrail filter.", 1),
    ("Architect a multi-agent workflow with deterministic replay checkpoints and human-in-the-loop approval gates.", 1),
    ("Compare B-Tree vs LSM-Tree storage engines on write amplification, read amplification, and space amplification.", 1),
    ("Write a production-ready webhook signature verifier with constant-time comparison and replay window checks.", 1),
    ("Explain how speculative decoding accelerates LLM inference without changing the output distribution.", 1),
    ("Design a CI regression gate for tool-calling agents measuring trajectory accuracy, argument validity, and latency.", 1),
    ("Optimize a slow GraphQL N+1 query storm using DataLoader batching and query depth limits.", 1),
    ("Prove that quicksort has O(n log n) expected time complexity using indicator random variables.", 1),
    ("Analyze the tradeoffs between optimistic and pessimistic concurrency control in high-contention inventory tables.", 1),
    ("Debug a TLS certificate pinning failure behind a corporate reverse proxy and propose a safe rollout plan.", 1),
    ("Design a privacy-preserving PII redaction pipeline before sending enterprise logs to third-party LLMs.", 1),
    ("Implement a streaming Server-Sent Events proxy in Starlette that handles client disconnects cleanly.", 1),
    ("Compare shadow deployments, canary releases, and blue-green rollouts for ML model serving.", 1),
    ("Derive the optimal threshold on a precision-recall curve given asymmetric false-positive vs false-negative costs.", 1),
]

CODE_RE = re.compile(r"```|def\s+\w+|class\s+\w+|SELECT\s+.+\s+FROM|\bO\([nW1]", re.IGNORECASE)
TECH_DEPTH_RE = re.compile(
    r"\b(architect|distributed|tradeoff|deadlock|race condition|sharding|consensus|audit|prove|derive|optimize|refactor|debug|migration|isolation|complexity|latency|p95|p99|throughput)\b",
    re.IGNORECASE,
)


class StructuralFeatures(BaseEstimator, TransformerMixin):
    """Domain-engineered numeric features extracted from prompts."""

    def fit(self, X: Any, y: Any = None) -> "StructuralFeatures":
        return self

    def transform(self, X: list[str]) -> np.ndarray:
        feats = []
        for text in X:
            words = text.split()
            n_words = len(words)
            n_chars = len(text)
            has_code = 1.0 if CODE_RE.search(text) else 0.0
            depth_hits = float(len(TECH_DEPTH_RE.findall(text)))
            n_lines = float(text.count("\n") + 1)
            avg_word_len = (sum(len(w) for w in words) / max(n_words, 1)) / 10.0
            feats.append([n_words / 50.0, n_chars / 300.0, has_code, depth_hits / 3.0, n_lines / 5.0, avg_word_len])
        return np.asarray(feats, dtype=np.float64)


@dataclass
class RouterMetrics:
    cv_folds: int
    training_samples: int
    accuracy: float
    f1: float
    roc_auc: float


class MLComplexityRouter:
    """Trained scikit-learn TF-IDF + structural-feature LogisticRegression router."""

    def __init__(self, frontier_threshold: float = 0.50) -> None:
        self.frontier_threshold = frontier_threshold
        self._pipeline = Pipeline(
            [
                (
                    "features",
                    FeatureUnion(
                        [
                            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_features=1200, sublinear_tf=True)),
                            ("struct", StructuralFeatures()),
                        ]
                    ),
                ),
                ("clf", LogisticRegression(C=2.5, max_iter=500, random_state=42)),
            ]
        )
        self.metrics: RouterMetrics = self._train_and_evaluate()

    def _train_and_evaluate(self) -> RouterMetrics:
        texts = [t for t, _ in TRAINING_CORPUS]
        labels = np.asarray([y for _, y in TRAINING_CORPUS], dtype=np.int32)
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        scores = cross_validate(
            self._pipeline,
            texts,
            labels,
            cv=cv,
            scoring=("accuracy", "f1", "roc_auc"),
        )
        self._pipeline.fit(texts, labels)
        return RouterMetrics(
            cv_folds=5,
            training_samples=len(texts),
            accuracy=round(float(np.mean(scores["test_accuracy"])), 4),
            f1=round(float(np.mean(scores["test_f1"])), 4),
            roc_auc=round(float(np.mean(scores["test_roc_auc"])), 4),
        )

    def route(self, prompt: str, system_prompt: str = "", force_tier: Tier | None = None) -> RouteDecision:
        if force_tier in (Tier.FAST, Tier.FRONTIER):
            return RouteDecision(
                tier=force_tier,
                complexity_score=1.0 if force_tier == Tier.FRONTIER else 0.0,
                signals=[f"forced:{force_tier.value}"],
                reason=f"Caller forced tier '{force_tier.value}'",
            )

        text = f"{system_prompt}\n{prompt}".strip()
        p_complex = float(self._pipeline.predict_proba([text])[0][1])
        score = round(p_complex, 4)
        signals = [f"ml_prob={score:.2f}"]
        if CODE_RE.search(text):
            signals.append("code_or_formula")
        depth = TECH_DEPTH_RE.findall(text)
        if depth:
            signals.extend(sorted({d.lower() for d in depth})[:3])

        tier = Tier.FRONTIER if score >= self.frontier_threshold else Tier.FAST
        return RouteDecision(
            tier=tier,
            complexity_score=score,
            signals=signals,
            reason=f"ML p(complex)={score:.2f} {'>=' if tier == Tier.FRONTIER else '<'} {self.frontier_threshold:.2f} -> {tier.value}",
        )


# Backward-compatible alias
ComplexityRouter = MLComplexityRouter

from __future__ import annotations

import re

from llmgate.domain.models import RouteDecision, Tier

COMPLEX_PATTERNS: list[tuple[str, re.Pattern[str], float]] = [
    ("code_block", re.compile(r"```|def\s+\w+|class\s+\w+|SELECT\s+.+\s+FROM", re.IGNORECASE), 0.35),
    ("architecture_design", re.compile(r"\b(architect|distributed|system design|tradeoff|microservice|consensus|sharding|deadlock|cqrs|event sourcing|hexagonal)\b", re.IGNORECASE), 0.35),
    ("deep_reasoning", re.compile(r"\b(prove|derive|step[- ]by[- ]step|compare and contrast|root cause|debug|optimize|refactor|security audit|race condition|memory leak)\b", re.IGNORECASE), 0.32),
    ("math_algorithm", re.compile(r"\b(big[- ]o|time complexity|dynamic programming|bayes|theorem|eigenvalue|gradient|integral|pytorch|hnsw|ivf-pq)\b", re.IGNORECASE), 0.32),
    ("multi_constraint", re.compile(r"\b(must also|at least \d|constraints|edge cases|production[- ]ready|write tests)\b", re.IGNORECASE), 0.22),
]

SIMPLE_PATTERNS: list[tuple[str, re.Pattern[str], float]] = [
    ("simple_lookup", re.compile(r"^(what is|who is|define|translate|summarize in one sentence|classify|extract)\b", re.IGNORECASE), -0.18),
    ("greeting_faq", re.compile(r"^(hi|hello|thanks|how do i reset|what are your hours)\b", re.IGNORECASE), -0.22),
]


class ComplexityRouter:
    """Fast (<1ms) deterministic prompt complexity classifier."""

    def __init__(self, frontier_threshold: float = 0.45) -> None:
        self.frontier_threshold = frontier_threshold

    def route(self, prompt: str, system_prompt: str = "", force_tier: Tier | None = None) -> RouteDecision:
        if force_tier in (Tier.FAST, Tier.FRONTIER):
            return RouteDecision(
                tier=force_tier,
                complexity_score=1.0 if force_tier == Tier.FRONTIER else 0.0,
                signals=[f"forced:{force_tier.value}"],
                reason=f"Caller forced tier '{force_tier.value}'",
            )

        text = f"{system_prompt}\n{prompt}".strip()
        words = text.split()
        score = 0.15
        signals: list[str] = []

        if len(words) > 120:
            score += 0.30
            signals.append(f"long_prompt({len(words)}w)")
        elif len(words) > 55:
            score += 0.15
            signals.append(f"medium_prompt({len(words)}w)")

        for label, pattern, weight in COMPLEX_PATTERNS:
            if pattern.search(text):
                score += weight
                signals.append(label)

        for label, pattern, weight in SIMPLE_PATTERNS:
            if pattern.search(prompt.strip()):
                score += weight
                signals.append(label)

        score = round(max(0.0, min(1.0, score)), 4)
        if score >= self.frontier_threshold:
            return RouteDecision(
                tier=Tier.FRONTIER,
                complexity_score=score,
                signals=signals,
                reason=f"Score {score:.2f} >= {self.frontier_threshold:.2f} -> frontier tier",
            )
        return RouteDecision(
            tier=Tier.FAST,
            complexity_score=score,
            signals=signals,
            reason=f"Score {score:.2f} < {self.frontier_threshold:.2f} -> fast tier",
        )

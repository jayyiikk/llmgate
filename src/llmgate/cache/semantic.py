from __future__ import annotations

import json
import math
import re
import sqlite3
import time
import uuid
from collections import Counter
from pathlib import Path

from llmgate.domain.models import CacheEntry

STOPWORDS = frozenset(
    {
        "a", "an", "the", "is", "are", "was", "were", "to", "of", "in", "on", "for",
        "with", "and", "or", "can", "you", "me", "my", "please", "tell", "what", "how",
        "do", "does", "i", "it", "this", "that", "be", "about", "give", "explain",
    }
)
ENTITY_GUARD_RE = re.compile(r"\b(?:\d+(?:\.\d+)?|[A-Z]{2,}-\d+|ORD-\d+|SKU-[A-Z]+)\b")

CACHE_SCHEMA = """
CREATE TABLE IF NOT EXISTS semantic_cache (
    cache_id TEXT PRIMARY KEY,
    prompt TEXT NOT NULL,
    entities_key TEXT NOT NULL,
    vector_json TEXT NOT NULL,
    response TEXT NOT NULL,
    model TEXT NOT NULL,
    created_at REAL NOT NULL,
    ttl_s REAL NOT NULL
);
"""


def _extract_entities_key(text: str) -> str:
    """Prevent semantic false-hits when prompts differ in IDs or numbers."""
    found = sorted(set(ENTITY_GUARD_RE.findall(text)))
    return "|".join(found)


def _embed_text(text: str) -> dict[str, float]:
    """Lightweight normalized word + char-trigram vector (zero ML runtime overhead)."""
    cleaned = re.sub(r"[^a-z0-9\s]", " ", text.lower())
    tokens = [t for t in cleaned.split() if t and t not in STOPWORDS]
    if not tokens:
        tokens = cleaned.split()

    counts: Counter[str] = Counter()
    for tok in tokens:
        counts[f"w:{tok}"] += 2.0
        padded = f"_{tok}_"
        for i in range(max(0, len(padded) - 2)):
            counts[f"c:{padded[i:i+3]}"] += 0.5

    norm = math.sqrt(sum(v * v for v in counts.values())) or 1.0
    return {k: round(v / norm, 5) for k, v in counts.items()}


def _cosine(a: dict[str, float], b: dict[str, float]) -> float:
    if len(a) > len(b):
        a, b = b, a
    return sum(v * b[k] for k, v in a.items() if k in b)


class SemanticCache:
    """SQLite-backed semantic response cache with entity guard and TTL expiry."""

    def __init__(
        self,
        db_path: Path = Path("data/llmgate.db"),
        similarity_threshold: float = 0.80,
        default_ttl_s: float = 3600.0,
    ) -> None:
        self.db_path = db_path
        self.similarity_threshold = similarity_threshold
        self.default_ttl_s = default_ttl_s
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.executescript(CACHE_SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def lookup(self, prompt: str) -> CacheEntry | None:
        now = time.time()
        ent_key = _extract_entities_key(prompt)
        q_vec = _embed_text(prompt)

        with self._connect() as conn:
            rows = conn.execute(
                "SELECT cache_id, prompt, vector_json, response, model, created_at, ttl_s "
                "FROM semantic_cache WHERE entities_key = ?",
                (ent_key,),
            ).fetchall()

        best_entry: CacheEntry | None = None
        best_sim = 0.0
        for row in rows:
            if now - row["created_at"] > row["ttl_s"]:
                continue
            vec = json.loads(row["vector_json"])
            sim = _cosine(q_vec, vec)
            if sim >= self.similarity_threshold and sim > best_sim:
                best_sim = sim
                best_entry = CacheEntry(
                    cache_id=row["cache_id"],
                    prompt=row["prompt"],
                    response=row["response"],
                    model=row["model"],
                    similarity=round(sim, 4),
                    created_at=row["created_at"],
                )
        return best_entry

    def put(self, prompt: str, response: str, model: str, ttl_s: float | None = None) -> str:
        cache_id = uuid.uuid4().hex[:10]
        ent_key = _extract_entities_key(prompt)
        vec_json = json.dumps(_embed_text(prompt))
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO semantic_cache (cache_id, prompt, entities_key, vector_json, response, model, created_at, ttl_s) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (cache_id, prompt, ent_key, vec_json, response, model, time.time(), ttl_s or self.default_ttl_s),
            )
        return cache_id

    def count(self) -> int:
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS c FROM semantic_cache").fetchone()
        return int(row["c"]) if row else 0

    def clear(self) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM semantic_cache")

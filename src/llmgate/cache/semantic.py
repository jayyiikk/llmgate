from __future__ import annotations

from contextlib import closing
import json
import os
import re
import sqlite3
import time
import uuid
from pathlib import Path
from typing import Protocol

import httpx
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from llmgate.domain.models import CacheEntry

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
    last_accessed_at REAL NOT NULL,
    ttl_s REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_cache_ent ON semantic_cache(entities_key);
CREATE INDEX IF NOT EXISTS idx_cache_lru ON semantic_cache(last_accessed_at ASC);
"""


class EmbeddingPort(Protocol):
    name: str

    def embed(self, text: str) -> np.ndarray:
        ...


class LocalDenseEmbedder:
    """Offline dense vector embedder (TF-IDF + TruncatedSVD LSA) using numpy/scikit-learn."""

    name = "local-lsa-64d"

    def __init__(self, n_components: int = 48) -> None:
        from llmgate.routing.classifier import TRAINING_CORPUS

        corpus = [t for t, _ in TRAINING_CORPUS]
        self._tfidf = TfidfVectorizer(
            ngram_range=(1, 2),
            stop_words="english",
            sublinear_tf=True,
            max_features=1500,
        )
        mat = self._tfidf.fit_transform(corpus)
        k = min(n_components, mat.shape[1] - 1, mat.shape[0] - 1)
        self._svd = TruncatedSVD(n_components=max(8, k), random_state=42)
        self._svd.fit(mat)

    def embed(self, text: str) -> np.ndarray:
        tfidf_vec = self._tfidf.transform([text])
        dense = self._svd.transform(tfidf_vec)[0].astype(np.float32)
        norm = float(np.linalg.norm(dense))
        return dense / norm if norm > 1e-8 else dense


class GeminiEmbedder:
    """Google AI Studio dense embedding adapter (text-embedding-004)."""

    name = "gemini-text-embedding-004"

    def __init__(self, api_key: str | None = None, model: str = "text-embedding-004") -> None:
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY", "")
        self.model = model
        if not self.api_key:
            raise ValueError("GEMINI_API_KEY is required for GeminiEmbedder")

    def embed(self, text: str) -> np.ndarray:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:embedContent?key={self.api_key}"
        resp = httpx.post(url, json={"content": {"parts": [{"text": text}]}}, timeout=15.0)
        resp.raise_for_status()
        vals = np.asarray(resp.json()["embedding"]["values"], dtype=np.float32)
        norm = float(np.linalg.norm(vals))
        return vals / norm if norm > 1e-8 else vals


class OllamaEmbedder:
    """Local Ollama embedding adapter (nomic-embed-text)."""

    name = "ollama-nomic-embed-text"

    def __init__(self, model: str = "nomic-embed-text", base_url: str | None = None) -> None:
        self.model = model
        self.base_url = (base_url or os.environ.get("OLLAMA_HOST") or "http://localhost:11434").rstrip("/")

    def embed(self, text: str) -> np.ndarray:
        resp = httpx.post(f"{self.base_url}/api/embeddings", json={"model": self.model, "prompt": text}, timeout=15.0)
        resp.raise_for_status()
        vals = np.asarray(resp.json()["embedding"], dtype=np.float32)
        norm = float(np.linalg.norm(vals))
        return vals / norm if norm > 1e-8 else vals


def _extract_entities_key(text: str) -> str:
    found = sorted(set(ENTITY_GUARD_RE.findall(text)))
    return "|".join(found)


class SemanticCache:
    """SQLite-backed dense-vector semantic cache with entity guard, TTL, and bounded LRU eviction."""

    def __init__(
        self,
        db_path: Path = Path("data/llmgate.db"),
        similarity_threshold: float = 0.80,
        default_ttl_s: float = 3600.0,
        max_entries: int = 2000,
        embedder: EmbeddingPort | None = None,
    ) -> None:
        self.db_path = db_path
        self.similarity_threshold = similarity_threshold
        self.default_ttl_s = default_ttl_s
        self.max_entries = max_entries
        self.embedder = embedder or LocalDenseEmbedder()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as conn:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.executescript(CACHE_SCHEMA)
            conn.commit()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=10.0)
        conn.row_factory = sqlite3.Row
        return conn

    def lookup(self, prompt: str) -> CacheEntry | None:
        now = time.time()
        ent_key = _extract_entities_key(prompt)
        q_vec = self.embedder.embed(prompt)
        if float(np.linalg.norm(q_vec)) < 1e-8:
            return None

        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT cache_id, prompt, vector_json, response, model, created_at, ttl_s "
                "FROM semantic_cache WHERE entities_key = ?",
                (ent_key,),
            ).fetchall()

        valid_rows = [r for r in rows if now - r["created_at"] <= r["ttl_s"]]
        if not valid_rows:
            return None

        # Vectorized numpy dot-product similarity across all candidate entries
        mat = np.asarray([json.loads(r["vector_json"]) for r in valid_rows], dtype=np.float32)
        if mat.shape[1] != q_vec.shape[0]:
            return None
        sims = mat @ q_vec
        best_idx = int(np.argmax(sims))
        best_sim = float(sims[best_idx])
        if best_sim < self.similarity_threshold:
            return None

        hit_row = valid_rows[best_idx]
        with closing(self._connect()) as conn:
            conn.execute(
                "UPDATE semantic_cache SET last_accessed_at = ? WHERE cache_id = ?",
                (now, hit_row["cache_id"]),
            )
            conn.commit()
        return CacheEntry(
            cache_id=hit_row["cache_id"],
            prompt=hit_row["prompt"],
            response=hit_row["response"],
            model=hit_row["model"],
            similarity=round(best_sim, 4),
            created_at=hit_row["created_at"],
        )

    def put(self, prompt: str, response: str, model: str, ttl_s: float | None = None) -> str:
        now = time.time()
        cache_id = uuid.uuid4().hex[:10]
        ent_key = _extract_entities_key(prompt)
        vec = [round(float(x), 5) for x in self.embedder.embed(prompt)]
        with closing(self._connect()) as conn:
            conn.execute(
                "INSERT INTO semantic_cache "
                "(cache_id, prompt, entities_key, vector_json, response, model, created_at, last_accessed_at, ttl_s) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (cache_id, prompt, ent_key, json.dumps(vec), response, model, now, now, ttl_s or self.default_ttl_s),
            )
            # Enforce bounded LRU eviction
            count_row = conn.execute("SELECT COUNT(*) AS c FROM semantic_cache").fetchone()
            excess = int(count_row["c"]) - self.max_entries
            if excess > 0:
                conn.execute(
                    "DELETE FROM semantic_cache WHERE cache_id IN ("
                    "SELECT cache_id FROM semantic_cache ORDER BY last_accessed_at ASC LIMIT ?)",
                    (excess,),
                )
            conn.commit()
        return cache_id

    def count(self) -> int:
        with closing(self._connect()) as conn:
            row = conn.execute("SELECT COUNT(*) AS c FROM semantic_cache").fetchone()
        return int(row["c"]) if row else 0

    def clear(self) -> None:
        with closing(self._connect()) as conn:
            conn.execute("DELETE FROM semantic_cache")
            conn.commit()

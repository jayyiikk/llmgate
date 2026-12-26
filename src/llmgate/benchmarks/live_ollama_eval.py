from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd

from llmgate.benchmarks.real_dataset import build_real_router_pipeline, build_real_splits

NUM_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def _extract_gsm8k_answer(answer_text: str) -> str | None:
    if "####" in answer_text:
        tail = answer_text.split("####")[-1].strip()
        m = NUM_RE.search(tail)
        if m:
            return m.group(0).replace(",", "")
    nums = NUM_RE.findall(answer_text)
    return nums[-1].replace(",", "") if nums else None


def _call_ollama(base_url: str, model: str, prompt: str, max_tokens: int = 160) -> tuple[str, float, int]:
    t0 = time.perf_counter()
    with httpx.Client(timeout=45.0) as client:
        r = client.post(
            f"{base_url.rstrip('/')}/api/chat",
            json={
                "model": model,
                "stream": False,
                "options": {"temperature": 0.0, "num_predict": max_tokens},
                "messages": [{"role": "user", "content": prompt}],
            },
        )
        r.raise_for_status()
        data = r.json()
    dt_ms = (time.perf_counter() - t0) * 1000.0
    content = str(data["message"]["content"])
    eval_tokens = int(data.get("eval_count", len(content.split())))
    return content, dt_ms, eval_tokens


def run_live_ollama_routing_eval(
    raw_dir: Path,
    report_out: Path,
    fast_model: str = "qwen2.5:0.5b",
    strong_model: str = "llama3.2:1b",
    base_url: str = "http://127.0.0.1:11434",
    n_gsm8k: int = 20,
    n_dolly: int = 20,
    seed: int = 42,
) -> dict[str, Any]:
    """Live local Ollama evaluation comparing Always-Strong vs. Always-Fast vs. LLMGate ML Router
    on real held-out GSM8K math word problems and Dolly-15k routine prompts.
    """
    train_df, test_df = build_real_splits(raw_dir, seed=seed)
    router = build_real_router_pipeline().fit(train_df["prompt"].tolist(), train_df["label"].to_numpy(dtype=np.int32))

    gsm_slice = test_df[test_df["category"] == "gsm8k_math"].sample(n=n_gsm8k, random_state=seed).reset_index(drop=True)
    dolly_slice = test_df[test_df["label"] == 0].sample(n=n_dolly, random_state=seed).reset_index(drop=True)
    eval_df = pd.concat([gsm_slice, dolly_slice], ignore_index=True)

    probs = router.predict_proba(eval_df["prompt"].tolist())[:, 1]
    routed_strong = probs >= 0.50

    # Prepare prompts and gold answers once
    prompts_sent: list[str] = []
    max_toks_list: list[int] = []
    is_gsm_list: list[bool] = []
    gold_nums: list[str | None] = []
    for _, row in eval_df.iterrows():
        is_gsm = row["category"] == "gsm8k_math"
        is_gsm_list.append(is_gsm)
        prompt = str(row["prompt"])
        if is_gsm:
            prompts_sent.append(f"Solve step by step and end with 'FINAL: <number>'.\n\n{prompt}")
            max_toks_list.append(160)
            gold_nums.append(_extract_gsm8k_answer(str(row["reference_response"])))
        else:
            prompts_sent.append(f"Answer concisely in 1-2 sentences.\n\n{prompt}")
            max_toks_list.append(64)
            gold_nums.append(None)

    # Pass 1: Run all prompts on fast_model (avoids unloading/reloading weights per prompt)
    fast_res = [_call_ollama(base_url, fast_model, p, max_tokens=mt) for p, mt in zip(prompts_sent, max_toks_list)]
    # Pass 2: Run all prompts on strong_model (single model load)
    strong_res = [_call_ollama(base_url, strong_model, p, max_tokens=mt) for p, mt in zip(prompts_sent, max_toks_list)]

    fast_lats, strong_lats, gate_lats = [], [], []
    fast_toks, strong_toks, gate_toks = 0, 0, 0
    fast_gsm_ok, strong_gsm_ok, gate_gsm_ok = 0, 0, 0

    for idx, (is_gsm, gold_num, (f_txt, f_ms, f_tk), (s_txt, s_ms, s_tk)) in enumerate(
        zip(is_gsm_list, gold_nums, fast_res, strong_res)
    ):
        fast_lats.append(f_ms)
        strong_lats.append(s_ms)
        fast_toks += f_tk
        strong_toks += s_tk

        use_strong = bool(routed_strong[idx])
        gate_lats.append(s_ms if use_strong else f_ms)
        gate_toks += s_tk if use_strong else f_tk

        if is_gsm and gold_num is not None:
            f_ans = _extract_gsm8k_answer(f_txt)
            s_ans = _extract_gsm8k_answer(s_txt)
            if f_ans == gold_num:
                fast_gsm_ok += 1
            if s_ans == gold_num:
                strong_gsm_ok += 1
            if (s_ans if use_strong else f_ans) == gold_num:
                gate_gsm_ok += 1

    strong_total_ms = sum(strong_lats)
    gate_total_ms = sum(gate_lats)

    report = {
        "n_total": len(eval_df),
        "n_gsm8k": n_gsm8k,
        "n_dolly_routine": n_dolly,
        "fast_model": fast_model,
        "strong_model": strong_model,
        "router_routed_to_strong_pct": round(float(np.mean(routed_strong)) * 100.0, 1),
        "gsm8k_exact_accuracy": {
            "always_fast": round(fast_gsm_ok / n_gsm8k, 4),
            "always_strong": round(strong_gsm_ok / n_gsm8k, 4),
            "llmgate_router": round(gate_gsm_ok / n_gsm8k, 4),
        },
        "latency_ms": {
            "always_fast_p50": round(float(np.percentile(fast_lats, 50)), 1),
            "always_strong_p50": round(float(np.percentile(strong_lats, 50)), 1),
            "llmgate_router_p50": round(float(np.percentile(gate_lats, 50)), 1),
            "wall_latency_saved_vs_strong_pct": round((strong_total_ms - gate_total_ms) / max(strong_total_ms, 1.0) * 100.0, 1),
        },
        "generated_tokens": {
            "always_fast": fast_toks,
            "always_strong": strong_toks,
            "llmgate_router": gate_toks,
        },
    }
    report_out.parent.mkdir(parents=True, exist_ok=True)
    report_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report

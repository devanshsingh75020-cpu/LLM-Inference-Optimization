"""Performance and output-quality metrics for LLM inference benchmarks."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from difflib import SequenceMatcher
from typing import Any

import numpy as np
import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from llm_optimizer.baseline.runner import GenerationResult


@dataclass
class BenchmarkSummary:
    """Aggregated performance and quality metrics for a benchmark configuration."""

    run_name: str
    model_name: str
    device: str
    mode: str
    num_prompts: int
    num_runs: int
    total_generated_tokens: int
    mean_ttft_ms: float
    p50_ttft_ms: float
    p95_ttft_ms: float
    mean_latency_ms: float
    p50_latency_ms: float
    p95_latency_ms: float
    tokens_per_sec: float
    peak_memory_mb: float
    perplexity: float | None = None
    similarity_to_baseline: float | None = None
    quality_retention_pct: float | None = None
    speedup_vs_baseline: float | None = None
    status: str = "measured"
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Convert summary to a dictionary."""
        return asdict(self)


def compute_percentiles(values: list[float]) -> tuple[float, float]:
    """Return (p50, p95) percentiles for a non-empty list of floats."""
    if not values:
        return 0.0, 0.0
    arr = np.asarray(values, dtype=np.float64)
    return float(np.percentile(arr, 50)), float(np.percentile(arr, 95))


def compute_similarity(reference_text: str, candidate_text: str) -> float:
    """Compute normalized similarity in [0, 1] blending sequence ratio and token overlap."""
    ref_norm = reference_text.strip()
    cand_norm = candidate_text.strip()
    if not ref_norm and not cand_norm:
        return 1.0
    if not ref_norm or not cand_norm:
        return 0.0

    seq_ratio = SequenceMatcher(None, ref_norm, cand_norm).ratio()
    ref_tokens = ref_norm.split()
    cand_tokens = cand_norm.split()
    ref_set, cand_set = set(ref_tokens), set(cand_tokens)
    jaccard = len(ref_set & cand_set) / len(ref_set | cand_set) if (ref_set | cand_set) else 1.0
    return round(0.6 * seq_ratio + 0.4 * jaccard, 4)


def compute_token_agreement(ref_ids: list[int], cand_ids: list[int]) -> float:
    """Compute positional token match fraction between two generated token sequences."""
    if not ref_ids and not cand_ids:
        return 1.0
    max_len = max(len(ref_ids), len(cand_ids))
    if max_len == 0:
        return 1.0
    matches = sum(1 for a, b in zip(ref_ids, cand_ids, strict=False) if a == b)
    return round(matches / max_len, 4)


def compute_perplexity(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    texts: list[str],
    device: torch.device,
    max_length: int = 512,
) -> float | None:
    """Compute mean teacher-forced perplexity across non-empty text samples."""
    valid_texts = [t for t in texts if t and len(t.strip()) > 0]
    if not valid_texts:
        return None

    losses: list[float] = []
    model.eval()
    with torch.inference_mode():
        for text in valid_texts:
            enc = tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                max_length=max_length,
            )
            input_ids = enc["input_ids"].to(device)
            if input_ids.shape[1] < 2:
                continue
            outputs = model(input_ids=input_ids, labels=input_ids)
            loss_val = float(outputs.loss.item())
            if math.isfinite(loss_val):
                losses.append(loss_val)

    if not losses:
        return None
    mean_loss = sum(losses) / len(losses)
    # Cap exponent to avoid overflow on random tiny-test weights
    return round(math.exp(min(mean_loss, 20.0)), 4)


def aggregate_results(
    run_name: str,
    model_name: str,
    device: str,
    mode: str,
    results: list[GenerationResult],
    num_runs: int,
    perplexity: float | None = None,
    baseline_outputs: dict[str, dict[str, Any]] | None = None,
    baseline_summary: dict[str, Any] | None = None,
) -> BenchmarkSummary:
    """Aggregate per-run GenerationResult items into a BenchmarkSummary."""
    ttfts = [r.ttft_ms for r in results]
    latencies = [r.total_latency_ms for r in results]
    p50_ttft, p95_ttft = compute_percentiles(ttfts)
    p50_lat, p95_lat = compute_percentiles(latencies)

    total_tokens = sum(r.generated_tokens for r in results)
    # Use unique batch/session wall-clock times when requests execute concurrently in a batch
    # so system tokens/sec reflects aggregate hardware throughput rather than 1/B of it.
    group_wall_ms: dict[str, float] = {}
    ungrouped_ms = 0.0
    for r in results:
        gid = r.extra.get("wall_group_id")
        gwall = r.extra.get("wall_time_ms")
        if gid is not None and gwall is not None:
            group_wall_ms[str(gid)] = max(group_wall_ms.get(str(gid), 0.0), float(gwall))
        else:
            ungrouped_ms += r.total_latency_ms
    total_time_s = (sum(group_wall_ms.values()) + ungrouped_ms) / 1000.0
    agg_tps = total_tokens / total_time_s if total_time_s > 0 else 0.0
    peak_mem = max((r.peak_memory_mb for r in results), default=0.0)

    similarity: float | None = None
    quality_retention: float | None = None
    speedup: float | None = None

    if baseline_outputs:
        sims: list[float] = []
        for res in results:
            ref = baseline_outputs.get(res.prompt_id)
            if ref is not None:
                sims.append(compute_similarity(ref.get("generated_text", ""), res.generated_text))
        if sims:
            similarity = round(sum(sims) / len(sims), 4)
            quality_retention = round(similarity * 100.0, 2)
    elif mode == "baseline":
        similarity = 1.0
        quality_retention = 100.0

    if baseline_summary:
        base_tps = baseline_summary.get("tokens_per_sec")
        if base_tps and base_tps > 0:
            speedup = round(agg_tps / float(base_tps), 3)
        # If perplexity exists for both baseline and candidate, factor perplexity delta into retention
        base_ppl = baseline_summary.get("perplexity")
        if base_ppl and perplexity and perplexity > 0:
            ppl_ratio = min(1.0, float(base_ppl) / float(perplexity))
            if similarity is not None:
                quality_retention = round(100.0 * (0.5 * similarity + 0.5 * ppl_ratio), 2)
            else:
                quality_retention = round(100.0 * ppl_ratio, 2)
    elif mode == "baseline":
        speedup = 1.0

    return BenchmarkSummary(
        run_name=run_name,
        model_name=model_name,
        device=device,
        mode=mode,
        num_prompts=len({r.prompt_id for r in results}),
        num_runs=num_runs,
        total_generated_tokens=total_tokens,
        mean_ttft_ms=round(sum(ttfts) / len(ttfts), 3) if ttfts else 0.0,
        p50_ttft_ms=round(p50_ttft, 3),
        p95_ttft_ms=round(p95_ttft, 3),
        mean_latency_ms=round(sum(latencies) / len(latencies), 3) if latencies else 0.0,
        p50_latency_ms=round(p50_lat, 3),
        p95_latency_ms=round(p95_lat, 3),
        tokens_per_sec=round(agg_tps, 3),
        peak_memory_mb=round(peak_mem, 3),
        perplexity=perplexity,
        similarity_to_baseline=similarity,
        quality_retention_pct=quality_retention,
        speedup_vs_baseline=speedup,
        status="measured",
    )

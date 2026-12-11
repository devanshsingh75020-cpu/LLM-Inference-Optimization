"""Benchmark harness: warmup, N timed runs, baseline comparison, JSON & CSV output."""

from __future__ import annotations

import csv
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from llm_optimizer.baseline.runner import BaselineRunner, GenerationResult
from llm_optimizer.benchmark.metrics import (
    BenchmarkSummary,
    aggregate_results,
    compute_perplexity,
)
from llm_optimizer.benchmark.prompts import BenchmarkPrompt, load_prompts
from llm_optimizer.utils.config import AppConfig
from llm_optimizer.utils.logging import get_logger

logger = get_logger("benchmark.harness")


class InferenceRunner(Protocol):
    """Protocol implemented by baseline and optimization runners."""

    name: str
    model: Any
    tokenizer: Any
    device: Any

    def generate(
        self,
        prompt: str,
        prompt_id: str = "prompt",
        category: str = "default",
        max_new_tokens: int | None = None,
    ) -> GenerationResult: ...


def build_runner_from_config(config: AppConfig) -> InferenceRunner:
    """Instantiate the appropriate runner based on optimization mode."""
    mode = config.optimization.mode
    if mode in ("baseline",):
        return BaselineRunner(config)

    # Lazy import optimization registry to avoid circular imports before Phase 3 is loaded
    from llm_optimizer.optimizations.base import build_optimization_runner

    return build_optimization_runner(config)


def _load_baseline_reference(
    config: AppConfig,
) -> tuple[dict[str, dict[str, Any]] | None, dict[str, Any] | None]:
    """Load baseline JSON outputs if configured or if latest_baseline.json exists."""
    candidate = config.benchmark.baseline_results_path
    if candidate is None:
        default_path = Path(config.benchmark.output_dir) / "latest_baseline.json"
        if default_path.exists():
            candidate = str(default_path)

    if candidate is None or not Path(candidate).exists():
        return None, None

    with Path(candidate).open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    outputs_by_id: dict[str, dict[str, Any]] = {}
    for row in payload.get("results", []):
        outputs_by_id.setdefault(row["prompt_id"], row)

    return outputs_by_id, payload.get("summary")


def run_benchmark(
    config: AppConfig,
    runner: InferenceRunner | None = None,
    prompts: list[BenchmarkPrompt] | None = None,
) -> tuple[BenchmarkSummary, list[GenerationResult]]:
    """Execute warmup + N timed runs across the prompt suite and persist JSON + CSV artifacts."""
    active_runner = runner or build_runner_from_config(config)
    suite = prompts or load_prompts(
        config.benchmark.prompts_path,
        categories=list(config.benchmark.categories),
        max_per_category=config.benchmark.max_prompts_per_category,
    )

    logger.info(
        "Starting benchmark '%s' (mode=%s, model=%s, prompts=%d, warmup=%d, runs=%d)",
        config.run_name,
        config.optimization.mode,
        config.model_name,
        len(suite),
        config.benchmark.warmup_runs,
        config.benchmark.num_runs,
    )

    # Warmup (excluded from recorded metrics)
    has_batch_method = hasattr(active_runner, "generate_batch") and config.optimization.batch_size > 1
    warmup_prompt = suite[0]
    for w_idx in range(config.benchmark.warmup_runs):
        logger.debug("Warmup iteration %d/%d", w_idx + 1, config.benchmark.warmup_runs)
        if has_batch_method:
            _ = active_runner.generate_batch(suite[: config.optimization.batch_size])
        else:
            _ = active_runner.generate(
                prompt=warmup_prompt.prompt,
                prompt_id=warmup_prompt.prompt_id,
                category=warmup_prompt.category,
            )

    # Timed runs
    timed_results: list[GenerationResult] = []
    for run_idx in range(config.benchmark.num_runs):
        logger.info("Timed run %d/%d", run_idx + 1, config.benchmark.num_runs)
        if has_batch_method:
            batch_res = active_runner.generate_batch(suite)
            timed_results.extend(batch_res)
        else:
            for item in suite:
                res = active_runner.generate(
                    prompt=item.prompt,
                    prompt_id=item.prompt_id,
                    category=item.category,
                )
                timed_results.append(res)

    # Optional perplexity check on unique prompt+generation continuations
    ppl: float | None = None
    if config.benchmark.compute_perplexity and hasattr(active_runner, "model") and active_runner.model is not None:
        seen_ids: set[str] = set()
        eval_texts: list[str] = []
        for res in timed_results:
            if res.prompt_id not in seen_ids:
                seen_ids.add(res.prompt_id)
                eval_texts.append(f"{res.prompt}\n{res.generated_text}")
        ppl = compute_perplexity(
            active_runner.model,
            active_runner.tokenizer,
            eval_texts,
            active_runner.device,
        )

    base_outputs, base_summary = (
        (None, None)
        if config.optimization.mode == "baseline"
        else _load_baseline_reference(config)
    )

    summary = aggregate_results(
        run_name=config.run_name,
        model_name=config.model_name,
        device=str(active_runner.device),
        mode=config.optimization.mode,
        results=timed_results,
        num_runs=config.benchmark.num_runs,
        perplexity=ppl,
        baseline_outputs=base_outputs,
        baseline_summary=base_summary,
    )

    save_benchmark_artifacts(config, summary, timed_results)
    return summary, timed_results


def save_benchmark_artifacts(
    config: AppConfig,
    summary: BenchmarkSummary,
    results: list[GenerationResult],
) -> tuple[Path, Path]:
    """Write detailed JSON results and append/update summary CSV in output_dir."""
    out_dir = Path(config.benchmark.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")

    payload = {
        "timestamp_utc": timestamp,
        "config": config.model_dump(mode="json"),
        "summary": summary.to_dict(),
        "results": [r.to_dict() for r in results],
    }

    run_json = out_dir / f"{config.run_name}_{timestamp}.json"
    latest_json = out_dir / f"latest_{config.run_name}.json"
    for target in (run_json, latest_json):
        with target.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)

    # Save per-run detail CSV
    detail_csv = out_dir / f"latest_{config.run_name}_details.csv"
    if results:
        fieldnames = [
            "prompt_id",
            "category",
            "prompt_tokens",
            "generated_tokens",
            "ttft_ms",
            "total_latency_ms",
            "tokens_per_sec",
            "peak_memory_mb",
        ]
        with detail_csv.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for r in results:
                writer.writerow({k: getattr(r, k) for k in fieldnames})

    # Upsert summary row into results_summary.csv keyed by run_name
    summary_csv = out_dir / "results_summary.csv"
    summary_dict = summary.to_dict()
    summary_fields = list(summary_dict.keys())
    existing_rows: list[dict[str, Any]] = []
    if summary_csv.exists():
        with summary_csv.open("r", newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            existing_rows = [row for row in reader if row.get("run_name") != summary.run_name]

    existing_rows.append(summary_dict)
    with summary_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=summary_fields)
        writer.writeheader()
        writer.writerows(existing_rows)

    logger.info("Saved JSON report to %s and summary CSV to %s", latest_json, summary_csv)
    return latest_json, summary_csv

"""Constrained auto-tuner searching inference configurations against quality budgets."""

from __future__ import annotations

import copy
import csv
import itertools
import json
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from llm_optimizer.baseline.runner import BaselineRunner
from llm_optimizer.benchmark.harness import InferenceRunner, run_benchmark
from llm_optimizer.benchmark.metrics import BenchmarkSummary
from llm_optimizer.optimizations.base import (
    OptimizationNotAvailableError,
    build_optimization_runner,
)
from llm_optimizer.utils.config import AppConfig, save_config
from llm_optimizer.utils.logging import get_logger

logger = get_logger("tuner.search")


@dataclass
class TunerTrial:
    """Measured result for one configuration evaluated by the auto-tuner."""

    trial_id: str
    quantization: str
    batch_size: int
    max_new_tokens: int
    use_compile: bool
    tokens_per_sec: float
    p95_latency_ms: float
    mean_ttft_ms: float
    peak_memory_mb: float
    quality_retention_pct: float
    quality_drop_pct: float
    feasible: bool
    status: str = "measured"
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Serialize trial metrics to a dictionary."""
        return asdict(self)


def _trial_mode(quantization: str, batch_size: int, use_compile: bool) -> str:
    """Choose the primary runner mode for a tuner combination."""
    if batch_size > 1:
        return "continuous_batch"
    if quantization == "int8_dynamic":
        return "quant_int8"
    if quantization == "int4_bnb":
        return "quant_4bit"
    if use_compile:
        return "compile_sdpa"
    return "kv_cache"


def rank_trials(trials: list[TunerTrial], objective: str) -> list[TunerTrial]:
    """Sort trials placing feasible candidates first ordered by the target objective."""

    def sort_key(t: TunerTrial) -> tuple[int, int, float]:
        status_rank = 0 if t.status == "measured" else 1
        feasible_rank = 0 if t.feasible else 1
        if objective == "minimize_p95_latency":
            metric_key = t.p95_latency_ms
        else:
            metric_key = -t.tokens_per_sec
        return (status_rank, feasible_rank, metric_key)

    return sorted(trials, key=sort_key)


def format_ranked_table(trials: list[TunerTrial]) -> str:
    """Format ranked tuner trials as a human-readable ASCII/Markdown table."""
    header = (
        "| Rank | Trial | Quant | Batch | MaxTok | Compile | Tok/s | p95 (ms) | "
        "Quality Drop (%) | Feasible | Status |"
    )
    sep = "|---:|---|---|---:|---:|---|---:|---:|---:|---|---|"
    rows = [header, sep]
    for idx, t in enumerate(trials, start=1):
        rows.append(
            f"| {idx} | {t.trial_id} | {t.quantization} | {t.batch_size} | "
            f"{t.max_new_tokens} | {t.use_compile} | {t.tokens_per_sec:.2f} | "
            f"{t.p95_latency_ms:.1f} | {t.quality_drop_pct:.2f} | {t.feasible} | {t.status} |"
        )
    return "\n".join(rows)


def run_autotuner(
    config: AppConfig,
    runner_factory: Callable[[AppConfig], InferenceRunner] | None = None,
) -> tuple[list[TunerTrial], AppConfig | None]:
    """Evaluate search grid, enforce quality-drop budget, rank results, and save best YAML."""
    tuner_cfg = config.tuner
    out_dir = Path(config.benchmark.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Ensure baseline reference exists for the current model/max_new_tokens or run baseline
    base_cfg = copy.deepcopy(config)
    base_cfg.run_name = "tuner_baseline"
    base_cfg.optimization.mode = "baseline"
    base_runner = runner_factory(base_cfg) if runner_factory else BaselineRunner(base_cfg)
    base_summary, _ = run_benchmark(base_cfg, runner=base_runner)
    baseline_json_path = str(out_dir / f"latest_{base_cfg.run_name}.json")
    logger.info(
        "Auto-tuner baseline: %.2f tok/s, p95=%.1f ms",
        base_summary.tokens_per_sec,
        base_summary.p95_latency_ms,
    )

    combos = list(
        itertools.product(
            tuner_cfg.quantizations,
            tuner_cfg.batch_sizes,
            tuner_cfg.max_new_tokens_options,
            tuner_cfg.compile_options,
        )
    )

    trials: list[TunerTrial] = []
    configs_by_id: dict[str, AppConfig] = {}

    for idx, (quant, bsz, max_tok, use_comp) in enumerate(combos, start=1):
        trial_id = f"trial_{idx}_{quant}_b{bsz}_t{max_tok}_c{int(use_comp)}"
        mode = _trial_mode(quant, bsz, use_comp)
        trial_cfg = copy.deepcopy(config)
        trial_cfg.run_name = trial_id
        trial_cfg.optimization.mode = mode  # type: ignore[assignment]
        trial_cfg.optimization.quantization = quant
        trial_cfg.optimization.batch_size = bsz
        trial_cfg.optimization.continuous_batching = bsz > 1
        trial_cfg.optimization.use_compile = use_comp
        trial_cfg.benchmark.max_new_tokens = max_tok
        trial_cfg.benchmark.baseline_results_path = baseline_json_path
        configs_by_id[trial_id] = trial_cfg

        try:
            runner = (
                runner_factory(trial_cfg)
                if runner_factory
                else build_optimization_runner(trial_cfg)
            )
            summary: BenchmarkSummary
            summary, _ = run_benchmark(trial_cfg, runner=runner)
            retention = (
                summary.quality_retention_pct
                if summary.quality_retention_pct is not None
                else 100.0
            )
            drop_pct = round(max(0.0, 100.0 - retention), 2)
            feasible = drop_pct <= tuner_cfg.max_quality_drop_pct
            trials.append(
                TunerTrial(
                    trial_id=trial_id,
                    quantization=quant,
                    batch_size=bsz,
                    max_new_tokens=max_tok,
                    use_compile=use_comp,
                    tokens_per_sec=summary.tokens_per_sec,
                    p95_latency_ms=summary.p95_latency_ms,
                    mean_ttft_ms=summary.mean_ttft_ms,
                    peak_memory_mb=summary.peak_memory_mb,
                    quality_retention_pct=retention,
                    quality_drop_pct=drop_pct,
                    feasible=feasible,
                    status="measured",
                )
            )
        except OptimizationNotAvailableError as exc:
            logger.warning("Skipping %s: %s", trial_id, exc)
            trials.append(
                TunerTrial(
                    trial_id=trial_id,
                    quantization=quant,
                    batch_size=bsz,
                    max_new_tokens=max_tok,
                    use_compile=use_comp,
                    tokens_per_sec=0.0,
                    p95_latency_ms=0.0,
                    mean_ttft_ms=0.0,
                    peak_memory_mb=0.0,
                    quality_retention_pct=0.0,
                    quality_drop_pct=100.0,
                    feasible=False,
                    status="not_run",
                    notes=str(exc),
                )
            )

    ranked = rank_trials(trials, tuner_cfg.objective)

    # Save tuner JSON + CSV reports
    tuner_json = out_dir / "tuner_results.json"
    tuner_json.write_text(
        json.dumps([t.to_dict() for t in ranked], indent=2),
        encoding="utf-8",
    )
    tuner_csv = out_dir / "tuner_results.csv"
    if ranked:
        fields = list(ranked[0].to_dict().keys())
        with tuner_csv.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(t.to_dict() for t in ranked)

    best_trial = next((t for t in ranked if t.status == "measured" and t.feasible), None)
    best_config: AppConfig | None = None
    if best_trial is not None:
        best_config = copy.deepcopy(configs_by_id[best_trial.trial_id])
        best_config.run_name = f"best_{best_trial.trial_id}"
        save_config(best_config, tuner_cfg.best_config_output)
        logger.info(
            "Saved best config '%s' (%.2f tok/s, drop=%.2f%%) to %s",
            best_trial.trial_id,
            best_trial.tokens_per_sec,
            best_trial.quality_drop_pct,
            tuner_cfg.best_config_output,
        )

    return ranked, best_config

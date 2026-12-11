"""Tests for the constrained auto-tuner search, ranking, and YAML export."""

import copy
from pathlib import Path

from llm_optimizer.baseline.runner import BaselineRunner
from llm_optimizer.optimizations.batching import ContinuousBatchRunner
from llm_optimizer.optimizations.kv_cache import KVCacheRunner
from llm_optimizer.optimizations.quantization import QuantizedRunner
from llm_optimizer.tuner.__main__ import parse_args
from llm_optimizer.tuner.search import format_ranked_table, run_autotuner
from llm_optimizer.utils.config import AppConfig, TunerConfig


def test_tuner_cli_parse_args() -> None:
    args = parse_args(
        ["--config", "configs/tuner.yaml", "--objective", "minimize_p95_latency"]
    )
    assert args.config == "configs/tuner.yaml"
    assert args.objective == "minimize_p95_latency"


def test_autotuner_ranks_and_saves_best_yaml(
    tiny_app_config: AppConfig,
    tiny_model,
    tiny_tokenizer,
    tmp_path: Path,
) -> None:
    best_yaml = tmp_path / "best_tuned.yaml"
    cfg = tiny_app_config.model_copy(
        update={
            "tuner": TunerConfig(
                quantizations=["none", "int8_dynamic"],
                batch_sizes=[1, 2],
                max_new_tokens_options=[6],
                compile_options=[False],
                objective="maximize_throughput",
                max_quality_drop_pct=50.0,
                best_config_output=str(best_yaml),
            )
        }
    )

    def offline_factory(trial_cfg: AppConfig):
        mode = trial_cfg.optimization.mode
        m_copy = copy.deepcopy(tiny_model)
        if mode == "baseline":
            return BaselineRunner(trial_cfg, model=m_copy, tokenizer=tiny_tokenizer)
        if mode == "quant_int8":
            return QuantizedRunner(trial_cfg, model=m_copy, tokenizer=tiny_tokenizer)
        if mode == "continuous_batch":
            return ContinuousBatchRunner(trial_cfg, model=m_copy, tokenizer=tiny_tokenizer)
        return KVCacheRunner(trial_cfg, model=m_copy, tokenizer=tiny_tokenizer)

    ranked, best_cfg = run_autotuner(cfg, runner_factory=offline_factory)
    assert len(ranked) == 4
    assert best_cfg is not None
    assert best_yaml.exists()
    table = format_ranked_table(ranked)
    assert "| Rank |" in table
    assert (Path(cfg.benchmark.output_dir) / "tuner_results.csv").exists()

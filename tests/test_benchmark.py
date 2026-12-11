"""Tests for benchmark prompt loading, metrics, and harness execution."""

import json
from pathlib import Path

from llm_optimizer.baseline.runner import BaselineRunner
from llm_optimizer.benchmark.__main__ import parse_args
from llm_optimizer.benchmark.harness import run_benchmark
from llm_optimizer.benchmark.metrics import compute_percentiles, compute_similarity
from llm_optimizer.benchmark.prompts import load_prompts
from llm_optimizer.utils.config import AppConfig


def test_benchmark_cli_parse_args() -> None:
    args = parse_args(["--config", "configs/baseline.yaml", "--device", "cpu", "--num-runs", "2"])
    assert args.config == "configs/baseline.yaml"
    assert args.device == "cpu"
    assert args.num_runs == 2


def test_load_prompts_and_metrics(tiny_prompts_file: Path) -> None:
    prompts = load_prompts(tiny_prompts_file, categories=["short", "long"])
    assert len(prompts) == 2
    assert prompts[0].prompt_id == "s1"

    p50, p95 = compute_percentiles([10.0, 20.0, 30.0, 40.0])
    assert p50 == 25.0
    assert p95 > p50
    assert compute_similarity("hello world", "hello world") == 1.0
    assert compute_similarity("hello world", "completely different") < 0.5


def test_benchmark_harness_saves_json_and_csv(
    tiny_app_config: AppConfig,
    tiny_model,
    tiny_tokenizer,
) -> None:
    runner = BaselineRunner(tiny_app_config, model=tiny_model, tokenizer=tiny_tokenizer)
    summary, results = run_benchmark(tiny_app_config, runner=runner)

    assert summary.num_prompts == 2
    assert summary.num_runs == 2
    assert len(results) == 4
    assert summary.perplexity is not None and summary.perplexity > 0

    out_dir = Path(tiny_app_config.benchmark.output_dir)
    latest_json = out_dir / f"latest_{tiny_app_config.run_name}.json"
    summary_csv = out_dir / "results_summary.csv"
    assert latest_json.exists()
    assert summary_csv.exists()

    payload = json.loads(latest_json.read_text(encoding="utf-8"))
    assert payload["summary"]["run_name"] == tiny_app_config.run_name
    assert len(payload["results"]) == 4

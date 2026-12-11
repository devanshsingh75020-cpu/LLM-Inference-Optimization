"""CLI entrypoint: python -m llm_optimizer.benchmark --config configs/baseline.yaml"""

from __future__ import annotations

import argparse
import json
from typing import Any

from llm_optimizer.benchmark.harness import run_benchmark
from llm_optimizer.utils.config import load_config
from llm_optimizer.utils.logging import setup_logging


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for benchmark execution."""
    parser = argparse.ArgumentParser(description="Run LLM inference benchmark suite.")
    parser.add_argument("--config", required=True, help="Path to YAML config file.")
    parser.add_argument(
        "--device",
        choices=["cpu", "cuda", "auto"],
        default=None,
        help="Override target device (cpu/cuda/auto).",
    )
    parser.add_argument("--model", default=None, help="Override Hugging Face model ID.")
    parser.add_argument("--output-dir", default=None, help="Override benchmark output directory.")
    parser.add_argument("--max-new-tokens", type=int, default=None, help="Override max_new_tokens.")
    parser.add_argument("--num-runs", type=int, default=None, help="Override number of timed runs.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Load config, apply CLI overrides, run benchmark, and print summary JSON."""
    args = parse_args(argv)
    overrides: dict[str, Any] = {}
    if args.device is not None:
        overrides["device"] = args.device
    if args.model is not None:
        overrides["model_name"] = args.model

    bench_overrides: dict[str, Any] = {}
    if args.output_dir is not None:
        bench_overrides["output_dir"] = args.output_dir
    if args.max_new_tokens is not None:
        bench_overrides["max_new_tokens"] = args.max_new_tokens
    if args.num_runs is not None:
        bench_overrides["num_runs"] = args.num_runs
    if bench_overrides:
        overrides["benchmark"] = bench_overrides

    config = load_config(args.config, overrides=overrides or None)
    setup_logging(config.log_level)
    summary, _ = run_benchmark(config)
    print(json.dumps(summary.to_dict(), indent=2))


if __name__ == "__main__":
    main()

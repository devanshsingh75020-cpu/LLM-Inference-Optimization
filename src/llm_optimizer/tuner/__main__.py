"""CLI entrypoint: python -m llm_optimizer.tuner --config configs/tuner.yaml"""

from __future__ import annotations

import argparse
from typing import Any

from llm_optimizer.tuner.search import format_ranked_table, run_autotuner
from llm_optimizer.utils.config import load_config
from llm_optimizer.utils.logging import setup_logging


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the auto-tuner."""
    parser = argparse.ArgumentParser(description="Auto-tune LLM inference optimizations.")
    parser.add_argument("--config", required=True, help="Path to tuner YAML config.")
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"], default=None)
    parser.add_argument(
        "--objective",
        choices=["maximize_throughput", "minimize_p95_latency"],
        default=None,
    )
    parser.add_argument("--max-quality-drop-pct", type=float, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Run constrained auto-tuner and print ranked comparison table."""
    args = parse_args(argv)
    overrides: dict[str, Any] = {}
    if args.device is not None:
        overrides["device"] = args.device
    tuner_over: dict[str, Any] = {}
    if args.objective is not None:
        tuner_over["objective"] = args.objective
    if args.max_quality_drop_pct is not None:
        tuner_over["max_quality_drop_pct"] = args.max_quality_drop_pct
    if tuner_over:
        overrides["tuner"] = tuner_over

    config = load_config(args.config, overrides=overrides or None)
    setup_logging(config.log_level)
    ranked, best_cfg = run_autotuner(config)
    print(format_ranked_table(ranked))
    if best_cfg is not None:
        print(f"\nBest config saved to: {config.tuner.best_config_output}")
    else:
        print("\nNo feasible configuration satisfied the quality constraint.")


if __name__ == "__main__":
    main()

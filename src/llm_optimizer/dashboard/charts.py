"""Static Matplotlib PNG chart exporter for README and benchmark reports."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def load_summary_dataframe(results_dir: str | Path) -> pd.DataFrame:
    """Load `results_summary.csv` and filter to measured runs."""
    csv_path = Path(results_dir) / "results_summary.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Benchmark summary CSV not found: {csv_path}")
    df = pd.read_csv(csv_path)
    if "status" in df.columns:
        df = df[df["status"] == "measured"].copy()
    return df


def export_static_charts(
    results_dir: str | Path = "benchmarks/results",
    out_dir: str | Path = "docs/charts",
) -> list[Path]:
    """Generate throughput/latency, speedup-vs-quality, and memory PNG charts."""
    df = load_summary_dataframe(results_dir)
    if df.empty:
        raise ValueError("No measured benchmark rows available to plot.")

    output_dir = Path(out_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    generated_files: list[Path] = []

    # 1. Throughput (tokens/sec) and p50/p95 Latency bars
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    runs = df["run_name"].astype(str).tolist()
    x = range(len(runs))

    ax1.bar(x, df["tokens_per_sec"].astype(float), color="#2563eb", alpha=0.88)
    ax1.set_title("Throughput (tokens/sec)")
    ax1.set_ylabel("Tokens / sec")
    ax1.set_xticks(list(x))
    ax1.set_xticklabels(runs, rotation=30, ha="right")
    ax1.grid(axis="y", linestyle="--", alpha=0.4)

    width = 0.36
    p50 = df["p50_latency_ms"].astype(float)
    p95 = df["p95_latency_ms"].astype(float)
    ax2.bar([i - width / 2 for i in x], p50, width=width, label="p50 (ms)", color="#10b981")
    ax2.bar([i + width / 2 for i in x], p95, width=width, label="p95 (ms)", color="#f59e0b")
    ax2.set_title("Latency Percentiles (ms)")
    ax2.set_ylabel("Latency (ms)")
    ax2.set_xticks(list(x))
    ax2.set_xticklabels(runs, rotation=30, ha="right")
    ax2.legend()
    ax2.grid(axis="y", linestyle="--", alpha=0.4)

    fig.tight_layout()
    perf_path = output_dir / "throughput_and_latency.png"
    fig.savefig(perf_path, dpi=150)
    plt.close(fig)
    generated_files.append(perf_path)

    # 2. Speedup vs Quality Retention Scatter
    fig, ax = plt.subplots(figsize=(8, 5))
    speedups = pd.to_numeric(df.get("speedup_vs_baseline", 1.0), errors="coerce").fillna(1.0)
    qualities = pd.to_numeric(df.get("quality_retention_pct", 100.0), errors="coerce").fillna(100.0)
    ax.scatter(speedups, qualities, s=110, color="#7c3aed", edgecolors="black", zorder=3)
    for sx, qy, label in zip(speedups, qualities, runs, strict=False):
        ax.annotate(label, (sx, qy), textcoords="offset points", xytext=(6, 4), fontsize=9)
    ax.axhline(98.0, color="#ef4444", linestyle="--", linewidth=1.2, label="98% Quality Target")
    ax.axvline(1.0, color="#6b7280", linestyle=":", linewidth=1.2, label="Baseline (1.0x)")
    ax.set_title("Speedup vs. Quality Retention")
    ax.set_xlabel("Speedup vs. Baseline (x)")
    ax.set_ylabel("Quality Retention (%)")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    scatter_path = output_dir / "speedup_vs_quality.png"
    fig.savefig(scatter_path, dpi=150)
    plt.close(fig)
    generated_files.append(scatter_path)

    # 3. Peak Memory Comparison
    fig, ax = plt.subplots(figsize=(8, 4.5))
    mems = df["peak_memory_mb"].astype(float)
    ax.bar(x, mems, color="#0ea5e9", alpha=0.88)
    ax.set_title("Peak Memory Usage (MB)")
    ax.set_ylabel("Peak Memory (MB)")
    ax.set_xticks(list(x))
    ax.set_xticklabels(runs, rotation=30, ha="right")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    mem_path = output_dir / "memory_comparison.png"
    fig.savefig(mem_path, dpi=150)
    plt.close(fig)
    generated_files.append(mem_path)

    return generated_files


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint for exporting static PNG benchmark charts."""
    parser = argparse.ArgumentParser(description="Export static PNG benchmark charts.")
    parser.add_argument("--results-dir", default="benchmarks/results")
    parser.add_argument("--out-dir", default="docs/charts")
    args = parser.parse_args(argv)
    paths = export_static_charts(args.results_dir, args.out_dir)
    for path in paths:
        print(f"Saved chart: {path}")


if __name__ == "__main__":
    main()

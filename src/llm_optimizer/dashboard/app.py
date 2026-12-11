"""Streamlit dashboard for exploring LLM inference benchmarks and auto-tuner results."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from llm_optimizer.dashboard.charts import load_summary_dataframe


def render_dashboard(results_dir: str = "benchmarks/results") -> None:
    """Render interactive benchmark, quality-vs-speedup, memory, and tuner views."""
    st.set_page_config(page_title="LLM Inference Optimizer", layout="wide")
    st.title("LLM Inference Optimizer — Benchmark Dashboard")

    results_path = Path(results_dir)
    try:
        df = load_summary_dataframe(results_path)
    except FileNotFoundError:
        st.warning(
            f"No benchmark summary found at `{results_path / 'results_summary.csv'}`. "
            "Run `python -m llm_optimizer.benchmark --config configs/baseline.yaml` first."
        )
        return

    if df.empty:
        st.info("No measured runs found in results_summary.csv yet.")
        return

    # KPI row
    best_row = df.sort_values("tokens_per_sec", ascending=False).iloc[0]
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Runs Measured", len(df))
    col2.metric("Fastest Mode", str(best_row["run_name"]))
    col3.metric("Peak Throughput", f"{float(best_row['tokens_per_sec']):.2f} tok/s")
    col4.metric("Lowest Peak Memory", f"{float(df['peak_memory_mb'].min()):.1f} MB")

    # Throughput & Latency Bars
    st.subheader("Throughput & Latency Comparison")
    c1, c2 = st.columns(2)
    with c1:
        st.bar_chart(df.set_index("run_name")[["tokens_per_sec"]])
    with c2:
        st.bar_chart(df.set_index("run_name")[["p50_latency_ms", "p95_latency_ms"]])

    # Speedup vs Quality Scatter & Memory Bar
    c3, c4 = st.columns(2)
    with c3:
        st.subheader("Speedup vs. Quality Retention")
        fig, ax = plt.subplots(figsize=(6, 4))
        speedups = pd.to_numeric(df.get("speedup_vs_baseline", 1.0), errors="coerce").fillna(1.0)
        qualities = pd.to_numeric(df.get("quality_retention_pct", 100.0), errors="coerce").fillna(
            100.0
        )
        ax.scatter(speedups, qualities, s=90, color="#7c3aed")
        for sx, qy, name in zip(speedups, qualities, df["run_name"], strict=False):
            ax.annotate(str(name), (sx, qy), textcoords="offset points", xytext=(5, 4), fontsize=8)
        ax.axhline(98.0, color="#ef4444", linestyle="--", label="98% Target")
        ax.set_xlabel("Speedup (x)")
        ax.set_ylabel("Quality Retention (%)")
        ax.legend()
        ax.grid(True, linestyle="--", alpha=0.4)
        st.pyplot(fig)
        plt.close(fig)

    with c4:
        st.subheader("Peak Memory (MB)")
        st.bar_chart(df.set_index("run_name")[["peak_memory_mb"]])

    # Best configs from auto-tuner
    tuner_csv = results_path / "tuner_results.csv"
    if tuner_csv.exists():
        st.subheader("Auto-Tuner Ranked Configurations")
        tuner_df = pd.read_csv(tuner_csv)
        st.dataframe(tuner_df, use_container_width=True)

    # Serving Load Test if available
    load_json = results_path / "load_test.json"
    if load_json.exists():
        st.subheader("Serving Load Test: Throughput vs. Concurrency")
        load_df = pd.DataFrame(json.loads(load_json.read_text(encoding="utf-8")))
        st.dataframe(load_df, use_container_width=True)

    st.subheader("All Measured Benchmark Runs")
    st.dataframe(df, use_container_width=True)


if __name__ == "__main__":
    render_dashboard()

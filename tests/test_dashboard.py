"""Tests for static chart generation and dashboard dataframe loader."""

from pathlib import Path

import pandas as pd

from llm_optimizer.dashboard.charts import export_static_charts


def test_export_static_charts_creates_pngs(tmp_path: Path) -> None:
    results_dir = tmp_path / "results"
    out_dir = tmp_path / "charts"
    results_dir.mkdir(parents=True, exist_ok=True)

    sample = pd.DataFrame(
        [
            {
                "run_name": "baseline",
                "tokens_per_sec": 12.5,
                "p50_latency_ms": 800.0,
                "p95_latency_ms": 950.0,
                "peak_memory_mb": 1200.0,
                "speedup_vs_baseline": 1.0,
                "quality_retention_pct": 100.0,
                "status": "measured",
            },
            {
                "run_name": "quant_int8",
                "tokens_per_sec": 19.2,
                "p50_latency_ms": 510.0,
                "p95_latency_ms": 620.0,
                "peak_memory_mb": 780.0,
                "speedup_vs_baseline": 1.54,
                "quality_retention_pct": 99.1,
                "status": "measured",
            },
        ]
    )
    sample.to_csv(results_dir / "results_summary.csv", index=False)

    files = export_static_charts(results_dir=results_dir, out_dir=out_dir)
    assert len(files) == 3
    for png in files:
        assert png.exists()
        assert png.stat().st_size > 0

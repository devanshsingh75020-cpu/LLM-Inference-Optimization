# LLM Inference Optimizer

A modular Python toolkit for benchmarking, optimizing, serving, and auto-tuning Large Language Model (LLM) inference with reproducible, apples-to-apples measurements.

## Problem Statement

LLM inference has two distinct performance regimes:
1. **Prefill (compute-bound)**: Processing the prompt tokens in parallel, which governs **Time-To-First-Token (TTFT)**.
2. **Decode (memory-bandwidth-bound)**: Generating tokens autoregressively one step at a time, which governs **tokens/sec** and **tail latency (p95)**.

Without systematic measurement, optimizations like quantization or batching can silently degrade output quality or worsen tail latency via head-of-line blocking. **LLM Inference Optimizer** provides a unified harness that compares every optimization against a deterministic baseline using identical prompts, seeds, and quality checks (perplexity + output similarity).

## Architecture

```mermaid
flowchart LR
    C["YAML Configs (configs/*.yaml)"] --> H["Benchmark Harness (benchmark/harness.py)"]
    P["Prompt Suite (benchmarks/prompts.json)"] --> H
    H --> B["Baseline Runner (baseline/runner.py)"]
    H --> O["Composable Optimizations (optimizations/*.py)"]
    O --> KV["Manual KV-Cache vs No-Cache"]
    O --> Q["Quantization: CPU INT8 / GPU 4-bit"]
    O --> BA["Static & Continuous Batching"]
    O --> SP["Speculative Decoding"]
    O --> CS["torch.compile + SDPA"]
    H --> R["JSON + CSV Reports (benchmarks/results/)"]
    R --> T["Constrained Auto-Tuner (tuner/search.py)"]
    R --> D["Streamlit Dashboard & PNG Charts (dashboard/)"]
    O --> S["FastAPI SSE Server + Continuous Scheduler (serving/)"]
    S --> LT["Concurrency Load Tester (serving/load_test.py)"]
```

## Quickstart

### 1. Install
```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[all]"
```

### 2. Run Benchmarks (CPU or CUDA)
```bash
python -m llm_optimizer.benchmark --config configs/baseline.yaml --device cpu
python -m llm_optimizer.benchmark --config configs/continuous_batch.yaml --device cpu
python -m llm_optimizer.benchmark --config configs/quant_int8.yaml --device cpu
```
For GPU (Colab / Kaggle), pass `--device cuda` (see `notebooks/colab_gpu_benchmarks.ipynb`):
```bash
python -m llm_optimizer.benchmark --config configs/quant_4bit_gpu.yaml --device cuda
python -m llm_optimizer.benchmark --config configs/speculative.yaml --device cuda
```

### 3. Run Auto-Tuner, Serving, and Dashboard
```bash
# Constrained auto-tuner (saves configs/best_tuned.yaml)
python -m llm_optimizer.tuner --config configs/tuner.yaml

# FastAPI SSE server + concurrency load test
set LLM_OPTIMIZER_SERVE_EAGER=1
uvicorn llm_optimizer.serving.app:app --host 127.0.0.1 --port 8000
python -m llm_optimizer.serving.load_test --url http://127.0.0.1:8000 --concurrency 1 2 4

# Streamlit dashboard & static PNG chart export
streamlit run src/llm_optimizer/dashboard/app.py
python -m llm_optimizer.dashboard.charts --results-dir benchmarks/results --out-dir docs/charts
```

## Measured Benchmark Results (`Qwen/Qwen2.5-0.5B-Instruct`, CPU)

All measured runs used `benchmarks/prompts.json` (`short_1`, `medium_1`, `long_1`), `warmup_runs=2`, `num_runs=2`, `max_new_tokens=32`, `do_sample=false`, `seed=42`.

| Run | Mode | Device | Mean TTFT (ms) | p50 Latency (ms) | p95 Latency (ms) | Tokens/sec | Peak Mem (MB) | Perplexity | Similarity | Quality Retention (%) | Speedup | Status |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `baseline` | `baseline` | cpu | 1335.68 | 7258.17 | 16938.98 | 3.612 | 2319.63 | 16.0278 | 1.0000 | 100.00 | 1.000x | measured |
| `kv_cache` | `kv_cache` | cpu | 1711.89 | 12913.95 | 17318.94 | 2.907 | 2318.10 | 16.0278 | 1.0000 | 100.00 | 0.805x | measured |
| `no_kv_cache` | `no_kv_cache` | cpu | 1589.20 | 45137.83 | 110592.47 | 0.567 | 2688.38 | 16.0278 | 1.0000 | 100.00 | 0.157x | measured |
| `quant_int8` | `quant_int8` | cpu | 1209.38 | 10317.63 | 13948.30 | 3.503 | 2293.71 | 142.8625 | 0.3666 | 23.94 | 0.970x | measured |
| `static_batch` | `static_batch` (B=3) | cpu | 17896.00 | 33792.55 | 33844.54 | 2.841 | 2348.68 | 16.0278 | 1.0000 | 100.00 | 0.787x | measured |
| `continuous_batch` | `continuous_batch` (B=3) | cpu | 392.50 | 5311.52 | 5490.39 | **17.556** | 2378.26 | 16.0278 | 1.0000 | 100.00 | **4.860x** | measured |
| `compile_sdpa` | `compile_sdpa` | cpu | 342.92 | 3306.37 | 3828.15 | 9.289 | 2363.37 | 16.0278 | 1.0000 | 100.00 | 2.572x | measured (eager fallback*) |
| `quant_4bit_gpu` | `quant_4bit` | cuda | — | — | — | — | — | — | — | — | — | **not run** (GPU only) |
| `speculative` | `speculative` | cpu/cuda | — | — | — | — | — | — | — | — | — | **not run** (see command above) |

\* On Windows CPU without MSVC `cl` in PATH, `torch.compile` falls back cleanly to eager + SDPA.

### Serving Load Test (`Qwen/Qwen2.5-0.5B-Instruct`, CPU, `max_new_tokens=16`)
| Concurrency | Total Requests | Throughput (tok/s) | Requests/sec | Mean TTFT (ms) | p50 Latency (ms) | p95 Latency (ms) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2 | 2.881 | 0.180 | 673.38 | 5552.64 | 5720.78 |
| 2 | 2 | **4.560** (+58.3%) | 0.285 | 716.81 | 7011.99 | 7012.84 |

### Auto-Tuner Top Result (`configs/tuner.yaml`, Quality Drop Budget `< 2%`)
- **Winner**: `trial_2_none_b2_t32_c0` (FP32, continuous batching `batch_size=2`) → **12.74 tok/s**, `p95=5305.7 ms`, **0.00% quality drop**, saved to `configs/best_tuned.yaml`.

### Charts
![Throughput and Latency](docs/charts/throughput_and_latency.png)
![Speedup vs Quality](docs/charts/speedup_vs_quality.png)
![Memory Comparison](docs/charts/memory_comparison.png)

## Key Findings
1. **KV-cache vs. No-Cache**: Disabling KV-cache (`no_kv_cache`) drops throughput to **0.567 tok/s** and inflates p95 latency to **110.59 s** (vs. **17.32 s** with manual KV-cache) due to $O(N^2)$ full-prefix recomputation.
2. **Continuous Batching eliminates head-of-line blocking**: Mixing short (15 tok), medium (57 tok), and long (248 tok) prompts in `static_batch` spiked TTFT to **17.90 s** due to left-padding to 248 tokens. `continuous_batch` prefilled each request immediately (**392.5 ms** TTFT) and achieved **17.56 tok/s** (**4.86x** over baseline) with **100% quality retention**.
3. **Dynamic INT8 on small 0.5B models**: On `Qwen2.5-0.5B-Instruct`, `torch.ao` dynamic INT8 (`onednn`) degraded perplexity from **16.03** to **142.86** (`similarity=0.3666`) even with `lm_head` kept in FP32, so the auto-tuner correctly rejected it under the `< 2%` quality constraint.

## Limitations
- CPU-only PyTorch was used in this environment; 4-bit `bitsandbytes` (`configs/quant_4bit_gpu.yaml`) and CUDA `torch.compile` require a CUDA environment.
- Laptop CPU thermal/power throttling can introduce run-to-run variance on single-stream benchmarks.
- `torch.ao.quantization.quantize_dynamic` emits deprecation warnings in PyTorch 2.15 in favor of `torchao`.

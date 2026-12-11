# Interview Preparation Guide — LLM Inference Optimizer

## 1. Two-Minute Project Explanation

> "I built **LLM Inference Optimizer**, a modular Python benchmarking, optimization, and serving toolkit for transformer language models. The core problem it solves is that LLM inference has two distinct bottlenecks—compute-bound prefill (which drives Time-To-First-Token) and memory-bandwidth-bound decode (which drives tokens/sec and tail latency)—and naive optimizations can silently break output quality or worsen p95 latency.
>
> I started by building a reproducible benchmark harness around Hugging Face `Qwen2.5-0.5B-Instruct` that measures TTFT, tokens/sec, p50/p95 latency, peak memory, perplexity, and output similarity against a deterministic baseline. Then I implemented five composable optimization modules: manual KV-cache vs. no-cache decoding, dynamic INT8 (CPU) and 4-bit NF4 (GPU) quantization, static padded batching vs. iteration-level continuous batching, speculative decoding with draft-and-verify KV-cache rollback, and `torch.compile` + SDPA.
>
> On top of that, I built a FastAPI SSE streaming server backed by an async continuous-batching scheduler, a concurrency load tester, a constrained auto-tuner that searches configs under a `<2%` quality-drop budget, and a Streamlit dashboard. In real CPU benchmarks, continuous batching achieved **17.56 tok/s** (**4.86x** over baseline) with **392.5 ms** mean TTFT and **100% quality retention**, while the auto-tuner automatically rejected dynamic INT8 when its perplexity spiked from 16.03 to 142.86."

---

## 2. 20 Likely Interview Questions & Answers

1. **Why is LLM prefill compute-bound while decode is memory-bandwidth-bound?**
   Prefill processes all $P$ prompt tokens in parallel via large matrix-matrix multiplications (GEMMs), giving high arithmetic intensity (FLOPs/byte). Decode processes 1 token per step per sequence via matrix-vector multiplications (GEMVs), where loading weight matrices from memory dominates over arithmetic.
2. **How does KV caching change compute and memory complexity?**
   Without KV cache, generating $T$ tokens after a $P$-token prompt recomputes attention over $P+t$ tokens at each step ($O((P+T)^2)$). With KV caching, keys and values are cached, reducing per-step decode compute to $O(P+t)$ at the cost of $O(B \cdot L \cdot H_{kv} \cdot (P+T) \cdot d)$ KV-cache memory.
3. **Why did `static_batch` perform worse on TTFT (17.9 s) than `continuous_batch` (392.5 ms)?**
   Static batching left-pads every prompt in the batch to the longest prompt (`long_1`, 248 tokens), forcing short prompts (`short_1`, 15 tokens) to wait for 248-token padded prefill and decode steps (head-of-line blocking). Continuous batching prefills each request immediately and retires finished sequences on the exact step they hit EOS.
4. **How does your continuous batching scheduler handle varying sequence lengths?**
   Each active slot stores its own unpadded `DynamicCache`. At each decode iteration, active caches are left-padded to `max_kv_len` with an explicit `attention_mask` and per-slot `position_ids`, decoded in one batched forward pass, and immediately sliced back to each slot's exact length.
5. **What is speculative decoding and why does it preserve exact output distribution?**
   A small draft model proposes $K$ tokens autoregressively; the larger target model verifies all $K$ tokens in a single parallel forward pass. Greedy verification accepts the longest matching prefix; sampling verification uses rejection sampling ($p(x)/q(x)$) with residual resampling, guaranteeing the exact target distribution.
6. **When does speculative decoding fail to speed up inference?**
   When the acceptance rate is low (draft and target distributions diverge), when $K$ is too large, or when the system is already compute-bound (e.g., very large batch sizes).
7. **Why did `torch.ao` dynamic INT8 hurt perplexity on `Qwen2.5-0.5B-Instruct`?**
   Small 0.5B models have less redundancy and sharper activation outliers; per-tensor/dynamic INT8 quantization introduces quantization noise that compounds across layers, raising perplexity from 16.03 to 142.86.
8. **Why do LLM quantization pipelines keep `lm_head` in FP16/FP32?**
   `lm_head` projects hidden states to a huge vocabulary (151,936 tokens in Qwen2.5). Quantizing it directly distorts top-$k$ logit rankings.
9. **What is the difference between TTFT, ITL (inter-token latency), and end-to-end latency?**
   TTFT is time until the first generated token arrives (prefill + 1st decode). ITL is time between consecutive decode tokens. End-to-end latency is $\text{TTFT} + (T - 1) \times \text{ITL}$.
10. **Why did you measure both perplexity and similarity-to-baseline?**
    Similarity-to-baseline catches token drift against the reference run, while perplexity measures intrinsic language-modeling quality independent of exact token alignment.
11. **Why did `BaselineRunner` initially diverge from `KVCacheRunner` on Qwen2.5?**
    `Qwen2.5-0.5B-Instruct` ships with `repetition_penalty=1.1` in `generation_config.json`, which `model.generate()` applied even with `do_sample=False`. Normalizing `repetition_penalty=1.0` and clearing `top_k`/`top_p` restored 100% exact token equivalence.
12. **How do you measure TTFT accurately in Hugging Face `model.generate()`?**
    Using a custom `BaseStreamer` whose `put()` method is called once for the prompt and then once per decoded token; recording `perf_counter()` on the second `put()` call captures exact TTFT.
13. **Why is `torch.compile` tricky on Windows CPU?**
    `torch._inductor` requires a C++ compiler (`cl` / MSVC) in `PATH` for CPU codegen. Our `try_compile_model` helper catches missing-compiler errors and falls back cleanly to eager + SDPA.
14. **How does your FastAPI server avoid blocking the asyncio event loop during PyTorch inference?**
    Prefill and batched decode steps run in `asyncio.to_thread(...)` under an `asyncio.Lock`, keeping SSE streaming and `/metrics` responsive.
15. **What is the tradeoff between throughput and p95 latency under concurrency?**
    Increasing batch size / concurrency amortizes weight-memory reads across requests (raising tok/s from 2.88 to 4.56 at concurrency 2), at the cost of slightly higher per-request latency (5.55 s → 7.01 s p50).
16. **How does the auto-tuner enforce quality constraints?**
    It computes `quality_drop_pct = 100 - quality_retention_pct`, marks any trial exceeding `max_quality_drop_pct` (e.g., 2%) as infeasible, and ranks feasible trials first by `tokens_per_sec` or `p95_latency_ms`.
17. **What is Scaled Dot-Product Attention (SDPA) and FlashAttention?**
    SDPA fuses attention matrix multiplication, scaling, masking, and softmax into tiled SRAM kernels (FlashAttention on CUDA), avoiding materializing the $O(N^2)$ attention matrix in HBM.
18. **How would you scale this toolkit to multi-GPU or production traffic?**
    Replace `DynamicCache` padding with PagedAttention (block-table KV memory), add tensor parallelism for >7B models, use vLLM/TensorRT-LLM backends, and export Prometheus `/metrics`.
19. **Why use `pyproject.toml` + tiny offline model fixtures in CI?**
    `pyproject.toml` standardizes editable installs and optional extras (`[serving,dashboard,gpu,dev]`). Tiny 2-layer `Qwen2ForCausalLM` fixtures let GitHub Actions run all 20 tests in <10 s on CPU without downloading 1 GB weights.
20. **How do you ensure benchmarks are reproducible?**
    Fixed `seed=42`, deterministic greedy decoding (`do_sample=false`), warmup runs excluded from timing, identical `benchmarks/prompts.json`, and full config snapshots saved inside every result JSON.

---

## 3. Key Design Decisions & Tradeoffs
- **Composable `BaseOptimizationRunner` vs. monolithic runner**: Keeping each optimization in its own module with a shared `GenerationResult` contract makes each technique independently testable and composable.
- **Unpadded per-slot `DynamicCache` in `ContinuousBatchRunner`**: Avoids fragile version-specific cache mutation while eliminating wasted padding across requests of different lengths.
- **Graceful fallback for hardware-gated features**: `int4_bnb` raises `OptimizationNotAvailableError` on CPU and `torch.compile` falls back to eager if `cl` is missing, so pipelines never crash silently.

---

## 4. Resume Bullets (Based on Measured Results)
- Built **LLM Inference Optimizer**, a modular PyTorch/Hugging Face benchmarking and serving toolkit comparing KV-cache, INT8/4-bit quantization, static/continuous batching, speculative decoding, and `torch.compile` + SDPA against reproducible baselines.
- Implemented an iteration-level **continuous-batching scheduler** with per-slot `DynamicCache` management, achieving **17.56 tok/s** (**4.86x** speedup over baseline) and reducing mean TTFT from **17.90 s** (static batching) to **392.5 ms** with **100% quality retention** on `Qwen2.5-0.5B-Instruct` CPU.
- Engineered a **FastAPI SSE streaming server** with async continuous batching, `/metrics` telemetry, and a concurrency load tester demonstrating **+58.3% throughput scaling** (2.88 → 4.56 tok/s) from concurrency 1 to 2.
- Built a **constrained auto-tuner** evaluating quantization, batch size, and compile combinations against a `<2%` quality-drop budget, automatically filtering out high-perplexity INT8 configs (PPL 142.86 vs. 16.03) and exporting the optimal YAML.
- Added full **pytest** coverage (20 unit/integration tests using offline tiny-Qwen2 fixtures), **Ruff** linting, **GitHub Actions CI**, and a **Streamlit + Matplotlib** dashboard.

"""Tests for the baseline Hugging Face inference runner."""

from llm_optimizer.baseline.runner import BaselineRunner
from llm_optimizer.utils.config import AppConfig


def test_baseline_runner_generate(
    tiny_app_config: AppConfig,
    tiny_model,
    tiny_tokenizer,
) -> None:
    runner = BaselineRunner(tiny_app_config, model=tiny_model, tokenizer=tiny_tokenizer)
    res = runner.generate("explain kv cache in llm inference", prompt_id="p1", category="short")

    assert res.prompt_id == "p1"
    assert res.prompt_tokens > 0
    assert 0 < res.generated_tokens <= tiny_app_config.benchmark.max_new_tokens
    assert res.ttft_ms > 0
    assert res.total_latency_ms >= res.ttft_ms
    assert res.tokens_per_sec > 0
    assert res.peak_memory_mb > 0

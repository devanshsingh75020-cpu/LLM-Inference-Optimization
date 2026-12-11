"""Tests for static padded batching and continuous batching runners."""

from llm_optimizer.baseline.runner import BaselineRunner
from llm_optimizer.benchmark.prompts import BenchmarkPrompt
from llm_optimizer.optimizations.batching import ContinuousBatchRunner, StaticBatchRunner
from llm_optimizer.utils.config import AppConfig


def test_static_and_continuous_batch_match_single_prompt_tokens(
    tiny_app_config: AppConfig,
    tiny_model,
    tiny_tokenizer,
) -> None:
    prompts = [
        BenchmarkPrompt("p1", "short", "explain kv cache"),
        BenchmarkPrompt("p2", "medium", "optimize llm inference latency and throughput"),
        BenchmarkPrompt("p3", "long", "prefill and decode attention memory bandwidth optimization"),
    ]

    base = BaselineRunner(tiny_app_config, model=tiny_model, tokenizer=tiny_tokenizer)
    expected_tokens = [base.generate(p.prompt, prompt_id=p.prompt_id).generated_token_ids for p in prompts]

    static_cfg = tiny_app_config.model_copy(
        update={"optimization": tiny_app_config.optimization.model_copy(update={"mode": "static_batch", "batch_size": 2})}
    )
    static_runner = StaticBatchRunner(static_cfg, model=tiny_model, tokenizer=tiny_tokenizer)
    static_res = static_runner.generate_batch(prompts)

    cont_cfg = tiny_app_config.model_copy(
        update={
            "optimization": tiny_app_config.optimization.model_copy(
                update={"mode": "continuous_batch", "batch_size": 2, "continuous_batching": True}
            )
        }
    )
    cont_runner = ContinuousBatchRunner(cont_cfg, model=tiny_model, tokenizer=tiny_tokenizer)
    cont_res = cont_runner.generate_batch(prompts)

    assert len(static_res) == 3
    assert len(cont_res) == 3
    assert [r.generated_token_ids for r in static_res] == expected_tokens
    assert [r.generated_token_ids for r in cont_res] == expected_tokens

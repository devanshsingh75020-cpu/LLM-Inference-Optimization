"""Tests for speculative decoding exact token equivalence and KV-cache rollback."""

from llm_optimizer.baseline.runner import BaselineRunner
from llm_optimizer.optimizations.speculative import SpeculativeRunner
from llm_optimizer.utils.config import AppConfig


def test_speculative_greedy_matches_target_baseline_exactly(
    tiny_app_config: AppConfig,
    tiny_model,
    tiny_draft_model,
    tiny_tokenizer,
) -> None:
    prompt = "optimize llm inference latency and throughput"
    base_runner = BaselineRunner(tiny_app_config, model=tiny_model, tokenizer=tiny_tokenizer)
    base_res = base_runner.generate(prompt, prompt_id="sp1")

    spec_cfg = tiny_app_config.model_copy(
        update={
            "optimization": tiny_app_config.optimization.model_copy(
                update={"mode": "speculative", "speculative_k": 3}
            )
        }
    )
    spec_runner = SpeculativeRunner(
        spec_cfg,
        model=tiny_model,
        tokenizer=tiny_tokenizer,
        draft_model=tiny_draft_model,
    )
    spec_res = spec_runner.generate(prompt, prompt_id="sp1")

    assert spec_res.generated_token_ids == base_res.generated_token_ids
    assert spec_res.extra["proposed_tokens"] > 0
    assert 0.0 <= spec_res.extra["acceptance_rate"] <= 1.0

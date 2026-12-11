"""Tests for torch.compile + SDPA optimization runner."""

from llm_optimizer.baseline.runner import BaselineRunner
from llm_optimizer.optimizations.compile_sdpa import CompileSDPARunner
from llm_optimizer.utils.config import AppConfig


def test_compile_sdpa_runner_executes_or_falls_back_cleanly(
    tiny_app_config: AppConfig,
    tiny_model,
    tiny_tokenizer,
) -> None:
    prompt = "explain kv cache"
    base_runner = BaselineRunner(tiny_app_config, model=tiny_model, tokenizer=tiny_tokenizer)
    base_res = base_runner.generate(prompt, prompt_id="c1")

    cfg = tiny_app_config.model_copy(
        update={
            "optimization": tiny_app_config.optimization.model_copy(
                update={"mode": "compile_sdpa", "use_compile": True, "use_sdpa": True}
            )
        }
    )
    runner = CompileSDPARunner(cfg, model=tiny_model, tokenizer=tiny_tokenizer)
    res = runner.generate(prompt, prompt_id="c1")

    assert res.generated_token_ids == base_res.generated_token_ids
    assert res.extra["use_sdpa"] is True

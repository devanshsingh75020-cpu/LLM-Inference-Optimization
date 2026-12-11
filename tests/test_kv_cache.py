"""Tests for manual KV-cache vs. no-cache decoding equivalence."""

from llm_optimizer.baseline.runner import BaselineRunner
from llm_optimizer.optimizations.kv_cache import KVCacheRunner
from llm_optimizer.utils.config import AppConfig


def test_kv_cache_matches_no_cache_and_baseline_tokens(
    tiny_app_config: AppConfig,
    tiny_model,
    tiny_tokenizer,
) -> None:
    prompt = "explain kv cache in llm inference"

    base_runner = BaselineRunner(tiny_app_config, model=tiny_model, tokenizer=tiny_tokenizer)
    base_res = base_runner.generate(prompt, prompt_id="p1")

    cfg_cache = tiny_app_config.model_copy(
        update={"optimization": tiny_app_config.optimization.model_copy(update={"mode": "kv_cache", "use_kv_cache": True})}
    )
    kv_runner = KVCacheRunner(cfg_cache, model=tiny_model, tokenizer=tiny_tokenizer)
    kv_res = kv_runner.generate(prompt, prompt_id="p1")

    cfg_nocache = tiny_app_config.model_copy(
        update={"optimization": tiny_app_config.optimization.model_copy(update={"mode": "no_kv_cache", "use_kv_cache": False})}
    )
    nocache_runner = KVCacheRunner(cfg_nocache, model=tiny_model, tokenizer=tiny_tokenizer)
    nocache_res = nocache_runner.generate(prompt, prompt_id="p1")

    assert kv_res.generated_token_ids == base_res.generated_token_ids
    assert nocache_res.generated_token_ids == base_res.generated_token_ids
    assert kv_res.extra["use_kv_cache"] is True
    assert nocache_res.extra["use_kv_cache"] is False

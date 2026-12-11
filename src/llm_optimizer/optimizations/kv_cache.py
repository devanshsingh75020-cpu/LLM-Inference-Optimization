"""Manual autoregressive decoding runner comparing KV-cache vs. no-cache execution."""

from __future__ import annotations

import time

import torch
from transformers import DynamicCache

from llm_optimizer.baseline.runner import GenerationResult, get_eos_token_ids
from llm_optimizer.optimizations.base import BaseOptimizationRunner
from llm_optimizer.utils.config import AppConfig, set_seed
from llm_optimizer.utils.memory import MemoryTracker


def _select_next_token(
    logits: torch.Tensor,
    do_sample: bool,
    temperature: float,
) -> torch.Tensor:
    """Select next token ID of shape [batch, 1] from final-step logits [batch, vocab]."""
    if not do_sample or temperature <= 0.0:
        return torch.argmax(logits, dim=-1, keepdim=True)
    probs = torch.softmax(logits / temperature, dim=-1)
    return torch.multinomial(probs, num_samples=1)


class KVCacheRunner(BaseOptimizationRunner):
    """Explicit prefill + decode loop supporting use_kv_cache=True vs. False."""

    name: str = "kv_cache"

    def __init__(self, config: AppConfig, model=None, tokenizer=None) -> None:
        super().__init__(config, model=model, tokenizer=tokenizer)
        self.use_kv_cache = (
            False if config.optimization.mode == "no_kv_cache" else config.optimization.use_kv_cache
        )
        self.name = "kv_cache" if self.use_kv_cache else "no_kv_cache"

    def generate(
        self,
        prompt: str,
        prompt_id: str = "prompt",
        category: str = "default",
        max_new_tokens: int | None = None,
    ) -> GenerationResult:
        """Run manual autoregressive decoding with or without KV caching."""
        set_seed(self.config.seed)
        max_tokens = max_new_tokens or self.config.benchmark.max_new_tokens
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        input_ids: torch.Tensor = inputs["input_ids"]
        prompt_tokens = int(input_ids.shape[1])
        eos_ids = get_eos_token_ids(self.model, self.tokenizer)
        do_sample = self.config.benchmark.do_sample
        temperature = self.config.benchmark.temperature

        generated_ids: list[int] = []
        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(self.device)

        with MemoryTracker(self.device) as mem:
            start = time.perf_counter()
            first_token_time: float | None = None

            with torch.inference_mode():
                if self.use_kv_cache:
                    # Prefill: process full prompt once and populate DynamicCache
                    cache = DynamicCache()
                    outputs = self.model(
                        input_ids=input_ids,
                        past_key_values=cache,
                        use_cache=True,
                    )
                    next_token = _select_next_token(outputs.logits[:, -1, :], do_sample, temperature)
                    if self.device.type == "cuda" and torch.cuda.is_available():
                        torch.cuda.synchronize(self.device)
                    first_token_time = time.perf_counter()

                    tok_val = int(next_token.item())
                    generated_ids.append(tok_val)
                    past_kv = outputs.past_key_values

                    # Decode: feed only the latest token and reuse cached K/V tensors
                    for _ in range(max_tokens - 1):
                        if tok_val in eos_ids:
                            break
                        outputs = self.model(
                            input_ids=next_token,
                            past_key_values=past_kv,
                            use_cache=True,
                        )
                        next_token = _select_next_token(
                            outputs.logits[:, -1, :], do_sample, temperature
                        )
                        tok_val = int(next_token.item())
                        generated_ids.append(tok_val)
                        past_kv = outputs.past_key_values
                else:
                    # No KV cache: recompute full [prompt + generated] sequence at every step
                    seq_ids = input_ids
                    for step in range(max_tokens):
                        outputs = self.model(input_ids=seq_ids, use_cache=False)
                        next_token = _select_next_token(
                            outputs.logits[:, -1, :], do_sample, temperature
                        )
                        if step == 0:
                            if self.device.type == "cuda" and torch.cuda.is_available():
                                torch.cuda.synchronize(self.device)
                            first_token_time = time.perf_counter()

                        tok_val = int(next_token.item())
                        generated_ids.append(tok_val)
                        if tok_val in eos_ids:
                            break
                        seq_ids = torch.cat([seq_ids, next_token], dim=1)

            if self.device.type == "cuda" and torch.cuda.is_available():
                torch.cuda.synchronize(self.device)
            end = time.perf_counter()

        total_ms = (end - start) * 1000.0
        ttft_ms = (first_token_time - start) * 1000.0 if first_token_time else total_ms
        gen_count = len(generated_ids)
        tps = gen_count / (total_ms / 1000.0) if total_ms > 0 else 0.0
        peak_mb = mem.snapshot.peak_mb if mem.snapshot else 0.0

        return GenerationResult(
            prompt_id=prompt_id,
            category=category,
            prompt=prompt,
            generated_text=self.tokenizer.decode(generated_ids, skip_special_tokens=True),
            prompt_tokens=prompt_tokens,
            generated_tokens=gen_count,
            ttft_ms=round(ttft_ms, 3),
            total_latency_ms=round(total_ms, 3),
            tokens_per_sec=round(tps, 3),
            peak_memory_mb=round(peak_mb, 3),
            generated_token_ids=generated_ids,
            extra={"use_kv_cache": self.use_kv_cache, **self.opt_metadata},
        )

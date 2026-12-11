"""Speculative decoding runner using a small draft model and a target verifier model."""

from __future__ import annotations

import time

import torch
from transformers import DynamicCache, PreTrainedModel, PreTrainedTokenizerBase

from llm_optimizer.baseline.runner import (
    GenerationResult,
    get_eos_token_ids,
    load_model_and_tokenizer,
)
from llm_optimizer.optimizations.base import BaseOptimizationRunner
from llm_optimizer.optimizations.kv_cache import _select_next_token
from llm_optimizer.utils.config import AppConfig, set_seed
from llm_optimizer.utils.logging import get_logger
from llm_optimizer.utils.memory import MemoryTracker

logger = get_logger("optimizations.speculative")


def _crop_cache(cache: DynamicCache, target_length: int) -> None:
    """Crop DynamicCache in-place to `target_length` tokens."""
    cur_len = cache.get_seq_length()
    if cur_len > target_length:
        # transformers >=5 expects a negative delta indicating how many tail tokens to remove.
        cache.crop(-(cur_len - target_length))


class SpeculativeRunner(BaseOptimizationRunner):
    """Speculative decoding: draft model proposes K tokens, target model verifies in one pass."""

    name: str = "speculative"

    def __init__(
        self,
        config: AppConfig,
        model: PreTrainedModel | None = None,
        tokenizer: PreTrainedTokenizerBase | None = None,
        draft_model: PreTrainedModel | None = None,
    ) -> None:
        super().__init__(config, model=model, tokenizer=tokenizer)
        self.gamma = max(1, config.optimization.speculative_k)

        if draft_model is not None:
            self.draft_model = draft_model.to(self.device)
            self.draft_model.eval()
        else:
            draft_name = config.optimization.draft_model_name or config.model_name
            attn_impl = "sdpa" if config.optimization.use_sdpa else "eager"
            logger.info("Loading draft model '%s' for speculative decoding", draft_name)
            self.draft_model, _ = load_model_and_tokenizer(
                draft_name,
                self.device,
                self.dtype,
                attn_implementation=attn_impl,
            )

    def generate(
        self,
        prompt: str,
        prompt_id: str = "prompt",
        category: str = "default",
        max_new_tokens: int | None = None,
    ) -> GenerationResult:
        """Generate tokens using draft-and-verify speculative decoding with KV-cache rollback."""
        set_seed(self.config.seed)
        max_tokens = max_new_tokens or self.config.benchmark.max_new_tokens
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        input_ids: torch.Tensor = inputs["input_ids"]
        prompt_tokens = int(input_ids.shape[1])
        eos_ids = get_eos_token_ids(self.model, self.tokenizer)
        do_sample = self.config.benchmark.do_sample
        temperature = self.config.benchmark.temperature

        generated_ids: list[int] = []
        proposed_total = 0
        accepted_total = 0

        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(self.device)

        with MemoryTracker(self.device) as mem:
            start = time.perf_counter()
            first_token_time: float | None = None

            with torch.inference_mode():
                # 1. Prefill both draft and target models on the prompt
                target_cache = DynamicCache()
                draft_cache = DynamicCache()
                target_out = self.model(input_ids=input_ids, past_key_values=target_cache, use_cache=True)
                draft_out = self.draft_model(
                    input_ids=input_ids, past_key_values=draft_cache, use_cache=True
                )
                target_cache = target_out.past_key_values
                draft_cache = draft_out.past_key_values

                # Emit exact first token from target model prefill logits
                first_tok = _select_next_token(target_out.logits[:, -1, :], do_sample, temperature)
                if self.device.type == "cuda" and torch.cuda.is_available():
                    torch.cuda.synchronize(self.device)
                first_token_time = time.perf_counter()

                last_accepted = int(first_tok.item())
                generated_ids.append(last_accepted)
                prefix_len = prompt_tokens + 1

                # Advance draft cache with the first accepted token so both caches align on prefix_len
                draft_step_tok = first_tok
                if last_accepted not in eos_ids:
                    while len(generated_ids) < max_tokens:
                        remaining = max_tokens - len(generated_ids)
                        k = min(self.gamma, remaining)

                        # 2. Draft model proposes k tokens autoregressively
                        draft_tokens: list[int] = []
                        draft_probs_list: list[torch.Tensor] = []
                        cur_tok = draft_step_tok
                        for _ in range(k):
                            d_out = self.draft_model(
                                input_ids=cur_tok, past_key_values=draft_cache, use_cache=True
                            )
                            draft_cache = d_out.past_key_values
                            logits = d_out.logits[:, -1, :]
                            if do_sample and temperature > 0.0:
                                probs = torch.softmax(logits / temperature, dim=-1)
                                next_d = torch.multinomial(probs, num_samples=1)
                                draft_probs_list.append(probs)
                            else:
                                next_d = torch.argmax(logits, dim=-1, keepdim=True)
                            draft_tokens.append(int(next_d.item()))
                            cur_tok = next_d

                        proposed_total += k

                        # 3. Target verifies [last_accepted_token, draft_1, ..., draft_k] in ONE forward pass
                        verify_ids = torch.tensor(
                            [[last_accepted, *draft_tokens]],
                            dtype=input_ids.dtype,
                            device=self.device,
                        )
                        t_out = self.model(
                            input_ids=verify_ids, past_key_values=target_cache, use_cache=True
                        )
                        target_cache = t_out.past_key_values
                        # target_logits[:, i, :] predicts token after verify_ids[:, i]
                        target_logits = t_out.logits[0]  # shape: [k + 1, vocab]

                        # 4. Verify each proposed draft token
                        accepted_in_round = 0
                        hit_eos = False
                        replacement_tok: int | None = None

                        for i in range(k):
                            d_tok = draft_tokens[i]
                            t_logits_i = target_logits[i]
                            if not do_sample or temperature <= 0.0:
                                t_tok = int(torch.argmax(t_logits_i, dim=-1).item())
                                if d_tok == t_tok:
                                    accepted_in_round += 1
                                    generated_ids.append(d_tok)
                                    if d_tok in eos_ids:
                                        hit_eos = True
                                        break
                                else:
                                    replacement_tok = t_tok
                                    break
                            else:
                                q_probs = draft_probs_list[i][0]
                                p_probs = torch.softmax(t_logits_i / temperature, dim=-1)
                                q_val = float(q_probs[d_tok].item())
                                p_val = float(p_probs[d_tok].item())
                                accept_prob = min(1.0, p_val / max(q_val, 1e-12))
                                if torch.rand(1).item() <= accept_prob:
                                    accepted_in_round += 1
                                    generated_ids.append(d_tok)
                                    if d_tok in eos_ids:
                                        hit_eos = True
                                        break
                                else:
                                    residual = torch.clamp(p_probs - q_probs, min=0.0)
                                    if float(residual.sum().item()) > 0:
                                        residual = residual / residual.sum()
                                        replacement_tok = int(
                                            torch.multinomial(residual, num_samples=1).item()
                                        )
                                    else:
                                        replacement_tok = int(
                                            torch.multinomial(p_probs, num_samples=1).item()
                                        )
                                    break

                        accepted_total += accepted_in_round

                        if hit_eos or len(generated_ids) >= max_tokens:
                            break

                        # If all k draft tokens were accepted, sample/take the bonus token from target_logits[k]
                        if replacement_tok is None:
                            bonus_logits = target_logits[k : k + 1]
                            bonus_tok = _select_next_token(bonus_logits, do_sample, temperature)
                            bonus_val = int(bonus_tok.item())
                            generated_ids.append(bonus_val)
                            last_accepted = bonus_val
                            prefix_len += k + 1
                            # Target cache currently holds prefix_len - 1 (last_accepted + k drafts = k+1 added)
                            # Wait: before verify, target_cache had `prefix_len - 1` entries.
                            # verify_ids had `k + 1` tokens, so target_cache now has `(prefix_len - 1) + k + 1 = prefix_len + k`.
                            # Crop target_cache to `prefix_len - 1` (everything before bonus token)!
                            # And draft_cache had `prefix_len - 1 + k` -> crop draft_cache to `prefix_len - 1`?
                            # Better: track exact cached length!
                        else:
                            generated_ids.append(replacement_tok)
                            last_accepted = replacement_tok
                            prefix_len += accepted_in_round + 1

                        # Synchronize both KV caches so both hold everything BEFORE `last_accepted`.
                        # Total generated tokens so far = len(generated_ids), so cached tokens before
                        # `last_accepted` = prompt_tokens + len(generated_ids) - 1.
                        target_cached_len = prompt_tokens + len(generated_ids) - 1
                        _crop_cache(target_cache, target_cached_len)
                        _crop_cache(draft_cache, target_cached_len)
                        # If all k were accepted, draft_cache has prompt_tokens + len(generated_ids) - 2
                        # because draft didn't see the k-th token as input yet; feed missing token(s) if short!
                        if draft_cache.get_seq_length() < target_cached_len:
                            missing_start = draft_cache.get_seq_length() - prompt_tokens
                            missing_tokens = generated_ids[missing_start:-1]
                            if missing_tokens:
                                missing_tensor = torch.tensor(
                                    [missing_tokens], dtype=input_ids.dtype, device=self.device
                                )
                                d_sync = self.draft_model(
                                    input_ids=missing_tensor,
                                    past_key_values=draft_cache,
                                    use_cache=True,
                                )
                                draft_cache = d_sync.past_key_values

                        draft_step_tok = torch.tensor(
                            [[last_accepted]], dtype=input_ids.dtype, device=self.device
                        )
                        if last_accepted in eos_ids:
                            break

            if self.device.type == "cuda" and torch.cuda.is_available():
                torch.cuda.synchronize(self.device)
            end = time.perf_counter()

        total_ms = (end - start) * 1000.0
        ttft_ms = (first_token_time - start) * 1000.0 if first_token_time else total_ms
        gen_count = len(generated_ids)
        tps = gen_count / (total_ms / 1000.0) if total_ms > 0 else 0.0
        peak_mb = mem.snapshot.peak_mb if mem.snapshot else 0.0
        acc_rate = round(accepted_total / proposed_total, 4) if proposed_total > 0 else 0.0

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
            extra={
                "gamma": self.gamma,
                "proposed_tokens": proposed_total,
                "accepted_tokens": accepted_total,
                "acceptance_rate": acc_rate,
                **self.opt_metadata,
            },
        )

"""Static padded batching and iteration-level continuous batching runners."""

from __future__ import annotations

import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from typing import Any

import torch
from transformers import DynamicCache

from llm_optimizer.baseline.runner import GenerationResult, get_eos_token_ids
from llm_optimizer.benchmark.prompts import BenchmarkPrompt
from llm_optimizer.optimizations.base import BaseOptimizationRunner
from llm_optimizer.optimizations.kv_cache import _select_next_token
from llm_optimizer.utils.config import AppConfig, set_seed
from llm_optimizer.utils.memory import MemoryTracker


def _merge_slot_caches(
    caches: list[DynamicCache],
    device: torch.device,
) -> tuple[DynamicCache, torch.Tensor, torch.Tensor]:
    """Left-pad per-slot DynamicCaches into one batched DynamicCache + mask + next position_ids."""
    seq_lens = [c.get_seq_length() for c in caches]
    max_len = max(seq_lens)
    batch_size = len(caches)

    merged = DynamicCache()
    num_layers = len(caches[0].layers)
    for layer_idx in range(num_layers):
        sample_k = caches[0].layers[layer_idx].keys
        _, n_heads, _, head_dim = sample_k.shape
        k_dtype = sample_k.dtype

        k_batch = torch.zeros((batch_size, n_heads, max_len, head_dim), dtype=k_dtype, device=device)
        v_batch = torch.zeros((batch_size, n_heads, max_len, head_dim), dtype=k_dtype, device=device)
        for idx, cache in enumerate(caches):
            slen = seq_lens[idx]
            pad = max_len - slen
            k_batch[idx, :, pad:, :] = cache.layers[layer_idx].keys[0]
            v_batch[idx, :, pad:, :] = cache.layers[layer_idx].values[0]
        merged.update(k_batch, v_batch, layer_idx)

    # Attention mask covers [max_len cached positions + 1 current decode token]
    attn_mask = torch.zeros((batch_size, max_len + 1), dtype=torch.long, device=device)
    position_ids = torch.zeros((batch_size, 1), dtype=torch.long, device=device)
    for idx, slen in enumerate(seq_lens):
        pad = max_len - slen
        attn_mask[idx, pad:] = 1
        position_ids[idx, 0] = slen

    return merged, attn_mask, position_ids


def _split_slot_caches(
    merged: DynamicCache,
    seq_lens: list[int],
) -> list[DynamicCache]:
    """Extract unpadded per-slot DynamicCaches after a batched decode step."""
    max_len_prev = max(seq_lens)
    out_caches: list[DynamicCache] = []
    num_layers = len(merged.layers)
    for idx, prev_len in enumerate(seq_lens):
        pad = max_len_prev - prev_len
        slot_cache = DynamicCache()
        for layer_idx in range(num_layers):
            # Slice from `pad` to end (`max_len_prev + 1`) -> exact length `prev_len + 1`
            k_slice = merged.layers[layer_idx].keys[idx : idx + 1, :, pad:, :].contiguous()
            v_slice = merged.layers[layer_idx].values[idx : idx + 1, :, pad:, :].contiguous()
            slot_cache.update(k_slice, v_slice, layer_idx)
        out_caches.append(slot_cache)
    return out_caches


class StaticBatchRunner(BaseOptimizationRunner):
    """Static left-padded batching runner (waits for longest sequence in batch)."""

    name: str = "static_batch"

    def __init__(self, config: AppConfig, model=None, tokenizer=None) -> None:
        super().__init__(config, model=model, tokenizer=tokenizer)
        self.batch_size = max(1, config.optimization.batch_size)

    def generate(
        self,
        prompt: str,
        prompt_id: str = "prompt",
        category: str = "default",
        max_new_tokens: int | None = None,
    ) -> GenerationResult:
        """Run single prompt via generate_batch for uniform interface."""
        item = BenchmarkPrompt(prompt_id=prompt_id, category=category, prompt=prompt)
        return self.generate_batch([item], max_new_tokens=max_new_tokens)[0]

    def generate_batch(
        self,
        prompts: list[BenchmarkPrompt],
        max_new_tokens: int | None = None,
    ) -> list[GenerationResult]:
        """Process prompts in fixed left-padded batches of size `batch_size`."""
        set_seed(self.config.seed)
        max_tokens = max_new_tokens or self.config.benchmark.max_new_tokens
        eos_ids = get_eos_token_ids(self.model, self.tokenizer)
        do_sample = self.config.benchmark.do_sample
        temperature = self.config.benchmark.temperature
        results: list[GenerationResult] = []

        for start_idx in range(0, len(prompts), self.batch_size):
            chunk = prompts[start_idx : start_idx + self.batch_size]
            texts = [p.prompt for p in chunk]
            enc = self.tokenizer(texts, return_tensors="pt", padding=True).to(self.device)
            input_ids = enc["input_ids"]
            attention_mask = enc["attention_mask"]
            prompt_token_counts = attention_mask.sum(dim=1).tolist()
            bsz = input_ids.shape[0]
            group_id = f"static_{uuid.uuid4().hex[:8]}"

            if self.device.type == "cuda" and torch.cuda.is_available():
                torch.cuda.synchronize(self.device)

            with MemoryTracker(self.device) as mem:
                t0 = time.perf_counter()
                first_token_time: float | None = None
                finished = [False] * bsz
                generated_per_seq: list[list[int]] = [[] for _ in range(bsz)]

                with torch.inference_mode():
                    cache = DynamicCache()
                    pos_ids = attention_mask.long().cumsum(-1) - 1
                    pos_ids.masked_fill_(attention_mask == 0, 0)

                    outputs = self.model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        position_ids=pos_ids,
                        past_key_values=cache,
                        use_cache=True,
                    )
                    next_tokens = _select_next_token(outputs.logits[:, -1, :], do_sample, temperature)
                    if self.device.type == "cuda" and torch.cuda.is_available():
                        torch.cuda.synchronize(self.device)
                    first_token_time = time.perf_counter()

                    past_kv = outputs.past_key_values
                    for i in range(bsz):
                        tok = int(next_tokens[i, 0].item())
                        generated_per_seq[i].append(tok)
                        if tok in eos_ids:
                            finished[i] = True

                    cur_mask = attention_mask
                    for _ in range(max_tokens - 1):
                        if all(finished):
                            break
                        cur_mask = torch.cat(
                            [cur_mask, torch.ones((bsz, 1), dtype=cur_mask.dtype, device=self.device)],
                            dim=1,
                        )
                        next_pos = (cur_mask.long().sum(dim=1, keepdim=True) - 1).clamp(min=0)
                        outputs = self.model(
                            input_ids=next_tokens,
                            attention_mask=cur_mask,
                            position_ids=next_pos,
                            past_key_values=past_kv,
                            use_cache=True,
                        )
                        next_tokens = _select_next_token(
                            outputs.logits[:, -1, :], do_sample, temperature
                        )
                        past_kv = outputs.past_key_values
                        for i in range(bsz):
                            if not finished[i]:
                                tok = int(next_tokens[i, 0].item())
                                generated_per_seq[i].append(tok)
                                if tok in eos_ids:
                                    finished[i] = True

                if self.device.type == "cuda" and torch.cuda.is_available():
                    torch.cuda.synchronize(self.device)
                t1 = time.perf_counter()

            wall_ms = (t1 - t0) * 1000.0
            ttft_ms = (first_token_time - t0) * 1000.0 if first_token_time else wall_ms
            peak_mb = mem.snapshot.peak_mb if mem.snapshot else 0.0
            total_batch_tokens = sum(len(g) for g in generated_per_seq)
            batch_tps = total_batch_tokens / (wall_ms / 1000.0) if wall_ms > 0 else 0.0

            for i, p in enumerate(chunk):
                gen_ids = generated_per_seq[i]
                results.append(
                    GenerationResult(
                        prompt_id=p.prompt_id,
                        category=p.category,
                        prompt=p.prompt,
                        generated_text=self.tokenizer.decode(gen_ids, skip_special_tokens=True),
                        prompt_tokens=int(prompt_token_counts[i]),
                        generated_tokens=len(gen_ids),
                        ttft_ms=round(ttft_ms, 3),
                        total_latency_ms=round(wall_ms, 3),
                        tokens_per_sec=round(batch_tps, 3),
                        peak_memory_mb=round(peak_mb, 3),
                        generated_token_ids=gen_ids,
                        extra={
                            "batch_size": bsz,
                            "wall_group_id": group_id,
                            "wall_time_ms": round(wall_ms, 3),
                            **self.opt_metadata,
                        },
                    )
                )

        return results


@dataclass
class _ActiveSlot:
    """In-flight sequence inside the continuous-batching scheduler."""

    order_idx: int
    prompt_item: BenchmarkPrompt
    prompt_tokens: int
    max_new_tokens: int
    start_time: float
    ttft_ms: float
    cache: DynamicCache
    next_token: torch.Tensor
    generated_ids: list[int] = field(default_factory=list)


class ContinuousBatchRunner(BaseOptimizationRunner):
    """Iteration-level continuous batching runner eliminating head-of-line blocking."""

    name: str = "continuous_batch"

    def __init__(self, config: AppConfig, model=None, tokenizer=None) -> None:
        super().__init__(config, model=model, tokenizer=tokenizer)
        self.max_batch_size = max(1, config.optimization.batch_size)

    def generate(
        self,
        prompt: str,
        prompt_id: str = "prompt",
        category: str = "default",
        max_new_tokens: int | None = None,
    ) -> GenerationResult:
        """Run single prompt via generate_batch."""
        item = BenchmarkPrompt(prompt_id=prompt_id, category=category, prompt=prompt)
        return self.generate_batch([item], max_new_tokens=max_new_tokens)[0]

    def generate_batch(
        self,
        prompts: list[BenchmarkPrompt],
        max_new_tokens: int | None = None,
    ) -> list[GenerationResult]:
        """Schedule all prompts using iteration-level admission and immediate completion eviction."""
        set_seed(self.config.seed)
        max_tokens = max_new_tokens or self.config.benchmark.max_new_tokens
        eos_ids = get_eos_token_ids(self.model, self.tokenizer)
        do_sample = self.config.benchmark.do_sample
        temperature = self.config.benchmark.temperature

        pending: deque[tuple[int, BenchmarkPrompt]] = deque(enumerate(prompts))
        active: list[_ActiveSlot] = []
        completed: dict[int, GenerationResult] = {}
        group_id = f"cont_{uuid.uuid4().hex[:8]}"

        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(self.device)

        with MemoryTracker(self.device) as mem:
            suite_start = time.perf_counter()

            with torch.inference_mode():
                while pending or active:
                    # 1. Admit queued prompts into free slots (prefill immediately -> low TTFT)
                    while pending and len(active) < self.max_batch_size:
                        order_idx, item = pending.popleft()
                        req_start = time.perf_counter()
                        enc = self.tokenizer(item.prompt, return_tensors="pt").to(self.device)
                        input_ids = enc["input_ids"]
                        prompt_tokens = int(input_ids.shape[1])

                        slot_cache = DynamicCache()
                        out = self.model(
                            input_ids=input_ids,
                            past_key_values=slot_cache,
                            use_cache=True,
                        )
                        next_tok = _select_next_token(out.logits[:, -1, :], do_sample, temperature)
                        first_tok_time = time.perf_counter()
                        ttft_ms = (first_tok_time - req_start) * 1000.0
                        tok_val = int(next_tok.item())

                        slot = _ActiveSlot(
                            order_idx=order_idx,
                            prompt_item=item,
                            prompt_tokens=prompt_tokens,
                            max_new_tokens=max_tokens,
                            start_time=req_start,
                            ttft_ms=ttft_ms,
                            cache=out.past_key_values,
                            next_token=next_tok,
                            generated_ids=[tok_val],
                        )
                        if (tok_val in eos_ids) or max_tokens <= 1:
                            end_time = time.perf_counter()
                            completed[order_idx] = self._finalize_slot(
                                slot, end_time, group_id, mem
                            )
                        else:
                            active.append(slot)

                    if not active:
                        continue

                    # 2. Execute one batched decode step across all active sequences
                    if len(active) == 1:
                        slot = active[0]
                        out = self.model(
                            input_ids=slot.next_token,
                            past_key_values=slot.cache,
                            use_cache=True,
                        )
                        next_tokens = _select_next_token(out.logits[:, -1, :], do_sample, temperature)
                        slot.cache = out.past_key_values
                        slot.next_token = next_tokens
                        tok_val = int(next_tokens.item())
                        slot.generated_ids.append(tok_val)
                    else:
                        seq_lens = [s.cache.get_seq_length() for s in active]
                        merged_cache, attn_mask, pos_ids = _merge_slot_caches(
                            [s.cache for s in active], self.device
                        )
                        step_input = torch.cat([s.next_token for s in active], dim=0)
                        out = self.model(
                            input_ids=step_input,
                            attention_mask=attn_mask,
                            position_ids=pos_ids,
                            past_key_values=merged_cache,
                            use_cache=True,
                        )
                        next_tokens = _select_next_token(out.logits[:, -1, :], do_sample, temperature)
                        updated_caches = _split_slot_caches(out.past_key_values, seq_lens)
                        for idx, slot in enumerate(active):
                            slot.cache = updated_caches[idx]
                            slot.next_token = next_tokens[idx : idx + 1]
                            slot.generated_ids.append(int(slot.next_token.item()))

                    # 3. Evict finished sequences immediately so queued prompts can take their slot
                    still_active: list[_ActiveSlot] = []
                    now = time.perf_counter()
                    for slot in active:
                        last_tok = slot.generated_ids[-1]
                        done = (last_tok in eos_ids) or (
                            len(slot.generated_ids) >= slot.max_new_tokens
                        )
                        if done:
                            completed[slot.order_idx] = self._finalize_slot(slot, now, group_id, mem)
                        else:
                            still_active.append(slot)
                    active = still_active

            if self.device.type == "cuda" and torch.cuda.is_available():
                torch.cuda.synchronize(self.device)
            suite_end = time.perf_counter()

        wall_ms = (suite_end - suite_start) * 1000.0
        peak_mb = mem.snapshot.peak_mb if mem.snapshot else 0.0
        total_tokens = sum(r.generated_tokens for r in completed.values())
        agg_tps = total_tokens / (wall_ms / 1000.0) if wall_ms > 0 else 0.0

        ordered: list[GenerationResult] = []
        for idx in range(len(prompts)):
            res = completed[idx]
            res.peak_memory_mb = round(peak_mb, 3)
            res.tokens_per_sec = round(agg_tps, 3)
            res.extra["wall_time_ms"] = round(wall_ms, 3)
            ordered.append(res)
        return ordered

    def _finalize_slot(
        self,
        slot: _ActiveSlot,
        end_time: float,
        group_id: str,
        mem: Any,
    ) -> GenerationResult:
        latency_ms = (end_time - slot.start_time) * 1000.0
        return GenerationResult(
            prompt_id=slot.prompt_item.prompt_id,
            category=slot.prompt_item.category,
            prompt=slot.prompt_item.prompt,
            generated_text=self.tokenizer.decode(slot.generated_ids, skip_special_tokens=True),
            prompt_tokens=slot.prompt_tokens,
            generated_tokens=len(slot.generated_ids),
            ttft_ms=round(slot.ttft_ms, 3),
            total_latency_ms=round(latency_ms, 3),
            tokens_per_sec=0.0,
            peak_memory_mb=0.0,
            generated_token_ids=list(slot.generated_ids),
            extra={
                "max_batch_size": self.max_batch_size,
                "wall_group_id": group_id,
                **self.opt_metadata,
            },
        )

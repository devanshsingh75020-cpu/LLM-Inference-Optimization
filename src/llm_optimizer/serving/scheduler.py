"""Async continuous-batching request scheduler for FastAPI LLM serving."""

from __future__ import annotations

import asyncio
import contextlib
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from typing import Any

import torch
from transformers import DynamicCache, PreTrainedModel, PreTrainedTokenizerBase

from llm_optimizer.baseline.runner import load_model_and_tokenizer
from llm_optimizer.benchmark.metrics import compute_percentiles
from llm_optimizer.optimizations.base import apply_composable_model_optimizations
from llm_optimizer.optimizations.batching import _merge_slot_caches, _split_slot_caches
from llm_optimizer.optimizations.kv_cache import _select_next_token
from llm_optimizer.utils.config import AppConfig, OptimizationConfig, resolve_device, resolve_dtype
from llm_optimizer.utils.logging import get_logger

logger = get_logger("serving.scheduler")


@dataclass
class TokenEvent:
    """Single streamed token payload emitted by the scheduler."""

    token: str
    token_id: int
    finished: bool = False
    ttft_ms: float | None = None
    latency_ms: float | None = None
    error: str | None = None


@dataclass
class ServingRequest:
    """Queued generation request with an async token stream queue."""

    request_id: str
    prompt: str
    max_new_tokens: int
    do_sample: bool
    temperature: float
    enqueue_time: float
    token_queue: asyncio.Queue[TokenEvent | None] = field(default_factory=asyncio.Queue)


@dataclass
class _ServerSlot:
    """Active in-flight decoding slot managed by the scheduler loop."""

    req: ServingRequest
    cache: DynamicCache
    next_token: torch.Tensor
    generated_ids: list[int]
    ttft_ms: float
    decoded_text_len: int = 0


class ContinuousBatchScheduler:
    """Iteration-level continuous batching engine powering SSE streaming endpoints."""

    def __init__(
        self,
        config: AppConfig,
        model: PreTrainedModel | None = None,
        tokenizer: PreTrainedTokenizerBase | None = None,
    ) -> None:
        self.config = config
        self.device = resolve_device(config.device)
        self.dtype = resolve_dtype(config.dtype, self.device)
        self._injected_model = model is not None

        if model is not None and tokenizer is not None:
            self.model = model.to(self.device)
            self.model.eval()
            self.tokenizer = tokenizer
        else:
            attn_impl = "sdpa" if config.optimization.use_sdpa else "eager"
            self.model, self.tokenizer = load_model_and_tokenizer(
                config.model_name, self.device, self.dtype, attn_implementation=attn_impl
            )
            self.model, _ = apply_composable_model_optimizations(
                self.model, config, self.device
            )

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"

        self.pending: deque[ServingRequest] = deque()
        self.active: list[_ServerSlot] = []
        self._wakeup = asyncio.Event()
        self._model_lock = asyncio.Lock()
        self._worker_task: asyncio.Task[None] | None = None
        self._running = False

        # Live telemetry counters
        self.total_requests = 0
        self.completed_requests = 0
        self.total_generated_tokens = 0
        self.latencies_ms: deque[float] = deque(maxlen=500)
        self.ttfts_ms: deque[float] = deque(maxlen=500)
        self._service_start_time = time.perf_counter()

    async def start(self) -> None:
        """Start the background continuous-batching scheduler loop."""
        if self._running:
            return
        self._running = True
        self._service_start_time = time.perf_counter()
        self._worker_task = asyncio.create_task(self._run_loop())
        logger.info(
            "ContinuousBatchScheduler started (max_batch_size=%d, device=%s)",
            self.config.serving.max_batch_size,
            self.device,
        )

    async def stop(self) -> None:
        """Stop the background scheduler loop cleanly."""
        self._running = False
        self._wakeup.set()
        if self._worker_task is not None:
            self._worker_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._worker_task
            self._worker_task = None

    async def submit(
        self,
        prompt: str,
        max_new_tokens: int = 64,
        do_sample: bool = False,
        temperature: float = 0.0,
    ) -> ServingRequest:
        """Enqueue a new generation request and wake up the scheduler."""
        if len(self.pending) >= self.config.serving.max_queue_size:
            raise RuntimeError("Request queue is full; try again shortly.")
        req = ServingRequest(
            request_id=uuid.uuid4().hex[:12],
            prompt=prompt,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            temperature=temperature,
            enqueue_time=time.perf_counter(),
        )
        self.total_requests += 1
        self.pending.append(req)
        self._wakeup.set()
        return req

    async def switch_optimizations(self, opt_update: dict[str, Any]) -> dict[str, Any]:
        """Update optimization configuration at runtime (reloading model if needed)."""
        async with self._model_lock:
            new_opt = OptimizationConfig.model_validate(
                {**self.config.optimization.model_dump(), **opt_update}
            )
            self.config = self.config.model_copy(update={"optimization": new_opt})
            if not self._injected_model:
                attn_impl = "sdpa" if new_opt.use_sdpa else "eager"
                model, tok = load_model_and_tokenizer(
                    self.config.model_name, self.device, self.dtype, attn_implementation=attn_impl
                )
                model, _ = apply_composable_model_optimizations(model, self.config, self.device)
                self.model = model
                self.tokenizer = tok
            if "batch_size" in opt_update:
                self.config.serving.max_batch_size = max(1, int(opt_update["batch_size"]))
            return self.config.optimization.model_dump()

    def get_metrics(self) -> dict[str, Any]:
        """Return current queue, throughput, latency, and optimization status metrics."""
        lat_list = list(self.latencies_ms)
        ttft_list = list(self.ttfts_ms)
        p50_lat, p95_lat = compute_percentiles(lat_list)
        p50_ttft, p95_ttft = compute_percentiles(ttft_list)
        elapsed_s = max(1e-6, time.perf_counter() - self._service_start_time)
        tps = self.total_generated_tokens / elapsed_s if self.total_generated_tokens > 0 else 0.0

        return {
            "queue_length": len(self.pending),
            "active_batch_size": len(self.active),
            "max_batch_size": self.config.serving.max_batch_size,
            "total_requests": self.total_requests,
            "completed_requests": self.completed_requests,
            "total_generated_tokens": self.total_generated_tokens,
            "tokens_per_sec": round(tps, 3),
            "mean_ttft_ms": round(sum(ttft_list) / len(ttft_list), 3) if ttft_list else 0.0,
            "p50_ttft_ms": round(p50_ttft, 3),
            "p95_ttft_ms": round(p95_ttft, 3),
            "p50_latency_ms": round(p50_lat, 3),
            "p95_latency_ms": round(p95_lat, 3),
            "optimization": self.config.optimization.model_dump(),
        }

    def _emit_delta(self, slot: _ServerSlot, finished: bool, latency_ms: float | None = None) -> TokenEvent:
        """Decode incremental UTF-8 text delta for a newly generated token."""
        full_text = self.tokenizer.decode(slot.generated_ids, skip_special_tokens=True)
        delta = full_text[slot.decoded_text_len :]
        slot.decoded_text_len = len(full_text)
        return TokenEvent(
            token=delta,
            token_id=slot.generated_ids[-1],
            finished=finished,
            ttft_ms=round(slot.ttft_ms, 3) if len(slot.generated_ids) == 1 else None,
            latency_ms=round(latency_ms, 3) if latency_ms is not None else None,
        )

    def _prefill_sync(self, req: ServingRequest) -> tuple[_ServerSlot, bool]:
        """Run synchronous prefill for one admitted request (executed in worker thread)."""
        enc = self.tokenizer(req.prompt, return_tensors="pt").to(self.device)
        cache = DynamicCache()
        with torch.inference_mode():
            out = self.model(input_ids=enc["input_ids"], past_key_values=cache, use_cache=True)
            next_tok = _select_next_token(out.logits[:, -1, :], req.do_sample, req.temperature)

        ttft_ms = (time.perf_counter() - req.enqueue_time) * 1000.0
        tok_val = int(next_tok.item())
        eos_id = self.tokenizer.eos_token_id
        done = (eos_id is not None and tok_val == eos_id) or req.max_new_tokens <= 1
        slot = _ServerSlot(
            req=req,
            cache=out.past_key_values,
            next_token=next_tok,
            generated_ids=[tok_val],
            ttft_ms=ttft_ms,
        )
        return slot, done

    def _decode_step_sync(self) -> list[tuple[_ServerSlot, bool]]:
        """Run one batched decode step across all active slots (executed in worker thread)."""
        eos_id = self.tokenizer.eos_token_id
        with torch.inference_mode():
            if len(self.active) == 1:
                slot = self.active[0]
                out = self.model(
                    input_ids=slot.next_token,
                    past_key_values=slot.cache,
                    use_cache=True,
                )
                next_tokens = _select_next_token(
                    out.logits[:, -1, :], slot.req.do_sample, slot.req.temperature
                )
                slot.cache = out.past_key_values
                slot.next_token = next_tokens
                slot.generated_ids.append(int(next_tokens.item()))
            else:
                seq_lens = [s.cache.get_seq_length() for s in self.active]
                merged_cache, attn_mask, pos_ids = _merge_slot_caches(
                    [s.cache for s in self.active], self.device
                )
                step_input = torch.cat([s.next_token for s in self.active], dim=0)
                out = self.model(
                    input_ids=step_input,
                    attention_mask=attn_mask,
                    position_ids=pos_ids,
                    past_key_values=merged_cache,
                    use_cache=True,
                )
                # Use greedy/temp of first request in batch if mixed, or per-slot sampling
                logits = out.logits[:, -1, :]
                updated_caches = _split_slot_caches(out.past_key_values, seq_lens)
                for idx, slot in enumerate(self.active):
                    tok_t = _select_next_token(
                        logits[idx : idx + 1], slot.req.do_sample, slot.req.temperature
                    )
                    slot.cache = updated_caches[idx]
                    slot.next_token = tok_t
                    slot.generated_ids.append(int(tok_t.item()))

        results: list[tuple[_ServerSlot, bool]] = []
        for slot in self.active:
            last_tok = slot.generated_ids[-1]
            done = (eos_id is not None and last_tok == eos_id) or (
                len(slot.generated_ids) >= slot.req.max_new_tokens
            )
            results.append((slot, done))
        return results

    async def _run_loop(self) -> None:
        """Main continuous-batching scheduler loop."""
        poll_s = self.config.serving.poll_interval_ms / 1000.0
        while self._running:
            if not self.pending and not self.active:
                self._wakeup.clear()
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(self._wakeup.wait(), timeout=poll_s)
                continue

            async with self._model_lock:
                # 1. Admit queued requests into available slots
                while self.pending and len(self.active) < self.config.serving.max_batch_size:
                    req = self.pending.popleft()
                    try:
                        slot, done = await asyncio.to_thread(self._prefill_sync, req)
                        self.total_generated_tokens += 1
                        self.ttfts_ms.append(slot.ttft_ms)
                        lat_ms = (
                            (time.perf_counter() - req.enqueue_time) * 1000.0 if done else None
                        )
                        await req.token_queue.put(self._emit_delta(slot, done, lat_ms))
                        if done:
                            self.completed_requests += 1
                            if lat_ms is not None:
                                self.latencies_ms.append(lat_ms)
                            await req.token_queue.put(None)
                        else:
                            self.active.append(slot)
                    except Exception as exc:
                        logger.exception("Error prefilling request %s", req.request_id)
                        await req.token_queue.put(
                            TokenEvent(token="", token_id=-1, finished=True, error=str(exc))
                        )
                        await req.token_queue.put(None)

                # 2. Run one batched decode iteration across active slots
                if self.active:
                    try:
                        step_outcomes = await asyncio.to_thread(self._decode_step_sync)
                        still_active: list[_ServerSlot] = []
                        now = time.perf_counter()
                        for slot, done in step_outcomes:
                            self.total_generated_tokens += 1
                            lat_ms = (now - slot.req.enqueue_time) * 1000.0 if done else None
                            await slot.req.token_queue.put(self._emit_delta(slot, done, lat_ms))
                            if done:
                                self.completed_requests += 1
                                if lat_ms is not None:
                                    self.latencies_ms.append(lat_ms)
                                await slot.req.token_queue.put(None)
                            else:
                                still_active.append(slot)
                        self.active = still_active
                    except Exception as exc:
                        logger.exception("Error in decode step")
                        for slot in self.active:
                            await slot.req.token_queue.put(
                                TokenEvent(token="", token_id=-1, finished=True, error=str(exc))
                            )
                            await slot.req.token_queue.put(None)
                        self.active.clear()

            # Yield control briefly so incoming HTTP/SSE coroutines run smoothly
            await asyncio.sleep(0)

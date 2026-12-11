"""Shared inference result types and baseline Hugging Face runner."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Any

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)
from transformers.generation.streamers import BaseStreamer

from llm_optimizer.utils.config import AppConfig, resolve_device, resolve_dtype, set_seed
from llm_optimizer.utils.logging import get_logger
from llm_optimizer.utils.memory import MemoryTracker

logger = get_logger("baseline.runner")


@dataclass
class GenerationResult:
    """Measured outputs and performance telemetry for a single generation call."""

    prompt_id: str
    category: str
    prompt: str
    generated_text: str
    prompt_tokens: int
    generated_tokens: int
    ttft_ms: float
    total_latency_ms: float
    tokens_per_sec: float
    peak_memory_mb: float
    generated_token_ids: list[int] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize result to a JSON-friendly dictionary."""
        return asdict(self)


class _TTFTStreamer(BaseStreamer):
    """Minimal HF streamer that captures wall-clock timestamp of the first generated token."""

    def __init__(self, start_time: float, device: torch.device) -> None:
        self.start_time = start_time
        self.device = device
        self._seen_prompt = False
        self.first_token_time: float | None = None

    def put(self, value: torch.Tensor) -> None:
        # HF generate() calls put(input_ids) once before decoding, then once per decoded step.
        if not self._seen_prompt:
            self._seen_prompt = True
            return
        if self.first_token_time is None:
            if self.device.type == "cuda" and torch.cuda.is_available():
                torch.cuda.synchronize(self.device)
            self.first_token_time = time.perf_counter()

    def end(self) -> None:
        pass


def get_eos_token_ids(model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase) -> set[int]:
    """Collect all EOS token IDs from tokenizer and model generation_config."""
    eos_ids: set[int] = set()
    if tokenizer.eos_token_id is not None:
        eos_ids.add(int(tokenizer.eos_token_id))
    gen_cfg = getattr(model, "generation_config", None)
    cfg_eos = getattr(gen_cfg, "eos_token_id", None) if gen_cfg is not None else None
    if isinstance(cfg_eos, int):
        eos_ids.add(cfg_eos)
    elif isinstance(cfg_eos, (list, tuple, set)):
        eos_ids.update(int(x) for x in cfg_eos)
    return eos_ids


def load_model_and_tokenizer(
    model_name: str,
    device: torch.device,
    dtype: torch.dtype,
    attn_implementation: str | None = None,
) -> tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    """Load a causal LM and tokenizer onto the target device with pad token configured."""
    logger.info("Loading tokenizer and model '%s' on %s (%s)", model_name, device, dtype)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if getattr(tokenizer, "padding_side", None) != "left":
        tokenizer.padding_side = "left"

    load_kwargs: dict[str, Any] = {"dtype": dtype}
    if attn_implementation is not None:
        load_kwargs["attn_implementation"] = attn_implementation

    model = AutoModelForCausalLM.from_pretrained(model_name, **load_kwargs)
    model.to(device)
    model.eval()
    return model, tokenizer


class BaselineRunner:
    """Plain Hugging Face `model.generate` runner used as the reference baseline."""

    name: str = "baseline"

    def __init__(
        self,
        config: AppConfig,
        model: PreTrainedModel | None = None,
        tokenizer: PreTrainedTokenizerBase | None = None,
    ) -> None:
        self.config = config
        self.device = resolve_device(config.device)
        self.dtype = resolve_dtype(config.dtype, self.device)
        set_seed(config.seed)

        if model is not None and tokenizer is not None:
            self.model = model
            self.tokenizer = tokenizer
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            self.model.to(self.device)
            self.model.eval()
        else:
            attn_impl = "sdpa" if config.optimization.use_sdpa else "eager"
            self.model, self.tokenizer = load_model_and_tokenizer(
                config.model_name,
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
        """Run plain Hugging Face generate() on a single prompt and record timing & memory."""
        set_seed(self.config.seed)
        max_tokens = max_new_tokens or self.config.benchmark.max_new_tokens
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        prompt_tokens = int(inputs["input_ids"].shape[1])

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_tokens,
            "do_sample": self.config.benchmark.do_sample,
            "use_cache": self.config.optimization.use_kv_cache,
            "pad_token_id": self.tokenizer.pad_token_id,
            "repetition_penalty": 1.0,
        }
        if self.config.benchmark.do_sample and self.config.benchmark.temperature > 0:
            gen_kwargs["temperature"] = self.config.benchmark.temperature
        else:
            # Clear sampling-only model generation_config defaults so greedy matches argmax.
            gen_kwargs["temperature"] = None
            gen_kwargs["top_p"] = None
            gen_kwargs["top_k"] = None

        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(self.device)

        with MemoryTracker(self.device) as mem:
            start = time.perf_counter()
            streamer = _TTFTStreamer(start_time=start, device=self.device)
            with torch.inference_mode():
                output_ids = self.model.generate(**inputs, streamer=streamer, **gen_kwargs)
            if self.device.type == "cuda" and torch.cuda.is_available():
                torch.cuda.synchronize(self.device)
            end = time.perf_counter()

        total_ms = (end - start) * 1000.0
        ttft_ms = (
            (streamer.first_token_time - start) * 1000.0
            if streamer.first_token_time is not None
            else total_ms
        )

        new_ids = output_ids[0, prompt_tokens:].tolist()
        generated_tokens = len(new_ids)
        generated_text = self.tokenizer.decode(new_ids, skip_special_tokens=True)
        tps = generated_tokens / (total_ms / 1000.0) if total_ms > 0 else 0.0
        peak_mb = mem.snapshot.peak_mb if mem.snapshot else 0.0

        return GenerationResult(
            prompt_id=prompt_id,
            category=category,
            prompt=prompt,
            generated_text=generated_text,
            prompt_tokens=prompt_tokens,
            generated_tokens=generated_tokens,
            ttft_ms=round(ttft_ms, 3),
            total_latency_ms=round(total_ms, 3),
            tokens_per_sec=round(tps, 3),
            peak_memory_mb=round(peak_mb, 3),
            generated_token_ids=new_ids,
        )

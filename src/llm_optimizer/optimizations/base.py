"""Base interfaces and composable factory for inference optimization runners."""

from __future__ import annotations

from typing import Any

import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from llm_optimizer.baseline.runner import GenerationResult, load_model_and_tokenizer
from llm_optimizer.utils.config import AppConfig, resolve_device, resolve_dtype, set_seed
from llm_optimizer.utils.logging import get_logger

logger = get_logger("optimizations.base")


class OptimizationNotAvailableError(RuntimeError):
    """Raised when an optimization cannot run in the current hardware/software environment."""


def apply_composable_model_optimizations(
    model: PreTrainedModel,
    config: AppConfig,
    device: torch.device,
) -> tuple[PreTrainedModel, dict[str, Any]]:
    """Apply composable model-level optimizations (quantization, torch.compile) in safe order."""
    metadata: dict[str, Any] = {
        "quantization": config.optimization.quantization,
        "use_compile": config.optimization.use_compile,
        "use_sdpa": config.optimization.use_sdpa,
        "compile_active": False,
    }

    if config.optimization.quantization == "int8_dynamic":
        from llm_optimizer.optimizations.quantization import apply_dynamic_int8

        model = apply_dynamic_int8(model, device)

    if config.optimization.use_compile:
        from llm_optimizer.optimizations.compile_sdpa import try_compile_model

        model, compiled_ok, reason = try_compile_model(
            model,
            mode=config.optimization.compile_mode,
        )
        metadata["compile_active"] = compiled_ok
        if reason:
            metadata["compile_fallback_reason"] = reason

    return model, metadata


class BaseOptimizationRunner:
    """Common base class for optimization runners with optional injected test models."""

    name: str = "optimization"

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
        self.opt_metadata: dict[str, Any] = {}

        if model is not None and tokenizer is not None:
            self.model = model
            self.tokenizer = tokenizer
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            if getattr(self.tokenizer, "padding_side", None) != "left":
                self.tokenizer.padding_side = "left"
            self.model.to(self.device)
            self.model.eval()
        elif config.optimization.quantization == "int4_bnb":
            from llm_optimizer.optimizations.quantization import load_4bit_bnb_model

            self.model, self.tokenizer = load_4bit_bnb_model(
                config.model_name,
                self.device,
                attn_implementation="sdpa" if config.optimization.use_sdpa else "eager",
            )
            self.opt_metadata["quantization"] = "int4_bnb"
            return
        else:
            attn_impl = "sdpa" if config.optimization.use_sdpa else "eager"
            self.model, self.tokenizer = load_model_and_tokenizer(
                config.model_name,
                self.device,
                self.dtype,
                attn_implementation=attn_impl,
            )

        self.model, applied_meta = apply_composable_model_optimizations(
            self.model, config, self.device
        )
        self.opt_metadata.update(applied_meta)

    def generate(
        self,
        prompt: str,
        prompt_id: str = "prompt",
        category: str = "default",
        max_new_tokens: int | None = None,
    ) -> GenerationResult:
        """Generate completion for a single prompt and return measured telemetry."""
        raise NotImplementedError


def build_optimization_runner(config: AppConfig) -> BaseOptimizationRunner:
    """Construct the optimization runner corresponding to config.optimization.mode."""
    mode = config.optimization.mode
    if mode in ("kv_cache", "no_kv_cache"):
        from llm_optimizer.optimizations.kv_cache import KVCacheRunner

        return KVCacheRunner(config)
    if mode in ("quant_int8", "quant_4bit"):
        from llm_optimizer.optimizations.quantization import QuantizedRunner

        return QuantizedRunner(config)
    if mode == "static_batch":
        from llm_optimizer.optimizations.batching import StaticBatchRunner

        return StaticBatchRunner(config)
    if mode == "continuous_batch":
        from llm_optimizer.optimizations.batching import ContinuousBatchRunner

        return ContinuousBatchRunner(config)
    if mode == "speculative":
        from llm_optimizer.optimizations.speculative import SpeculativeRunner

        return SpeculativeRunner(config)
    if mode == "compile_sdpa":
        from llm_optimizer.optimizations.compile_sdpa import CompileSDPARunner

        return CompileSDPARunner(config)

    raise ValueError(f"Unknown optimization mode: {mode}")

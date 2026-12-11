"""torch.compile and Scaled Dot-Product Attention (SDPA) optimization runner."""

from __future__ import annotations

from typing import Any

import torch
from transformers import PreTrainedModel

from llm_optimizer.baseline.runner import BaselineRunner, GenerationResult
from llm_optimizer.optimizations.base import BaseOptimizationRunner
from llm_optimizer.utils.config import AppConfig
from llm_optimizer.utils.logging import get_logger

logger = get_logger("optimizations.compile_sdpa")


def try_compile_model(
    model: PreTrainedModel,
    mode: str = "default",
) -> tuple[PreTrainedModel, bool, str | None]:
    """Attempt torch.compile on the model and fall back cleanly if compiler backend is unavailable."""
    if not hasattr(torch, "compile"):
        return model, False, "torch.compile is not available in this PyTorch build."

    try:
        # Suppress backend errors so unsupported CPU C++ compilers fall back to eager gracefully.
        import torch._dynamo as dynamo

        dynamo.config.suppress_errors = True
        compiled = torch.compile(model, mode=mode)
        logger.info("Wrapped model with torch.compile(mode=%s)", mode)
        return compiled, True, None
    except Exception as exc:  # pragma: no cover - environment dependent
        reason = f"torch.compile unavailable ({type(exc).__name__}: {exc})"
        logger.warning("%s; continuing in eager mode.", reason)
        return model, False, reason


class CompileSDPARunner(BaseOptimizationRunner):
    """Runner combining Hugging Face SDPA attention with optional torch.compile."""

    name: str = "compile_sdpa"

    def __init__(self, config: AppConfig, model=None, tokenizer=None) -> None:
        super().__init__(config, model=model, tokenizer=tokenizer)
        # BaselineRunner reuses the loaded (and possibly compiled) model without reloading
        self._delegate: Any = BaselineRunner(
            self.config, model=self.model, tokenizer=self.tokenizer
        )

    def generate(
        self,
        prompt: str,
        prompt_id: str = "prompt",
        category: str = "default",
        max_new_tokens: int | None = None,
    ) -> GenerationResult:
        """Run inference under SDPA attention context and return timing metrics."""
        # Use PyTorch SDPA math/mem-efficient/flash kernels when available
        res = self._delegate.generate(
            prompt=prompt,
            prompt_id=prompt_id,
            category=category,
            max_new_tokens=max_new_tokens,
        )
        res.extra.update(self.opt_metadata)
        return res

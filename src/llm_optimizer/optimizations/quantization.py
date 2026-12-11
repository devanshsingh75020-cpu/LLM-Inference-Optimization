"""Quantization optimizations: CPU dynamic INT8 (torch.ao) and optional GPU 4-bit bitsandbytes."""

from __future__ import annotations

import gc
import importlib.util
from typing import Any

import torch
import torch.nn as nn
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

from llm_optimizer.baseline.runner import BaselineRunner, GenerationResult
from llm_optimizer.optimizations.base import BaseOptimizationRunner, OptimizationNotAvailableError
from llm_optimizer.optimizations.kv_cache import KVCacheRunner
from llm_optimizer.utils.config import AppConfig
from llm_optimizer.utils.logging import get_logger

logger = get_logger("optimizations.quantization")


def select_cpu_qengine() -> str:
    """Pick the best available CPU quantized engine (prefer fbgemm, then onednn/qnnpack)."""
    supported = [e for e in torch.backends.quantized.supported_engines if e != "none"]
    for preferred in ("fbgemm", "onednn", "qnnpack"):
        if preferred in supported:
            torch.backends.quantized.engine = preferred
            return preferred
    if supported:
        torch.backends.quantized.engine = supported[0]
        return supported[0]
    raise OptimizationNotAvailableError("No PyTorch CPU quantized engine is available.")


def apply_dynamic_int8(model: PreTrainedModel, device: torch.device) -> PreTrainedModel:
    """Apply PyTorch dynamic INT8 quantization to transformer Linear layers on CPU.

    Keeps `lm_head` in FP32 when `model.model` exists to preserve logit calibration.
    """
    if device.type != "cpu":
        raise OptimizationNotAvailableError(
            "Dynamic INT8 via torch.ao.quantization only supports CPU execution."
        )
    engine = select_cpu_qengine()
    logger.info("Applying torch.ao dynamic INT8 quantization (engine=%s)", engine)
    model.eval()
    if hasattr(model, "model"):
        model.model = torch.ao.quantization.quantize_dynamic(
            model.model,
            {nn.Linear},
            dtype=torch.qint8,
        )
        quantized = model
    else:
        quantized = torch.ao.quantization.quantize_dynamic(
            model,
            {nn.Linear},
            dtype=torch.qint8,
        )
    gc.collect()
    return quantized


def load_4bit_bnb_model(
    model_name: str,
    device: torch.device,
    attn_implementation: str = "sdpa",
) -> tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    """Load a 4-bit NF4 bitsandbytes quantized model (GPU CUDA only)."""
    if device.type != "cuda" or not torch.cuda.is_available():
        raise OptimizationNotAvailableError(
            "4-bit bitsandbytes quantization requires a CUDA GPU (--device cuda)."
        )
    if importlib.util.find_spec("bitsandbytes") is None:
        raise OptimizationNotAvailableError(
            "bitsandbytes is not installed. Install via `pip install bitsandbytes` on a CUDA host."
        )

    from transformers import BitsAndBytesConfig

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        device_map="auto",
        attn_implementation=attn_implementation,
    )
    model.eval()
    return model, tokenizer


class QuantizedRunner(BaseOptimizationRunner):
    """Runner executing quantized inference (dynamic INT8 on CPU or 4-bit NF4 on CUDA)."""

    name: str = "quantized"

    def __init__(self, config: AppConfig, model=None, tokenizer=None) -> None:
        # Ensure mode=quant_int8/quant_4bit sets the expected quantization flag if omitted
        if config.optimization.mode == "quant_int8" and config.optimization.quantization == "none":
            config = config.model_copy(
                update={
                    "optimization": config.optimization.model_copy(
                        update={"quantization": "int8_dynamic"}
                    )
                }
            )
        elif config.optimization.mode == "quant_4bit" and config.optimization.quantization == "none":
            config = config.model_copy(
                update={
                    "optimization": config.optimization.model_copy(
                        update={"quantization": "int4_bnb"}
                    )
                }
            )

        super().__init__(config, model=model, tokenizer=tokenizer)
        self.name = f"quant_{self.config.optimization.quantization}"
        # Delegate decoding to KVCacheRunner or BaselineRunner using the already-quantized model
        self._delegate: Any = (
            KVCacheRunner(self.config, model=self.model, tokenizer=self.tokenizer)
            if self.config.optimization.use_kv_cache
            else BaselineRunner(self.config, model=self.model, tokenizer=self.tokenizer)
        )

    def generate(
        self,
        prompt: str,
        prompt_id: str = "prompt",
        category: str = "default",
        max_new_tokens: int | None = None,
    ) -> GenerationResult:
        """Generate text with the quantized model and tag quantization metadata."""
        res = self._delegate.generate(
            prompt=prompt,
            prompt_id=prompt_id,
            category=category,
            max_new_tokens=max_new_tokens,
        )
        res.extra.update({"quantization": self.config.optimization.quantization, **self.opt_metadata})
        return res

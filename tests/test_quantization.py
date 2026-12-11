"""Tests for dynamic INT8 quantization and GPU-only 4-bit guard."""

import copy

import pytest
import torch

from llm_optimizer.optimizations.base import OptimizationNotAvailableError
from llm_optimizer.optimizations.quantization import QuantizedRunner, load_4bit_bnb_model
from llm_optimizer.utils.config import AppConfig


def test_dynamic_int8_quantized_runner_cpu(
    tiny_app_config: AppConfig,
    tiny_model,
    tiny_tokenizer,
) -> None:
    cfg = tiny_app_config.model_copy(
        update={
            "optimization": tiny_app_config.optimization.model_copy(
                update={"mode": "quant_int8", "quantization": "int8_dynamic"}
            )
        }
    )
    runner = QuantizedRunner(cfg, model=copy.deepcopy(tiny_model), tokenizer=tiny_tokenizer)
    res = runner.generate("explain quantization in python", prompt_id="q1")

    assert res.generated_tokens > 0
    assert res.extra["quantization"] == "int8_dynamic"


def test_4bit_bnb_raises_clearly_without_cuda() -> None:
    if not torch.cuda.is_available():
        with pytest.raises(OptimizationNotAvailableError, match="CUDA GPU"):
            load_4bit_bnb_model("Qwen/Qwen2.5-0.5B-Instruct", torch.device("cpu"))

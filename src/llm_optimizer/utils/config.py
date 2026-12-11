"""YAML configuration loader, Pydantic schema validation, and reproducibility helpers."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
import yaml
from pydantic import BaseModel, Field, field_validator


class OptimizationConfig(BaseModel):
    """Settings controlling composable inference optimizations."""

    mode: Literal[
        "baseline",
        "kv_cache",
        "no_kv_cache",
        "quant_int8",
        "quant_4bit",
        "static_batch",
        "continuous_batch",
        "speculative",
        "compile_sdpa",
    ] = "baseline"
    use_kv_cache: bool = True
    quantization: Literal["none", "int8_dynamic", "int4_bnb"] = "none"
    batch_size: int = Field(default=1, ge=1)
    continuous_batching: bool = False
    draft_model_name: str | None = None
    speculative_k: int = Field(default=4, ge=1, le=16)
    use_compile: bool = False
    compile_mode: Literal["default", "reduce-overhead", "max-autotune"] = "default"
    use_sdpa: bool = True


class BenchmarkConfig(BaseModel):
    """Settings for reproducible benchmark runs."""

    prompts_path: str = "benchmarks/prompts.json"
    categories: list[Literal["short", "medium", "long"]] = Field(
        default_factory=lambda: ["short", "medium", "long"]
    )
    max_prompts_per_category: int | None = Field(default=None, ge=1)
    warmup_runs: int = Field(default=1, ge=0)
    num_runs: int = Field(default=3, ge=1)
    max_new_tokens: int = Field(default=64, ge=1)
    temperature: float = Field(default=0.0, ge=0.0)
    do_sample: bool = False
    output_dir: str = "benchmarks/results"
    baseline_results_path: str | None = None
    compute_perplexity: bool = True


class ServingConfig(BaseModel):
    """Settings for the FastAPI continuous-batching server."""

    host: str = "127.0.0.1"
    port: int = Field(default=8000, ge=1, le=65535)
    max_batch_size: int = Field(default=4, ge=1)
    poll_interval_ms: int = Field(default=10, ge=1)
    max_queue_size: int = Field(default=64, ge=1)


class TunerConfig(BaseModel):
    """Search space and objective constraints for the auto-tuner."""

    quantizations: list[Literal["none", "int8_dynamic", "int4_bnb"]] = Field(
        default_factory=lambda: ["none", "int8_dynamic"]
    )
    batch_sizes: list[int] = Field(default_factory=lambda: [1, 2])
    max_new_tokens_options: list[int] = Field(default_factory=lambda: [32, 64])
    compile_options: list[bool] = Field(default_factory=lambda: [False, True])
    objective: Literal["maximize_throughput", "minimize_p95_latency"] = "maximize_throughput"
    max_quality_drop_pct: float = Field(default=2.0, ge=0.0, le=100.0)
    best_config_output: str = "configs/best_tuned.yaml"


class AppConfig(BaseModel):
    """Top-level configuration loaded from YAML."""

    run_name: str = "baseline"
    model_name: str = "Qwen/Qwen2.5-0.5B-Instruct"
    device: Literal["cpu", "cuda", "auto"] = "cpu"
    dtype: Literal["float32", "float16", "bfloat16"] = "float32"
    seed: int = 42
    log_level: str = "INFO"
    optimization: OptimizationConfig = Field(default_factory=OptimizationConfig)
    benchmark: BenchmarkConfig = Field(default_factory=BenchmarkConfig)
    serving: ServingConfig = Field(default_factory=ServingConfig)
    tuner: TunerConfig = Field(default_factory=TunerConfig)

    @field_validator("log_level")
    @classmethod
    def _normalize_log_level(cls, value: str) -> str:
        return value.upper()


def resolve_device(requested: str = "cpu") -> torch.device:
    """Resolve requested device ('cpu', 'cuda', or 'auto') into a torch.device."""
    req = requested.lower().strip()
    if req == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if req == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA device was requested (--device cuda), but torch.cuda.is_available() is False."
            )
        return torch.device("cuda")
    if req == "cpu":
        return torch.device("cpu")
    raise ValueError(f"Unsupported device '{requested}'. Expected 'cpu', 'cuda', or 'auto'.")


def resolve_dtype(dtype_name: str, device: torch.device) -> torch.dtype:
    """Resolve string dtype into a torch.dtype suitable for the target device."""
    mapping = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    if dtype_name not in mapping:
        raise ValueError(f"Unsupported dtype '{dtype_name}'.")
    dtype = mapping[dtype_name]
    # CPU fp16 ops fail on many PyTorch kernels; float32 is the safe default on CPU.
    if device.type == "cpu" and dtype == torch.float16:
        return torch.float32
    return dtype


def set_seed(seed: int) -> None:
    """Set random seeds across Python, NumPy, and PyTorch for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_config(path: str | Path, overrides: dict[str, Any] | None = None) -> AppConfig:
    """Load and validate an AppConfig from a YAML file with optional field overrides."""
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as handle:
        raw: dict[str, Any] = yaml.safe_load(handle) or {}

    if overrides:
        raw = _deep_merge(raw, overrides)

    return AppConfig.model_validate(raw)


def save_config(config: AppConfig, path: str | Path) -> Path:
    """Serialize an AppConfig to YAML on disk."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config.model_dump(mode="json"), handle, sort_keys=False)
    return out_path


def _deep_merge(base: dict[str, Any], updates: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge override dictionaries without mutating the input."""
    merged = dict(base)
    for key, val in updates.items():
        if val is None:
            continue
        if isinstance(val, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], val)
        else:
            merged[key] = val
    return merged

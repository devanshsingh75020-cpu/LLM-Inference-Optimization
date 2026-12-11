"""Tests for configuration loading, validation, and device resolution."""

from pathlib import Path

import pytest
import torch

from llm_optimizer.utils.config import (
    AppConfig,
    load_config,
    resolve_device,
    resolve_dtype,
    save_config,
    set_seed,
)


def test_load_and_save_config_roundtrip(tmp_path: Path) -> None:
    cfg_path = tmp_path / "test_cfg.yaml"
    cfg_path.write_text(
        "run_name: unit_test\nmodel_name: Qwen/Qwen2.5-0.5B-Instruct\ndevice: cpu\nseed: 123\n",
        encoding="utf-8",
    )
    loaded = load_config(cfg_path, overrides={"benchmark": {"num_runs": 5}})
    assert loaded.run_name == "unit_test"
    assert loaded.seed == 123
    assert loaded.benchmark.num_runs == 5

    out_path = tmp_path / "saved.yaml"
    save_config(loaded, out_path)
    reloaded = load_config(out_path)
    assert reloaded == loaded


def test_resolve_device_and_dtype() -> None:
    cpu_dev = resolve_device("cpu")
    assert cpu_dev.type == "cpu"
    assert resolve_dtype("float16", cpu_dev) == torch.float32
    assert resolve_dtype("float32", cpu_dev) == torch.float32

    with pytest.raises(ValueError, match="Unsupported device"):
        resolve_device("tpu")

    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError, match="CUDA device was requested"):
            resolve_device("cuda")


def test_set_seed_determinism() -> None:
    set_seed(77)
    a = torch.rand(4)
    set_seed(77)
    b = torch.rand(4)
    assert torch.equal(a, b)


def test_default_app_config() -> None:
    cfg = AppConfig()
    assert cfg.model_name == "Qwen/Qwen2.5-0.5B-Instruct"
    assert cfg.device == "cpu"

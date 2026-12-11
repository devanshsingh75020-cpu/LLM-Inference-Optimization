"""Shared pytest fixtures using tiny offline Qwen2 models and tokenizers."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

from llm_optimizer.utils.config import AppConfig, BenchmarkConfig, OptimizationConfig


def build_tiny_tokenizer() -> PreTrainedTokenizerFast:
    """Create an offline 64-token PreTrainedTokenizerFast for fast unit tests."""
    vocab = {"<pad>": 0, "<unk>": 1, "<eos>": 2}
    sample_words = [
        "explain", "what", "a", "kv", "cache", "is", "in", "llm", "inference",
        "write", "python", "function", "fibonacci", "optimize", "latency",
        "throughput", "batch", "quantization", "speculative", "decoding",
        "the", "model", "token", "tokens", "memory", "bandwidth", "prefill",
        "decode", "fast", "slow", "short", "medium", "long", "prompt",
        "test", "hello", "world", "cpu", "gpu", "attention", "layer",
    ]
    for idx, word in enumerate(sample_words, start=3):
        vocab[word] = idx
    # Fill up to 64 tokens
    for idx in range(len(vocab), 64):
        vocab[f"tok{idx}"] = idx

    tok_backend = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tok_backend.pre_tokenizer = Whitespace()
    fast_tok = PreTrainedTokenizerFast(
        tokenizer_object=tok_backend,
        unk_token="<unk>",
        pad_token="<pad>",
        eos_token="<eos>",
        padding_side="left",
    )
    return fast_tok


def build_tiny_qwen2(
    vocab_size: int = 64,
    hidden_size: int = 32,
    num_layers: int = 2,
) -> Qwen2ForCausalLM:
    """Create a tiny randomly initialized Qwen2ForCausalLM for CPU unit tests."""
    torch.manual_seed(42)
    cfg = Qwen2Config(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        intermediate_size=hidden_size * 2,
        num_hidden_layers=num_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
        pad_token_id=0,
        eos_token_id=2,
        bos_token_id=1,
    )
    model = Qwen2ForCausalLM(cfg)
    model.eval()
    return model


@pytest.fixture()
def tiny_tokenizer() -> PreTrainedTokenizerFast:
    """Return a fresh tiny offline tokenizer."""
    return build_tiny_tokenizer()


@pytest.fixture()
def tiny_model() -> Qwen2ForCausalLM:
    """Return a fresh tiny offline Qwen2 model."""
    return build_tiny_qwen2()


@pytest.fixture()
def tiny_draft_model() -> Qwen2ForCausalLM:
    """Return an even smaller tiny Qwen2 draft model for speculative decoding tests."""
    return build_tiny_qwen2(vocab_size=64, hidden_size=16, num_layers=1)


@pytest.fixture()
def tiny_prompts_file(tmp_path: Path) -> Path:
    """Write a small prompts JSON file for benchmark tests."""
    p = tmp_path / "prompts.json"
    p.write_text(
        """{
  "short": [{"id": "s1", "prompt": "explain kv cache"}],
  "medium": [{"id": "m1", "prompt": "optimize llm inference latency and throughput"}],
  "long": [{"id": "l1", "prompt": "prefill and decode attention memory bandwidth optimization"}]
}""",
        encoding="utf-8",
    )
    return p


@pytest.fixture()
def tiny_app_config(tmp_path: Path, tiny_prompts_file: Path) -> AppConfig:
    """Return an AppConfig pointing to tmp_path outputs for tests."""
    return AppConfig(
        run_name="test_run",
        model_name="tiny-qwen2",
        device="cpu",
        dtype="float32",
        seed=42,
        optimization=OptimizationConfig(mode="baseline"),
        benchmark=BenchmarkConfig(
            prompts_path=str(tiny_prompts_file),
            categories=["short", "medium"],
            warmup_runs=1,
            num_runs=2,
            max_new_tokens=6,
            output_dir=str(tmp_path / "results"),
            compute_perplexity=True,
        ),
    )

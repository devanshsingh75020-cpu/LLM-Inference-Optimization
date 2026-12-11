"""Prompt loading utilities for benchmark suites."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class BenchmarkPrompt:
    """Single prompt entry from the benchmark suite."""

    prompt_id: str
    category: str
    prompt: str


def load_prompts(
    path: str | Path,
    categories: list[str] | None = None,
    max_per_category: int | None = None,
) -> list[BenchmarkPrompt]:
    """Load short/medium/long prompts from a JSON file with optional filtering."""
    prompt_path = Path(path)
    if not prompt_path.exists():
        raise FileNotFoundError(f"Prompts file not found: {prompt_path}")

    with prompt_path.open("r", encoding="utf-8") as handle:
        data: dict[str, list[dict[str, str]]] = json.load(handle)

    selected_categories = categories or list(data.keys())
    prompts: list[BenchmarkPrompt] = []
    for category in selected_categories:
        items = data.get(category, [])
        if max_per_category is not None:
            items = items[:max_per_category]
        for idx, item in enumerate(items):
            prompts.append(
                BenchmarkPrompt(
                    prompt_id=item.get("id", f"{category}_{idx + 1}"),
                    category=category,
                    prompt=item["prompt"],
                )
            )

    if not prompts:
        raise ValueError(f"No prompts loaded from {prompt_path} for categories={selected_categories}")
    return prompts

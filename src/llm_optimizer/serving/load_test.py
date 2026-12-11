"""Concurrency load-test script reporting throughput vs. latency against FastAPI `/generate`."""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import httpx

from llm_optimizer.benchmark.metrics import compute_percentiles


@dataclass
class LoadTestResult:
    """Measured concurrency sweep metrics for a single concurrency level."""

    concurrency: int
    total_requests: int
    successful_requests: int
    total_tokens: int
    wall_time_s: float
    throughput_tok_per_s: float
    requests_per_s: float
    mean_ttft_ms: float
    p50_latency_ms: float
    p95_latency_ms: float


async def _send_sse_request(
    client: httpx.AsyncClient,
    url: str,
    prompt: str,
    max_new_tokens: int,
) -> tuple[int, float, float]:
    """Send one SSE request and return (token_count, ttft_ms, total_latency_ms)."""
    t0 = time.perf_counter()
    ttft_ms: float | None = None
    tokens = 0

    async with client.stream(
        "POST",
        f"{url.rstrip('/')}/generate",
        json={"prompt": prompt, "max_new_tokens": max_new_tokens},
        timeout=120.0,
    ) as resp:
        resp.raise_for_status()
        async for line in resp.aiter_lines():
            if not line.startswith("data: "):
                continue
            payload = line[6:].strip()
            if payload == "[DONE]":
                break
            event = json.loads(payload)
            if event.get("token_id", -1) >= 0:
                tokens += 1
                if ttft_ms is None:
                    ttft_ms = (time.perf_counter() - t0) * 1000.0

    total_ms = (time.perf_counter() - t0) * 1000.0
    return tokens, (ttft_ms if ttft_ms is not None else total_ms), total_ms


async def _run_concurrency_level(
    client: httpx.AsyncClient,
    url: str,
    conc: int,
    requests_per_level: int,
    max_new_tokens: int,
    prompt: str,
) -> LoadTestResult:
    """Execute one concurrency level and compute throughput and latency percentiles."""
    sem = asyncio.Semaphore(conc)
    ttfts: list[float] = []
    latencies: list[float] = []
    tokens_list: list[int] = []
    successes = 0

    async def worker() -> None:
        nonlocal successes
        async with sem:
            toks, ttft, lat = await _send_sse_request(client, url, prompt, max_new_tokens)
            tokens_list.append(toks)
            ttfts.append(ttft)
            latencies.append(lat)
            successes += 1

    t_start = time.perf_counter()
    await asyncio.gather(*(worker() for _ in range(requests_per_level)))
    wall_s = max(1e-6, time.perf_counter() - t_start)

    total_toks = sum(tokens_list)
    p50_lat, p95_lat = compute_percentiles(latencies)
    return LoadTestResult(
        concurrency=conc,
        total_requests=requests_per_level,
        successful_requests=successes,
        total_tokens=total_toks,
        wall_time_s=round(wall_s, 3),
        throughput_tok_per_s=round(total_toks / wall_s, 3),
        requests_per_s=round(successes / wall_s, 3),
        mean_ttft_ms=round(sum(ttfts) / len(ttfts), 3) if ttfts else 0.0,
        p50_latency_ms=round(p50_lat, 3),
        p95_latency_ms=round(p95_lat, 3),
    )


async def run_load_test(
    url: str,
    concurrency_levels: list[int],
    requests_per_level: int = 8,
    max_new_tokens: int = 32,
    prompt: str = "Explain why continuous batching improves tail latency in LLM serving.",
    client: httpx.AsyncClient | None = None,
) -> list[LoadTestResult]:
    """Sweep concurrency levels and measure throughput vs. p50/p95 latency."""
    results: list[LoadTestResult] = []
    owns_client = client is None
    active_client = client or httpx.AsyncClient()

    try:
        for conc in concurrency_levels:
            res = await _run_concurrency_level(
                active_client, url, conc, requests_per_level, max_new_tokens, prompt
            )
            results.append(res)
    finally:
        if owns_client:
            await active_client.aclose()

    return results


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI args for load testing."""
    parser = argparse.ArgumentParser(description="Run concurrency load test against /generate.")
    parser.add_argument("--url", default="http://127.0.0.1:8000", help="Server base URL.")
    parser.add_argument(
        "--concurrency", nargs="+", type=int, default=[1, 2, 4], help="Concurrency levels."
    )
    parser.add_argument("--requests", type=int, default=6, help="Requests per concurrency level.")
    parser.add_argument("--max-new-tokens", type=int, default=24, help="Tokens per request.")
    parser.add_argument(
        "--output",
        default="benchmarks/results/load_test.json",
        help="Path to save load test JSON output.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Execute load test and save JSON summary."""
    args = parse_args(argv)
    results = asyncio.run(
        run_load_test(
            url=args.url,
            concurrency_levels=args.concurrency,
            requests_per_level=args.requests,
            max_new_tokens=args.max_new_tokens,
        )
    )
    payload: list[dict[str, Any]] = [asdict(r) for r in results]
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()

"""Tests for FastAPI serving, SSE streaming, continuous batching, metrics, and load tester."""

import json

import httpx
import pytest

from llm_optimizer.serving.app import create_app
from llm_optimizer.serving.load_test import run_load_test
from llm_optimizer.utils.config import AppConfig


@pytest.mark.asyncio
async def test_serving_sse_metrics_config_and_load_test(
    tiny_app_config: AppConfig,
    tiny_model,
    tiny_tokenizer,
) -> None:
    app = create_app(config=tiny_app_config, model=tiny_model, tokenizer=tiny_tokenizer)
    scheduler = app.state.scheduler
    await scheduler.start()

    try:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            health = await client.get("/health")
            assert health.status_code == 200
            assert health.json()["status"] == "ok"

            # Stream SSE tokens from /generate
            tokens_seen: list[str] = []
            async with client.stream(
                "POST",
                "/generate",
                json={"prompt": "explain kv cache", "max_new_tokens": 5},
            ) as resp:
                assert resp.status_code == 200
                async for line in resp.aiter_lines():
                    if not line.startswith("data: "):
                        continue
                    payload = line[6:].strip()
                    if payload == "[DONE]":
                        break
                    data = json.loads(payload)
                    tokens_seen.append(data["token"])

            assert len(tokens_seen) > 0

            # Check /metrics updated
            metrics_resp = await client.get("/metrics")
            assert metrics_resp.status_code == 200
            metrics_data = metrics_resp.json()
            assert metrics_data["completed_requests"] >= 1
            assert metrics_data["total_generated_tokens"] >= 1

            # Check /config switch
            cfg_resp = await client.post("/config", json={"batch_size": 3, "use_sdpa": True})
            assert cfg_resp.status_code == 200
            assert cfg_resp.json()["optimization"]["batch_size"] == 3

            # Run concurrency load tester against the live ASGI app
            load_results = await run_load_test(
                url="http://testserver",
                concurrency_levels=[1, 2],
                requests_per_level=4,
                max_new_tokens=4,
                prompt="optimize llm inference latency",
                client=client,
            )
            assert len(load_results) == 2
            assert all(r.successful_requests == 4 for r in load_results)
            assert all(r.throughput_tok_per_s > 0 for r in load_results)
    finally:
        await scheduler.stop()

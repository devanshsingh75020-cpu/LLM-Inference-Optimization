"""FastAPI serving application with SSE streaming, continuous batching, and live metrics."""

from __future__ import annotations

import json
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from llm_optimizer.serving.scheduler import ContinuousBatchScheduler
from llm_optimizer.utils.config import AppConfig, load_config
from llm_optimizer.utils.logging import setup_logging


class GenerateRequest(BaseModel):
    """JSON payload for `/generate` SSE or non-streaming completion."""

    prompt: str = Field(min_length=1)
    max_new_tokens: int = Field(default=64, ge=1, le=1024)
    do_sample: bool = False
    temperature: float = Field(default=0.0, ge=0.0)


class OptimizationSwitchRequest(BaseModel):
    """Runtime optimization configuration toggle payload."""

    use_kv_cache: bool | None = None
    quantization: str | None = None
    batch_size: int | None = Field(default=None, ge=1)
    use_compile: bool | None = None
    use_sdpa: bool | None = None


def create_app(
    config: AppConfig | None = None,
    model: Any = None,
    tokenizer: Any = None,
) -> FastAPI:
    """Create a configured FastAPI application backed by ContinuousBatchScheduler."""
    if config is None:
        cfg_path = os.environ.get("LLM_OPTIMIZER_CONFIG", "configs/serving.yaml")
        config = load_config(cfg_path)
    setup_logging(config.log_level)

    scheduler = ContinuousBatchScheduler(config=config, model=model, tokenizer=tokenizer)

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI) -> AsyncIterator[None]:
        app_instance.state.scheduler = scheduler
        await scheduler.start()
        try:
            yield
        finally:
            await scheduler.stop()

    app = FastAPI(title="LLM Inference Optimizer Server", version="0.1.0", lifespan=lifespan)
    app.state.scheduler = scheduler

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok", "model": scheduler.config.model_name}

    @app.get("/metrics")
    async def metrics() -> dict[str, Any]:
        return scheduler.get_metrics()

    @app.get("/config")
    async def get_active_config() -> dict[str, Any]:
        return scheduler.config.optimization.model_dump()

    @app.post("/config")
    async def update_active_config(payload: OptimizationSwitchRequest) -> dict[str, Any]:
        updates = {k: v for k, v in payload.model_dump().items() if v is not None}
        updated = await scheduler.switch_optimizations(updates)
        return {"status": "updated", "optimization": updated}

    @app.post("/generate")
    async def generate_sse(payload: GenerateRequest) -> StreamingResponse:
        try:
            req = await scheduler.submit(
                prompt=payload.prompt,
                max_new_tokens=payload.max_new_tokens,
                do_sample=payload.do_sample,
                temperature=payload.temperature,
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

        async def event_stream() -> AsyncIterator[str]:
            while True:
                event = await req.token_queue.get()
                if event is None:
                    yield "data: [DONE]\n\n"
                    break
                data = {
                    "request_id": req.request_id,
                    "token": event.token,
                    "token_id": event.token_id,
                    "finished": event.finished,
                }
                if event.ttft_ms is not None:
                    data["ttft_ms"] = event.ttft_ms
                if event.latency_ms is not None:
                    data["latency_ms"] = event.latency_ms
                if event.error is not None:
                    data["error"] = event.error
                yield f"data: {json.dumps(data)}\n\n"

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    return app


def get_default_app() -> FastAPI:
    """Lazy factory for uvicorn (`uvicorn llm_optimizer.serving.app:app`)."""
    return create_app()


# Module-level app only created on demand when imported by uvicorn if config exists
app: FastAPI | None = None
if os.environ.get("LLM_OPTIMIZER_SERVE_EAGER", "0") == "1":
    app = create_app()

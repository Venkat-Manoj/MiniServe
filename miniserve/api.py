from __future__ import annotations

import os
import time
import json
import psutil
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from starlette.responses import Response, StreamingResponse

from miniserve.engine import FakeEngine, TransformersEngine
from miniserve.scheduler import BatchScheduler
from miniserve.settings import Settings

REQUESTS = Counter("miniserve_requests_total", "Generation requests", ["mode", "status"])
LATENCY = Histogram("miniserve_generation_seconds", "Request generation latency", ["mode"], buckets=(.01,.025,.05,.1,.25,.5,1,2,5,10,30))
TOKENS = Counter("miniserve_generated_tokens_total", "Generated token count", ["mode"])
QUEUE = Gauge("miniserve_queue_depth", "Requests waiting in the inference queue")
GPU_MEMORY = Gauge("miniserve_gpu_memory_bytes", "Current allocated CUDA memory")
KV_ESTIMATE = Gauge("miniserve_kv_cache_estimate_bytes_per_token", "Estimated KV cache bytes per token")
PROCESS_RSS = Gauge("miniserve_process_resident_memory_bytes", "MiniServe process resident memory")
PROCESS_CPU = Gauge("miniserve_process_cpu_percent", "Process CPU utilization percentage")


class GenerateRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=4000)
    max_new_tokens: int = Field(default=64, ge=1, le=256)


def create_app(settings: Settings | None = None, engine: Any | None = None) -> FastAPI:
    config = settings or Settings.from_env()
    if engine is None:
        if config.test_mode:
            engine = FakeEngine()
        else:
            engine = TransformersEngine(config.model_id, config.revision, config.device, config.dtype, str(config.cache_dir), config.offline)
    scheduler = BatchScheduler(engine, mode=config.mode, max_batch=config.max_batch,
                               wait_ms=config.batch_wait_ms, queue_capacity=config.queue_capacity)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        await scheduler.start()
        try: yield
        finally: await scheduler.close()

    app = FastAPI(title="MiniServe", version="0.1.0", lifespan=lifespan)
    app.state.engine, app.state.scheduler = engine, scheduler

    @app.get("/health/live")
    async def live() -> dict[str, str]: return {"status": "alive"}

    @app.get("/health/ready")
    async def ready() -> dict[str, object]: return engine.status()

    @app.post("/v1/generate")
    async def generate(request: GenerateRequest) -> dict[str, object]:
        began = time.perf_counter()
        try:
            answer = await scheduler.submit(request.prompt, request.max_new_tokens)
        except OverflowError as exc:
            REQUESTS.labels(config.mode, "queue_full").inc()
            raise HTTPException(status_code=429, detail=str(exc)) from None
        except RuntimeError as exc:
            REQUESTS.labels(config.mode, "error").inc()
            raise HTTPException(status_code=503, detail=str(exc)) from None
        duration = time.perf_counter() - began
        REQUESTS.labels(config.mode, "success").inc()
        LATENCY.labels(config.mode).observe(duration)
        TOKENS.labels(config.mode).inc(answer["output_tokens"])
        QUEUE.set(scheduler.queue.qsize())
        status = engine.status()
        process = psutil.Process()
        PROCESS_RSS.set(float(process.memory_info().rss))
        PROCESS_CPU.set(float(process.cpu_percent(interval=None)))
        if "gpu_memory_allocated_bytes" in status: GPU_MEMORY.set(float(status["gpu_memory_allocated_bytes"]))
        if "kv_cache_estimate_bytes_per_token" in status: KV_ESTIMATE.set(float(status["kv_cache_estimate_bytes_per_token"]))
        return {"model": engine.model_id, **answer, "total_ms": round(duration * 1000, 3)}

    @app.post("/v1/generate/stream")
    async def generate_stream(request: GenerateRequest) -> StreamingResponse:
        if config.mode != "per_request":
            raise HTTPException(status_code=409, detail="Streaming is available only in per_request mode")
        if not callable(getattr(engine, "stream_one", None)):
            raise HTTPException(status_code=503, detail="The configured engine does not support streaming")

        def events():
            began = time.perf_counter()
            fragments = 0
            try:
                for fragment in engine.stream_one(request.prompt, request.max_new_tokens):
                    if fragment:
                        fragments += 1
                        yield f"data: {json.dumps({'delta': fragment}, ensure_ascii=False)}\n\n"
                REQUESTS.labels(config.mode, "success").inc()
                yield f"data: {json.dumps({'done': True, 'fragments': fragments, 'total_ms': round((time.perf_counter() - began) * 1000, 3)})}\n\n"
            except Exception as exc:
                REQUESTS.labels(config.mode, "error").inc()
                yield f"data: {json.dumps({'error': f'Generation failed ({type(exc).__name__}).'})}\n\n"

        return StreamingResponse(events(), media_type="text/event-stream", headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        })

    @app.get("/metrics")
    async def metrics() -> Response: return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    return app


def run() -> None:
    import uvicorn
    uvicorn.run("miniserve.main:app", host="127.0.0.1", port=int(os.getenv("PORT", "8000")), reload=False)

"""Reproducible local run comparing single-request and static batch scheduling."""
from __future__ import annotations

import asyncio
import json
import math
import os
import statistics
import argparse
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import psutil
import torch
import transformers

from miniserve.engine import TransformersEngine
from miniserve.scheduler import BatchScheduler
from miniserve.settings import Settings


def percentile(values: list[float], quantile: float) -> float | None:
    if not values: return None
    ordered = sorted(values)
    return ordered[min(len(ordered)-1, math.ceil(quantile*len(ordered))-1)]


class CpuSampler:
    def __init__(self): self.values: list[float] = []; self.stop = threading.Event()
    def __enter__(self):
        self.proc = psutil.Process()
        self.proc.cpu_percent(None)
        self.thread = threading.Thread(target=self._sample, daemon=True); self.thread.start(); return self
    def _sample(self):
        while not self.stop.wait(.25): self.values.append(self.proc.cpu_percent(None))
    def __exit__(self, *_): self.stop.set(); self.thread.join()
    @property
    def mean(self): return statistics.mean(self.values) if self.values else 0.0


async def load_sweep(engine: TransformersEngine, mode: str, concurrency: int, requests: int, max_tokens: int) -> dict:
    scheduler = BatchScheduler(engine, mode=mode, max_batch=8, wait_ms=8, queue_capacity=64)
    await scheduler.start()
    semaphore = asyncio.Semaphore(concurrency)
    latencies: list[float] = []; generated = 0; errors = 0
    prompts = [f"Give a concise definition of a distributed systems term. Sample number {i}." for i in range(requests)]
    async def one(prompt: str) -> None:
        nonlocal generated, errors
        async with semaphore:
            began = time.perf_counter()
            try:
                response = await scheduler.submit(prompt, max_tokens)
                latencies.append(time.perf_counter()-began); generated += response["output_tokens"]
            except Exception:
                errors += 1
    began = time.perf_counter()
    with CpuSampler() as cpu:
        await asyncio.gather(*(one(prompt) for prompt in prompts))
    elapsed = time.perf_counter()-began
    summary = {"mode":mode,"concurrency":concurrency,"request_count":requests,"successful":len(latencies),
        "errors":errors,"error_rate":errors/requests,"elapsed_seconds":elapsed,
        "throughput_requests_per_second":len(latencies)/elapsed if elapsed else 0,
        "generated_tokens":generated,"output_tokens_per_second":generated/elapsed if elapsed else 0,
        "latency_ms":{"p50":percentile(latencies,.50)*1000 if latencies else None,
            "p95":percentile(latencies,.95)*1000 if latencies else None,
            "p99":percentile(latencies,.99)*1000 if latencies else None,
            "mean":statistics.mean(latencies)*1000 if latencies else None},
        "mean_cpu_percent_of_one_logical_core":cpu.mean,
        "max_observed_batch":scheduler.max_observed_batch}
    await scheduler.close()
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline local MiniServe scheduling study")
    parser.add_argument("--requests", type=int, default=12)
    parser.add_argument("--max-tokens", type=int, default=48)
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--label", default="study")
    args = parser.parse_args()
    if not 1 <= args.requests <= 1000 or not 1 <= args.max_tokens <= 512 or any(c < 1 for c in args.concurrency):
        parser.error("requests, max-tokens and concurrency must be positive and within supported bounds")
    settings = Settings.from_env()
    if settings.test_mode: raise SystemExit("Refusing to benchmark TEST MODE output")
    started = time.perf_counter()
    engine = TransformersEngine(settings.model_id, settings.revision, settings.device, settings.dtype,
                                str(settings.cache_dir), offline=True)
    load_seconds = time.perf_counter()-started
    device = engine.status()
    warmup = engine.generate_batch(["Warm up local inference."], 16)
    sweeps = []
    for mode in ("per_request", "static_batch"):
        for concurrency in args.concurrency:
            print(f"Starting {mode} concurrency={concurrency}, requests={args.requests}, max_tokens={args.max_tokens}", flush=True)
            sweeps.append(asyncio.run(load_sweep(engine, mode, concurrency, requests=args.requests, max_tokens=args.max_tokens)))
            print(f"Finished {mode} concurrency={concurrency}", flush=True)
    prompt = "In one sentence, define idempotency."
    first = None; chunks = []
    began = time.perf_counter()
    for chunk in engine.stream_one(prompt, 48):
        if first is None: first = time.perf_counter()-began
        chunks.append(chunk)
    stream_seconds = time.perf_counter()-began
    stream_text = "".join(chunks)
    stream_tokens = len(engine.tokenizer.encode(stream_text, add_special_tokens=False))
    kv_estimate = engine.kv_bytes_per_token * 8 * (64 + 48)
    device = engine.status()
    result = {"created_at_utc":datetime.now(timezone.utc).isoformat(),
        "model_id":engine.model_id,"model_revision":engine.revision,"dtype":engine.dtype,
        "torch_version":torch.__version__,"torch_cuda_build":torch.version.cuda,
        "transformers_version":transformers.__version__,"device":device,
        "model_load_seconds":load_seconds,"warmup_output_tokens":len(warmup[0].token_ids),
        "scheduling_sweeps":sweeps,
        "streaming":{"first_text_chunk_latency_ms":first*1000 if first is not None else None,
            "label":"TTFT approximation: first decoded text chunk, rather than first generated token",
            "total_seconds":stream_seconds,"generated_text_tokens":stream_tokens,
            "output_tokens_per_second":stream_tokens/stream_seconds if stream_seconds else 0,
            "response_excerpt":stream_text[:400]},
        "gpu_memory":{"allocated_bytes_after_run":device.get("gpu_memory_allocated_bytes"),
            "peak_allocated_bytes_last_generation":device.get("gpu_peak_memory_allocated_bytes"),
            "kv_cache_estimate_bytes_per_token":engine.kv_bytes_per_token,
            "kv_cache_estimate_8x112_tokens_bytes":kv_estimate,
            "note":"KV cache figure is a model-config estimate; allocated/peak CUDA memory includes weights, activations, and cache."},
        "reproducibility":{"label":args.label,"seed":None,"sampling":"greedy; do_sample=false","prompts":"fixed generated systems-definition prompts in this script",
            "max_output_tokens":args.max_tokens,"warmup_requests":1,"requests_per_concurrency":args.requests,
            "limitations":["Windows vLLM was not installed or tested; no apples-to-apples vLLM baseline is claimed.",
                "The first decoded text fragment is a TTFT approximation, not a tokenizer token boundary.",
                "One local run is descriptive and not a performance guarantee."]}}
    output = Path("artifacts") / "local-study.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__": main()

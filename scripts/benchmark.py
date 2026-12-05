"""Local HTTP benchmark. Reports end-to-end response latency, not TTFT."""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered)-1, math.ceil(q * len(ordered))-1)]


async def run(base_url: str, prompts: int, concurrency: int, output: Path) -> None:
    sem = asyncio.Semaphore(concurrency)
    latencies: list[float] = []; tokens = 0; errors = 0
    async with httpx.AsyncClient(timeout=180) as client:
        async def one(i: int) -> None:
            nonlocal tokens, errors
            async with sem:
                began = time.perf_counter()
                try:
                    response = await client.post(base_url.rstrip("/")+"/v1/generate",
                        json={"prompt":f"In a sentence, explain systems engineering (sample {i}).", "max_new_tokens":48})
                    if response.status_code != 200: errors += 1; return
                    body = response.json(); latencies.append(time.perf_counter()-began); tokens += int(body["output_tokens"])
                except Exception: errors += 1
        started = time.perf_counter()
        await asyncio.gather(*(one(i) for i in range(prompts)))
        elapsed = time.perf_counter()-started
    result = {"created_at_utc":datetime.now(timezone.utc).isoformat(), "base_url":base_url,
        "requests":prompts, "concurrency":concurrency, "successful":len(latencies), "errors":errors,
        "error_rate":errors/prompts, "elapsed_seconds":elapsed,
        "throughput_requests_per_second":len(latencies)/elapsed if elapsed else 0,
        "generated_tokens":tokens, "output_tokens_per_second":tokens/elapsed if elapsed else 0,
        "response_latency_ms":{"p50":percentile(latencies,.50)*1000 if latencies else None,
            "p95":percentile(latencies,.95)*1000 if latencies else None,
            "p99":percentile(latencies,.99)*1000 if latencies else None,
            "mean":statistics.mean(latencies)*1000 if latencies else None},
        "ttft_ms":None, "ttft_note":"Not measurable through the current non-streaming API; response latency is not TTFT."}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--requests", type=int, default=100)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--output", type=Path, default=Path("artifacts/latest-benchmark.json"))
    args = parser.parse_args()
    asyncio.run(run(args.base_url, args.requests, args.concurrency, args.output))

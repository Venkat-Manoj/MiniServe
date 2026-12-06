# MiniServe

[![MiniServe CI](https://github.com/Venkat-Manoj/MiniServe/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Venkat-Manoj/MiniServe/actions/workflows/ci.yml)

MiniServe is an experimental local inference-server lab. Its initial implementation loads a Hugging Face causal language model and compares per-request generation against bounded static micro-batching. It is not a production inference server and does not claim to beat vLLM.

## Hardware and model

The observed machine reports an NVIDIA GeForce RTX 5050 with 8,151 MiB VRAM, driver 610.88, and CUDA UMD 13.3. The project `.venv` uses Python 3.13.13, PyTorch 2.15.0+cu132, and Transformers 4.57.6. The model is `Qwen/Qwen3-0.6B`, pinned to revision `c1899de289a04d12100db370d81485cdf75e47ca` (0.6 billion parameters; Apache-2.0 on its Hugging Face model page). Transformers 5.26 attempted to import an optional Rust kernel DLL blocked by Windows Application Control, so this Windows baseline is pinned to the supported Transformers 4.x line (Qwen3 support starts at 4.51). The Hugging Face cache is directed under `.model-cache` and implicit token use is disabled.

Use the `.venv` only. The supported official PyTorch Windows CUDA 13.2 wheel is pinned in `requirements-cu132.txt`; the installer must be run in this project environment. Then install the remaining project packages, download the model into `.model-cache`, and do not set `trust_remote_code`.

```powershell
py -3.13 -m venv .venv
& .\.venv\Scripts\python.exe -m pip install --upgrade pip
& .\.venv\Scripts\python.exe -m pip install --extra-index-url https://download.pytorch.org/whl/cu132 -r requirements-cu132.txt
Copy-Item .env.example .env
& .\.venv\Scripts\python.exe -m uvicorn miniserve.main:app --host 127.0.0.1 --port 8000
```

The test backend is opt-in via `MINISERVE_TEST_MODE=true` and `MINISERVE_MODEL=fake`; it never loads Torch or probes hardware. The normal server fails startup if the selected model or CUDA setup is unavailable. There is no production fallback to the fake backend.

## Modes and limits

- `per_request`: one generation at a time, useful as a baseline.
- `static_batch`: collect requests for a bounded arrival window, then run one padded model batch. The queue is bounded; overloaded submissions receive HTTP 429. Invalid requests receive HTTP 422.
- Continuous batching is not implemented. It requires incremental KV-cache scheduling and a backend capable of safely adding/removing active sequences, so MiniServe rejects that setting instead of presenting static micro-batches as continuous batching.

`/health/live`, `/health/ready`, and `/metrics` are available. The API is bound to loopback by default. GPU memory is queried from PyTorch; KV-cache memory is an estimate from model dimensions and dtype, not a measurement of cache allocation. `POST /v1/generate/stream` emits Server-Sent Events (`delta`, then `done`) in `per_request` mode; it returns HTTP 409 in `static_batch` mode because streaming does not go through the static-batch scheduler. The existing batch benchmark reports request latency, not TTFT. A future streaming benchmark should record first-event latency and report it separately from offline generation latency.

## Tests and measurement

```powershell
& .\.venv\Scripts\python.exe -m pytest
& .\.venv\Scripts\python.exe scripts\benchmark.py --requests 100 --concurrency 4
```

The project-local test suite exercises API validation, queue saturation/shutdown, static batch composition, fake streaming SSE output and rejection of streaming in static-batch mode. GitHub Actions runs these deterministic fake-model tests; CI does not load a real model or benchmark GPU performance. The tests do not assert language quality or GPU performance.

An offline real-model smoke study was run on the observed RTX 5050 using the pinned revision, FP16, and greedy decoding. This was a deliberately small check (2 requests per sweep, 12 output tokens maximum), not a representative benchmark. All four sweeps completed without request errors. Per-request throughput was 0.27 requests/s at concurrency 1 and 0.65 at concurrency 2; static batching was 0.58 at concurrency 1 and 1.36 at concurrency 2, with the concurrent static sweep observing batch size 2. A separate real API request returned HTTP 200 and 24 tokens in 20.55 seconds. The first decoded text fragment during the stream check arrived in 537 ms; this is a text-chunk approximation, not first-token latency. Peak allocated CUDA memory observed by the study was 1,236,872,704 bytes. These tiny samples are highly variable and do not support comparative or production performance claims. Full study data is in `artifacts/local-study.json`.

After adding the SSE API route, one additional local-only request to `/v1/generate/stream` returned HTTP 200 on the pinned CUDA model. The first non-empty text event arrived **5.94 seconds** after request start, and the final event arrived at **12.79 seconds**. This single short request is an observed first-text-event latency, not a token-level TTFT distribution or a representative benchmark.

Record the model revision, CUDA/PyTorch/Transformers versions, dtype, prompt/output lengths, warm-up policy, GPU memory, temperature/power state, concurrency, errors and p50/p95/p99 for any future comparison. Compare vLLM only on a compatible Linux/WSL setup with the same model revision, quantization, prompts, output token cap, warm-up and hardware; otherwise report the comparison as unavailable.

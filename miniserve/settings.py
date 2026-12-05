from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    model_id: str = "Qwen/Qwen3-0.6B"
    revision: str = "c1899de289a04d12100db370d81485cdf75e47ca"
    device: str = "auto"
    dtype: str = "auto"
    cache_dir: Path = Path(".model-cache")
    mode: str = "static_batch"
    max_batch: int = 8
    batch_wait_ms: int = 8
    queue_capacity: int = 64
    test_mode: bool = False
    offline: bool = False

    def __post_init__(self) -> None:
        if self.mode not in {"per_request", "static_batch"}:
            raise ValueError("MINISERVE_MODE must be per_request or static_batch; continuous batching is not implemented yet")
        if not 1 <= self.max_batch <= 32 or not 0 <= self.batch_wait_ms <= 100:
            raise ValueError("Batch size must be 1–32 and batch wait 0–100 ms")
        if not 1 <= self.queue_capacity <= 1024:
            raise ValueError("Queue capacity must be 1–1024")
        if self.device not in {"auto", "cpu", "cuda"} or self.dtype not in {"auto", "float16", "bfloat16", "float32"}:
            raise ValueError("Unsupported device or dtype setting")
        if not self.test_mode and self.model_id == "fake":
            raise ValueError("The fake model is allowed only when MINISERVE_TEST_MODE=true")

    @classmethod
    def from_env(cls) -> "Settings":
        result = cls(
            model_id=os.getenv("MINISERVE_MODEL", "Qwen/Qwen3-0.6B"),
            revision=os.getenv("MINISERVE_REVISION", "c1899de289a04d12100db370d81485cdf75e47ca"),
            device=os.getenv("MINISERVE_DEVICE", "auto"),
            dtype=os.getenv("MINISERVE_DTYPE", "auto"),
            cache_dir=Path(os.getenv("MINISERVE_CACHE_DIR", ".model-cache")),
            mode=os.getenv("MINISERVE_MODE", "static_batch"),
            max_batch=int(os.getenv("MINISERVE_MAX_BATCH", "8")),
            batch_wait_ms=int(os.getenv("MINISERVE_BATCH_WAIT_MS", "8")),
            queue_capacity=int(os.getenv("MINISERVE_QUEUE_CAPACITY", "64")),
            test_mode=os.getenv("MINISERVE_TEST_MODE", "false").casefold() == "true",
            offline=os.getenv("MINISERVE_OFFLINE", "false").casefold() == "true",
        )
        return result

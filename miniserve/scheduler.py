from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from typing import Any

from miniserve.engine import Engine


@dataclass
class Job:
    prompt: str
    max_new_tokens: int
    future: asyncio.Future[dict[str, Any]]
    queued_at: float


class BatchScheduler:
    def __init__(self, engine: Engine, *, mode: str, max_batch: int, wait_ms: int, queue_capacity: int):
        self.engine, self.mode = engine, mode
        self.max_batch, self.wait_seconds = max_batch, wait_ms / 1000
        self.queue: asyncio.Queue[Job] = asyncio.Queue(maxsize=queue_capacity)
        self.task: asyncio.Task[None] | None = None
        self.completed_batches = 0
        self.max_observed_batch = 0
        self.queue_rejections = 0

    async def start(self) -> None:
        if self.task is None:
            self.task = asyncio.create_task(self._run(), name="miniserve-batch-scheduler")

    async def close(self) -> None:
        if self.task is None:
            return
        # Wait for any in-flight synchronous model call in its worker thread. Python
        # cannot safely kill that thread, so shutdown drains rather than orphaning it.
        await self.queue.join()
        self.task.cancel()
        try: await self.task
        except asyncio.CancelledError: pass
        self.task = None

    async def submit(self, prompt: str, max_new_tokens: int) -> dict[str, Any]:
        loop = asyncio.get_running_loop()
        future: asyncio.Future[dict[str, Any]] = loop.create_future()
        try: self.queue.put_nowait(Job(prompt, max_new_tokens, future, time.perf_counter()))
        except asyncio.QueueFull:
            self.queue_rejections += 1
            raise OverflowError("Inference queue is full; retry later") from None
        return await future

    async def _run(self) -> None:
        while True:
            first = await self.queue.get()
            batch = [first]
            if self.mode == "static_batch" and self.wait_seconds:
                await asyncio.sleep(self.wait_seconds)
            while len(batch) < (self.max_batch if self.mode == "static_batch" else 1):
                try: batch.append(self.queue.get_nowait())
                except asyncio.QueueEmpty: break
            self.max_observed_batch = max(self.max_observed_batch, len(batch))
            started = time.perf_counter()
            try:
                # One transformers.generate call has a shared length cap; use the
                # strictest member so no request can exceed its own declared cap.
                max_tokens = min(item.max_new_tokens for item in batch)
                generations = await asyncio.to_thread(self.engine.generate_batch, [item.prompt for item in batch], max_tokens)
                self.completed_batches += 1
                for item, result in zip(batch, generations, strict=True):
                    count = min(len(result.token_ids), item.max_new_tokens)
                    if item.future.done():
                        continue
                    item.future.set_result({"text": result.text, "output_tokens": count,
                        "queue_ms": round((started - item.queued_at) * 1000, 3),
                        "generate_batch_ms": round((time.perf_counter() - started) * 1000, 3),
                        "batch_size": len(batch), "mode": self.mode})
            except Exception as exc:
                for item in batch:
                    if not item.future.done(): item.future.set_exception(RuntimeError(f"Inference failed ({type(exc).__name__})."))
            finally:
                for _ in batch: self.queue.task_done()

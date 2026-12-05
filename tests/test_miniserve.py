from __future__ import annotations

import asyncio
import pytest
from httpx import ASGITransport, AsyncClient

from miniserve.api import create_app
from miniserve.engine import FakeEngine, Generation
from miniserve.scheduler import BatchScheduler
from miniserve.settings import Settings


class CountingEngine(FakeEngine):
    def __init__(self, delay: float = 0): self.calls: list[int] = []; self.delay = delay
    def generate_batch(self, prompts: list[str], max_new_tokens: int) -> list[Generation]:
        import time
        if self.delay: time.sleep(self.delay)
        self.calls.append(len(prompts))
        return [Generation(f"answer:{p}", (1, 2)) for p in prompts]


def test_static_scheduler_groups_arrivals_and_preserves_result_order():
    async def scenario():
        engine = CountingEngine()
        scheduler = BatchScheduler(engine, mode="static_batch", max_batch=4, wait_ms=25, queue_capacity=8)
        await scheduler.start()
        try:
            results = await asyncio.gather(*(scheduler.submit(f"p{i}", 5) for i in range(4)))
            assert engine.calls == [4]
            assert scheduler.max_observed_batch == 4
            assert [r["text"] for r in results] == [f"answer:p{i}" for i in range(4)]
        finally:
            await scheduler.close()
    asyncio.run(scenario())


def test_per_request_mode_does_not_combine_requests():
    async def scenario():
        engine = CountingEngine()
        scheduler = BatchScheduler(engine, mode="per_request", max_batch=4, wait_ms=0, queue_capacity=8)
        await scheduler.start()
        try:
            await asyncio.gather(scheduler.submit("a", 3), scheduler.submit("b", 3))
            assert engine.calls == [1, 1]
        finally:
            await scheduler.close()
    asyncio.run(scenario())


def test_queue_full_refuses_new_work_and_shutdown_drains_in_flight_call():
    async def scenario():
        engine = CountingEngine(delay=.05)
        scheduler = BatchScheduler(engine, mode="per_request", max_batch=1, wait_ms=0, queue_capacity=1)
        await scheduler.start()
        first = asyncio.create_task(scheduler.submit("slow", 5))
        await asyncio.sleep(.005)
        second = asyncio.create_task(scheduler.submit("queued", 5))
        await asyncio.sleep(.005)
        with pytest.raises(OverflowError): await scheduler.submit("rejected", 5)
        await scheduler.close()
        assert (await first)["text"] == "answer:slow"
        assert (await second)["text"] == "answer:queued"
    asyncio.run(scenario())


def test_test_mode_api_uses_only_injected_fake_engine():
    async def scenario():
        engine = CountingEngine()
        settings = Settings(mode="static_batch", max_batch=2, batch_wait_ms=1, test_mode=True)
        app = create_app(settings, engine=engine)
        async with app.router.lifespan_context(app):
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                health = await client.get("/health/ready")
                response = await client.post("/v1/generate", json={"prompt":"hello", "max_new_tokens":6})
                invalid = await client.post("/v1/generate", json={"prompt":"", "max_new_tokens":999})
                metrics = await client.get("/metrics")
        assert health.json()["test_mode"] is True
        assert response.status_code == 200 and response.json()["text"].startswith("answer:")
        assert invalid.status_code == 422
        assert "miniserve_requests_total" in metrics.text
    asyncio.run(scenario())


def test_continuous_batching_is_not_advertised_as_supported():
    with pytest.raises(ValueError, match="continuous batching is not implemented"):
        Settings(mode="continuous")


def test_fake_model_requires_explicit_test_mode(monkeypatch):
    monkeypatch.setenv("MINISERVE_MODEL", "fake")
    monkeypatch.setenv("MINISERVE_TEST_MODE", "false")
    with pytest.raises(ValueError, match="fake model is allowed only"):
        Settings.from_env()


def test_fake_streaming_emits_visible_test_mode_fragments():
    assert list(FakeEngine().stream_one("local test", 8)) == ["TEST MODE ", "stream response"]


def test_stream_endpoint_emits_server_sent_events_and_completion_metadata():
    async def scenario():
        settings = Settings(mode="per_request", test_mode=True)
        app = create_app(settings, engine=FakeEngine())
        async with app.router.lifespan_context(app):
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                response = await client.post("/v1/generate/stream", json={"prompt": "hello", "max_new_tokens": 8})
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        assert '"delta": "TEST MODE "' in response.text
        assert '"delta": "stream response"' in response.text
        assert '"done": true' in response.text
    asyncio.run(scenario())


def test_stream_endpoint_rejects_static_batch_mode():
    async def scenario():
        app = create_app(Settings(mode="static_batch", test_mode=True), engine=FakeEngine())
        async with app.router.lifespan_context(app):
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                response = await client.post("/v1/generate/stream", json={"prompt": "hello"})
        assert response.status_code == 409
        assert "per_request mode" in response.json()["detail"]
    asyncio.run(scenario())

import asyncio
import pytest
from fastapi.testclient import TestClient
from inferencegrid.api import create_app
from inferencegrid.backends import SimBackend
from inferencegrid.ratelimit import RateLimiter, TokenBucket
from inferencegrid.registry import ModelRegistry
from inferencegrid.router import Replica, Router
from inferencegrid.scheduler import QueueFull, Scheduler


def go(c):
    return asyncio.run(c)


async def drain(s, n):
    while len(s.completed) < n:
        await asyncio.sleep(0.005)


def test_all_modes_complete_with_correct_token_counts():
    async def t(mode):
        s = Scheduler(SimBackend(base_ms=1), mode=mode, max_batch=4)
        s.start()
        reqs = [s.submit("a b c", n) for n in (1, 3, 5, 2, 7)]
        await drain(s, 5)
        await s.stop()
        assert [r.n_tokens for r in reqs] == [1, 3, 5, 2, 7]
    for m in ("naive", "static", "continuous"):
        go(t(m))


def test_batching_amortizes_cost_and_continuous_beats_static():
    async def t(mode):
        s = Scheduler(SimBackend(base_ms=10, per_seq_ms=0.5), mode=mode, max_batch=8)
        s.start()
        # mixed lengths: static batching waits on the longest sequence
        for n in (4, 40, 4, 40, 4, 40, 4, 40, 4, 4, 4, 4, 4, 4, 4, 4):
            s.submit("x", n)
        loop = asyncio.get_event_loop(); t0 = loop.time()
        await drain(s, 16)
        await s.stop()
        return loop.time() - t0
    naive, static, cont = (go(t(m)) for m in ("naive", "static", "continuous"))
    assert static < naive and cont < static


def test_backpressure():
    async def t():
        s = Scheduler(SimBackend(), max_queue=2)  # loop not started
        s.submit("a", 1); s.submit("a", 1)
        with pytest.raises(QueueFull):
            s.submit("a", 1)
    go(t())


def test_router_picks_least_loaded_and_skips_unhealthy():
    async def t():
        r = Router()
        a = Replica("a", "m", "v1", Scheduler(SimBackend(base_ms=50)))
        b = Replica("b", "m", "v1", Scheduler(SimBackend(base_ms=50)))
        r.add(a); r.add(b)
        a.scheduler.submit("x", 5); a.scheduler.submit("x", 5)
        assert r.pick("m", "v1").name == "b"
        b.healthy = False
        assert r.pick("m", "v1").name == "a"
        a.draining = True
        with pytest.raises(LookupError):
            r.pick("m", "v1")
        for x in (a, b):
            await x.scheduler.stop()
    go(t())


def test_registry_deploy_and_rollback():
    reg = ModelRegistry()
    reg.deploy("m", "v1"); reg.deploy("m", "v2")
    assert reg.current("m") == "v2"
    assert reg.rollback("m") == "v1"
    with pytest.raises(ValueError):
        reg.rollback("m")


def test_token_bucket_with_fake_clock():
    now = [0.0]
    b = TokenBucket(1.0, 2, clock=lambda: now[0])
    assert b.allow() and b.allow() and not b.allow()
    now[0] = 1.0
    assert b.allow() and not b.allow()


def make_client(**kw):
    reg, router = ModelRegistry(), Router()
    return reg, router, create_app(reg, router, **kw)


def test_http_end_to_end_stream_rollback_and_limits():
    reg, router, app = make_client(limiter=RateLimiter(rate_per_s=0.001, burst=3))
    with TestClient(app) as c:
        router.add(Replica("r1", "m", "v1", Scheduler(SimBackend(base_ms=1))))
        router.add(Replica("r2", "m", "v2", Scheduler(SimBackend(base_ms=1))))
        reg.deploy("m", "v1")
        body = {"model": "m", "messages": [{"role": "user", "content": "hi there"}], "max_tokens": 3}
        r = c.post("/v1/chat/completions", json=body)
        assert r.status_code == 200 and r.json()["usage"]["completion_tokens"] == 3
        assert c.get("/v1/models").json()["data"][0]["version"] == "v1"
        # deploy needs a serving replica; v3 has none
        assert c.post("/admin/deploy", json={"model": "m", "version": "v3"}).status_code == 409
        assert c.post("/admin/deploy", json={"model": "m", "version": "v2"}).status_code == 200
        assert c.post("/admin/rollback/m").json()["current"] == "v1"
        # streaming
        s = c.post("/v1/chat/completions", json={**body, "stream": True})
        assert s.text.strip().endswith("data: [DONE]") and s.text.count('"content"') == 3
        # third request (burst=3) hits an unknown model; the fourth is rate limited
        assert c.post("/v1/chat/completions", json={**body, "model": "nope"}).status_code == 404
        assert c.post("/v1/chat/completions", json=body).status_code == 429
        assert "requests_total" in c.get("/metrics").text


def test_http_overload_returns_503():
    reg, router, app = make_client()
    with TestClient(app) as c:
        # scheduler never started: queue fills deterministically
        sch = Scheduler(SimBackend(), max_queue=0)
        router.replicas.append(Replica("r", "m", "v1", sch))
        reg.deploy("m", "v1")
        r = c.post("/v1/chat/completions", json={"model": "m", "messages": [{"role": "user", "content": "x"}]})
        assert r.status_code == 503 and r.headers["retry-after"] == "1"

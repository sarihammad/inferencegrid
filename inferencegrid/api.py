"""OpenAI-compatible HTTP API (chat completions, streaming + non-streaming)."""
from __future__ import annotations

import json
import time
import uuid

from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse
from pydantic import BaseModel

from .metrics import Metrics
from .ratelimit import RateLimiter
from .registry import ModelRegistry
from .router import Router
from .scheduler import QueueFull, Scheduler


class Message(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    model: str
    messages: list[Message]
    max_tokens: int = 64
    stream: bool = False


class DeployRequest(BaseModel):
    model: str
    version: str


def create_app(registry: ModelRegistry, router: Router, limiter: RateLimiter | None = None) -> FastAPI:
    app = FastAPI(title="InferenceGrid")
    metrics = Metrics()
    limiter = limiter or RateLimiter(rate_per_s=50, burst=100)

    @app.get("/v1/models")
    def models():
        return {"object": "list", "data": [{"id": m["model"], "object": "model", "version": m["current"]}
                                          for m in registry.list()]}

    @app.post("/v1/chat/completions")
    async def chat(body: ChatRequest, authorization: str = Header(default="anonymous")):
        if not limiter.allow(authorization):
            metrics.inc("requests_total", code="429", reason="rate_limit")
            return JSONResponse({"error": {"message": "rate limit exceeded"}}, 429, {"Retry-After": "1"})
        try:
            version = registry.current(body.model)
            replica = router.pick(body.model, version)
        except (KeyError, LookupError) as e:
            metrics.inc("requests_total", code="404")
            raise HTTPException(404, f"model unavailable: {e}")
        prompt = "\n".join(m.content for m in body.messages)
        try:
            req = replica.scheduler.submit(prompt, body.max_tokens)
        except QueueFull:
            metrics.inc("requests_total", code="503", reason="backpressure")
            return JSONResponse({"error": {"message": "server overloaded"}}, 503, {"Retry-After": "1"})
        cid, created = f"chatcmpl-{uuid.uuid4().hex[:12]}", int(time.time())

        def chunk(delta, finish=None):
            return {"id": cid, "object": "chat.completion.chunk", "created": created, "model": body.model,
                    "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}

        if body.stream:
            async def gen():
                yield f"data: {json.dumps(chunk({'role': 'assistant'}))}\n\n"
                async for tok in Scheduler.stream(req):
                    yield f"data: {json.dumps(chunk({'content': tok}))}\n\n"
                yield f"data: {json.dumps(chunk({}, 'stop'))}\n\n"
                yield "data: [DONE]\n\n"
                metrics.observe(req); metrics.inc("requests_total", code="200")
            return StreamingResponse(gen(), media_type="text/event-stream")

        text = "".join([t async for t in Scheduler.stream(req)])
        metrics.observe(req); metrics.inc("requests_total", code="200")
        return {"id": cid, "object": "chat.completion", "created": created, "model": body.model,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
                "usage": {"completion_tokens": req.n_tokens}}

    @app.post("/admin/deploy")
    def deploy(d: DeployRequest):
        if not any(r.model == d.model and r.version == d.version for r in router.replicas):
            raise HTTPException(409, "no replica is serving that version; add replicas first")
        return {"current": registry.deploy(d.model, d.version)}

    @app.post("/admin/rollback/{model}")
    def rollback(model: str):
        try:
            return {"current": registry.rollback(model)}
        except ValueError as e:
            raise HTTPException(409, str(e))

    @app.get("/metrics", response_class=PlainTextResponse)
    def prom():
        return metrics.render(router.utilization())

    return app

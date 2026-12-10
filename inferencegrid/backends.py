"""Inference backends. The scheduler talks to a backend through `step`, which
advances every sequence in the batch by one token (one decode iteration)."""
from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from typing import Protocol


@dataclass
class Sequence:
    id: str
    prompt: str
    max_tokens: int
    generated: int = 0
    prefilled: bool = False
    state: dict = field(default_factory=dict)


class Backend(Protocol):
    name: str
    async def step(self, batch: list[Sequence]) -> list[tuple[str, bool]]:
        """Returns (token, finished) for each sequence in the batch."""


class SimBackend:
    """Simulated accelerator. NOT a GPU: step latency is modeled as

        base + per_seq * len(batch) + prefill_per_token * (prompt tokens being prefilled)

    i.e. a fixed per-iteration cost amortized across the batch, which is the
    property that makes batching worthwhile on real hardware. Used to test and
    compare scheduling policies deterministically."""

    def __init__(self, name="sim", base_ms=20.0, per_seq_ms=1.0, prefill_per_token_ms=0.05):
        self.name = name
        self.base, self.per_seq, self.prefill = base_ms / 1e3, per_seq_ms / 1e3, prefill_per_token_ms / 1e3

    async def step(self, batch):
        new_tokens = sum(len(s.prompt.split()) for s in batch if not s.prefilled)
        await asyncio.sleep(self.base + self.per_seq * len(batch) + self.prefill * new_tokens)
        out = []
        for s in batch:
            s.prefilled = True
            s.generated += 1
            out.append((f"tok{s.generated} ", s.generated >= s.max_tokens))
        return out


class VLLMProxyBackend:
    """Forwards whole requests to a vLLM OpenAI-compatible server, which does
    its own continuous batching and KV-cache (PagedAttention) management.
    Implements the same interface by streaming one request per sequence.
    NOTE: written against vLLM's documented OpenAI API; not exercised against a
    live vLLM server in this repo's tests (no GPU available)."""

    def __init__(self, base_url: str, model: str, name="vllm"):
        import httpx
        self.name, self.model = name, model
        self.client = httpx.AsyncClient(base_url=base_url, timeout=None)

    async def stream(self, prompt: str, max_tokens: int):
        async with self.client.stream("POST", "/v1/completions", json={
                "model": self.model, "prompt": prompt, "max_tokens": max_tokens, "stream": True}) as r:
            r.raise_for_status()
            async for line in r.aiter_lines():
                if line.startswith("data: ") and line != "data: [DONE]":
                    yield json.loads(line[6:])["choices"][0]["text"]

    async def step(self, batch):  # pragma: no cover - requires a vLLM server
        raise NotImplementedError("use stream(); vLLM batches internally")

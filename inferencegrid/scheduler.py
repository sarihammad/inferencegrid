"""Batching scheduler, implemented from scratch.

Modes:
  naive       one request at a time (batch size 1)
  static      form a batch, run it until *every* sequence finishes, then admit more
  continuous  after every decode step, finished sequences leave and waiting
              ones join (iteration-level scheduling, as in Orca/vLLM)
"""
from __future__ import annotations

import asyncio
import time
import uuid
from dataclasses import dataclass, field

from .backends import Backend, Sequence


class QueueFull(Exception):
    pass


@dataclass
class Request:
    seq: Sequence
    out: asyncio.Queue = field(default_factory=asyncio.Queue)
    t_submit: float = field(default_factory=time.perf_counter)
    t_first: float | None = None
    t_done: float | None = None
    n_tokens: int = 0


class Scheduler:
    def __init__(self, backend: Backend, mode: str = "continuous", max_batch: int = 8,
                 max_queue: int = 64, max_wait_ms: float = 5.0):
        assert mode in ("naive", "static", "continuous")
        self.backend, self.mode = backend, mode
        self.max_batch = 1 if mode == "naive" else max_batch
        self.max_queue, self.max_wait = max_queue, max_wait_ms / 1e3
        self.waiting: list[Request] = []
        self.active: list[Request] = []
        self.completed: list[Request] = []
        self._wake = asyncio.Event()
        self._task: asyncio.Task | None = None
        self.steps = 0

    # --- lifecycle
    def start(self):
        if self._task is None:
            self._task = asyncio.create_task(self._loop())

    async def stop(self):
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None

    # --- client API
    @property
    def load(self) -> int:
        return len(self.waiting) + len(self.active)

    def submit(self, prompt: str, max_tokens: int) -> Request:
        if len(self.waiting) >= self.max_queue:
            raise QueueFull()  # backpressure: caller should return 429
        req = Request(Sequence(uuid.uuid4().hex[:8], prompt, max_tokens))
        self.waiting.append(req)
        self.start()  # no-op if running; requires a running event loop
        self._wake.set()
        return req

    @staticmethod
    async def stream(req: Request):
        while True:
            tok = await req.out.get()
            if tok is None:
                return
            yield tok

    # --- loop
    def _admit(self):
        while self.waiting and len(self.active) < self.max_batch:
            self.active.append(self.waiting.pop(0))

    async def _loop(self):
        while True:
            if not self.active and not self.waiting:
                self._wake.clear()
                await self._wake.wait()
                # brief window to let a batch form (dynamic batching)
                if self.max_batch > 1 and self.max_wait:
                    await asyncio.sleep(self.max_wait)
            if self.mode == "continuous" or not self.active:
                self._admit()
            if not self.active:
                continue
            batch = self.active
            results = await self.backend.step([r.seq for r in batch])
            self.steps += 1
            now = time.perf_counter()
            still = []
            for r, (tok, fin) in zip(batch, results):
                if r.t_first is None:
                    r.t_first = now
                r.n_tokens += 1
                r.out.put_nowait(tok)
                if fin:
                    r.t_done = now
                    r.out.put_nowait(None)
                    self.completed.append(r)
                else:
                    still.append(r)
            self.active = still

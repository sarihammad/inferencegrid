"""Routes requests to the least-loaded healthy replica serving a model@version.
Load is the scheduler's queued+running sequence count (a proxy for GPU
occupancy). Replicas can be drained or marked unhealthy."""
from __future__ import annotations

from dataclasses import dataclass

from .scheduler import Scheduler


@dataclass
class Replica:
    name: str
    model: str
    version: str
    scheduler: Scheduler
    healthy: bool = True
    draining: bool = False


class Router:
    def __init__(self):
        self.replicas: list[Replica] = []
        self.routed: dict[str, int] = {}

    def add(self, r: Replica):
        self.replicas.append(r)  # scheduler starts lazily on first submit

    def pick(self, model: str, version: str) -> Replica:
        cands = [r for r in self.replicas
                 if r.model == model and r.version == version and r.healthy and not r.draining]
        if not cands:
            raise LookupError(f"no healthy replica for {model}@{version}")
        best = min(cands, key=lambda r: r.scheduler.load)
        self.routed[best.name] = self.routed.get(best.name, 0) + 1
        return best

    def utilization(self) -> dict[str, float]:
        return {r.name: r.scheduler.load / (r.scheduler.max_batch + r.scheduler.max_queue) for r in self.replicas}

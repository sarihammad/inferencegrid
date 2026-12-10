"""Model registry with versioned deployments and rollback."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ModelEntry:
    versions: list[str] = field(default_factory=list)   # deployment history
    meta: dict[str, dict] = field(default_factory=dict)

    @property
    def current(self) -> str | None:
        return self.versions[-1] if self.versions else None


class ModelRegistry:
    def __init__(self):
        self.models: dict[str, ModelEntry] = {}

    def deploy(self, model: str, version: str, meta: dict | None = None) -> str:
        e = self.models.setdefault(model, ModelEntry())
        if e.current == version:
            return version
        e.versions.append(version)
        e.meta[version] = meta or {}
        return version

    def rollback(self, model: str) -> str:
        e = self.models.get(model)
        if not e or len(e.versions) < 2:
            raise ValueError("nothing to roll back to")
        e.versions.pop()
        return e.versions[-1]

    def current(self, model: str) -> str:
        e = self.models.get(model)
        if not e or not e.current:
            raise KeyError(model)
        return e.current

    def list(self) -> list[dict]:
        return [{"model": m, "current": e.current, "history": list(e.versions)} for m, e in self.models.items()]

"""Minimal Prometheus text-format metrics (counters + latency summaries)."""
from collections import defaultdict


def percentile(xs, p):
    if not xs:
        return 0.0
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(p / 100 * (len(xs) - 1))))]


class Metrics:
    def __init__(self):
        self.counters = defaultdict(int)
        self.ttft: list[float] = []
        self.tpot: list[float] = []

    def inc(self, name, **labels):
        self.counters[(name, tuple(sorted(labels.items())))] += 1

    def observe(self, req):
        if req.t_first and req.t_done:
            self.ttft.append(req.t_first - req.t_submit)
            if req.n_tokens > 1:
                self.tpot.append((req.t_done - req.t_first) / (req.n_tokens - 1))

    def render(self, utilization: dict[str, float]) -> str:
        lines = []
        for (n, labels), v in sorted(self.counters.items()):
            lb = ",".join(f'{k}="{val}"' for k, val in labels)
            lines.append(f"{n}{{{lb}}} {v}")
        for name, xs in (("ttft_seconds", self.ttft), ("tpot_seconds", self.tpot)):
            for q in (50, 95, 99):
                lines.append(f'{name}{{quantile="{q/100}"}} {percentile(xs, q):.6f}')
        for k, v in utilization.items():
            lines.append(f'replica_load_ratio{{replica="{k}"}} {v:.4f}')
        return "\n".join(lines) + "\n"

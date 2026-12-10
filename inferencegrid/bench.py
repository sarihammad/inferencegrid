"""Compare scheduling policies on the SIMULATED backend.

Results measure scheduling behavior under the sim's latency model, not GPU
performance. To benchmark real engines, point VLLMProxyBackend at a vLLM
server and drive it with k6/locust (see README)."""
from __future__ import annotations

import argparse
import asyncio
import random

from .backends import SimBackend
from .metrics import percentile
from .scheduler import Scheduler


async def run(mode, n, rate, seed=0):
    rnd = random.Random(seed)
    s = Scheduler(SimBackend(), mode=mode, max_batch=16, max_queue=10_000)
    s.start()
    reqs, t0 = [], asyncio.get_event_loop().time()
    for _ in range(n):
        reqs.append(s.submit("word " * rnd.randint(8, 64), rnd.randint(8, 48)))
        await asyncio.sleep(rnd.expovariate(rate))
    while len(s.completed) < n:
        await asyncio.sleep(0.01)
    wall = asyncio.get_event_loop().time() - t0
    await s.stop()
    ttft = [r.t_first - r.t_submit for r in reqs]
    lat = [r.t_done - r.t_submit for r in reqs]
    toks = sum(r.n_tokens for r in reqs)
    return dict(mode=mode, tok_s=toks / wall, rps=n / wall,
                ttft_p50=percentile(ttft, 50), ttft_p95=percentile(ttft, 95),
                lat_p50=percentile(lat, 50), lat_p95=percentile(lat, 95), lat_p99=percentile(lat, 99))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--requests", type=int, default=100)
    ap.add_argument("--rate", type=float, default=20.0, help="arrivals per second")
    a = ap.parse_args()
    print(f"SIMULATED backend, {a.requests} requests, Poisson arrivals at {a.rate}/s")
    print(f"{'mode':<11}{'tok/s':>8}{'req/s':>8}{'ttft p50':>10}{'ttft p95':>10}{'lat p50':>9}{'lat p95':>9}{'lat p99':>9}")
    for mode in ("naive", "static", "continuous"):
        r = asyncio.run(run(mode, a.requests, a.rate))
        print(f"{r['mode']:<11}{r['tok_s']:>8.0f}{r['rps']:>8.1f}{r['ttft_p50']:>10.3f}{r['ttft_p95']:>10.3f}"
              f"{r['lat_p50']:>9.3f}{r['lat_p95']:>9.3f}{r['lat_p99']:>9.3f}")


if __name__ == "__main__":
    main()

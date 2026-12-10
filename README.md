# InferenceGrid

LLM serving gateway focused on scheduling: an OpenAI-compatible API in front of a batching scheduler, GPU-aware routing and a versioned model registry. Includes a from-scratch batching scheduler compared against naive and static batching.

## What is implemented

- **OpenAI-compatible API**: `POST /v1/chat/completions` (streaming SSE and non-streaming), `GET /v1/models`.
- **Batching scheduler** (`scheduler.py`), three policies: `naive` (batch of 1), `static` (batch runs to completion), `continuous` (iteration-level: sequences join/leave the batch every decode step).
- **Backpressure**: bounded queue; overload returns `503` with `Retry-After`.
- **Rate limiting**: per-key token bucket, `429` with `Retry-After`.
- **Routing**: least-loaded healthy replica for the active `model@version`; replicas can be drained or marked unhealthy.
- **Model registry**: deployment history, `POST /admin/deploy`, `POST /admin/rollback/{model}`.
- **Metrics**: Prometheus text at `/metrics` (request counters, TTFT/TPOT quantiles, per-replica load).
- **vLLM adapter** (`VLLMProxyBackend`): forwards to a vLLM OpenAI server, which handles its own batching and KV-cache.

## Run

```bash
pip install -e '.[dev]'
pytest
python -m inferencegrid.bench --requests 100 --rate 20
```

## Scheduler comparison (SIMULATED backend)

These numbers come from `SimBackend`, a latency model with a fixed per-iteration cost shared by the batch plus a small per-sequence cost. **They are not GPU measurements.** They show how the policies behave under that model; Poisson arrivals at 20 req/s, 100 requests, max batch 16, one run, seed 0.

| mode | tok/s | req/s | TTFT p50 (s) | TTFT p95 (s) | latency p50 (s) | latency p99 (s) |
|---|---|---|---|---|---|---|
| naive | 45 | 1.6 | 29.7 | 53.1 | 30.7 | 55.7 |
| static | 268 | 9.7 | 2.68 | 4.49 | 3.48 | 5.53 |
| continuous | 367 | 13.3 | 0.93 | 1.55 | 1.79 | 2.93 |

At this arrival rate the naive policy is overloaded, so its latency is queueing delay. The ordering (continuous > static > naive) is what the model is meant to demonstrate.

## Not done / limitations

- No GPU run: `VLLMProxyBackend` is written against vLLM's documented API but has not been tested against a live server. Real TTFT/TPOT/cost-per-token numbers require a GPU host and are not published.
- The gateway is Python/FastAPI; no Go/Rust gateway, Envoy, Redis cache or Kubernetes autoscaler is included.
- Metrics are in-process, not OpenTelemetry. The router only sees in-process replicas.
- The scheduler does not model KV-cache memory; with the vLLM backend that is handled by vLLM.

"""Prometheus metrics (blueprint section 11).

With several worker processes, set PROMETHEUS_MULTIPROC_DIR before the app starts;
/metrics then adds up the numbers from all workers.
"""
import os

from fastapi import APIRouter, Request, Response
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    REGISTRY,
    CollectorRegistry,
    Counter,
    Histogram,
    generate_latest,
    multiprocess,
)
from redis.exceptions import RedisError

# Seconds. Dense around the 25 ms design goal.
LATENCY_BUCKETS = (0.002, 0.005, 0.01, 0.015, 0.02, 0.025, 0.035, 0.05, 0.075, 0.1, 0.25, 0.5, 1.0)

INFERENCE = Histogram("fraud_inference_duration_seconds", "Model-only time", buckets=LATENCY_BUCKETS)
REQUEST = Histogram("fraud_request_processing_seconds",
                    "Request received to response body built (the one latency metric)",
                    buckets=LATENCY_BUCKETS)
DECISIONS = Counter("fraud_decisions", "Decisions made", ["decision", "merchant"])
SCORE = Histogram("fraud_score", "Distribution of calibrated scores",
                  buckets=(0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1.0))
REDIS_FALLBACK = Counter("redis_fallback", "Times Redis failed and safe defaults or a direct write were used")
RATE_LIMITED = Counter("rate_limited", "Requests answered with 429")
IDEMPOTENT_REPLAYS = Counter("idempotent_replays", "Retries answered from the stored response")

router = APIRouter()


@router.get("/metrics", include_in_schema=False)
def metrics(request: Request):
    if os.getenv("PROMETHEUS_MULTIPROC_DIR"):
        registry = CollectorRegistry()
        multiprocess.MultiProcessCollector(registry)
    else:
        registry = REGISTRY
    body = generate_latest(registry) + queue_gauges(request.app.state)
    return Response(body, media_type=CONTENT_TYPE_LATEST)


def queue_gauges(state) -> bytes:
    """Read at scrape time, so the value is never stale and needs no per-worker file."""
    try:
        backlog = state.redis.xlen(state.audit_stream)  # records not yet saved to Postgres
        pending = 0
        try:
            pending = state.redis.xpending(state.audit_stream, "audit-workers")["pending"]
        except Exception:  # the worker has not created its group yet
            pass
    except RedisError:
        return b""
    return (
        "# HELP audit_stream_lag Audit records waiting to be saved\n"
        "# TYPE audit_stream_lag gauge\n"
        f"audit_stream_lag {backlog}\n"
        "# HELP audit_stream_pending Audit records read by a worker but not yet saved\n"
        "# TYPE audit_stream_pending gauge\n"
        f"audit_stream_pending {pending}\n"
    ).encode()

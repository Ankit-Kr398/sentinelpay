"""Prometheus metrics: the right numbers move for the right events."""
from prometheus_client import REGISTRY

SCORE = "/api/v1/score"


def body(tx_id="1"):
    return {"transaction_id": tx_id, "timestamp": 1000, "user_id": "alice", "amount": 50.0}


def value(name, **labels):
    return REGISTRY.get_sample_value(name, labels or None) or 0.0


def test_a_scored_request_updates_the_latency_decision_and_score_metrics(env):
    t = env.tenant()
    before = (value("fraud_request_processing_seconds_count"), value("fraud_inference_duration_seconds_count"),
              value("fraud_score_count"))
    decision = env.client.post(SCORE, json=body(), headers=t.headers).json()["decision"]
    after = (value("fraud_request_processing_seconds_count"), value("fraud_inference_duration_seconds_count"),
             value("fraud_score_count"))
    assert [a - b for a, b in zip(after, before)] == [1, 1, 1]
    assert value("fraud_decisions_total", decision=decision, merchant=t.merchant_id) == 1


def test_retries_rate_limits_and_failures_are_counted(env, env_redis_down):
    t = env.tenant(rps=2)
    replays, limited = value("idempotent_replays_total"), value("rate_limited_total")
    env.client.post(SCORE, json=body("a"), headers=t.headers)
    env.client.post(SCORE, json=body("a"), headers=t.headers)   # retry
    env.client.post(SCORE, json=body("b"), headers=t.headers)   # third request this second
    assert value("idempotent_replays_total") - replays == 1
    assert value("rate_limited_total") - limited == 1

    fallbacks = value("redis_fallback_total")
    d = env_redis_down.tenant()
    env_redis_down.client.post(SCORE, json=body("c"), headers=d.headers)
    assert value("redis_fallback_total") > fallbacks


def test_metrics_endpoint_shows_the_queue_backlog(env):
    t = env.tenant()
    env.client.post(SCORE, json=body(), headers=t.headers)
    page = env.client.get("/metrics").text
    assert "audit_stream_lag 1" in page and "fraud_request_processing_seconds_bucket" in page
    env.worker().run_once(block_ms=0)
    assert "audit_stream_lag 0" in env.client.get("/metrics").text

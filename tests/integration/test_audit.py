"""Audit pipeline: API -> Redis Stream -> worker -> PostgreSQL."""
import json

import pytest
from sqlalchemy import text
from sqlalchemy.exc import OperationalError

SCORE = "/api/v1/score"


def body(tx_id="1", **extra):
    return {"transaction_id": tx_id, "timestamp": 1000, "user_id": "alice@x", "amount": 50.0,
            "device_id": "my-phone", "ip_address": "10.0.0.1", "card_network": "visa", **extra}


def rows(session_factory, tenant, sql="SELECT * FROM transactions WHERE merchant_id = :m"):
    with session_factory() as db:
        return db.execute(text(sql), {"m": tenant.merchant_id}).mappings().all()


def drain(worker):
    while worker.run_once(block_ms=0):
        pass


def test_a_decision_is_queued_without_touching_postgres_and_without_raw_ids(env, session_factory):
    t = env.tenant()
    env.client.post(SCORE, json=body(), headers=t.headers)
    [(_, fields)] = env.redis.xrange(env.stream)
    record = json.loads(fields["data"])
    assert rows(session_factory, t) == []  # nothing in Postgres until the worker runs
    text_form = fields["data"]
    assert "alice" not in text_form and "my-phone" not in text_form and "10.0.0.1" not in text_form
    assert record["raw_features"]["card_network"] == "visa"
    assert record["feature_vector"]["tx_count_5m"] == 0 and record["feature_vector"]["addr1"] is None


def test_worker_stores_the_record_and_clears_the_stream(env, session_factory):
    t = env.tenant()
    reply = env.client.post(SCORE, json=body("tx-9"), headers=t.headers).json()
    assert env.worker().run_once(block_ms=0) == 1
    [row] = rows(session_factory, t)
    assert row["external_tx_id"] == "tx-9" and row["decision"] == reply["decision"]
    assert row["fraud_score"] == pytest.approx(reply["fraud_score"])
    assert row["top_reasons"] == reply["top_reasons"] and row["degraded"] is False
    assert len(row["user_ref"]) == 64 and "alice" not in row["user_ref"]
    assert row["feature_vector"]["amount_vs_user_avg"] == 1.0
    assert env.redis.xlen(env.stream) == 0
    assert env.redis.xpending(env.stream, "audit-workers")["pending"] == 0


def test_a_retried_request_is_queued_only_once(env):
    t = env.tenant()
    env.client.post(SCORE, json=body(), headers=t.headers)
    env.client.post(SCORE, json=body(), headers=t.headers)
    assert env.redis.xlen(env.stream) == 1


def test_the_same_record_delivered_twice_makes_one_row(env, session_factory):
    t = env.tenant()
    env.client.post(SCORE, json=body(), headers=t.headers)
    [(_, fields)] = env.redis.xrange(env.stream)
    env.redis.xadd(env.stream, fields)  # a duplicate, as after a worker retry
    drain(env.worker())
    assert len(rows(session_factory, t)) == 1
    assert env.redis.xlen(f"{env.stream}:dead") == 0  # skipped quietly, not treated as an error


def test_records_from_a_crashed_worker_are_picked_up_by_another(env, session_factory):
    t = env.tenant()
    env.client.post(SCORE, json=body(), headers=t.headers)
    crashed = env.worker(consumer="crashed")
    crashed.redis.xreadgroup("audit-workers", "crashed", {env.stream: ">"}, count=10)  # read, never acked
    assert rows(session_factory, t) == []
    assert env.worker(consumer="healthy", claim_idle_ms=0).run_once(block_ms=0) == 1
    assert len(rows(session_factory, t)) == 1 and env.redis.xlen(env.stream) == 0


def test_records_wait_while_postgres_is_down_then_arrive(env, session_factory):
    t = env.tenant()
    env.client.post(SCORE, json=body(), headers=t.headers)

    def broken():
        raise OperationalError("connect", {}, Exception("postgres is down"))

    env.worker(sessions=broken).run_once(block_ms=0)
    assert env.redis.xlen(env.stream) == 1 and rows(session_factory, t) == []  # not lost
    env.worker(claim_idle_ms=0).run_once(block_ms=0)
    assert len(rows(session_factory, t)) == 1


def test_a_broken_record_is_set_aside_and_does_not_block_good_ones(env, session_factory):
    t = env.tenant()
    env.redis.xadd(env.stream, {"data": "this is not json"})
    env.client.post(SCORE, json=body(), headers=t.headers)
    bad_value = json.loads(env.redis.xrange(env.stream)[1][1]["data"])
    bad_value.update(external_tx_id="out-of-range", fraud_score=7.0)  # violates the 0..1 rule
    env.redis.xadd(env.stream, {"data": json.dumps(bad_value)})
    drain(env.worker())
    assert [r["external_tx_id"] for r in rows(session_factory, t)] == ["1"]
    assert env.redis.xlen(f"{env.stream}:dead") == 2 and env.redis.xlen(env.stream) == 0


def test_many_records_in_several_batches(env, session_factory):
    t = env.tenant(rps=10_000)
    for i in range(250):
        assert env.client.post(SCORE, json=body(f"b{i}"), headers=t.headers).status_code == 200
    worker = env.worker(batch=100)
    assert [worker.run_once(block_ms=0) for _ in range(4)] == [100, 100, 50, 0]
    assert len(rows(session_factory, t)) == 250


def test_if_redis_is_down_the_decision_is_still_saved(env_redis_down, session_factory):
    t = env_redis_down.tenant()
    reply = env_redis_down.client.post(SCORE, json=body("outage"), headers=t.headers).json()
    [row] = rows(session_factory, t)
    assert reply["degraded"] is True and row["degraded"] is True and row["external_tx_id"] == "outage"


def test_end_to_end_an_analyst_can_label_an_audited_decision(env, session_factory):
    t = env.tenant()
    env.client.post(SCORE, json=body("review-me"), headers=t.headers)
    drain(env.worker())
    [row] = rows(session_factory, t)
    done = env.client.patch(f"/api/v1/transactions/{row['id']}/label",
                            json={"label": "CONFIRMED_FRAUD"}, headers=t.analyst)
    assert done.status_code == 200

"""The drift job reads recent decisions from Postgres and computes PSI."""
import uuid
from datetime import datetime, timezone

import numpy as np
import pytest

from app.db.models import Transaction
from monitoring.drift_job import MONITORED, compute_once, publish
from monitoring.psi import make_reference
from prometheus_client import REGISTRY

RNG = np.random.default_rng(1)  # fixed seed: the tests are repeatable


def draw(n, amount_factor=1.0):
    """Live-like values; the reference is built from the same family, so unshifted data is calm."""
    mixed = lambda p, hi: np.where(RNG.random(n) < p, RNG.integers(1, hi, n), 0)
    return {"TransactionAmt": RNG.lognormal(4, 1, n) * amount_factor, "tx_count_5m": mixed(0.05, 3),
            "tx_count_1h": mixed(0.1, 4), "spend_1h": mixed(0.1, 4) * RNG.lognormal(4, 1, n),
            "distinct_devices_24h": mixed(0.05, 3),
            "amount_vs_user_avg": np.where(RNG.random(n) < 0.5, 1.0, RNG.lognormal(0, 0.5, n)),
            "seconds_since_last_tx": RNG.exponential(40000, n), "score": RNG.beta(1, 30, n)}


def reference():
    sample = draw(20000)
    return {"score": make_reference(sample["score"]),
            "features": {k: make_reference(v) for k, v in sample.items() if k != "score"}}


def add(env, tenant, n, amount_factor=1.0, degraded=False):
    sample = draw(n, amount_factor)
    with env.sessions() as db:
        for i in range(n):
            db.add(Transaction(
                merchant_id=uuid.UUID(tenant.merchant_id), external_tx_id=uuid.uuid4().hex, user_ref="u" * 64,
                amount=10.0, event_ts=datetime.now(timezone.utc), raw_features={}, top_reasons=[],
                feature_vector={k: float(v[i]) for k, v in sample.items() if k != "score"},
                fraud_score=min(1.0, float(sample["score"][i])), decision="APPROVE",
                model_version="test", processing_ms=1.0, degraded=degraded))
        db.commit()


def test_normal_traffic_is_quiet_and_shifted_traffic_is_flagged(env):
    t = env.tenant()
    ref = reference()
    add(env, t, 300)
    quiet = compute_once(env.sessions, ref, min_samples=200, merchant_id=t.merchant_id)
    assert quiet["n"] >= 300 and max(quiet["psi"].values()) < 0.2
    add(env, t, 300, amount_factor=4.0)
    flagged = compute_once(env.sessions, ref, min_samples=200, merchant_id=t.merchant_id)
    assert flagged["psi"]["TransactionAmt"] > 0.2


def test_too_few_decisions_gives_no_numbers(env):
    t = env.tenant()
    add(env, t, 20)
    assert compute_once(env.sessions, reference(), min_samples=200, merchant_id=t.merchant_id)["psi"] == {}


def test_degraded_decisions_are_left_out(env):
    t = env.tenant()
    add(env, t, 300, degraded=True)
    assert compute_once(env.sessions, reference(), min_samples=200, merchant_id=t.merchant_id)["n"] == 0


def test_published_gauges_clear_when_there_is_no_data():
    publish({"n": 500, "psi": {name: 0.5 for name in ["score", *MONITORED]}})
    assert REGISTRY.get_sample_value("drift_psi", {"feature": "score"}) == 0.5
    publish({"n": 3, "psi": {}})
    assert np.isnan(REGISTRY.get_sample_value("drift_psi", {"feature": "score"}))

"""Scoring API tests. Need Redis and Postgres running. A tiny throwaway model stands in for v1."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app.services.ml_service import ModelService
from ml.feature_pipeline import CATEGORICAL_FEATURES, build_feature_frame, build_user_id
from tests.integration.conftest import Env

DATA_DIR, REAL_MODEL = Path("data/raw"), Path("artifacts/v1")


def payload(tx_id="1", ts=1000, **extra):
    return {"transaction_id": tx_id, "timestamp": ts, "user_id": "alice@x", "amount": 50.0, **extra}


def test_scores_a_minimal_request(env):
    t = env.tenant()
    body = env.client.post("/api/v1/score", json=payload(), headers=t.headers).json()
    assert 0 <= body["fraud_score"] <= 1
    assert body["decision"] in {"APPROVE", "CHALLENGE", "BLOCK"}
    assert body["model_version"] == "test" and body["degraded"] is False
    assert len(body["top_reasons"]) <= 3


def test_retry_returns_the_same_response_and_counts_once(env):
    t = env.tenant()
    first = env.client.post("/api/v1/score", json=payload(), headers=t.headers).json()
    assert env.client.post("/api/v1/score", json=payload(), headers=t.headers).json() == first
    [history] = list(env.redis.scan_iter(f"t2:{t.merchant_id}:u:*:txs"))
    assert env.redis.zcard(history) == 1
    assert "alice" not in history  # user ID is pseudonymized


def test_request_still_in_progress_gets_409(env):
    t = env.tenant()
    env.redis.set(f"idem:{t.key_hash}:1:lock", "pending", ex=30)
    assert env.client.post("/api/v1/score", json=payload(), headers=t.headers).status_code == 409


def test_redis_down_gives_a_degraded_answer_and_still_checks_the_key(env_redis_down):
    t = env_redis_down.tenant()
    ok = env_redis_down.client.post("/api/v1/score", json=payload(), headers=t.headers)
    assert ok.status_code == 200 and ok.json()["degraded"] is True
    bad = env_redis_down.client.post("/api/v1/score", json=payload(), headers={"X-API-Key": "sk_live_nope"})
    assert bad.status_code == 401


@pytest.mark.parametrize("change", [{"amount": 0}, {"amount": -5}, {"timestamp": "today"}, {"amont": 1}])
def test_bad_input_is_rejected(env, change):
    t = env.tenant()
    assert env.client.post("/api/v1/score", json={**payload(), **change}, headers=t.headers).status_code == 422


@pytest.mark.skipif(
    not ((REAL_MODEL / "model.txt").exists() and (DATA_DIR / "train_transaction.csv").exists()),
    reason="needs artifacts/v1 model and data/raw",
)
def test_api_scores_match_offline_scores_on_real_data(session_factory):
    """End to end: the API must give the same score as the training-side code."""
    tx = pd.read_csv(DATA_DIR / "train_transaction.csv", nrows=2000, usecols=[
        "TransactionID", "TransactionDT", "TransactionAmt", "ProductCD", "card1", "card4", "card6",
        "addr1", "dist1", "P_emaildomain", "R_emaildomain", "D1"])
    identity = pd.read_csv(DATA_DIR / "train_identity.csv",
                           usecols=["TransactionID", "DeviceType", "DeviceInfo"])
    df = tx.merge(identity, on="TransactionID", how="left")
    df["user_id"] = build_user_id(df)
    df["device_id"] = df["DeviceInfo"]
    offline = build_feature_frame(df)
    for col in CATEGORICAL_FEATURES:
        offline[col] = offline[col].astype("category")

    fields = {"product_code": "ProductCD", "card_network": "card4", "card_type": "card6",
              "email_domain": "P_emaildomain", "recipient_email_domain": "R_emaildomain",
              "billing_zip": "addr1", "billing_shipping_distance": "dist1",
              "device_id": "device_id", "device_type": "DeviceType"}
    env = Env(REAL_MODEL, session_factory)
    try:
        t = env.tenant(rps=10**6)
        model = env.client.app.state.model
        expected = model.calibrator.predict(model.explainer.booster.predict(offline[model.features]))
        got = []
        for row in df.to_dict("records"):  # already in event order
            body = {"transaction_id": str(row["TransactionID"]), "timestamp": row["TransactionDT"],
                    "user_id": row["user_id"], "amount": row["TransactionAmt"]}
            body |= {name: row[col] for name, col in fields.items() if pd.notna(row[col])}
            response = env.client.post("/api/v1/score", json=body, headers=t.headers).json()
            assert response["degraded"] is False
            got.append(response["fraud_score"])
        np.testing.assert_allclose(got, expected, rtol=1e-9, atol=1e-9)
    finally:
        env.close()


def test_reasons_can_be_limited_to_flagged_decisions(env):
    """REASONS_FOR=flagged skips the expensive explanation for approved payments only."""
    t = env.tenant()
    model = env.client.app.state.model
    explained = []
    real = model.reasons
    model.reasons = lambda *args: (explained.append(1), real(*args))[1]

    def decide_everything_as(threshold):
        model.thresholds = {0.01: threshold, 0.05: threshold}  # 2.0: always APPROVE, 0.0: always BLOCK

    def send(tx_id):
        return env.client.post("/api/v1/score", json=payload(tx_id), headers=t.headers).json()

    model.reasons_for, _ = "flagged", decide_everything_as(2.0)
    approved = send("a")
    assert approved["decision"] == "APPROVE" and approved["top_reasons"] == [] and explained == []
    decide_everything_as(0.0)
    assert send("b")["decision"] == "BLOCK" and len(explained) == 1
    model.reasons_for, _ = "all", decide_everything_as(2.0)
    assert send("c")["decision"] == "APPROVE" and len(explained) == 2  # the default explains everything


def test_unknown_reasons_mode_is_refused_at_startup(tiny_model):
    with pytest.raises(ValueError):
        ModelService(tiny_model, reasons_for="sometimes")

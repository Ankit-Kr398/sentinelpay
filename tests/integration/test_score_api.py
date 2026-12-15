"""Scoring API tests. Need Redis running. A tiny throwaway model stands in for v1."""
import json
import uuid
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.core.config import redis_url
from app.core.merchant import MerchantContext, current_merchant
from app.main import create_app, make_redis
from ml.calibrate import Platt
from ml.feature_pipeline import (CATEGORICAL_FEATURES, FEATURES_ALL, build_feature_frame,
                                 build_user_id)

DATA_DIR, REAL_MODEL = Path("data/raw"), Path("artifacts/v1")


@pytest.fixture(scope="module")
def tiny_model(tmp_path_factory):
    out = tmp_path_factory.mktemp("model")
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.uniform(0, 100, (500, len(FEATURES_ALL))), columns=FEATURES_ALL)
    for col in CATEGORICAL_FEATURES:
        X[col] = pd.Series(rng.choice(["a", "b"], 500)).astype("category")
    y = rng.integers(0, 2, 500)
    booster = lgb.train({"objective": "binary", "verbose": -1}, lgb.Dataset(X, y), 5)
    booster.save_model(str(out / "model.txt"))
    joblib.dump(Platt().fit(booster.predict(X), y), out / "calibrator.joblib")
    (out / "meta.json").write_text(json.dumps({
        "version": "test", "features": FEATURES_ALL, "categorical_features": CATEGORICAL_FEATURES,
        "threshold_table": [{"target_fpr": 0.01, "threshold": 0.9},
                            {"target_fpr": 0.05, "threshold": 0.6}],
    }))
    return out


def client_for(model_dir, url=None):
    """Yield (client, merchant_id) with a unique merchant, then delete its keys."""
    redis = make_redis(url or redis_url())
    merchant = f"test-{uuid.uuid4().hex}"
    app = create_app(model_dir, redis, pepper="test-pepper")
    app.dependency_overrides[current_merchant] = lambda: MerchantContext(id=merchant)
    with TestClient(app) as client:
        yield client, merchant
    if url is None:
        for pattern in (f"t:{merchant}:*", f"idem:{merchant}:*"):
            for key in redis.scan_iter(pattern, count=1000):
                redis.delete(key)


@pytest.fixture
def api(tiny_model):
    yield from client_for(tiny_model)


def payload(tx_id="1", ts=1000, **extra):
    return {"transaction_id": tx_id, "timestamp": ts, "user_id": "alice@x", "amount": 50.0, **extra}


def test_scores_a_minimal_request(api):
    client, _ = api
    body = client.post("/api/v1/score", json=payload()).json()
    assert 0 <= body["fraud_score"] <= 1
    assert body["decision"] in {"APPROVE", "CHALLENGE", "BLOCK"}
    assert body["model_version"] == "test" and body["degraded"] is False
    assert len(body["top_reasons"]) <= 3


def test_retry_returns_the_same_response_and_counts_once(api):
    client, merchant = api
    first = client.post("/api/v1/score", json=payload()).json()
    assert client.post("/api/v1/score", json=payload()).json() == first
    redis = client.app.state.redis
    [history] = list(redis.scan_iter(f"t:{merchant}:u:*:txs"))
    assert redis.zcard(history) == 1
    assert "alice" not in history  # user ID is pseudonymized


def test_request_still_in_progress_gets_409(api):
    client, merchant = api
    client.app.state.redis.set(f"idem:{merchant}:1:lock", "pending", ex=30)
    assert client.post("/api/v1/score", json=payload()).status_code == 409


def test_redis_down_gives_a_degraded_answer(tiny_model):
    for client, _ in client_for(tiny_model, url="redis://127.0.0.1:1/0"):
        response = client.post("/api/v1/score", json=payload())
        assert response.status_code == 200 and response.json()["degraded"] is True


@pytest.mark.parametrize("change", [{"amount": 0}, {"amount": -5}, {"timestamp": "today"}, {"amont": 1}])
def test_bad_input_is_rejected(api, change):
    client, _ = api
    assert client.post("/api/v1/score", json={**payload(), **change}).status_code == 422


@pytest.mark.skipif(
    not ((REAL_MODEL / "model.txt").exists() and (DATA_DIR / "train_transaction.csv").exists()),
    reason="needs artifacts/v1 model and data/raw",
)
def test_api_scores_match_offline_scores_on_real_data():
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

    fields = {"currency": None, "product_code": "ProductCD", "card_network": "card4",
              "card_type": "card6", "email_domain": "P_emaildomain",
              "recipient_email_domain": "R_emaildomain", "billing_zip": "addr1",
              "billing_shipping_distance": "dist1", "device_id": "device_id",
              "device_type": "DeviceType"}
    for client, _ in client_for(REAL_MODEL):
        model = client.app.state.model
        expected = model.calibrator.predict(model.explainer.booster.predict(offline[model.features]))
        got = []
        for row in df.to_dict("records"):  # already in event order
            body = {"transaction_id": str(row["TransactionID"]), "timestamp": row["TransactionDT"],
                    "user_id": row["user_id"], "amount": row["TransactionAmt"]}
            body |= {name: row[col] for name, col in fields.items() if col and pd.notna(row[col])}
            response = client.post("/api/v1/score", json=body).json()
            assert response["degraded"] is False
            got.append(response["fraud_score"])
        np.testing.assert_allclose(got, expected, rtol=1e-9, atol=1e-9)

"""The no-pandas scoring path must give exactly the same answer as the pandas path."""
import json
import random

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest

from app.schemas.transaction import ScoreRequest
from app.services.ml_service import SAFE_VELOCITY, ModelService
from ml.calibrate import Platt
from ml.feature_pipeline import CATEGORICAL_FEATURES, FEATURES_ALL

LEVELS = {"ProductCD": ["W", "C", "R", "H", "S"], "card4": ["visa", "mastercard", "american express", "discover"],
          "card6": ["debit", "credit"], "P_emaildomain": ["gmail.com", "yahoo.com", "hotmail.com", "anonymous.com"],
          "R_emaildomain": ["gmail.com", "yahoo.com"], "DeviceType": ["desktop", "mobile"]}


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    out = tmp_path_factory.mktemp("realistic_levels")
    rng = np.random.default_rng(0)
    n = 4000
    X = pd.DataFrame({c: rng.lognormal(3, 1, n) for c in FEATURES_ALL})
    for col, levels in LEVELS.items():
        X[col] = pd.Series(rng.choice(levels, n)).astype("category")
    y = ((X["TransactionAmt"] > 40) ^ (rng.random(n) < 0.2)).astype(int)
    booster = lgb.train({"objective": "binary", "num_leaves": 15, "verbose": -1, "min_data_in_leaf": 20},
                        lgb.Dataset(X, y), 40)
    booster.save_model(str(out / "model.txt"))
    joblib.dump(Platt().fit(booster.predict(X), y), out / "calibrator.joblib")
    (out / "meta.json").write_text(json.dumps({
        "version": "t", "features": FEATURES_ALL, "categorical_features": CATEGORICAL_FEATURES,
        "threshold_table": [{"target_fpr": 0.01, "threshold": 0.9}, {"target_fpr": 0.05, "threshold": 0.6}]}))
    return ModelService(out)


def random_request(rng: random.Random) -> tuple[ScoreRequest, dict]:
    def pick(options):
        return rng.choice([None, *options])  # None = field missing

    body = {"transaction_id": "t", "timestamp": rng.randint(86_400, 15_000_000), "user_id": "u",
            "amount": rng.choice([rng.uniform(0.01, 3000), float(rng.randint(1, 500)), round(rng.uniform(1, 90), 2)]),
            "product_code": pick(["W", "w", "C", "R", "H", "S", "Z"]),  # "Z" is unknown to the model
            "card_network": pick(["visa", "VISA", "mastercard", "american express", "discover", "other-card"]),
            "card_type": pick(["debit", "credit", "charge card"]),
            "email_domain": pick(["gmail.com", "yahoo.com", "hotmail.com", "anonymous.com", "new-domain.example"]),
            "recipient_email_domain": pick(["gmail.com", "yahoo.com", "x.example"]),
            "device_type": pick(["desktop", "mobile", "tablet"]),
            "billing_zip": pick([315.0, 204.0, 87.0]), "billing_shipping_distance": pick([0.0, 12.0, 4500.0])}
    velocity = {"tx_count_5m": rng.randint(0, 6), "tx_count_1h": rng.randint(0, 12),
                "spend_1h": rng.choice([0.0, rng.uniform(1, 5000)]), "distinct_devices_24h": rng.randint(0, 5),
                "seconds_since_last_tx": rng.choice([30 * 86400, rng.randint(1, 100_000)]),
                "amount_vs_user_avg": rng.choice([1.0, rng.uniform(0.1, 20)])}
    return ScoreRequest(**{k: v for k, v in body.items() if v is not None}), velocity


def test_fast_path_matches_pandas_path_on_random_requests(model):
    rng = random.Random(7)
    for _ in range(400):
        req, velocity = random_request(rng)
        fast, slow = model.score(req, velocity), model.score_with_pandas(req, velocity)
        assert fast[0] == pytest.approx(slow[0], rel=1e-12, abs=1e-15)
        assert fast[1] == slow[1]  # the same reason sentences
        assert fast[2] == slow[2]  # the same stored feature vector


def test_safe_defaults_and_empty_request_also_match(model):
    req = ScoreRequest(transaction_id="t", timestamp=1000, user_id="u", amount=1.0)
    fast, slow = model.score(req, SAFE_VELOCITY), model.score_with_pandas(req, SAFE_VELOCITY)
    assert fast[0] == pytest.approx(slow[0], rel=1e-12) and fast[1:] == slow[1:]

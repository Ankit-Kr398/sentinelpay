"""Tests for ml/feature_to_reason.py. Uses a tiny model trained on synthetic data."""
import lightgbm as lgb
import numpy as np
import pandas as pd

from ml.feature_pipeline import CATEGORICAL_FEATURES, PAYLOAD_FEATURES_V1, VELOCITY_FEATURES
from ml.feature_to_reason import BUILDERS, ReasonExplainer, reasons_for_row, sentence_for

FEATURES = PAYLOAD_FEATURES_V1 + VELOCITY_FEATURES


def make_frame(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "TransactionAmt": rng.uniform(1, 800, n).round(2),
        "ProductCD": rng.choice(list("WCHRS"), n),
        "card4": rng.choice(["visa", "mastercard"], n),
        "card6": rng.choice(["debit", "credit"], n),
        "P_emaildomain": rng.choice(["gmail.com", "yahoo.com", None], n),
        "R_emaildomain": rng.choice(["gmail.com", None], n),
        "addr1": rng.choice([100.0, 200.0, np.nan], n),
        "dist1": rng.choice([5.0, 300.0, np.nan], n),
        "DeviceType": rng.choice(["mobile", "desktop", None], n),
        "hour": rng.integers(0, 24, n), "dow": rng.integers(0, 7, n),
        "amount_cents": rng.choice([0.0, 0.99, 0.5], n),
        "tx_count_5m": rng.integers(0, 5, n), "tx_count_1h": rng.integers(0, 8, n),
        "spend_1h": rng.uniform(0, 900, n), "distinct_devices_24h": rng.integers(0, 4, n),
        "seconds_since_last_tx": rng.choice([30.0, 4000.0, 2592000.0], n),
        "amount_vs_user_avg": rng.uniform(0.2, 6, n),
    })
    df["is_night"] = (df["hour"] < 6).astype("int8")
    for c in CATEGORICAL_FEATURES:
        df[c] = df[c].astype("category")
    risk = (0.6 * (df["tx_count_1h"] >= 4) + 0.6 * (df["amount_vs_user_avg"] > 4)
            + 0.5 * (df["tx_count_5m"] >= 3) + 0.4 * (df["distinct_devices_24h"] >= 3)
            + 0.4 * (df["seconds_since_last_tx"] < 60) + 0.3 * (df["dist1"] > 100))
    y = (risk + rng.normal(0, 0.25, n) > 0.9).astype(int)
    return df, y


def trained_explainer():
    X, y = make_frame()
    model = lgb.LGBMClassifier(n_estimators=40, verbose=-1, random_state=0).fit(X[FEATURES], y)
    return ReasonExplainer(model.booster_, FEATURES), model, X


def test_every_model_feature_has_a_builder():
    assert set(FEATURES) <= set(BUILDERS)


def test_contributions_reproduce_the_model_probability():
    ex, model, X = trained_explainer()
    proba, _ = ex.explain(X.head(200))
    np.testing.assert_allclose(proba, model.predict_proba(X.head(200)[FEATURES])[:, 1], rtol=1e-6)


def test_reasons_are_distinct_nonempty_and_at_most_three():
    ex, _, X = trained_explainer()
    _, reasons = ex.explain(X.head(300))
    for r in reasons:
        assert len(r) <= 3 and len(set(r)) == len(r)
        assert all(isinstance(s, str) and s for s in r)
    assert any(len(r) == 3 for r in reasons)


def test_only_positive_contributors_become_reasons():
    values = [4, 2, 0.0, 0, 5.0, 1.0]
    feats = ["tx_count_5m", "tx_count_1h", "spend_1h", "distinct_devices_24h",
             "seconds_since_last_tx", "amount_vs_user_avg"]
    contrib = np.array([1.5, -2.0, 0.3, 0.0, 0.5, 0.01])  # last one is below the noise floor
    r = reasons_for_row(feats, values, contrib, k=3)
    assert r[0] == "4 earlier transactions from this customer in the last 5 minutes"
    assert len(r) == 3
    assert not any("last hour" in s and "earlier" in s for s in r)  # negative contributor skipped


def test_duplicate_sentences_are_merged():
    feats = ["tx_count_1h", "spend_1h", "tx_count_5m"]
    r = reasons_for_row(feats, [0, 0.0, 3], np.array([0.9, 0.8, 0.7]), k=3)
    assert r.count("No recent activity from this customer") == 1
    assert len(r) == 2


def test_missing_and_special_values():
    assert sentence_for("DeviceType", np.nan) == "Device type was not provided"
    assert sentence_for("seconds_since_last_tx", 2592000.0) == "First transaction seen for this customer"
    assert sentence_for("seconds_since_last_tx", 45.0) == "Only 45 seconds since this customer's previous transaction"
    assert sentence_for("is_night", 0) is None
    assert sentence_for("amount_vs_user_avg", 4.2) == "Amount is 4.2x this customer's average"
    assert sentence_for("tx_count_1h", 1) == "1 earlier transaction from this customer in the last hour"

"""Turn LightGBM TreeSHAP contributions into plain-English risk reasons.

How it works
- booster.predict(X, pred_contrib=True) returns one contribution per feature plus a
  bias column, in log-odds space. Positive = pushed the score toward fraud.
- The contributions of a row sum to the model's raw score, so ONE call gives both
  the probability and the reasons (no second model pass in the hot path).
- Reasons are the top-k POSITIVE contributors, each turned into a sentence that
  states the actual value. Wording stays truthful: SHAP shows a value pushed THIS score
  up given the other features, not that the value is risky in general. So for features
  where the direction is not obvious (amount, region, email domain) we say the value
  "raised the risk score", and never "unusually high" unless the value itself shows it.
- Returns UP TO k reasons: a low-risk transaction may have fewer than k real signals.
"""
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from ml.feature_pipeline import DEFAULT_SECONDS_SINCE_LAST

MIN_CONTRIBUTION = 0.02  # ignore tiny pushes (log-odds); they are noise, not reasons


def _pl(n, word):
    return f"{n} {word}{'' if n == 1 else 's'}"


def _duration(sec):
    sec = float(sec)
    if sec < 60:
        return _pl(int(sec), "second")
    if sec < 3600:
        return _pl(int(sec // 60), "minute")
    if sec < 86400:
        return _pl(int(sec // 3600), "hour")
    return _pl(int(sec // 86400), "day")


def _count(window):
    def build(v):
        n = int(v)
        if n == 0:
            return "No recent activity from this customer"
        return f"{_pl(n, 'earlier transaction')} from this customer in the last {window}"
    return build


def _spend(v):
    if v == 0:
        return "No recent activity from this customer"
    return f"{v:,.2f} spent by this customer in the last hour"


def _devices(v):
    n = int(v)
    if n == 0:
        return "No device history for this customer"
    return f"{_pl(n, 'different device')} used by this customer in the last 24 hours"


def _since_last(v):
    if v >= DEFAULT_SECONDS_SINCE_LAST:
        return "First transaction seen for this customer"
    if v < 3600:
        return f"Only {_duration(v)} since this customer's previous transaction"
    return f"{_duration(v).capitalize()} since this customer's previous transaction"


def _cents(v):
    if v == 0:
        return "Whole-number amount (no cents) raised the risk score"
    return f"Amount cents (.{int(round(v * 100)):02d}) raised the risk score"


# One builder per model feature. A builder may return None = "nothing useful to say".
BUILDERS = {
    "tx_count_5m": _count("5 minutes"),
    "tx_count_1h": _count("hour"),
    "spend_1h": _spend,
    "distinct_devices_24h": _devices,
    "seconds_since_last_tx": _since_last,
    "amount_vs_user_avg": lambda v: f"Amount is {v:.1f}x this customer's average",
    "TransactionAmt": lambda v: f"Transaction amount ({v:,.2f}) raised the risk score",
    "ProductCD": lambda v: f"Product category '{v}' raised the risk score",
    "card4": lambda v: f"Card network '{v}' raised the risk score",
    "card6": lambda v: f"Card type '{v}' raised the risk score",
    "P_emaildomain": lambda v: f"Customer email domain '{v}' raised the risk score",
    "R_emaildomain": lambda v: f"Recipient email domain '{v}' raised the risk score",
    "addr1": lambda v: f"Billing region {int(v)} raised the risk score",
    "dist1": lambda v: f"Billing/shipping distance ({v:,.0f}) raised the risk score",
    "DeviceType": lambda v: f"Purchase from a {v} device raised the risk score",
    "hour": lambda v: f"Time of day ({int(v):02d}:00) raised the risk score",
    "dow": lambda v: "Day of the week raised the risk score",
    "amount_cents": _cents,
    "is_night": lambda v: "Purchase made late at night" if v == 1 else None,
}

# Used when a feature is missing from the request but still pushed the score up.
MISSING_LABELS = {
    "ProductCD": "Product category", "card4": "Card network", "card6": "Card type",
    "P_emaildomain": "Customer email domain", "R_emaildomain": "Recipient email domain",
    "addr1": "Billing region", "dist1": "Billing/shipping distance", "DeviceType": "Device type",
}


def sentence_for(feature, value):
    """One reason sentence for a feature value, or None if there is nothing useful to say."""
    if pd.isna(value):
        label = MISSING_LABELS.get(feature)
        return f"{label} was not provided" if label else None
    return BUILDERS[feature](value)


def reasons_for_row(features, values, contrib_row, k=3, min_contribution=MIN_CONTRIBUTION):
    """Top-k distinct reasons from one row of contributions (bias column already removed)."""
    out = []
    for i in np.argsort(-contrib_row):
        if contrib_row[i] < min_contribution or len(out) >= k:
            break
        s = sentence_for(features[i], values[i])
        if s and s not in out:
            out.append(s)
    return out


class ReasonExplainer:
    def __init__(self, booster, features, min_contribution=MIN_CONTRIBUTION):
        self.booster = booster
        self.features = list(features)
        self.min_contribution = min_contribution

    @classmethod
    def from_artifacts(cls, artifact_dir):
        d = Path(artifact_dir)
        meta = json.loads((d / "meta.json").read_text())
        return cls(lgb.Booster(model_file=str(d / "model.txt")), meta["features"])

    def contributions(self, X):
        """(n, n_features + 1) array; last column is the bias."""
        return self.booster.predict(X[self.features], pred_contrib=True)

    @staticmethod
    def raw_probability(contrib):
        """Row sum = raw log-odds, so this equals booster.predict(X) without a second pass."""
        return 1.0 / (1.0 + np.exp(-contrib.sum(axis=1)))

    def explain_row(self, numbers, values, k=3):
        """One transaction, no pandas: `numbers` is the model input row (categories as codes),
        `values` the same row as people read it (strings, NaN for missing).
        One thread: with many requests at once, the web workers are the parallelism."""
        contrib = self.booster.predict(np.asarray([numbers], dtype=np.float64), pred_contrib=True, num_threads=1)
        reasons = reasons_for_row(self.features, values, contrib[0, :-1], k, self.min_contribution)
        return float(self.raw_probability(contrib)[0]), reasons

    def explain(self, X, k=3):
        """Return (raw_probability array, list of reason lists), one entry per row of X."""
        contrib = self.contributions(X)
        values = X[self.features].astype(object).to_numpy()
        reasons = [reasons_for_row(self.features, values[i], contrib[i, :-1], k, self.min_contribution)
                   for i in range(len(X))]
        return self.raw_probability(contrib), reasons

"""Compare the vectorized features against a slow, obviously-correct loop.

Random data with many ties (same timestamp) and missing devices on purpose.
"""
import numpy as np
import pandas as pd

from ml.feature_pipeline import (
    DEFAULT_AMOUNT_RATIO,
    DEFAULT_SECONDS_SINCE_LAST,
    W_1H,
    W_5M,
    W_24H,
    compute_velocity_features,
)


def make_data(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "TransactionID": rng.permutation(n) + 1,
            "user_id": rng.integers(0, 40, n).astype(str),
            "TransactionDT": rng.integers(0, 3 * 86400, n) // 60 * 60,  # coarse -> ties
            "TransactionAmt": rng.uniform(1, 500, n).round(2),
            "device_id": rng.choice(["a", "b", "c", "d", None], n),
        }
    )
    return df.sample(frac=1, random_state=seed).reset_index(drop=True)


def brute_force(df):
    rows = []
    for _, r in df.iterrows():
        u = df[df.user_id == r.user_id]
        ts = r.TransactionDT
        before = u[u.TransactionDT < ts]
        arrived = u[(u.TransactionDT < ts) | ((u.TransactionDT == ts) & (u.TransactionID < r.TransactionID))]
        w1h = before[before.TransactionDT >= ts - W_1H]
        w24 = before[before.TransactionDT >= ts - W_24H]
        rows.append(
            {
                "tx_count_5m": int((before.TransactionDT >= ts - W_5M).sum()),
                "tx_count_1h": len(w1h),
                "spend_1h": w1h.TransactionAmt.sum(),
                "distinct_devices_24h": w24.device_id.dropna().nunique(),
                "seconds_since_last_tx": ts - before.TransactionDT.max() if len(before) else DEFAULT_SECONDS_SINCE_LAST,
                "amount_vs_user_avg": r.TransactionAmt / arrived.TransactionAmt.mean() if len(arrived) else DEFAULT_AMOUNT_RATIO,
            }
        )
    return pd.DataFrame(rows, index=df.index)


def test_matches_bruteforce():
    df = make_data()
    fast = compute_velocity_features(df)
    slow = brute_force(df)
    for col in slow.columns:
        np.testing.assert_allclose(fast[col].astype(float), slow[col].astype(float), rtol=1e-9, atol=1e-6, err_msg=col)

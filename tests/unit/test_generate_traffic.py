import random

import numpy as np
import pandas as pd

from scripts.generate_traffic import build_payloads


def rows(n=200):
    rng = np.random.default_rng(0)
    return pd.DataFrame({
        "TransactionID": np.arange(n), "TransactionDT": np.sort(rng.integers(13_000_000, 13_100_000, n)),
        "TransactionAmt": rng.uniform(5, 200, n).round(2), "user_id": rng.integers(0, 40, n).astype(str),
        "device_id": rng.choice(np.array(["Windows", "iOS Device", None], dtype=object), n),
        "ProductCD": "W", "card4": "visa", "card6": "debit", "P_emaildomain": "gmail.com",
        "R_emaildomain": None, "addr1": 315.0, "dist1": np.nan, "DeviceType": "desktop"})


def test_normal_mode_replays_the_rows_unchanged_and_in_order():
    df = rows()
    out = build_payloads(df, "normal", random.Random(0))
    assert [p["transaction_id"] for p in out] == [str(i) for i in df["TransactionID"]]
    assert [p["amount"] for p in out] == df["TransactionAmt"].tolist()
    assert "dist1" not in out[0] and "billing_shipping_distance" not in out[0]  # missing stays missing


def test_drift_mode_raises_amounts_adds_new_devices_and_bursts_in_time_order():
    df = rows()
    out = build_payloads(df, "drift", random.Random(0), amount_factor=3.0)
    assert len(out) > len(df)
    assert [p["timestamp"] for p in out] == sorted(p["timestamp"] for p in out)
    originals = [p for p in out if "-b" not in p["transaction_id"]]
    assert np.mean([p["amount"] for p in originals]) > 2.5 * df["TransactionAmt"].mean()
    assert sum(p.get("device_id", "").startswith("drift-") for p in out) > len(out) * 0.5
    assert len({p["transaction_id"] for p in out}) == len(out)  # unique ids

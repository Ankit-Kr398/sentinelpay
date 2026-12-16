"""Offline (pandas) and online (Redis) velocity features must be identical.

Needs a running Redis: docker compose up -d --wait
"""
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from redis import Redis

from app.core.config import redis_url
from app.core.security import pseudonymize
from app.services.redis_service import VelocityStore, seed_history
from ml.feature_pipeline import VELOCITY_FEATURES, build_user_id, compute_velocity_features

DATA_DIR = Path("data/raw")


@pytest.fixture
def redis_and_merchant():
    client = Redis.from_url(redis_url(), decode_responses=True)
    merchant = f"test-{uuid.uuid4().hex}"
    yield client, merchant
    for pattern in (f"t:{merchant}:*", f"idem:{merchant}:*"):
        for key in client.scan_iter(pattern, count=1000):
            client.delete(key)


def replay(client, merchant, df):
    """Send rows through Redis in (timestamp, TransactionID) order."""
    store = VelocityStore(client)
    rows = {}
    ordered = df.sort_values(["TransactionDT", "TransactionID"])
    for index, r in zip(ordered.index, ordered.itertuples()):
        rows[index] = store.record_and_read(
            merchant_id=merchant, user_ref=r.user_id, tx_id=str(r.TransactionID),
            ts=r.TransactionDT, amount=r.TransactionAmt,
            device_ref=r.device_id if pd.notna(r.device_id) else None,
            lock_key=f"idem:{merchant}:{r.TransactionID}:lock",
        )
    return pd.DataFrame.from_dict(rows, orient="index").loc[df.index]


def assert_parity(client, merchant, df):
    offline = compute_velocity_features(df)
    online = replay(client, merchant, df)
    for col in VELOCITY_FEATURES:
        # Exact equality: even a 1e-12 difference can send a tree down another branch.
        np.testing.assert_array_equal(
            online[col].astype(float), offline[col].astype(float), err_msg=col
        )


def synthetic(n, users, span, step, seed):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "TransactionID": np.arange(1, n + 1),
        "user_id": rng.integers(0, users, n).astype(str),
        "TransactionDT": rng.integers(0, span, n) // step * step,  # coarse -> many ties
        # Half repeated prices: these expose tiny rounding differences.
        "TransactionAmt": np.where(rng.random(n) < 0.5, rng.choice([29.95, 59.0, 100.1, 335.317], n),
                                   rng.uniform(1, 500, n).round(3)),
        "device_id": rng.choice(["a", "b", "c", "d|x", None], n),
    })


def test_parity_busy_users(redis_and_merchant):
    assert_parity(*redis_and_merchant, synthetic(3000, users=20, span=3 * 86400, step=60, seed=1))


def test_parity_long_gaps_and_pruning(redis_and_merchant):
    # Gaps longer than the 25h pruning horizon, with same-timestamp ties.
    assert_parity(*redis_and_merchant, synthetic(1500, users=150, span=120 * 86400, step=43200, seed=2))


@pytest.mark.skipif(not (DATA_DIR / "train_transaction.csv").exists(), reason="IEEE-CIS data not in data/raw")
def test_parity_real_data(redis_and_merchant):
    tx = pd.read_csv(
        DATA_DIR / "train_transaction.csv", nrows=20000,
        usecols=["TransactionID", "TransactionDT", "TransactionAmt", "card1", "addr1", "D1"],
    )
    identity = pd.read_csv(DATA_DIR / "train_identity.csv", usecols=["TransactionID", "DeviceInfo"])
    df = tx.merge(identity, on="TransactionID", how="left")
    df["user_id"] = build_user_id(df)
    df["device_id"] = df["DeviceInfo"]
    assert_parity(*redis_and_merchant, df)


def test_duplicate_is_not_counted_twice(redis_and_merchant):
    client, merchant = redis_and_merchant
    store = VelocityStore(client)

    def send(tx_id, ts):
        return store.record_and_read(
            merchant_id=merchant, user_ref="u", tx_id=tx_id, ts=ts, amount=10.0,
            device_ref=None, lock_key=f"idem:{merchant}:{tx_id}:lock",
        )

    send("1", 1000)
    assert send("1", 1000) is None          # lock still held
    client.delete(f"idem:{merchant}:1:lock")
    assert send("1", 1000) is None          # lock gone, already recorded
    assert send("2", 1100)["tx_count_5m"] == 1


def test_replay_started_from_seeded_history_matches_offline(redis_and_merchant):
    """Seeding history (used by scripts/generate_traffic.py) must be equivalent to replaying it."""
    client, merchant = redis_and_merchant
    df = synthetic(2500, users=60, span=40 * 86400, step=3600, seed=3)
    ordered = df.sort_values(["TransactionDT", "TransactionID"])
    split = 1200  # the boundary can fall between same-timestamp rows on purpose
    history, live = ordered.iloc[:split], ordered.iloc[split:]
    seed_history(client, merchant, history, "test-pepper", int(live["TransactionDT"].iloc[0]))
    store = VelocityStore(client)
    online = {}
    for index, r in zip(live.index, live.itertuples()):
        online[index] = store.record_and_read(
            merchant_id=merchant, user_ref=pseudonymize(r.user_id, "test-pepper"),
            tx_id=str(r.TransactionID), ts=r.TransactionDT, amount=r.TransactionAmt,
            device_ref=pseudonymize(r.device_id, "test-pepper") if pd.notna(r.device_id) else None,
            lock_key=f"idem:{merchant}:{r.TransactionID}:lock")
    online = pd.DataFrame.from_dict(online, orient="index")
    offline = compute_velocity_features(df).loc[live.index]
    for col in VELOCITY_FEATURES:
        np.testing.assert_array_equal(online[col].astype(float), offline[col].astype(float), err_msg=col)

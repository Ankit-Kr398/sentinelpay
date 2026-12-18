"""Offline feature definitions. The single source of truth for velocity features.

Contract (app/services/lua/velocity.lua must match this exactly; enforced by tests/test_parity.py):
- Events are ordered by (user, event timestamp, transaction id).
- Window features use the half-open interval [ts - W, ts): prior events only,
  so events with the same timestamp never count each other.
- Event timestamp from the payload, never wall-clock now().
- amount_vs_user_avg uses ALL prior events in arrival order (a running sum / n),
  so an earlier event with the same timestamp IS included. This matches the
  running-average hash updated in the Lua script.
- Missing device -> ignored for distinct_devices_24h.
"""
import numpy as np
import pandas as pd

W_5M, W_1H, W_24H = 300, 3600, 86400

# Deterministic defaults, shared by offline and online paths.
DEFAULT_SECONDS_SINCE_LAST = 30 * 86400  # "no prior transaction" = 30 days
DEFAULT_AMOUNT_RATIO = 1.0

# Money is summed as whole millionths. Integer sums are exact, so offline and Redis
# give bit-identical values (float sums gave 0.9999999999 vs 1.0, which can flip a tree split).
AMOUNT_SCALE = 1_000_000


def to_units(amount: float) -> int:
    return int(round(amount * AMOUNT_SCALE))

VELOCITY_FEATURES = [
    "tx_count_5m",
    "tx_count_1h",
    "spend_1h",
    "distinct_devices_24h",
    "seconds_since_last_tx",
    "amount_vs_user_avg",
]


def build_user_id(df: pd.DataFrame) -> pd.Series:
    """Proxy user id = card1 + addr1 + account-start day (day - D1).

    IEEE-CIS has no real user id. D1 is "days since card start", so
    (transaction day - D1) is constant for one card. Missing parts become -1.
    """
    day = df["TransactionDT"] // 86400
    start_day = (day - df["D1"]).round()
    parts = [
        df["card1"].fillna(-1).astype("int64").astype(str),
        df["addr1"].fillna(-1).astype("int64").astype(str),
        start_day.fillna(-1).astype("int64").astype(str),
    ]
    return parts[0] + "_" + parts[1] + "_" + parts[2]


def compute_velocity_features(
    df: pd.DataFrame,
    user_col: str = "user_id",
    ts_col: str = "TransactionDT",
    amt_col: str = "TransactionAmt",
    dev_col: str = "device_id",
    id_col: str = "TransactionID",
) -> pd.DataFrame:
    """Return the six velocity features, aligned to df.index (must be unique)."""
    if not df.index.is_unique:
        raise ValueError("df.index must be unique (use reset_index(drop=True))")
    d = df[[id_col, user_col, ts_col, amt_col, dev_col]].sort_values(
        [user_col, ts_col, id_col], kind="mergesort"
    )
    n = len(d)
    g = pd.factorize(d[user_col])[0].astype(np.int64)  # monotonic after sort
    ts = d[ts_col].to_numpy(np.int64)
    units = np.rint(d[amt_col].to_numpy(np.float64) * AMOUNT_SCALE).astype(np.int64)
    dev = pd.factorize(d[dev_col])[0]  # -1 = missing device

    # One sorted key across all users: user blocks never overlap.
    big = int(ts.max()) + W_24H + 1
    key = g * big + ts
    hi = np.searchsorted(key, key, side="left")  # end of window (exclusive): drops same-ts

    def lo(w):
        return np.searchsorted(key, key - w, side="left")  # start (inclusive)

    lo5, lo1h, lo24 = lo(W_5M), lo(W_1H), lo(W_24H)
    csum = np.concatenate([[0], np.cumsum(units)])

    tx_count_5m = hi - lo5
    tx_count_1h = hi - lo1h
    spend_1h = (csum[hi] - csum[lo1h]) / AMOUNT_SCALE

    prev = np.maximum(hi - 1, 0)
    has_prev = (hi > 0) & (g[prev] == g)
    seconds_since_last = np.where(has_prev, ts - ts[prev], DEFAULT_SECONDS_SINCE_LAST)

    # Running average over all prior events (arrival order).
    group_start = np.searchsorted(g, g, side="left")
    idx = np.arange(n)
    n_prior = idx - group_start
    prior_sum = csum[idx] - csum[group_start]
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(n_prior > 0, units * n_prior / prior_sum, DEFAULT_AMOUNT_RATIO)

    # Distinct non-missing devices in [ts - 24h, ts): two-pointer sliding window.
    # hi and lo24 are both non-decreasing, so one global pass works.
    dev_l, hi_l, lo_l = dev.tolist(), hi.tolist(), lo24.tolist()
    counts = [0] * (max(dev_l, default=-1) + 1)
    distinct, L, H = 0, 0, 0
    devices_24h = [0] * n
    for i in range(n):
        while H < hi_l[i]:
            dv = dev_l[H]
            if dv >= 0:
                if counts[dv] == 0:
                    distinct += 1
                counts[dv] += 1
            H += 1
        while L < lo_l[i]:
            dv = dev_l[L]
            if dv >= 0:
                counts[dv] -= 1
                if counts[dv] == 0:
                    distinct -= 1
            L += 1
        devices_24h[i] = distinct

    out = pd.DataFrame(
        {
            "tx_count_5m": tx_count_5m,
            "tx_count_1h": tx_count_1h,
            "spend_1h": spend_1h,
            "distinct_devices_24h": devices_24h,
            "seconds_since_last_tx": seconds_since_last,
            "amount_vs_user_avg": ratio,
        },
        index=d.index,
    )
    return out.loc[df.index]


# ---------------------------------------------------------------------------
# Payload-derived features: everything here must be computable from ONE API request.
# (Stage 1 feature set. dist1 and R_emaildomain were restored after a validation
# ablation showed +0.036 PR-AUC. They map to the optional API fields
# billing_shipping_distance and recipient_email_domain.)
# ---------------------------------------------------------------------------
PAYLOAD_FEATURES_V1 = [
    "TransactionAmt", "ProductCD", "card4", "card6", "P_emaildomain", "R_emaildomain",
    "addr1", "dist1", "DeviceType", "hour", "dow", "amount_cents", "is_night",
]
CATEGORICAL_FEATURES = ["ProductCD", "card4", "card6", "P_emaildomain", "R_emaildomain", "DeviceType"]


def payload_arrays(timestamp, amount) -> dict:
    """hour, dow, amount_cents, is_night from the event time (whole seconds) and the amount.

    The one definition used by training (add_payload_features) and by the API.
    """
    timestamp = np.asarray(timestamp)
    hour = (timestamp // 3600) % 24
    return {
        "hour": hour,
        "dow": (timestamp // 86400) % 7,
        "amount_cents": np.round(np.asarray(amount, dtype=np.float64) % 1, 2),  # 0.00 for whole amounts
        "is_night": (hour < 6).astype("int8"),
    }


def add_payload_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add hour, dow, amount_cents, is_night in place and return df."""
    for name, values in payload_arrays(df["TransactionDT"].to_numpy(), df["TransactionAmt"].to_numpy()).items():
        df[name] = values
    return df


FEATURES_ALL = PAYLOAD_FEATURES_V1 + VELOCITY_FEATURES


def build_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    """THE offline entry point: payload features + velocity features, on a copy of df.

    Training, diagnostics and the Stage 5 parity test all call this one function.
    Needs the columns: TransactionID, user_id, TransactionDT, TransactionAmt, device_id
    (plus the raw payload columns the model reads).
    """
    out = add_payload_features(df.copy())
    return out.join(compute_velocity_features(out))

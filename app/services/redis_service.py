"""Online velocity features (the Redis side of ml/feature_pipeline.py)."""
from pathlib import Path

from redis import Redis

from ml.feature_pipeline import AMOUNT_SCALE, DEFAULT_AMOUNT_RATIO, DEFAULT_SECONDS_SINCE_LAST, to_units

# Key layout version: "t2" because the first layout (with a per-payment data hash) is not compatible.
PREFIX = "t2"
LOCK_TTL = 30
# The average uses the user's whole history, so keys must outlive the 24h window.
HISTORY_TTL = 200 * 86400


class VelocityStore:
    def __init__(self, client: Redis):
        """client must be created with decode_responses=True."""
        script = Path(__file__).with_name("lua") / "velocity.lua"
        self._script = client.register_script(script.read_text(encoding="utf-8"))

    def record_and_read(
        self, *, merchant_id: str, user_ref: str, tx_id: str, ts: int,
        amount: float, device_ref: str | None, lock_key: str,
    ) -> dict | None:
        """Return the velocity features, or None if this transaction is a duplicate.

        ts is the event time in whole seconds. Call in event order.
        """
        base = f"{PREFIX}:{merchant_id}:u:{user_ref}"
        reply = self._script(
            keys=[f"{base}:txs", f"{base}:cum", f"{base}:agg", f"{base}:devl", f"{base}:devp", lock_key],
            args=[int(ts), tx_id, to_units(amount), device_ref or "", LOCK_TTL, HISTORY_TTL],
        )
        if reply[0] == "DUP":
            return None
        _, c5, c1h, spend, devices, last_ts, total, n = reply
        return {
            "tx_count_5m": c5,
            "tx_count_1h": c1h,
            "spend_1h": int(spend) / AMOUNT_SCALE,
            "distinct_devices_24h": devices,
            "seconds_since_last_tx": int(ts) - int(float(last_ts)) if last_ts else DEFAULT_SECONDS_SINCE_LAST,
            "amount_vs_user_avg": to_units(amount) * int(n) / int(total) if n else DEFAULT_AMOUNT_RATIO,
        }


def seed_history(client: Redis, merchant_id: str, history, pepper: str, start_ts: int) -> int:
    """Load earlier transactions straight into Redis, as if they had been replayed.

    Lets a replay start from the middle of the dataset with realistic customer history.
    `history`: rows before the replay, with TransactionID, TransactionDT, TransactionAmt,
    user_id, device_id. Keeps what the Lua script would keep: the last 25 hours before
    `start_ts` plus the latest earlier event, and the running totals for everything older.
    Returns the number of customers loaded.
    """
    import numpy as np
    import pandas as pd

    from app.core.security import pseudonymize

    history = history.sort_values(["TransactionDT", "TransactionID"], kind="stable")
    refs: dict[str, str] = {}

    def device_ref(raw):
        return refs.setdefault(raw, pseudonymize(raw, pepper))

    pipe, loaded = client.pipeline(transaction=False), 0
    cutoff = start_ts - 90_000
    for user_id, rows in history.groupby("user_id", sort=False):
        units = np.rint(rows["TransactionAmt"].to_numpy(dtype=float) * AMOUNT_SCALE).astype(np.int64)
        ts = rows["TransactionDT"].to_numpy(dtype=np.int64)
        running = np.cumsum(units)
        earlier = ts[ts < cutoff]
        keep = ts >= (earlier.max() if len(earlier) else cutoff)
        ids = rows["TransactionID"].to_numpy()
        members = {str(i): int(t) for i, t in zip(ids[keep], ts[keep])}
        totals = {}  # timestamp -> total up to and including it (the last event of a timestamp wins)
        for t, total in zip(ts[keep], running[keep]):
            totals[str(int(t))] = int(total)
        base = int(running[~keep][-1]) if (~keep).any() else 0
        seen: dict[str, list[int]] = {}
        for t, raw in zip(ts, rows["device_id"].to_numpy()):
            if not (pd.isna(raw) or raw == ""):
                seen.setdefault(device_ref(str(raw)), []).append(int(t))
        last_seen, before_that = {}, {}
        for device, times in seen.items():
            if times[-1] >= cutoff:
                last_seen[device] = times[-1]
                earlier_times = [t for t in times if t < times[-1]]
                if earlier_times and earlier_times[-1] >= cutoff:
                    before_that[device] = earlier_times[-1]
        prefix = f"{PREFIX}:{merchant_id}:u:{pseudonymize(str(user_id), pepper)}"
        keys = {name: f"{prefix}:{name}" for name in ("txs", "cum", "agg", "devl", "devp")}
        pipe.delete(*keys.values())
        pipe.zadd(keys["txs"], members)
        pipe.hset(keys["cum"], mapping=totals)
        pipe.hset(keys["agg"], mapping={"sum": int(units.sum()), "n": len(units), "base": base})
        if last_seen:
            pipe.zadd(keys["devl"], last_seen)
        if before_that:
            pipe.zadd(keys["devp"], before_that)
        for key in keys.values():
            pipe.expire(key, HISTORY_TTL)
        loaded += 1
        if loaded % 500 == 0:
            pipe.execute()
    pipe.execute()
    return loaded

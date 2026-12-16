"""Online velocity features (the Redis side of ml/feature_pipeline.py)."""
from pathlib import Path

from redis import Redis

from ml.feature_pipeline import (AMOUNT_SCALE, DEFAULT_AMOUNT_RATIO, DEFAULT_SECONDS_SINCE_LAST,
                                 to_units)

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
        base = f"t:{merchant_id}:u:{user_ref}"
        reply = self._script(
            keys=[f"{base}:txs", f"{base}:data", f"{base}:agg", lock_key],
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
    `start_ts` plus the latest earlier event, and the all-time totals for the average.
    Returns the number of customers loaded.
    """
    import numpy as np
    import pandas as pd

    from app.core.security import pseudonymize

    pipe, loaded = client.pipeline(transaction=False), 0
    cutoff = start_ts - 90_000
    for user_id, rows in history.groupby("user_id", sort=False):
        units = np.rint(rows["TransactionAmt"].to_numpy(dtype=float) * AMOUNT_SCALE).astype(np.int64)
        ts = rows["TransactionDT"].to_numpy(dtype=np.int64)
        earlier = ts[ts < cutoff]
        keep = ts >= (earlier.max() if len(earlier) else cutoff)
        base = f"t:{merchant_id}:u:{pseudonymize(str(user_id), pepper)}"
        members, data = {}, {}
        for tx_id, t, u, device in zip(rows["TransactionID"].to_numpy()[keep], ts[keep], units[keep],
                                       rows["device_id"].to_numpy()[keep]):
            device_ref = "" if pd.isna(device) or device == "" else pseudonymize(str(device), pepper)
            members[str(tx_id)] = int(t)
            data[str(tx_id)] = f"{int(u)}|{device_ref}"
        pipe.delete(f"{base}:txs", f"{base}:data", f"{base}:agg")
        pipe.zadd(f"{base}:txs", members)
        pipe.hset(f"{base}:data", mapping=data)
        pipe.hset(f"{base}:agg", mapping={"sum": int(units.sum()), "n": len(units)})
        for suffix in ("txs", "data", "agg"):
            pipe.expire(f"{base}:{suffix}", HISTORY_TTL)
        loaded += 1
        if loaded % 500 == 0:
            pipe.execute()
    pipe.execute()
    return loaded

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

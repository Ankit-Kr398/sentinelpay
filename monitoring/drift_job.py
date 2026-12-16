"""Compares recent live traffic with the reference period and exposes PSI as Prometheus gauges.

Run: python -m monitoring.drift_job   (metrics on port 9100)
Reference file: made by  python -m ml.make_reference
"""
import json
import logging
import os
import time
from datetime import timedelta
from pathlib import Path

import numpy as np
from prometheus_client import Gauge, start_http_server
from sqlalchemy import func, select

from monitoring.psi import psi

log = logging.getLogger("drift-job")
# Features whose live values do not depend on how much history was replayed.
MONITORED = ["TransactionAmt", "tx_count_5m", "tx_count_1h", "spend_1h", "distinct_devices_24h",
             "amount_vs_user_avg", "seconds_since_last_tx"]

PSI_GAUGE = Gauge("drift_psi", "Population Stability Index against the reference period", ["feature"])
SAMPLES = Gauge("drift_sample_size", "Recent decisions used in the last comparison")
LAST_RUN = Gauge("drift_last_run_timestamp_seconds", "When the last comparison finished")


def compute_once(session_factory, reference: dict, window_minutes: float = 5, min_samples: int = 200,
                 limit: int = 5000, merchant_id: str | None = None) -> dict:
    """PSI per feature and for the score over the latest decisions. Empty if too few decisions.

    Looks at all merchants together, or at one if merchant_id is given."""
    from app.db.models import Transaction  # imported late: keeps this module's tests light

    query = (select(Transaction.fraud_score, Transaction.feature_vector)
             .where(Transaction.created_at > func.now() - timedelta(minutes=window_minutes),
                    Transaction.degraded.is_(False))  # safe-default scores would look like drift
             .order_by(Transaction.created_at.desc()).limit(limit))
    if merchant_id:
        query = query.where(Transaction.merchant_id == merchant_id)
    with session_factory() as db:
        rows = db.execute(query).all()
    result = {"n": len(rows), "psi": {}}
    if len(rows) < min_samples:
        return result
    result["psi"]["score"] = psi(reference["score"], [r.fraud_score for r in rows])
    for name in MONITORED:
        values = [np.nan if r.feature_vector.get(name) is None else r.feature_vector[name] for r in rows]
        result["psi"][name] = psi(reference["features"][name], values)
    return result


def publish(result: dict) -> None:
    SAMPLES.set(result["n"])
    for name in ["score", *MONITORED]:
        # NaN (not the last value) when there is too little data, so an old alert can clear.
        PSI_GAUGE.labels(name).set(result["psi"].get(name, float("nan")))
    LAST_RUN.set(time.time())


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    from app.db.session import SessionLocal

    path = Path(os.getenv("REFERENCE_PATH", "artifacts/v1/reference.json"))
    interval = float(os.getenv("DRIFT_INTERVAL_SECONDS", "15"))
    window = float(os.getenv("DRIFT_WINDOW_MINUTES", "5"))
    minimum = int(os.getenv("DRIFT_MIN_SAMPLES", "200"))
    merchant = os.getenv("DRIFT_MERCHANT_ID") or None  # empty: all merchants
    start_http_server(int(os.getenv("DRIFT_PORT", "9100")))
    log.info("Drift job started (window %s min, at least %d decisions)", window, minimum)
    while True:
        try:
            if not path.exists():
                log.warning("%s not found; make it with: python -m ml.make_reference", path)
            else:
                reference = json.loads(path.read_text())
                result = compute_once(SessionLocal, reference, window, minimum, merchant_id=merchant)
                publish(result)
                log.info("n=%d psi=%s", result["n"], {k: round(v, 3) for k, v in result["psi"].items()})
        except Exception:
            log.exception("Comparison failed; will retry")
        time.sleep(interval)


if __name__ == "__main__":
    main()

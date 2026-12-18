"""Time the model step on this machine, with the real model.  python -m scripts.profile_scoring

Compares the old pandas path with the current one, and shows how much of the time is the
TreeSHAP reasons. Single-threaded, one request at a time: a micro-benchmark, not a load test.
"""
import argparse
import time

import numpy as np

from app.schemas.transaction import ScoreRequest
from app.services.ml_service import SAFE_VELOCITY, ModelService


def timed(fn, n):
    for _ in range(50):
        fn()
    ms = []
    for _ in range(n):
        started = time.perf_counter()
        fn()
        ms.append((time.perf_counter() - started) * 1000)
    return f"p50 {np.percentile(ms, 50):6.2f} ms   p95 {np.percentile(ms, 95):6.2f} ms"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="artifacts/v1")
    ap.add_argument("--n", type=int, default=500)
    args = ap.parse_args()
    model = ModelService(args.model_dir)
    req = ScoreRequest(transaction_id="1", timestamp=13_000_000, user_id="u", amount=50.0, product_code="W",
                       card_network="visa", card_type="debit", email_domain="gmail.com", device_type="desktop",
                       billing_zip=315)
    numbers, _ = model.row(req, SAFE_VELOCITY)
    row = np.asarray([numbers])
    booster = model.explainer.booster
    print(f"{booster.num_trees()} trees\n")
    print("score(), pandas path (before)     ", timed(lambda: model.score_with_pandas(req, SAFE_VELOCITY), args.n))
    print("score(), current path (+ reasons)  ", timed(lambda: model.score(req, SAFE_VELOCITY), args.n))
    print("score alone, no reasons            ", timed(lambda: model.predict(req, SAFE_VELOCITY), args.n))
    print("  of which: reasons (TreeSHAP)    ", timed(lambda: booster.predict(row, pred_contrib=True, num_threads=1), args.n))
    print("  for comparison: score only      ", timed(lambda: booster.predict(row, num_threads=1), args.n))


if __name__ == "__main__":
    main()

"""Replay held-out IEEE-CIS transactions through the API, optionally with injected drift.

Normal:  python -m scripts.generate_traffic --api-key sk_live_... --merchant-id <id> --start 0   --count 600
Drift:   python -m scripts.generate_traffic --api-key sk_live_... --merchant-id <id> --start 600 --count 600 --mode drift

Rows come from the test period (day 150 onward), in event order. Before sending, each
customer's earlier history is loaded into Redis, so features look like they would in a
running system. Use a fresh merchant (python -m scripts.seed_demo) for each demo.
This is a replay of real transactions, not live traffic.
"""
import argparse
import http.client
import json
import os
import random
import time
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import pandas as pd

TEST_START = 150 * 86400
FIELDS = {"product_code": "ProductCD", "card_network": "card4", "card_type": "card6",
          "email_domain": "P_emaildomain", "recipient_email_domain": "R_emaildomain",
          "billing_zip": "addr1", "billing_shipping_distance": "dist1",
          "device_id": "device_id", "device_type": "DeviceType"}
BURST_GAPS = (5, 12, 20, 30)  # seconds after the original transaction


def to_payload(row: dict, tx_id: str, ts: int, amount: float, device: str | None) -> dict:
    body = {"transaction_id": tx_id, "timestamp": int(ts), "user_id": str(row["user_id"]),
            "amount": round(float(amount), 3)}
    for name, col in FIELDS.items():
        value = row[col]
        if pd.notna(value):
            body[name] = float(value) if isinstance(value, (float, np.floating)) else str(value)
    if device is None:
        body.pop("device_id", None)
    else:
        body["device_id"] = device
    return body


def build_payloads(rows: pd.DataFrame, mode: str, rng: random.Random, amount_factor=3.0,
                   new_device_share=0.7, burst_share=0.15) -> list[dict]:
    """Normal: the rows as they are. Drift: bigger amounts, new devices and short bursts."""
    out = []
    for position, row in enumerate(rows.to_dict("records")):
        tx_id = str(row["TransactionID"])
        device = row["device_id"] if pd.notna(row["device_id"]) else None
        if mode == "normal":
            out.append((row["TransactionDT"], position, 0, to_payload(row, tx_id, row["TransactionDT"], row["TransactionAmt"], device)))
            continue
        if rng.random() < new_device_share:
            device = f"drift-{rng.getrandbits(48):012x}"
        amount = row["TransactionAmt"] * amount_factor
        out.append((row["TransactionDT"], position, 0, to_payload(row, tx_id, row["TransactionDT"], amount, device)))
        if rng.random() < burst_share:
            for k, gap in enumerate(BURST_GAPS, start=1):
                ts = row["TransactionDT"] + gap
                out.append((ts, position, k, to_payload(row, f"{tx_id}-b{k}", ts, amount * rng.uniform(0.8, 1.2),
                                                        f"drift-{rng.getrandbits(48):012x}")))
    out.sort(key=lambda item: item[:3])  # event order, as the velocity features require
    return [item[3] for item in out]


class Client:
    def __init__(self, url: str, api_key: str):
        parts = urlparse(url)
        self.conn = http.client.HTTPConnection(parts.hostname, parts.port or 80, timeout=10)
        self.headers = {"X-API-Key": api_key, "Content-Type": "application/json"}

    def post(self, body: dict, retries: int = 5):
        for _ in range(retries):
            self.conn.request("POST", "/api/v1/score", json.dumps(body), self.headers)
            response = self.conn.getresponse()
            data = response.read()
            if response.status != 429:
                return response.status, (json.loads(data) if data else {})
            time.sleep(float(response.getheader("Retry-After", "1")))
        return 429, {}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--api-key", required=True)
    ap.add_argument("--merchant-id", help="needed to load customer history into Redis")
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--data-dir", default="data/raw")
    ap.add_argument("--mode", choices=["normal", "drift"], default="normal")
    ap.add_argument("--start", type=int, default=0, help="first held-out row to replay")
    ap.add_argument("--count", type=int, default=600)
    ap.add_argument("--rps", type=float, default=20)
    ap.add_argument("--amount-factor", type=float, default=3.0, help="drift mode: multiply amounts")
    ap.add_argument("--no-seed", action="store_true", help="skip loading customer history")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from dotenv import load_dotenv
    from redis import Redis

    from app.core.config import redis_url
    from app.services.redis_service import seed_history
    from ml.data_gate import load

    load_dotenv()
    print("Loading the dataset (about a minute)...", flush=True)
    df = load(Path(args.data_dir))
    df = df.sort_values(["TransactionDT", "TransactionID"]).reset_index(drop=True)
    first_test = int((df["TransactionDT"] >= TEST_START).idxmax())
    begin = first_test + args.start
    rows = df.iloc[begin:begin + args.count]
    if rows.empty:
        raise SystemExit("No rows in that range.")

    if not args.no_seed:
        if not args.merchant_id:
            raise SystemExit("Give --merchant-id (printed by scripts.seed_demo), or pass --no-seed.")
        pepper = os.environ["HMAC_PEPPER"]
        history = df.iloc[:begin]
        history = history[history["user_id"].isin(rows["user_id"].unique())]
        loaded = seed_history(Redis.from_url(redis_url(), decode_responses=True), args.merchant_id,
                              history, pepper, int(rows["TransactionDT"].iloc[0]))
        print(f"Loaded earlier history for {loaded} customers into Redis")

    payloads = build_payloads(rows, args.mode, random.Random(args.seed), args.amount_factor)
    print(f"Sending {len(payloads)} transactions ({args.mode} mode) at about {args.rps:g} per second")
    client, decisions, statuses, server_ms = Client(args.url, args.api_key), {}, {}, []
    started = time.perf_counter()
    for i, body in enumerate(payloads):
        wait = started + i / args.rps - time.perf_counter()
        if wait > 0:
            time.sleep(wait)
        status, data = client.post(body)
        statuses[status] = statuses.get(status, 0) + 1
        if status == 401:
            raise SystemExit("401: the API key was rejected.")
        if status == 200:
            decisions[data["decision"]] = decisions.get(data["decision"], 0) + 1
            server_ms.append(data["processing_ms"])
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(payloads)} sent", flush=True)
    print(f"Done. HTTP statuses: {statuses}. Decisions: {decisions}")
    if server_ms:
        print(f"Server processing time (single sequential client, not a benchmark): "
              f"median {np.median(server_ms):.1f} ms, p95 {np.percentile(server_ms, 95):.1f} ms")


if __name__ == "__main__":
    main()

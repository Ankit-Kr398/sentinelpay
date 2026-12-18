"""Run the load test at several levels and print a results table.

  python -m loadtest.run --api-key sk_live_... --workers 2 --users 25 50 100

Each simulated client sends one request per second, so N users means about N requests/s.
Use a merchant with a high rate limit:  python -m scripts.seed_demo --rate-limit 100000
"""
import argparse
import csv
import json
import os
import platform
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

RESULTS = Path("loadtest/results")


def preflight(args) -> None:
    """Send one real request first, so a wrong key or a stopped API fails in a second, not after 90."""
    body = {"transaction_id": f"preflight-{time.time_ns()}", "timestamp": int(time.time()), "user_id": "preflight",
            "amount": 10.0}
    request = urllib.request.Request(args.url + "/api/v1/score", json.dumps(body).encode(),
                                     {"X-API-Key": args.api_key, "Content-Type": "application/json"})
    try:
        answer = json.load(urllib.request.urlopen(request, timeout=10))
    except urllib.error.HTTPError as error:
        hint = (" The key is a placeholder: use the real key printed by `python -m scripts.seed_demo`."
                if error.code == 401 else "")
        raise SystemExit(f"The API answered HTTP {error.code} to a test request.{hint}")
    except OSError as error:
        raise SystemExit(f"Cannot reach the API at {args.url} ({error}). Is `docker compose up -d --wait` running?")
    if answer.get("degraded"):
        raise SystemExit("The API is answering in degraded mode (Redis problem). Fix that before measuring.")
    print(f"Test request OK (decision {answer['decision']}, {answer['processing_ms']} ms inside the app)\n", flush=True)


def histogram_means(url: str) -> tuple[float, int, float, int] | None:
    """(model seconds, count, request seconds, count) added up over all API workers so far."""
    try:
        page = urllib.request.urlopen(url + "/metrics", timeout=10).read().decode()
    except OSError:
        return None
    value = {line.split()[0]: float(line.split()[1]) for line in page.splitlines()
             if line.startswith(("fraud_inference_duration_seconds_", "fraud_request_processing_seconds_"))}
    try:
        return (value["fraud_inference_duration_seconds_sum"], int(value["fraud_inference_duration_seconds_count"]),
                value["fraud_request_processing_seconds_sum"], int(value["fraud_request_processing_seconds_count"]))
    except KeyError:
        return None


def run_level(users: int, args) -> dict:
    samples = RESULTS / f"users{users}_processing_ms.csv"
    env = {**os.environ, "SENTINELPAY_API_KEY": args.api_key, "LOAD_SAMPLES_FILE": str(samples)}
    before = histogram_means(args.url)
    done = subprocess.run(
        [sys.executable, "-m", "locust", "-f", "loadtest/locustfile.py", "--headless", "--host", args.url,
         "-u", str(users), "-r", str(max(1, users // 5)), "-t", f"{args.duration}s", "--reset-stats",
         "--csv", str(RESULTS / f"users{users}"), "--only-summary"], env=env)
    if done.returncode not in (0, 1):  # Locust exits with 1 when some requests failed; that is reported below
        raise SystemExit(f"Locust stopped with an error (exit code {done.returncode}).")
    after = histogram_means(args.url)
    means = "n/a"
    if before and after and after[1] > before[1]:
        model_ms = (after[0] - before[0]) / (after[1] - before[1]) * 1000
        request_ms = (after[2] - before[2]) / (after[3] - before[3]) * 1000
        means = f"{model_ms:.1f} / {request_ms:.1f}"
    with open(RESULTS / f"users{users}_stats.csv") as f:
        client = next(row for row in csv.DictReader(f) if row["Name"] == "POST /api/v1/score")
    with open(samples) as f:
        server = np.array([float(r["processing_ms"]) for r in csv.DictReader(f) if float(r["seconds"]) >= args.warmup])
    if len(server) == 0:
        raise SystemExit(f"No successful requests at {users} users: see {RESULTS}/users{users}_failures.csv")
    try:
        lag = urllib.request.urlopen(args.url + "/metrics").read().decode()
        backlog = next(line.split()[1] for line in lag.splitlines() if line.startswith("audit_stream_lag "))
    except Exception:
        backlog = "n/a"
    return {"users": users, "requests": int(client["Request Count"]), "failures": int(client["Failure Count"]),
            "rps": float(client["Requests/s"]), "client_p50": float(client["50%"]), "client_p95": float(client["95%"]),
            "client_p99": float(client["99%"]), "server_n": len(server),
            "server_p50": float(np.percentile(server, 50)), "server_p95": float(np.percentile(server, 95)),
            "server_p99": float(np.percentile(server, 99)), "audit_backlog": backlog, "means": means}


def table(rows: list[dict], args) -> str:
    out = [f"Hardware: {platform.processor() or platform.machine()}, {os.cpu_count()} logical cores, {platform.platform()}",
           f"API workers: {args.workers}. Each level ran {args.duration} s (first {args.warmup} s ignored for the in-app column).",
           "Locust, Redis, Postgres and the API all ran on this one machine.", "",
           "| Offered load | Achieved req/s | Failures | In-app p50 / p95 / p99 (ms) | Client p50 / p95 / p99 (ms) | Mean: model step / whole request (ms) | Audit backlog after |",
           "|---|---|---|---|---|---|---|"]
    for r in rows:
        out.append(f"| {r['users']} req/s | {r['rps']:.1f} | {r['failures']} of {r['requests']} | "
                   f"{r['server_p50']:.1f} / {r['server_p95']:.1f} / {r['server_p99']:.1f} | "
                   f"{r['client_p50']:.0f} / {r['client_p95']:.0f} / {r['client_p99']:.0f} | {r['means']} | {r['audit_backlog']} |")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--api-key", required=True)
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--users", type=int, nargs="+", default=[25, 50, 100])
    ap.add_argument("--duration", type=int, default=90)
    ap.add_argument("--warmup", type=int, default=15)
    ap.add_argument("--workers", default="?", help="how many API workers you started (for the report)")
    ap.add_argument("--label", default="", help="also save the table as summary-<label>.md, so runs are not overwritten")
    args = ap.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    preflight(args)
    rows = [run_level(users, args) for users in args.users]
    report = table(rows, args)
    (RESULTS / "summary.md").write_text(report + "\n", encoding="utf-8")
    if args.label:
        (RESULTS / f"summary-{args.label}.md").write_text(report + "\n", encoding="utf-8")
    print("\n" + report + "\n\nSaved to loadtest/results/summary.md")


if __name__ == "__main__":
    main()

# SentinelPay

Multi-tenant card-not-present (CNP) fraud scoring API, built on the IEEE-CIS dataset.
`POST /api/v1/score` returns a calibrated fraud score, a decision (APPROVE / CHALLENGE / BLOCK),
and the top-3 plain-English reasons.

> **Status: work in progress.** Stages 0-1 (data gate, model v1) are done; the API, Redis feature
> store, auth, audit pipeline and monitoring are being built next.

## What is real and what is simulated

| Element | Status |
|---|---|
| Transactions | Real: IEEE-CIS (Vesta), about 590K rows, about 3.5% fraud |
| Live stream | Simulated: held-out rows replayed in event order |
| Tenants (merchants) | Simulated: rows split into tenants by hashed card groups |
| user_id | Proxy built from card1 + addr1 + (transaction day - D1) |
| Production use | None. Portfolio system with a documented hardening path |

Latency and throughput numbers will appear here only after they are measured with a load test.

## Model v1 (measured results)

Time-based split on `TransactionDT`: days 0-119 train, 120-149 validation, 150+ test.
19 interpretable features that a merchant can send in one request (no masked V-columns),
6 of them Redis-style velocity features. Unweighted LightGBM; Platt calibration.

| Metric | Validation | Test (final month) |
|---|---|---|
| PR-AUC | 0.273 | 0.199 |
| Recall at 1% FPR | about 0.20 | 0.144 |

- Velocity features add about +0.012 PR-AUC over payload-only (3 seeds: 0.250 -> 0.262, std below 0.002).
- Class weighting hurt (PR-AUC 0.189 / 0.134 vs 0.262 unweighted), so the model is trained unweighted.
- Performance drops roughly 30% (relative to the base rate) in the final month: time drift.
  This is why the project includes drift monitoring and a retraining loop.
- Results are from a single dataset and a single split; v2 is planned.

## Repo layout (planned)

`ml/` training and feature code, `app/` API, `worker/` audit worker, `tests/`, `monitoring/`, `loadtest/`.
Run order for the current stages:

```
python -m pytest tests/unit
python -m ml.data_gate --data-dir data/raw
python -m ml.train --data-dir data/raw --out-dir artifacts/v1
```

## Local database (Stage 4)

```
# copy .env.example to .env and set a password
docker compose up -d --wait
python -m alembic upgrade head
python -m pytest
```

## Run the scoring API (Stage 6)

```
# add HMAC_PEPPER to .env (see .env.example) and put the v1 model files in artifacts/v1
docker compose up -d --wait
python -m uvicorn app.main:app
# open http://127.0.0.1:8000/docs
```

No authentication yet (Stage 7): run it locally only.

## Security and tenancy (Stage 7)

- **API keys** (machines): `sk_live_...`, shown once, stored as SHA-256. Cached in Redis for 5 min; revoking deletes the cache entry, so it takes effect immediately.
- **JWT** (people): 60-minute access token with `sub`, `merchant_id`, `role`. Passwords use Argon2. Roles: `platform_admin`, `merchant_admin`, `analyst`.
- **Rate limit** per key: fixed one-second window in Redis, HTTP 429 with `Retry-After`.
- **Tenancy:** every query filters by the merchant in the token; Redis keys are namespaced by merchant (history) or key hash (idempotency, rate limit).

Known limits: no refresh tokens, no login throttling, a fixed rate window allows a short burst at a window edge, and tokens stay valid until they expire even if a user is changed.

First-time setup:
```
python -m scripts.create_platform_admin you@example.com
python -m scripts.seed_demo        # demo shop, users and an API key
```

## Audit pipeline (Stage 8)

After a decision is built, the API does one pipelined Redis call: store the idempotent response and `XADD` an audit record to `audit:stream`. The `audit-worker` container reads the stream through a consumer group, inserts batches into PostgreSQL with `ON CONFLICT DO NOTHING`, and only then acknowledges and removes them.

- Worker crash: unacknowledged records are claimed again after 30 s.
- Postgres down: records wait in the stream.
- Malformed record: moved to `audit:stream:dead`; the rest continue.
- Redis down: the API writes the record to Postgres directly.
- Not stored: raw `user_id`, `device_id`, `ip_address` (only HMACs).

Run the worker: `docker compose up -d --build --wait`, or locally `python -m worker.audit_worker`.
Replayed IEEE-CIS data has dataset-relative timestamps, so `event_ts` shows dates in 1970.

## Monitoring and drift (Stage 9)

`docker compose up -d --build --wait` starts the API (Gunicorn, several workers), the audit worker, the drift job, Prometheus (http://127.0.0.1:9090) and Grafana (http://127.0.0.1:3000, user `admin`).

- **Metrics** at `/metrics` (multiprocess mode, so all workers add up): request and model-only latency histograms, decisions by merchant, score histogram, `redis_fallback_total`, `rate_limited_total`, `idempotent_replays_total`, `audit_stream_lag`.
- **Drift:** `python -m ml.make_reference` saves reference distributions (validation days 120-149). `monitoring/drift_job.py` compares the last 5 minutes of decisions with them using PSI and exposes `drift_psi{feature}`. A Prometheus alert fires above 0.2.
- **Demo:** `scripts/generate_traffic.py` replays held-out rows (`--mode normal`), then the same stream with larger amounts, new devices and bursts (`--mode drift`).
- `/metrics` has no authentication: keep it on a private network.

## Performance and tests (Stage 10)

![CI](https://github.com/Ankit-Kr398/sentinelpay/actions/workflows/ci.yml/badge.svg)

GitHub Actions runs `ruff`, the tests (against real Redis and Postgres containers) with coverage, and builds both Docker images. Coverage leaves out the offline scripts that are run by hand (training, data checks, reports).

How the numbers are measured (run these yourself; only measured numbers belong in a results table):

```
python -m scripts.profile_scoring                 # model step only, real model
python -m scripts.seed_demo --rate-limit 100000   # a shop for the load test
python -m loadtest.run --api-key sk_live_... --workers 2 --users 25 50 100
python -m scripts.benchmark_redis_vs_pg           # Redis vs PostgreSQL, idle and under write load
```

- **Load test:** Locust, one request per second per simulated client. It reports the time inside the app (the project's one latency metric, taken from `processing_ms` in each response) and the time the client waited. Written to `loadtest/results/summary.md`.
- **Benchmark:** the same velocity features for one payment from Redis (Lua script) and from an indexed PostgreSQL table, on typical and busy customers, idle and while other processes write. Written to `benchmarks/redis_vs_postgres.json`.

## Redis feature store: why lookups stay fast (found by the load test)

The first version scanned a customer's last 24 hours of payments on every request, so one very active customer made every request slower, and Redis (which does one thing at a time) made that everyone's problem: a measured 0.2 ms for a new customer but 15 ms after 10,000 earlier payments. The feature store now keeps running totals instead:

- spend in a window = a cumulative total at the window's end minus the total at its start (two lookups, no scan);
- distinct devices = a sorted set of last-seen times plus one of the sighting before that (exact, including same-second events);
- counts use `ZCOUNT`.

Every lookup is O(log n). Parity tests assert exact equality with the offline code, including very busy customers, bursts after long gaps, and replays started from seeded history. After this change the same measurement stayed at about 0.1 to 0.2 ms from 10 to 30,000 earlier payments (single-core test machine).

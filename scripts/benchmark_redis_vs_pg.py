"""Redis vs PostgreSQL: the same velocity features for one payment, measured.

  python -m scripts.benchmark_redis_vs_pg

The operation timed is what the scoring API does for every payment: read the six velocity
features for a customer from their earlier history, then record the new payment.
  * Redis:       the project's Lua script (one round trip).
  * PostgreSQL:  one aggregate query on an indexed table, then an INSERT, then COMMIT.
Each is timed on its own (idle) and while other processes write to the same store flat out.
The results also depend on the machine and on Docker; read the notes the script prints.
"""
import argparse
import json
import multiprocessing as mp
import os
import platform
import random
import time
import uuid
from pathlib import Path

import numpy as np
import pandas as pd

TABLE = "bench_events"
MERCHANT = "bench"
DAYS = 30
READ_SQL = f"""
SELECT count(*) FILTER (WHERE ts >= %(t)s::bigint - 300),
       count(*) FILTER (WHERE ts >= %(t)s::bigint - 3600),
       coalesce(sum(amount_units) FILTER (WHERE ts >= %(t)s::bigint - 3600), 0),
       count(DISTINCT device) FILTER (WHERE ts >= %(t)s::bigint - 86400 AND device <> ''),
       max(ts), coalesce(sum(amount_units), 0), count(*)
FROM {TABLE} WHERE user_ref = %(u)s AND ts < %(t)s::bigint"""
INSERT_SQL = f"INSERT INTO {TABLE} (user_ref, tx_id, ts, amount_units, device) VALUES (%s, %s, %s, %s, %s)"


def pg_args() -> dict:
    from app.core.config import database_url
    url = database_url()
    return {"host": url.host, "port": url.port, "user": url.username, "password": url.password, "dbname": url.database}


def redis_args() -> dict:
    return {"host": os.getenv("REDIS_HOST", "127.0.0.1"), "port": int(os.getenv("REDIS_PORT", "6379")),
            "decode_responses": True}


def make_operations(kind: str):
    """Return op(user, now): the timed operation for one store."""
    if kind == "redis":
        from redis import Redis

        from app.services.redis_service import VelocityStore
        store = VelocityStore(Redis(**redis_args()))

        def op(user, now):
            tx = uuid.uuid4().hex
            store.record_and_read(merchant_id=MERCHANT, user_ref=user["ref"], tx_id=tx, ts=now, amount=25.0,
                                  device_ref=user["device"], lock_key=f"idem:{MERCHANT}:{tx}:lock")
        return op

    import psycopg
    conn = psycopg.connect(**pg_args())
    cur = conn.cursor()
    if kind == "pg_read_only":
        def op(user, now):
            cur.execute(READ_SQL, {"u": user["ref"], "t": now})
            cur.fetchone()
            conn.rollback()
        return op
    if kind == "pg_async_commit":
        cur.execute("SET synchronous_commit = off")
        conn.commit()

    def op(user, now):
        cur.execute(READ_SQL, {"u": user["ref"], "t": now})
        cur.fetchone()
        cur.execute(INSERT_SQL, (user["ref"], uuid.uuid4().hex, now, 25_000_000, user["device"]))
        conn.commit()
    return op


def writer_main(kind, users, stop, counter, seed, end_ts):
    """A background process that writes as fast as it can until told to stop."""
    op, rng = make_operations(kind), random.Random(seed)
    while not stop.is_set():
        op(rng.choice(users), end_ts + rng.randint(0, 3600))
        with counter.get_lock():
            counter.value += 1


def timed(op, users, end_ts, n, seed):
    rng = random.Random(seed)
    for _ in range(min(300, n)):  # warm-up: connections, caches
        op(rng.choice(users), end_ts + rng.randint(0, 3600))
    ms = []
    for _ in range(n):
        user, now = rng.choice(users), end_ts + rng.randint(0, 3600)
        started = time.perf_counter_ns()
        op(user, now)
        ms.append((time.perf_counter_ns() - started) / 1e6)
    return {"p50": float(np.percentile(ms, 50)), "p95": float(np.percentile(ms, 95)),
            "p99": float(np.percentile(ms, 99)), "mean": float(np.mean(ms))}


def build_data(args, pepper):
    from app.core.security import pseudonymize
    rng = np.random.default_rng(args.seed)
    end = DAYS * 86400
    names = [f"typical-{i}" for i in range(args.typical_users)] + [f"heavy-{i}" for i in range(args.heavy_users)]
    counts = np.r_[rng.geometric(0.1, args.typical_users), np.full(args.heavy_users, args.heavy_events)]
    user = np.repeat(np.arange(len(names)), counts)
    n = len(user)
    df = pd.DataFrame({"TransactionID": np.arange(n), "TransactionDT": rng.integers(0, end, n),
                       "TransactionAmt": rng.lognormal(3.5, 1, n).round(2), "user_id": np.array(names)[user]})
    df["device_id"] = df["user_id"] + "-dev" + rng.integers(0, 3, n).astype(str)
    df = df.sort_values(["TransactionDT", "TransactionID"]).reset_index(drop=True)
    people = {name: {"ref": pseudonymize(name, pepper), "device": pseudonymize(f"{name}-dev0", pepper)} for name in names}
    return df, people, end


def load_postgres(df, people, end):
    import psycopg
    with psycopg.connect(**pg_args()) as conn:
        conn.execute(f"DROP TABLE IF EXISTS {TABLE}")
        conn.execute(f"CREATE TABLE {TABLE} (user_ref text, tx_id text, ts bigint, amount_units bigint, device text)")
        with conn.cursor().copy(f"COPY {TABLE} (user_ref, tx_id, ts, amount_units, device) FROM STDIN") as copy:
            for row in df.itertuples():
                copy.write_row((people[row.user_id]["ref"], str(row.TransactionID), int(row.TransactionDT),
                                int(round(row.TransactionAmt * 1_000_000)), row.device_id))
        conn.execute(f"CREATE INDEX {TABLE}_user_ts ON {TABLE} (user_ref, ts)")
        conn.execute(f"ANALYZE {TABLE}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--typical-users", type=int, default=10_000)
    ap.add_argument("--heavy-users", type=int, default=20)
    ap.add_argument("--heavy-events", type=int, default=3000, help="payments per heavy customer over 30 days")
    ap.add_argument("--ops", type=int, default=2000, help="timed operations per measurement")
    ap.add_argument("--writers", type=int, default=4, help="background writer processes in the loaded runs")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--output", default="benchmarks/redis_vs_postgres.json")
    args = ap.parse_args()

    import psycopg
    from dotenv import load_dotenv
    from redis import Redis

    from app.services.redis_service import seed_history
    load_dotenv()
    pepper = "benchmark-pepper"
    print("Building data...", flush=True)
    df, people, end = build_data(args, pepper)
    print(f"{len(df):,} payments for {len(people):,} customers over {DAYS} days; loading into both stores...", flush=True)
    redis = Redis(**redis_args())
    for key in redis.scan_iter(f"t2:{MERCHANT}:*", count=5000):
        redis.delete(key)
    seed_history(redis, MERCHANT, df, pepper, end)
    load_postgres(df, people, end)

    groups = {"typical customer (about 10 payments of history)": [p for n, p in people.items() if n.startswith("typical")],
              f"busy customer ({args.heavy_events:,} payments of history)": [p for n, p in people.items() if n.startswith("heavy")]}
    variants = [("redis", "Redis: Lua script (read + record)"),
                ("pg_read_only", "PostgreSQL: query only (no write)"),
                ("pg_sync_commit", "PostgreSQL: query + insert + commit"),
                ("pg_async_commit", "PostgreSQL: same, asynchronous commit")]
    ctx = mp.get_context("spawn")
    results = []
    for group, users in groups.items():
        for kind, label in variants:
            op = make_operations(kind)
            idle = timed(op, users, end, args.ops, args.seed)
            writer_kind = "pg_sync_commit" if kind == "pg_read_only" else kind
            stop, counter = ctx.Event(), ctx.Value("q", 0)
            procs = [ctx.Process(target=writer_main, args=(writer_kind, users, stop, counter, 1000 + i, end))
                     for i in range(args.writers)]
            [p.start() for p in procs]
            time.sleep(1.5)
            counter.value, started = 0, time.perf_counter()
            loaded = timed(op, users, end, args.ops, args.seed + 1)
            writes_per_s = counter.value / (time.perf_counter() - started)
            stop.set()
            [p.join() for p in procs]
            results.append({"group": group, "operation": label, "idle": idle, "loaded": loaded,
                            "background_writes_per_s": round(writes_per_s)})
            print(f"{group[:22]:22s} {label:42s} idle p50/p95/p99 {idle['p50']:.2f}/{idle['p95']:.2f}/{idle['p99']:.2f} ms"
                  f"  | loaded {loaded['p50']:.2f}/{loaded['p95']:.2f}/{loaded['p99']:.2f} ms ({writes_per_s:,.0f} writes/s)", flush=True)

    with psycopg.connect(**pg_args()) as conn:
        pg_version = conn.execute("SHOW server_version").fetchone()[0]
        conn.execute(f"DROP TABLE IF EXISTS {TABLE}")
    for key in redis.scan_iter(f"t2:{MERCHANT}:*", count=5000):
        redis.delete(key)
    report = {"environment": {"platform": platform.platform(), "cpu": platform.processor() or platform.machine(),
                              "logical_cores": os.cpu_count(), "postgres": pg_version,
                              "redis": redis.info("server")["redis_version"]},
              "setup": {"payments": len(df), "customers": len(people), "days": DAYS, "timed_ops": args.ops,
                        "writer_processes": args.writers}, "results": results}
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(report, indent=1))
    print(f"\nSaved {args.output}")
    print("Notes: Python client on the same machine for both stores; Redis here keeps data in memory "
          "(a write is not on disk when it returns), PostgreSQL commits to disk unless asynchronous commit is on.")


if __name__ == "__main__":
    main()

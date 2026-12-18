Hardware: Intel64 Family 6 Model 142 Stepping 12, GenuineIntel, 8 logical cores, Windows-11-10.0.26300-SP0
API workers: 2. Each level ran 45 s (first 15 s ignored for the in-app column).
Locust, Redis, Postgres and the API all ran on this one machine.

| Offered load | Achieved req/s | Failures | In-app p50 / p95 / p99 (ms) | Client p50 / p95 / p99 (ms) | Mean: model step / whole request (ms) | Audit backlog after |
|---|---|---|---|---|---|---|
| 10 req/s | 10.2 | 0 of 400 | 29.8 / 49.3 / 74.2 | 41 / 72 / 83 | 11.5 / 31.4 | 0 |
| 50 req/s | 50.7 | 0 of 2050 | 203.6 / 333.9 / 367.1 | 280 / 380 / 420 | 24.7 / 182.9 | 0 |

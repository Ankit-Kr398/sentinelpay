Hardware: Intel64 Family 6 Model 142 Stepping 12, GenuineIntel, 8 logical cores, Windows-11-10.0.26300-SP0
API workers: 4. Each level ran 45 s (first 15 s ignored for the in-app column).
Locust, Redis, Postgres and the API all ran on this one machine.

| Offered load | Achieved req/s | Failures | In-app p50 / p95 / p99 (ms) | Client p50 / p95 / p99 (ms) | Mean: model step / whole request (ms) | Audit backlog after |
|---|---|---|---|---|---|---|
| 10 req/s | 10.2 | 0 of 400 | 49.9 / 81.6 / 103.0 | 63 / 110 / 170 | 11.3 / 47.4 | 0 |
| 50 req/s | 49.8 | 304 of 2004 | 232.1 / 417.4 / 455.7 | 390 / 510 / 600 | 20.6 / 252.8 | 0 |

Hardware: Intel64 Family 6 Model 142 Stepping 12, GenuineIntel, 8 logical cores, Windows-11-10.0.26300-SP0
API workers: 2. Each level ran 60 s (first 15 s ignored for the in-app column).
Locust, Redis, Postgres and the API all ran on this one machine.

| Offered load | Achieved req/s | Failures | In-app p50 / p95 / p99 (ms) | Client p50 / p95 / p99 (ms) | Mean: model step / whole request (ms) | Audit backlog after |
|---|---|---|---|---|---|---|
| 25 req/s | 25.4 | 0 of 1375 | 35.7 / 59.4 / 83.1 | 61 / 88 / 120 | 18.9 / 36.7 | 0 |
| 50 req/s | 50.7 | 0 of 2800 | 76.4 / 127.8 / 154.3 | 140 / 200 / 250 | 25.4 / 76.5 | 0 |
| 100 req/s | 101.1 | 0 of 5600 | 145.0 / 307.7 / 443.0 | 310 / 490 / 670 | 42.7 / 153.8 | 0 |

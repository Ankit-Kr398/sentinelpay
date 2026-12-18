Hardware: Intel64 Family 6 Model 142 Stepping 12, GenuineIntel, 8 logical cores, Windows-11-10.0.26300-SP0
API workers: 2. Each level ran 60 s (first 15 s ignored for the in-app column).
Locust, Redis, Postgres and the API all ran on this one machine.

| Offered load | Achieved req/s | Failures | In-app p50 / p95 / p99 (ms) | Client p50 / p95 / p99 (ms) | Mean: model step / whole request (ms) | Audit backlog after |
|---|---|---|---|---|---|---|
| 25 req/s | 25.4 | 0 of 1375 | 47.1 / 75.5 / 101.0 | 71 / 110 / 150 | 23.9 / 45.8 | 0 |
| 50 req/s | 50.5 | 0 of 2800 | 83.0 / 169.0 / 247.5 | 150 / 270 / 420 | 35.1 / 88.4 | 0 |
| 100 req/s | 98.2 | 0 of 5398 | 48.5 / 558.3 / 746.1 | 120 / 1200 / 1400 | 46.8 / 139.1 | 0 |

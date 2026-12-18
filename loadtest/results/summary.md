Hardware: Intel64 Family 6 Model 142 Stepping 12, GenuineIntel, 8 logical cores, Windows-11-10.0.26300-SP0
API workers: 2. Each level ran 60 s (first 15 s ignored for the in-app column).
Locust, Redis, Postgres and the API all ran on this one machine.

| Offered load | Achieved req/s | Failures | In-app p50 / p95 / p99 (ms) | Client p50 / p95 / p99 (ms) | Mean: model step / whole request (ms) | Audit backlog after |
|---|---|---|---|---|---|---|
| 25 req/s | 25.4 | 0 of 1374 | 30.6 / 59.2 / 77.3 | 66 / 110 / 130 | 5.5 / 31.2 | 0 |
| 50 req/s | 50.7 | 0 of 2747 | 47.9 / 105.9 / 224.1 | 120 / 220 / 430 | 7.0 / 55.0 | 0 |
| 100 req/s | 100.3 | 0 of 5547 | 109.8 / 241.7 / 354.0 | 260 / 400 / 540 | 7.6 / 118.2 | 0 |

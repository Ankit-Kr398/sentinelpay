Hardware: Intel64 Family 6 Model 142 Stepping 12, GenuineIntel, 8 logical cores, Windows-11-10.0.26300-SP0
API workers: 2. Each level ran 90 s (first 15 s ignored for the in-app column).
Locust, Redis, Postgres and the API all ran on this one machine.

| Offered load | Achieved req/s | Failures | In-app p50 / p95 / p99 (ms) | Client p50 / p95 / p99 (ms) | Mean: model step / whole request (ms) | Audit backlog after |
|---|---|---|---|---|---|---|
| 25 req/s | 25.2 | 0 of 2123 | 42.8 / 84.3 / 133.9 | 65 / 130 / 180 | 25.9 / 45.9 | 0 |
| 50 req/s | 50.5 | 0 of 4300 | 118.2 / 174.3 / 195.6 | 170 / 240 / 280 | 56.8 / 110.8 | 0 |
| 100 req/s | 99.8 | 0 of 8528 | 176.1 / 290.5 / 339.3 | 340 / 440 / 510 | 71.9 / 175.9 | 0 |

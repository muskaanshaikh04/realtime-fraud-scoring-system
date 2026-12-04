# Concurrency sweep (1 server process(es), 500 requests per level)

Closed-loop clients with no think time (each sends its next request as soon as the last returns).
SLO: p95 < 100 ms. Highest concurrency meeting the SLO: **4**.

| Concurrent clients | Throughput (req/s) | p50 ms | p95 ms | p99 ms | SLO |
|---:|---:|---:|---:|---:|---|
| 1 | 67.8 | 14.1 | 20.4 | 26.0 | PASS |
| 2 | 107.3 | 17.5 | 25.7 | 36.0 | PASS |
| 4 | 102.6 | 36.9 | 53.4 | 62.8 | PASS |
| 6 | 98.0 | 55.9 | 101.5 | 142.6 | FAIL |
| 8 | 99.0 | 78.0 | 113.1 | 143.9 | FAIL |
| 10 | 97.7 | 98.3 | 147.0 | 190.8 | FAIL |

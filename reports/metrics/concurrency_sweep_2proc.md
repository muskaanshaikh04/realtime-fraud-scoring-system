# Concurrency sweep (2 server process(es), 500 requests per level)

Closed-loop clients with no think time (each sends its next request as soon as the last returns).
SLO: p95 < 100 ms. Highest concurrency meeting the SLO: **6**.

| Concurrent clients | Throughput (req/s) | p50 ms | p95 ms | p99 ms | SLO |
|---:|---:|---:|---:|---:|---|
| 1 | 73.2 | 12.4 | 19.2 | 29.9 | PASS |
| 2 | 117.4 | 16.2 | 23.7 | 27.0 | PASS |
| 4 | 101.0 | 37.0 | 55.7 | 67.2 | PASS |
| 6 | 108.1 | 54.5 | 74.9 | 84.9 | PASS |
| 8 | 106.6 | 70.7 | 114.5 | 140.9 | FAIL |
| 10 | 105.4 | 94.3 | 127.1 | 161.1 | FAIL |

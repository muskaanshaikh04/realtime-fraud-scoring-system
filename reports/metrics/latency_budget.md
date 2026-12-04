# Latency budget

SLO: p95 end-to-end < 100 ms. Values in ms. Client = measured by the caller; validation/inference from the API's `Server-Timing` header; overhead = client − server (HTTP framework, serialisation, network, client).

## Sequential, 1 server process(es) (1000 requests, 1 client thread(s), 66.7 req/s)

| Component | p50 | p95 | p99 | Share of p95 SLO budget |
|---|---:|---:|---:|---:|
| Validation + parsing (server) | 0.77 | 1.53 | 1.91 | 2% |
| Preprocessing + inference (server) | 10.06 | 15.92 | 20.12 | 16% |
| Framework + network overhead | 3.02 | 4.87 | 5.81 | 5% |
| **Total (client)** | 13.97 | 21.87 | 27.39 | 22% |

In-process model-only (single-row `predict_proba`, no HTTP): p50 10.50, p95 21.93, p99 56.61.
SLO check: p95 = 21.87 ms vs 100 ms -> **PASS**

## Concurrent, 1 server process(es) (1000 requests, 10 client thread(s), 92.0 req/s)

| Component | p50 | p95 | p99 | Share of p95 SLO budget |
|---|---:|---:|---:|---:|
| Validation + parsing (server) | 11.68 | 24.70 | 62.74 | 25% |
| Preprocessing + inference (server) | 64.22 | 118.41 | 201.64 | 118% |
| Framework + network overhead | 24.76 | 41.08 | 64.58 | 41% |
| **Total (client)** | 101.56 | 164.34 | 259.21 | 164% |

In-process model-only (single-row `predict_proba`, no HTTP): p50 10.50, p95 21.93, p99 56.61.
SLO check: p95 = 164.34 ms vs 100 ms -> **FAIL**

## Concurrent, 2 server process(es) (1000 requests, 10 client thread(s), 96.5 req/s)

| Component | p50 | p95 | p99 | Share of p95 SLO budget |
|---|---:|---:|---:|---:|
| Validation + parsing (server) | 11.43 | 22.32 | 36.95 | 22% |
| Preprocessing + inference (server) | 62.22 | 101.65 | 165.33 | 102% |
| Framework + network overhead | 24.83 | 39.70 | 48.16 | 40% |
| **Total (client)** | 99.53 | 146.69 | 207.24 | 147% |

In-process model-only (single-row `predict_proba`, no HTTP): p50 11.02, p95 23.80, p99 38.61.
SLO check: p95 = 146.69 ms vs 100 ms -> **FAIL**


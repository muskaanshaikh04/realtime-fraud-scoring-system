# Real-Time Fraud Scoring System

Production-style, leak-free fraud detection for financial transactions: a time-split training pipeline,
one serialized scikit-learn + LightGBM pipeline, a FastAPI scoring service with a rule-based fallback,
p95/p99 latency profiling, and PSI / KS / chi-square drift monitoring.

| | |
|---|---|
| **Objective** | Score each `TRANSFER` / `CASH_OUT` transaction *before it completes* |
| **Output** | `fraud_score` ∈ [0, 1] + decision **APPROVE / REVIEW / BLOCK** |
| **Serving** | Online, one request at a time (FastAPI) |
| **Latency SLO** | p95 < 100 ms end-to-end |
| **Primary metric** | PR-AUC - fraud is 0.13% of all rows, so "always legit" is 99.87% accurate and useless |
| **Cost framing** | Missed fraud costs the transaction amount · a false alarm costs ₹500 of review |

---

## Results at a glance

| | Result | Evidence |
|---|---|---|
| Final model (TEST, scored once) | LightGBM · PR-AUC **1.000** · precision **0.87**, recall **1.00** at BLOCK · 0 missed frauds | [model_comparison.md](reports/metrics/model_comparison.md) |
| vs baselines (validation) | Rule A `isFlaggedFraud` PR-AUC 0.015 · Rule B heuristic 0.030 · LogReg 0.858 · LightGBM 0.9997 | [model_comparison.md](reports/metrics/model_comparison.md) |
| Business cost (validation) | ₹233,500 (LightGBM) vs ₹6.96M (LogReg) vs ₹182M (heuristic rule) | [pr_curves_validation.png](reports/figures/pr_curves_validation.png) |
| Latency, sequential | p50 **14.0 ms** · p95 **21.9 ms** · p99 27.4 ms → **SLO PASS** (22% of budget) | [latency_budget.md](reports/metrics/latency_budget.md) |
| Latency, 10 concurrent clients | p95 164 ms (1 process) / 147 ms (2 processes) → FAIL; SLO holds up to 4–6 clients | [concurrency_sweep_1proc.md](reports/metrics/concurrency_sweep_1proc.md) |
| Robustness | **18/18** cases as expected (422s incl. null values, OOD warning, unseen category + NaN at pipeline level, fallback → REVIEW, health) · 58 pytest tests | [robustness_results.md](reports/metrics/robustness_results.md) |
| Drift - temporal | All feature PSI < 0.1; BLOCK share ×2.25 alert (fraud rate 0.21% → 3.67%: label shift) | [drift_report_temporal.md](reports/metrics/drift_report_temporal.md) |
| Drift - synthetic | 4 features PSI > 0.25 caught **before labels**; labels confirm recall 1.00 → 0.23 | [drift_report_synthetic.md](reports/metrics/drift_report_synthetic.md) |

<p align="center">
  <img src="reports/figures/pr_curves_validation.png" width="49%" alt="Precision-recall curves on validation">
  <img src="reports/figures/psi_synthetic.png" width="49%" alt="PSI per feature, synthetic drift">
</p>

> **Read the limitation below before reading too much into the near-perfect scores.**

---

## Architecture

```mermaid
flowchart LR
    C[Client] -->|POST /predict JSON| A[FastAPI]
    A --> V{Pydantic validation}
    V -- invalid --> E[422 error]
    V -- valid --> P[Fitted pipeline<br/>features → encoder → LightGBM]
    P -- ok --> D[Decision bands<br/>APPROVE / REVIEW / BLOCK]
    P -- model error / not loaded --> F[Fallback rule<br/>→ REVIEW]
    D --> R[Response + latency_ms + warnings]
    F --> R
```

Training pipeline, request sequence and monitoring loop diagrams: [docs/architecture.md](docs/architecture.md).

**Design decisions**

- **Time-based split on `step`** (train 1–500, validation 501–600, test 601–743) - a random split leaks the future.
- **One sklearn `Pipeline`** (feature transformer → ColumnTransformer → model) fitted on train only and saved as a
  single artifact, so training and serving run identical code (no training–serving skew).
- **No account IDs, no `isFlaggedFraud`** as features; imbalance handled with **class weights + cost-based
  thresholds** (no SMOTE). Thresholds picked on validation; test scored exactly once.
- **Graceful degradation:** if the model is unavailable the same heuristic rule evaluated offline answers, and the
  decision is always REVIEW - the API never auto-approves while blind and never returns 500 for a model failure.

---

## Project structure

```
├── config.yaml                # paths, split steps, costs, threshold rules, SLO, drift thresholds, seed
├── requirements.txt           # pinned direct dependencies
├── scripts/
│   ├── download_data.py       # verifies the PaySim CSV is in data/raw/
│   └── robustness_report.py   # runs the robustness cases against the app -> report table
├── src/
│   ├── config.py              # loads config.yaml, seeds RNGs
│   ├── data_pipeline.py       # load, filter TRANSFER/CASH_OUT, time split, parquet + split summary
│   ├── features.py            # FraudFeatureEngineer (custom sklearn transformer)
│   ├── rules.py               # rule baselines; Rule B is also the API fallback
│   ├── train.py               # baselines, LogReg, LightGBM, ablation, thresholds, artifacts
│   ├── evaluate.py            # metrics, cost curve, threshold selection, plots, one-time TEST evaluation
│   ├── drift_stats.py         # shared binning + PSI
│   └── monitor.py             # PSI / KS / chi-square / score PSI / decision-share drift reports
├── serving/
│   ├── app.py                 # FastAPI: /health, /predict, /predict/batch, fallback, timing, JSON logs
│   ├── schemas.py             # Pydantic v2 request/response schemas
│   └── benchmark.py           # latency / throughput / concurrency benchmark
├── tests/                     # schemas, API robustness, pipeline, split, features (58 tests)
├── artifacts/                 # fraud_pipeline.joblib, metadata.json, baseline_stats.json (committed, ~1.6 MB)
├── reports/metrics|figures/   # every table and plot used in the report
└── docs/                      # architecture.md, monitoring_plan.md
```

---

## Reproduce from a fresh clone

Requires Python 3.11+ (developed and verified on 3.12.4, Windows 11). The full pipeline takes ~12 minutes on a
2-core laptop, most of it LightGBM training.

### 1. Setup

```bash
python -m venv .venv
# Windows PowerShell:  .venv\Scripts\Activate.ps1
# Linux / macOS:       source .venv/bin/activate
pip install -r requirements.txt          # exact pinned versions
```

### 2. Data

Download **PaySim** from Kaggle ([ealaxi/paysim1](https://www.kaggle.com/datasets/ealaxi/paysim1)) and place
`PS_20174392719_1491204439457_log.csv` in `data/raw/`. Data is never committed. Then verify:

```bash
python scripts/download_data.py
```

### 3. Pipeline

```bash
python -m src.data_pipeline     # filter + time split -> data/processed/*.parquet, split_summary.md   (~20 s)
python -m src.train             # baselines, LogReg, LightGBM, thresholds -> artifacts/               (~7 min)
python -m src.evaluate          # final TEST evaluation, once (refuses to re-run without --force)
pytest                          # 58 tests (1 is skipped if the PaySim CSV is not in data/raw/)
```

The trained artifacts are committed, so you can also skip straight to serving.

### 4. Serve the API

```bash
uvicorn serving.app:app --port 8000
# optional: MODEL_PATH=/path/to/fraud_pipeline.joblib (defaults to artifacts/fraud_pipeline.joblib)
```

Interactive docs: <http://127.0.0.1:8000/docs>

**curl (bash):**

```bash
curl http://127.0.0.1:8000/health

curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{
  "transaction_id": "tx-000123", "step": 650, "type": "TRANSFER", "amount": 181000.0,
  "oldbalanceOrg": 181000.0, "newbalanceOrig": 0.0, "oldbalanceDest": 0.0, "newbalanceDest": 0.0
}'
```

**PowerShell:**

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health

$body = @{
  transaction_id = "tx-000123"; step = 650; type = "TRANSFER"; amount = 181000.0
  oldbalanceOrg = 181000.0; newbalanceOrig = 0.0; oldbalanceDest = 0.0; newbalanceDest = 0.0
} | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/predict -ContentType "application/json" -Body $body | Format-List
```

**Response:**

```json
{"transaction_id": "tx-000123", "fraud_score": 0.99999998, "decision": "BLOCK",
 "model_version": "lgbm-v1", "fallback_used": false, "latency_ms": 21.9, "warnings": []}
```

| Behaviour | What happens |
|---|---|
| Malformed input (missing field, negative amount, unknown `type`, string for number, extra field) | `422` with a field-level error message |
| Value outside the training range (e.g. `amount = 1e12`) | Scored, plus a warning such as `amount_out_of_training_range` |
| Model missing or `predict_proba` raises | Rule-based fallback, `decision = REVIEW`, `fallback_used = true`; `/health` reports `model_loaded: false` |
| Every request | One structured JSON log line (decision, score, fallback flag, validation/inference/total ms), plus `X-Process-Time-ms` and `Server-Timing` headers |

### 5. Benchmark, robustness and drift

```bash
# latency / throughput (starts its own server; or run uvicorn yourself and omit --spawn-server)
python -m serving.benchmark --mode both --spawn-server
python -m serving.benchmark --mode concurrent --spawn-server --server-workers 2
python -m serving.benchmark --spawn-server --n 500 --sweep 1,2,4,6,8,10        # capacity sweep

# robustness table with the actual status codes from the app
python scripts/robustness_report.py

# drift: PSI / KS / chi-square / score PSI / decision shares / delayed-label performance
python -m src.monitor --scenario temporal
python -m src.monitor --scenario synthetic
```

Outputs go to `reports/metrics/` and `reports/figures/`. The operating plan (monitoring layers, alerts, retraining,
champion/challenger, rollback) is in [docs/monitoring_plan.md](docs/monitoring_plan.md).

---

## Limitations

- **Synthetic data makes fraud too easy.** In PaySim, fraudulent transfers leave balance inconsistencies
  (`errorBalanceOrig/Dest`) that real ledgers would not show so cleanly. Without those two features, validation
  PR-AUC drops from 0.9997 to **0.762** and cost rises ~20× (ablation in
  [model_comparison.md](reports/metrics/model_comparison.md)). Real-world performance would look more like the
  ablation; the near-perfect scores are a property of the simulator, not an achievement.
- **Fragile thresholds.** Missing one fraud (mean ≈ ₹1.4M) costs as much as ~2,900 false alarms, so the
  cost-optimal BLOCK threshold sits just below the lowest-scoring validation fraud (2.6e-5) and is set by very few
  examples. The REVIEW band and drift monitoring exist partly because of this.
- **Label shift across the split.** The fraud rate rises from 0.21% (train) to 1.30% (validation) and 3.67% (test)
  because legitimate volume collapses late in the simulation, so test precision is not directly comparable to
  validation precision.
- **Single-machine benchmark.** The client and server share one 2-core laptop, so concurrent results understate
  what a dedicated server would do, and numbers vary ±10–15% between runs.
- **Immediate, exact labels.** Real fraud labels arrive days later and are noisy; here they are available instantly,
  which is what makes the "performance" section of the drift report possible offline.
- **Online features are row-local.** No account history (velocity, past behaviour) is used, because that would need
  a feature store to compute identically at serving time.

---

## Documentation

- [docs/architecture.md](docs/architecture.md) - offline pipeline, request path, sequence and monitoring-loop diagrams
- [docs/monitoring_plan.md](docs/monitoring_plan.md) - three monitoring layers, drift types, retraining, rollout, fallback

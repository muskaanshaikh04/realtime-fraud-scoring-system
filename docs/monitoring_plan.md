# Monitoring, retraining and fallback plan

How the fraud-scoring service would be operated in production. The checks marked **(implemented)** exist in this
repo; the rest describe what a production deployment would add. Evidence is in `reports/metrics/`.

---

## 1. Three monitoring layers

Monitoring is split into three layers, **system → data → prediction/business**, ordered from "visible within seconds"
to "visible only after fraud labels arrive".

### 1.1 System layer - is the service healthy and fast?

| Metric | Source | Target / alert |
|---|---|---|
| Latency p50 / **p95** / p99 | `latency_ms`, `X-Process-Time-ms`, `Server-Timing` header, JSON request log **(implemented)** | Alert if **p95 > 100 ms for 10 min** |
| Latency breakdown (validation / inference / overhead) | `Server-Timing` header **(implemented)** | Diagnose *where* a regression comes from |
| Error rate (4xx, 5xx) | access log | 5xx > 0.1% for 5 min; 4xx spike = client/schema change |
| **Fallback rate** | `fallback_used` in every log line **(implemented)** | Alert if **> 1%** of requests in 5 min (any sustained fallback = model problem) |
| Throughput (req/s), concurrent requests | access log / load balancer | Capacity planning (see §1.4) |
| Health | `GET /health` → `status`, `model_loaded` **(implemented)** | Orchestrator restarts / removes a pod reporting `degraded` |

### 1.2 Data layer - do inputs still look like training data?

| Metric | Source | Alert |
|---|---|---|
| Schema-rejection rate (422 share) | access log | Spike → upstream client changed its payload |
| Out-of-range rate | `*_out_of_training_range` warnings **(implemented)** | > 1% of traffic for a day |
| Per-feature **PSI** vs train quantile bins | `python -m src.monitor` **(implemented)** | **PSI > 0.25 on a key feature** (amount, errorBalance\*); 0.1–0.25 = watch |
| Per-feature **KS** test | `src.monitor` **(implemented)** | Informational only (see §2) |
| Category mix (`type`) - **chi-square** + PSI | `src.monitor` **(implemented)** | PSI > 0.25 |

### 1.3 Prediction / business layer - are decisions still right?

| Metric | Needs labels? | Alert |
|---|---|---|
| **Score-distribution PSI** | No **(implemented)** | > 0.1 moderate, > 0.25 significant |
| **Decision shares** (APPROVE / REVIEW / BLOCK) vs the validation period | No **(implemented)** | **BLOCK share doubles or halves** |
| REVIEW queue size vs analyst capacity | No | Queue > capacity for 1 day |
| Precision / recall at BLOCK, PR-AUC, business cost | **Yes - delayed** **(implemented offline)** | Recall at BLOCK drops > 5 points vs validation |
| Fraud rate (label / prior drift) | **Yes - delayed** **(implemented offline)** | Investigate any multi-fold change |

Fraud labels arrive with a **delay of days to weeks** (chargebacks, investigations), so the label-free checks above
are the early warning system and the labelled checks are the confirmation.

### 1.4 Capacity (from the benchmark)

On the development laptop (2 physical cores), one uvicorn process saturates at ~100 req/s. With closed-loop clients
the SLO holds up to **4 concurrent clients (1 process)** or **6 (2 processes)**; beyond that latency grows
linearly with concurrency (queueing - Little's law). Production would scale **horizontally** (more replicas/cores
behind a load balancer) with autoscaling on p95 latency and in-flight requests, rather than more threads per process.

---

## 2. What the drift experiments showed (evidence for the plan)

Source: `reports/metrics/drift_report_{temporal,synthetic}.md`, `reports/figures/psi_*.png`.

| | Temporal (train → test, natural) | Synthetic (amount ×1.3, TRANSFER share 60%) |
|---|---|---|
| Feature PSI | All < 0.1 (stable) | `errorBalanceDest` 11.35, `errorBalanceOrig` 1.00, `amount` 0.37 - significant |
| KS drift (p < 0.05) | 6 of 10 features | 8 of 10 features |
| `type` mix | chi-square p ≈ 1e-109 but PSI 0.01 | PSI 0.76 - significant |
| Score PSI | 0.007 (stable) | 0.068 (stable) |
| BLOCK share vs validation | **×2.25 → alert** | ×1.05 |
| Fraud rate | 0.21% → 3.67% (×17) | 0.21% → 5.78% |
| Recall at BLOCK (labels) | 1.00 | **0.23 - 1,480 frauds approved** |

Lessons that shape the plan:

1. **PSI for alerting, KS for information.** With thousands of rows, KS / chi-square p-values are tiny even for
   negligible shifts (temporal: KS flags 6 features whose PSI is < 0.1). PSI measures *how much* the distribution
   moved, which is what matters operationally.
2. **Score PSI alone is not enough.** ~99.8% of scores are near zero, so quantile bins put all the action into one
   top bin; neither a 17× rise in fraud rate nor a recall collapse to 0.23 moved score PSI past 0.1. Hence the
   **decision-share** check (which caught the temporal shift) and **feature-level** PSI (which caught the synthetic
   failure *before* labels arrived). A production version should also add fixed score bins at the REVIEW/BLOCK
   thresholds.
3. **An alert is a prompt to investigate, not to retrain.** The temporal alert (BLOCK share ×2.25) is caused by a
   real rise in fraud (label/prior shift); the model is still perfect there and retraining is not needed. The
   synthetic failure looks like **"amount scaled without balances"** - in practice that is usually an **upstream
   pipeline bug** (currency/fee change), and the fix is in the pipeline, not the model.

---

## 3. Drift types to watch

| Type | What changes | How we detect it | Example here |
|---|---|---|---|
| **Covariate drift** | P(X): input distribution | Feature PSI / KS, category chi-square | Synthetic amount ×1.3, type mix |
| **Label / prior drift** | P(y): fraud base rate | Fraud rate on delayed labels; BLOCK-share change as proxy | Temporal: 0.21% → 3.67% |
| **Concept drift** | P(y \| X): what fraud looks like | Recall / precision drop on labelled data while inputs look stable | Fraudsters stop draining whole accounts |

---

## 4. Retraining strategy - hybrid

- **Scheduled:** retrain **weekly** on a rolling window (e.g. last 4 weeks), re-select thresholds on the most recent
  labelled week, re-run the test-once evaluation on a held-out newer week.
- **Triggered** (any of): significant PSI on a key feature for > 1 day *after root cause is confirmed as real drift*;
  recall at BLOCK down > 5 points or business cost up > 25% on labelled data; BLOCK share doubled/halved without an
  explained cause; **policy** triggers (new regulation, new transaction type, cost change for reviews).
- **Root cause first:** check for pipeline bugs (schema change, unit/currency change, null spike) before retraining -
  retraining on corrupted data bakes the bug into the model.

### Promotion: champion vs challenger

1. Train the **challenger** with the same `src.train` pipeline (time split, train-only fitting, validation thresholds).
2. Compare to the **champion** on the most recent labelled period: **PR-AUC and total business cost** must improve,
   and the challenger must meet the **latency SLO** in the benchmark (`serving/benchmark.py`).
3. **Shadow** deployment: challenger scores live traffic in parallel, decisions not used; compare score
   distributions, decision shares and latency for ~1 week.
4. **Canary:** route 5% → 25% → 100% of traffic, watching the system and prediction layers at each step.
5. Keep the previous artifact (`fraud_pipeline.joblib` + `metadata.json`, versioned by `model_version`) for
   **instant rollback** - switching `MODEL_PATH` and restarting is enough.

---

## 5. Fallback and reliability (implemented)

| Situation | Behaviour |
|---|---|
| Model file missing / corrupt at startup | Service still starts; `/health` → `degraded`, `model_loaded: false` |
| `predict_proba` raises | Heuristic rule (`src/rules.py`, the same rule evaluated offline as Rule B) scores the request; decision is **always REVIEW** (never auto-APPROVE when blind); `fallback_used: true`; warning logged |
| Malformed / out-of-schema input | **422** with a field-level message, before the model is called |
| Out-of-distribution values | Scored, warning returned and logged |
| Cold start | Warm-up prediction at startup so the first customer request is not slow |

The fallback trades precision for safety: offline, Rule B catches 66% of validation fraud but 96% of its flags are
false alarms - acceptable for a short outage when everything goes to human review, not as a permanent replacement.

---

## 6. Production tooling (described, not implemented)

- **Prometheus + Grafana:** export latency histograms, fallback/error counters and decision counts from the API;
  dashboards per monitoring layer; Alertmanager for the alert rules above.
- **Evidently** (or a scheduled `src.monitor` job): daily drift reports on the previous day's traffic vs the training
  baseline, stored alongside the model version.
- **MLflow model registry:** version artifacts with their metadata, metrics and thresholds; stage transitions
  (staging → production → archived) back the champion/challenger and rollback process.
- **CI/CD:** run `pytest` (schema, API robustness, pipeline, split, features) on every push; block promotion if the
  robustness report or latency SLO check fails.

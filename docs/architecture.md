# Architecture

Four views of the system: the offline training pipeline, the online request path, a single request's timeline,
and the monitoring / retraining loop. All diagrams are Mermaid (rendered natively by GitHub).

---

## 1. Offline pipeline - from CSV to frozen artifacts

```mermaid
flowchart TD
    CSV[("PaySim CSV<br/>6.36M rows")] --> ING["src/data_pipeline.py<br/>drop account IDs · keep TRANSFER + CASH_OUT"]
    ING --> SPLIT{"Time split on step<br/>(config.yaml)"}
    SPLIT -->|"steps 1–500"| TR[("train.parquet<br/>2.65M rows · 0.21% fraud")]
    SPLIT -->|"steps 501–600"| VA[("validation.parquet<br/>81k rows · 1.30% fraud")]
    SPLIT -->|"steps 601–743"| TE[("test.parquet<br/>43.6k rows · 3.67% fraud")]

    TR -->|"fit ONLY here"| PIPE["sklearn Pipeline<br/>FraudFeatureEngineer → ColumnTransformer<br/>(one-hot · median impute · [scale]) → model"]
    PIPE --> CAND["Candidates: Rule A · Rule B · LogReg · LightGBM ×3 configs<br/>+ ablation (no errorBalance*)"]
    VA -->|"score + compare PR-AUC"| CAND
    CAND --> CHAMP["Champion = best validation PR-AUC<br/>(LightGBM)"]
    VA -->|"cost curve"| THR["Thresholds<br/>BLOCK = min cost · REVIEW = capacity rule"]
    CHAMP --> ART[("artifacts/<br/>fraud_pipeline.joblib<br/>metadata.json<br/>baseline_stats.json")]
    THR --> ART
    TE -->|"scored ONCE with frozen thresholds<br/>src/evaluate.py"| FINAL["Final test metrics"]
    ART --> FINAL
```

Leakage safeguards visible in the diagram: the split is chronological; every learned step is fitted on train only;
thresholds come from validation; the test split is touched once, after everything is frozen.

---

## 2. Online request path - FastAPI service

```mermaid
flowchart LR
    C["Client"] -->|"POST /predict (JSON)"| MW["Timing middleware<br/>t_arrival"]
    MW --> V{"Pydantic v2 validation<br/>strict · extra=forbid · ranges"}
    V -->|invalid| E422["422 + field errors"]
    V -->|valid| ST{"Model loaded?"}
    ST -->|yes| P["pipeline.predict_proba<br/>(same object as training)"]
    P -->|ok| D{"Decision bands<br/>score ≥ BLOCK → BLOCK<br/>score ≥ REVIEW → REVIEW<br/>else APPROVE"}
    P -->|raises| FB
    ST -->|no| FB["Fallback: Rule B<br/>(src/rules.py)<br/>decision = REVIEW"]
    D --> OOD["OOD check vs training ranges<br/>→ warnings"]
    FB --> OOD
    OOD --> R["PredictionResponse<br/>score · decision · version · fallback_used<br/>latency_ms · warnings"]
    R --> LOG[["JSON log line<br/>+ X-Process-Time-ms + Server-Timing"]]
    R --> C

    subgraph Startup["Startup (lifespan, once)"]
        L1["load fraud_pipeline.joblib + metadata.json<br/>(MODEL_PATH)"] --> L2["n_jobs = 1 · warm-up prediction"]
        L1 -.->|"load fails"| L3["start in fallback mode<br/>/health → degraded"]
    end
```

---

## 3. One request, step by step

```mermaid
sequenceDiagram
    autonumber
    participant C as Client
    participant A as FastAPI (uvicorn)
    participant V as Pydantic schema
    participant M as Fitted pipeline
    participant R as Fallback rule
    C->>A: POST /predict {transaction}
    A->>V: parse + validate body
    alt invalid input
        V-->>C: 422 Unprocessable Entity (field-level errors)
    else valid
        A->>M: predict_proba(1-row DataFrame)
        alt model OK
            M-->>A: fraud_score
            A->>A: decision bands + OOD warnings
        else model missing / raises
            A->>R: heuristic_flag(row)
            R-->>A: 0/1 flag → decision REVIEW, fallback_used = true
        end
        A-->>C: 200 PredictionResponse + X-Process-Time-ms + Server-Timing
        A->>A: log JSON {transaction_id, decision, score, fallback, timings}
    end
```

**Sample request / response**

```json
POST /predict
{"transaction_id": "tx-000123", "step": 650, "type": "TRANSFER", "amount": 181000.0,
 "oldbalanceOrg": 181000.0, "newbalanceOrig": 0.0, "oldbalanceDest": 0.0, "newbalanceDest": 0.0}

200 OK   X-Process-Time-ms: 22.4   Server-Timing: validation;dur=1.3, inference;dur=19.6, total;dur=21.9
{"transaction_id": "tx-000123", "fraud_score": 0.99999998, "decision": "BLOCK", "model_version": "lgbm-v1",
 "fallback_used": false, "latency_ms": 21.9, "warnings": []}
```

---

## 4. Monitoring and retraining loop

```mermaid
flowchart TD
    API["Scoring API"] -->|"JSON logs · latency · fallback flag"| SYS["System layer<br/>p95 latency · error rate · fallback rate · req/s"]
    API -->|"inputs"| DATA["Data layer - src/monitor.py<br/>feature PSI / KS · type chi-square · OOD rate"]
    API -->|"scores + decisions"| PRED["Prediction layer<br/>score PSI · APPROVE/REVIEW/BLOCK shares"]
    LAB[("Fraud labels<br/>arrive days later")] --> PERF["Performance<br/>recall / precision at BLOCK · cost"]
    API --> PERF

    SYS --> AL{"Alert?<br/>p95 > 100 ms · fallback > 1%<br/>PSI > 0.25 · BLOCK share ×2<br/>recall −5 pts"}
    DATA --> AL
    PRED --> AL
    PERF --> AL
    AL -->|yes| RC["Root-cause analysis<br/>pipeline bug? real drift? label shift?"]
    RC -->|"pipeline bug"| FIX["Fix upstream data"]
    RC -->|"real drift"| CH["Train challenger<br/>(same src.train pipeline)"]
    SCHED["Weekly schedule"] --> CH
    CH --> CMP{"Beats champion on PR-AUC + cost<br/>AND meets latency SLO?"}
    CMP -->|no| KEEP["Keep champion"]
    CMP -->|yes| SH["Shadow → canary 5% → 25% → 100%"]
    SH --> PROD["New champion<br/>(previous artifact kept for rollback)"]
    PROD --> API
```

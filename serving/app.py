"""FastAPI fraud-scoring service."""
from __future__ import annotations

import json
import logging
import os
import sys
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, Request, Response

from serving.schemas import (
    BatchRequest, BatchResponse, HealthResponse, PredictionResponse, Transaction,
)
from src.config import load_config, resolve_path
from src.features import RAW_INPUT_COLUMNS
from src.rules import heuristic_flag

CFG = load_config()
FALLBACK_VERSION = "rule-fallback"
# Raw inputs checked against the min/max seen in training (stored in metadata.json).
RANGE_CHECKED = ["amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"]
WARMUP_ROW = {"step": 1, "type": "TRANSFER", "amount": 1000.0, "oldbalanceOrg": 1000.0, "newbalanceOrig": 0.0,
              "oldbalanceDest": 0.0, "newbalanceDest": 0.0}


# ----------------------------------------------------------------------------- logging
class JsonFormatter(logging.Formatter):
    """One JSON object per line - easy to ship to a log pipeline and query later."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(record.created)),
            "level": record.levelname,
            "logger": record.name,
        }
        if isinstance(record.msg, dict):
            payload.update(record.msg)
        else:
            payload["message"] = record.getMessage()
        return json.dumps(payload)


logger = logging.getLogger("fraud_api")
if not logger.handlers:
    _h = logging.StreamHandler(sys.stdout)
    _h.setFormatter(JsonFormatter())
    logger.addHandler(_h)
    logger.setLevel(logging.INFO)
    logger.propagate = False


# ----------------------------------------------------------------------------- model state
@dataclass
class ModelState:
    pipeline: Any = None
    metadata: dict[str, Any] = field(default_factory=dict)
    started_at: float = field(default_factory=time.time)

    @property
    def loaded(self) -> bool:
        return self.pipeline is not None

    @property
    def version(self) -> str:
        return self.metadata.get("model_version", "unknown") if self.loaded else FALLBACK_VERSION


def _default_paths() -> tuple[Path, Path]:
    model = Path(os.environ.get("MODEL_PATH", resolve_path(CFG["paths"]["model_file"])))
    meta = Path(os.environ.get("METADATA_PATH", model.with_name("metadata.json")))
    return model, meta


def load_state() -> ModelState:
    """Load pipeline + metadata. Never raises: on failure the service starts in fallback mode."""
    state = ModelState()
    model_path, meta_path = _default_paths()
    try:
        state.metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001 - any failure -> run without metadata
        logger.warning({"event": "metadata_load_failed", "path": str(meta_path), "error": repr(exc)})
    try:
        pipe = joblib.load(model_path)
        # Single-row scoring: one thread avoids thread-pool start-up cost on every call (lower tail latency).
        model = pipe.named_steps.get("model") if hasattr(pipe, "named_steps") else None
        if model is not None and "n_jobs" in model.get_params():
            model.set_params(n_jobs=1)
        # Warm-up: the first predict_proba call initialises lazy code paths and was ~6x slower than later
        # calls in testing (~290 ms vs ~45 ms). Pay that once at startup, not on a customer's request.
        t0 = time.perf_counter()
        pipe.predict_proba(pd.DataFrame([WARMUP_ROW], columns=RAW_INPUT_COLUMNS))
        warmup_ms = round((time.perf_counter() - t0) * 1000, 1)
        state.pipeline = pipe
        logger.info({"event": "model_loaded", "path": str(model_path), "model_version": state.version,
                     "warmup_ms": warmup_ms})
    except Exception as exc:  # noqa: BLE001
        logger.warning({"event": "model_load_failed", "path": str(model_path), "error": repr(exc),
                        "mode": "fallback"})
    return state


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = load_state()
    yield


app = FastAPI(
    title="Real-Time Fraud Scoring API",
    version="1.0.0",
    description="Scores TRANSFER / CASH_OUT transactions and returns APPROVE / REVIEW / BLOCK.",
    lifespan=lifespan,
)


@app.middleware("http")
async def timing_header(request: Request, call_next):
    """Stamp arrival time (used by the handlers) and expose total server time as a header."""
    request.state.t_arrival = time.perf_counter()
    response = await call_next(request)
    response.headers["X-Process-Time-ms"] = f"{(time.perf_counter() - request.state.t_arrival) * 1000:.3f}"
    return response


# ----------------------------------------------------------------------------- scoring logic
def decide(score: float, thresholds: dict[str, float]) -> str:
    if score >= thresholds["block"]:
        return "BLOCK"
    if score >= thresholds["review"]:
        return "REVIEW"
    return "APPROVE"


def range_warnings(tx: Transaction, metadata: dict[str, Any]) -> list[str]:
    """Out-of-distribution check: values beyond the training min/max are scored but flagged."""
    ranges = metadata.get("training_ranges", {})
    warns = []
    for col in RANGE_CHECKED:
        r = ranges.get(col)
        if r and not (r["min"] <= getattr(tx, col) <= r["max"]):
            warns.append(f"{col}_out_of_training_range")
    return warns


def fallback_score(tx: Transaction, metadata: dict[str, Any]) -> float:
    """Rule B (the same rule evaluated offline). Threshold from metadata if available, else config."""
    x = metadata.get("fallback_rule", {}).get("amount_threshold", CFG["baselines"]["heuristic_amount_threshold"])
    return float(heuristic_flag(tx.oldbalanceOrg, tx.newbalanceOrig, tx.amount, x))


def score_batch(state: ModelState, txs: list[Transaction]) -> tuple[list[float], bool, str | None]:
    """Return (scores, fallback_used, error). Vectorised: one predict_proba call for the whole list."""
    if state.loaded:
        try:
            df = pd.DataFrame([t.model_dump(include=set(RAW_INPUT_COLUMNS)) for t in txs], columns=RAW_INPUT_COLUMNS)
            return [float(p) for p in state.pipeline.predict_proba(df)[:, 1]], False, None
        except Exception as exc:  # noqa: BLE001 - any model failure must degrade, not crash
            err = repr(exc)
    else:
        err = "model_not_loaded"
    return [fallback_score(t, state.metadata) for t in txs], True, err


def build_response(tx: Transaction, score: float, fallback: bool, state: ModelState,
                   latency_ms: float) -> PredictionResponse:
    warns = range_warnings(tx, state.metadata)
    if fallback:
        decision = "REVIEW"  # blind -> a human decides; never auto-APPROVE
        warns.append("model_unavailable_rule_fallback")
    else:
        decision = decide(score, state.metadata["thresholds"])
    return PredictionResponse(
        transaction_id=tx.transaction_id, fraud_score=score, decision=decision,
        model_version=FALLBACK_VERSION if fallback else state.version, fallback_used=fallback,
        latency_ms=round(latency_ms, 3), warnings=warns,
    )


# ----------------------------------------------------------------------------- endpoints
@app.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    state: ModelState = request.app.state.model
    return HealthResponse(
        status="ok" if state.loaded else "degraded",
        model_loaded=state.loaded,
        model_version=state.version,
        uptime_s=round(time.time() - state.started_at, 1),
    )


@app.post("/predict", response_model=PredictionResponse)
def predict(tx: Transaction, request: Request, response: Response) -> PredictionResponse:
    # Sync `def` on purpose: CPU-bound work runs in FastAPI's thread pool, not on the event loop.
    t_handler = time.perf_counter()
    state: ModelState = request.app.state.model
    t_arrival = getattr(request.state, "t_arrival", t_handler)

    scores, fallback, err = score_batch(state, [tx])
    t_scored = time.perf_counter()

    resp = build_response(tx, scores[0], fallback, state, (t_scored - t_arrival) * 1000)
    total_ms = (time.perf_counter() - t_arrival) * 1000
    resp.latency_ms = round(total_ms, 3)
    # Standard Server-Timing header: lets the benchmark split latency into validation / inference /
    # (client-measured remainder = framework + network) without parsing server logs.
    response.headers["Server-Timing"] = (f"validation;dur={(t_handler - t_arrival) * 1000:.3f}, "
                                         f"inference;dur={(t_scored - t_handler) * 1000:.3f}, total;dur={total_ms:.3f}")

    log = {
        "event": "prediction",
        "transaction_id": tx.transaction_id,
        "decision": resp.decision,
        "fraud_score": float(f"{resp.fraud_score:.6g}"),  # significant digits: thresholds are ~1e-5
        "fallback_used": fallback,
        "model_version": resp.model_version,
        "warnings": resp.warnings,
        # validation_ms = arrival -> handler start: body parsing + Pydantic validation + routing.
        "timings_ms": {"validation": round((t_handler - t_arrival) * 1000, 3),
                       "inference": round((t_scored - t_handler) * 1000, 3),
                       "total": resp.latency_ms},
    }
    if fallback:
        log["fallback_reason"] = err
        logger.warning(log)
    elif resp.warnings:
        logger.warning(log)  # OOD input: scored, but worth noticing in the logs
    else:
        logger.info(log)
    return resp


@app.post("/predict/batch", response_model=BatchResponse)
def predict_batch(batch: BatchRequest, request: Request) -> BatchResponse:
    """Optional extra: score up to 1,000 transactions with a single vectorised model call."""
    state: ModelState = request.app.state.model
    t_arrival = getattr(request.state, "t_arrival", time.perf_counter())
    scores, fallback, err = score_batch(state, batch.transactions)
    preds = [build_response(t, s, fallback, state, 0.0) for t, s in zip(batch.transactions, scores)]
    total_ms = round((time.perf_counter() - t_arrival) * 1000, 3)
    for p in preds:
        p.latency_ms = total_ms
    logger.log(logging.WARNING if fallback else logging.INFO,
               {"event": "batch_prediction", "n": len(preds), "fallback_used": fallback,
                "fallback_reason": err, "latency_ms": total_ms,
                "decisions": {d: sum(p.decision == d for p in preds) for d in ("APPROVE", "REVIEW", "BLOCK")}})
    return BatchResponse(predictions=preds, latency_ms=total_ms)

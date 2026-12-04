"""Request/response contracts for the scoring API (Pydantic v2).
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Decision = Literal["APPROVE", "REVIEW", "BLOCK"]


class Transaction(BaseModel):
    """One TRANSFER / CASH_OUT transaction to score, before it completes.

    * `extra="forbid"`: unexpected fields are an error (catches client bugs / schema drift early).
    * `strict=True`: no silent type coercion - the string "500" is NOT accepted as a number.
    * `allow_inf_nan=False`: NaN / Infinity are rejected (they would poison the features).
    """

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        json_schema_extra={
            "examples": [{
                "transaction_id": "tx-000123",
                "step": 650,
                "type": "TRANSFER",
                "amount": 181000.0,
                "oldbalanceOrg": 181000.0,
                "newbalanceOrig": 0.0,
                "oldbalanceDest": 0.0,
                "newbalanceDest": 0.0,
            }]
        },
    )

    transaction_id: str = Field(min_length=1, max_length=64, description="Caller's id, echoed back.")
    step: int = Field(ge=1, le=10_000, description="Hour index since simulation start (1 step = 1 hour).")
    type: Literal["TRANSFER", "CASH_OUT"] = Field(description="Only these types are scored.")
    amount: float = Field(gt=0, allow_inf_nan=False)
    oldbalanceOrg: float = Field(ge=0, allow_inf_nan=False)
    newbalanceOrig: float = Field(ge=0, allow_inf_nan=False)
    oldbalanceDest: float = Field(ge=0, allow_inf_nan=False)
    newbalanceDest: float = Field(ge=0, allow_inf_nan=False)


class PredictionResponse(BaseModel):
    transaction_id: str
    fraud_score: float = Field(ge=0, le=1, description="Model probability of fraud (rule flag 0/1 in fallback).")
    decision: Decision
    model_version: str
    fallback_used: bool
    latency_ms: float = Field(description="Server-side time from request arrival to response construction.")
    warnings: list[str] = Field(default_factory=list)


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    transactions: list[Transaction] = Field(min_length=1, max_length=1000)


class BatchResponse(BaseModel):
    predictions: list[PredictionResponse]
    latency_ms: float


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    model_loaded: bool
    model_version: str
    uptime_s: float

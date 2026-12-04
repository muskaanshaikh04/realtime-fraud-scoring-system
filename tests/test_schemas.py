"""Schema validation - runs without data or a trained model."""
import pytest
from pydantic import ValidationError

from serving.schemas import PredictionResponse, Transaction

VALID = {
    "transaction_id": "tx-1", "step": 650, "type": "TRANSFER", "amount": 181000.0,
    "oldbalanceOrg": 181000.0, "newbalanceOrig": 0.0, "oldbalanceDest": 0.0, "newbalanceDest": 0.0,
}


def test_valid_transaction_parses():
    assert Transaction(**VALID).amount == 181000.0


def test_int_amount_is_accepted_as_float():
    assert Transaction(**{**VALID, "amount": 500}).amount == 500.0


@pytest.mark.parametrize("field", list(VALID))
def test_every_field_is_required(field):
    with pytest.raises(ValidationError):
        Transaction(**{k: v for k, v in VALID.items() if k != field})


@pytest.mark.parametrize("bad", [
    {"amount": -500},
    {"amount": 0},
    {"oldbalanceOrg": -1.0},
    {"type": "PAYMENT"},
    {"type": "transfer"},
    {"amount": "500"},            # strict: no string -> number coercion
    {"amount": "abc"},
    {"step": 0},
    {"step": 10_001},
    {"step": 5.5},
    {"amount": float("nan")},
    {"amount": float("inf")},
    {"transaction_id": ""},
])
def test_invalid_values_rejected(bad):
    with pytest.raises(ValidationError):
        Transaction(**{**VALID, **bad})


def test_extra_field_rejected():
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        Transaction(**{**VALID, "isFlaggedFraud": 1})


def test_response_score_bounds():
    with pytest.raises(ValidationError):
        PredictionResponse(transaction_id="x", fraud_score=1.5, decision="BLOCK", model_version="v",
                           fallback_used=False, latency_ms=1.0)

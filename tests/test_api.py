import pytest
from fastapi.testclient import TestClient

import serving.app as app_module
from serving.app import ModelState, app

MODEL_PRESENT = app_module._default_paths()[0].exists()
needs_model = pytest.mark.skipif(not MODEL_PRESENT, reason="artifact missing - run `python -m src.train`")

VALID = {
    "transaction_id": "tx-1", "step": 650, "type": "TRANSFER", "amount": 181000.0,
    "oldbalanceOrg": 181000.0, "newbalanceOrig": 0.0, "oldbalanceDest": 0.0, "newbalanceDest": 0.0,
}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:  # `with` runs the lifespan -> model loaded once
        yield c


class BrokenPipeline:
    def predict_proba(self, X):
        raise RuntimeError("simulated model failure")


@pytest.fixture
def broken_model(client):
    """Swap in a pipeline whose predict_proba raises; restore afterwards."""
    state = client.app.state.model
    original = state.pipeline
    state.pipeline = BrokenPipeline()
    yield
    state.pipeline = original


@pytest.fixture
def no_model(client):
    """Simulate a failed load at startup (model missing)."""
    original = client.app.state.model
    client.app.state.model = ModelState(pipeline=None, metadata={})
    yield
    client.app.state.model = original


# --- 422 cases ---------------------------------------------------------------------------
@pytest.mark.parametrize("payload, case", [
    ({k: v for k, v in VALID.items() if k != "amount"}, "missing field"),
    ({**VALID, "oldbalanceDest": None}, "null value"),
    ({**VALID, "amount": -500}, "negative amount"),
    ({**VALID, "type": "PAYMENT"}, "unknown type"),
    ({**VALID, "amount": "lots"}, "string instead of number"),
    ({**VALID, "isFlaggedFraud": 1}, "extra field"),
])
def test_malformed_input_returns_422(client, payload, case):
    r = client.post("/predict", json=payload)
    assert r.status_code == 422, case
    assert "detail" in r.json()


def test_invalid_json_body_returns_422(client):
    r = client.post("/predict", content=b"{not json", headers={"Content-Type": "application/json"})
    assert r.status_code == 422


# --- happy path + OOD -----------------------------------------------------------------------
@needs_model
def test_valid_request_scored(client):
    r = client.post("/predict", json=VALID)
    assert r.status_code == 200
    body = r.json()
    assert body["transaction_id"] == "tx-1"
    assert 0 <= body["fraud_score"] <= 1
    assert body["decision"] in {"APPROVE", "REVIEW", "BLOCK"}
    assert body["fallback_used"] is False
    assert body["latency_ms"] > 0
    assert float(r.headers["X-Process-Time-ms"]) > 0


@needs_model
def test_extreme_amount_scored_with_warning(client):
    r = client.post("/predict", json={**VALID, "amount": 1e12, "oldbalanceOrg": 1e12})
    assert r.status_code == 200
    body = r.json()
    assert body["fallback_used"] is False
    assert "amount_out_of_training_range" in body["warnings"]


@needs_model
def test_obvious_fraud_pattern_is_not_approved(client):
    # Origin fully drained, destination balance does not move - the classic PaySim fraud signature.
    r = client.post("/predict", json={**VALID, "amount": 500000.0, "oldbalanceOrg": 500000.0})
    assert r.json()["decision"] in {"REVIEW", "BLOCK"}


# --- fallback ---------------------------------------------------------------------------------
def test_model_exception_falls_back_to_review(client, broken_model):
    r = client.post("/predict", json=VALID)
    assert r.status_code == 200
    body = r.json()
    assert body["fallback_used"] is True
    assert body["decision"] == "REVIEW"
    assert body["model_version"] == "rule-fallback"


def test_missing_model_falls_back_and_health_reports_it(client, no_model):
    r = client.post("/predict", json={**VALID, "amount": 10.0, "oldbalanceOrg": 10.0})
    assert r.status_code == 200
    assert r.json()["fallback_used"] is True
    assert r.json()["decision"] == "REVIEW"  # never auto-APPROVE when blind, even if the rule says legit
    h = client.get("/health").json()
    assert h["model_loaded"] is False
    assert h["status"] == "degraded"


def test_startup_with_bad_model_path_does_not_crash(client, monkeypatch, tmp_path):
    original = app.state.model  # this test re-runs startup on the shared app; restore afterwards
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "does_not_exist.joblib"))
    try:
        with TestClient(app) as c:
            assert c.get("/health").json()["model_loaded"] is False
            assert c.post("/predict", json=VALID).json()["fallback_used"] is True
    finally:
        app.state.model = original


# --- health + batch ---------------------------------------------------------------------------
def test_health_fields(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert set(body) == {"status", "model_loaded", "model_version", "uptime_s"}
    assert body["model_loaded"] is MODEL_PRESENT


@needs_model
def test_batch_matches_single(client):
    txs = [VALID, {**VALID, "transaction_id": "tx-2", "type": "CASH_OUT", "amount": 50.0, "oldbalanceOrg": 1000.0,
                   "newbalanceOrig": 950.0, "oldbalanceDest": 10.0, "newbalanceDest": 60.0}]
    batch = client.post("/predict/batch", json={"transactions": txs}).json()["predictions"]
    for tx, pred in zip(txs, batch):
        single = client.post("/predict", json=tx).json()
        assert pred["fraud_score"] == pytest.approx(single["fraud_score"])
        assert pred["decision"] == single["decision"]

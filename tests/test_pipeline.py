import json

import joblib
import numpy as np
import pandas as pd
import pytest

from src.config import load_config, resolve_path
from src.drift_stats import bin_proportions, psi, quantile_cut_points
from src.rules import heuristic_flag

CFG = load_config()
MODEL = resolve_path(CFG["paths"]["model_file"])
META = resolve_path(CFG["paths"]["metadata_file"])

needs_model = pytest.mark.skipif(not MODEL.exists(), reason="artifact missing - run `python -m src.train`")

ROWS = pd.DataFrame([
    {"step": 10, "type": "TRANSFER", "amount": 181.0, "oldbalanceOrg": 181.0, "newbalanceOrig": 0.0,
     "oldbalanceDest": 0.0, "newbalanceDest": 0.0},
    {"step": 400, "type": "CASH_OUT", "amount": 229133.94, "oldbalanceOrg": 15325.0, "newbalanceOrig": 0.0,
     "oldbalanceDest": 5083.0, "newbalanceDest": 51513.44},
    {"step": 700, "type": "TRANSFER", "amount": 1e7, "oldbalanceOrg": 2e7, "newbalanceOrig": 1e7,
     "oldbalanceDest": 0.0, "newbalanceDest": 1e7},
])


@pytest.fixture(scope="module")
def pipe():
    return joblib.load(MODEL)


@needs_model
def test_predict_proba_shape_and_range(pipe):
    proba = pipe.predict_proba(ROWS)
    assert proba.shape == (len(ROWS), 2)
    assert np.all((proba >= 0) & (proba <= 1))
    assert np.allclose(proba.sum(axis=1), 1.0)


@needs_model
def test_predictions_are_deterministic(pipe):
    assert np.array_equal(pipe.predict_proba(ROWS), pipe.predict_proba(ROWS))


@needs_model
def test_single_row_works(pipe):
    assert pipe.predict_proba(ROWS.iloc[[0]]).shape == (1, 2)


@needs_model
def test_metadata_thresholds_ordered():
    meta = json.loads(META.read_text(encoding="utf-8"))
    t = meta["thresholds"]
    assert 0 <= t["review"] <= t["block"] <= 1
    assert "isFlaggedFraud" in meta["excluded_columns"]
    assert "isFlaggedFraud" not in meta["features"]["numeric"]


def test_heuristic_rule_scalar_and_vector():
    assert heuristic_flag(300_000, 0, 300_000, 200_000) == 1
    assert heuristic_flag(0, 0, 300_000, 200_000) == 0          # account was already empty
    assert heuristic_flag(300_000, 10, 300_000, 200_000) == 0   # not fully drained
    assert list(heuristic_flag([1, 1], [0, 0], [1e6, 1], 200_000)) == [1, 0]


def test_psi_identical_is_zero_and_shift_is_positive():
    rng = np.random.default_rng(0)
    base = rng.normal(size=10_000)
    cuts = quantile_cut_points(base, 10)
    e = bin_proportions(base, cuts)
    assert psi(e, e) == pytest.approx(0.0)
    assert psi(e, bin_proportions(base + 1.0, cuts)) > 0.25


def test_binary_feature_bins_split_zeros_and_ones():
    v = np.array([0] * 90 + [1] * 10)
    cuts = quantile_cut_points(v, 10)
    assert bin_proportions(v, cuts) == pytest.approx([0.9, 0.1])


@needs_model
def test_pipeline_survives_unseen_category_and_missing_values(pipe):
    """Defence in depth: even if the schema is bypassed, the pipeline must not crash.

    The one-hot encoder ignores unseen categories; the median imputer (fitted on train) fills NaNs.
    """
    bad = ROWS.iloc[[0, 0, 0]].copy().reset_index(drop=True)
    bad.loc[0, "type"] = "PAYMENT"
    bad.loc[1, "oldbalanceDest"] = np.nan
    bad.loc[2, "amount"] = np.nan
    proba = pipe.predict_proba(bad)[:, 1]
    assert np.all((proba >= 0) & (proba <= 1))

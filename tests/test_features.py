"""Feature formulas checked against a hand-calculated row."""
import math

import pandas as pd
import pytest

from src.features import OUTPUT_FEATURES, FraudFeatureEngineer


@pytest.fixture
def row() -> pd.DataFrame:
    # Classic fraud pattern: origin drained, destination balance does not move.
    return pd.DataFrame([{
        "step": 50, "type": "TRANSFER", "amount": 1000.0,
        "oldbalanceOrg": 1000.0, "newbalanceOrig": 0.0,
        "oldbalanceDest": 0.0, "newbalanceDest": 0.0,
    }])


def test_feature_values(row):
    out = FraudFeatureEngineer().fit_transform(row).iloc[0]
    assert out["type"] == "TRANSFER"
    assert out["amount"] == 1000.0
    assert out["log_amount"] == pytest.approx(math.log1p(1000.0))
    assert out["hour_of_day"] == 50 % 24 == 2
    assert out["errorBalanceOrig"] == 0.0 + 1000.0 - 1000.0      # new + amount - old
    assert out["errorBalanceDest"] == 0.0 + 1000.0 - 0.0         # old + amount - new
    assert out["orig_emptied"] == 1


def test_output_columns_and_order(row):
    assert list(FraudFeatureEngineer().fit_transform(row).columns) == OUTPUT_FEATURES


def test_not_emptied_when_balance_remains(row):
    row.loc[0, "newbalanceOrig"] = 10.0
    assert FraudFeatureEngineer().fit_transform(row).iloc[0]["orig_emptied"] == 0


def test_extra_columns_are_ignored(row):
    row["isFraud"] = 1  # the target must never pass through as a feature
    assert "isFraud" not in FraudFeatureEngineer().fit_transform(row).columns


def test_missing_column_raises(row):
    with pytest.raises(ValueError, match="amount"):
        FraudFeatureEngineer().fit_transform(row.drop(columns=["amount"]))

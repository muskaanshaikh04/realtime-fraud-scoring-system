"""Feature engineering as a scikit-learn transformer."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

# Raw columns a request / CSV row must provide.
RAW_INPUT_COLUMNS: list[str] = [
    "step", "type", "amount",
    "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest",
]

CATEGORICAL_FEATURES: list[str] = ["type"]

NUMERIC_FEATURES: list[str] = [
    "amount",
    "log_amount",
    "hour_of_day",
    "errorBalanceOrig",
    "errorBalanceDest",
    "orig_emptied",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
]

OUTPUT_FEATURES: list[str] = CATEGORICAL_FEATURES + NUMERIC_FEATURES


class FraudFeatureEngineer(BaseEstimator, TransformerMixin):
    """Derive model features from raw PaySim columns.

    Stateless: `fit` learns nothing, so it cannot leak information from validation/test.
    Output is a DataFrame with `OUTPUT_FEATURES` columns, ready for a ColumnTransformer.
    """

    def fit(self, X: pd.DataFrame, y=None) -> "FraudFeatureEngineer":
        missing = set(RAW_INPUT_COLUMNS) - set(X.columns)
        if missing:
            raise ValueError(f"Missing required input columns: {sorted(missing)}")
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        missing = set(RAW_INPUT_COLUMNS) - set(X.columns)
        if missing:
            raise ValueError(f"Missing required input columns: {sorted(missing)}")

        # Work on NumPy arrays and build the DataFrame ONCE at the end: assigning columns one by one
        # costs ~2 ms each in pandas, which dominated single-request latency (~20 ms -> ~1 ms).
        def col(name: str) -> np.ndarray:
            return X[name].to_numpy(dtype="float64")

        amount = col("amount")
        old_org, new_org = col("oldbalanceOrg"), col("newbalanceOrig")
        old_dest, new_dest = col("oldbalanceDest"), col("newbalanceDest")

        features = {
            "type": X["type"].astype(str).to_numpy(dtype=object),
            "amount": amount,
            # Amounts are heavily right-skewed; log1p compresses the range (helps LogisticRegression).
            "log_amount": np.log1p(np.clip(amount, 0, None)),
            # 1 step = 1 hour, so step % 24 is the hour of the (simulated) day.
            "hour_of_day": X["step"].to_numpy(dtype="int64") % 24,
            # Balance inconsistencies: in a clean ledger both should be 0.
            "errorBalanceOrig": new_org + amount - old_org,
            "errorBalanceDest": old_dest + amount - new_dest,
            # Fraudsters typically drain the whole origin account.
            "orig_emptied": (new_org == 0).astype("int64"),
            "oldbalanceOrg": old_org,
            "newbalanceOrig": new_org,
            "oldbalanceDest": old_dest,
            "newbalanceDest": new_dest,
        }
        return pd.DataFrame(features, index=X.index, columns=OUTPUT_FEATURES)

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        return np.array(OUTPUT_FEATURES, dtype=object)

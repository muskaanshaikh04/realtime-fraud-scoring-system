"""Rule-based baselines. Rule B is also the API fallback when the model is unavailable.

Kept in one module so the offline evaluation and the serving fallback use *the same* rule;
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def heuristic_flag(oldbalance_org, newbalance_orig, amount, amount_threshold: float):
    """Rule B: a non-empty origin account is fully drained AND the amount is large.

    Works on scalars (one API request) and on arrays/Series (offline evaluation).
    Returns 1/0 (int or int array).

    Why `oldbalanceOrg > 0`: in PaySim ~90% of *legitimate* TRANSFER/CASH_OUT rows also end at
    a zero origin balance because the account started at zero; requiring a non-empty starting
    balance doubles the rule's precision at the same recall (checked on TRAIN only).
    """
    old = np.asarray(oldbalance_org, dtype="float64")
    new = np.asarray(newbalance_orig, dtype="float64")
    amt = np.asarray(amount, dtype="float64")
    flag = ((old > 0) & (new == 0) & (amt > amount_threshold)).astype("int64")
    return int(flag) if flag.ndim == 0 else flag


def heuristic_flag_df(df: pd.DataFrame, amount_threshold: float) -> np.ndarray:
    """Convenience wrapper for a DataFrame of raw PaySim columns."""
    return heuristic_flag(df["oldbalanceOrg"], df["newbalanceOrig"], df["amount"], amount_threshold)


def is_flagged_fraud(df: pd.DataFrame) -> np.ndarray:
    """Rule A: the simulator's own flag (TRANSFER > 200k). Used ONLY as a baseline, never as a feature."""
    return df["isFlaggedFraud"].to_numpy(dtype="int64")

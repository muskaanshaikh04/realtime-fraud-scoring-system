"""Binning + PSI helpers shared by training (to build baseline_stats.json) and src.monitor.

Sharing one implementation guarantees the live distribution is bucketed with exactly the same
cut points that were used for the training baseline.
"""
from __future__ import annotations

import numpy as np


def quantile_cut_points(values: np.ndarray, n_bins: int) -> list[float]:
    """Inner bin edges at the training quantiles (outer edges are -inf/+inf implicitly).

    Duplicate quantiles are collapsed, so a binary feature (e.g. orig_emptied) ends up
    with 1 cut point = 2 bins instead of 10 empty ones.
    """
    # method="lower" keeps every cut point on an observed value; interpolated quantiles would invent
    # a cut at e.g. 0.1 for a 0/1 feature and create a spurious third bin.
    qs = np.quantile(np.asarray(values, dtype="float64"), np.linspace(0, 1, n_bins + 1)[1:-1], method="lower")
    return [float(x) for x in np.unique(qs)]


def bin_proportions(values: np.ndarray, cut_points: list[float]) -> list[float]:
    """Share of values falling in each bin defined by `cut_points` (len = len(cut_points) + 1).

    Bins are right-closed: bin i holds cut[i-1] < x <= cut[i]. Right-closed matters for
    point masses: with a binary 0/1 feature the cut point is 0, so all zeros land in bin 0 and
    all ones in bin 1. (Left-closed bins would lump both values together.)
    """
    idx = np.searchsorted(np.asarray(cut_points), np.asarray(values, dtype="float64"), side="left")
    counts = np.bincount(idx, minlength=len(cut_points) + 1)
    return (counts / max(counts.sum(), 1)).tolist()


def psi(expected: list[float], actual: list[float], epsilon: float = 1e-6) -> float:
    """Population Stability Index = sum((a - e) * ln(a / e)). Epsilon avoids log(0)."""
    e = np.clip(np.asarray(expected, dtype="float64"), epsilon, None)
    a = np.clip(np.asarray(actual, dtype="float64"), epsilon, None)
    return float(np.sum((a - e) * np.log(a / e)))

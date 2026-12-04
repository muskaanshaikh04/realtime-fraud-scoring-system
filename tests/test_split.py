"""The time-based split must never overlap: no row from the future may leak into an earlier split."""
import pandas as pd
import pytest

from src.config import load_config, resolve_path
from src.data_pipeline import SPLIT_NAMES, sample_train_legit, time_split, validate_split_bounds


def _toy_frame() -> pd.DataFrame:
    steps = list(range(1, 744))
    return pd.DataFrame({"step": steps, "isFraud": [i % 50 == 0 for i in steps]}).astype({"isFraud": "int8"})


def test_config_bounds_are_chronological_and_disjoint():
    validate_split_bounds(load_config()["split"])  # raises on overlap


def test_split_has_no_step_overlap_and_is_ordered():
    splits = time_split(_toy_frame(), load_config()["split"])
    ranges = [(splits[n]["step"].min(), splits[n]["step"].max()) for n in SPLIT_NAMES]
    for (_, prev_max), (next_min, _) in zip(ranges, ranges[1:]):
        assert prev_max < next_min
    # Every row lands in exactly one split.
    assert sum(len(s) for s in splits.values()) == 743


def test_overlapping_bounds_are_rejected():
    with pytest.raises(ValueError):
        validate_split_bounds({"train": [1, 500], "validation": [500, 600], "test": [601, 743]})


def test_sampling_keeps_all_fraud_and_only_touches_legit():
    train = _toy_frame()
    sampled = sample_train_legit(train, 0.5, seed=42)
    assert sampled["isFraud"].sum() == train["isFraud"].sum()
    assert len(sampled) < len(train)
    assert sampled["step"].is_monotonic_increasing


def test_saved_parquet_splits_do_not_overlap():
    """Checks the real processed data if Phase 1 has been run; otherwise skipped."""
    d = resolve_path(load_config()["paths"]["processed_dir"])
    paths = [d / f"{n}.parquet" for n in SPLIT_NAMES]
    if not all(p.exists() for p in paths):
        pytest.skip("processed splits not found - run `python -m src.data_pipeline`")
    steps = [pd.read_parquet(p, columns=["step"])["step"] for p in paths]
    for a, b in zip(steps, steps[1:]):
        assert a.max() < b.min()

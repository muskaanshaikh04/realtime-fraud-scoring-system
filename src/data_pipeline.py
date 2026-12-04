"""Phase 1 - ingest PaySim, filter to TRANSFER/CASH_OUT, split by time, save parquet + split summary.

Usage:
    python -m src.data_pipeline                    # full data
    python -m src.data_pipeline --sample-frac 0.3  # keep 30% of LEGIT train rows (val/test untouched)

Why a time-based split (not random): a random split lets the model train on transactions from the
future relative to the ones it is evaluated on (point-in-time / look-ahead leakage). In production
the model only ever scores transactions that happen *after* its training data.
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import pandas as pd

from src.config import load_config, resolve_path, set_global_seed

logger = logging.getLogger(__name__)

# Explicit dtypes: faster parsing and ~half the memory of pandas' defaults.
CSV_DTYPES = {
    "step": "int16",
    "type": "category",
    "amount": "float64",
    "oldbalanceOrg": "float64",
    "newbalanceOrig": "float64",
    "oldbalanceDest": "float64",
    "newbalanceDest": "float64",
    "isFraud": "int8",
    "isFlaggedFraud": "int8",
}
# nameOrig / nameDest are deliberately NOT loaded: high-cardinality IDs would let the model
# memorise accounts instead of learning patterns, and they are not needed anywhere downstream.
USECOLS = list(CSV_DTYPES)

SPLIT_NAMES = ("train", "validation", "test")


def load_raw(csv_path: Path) -> pd.DataFrame:
    """Read the PaySim CSV (without account-ID columns)."""
    logger.info("Reading %s ...", csv_path)
    df = pd.read_csv(csv_path, usecols=USECOLS, dtype=CSV_DTYPES)
    logger.info("Loaded %s rows", f"{len(df):,}")
    return df


def fraud_by_type(df: pd.DataFrame) -> pd.DataFrame:
    """Rows and fraud counts per transaction type - evidence for the TRANSFER/CASH_OUT filter."""
    g = df.groupby("type", observed=True)["isFraud"].agg(rows="size", frauds="sum")
    g["fraud_rate"] = g["frauds"] / g["rows"]
    return g.sort_values("frauds", ascending=False)


def filter_types(df: pd.DataFrame, keep_types: list[str]) -> pd.DataFrame:
    """Keep only the transaction types in which fraud occurs."""
    out = df[df["type"].isin(keep_types)].copy()
    out["type"] = out["type"].astype(str)  # drop unused categories
    return out.reset_index(drop=True)


def time_split(df: pd.DataFrame, bounds: dict[str, list[int]]) -> dict[str, pd.DataFrame]:
    """Split on `step` using inclusive [start, end] ranges from config. No shuffling."""
    validate_split_bounds(bounds)
    splits = {}
    for name in SPLIT_NAMES:
        lo, hi = bounds[name]
        splits[name] = df[(df["step"] >= lo) & (df["step"] <= hi)].reset_index(drop=True)
    return splits


def validate_split_bounds(bounds: dict[str, list[int]]) -> None:
    """Fail loudly if the configured ranges overlap or are out of chronological order."""
    prev_hi = 0
    for name in SPLIT_NAMES:
        lo, hi = bounds[name]
        if lo > hi:
            raise ValueError(f"Split '{name}' has start {lo} > end {hi}")
        if lo <= prev_hi:
            raise ValueError(f"Split '{name}' starts at {lo}, overlapping/before previous end {prev_hi}")
        prev_hi = hi


def sample_train_legit(train: pd.DataFrame, frac: float, seed: int) -> pd.DataFrame:
    """Optionally down-sample LEGIT rows in train only (all frauds kept). Never applied to val/test."""
    if frac >= 1.0:
        return train
    fraud = train[train["isFraud"] == 1]
    legit = train[train["isFraud"] == 0].sample(frac=frac, random_state=seed)
    # Re-sort by step so the split stays chronologically ordered.
    return pd.concat([fraud, legit]).sort_values("step", kind="stable").reset_index(drop=True)


def summarise_splits(splits: dict[str, pd.DataFrame]) -> list[dict]:
    """Rows, frauds and fraud rate per split (+ step/day ranges)."""
    rows = []
    for name, d in splits.items():
        n, f = len(d), int(d["isFraud"].sum())
        rows.append({
            "split": name,
            "step_min": int(d["step"].min()),
            "step_max": int(d["step"].max()),
            "day_min": round(int(d["step"].min()) / 24, 1),
            "day_max": round(int(d["step"].max()) / 24, 1),
            "rows": n,
            "frauds": f,
            "fraud_rate_pct": round(100 * f / n, 4) if n else 0.0,
        })
    return rows


def write_summary(summary: list[dict], by_type: pd.DataFrame, meta: dict, metrics_dir: Path) -> None:
    """Save split summary as JSON (machine-readable) and Markdown (report-ready)."""
    metrics_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        **meta,
        "splits": summary,
        "fraud_by_type_before_filter": [
            {"type": t, "rows": int(r.rows), "frauds": int(r.frauds), "fraud_rate_pct": round(100 * r.fraud_rate, 4)}
            for t, r in by_type.iterrows()
        ],
    }
    (metrics_dir / "split_summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    lines = [
        "# Split summary (time-based on `step`)",
        "",
        f"Source rows: {meta['raw_rows']:,} -> after TRANSFER/CASH_OUT filter: {meta['filtered_rows']:,}",
        f"Train legit sample_frac: {meta['sample_frac']}",
        "",
        "| Split | Steps | Days | Rows | Frauds | Fraud rate (%) |",
        "|---|---|---|---:|---:|---:|",
    ]
    for r in summary:
        lines.append(
            f"| {r['split']} | {r['step_min']}-{r['step_max']} | {r['day_min']}-{r['day_max']} "
            f"| {r['rows']:,} | {r['frauds']:,} | {r['fraud_rate_pct']:.4f} |"
        )
    lines += ["", "## Fraud by transaction type (before filter)", "",
              "| Type | Rows | Frauds | Fraud rate (%) |", "|---|---:|---:|---:|"]
    for t, r in by_type.iterrows():
        lines.append(f"| {t} | {int(r.rows):,} | {int(r.frauds):,} | {100 * r.fraud_rate:.4f} |")
    (metrics_dir / "split_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(sample_frac: float | None = None) -> dict[str, pd.DataFrame]:
    """Full Phase 1 pipeline. Returns the splits (also saved to parquet)."""
    cfg = load_config()
    seed = set_global_seed(cfg["seed"])
    frac = cfg["data"]["sample_frac"] if sample_frac is None else sample_frac
    if not 0 < frac <= 1:
        raise ValueError("sample_frac must be in (0, 1]")

    raw = load_raw(resolve_path(cfg["paths"]["raw_csv"]))
    by_type = fraud_by_type(raw)

    keep = cfg["data"]["keep_types"]
    frauds_outside = int(by_type.loc[~by_type.index.isin(keep), "frauds"].sum())
    print("\nFraud by transaction type (full dataset):")
    print(by_type.to_string())
    print(f"-> Frauds outside {keep}: {frauds_outside} (filter loses no fraud: {frauds_outside == 0})")

    df = filter_types(raw, keep)
    raw_rows = len(raw)
    del raw  # free ~400 MB before splitting

    splits = time_split(df, cfg["split"])
    splits["train"] = sample_train_legit(splits["train"], frac, seed)

    out_dir = resolve_path(cfg["paths"]["processed_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, d in splits.items():
        d.to_parquet(out_dir / f"{name}.parquet", index=False)
    logger.info("Saved parquet splits to %s", out_dir)

    summary = summarise_splits(splits)
    write_summary(
        summary, by_type,
        {"raw_rows": raw_rows, "filtered_rows": len(df), "keep_types": keep,
         "split_bounds": cfg["split"], "sample_frac": frac, "frauds_outside_keep_types": frauds_outside},
        resolve_path(cfg["paths"]["metrics_dir"]),
    )

    print("\nTime-based split:")
    print(pd.DataFrame(summary).to_string(index=False))
    return splits


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest PaySim, filter, time-split and save parquet.")
    parser.add_argument("--sample-frac", type=float, default=None,
                        help="Fraction of LEGIT train rows to keep (default: data.sample_frac in config).")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    run(args.sample_frac)


if __name__ == "__main__":
    main()

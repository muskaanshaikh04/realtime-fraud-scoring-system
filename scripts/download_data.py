"""Verify that the PaySim CSV is present in data/raw/.

The dataset is NOT downloaded automatically: it is ~500 MB and distributed under Kaggle's terms,
so it is placed manually and never committed to git. This script only checks that it is there
and looks like the right file, and otherwise prints instructions.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running as a plain script from the repo root (python scripts/download_data.py).
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config, resolve_path  # noqa: E402

EXPECTED_COLUMNS = [
    "step", "type", "amount", "nameOrig", "oldbalanceOrg", "newbalanceOrig",
    "nameDest", "oldbalanceDest", "newbalanceDest", "isFraud", "isFlaggedFraud",
]

INSTRUCTIONS = """
PaySim CSV not found at:
    {path}

How to get it:
  1. Open https://www.kaggle.com/datasets/ealaxi/paysim1
     ("Synthetic Financial Datasets For Fraud Detection").
  2. Download and unzip the archive.
  3. Place the file  PS_20174392719_1491204439457_log.csv  in  data/raw/
     (or set paths.raw_csv in config.yaml to where you saved it).
  4. Re-run:  python scripts/download_data.py
"""


def verify(path: Path) -> bool:
    """Return True if the file exists and its header matches the PaySim schema."""
    if not path.exists():
        print(INSTRUCTIONS.format(path=path))
        return False

    with open(path, "r", encoding="utf-8") as f:
        header = f.readline().strip().split(",")

    if header != EXPECTED_COLUMNS:
        print(f"[FAIL] Found {path.name}, but the header does not match PaySim.")
        print(f"       expected: {EXPECTED_COLUMNS}")
        print(f"       found:    {header}")
        return False

    size_mb = path.stat().st_size / 1e6
    print(f"[OK] PaySim CSV found: {path}")
    print(f"     size: {size_mb:,.1f} MB | columns: {len(header)} (header matches expected schema)")
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify the PaySim CSV is present in data/raw/.")
    parser.add_argument("--path", type=str, default=None,
                        help="Path to the CSV (default: paths.raw_csv from config.yaml).")
    args = parser.parse_args()

    path = resolve_path(args.path or load_config()["paths"]["raw_csv"])
    sys.exit(0 if verify(path) else 1)


if __name__ == "__main__":
    main()

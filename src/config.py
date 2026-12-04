"""Load `config.yaml` once and expose it as a plain dict.
"""
from __future__ import annotations

import random
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import yaml

# Repo root = parent of the `src/` folder. Paths in config.yaml are relative to this.
ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = ROOT / "config.yaml"


@lru_cache(maxsize=None)
def load_config(path: str | Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Read the YAML config. Cached so repeated calls are free."""
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_path(relative: str | Path) -> Path:
    """Turn a repo-relative path from the config into an absolute path."""
    p = Path(relative)
    return p if p.is_absolute() else ROOT / p


def set_global_seed(seed: int | None = None) -> int:
    """Seed Python and NumPy RNGs so every run is reproducible."""
    if seed is None:
        seed = int(load_config()["seed"])
    random.seed(seed)
    np.random.seed(seed)
    return seed

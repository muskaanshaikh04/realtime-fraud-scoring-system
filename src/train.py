"""Phase 2 - train baselines, Logistic Regression and LightGBM; pick thresholds on VALIDATION; export.

Usage:
    python -m src.train

What it does (all choices on validation only; TEST is not touched here - see src.evaluate):
  1. Rule baselines A (isFlaggedFraud) and B (drained account & amount > X).
  2. Logistic Regression, class_weight="balanced", scaled features.
  3. LightGBM with scale_pos_weight = n_neg / n_pos, a few configs -> best validation PR-AUC.
  4. Ablation: best LightGBM config without the two errorBalance* features.
  5. Champion = best validation PR-AUC. BLOCK threshold = min validation cost; REVIEW = recall target.
  6. Save artifacts/fraud_pipeline.joblib, metadata.json, baseline_stats.json + metrics + figures.

Imbalance is handled with class weights + threshold tuning only (no SMOTE / oversampling):
resampling would distort the score distribution and the cost-based thresholds.
"""
from __future__ import annotations

import argparse
import json
import logging
import platform
import time
from datetime import datetime, timezone
from importlib.metadata import version
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src import evaluate as ev
from src.config import load_config, resolve_path, set_global_seed
from src.drift_stats import bin_proportions, quantile_cut_points
from src.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES, RAW_INPUT_COLUMNS, FraudFeatureEngineer

logger = logging.getLogger(__name__)

ABLATION_DROP = ["errorBalanceOrig", "errorBalanceDest"]


def build_pipeline(model, numeric_features: list[str], scale: bool) -> Pipeline:
    """features -> (one-hot type | impute [+ scale] numerics) -> model, as ONE sklearn Pipeline.

    Every learned step (imputer medians, scaler means, the model) is fitted only when
    `.fit()` is called on TRAIN; val/test/live requests only call `.predict_proba()`.
    """
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),  # robustness: NaNs never reach the model
        ("scale", StandardScaler() if scale else "passthrough"),  # trees don't need scaling
    ])
    pre = ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
            ("num", numeric, numeric_features),
        ],
        remainder="drop",
    )
    return Pipeline([("features", FraudFeatureEngineer()), ("preprocess", pre), ("model", model)])


def make_lgbm(params: dict[str, Any], scale_pos_weight: float, seed: int) -> lgb.LGBMClassifier:
    return lgb.LGBMClassifier(
        objective="binary",
        scale_pos_weight=scale_pos_weight,
        random_state=seed,
        deterministic=True,
        force_col_wise=True,
        n_jobs=-1,
        verbose=-1,
        **params,
    )


def fit_and_score(name: str, pipe: Pipeline, train: pd.DataFrame, val: pd.DataFrame) -> tuple[Pipeline, np.ndarray]:
    t0 = time.perf_counter()
    pipe.fit(train[RAW_INPUT_COLUMNS], train["isFraud"])
    score = pipe.predict_proba(val[RAW_INPUT_COLUMNS])[:, 1]
    logger.info("%s trained + scored in %.1fs", name, time.perf_counter() - t0)
    return pipe, score


def build_baseline_stats(pipe: Pipeline, train: pd.DataFrame, cfg: dict) -> dict[str, Any]:
    """Reference distributions from TRAIN for drift monitoring (PSI, KS, chi-square, score PSI)."""
    d = cfg["drift"]
    rng = np.random.default_rng(cfg["seed"])
    feats = FraudFeatureEngineer().transform(train[RAW_INPUT_COLUMNS])
    stats: dict[str, Any] = {"n_rows": len(train), "n_bins": d["n_bins"], "numeric": {}}
    for col in NUMERIC_FEATURES:
        v = feats[col].to_numpy(dtype="float64")
        cuts = quantile_cut_points(v, d["n_bins"])
        sample = rng.choice(v, size=min(d["ks_sample_size"], len(v)), replace=False)
        stats["numeric"][col] = {
            "cut_points": cuts,
            "proportions": bin_proportions(v, cuts),
            "min": float(v.min()), "max": float(v.max()), "mean": float(v.mean()),
            "ks_sample": [float(x) for x in sample],
        }
    stats["categorical"] = {"type": feats["type"].value_counts(normalize=True).sort_index().to_dict()}
    # Prediction-drift baseline: score distribution on TRAIN (labels are not needed to monitor this).
    scores = pipe.predict_proba(train[RAW_INPUT_COLUMNS])[:, 1]
    cuts = quantile_cut_points(scores, d["n_bins"])
    stats["score"] = {"cut_points": cuts, "proportions": bin_proportions(scores, cuts),
                      "mean": float(scores.mean())}
    return stats


def run() -> dict[str, Any]:
    cfg = load_config()
    seed = set_global_seed(cfg["seed"])
    paths = cfg["paths"]
    rc = cfg["cost"]["review_cost"]
    pt = cfg["thresholds"]["precision_target"]
    hx = cfg["baselines"]["heuristic_amount_threshold"]
    metrics_dir = resolve_path(paths["metrics_dir"]); figures_dir = resolve_path(paths["figures_dir"])
    metrics_dir.mkdir(parents=True, exist_ok=True); figures_dir.mkdir(parents=True, exist_ok=True)

    proc = resolve_path(paths["processed_dir"])
    train = pd.read_parquet(proc / "train.parquet")
    val = pd.read_parquet(proc / "validation.parquet")
    y_tr, y_val, amt_val = train["isFraud"].to_numpy(), val["isFraud"].to_numpy(), val["amount"].to_numpy()
    n_pos, n_neg = int(y_tr.sum()), int(len(y_tr) - y_tr.sum())
    spw = n_neg / n_pos
    logger.info("Train %s rows (%d frauds), validation %s rows (%d frauds); scale_pos_weight = %.1f",
                f"{len(train):,}", n_pos, f"{len(val):,}", int(y_val.sum()), spw)

    results: dict[str, dict[str, Any]] = {}
    scores: dict[str, np.ndarray] = {}
    curves: dict[str, pd.DataFrame] = {}
    pipes: dict[str, Pipeline] = {}

    # 1. Rule baselines (no fitting).
    for rule in ("rule_isFlaggedFraud", "rule_heuristic"):
        results[rule] = ev.rule_metrics(rule, val, hx, rc, pt)

    def record(name: str, pipe: Pipeline, s: np.ndarray, extra: dict | None = None) -> None:
        curve = ev.cost_curve(y_val, s, amt_val, rc)
        thr = ev.select_thresholds(curve, cfg["thresholds"]["review_target_recall"],
                                   cfg["thresholds"]["review_band_share"])
        results[name] = {**ev.ranking_metrics(y_val, s, pt),
                         "at_threshold": ev.threshold_metrics(y_val, s, amt_val, thr["block"], rc),
                         "thresholds": thr, **(extra or {})}
        scores[name], curves[name], pipes[name] = s, curve, pipe

    # 2. Logistic Regression.
    lr = LogisticRegression(class_weight="balanced", C=cfg["model"]["logreg"]["C"],
                            max_iter=cfg["model"]["logreg"]["max_iter"], random_state=seed)
    pipe, s = fit_and_score("logreg", build_pipeline(lr, NUMERIC_FEATURES, scale=True), train, val)
    record("logreg", pipe, s)

    # 3. LightGBM - light tuning on validation PR-AUC.
    grid_results = []
    best = None
    for i, params in enumerate(cfg["model"]["lgbm_param_grid"]):
        pipe, s = fit_and_score(f"lightgbm[{i}]", build_pipeline(make_lgbm({**cfg["model"]["lgbm_fixed_params"], **params}, spw, seed), NUMERIC_FEATURES, False),
                                train, val)
        ap = ev.ranking_metrics(y_val, s, pt)["pr_auc"]
        grid_results.append({"params": params, "val_pr_auc": ap})
        logger.info("  config %d %s -> val PR-AUC %.4f", i, params, ap)
        if best is None or ap > best[0]:
            best = (ap, params, pipe, s)
    _, best_params, pipe, s = best
    record("lightgbm", pipe, s, {"params": {**cfg["model"]["lgbm_fixed_params"], **best_params}, "grid": grid_results})

    # 4. Ablation: is performance just the (PaySim-specific) balance-error leak-like signal?
    abl_feats = [f for f in NUMERIC_FEATURES if f not in ABLATION_DROP]
    pipe, s = fit_and_score("lightgbm_no_errorBalance",
                            build_pipeline(make_lgbm({**cfg["model"]["lgbm_fixed_params"], **best_params}, spw, seed), abl_feats, False), train, val)
    record("lightgbm_no_errorBalance", pipe, s, {"dropped_features": ABLATION_DROP})

    # 5. Champion + thresholds (ablation is excluded: it is an analysis, not a candidate).
    candidates = ["logreg", "lightgbm"]
    champion = max(candidates, key=lambda n: results[n]["pr_auc"])
    thresholds = results[champion]["thresholds"]
    logger.info("Champion: %s (val PR-AUC %.4f); thresholds %s", champion, results[champion]["pr_auc"], thresholds)
    bands = ev.band_summary(y_val, scores[champion], thresholds["review"], thresholds["block"])

    # 6. Save metrics + figures.
    val_out = {"split": "validation", "split_bounds": cfg["split"], "rows": len(val), "frauds": int(y_val.sum()),
               "fraud_rate": float(y_val.mean()), "scale_pos_weight": spw, "champion": champion,
               "thresholds": thresholds, "bands": bands, "models": results}
    (metrics_dir / "validation_metrics.json").write_text(json.dumps(val_out, indent=2), encoding="utf-8")
    ev.write_model_comparison(metrics_dir)
    stale = metrics_dir / "test_metrics.json"  # a new model invalidates any old test result
    if stale.exists():
        stale.unlink()

    rule_pts = {r: (results[r]["at_threshold"]["recall"], results[r]["at_threshold"]["precision"])
                for r in ("rule_heuristic", "rule_isFlaggedFraud")}
    ev.plot_pr_curves(y_val, scores, rule_pts, {n: results[n]["pr_auc"] for n in scores},
                      "Precision-recall on VALIDATION", figures_dir / "pr_curves_validation.png")
    ev.plot_cost_curve(curves[champion], thresholds, cfg["cost"]["currency"],
                       f"Business cost vs threshold - {ev.MODEL_LABELS[champion]} (validation)",
                       figures_dir / "cost_vs_threshold_validation.png")
    ev.plot_confusion(results[champion]["at_threshold"],
                      f"VALIDATION confusion matrix at BLOCK >= {thresholds['block']:.3g}",
                      figures_dir / "confusion_matrix_validation.png")

    # 7. Artifacts.
    final = pipes[champion]
    art = resolve_path(paths["artifacts_dir"]); art.mkdir(parents=True, exist_ok=True)
    joblib.dump(final, resolve_path(paths["model_file"]))
    model_version = cfg["model"]["version"] if champion == "lightgbm" else "logreg-v1"
    raw_ranges = {c: {"min": float(train[c].min()), "max": float(train[c].max())}
                  for c in ["amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"]}
    c = results[champion]
    metadata = {
        "model_version": model_version,
        "model_name": champion,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "raw_input_columns": RAW_INPUT_COLUMNS,
        "features": {"categorical": CATEGORICAL_FEATURES, "numeric": NUMERIC_FEATURES},
        "excluded_columns": cfg["features"]["excluded"],
        "model_params": c.get("params", {}),
        "scale_pos_weight": spw,
        "thresholds": thresholds,
        "decision_rule": "score < review -> APPROVE; review <= score < block -> REVIEW; score >= block -> BLOCK",
        "fallback_rule": {"name": "rule_heuristic", "amount_threshold": hx,
                          "description": "oldbalanceOrg > 0 AND newbalanceOrig == 0 AND amount > X -> REVIEW"},
        "split_bounds": cfg["split"],
        "train_rows": len(train), "train_frauds": n_pos,
        "training_ranges": raw_ranges,
        "validation_metrics": {"pr_auc": c["pr_auc"], "roc_auc": c["roc_auc"],
                               "precision_at_block": c["at_threshold"]["precision"],
                               "recall_at_block": c["at_threshold"]["recall"],
                               "total_cost_at_block": c["at_threshold"]["total_cost"]},
        "test_metrics": None,  # filled once by `python -m src.evaluate`
        "library_versions": {"python": platform.python_version(),
                             **{p: version(p) for p in ["scikit-learn", "lightgbm", "pandas", "numpy", "joblib"]}},
        "seed": seed,
    }
    resolve_path(paths["metadata_file"]).write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    stats = build_baseline_stats(final, train, cfg)
    resolve_path(paths["baseline_stats_file"]).write_text(json.dumps(stats), encoding="utf-8")
    logger.info("Saved artifacts to %s", art)
    return val_out


def main() -> None:
    argparse.ArgumentParser(description="Train baselines, LR and LightGBM; choose thresholds on validation; "
                                        "export the pipeline and metadata.").parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    out = run()
    print("\nVALIDATION comparison (threshold = cost-minimising BLOCK for models):")
    for name, m in out["models"].items():
        t = m["at_threshold"]
        print(f"  {name:28s} PR-AUC {m['pr_auc']:.4f}  ROC-AUC {m['roc_auc']:.4f}  "
              f"P {t['precision']:.3f}  R {t['recall']:.3f}  FP {t['fp']:6d}  FN {t['fn']:5d}  "
              f"cost {t['total_cost']:>16,.0f}")
    print(f"\nChampion: {out['champion']}  thresholds: {out['thresholds']}")
    print("Bands (validation):", {b: v["count"] for b, v in out["bands"].items()})


if __name__ == "__main__":
    main()

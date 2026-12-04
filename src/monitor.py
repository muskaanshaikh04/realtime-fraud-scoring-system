"""Drift monitoring against the TRAIN baseline in artifacts/baseline_stats.json.

Usage:
    python -m src.monitor --scenario temporal    # train vs TEST split (natural drift over time)
    python -m src.monitor --scenario synthetic   # TEST with amount x1.3 and a shifted TRANSFER/CASH_OUT mix
    python -m src.monitor --scenario all

Checks (three monitoring layers: data -> prediction; system metrics live in the API logs/benchmark):
  * PSI per numeric feature, using the TRAIN quantile bins (same cut points as the baseline).
  * KS two-sample test per numeric feature (TRAIN sample vs current sample of equal size).
  * Chi-square test on the `type` category mix.
  * PSI on the predicted fraud score - prediction drift, detectable BEFORE fraud labels arrive.
  * Decision-share drift: APPROVE/REVIEW/BLOCK shares vs the validation period where the thresholds
    were set (alert if the BLOCK share doubles or halves). Quantile-binned score PSI is dominated by
    the ~99.8% near-zero scores, so it can miss changes in the tail where fraud lives - this check doesn't.
  * Performance once (delayed) labels arrive: recall / precision at BLOCK, PR-AUC.
  * Fraud rate vs train (label/prior drift) - only possible offline, because labels arrive late.

PSI reading: < 0.1 stable, 0.1-0.25 moderate, > 0.25 significant (thresholds in config.yaml).
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import chisquare, ks_2samp  # noqa: E402
from sklearn.metrics import average_precision_score  # noqa: E402

from src.config import load_config, resolve_path, set_global_seed  # noqa: E402
from src.drift_stats import bin_proportions, psi  # noqa: E402
from src.features import NUMERIC_FEATURES, RAW_INPUT_COLUMNS, FraudFeatureEngineer  # noqa: E402

logger = logging.getLogger(__name__)


# ----------------------------------------------------------------------------- scenarios
def temporal_scenario(cfg: dict) -> pd.DataFrame:
    """Natural drift: the TEST split (days 25-31) is the 'live' traffic."""
    return pd.read_parquet(resolve_path(cfg["paths"]["processed_dir"]) / "test.parquet")


def synthetic_scenario(cfg: dict, seed: int) -> pd.DataFrame:
    """Injected drift on a copy of TEST: amounts x1.3 and a different TRANSFER/CASH_OUT mix.

    The mix is changed by resampling rows per type (with replacement) to the target share while
    keeping the total row count, so only the *mix* changes, not the volume.
    """
    s = cfg["drift"]["synthetic"]
    df = temporal_scenario(cfg).copy()
    df["amount"] = df["amount"] * s["amount_multiplier"]
    n = len(df)
    n_tr = int(round(s["transfer_share"] * n))
    rng = np.random.default_rng(seed)
    parts = []
    for t, k in (("TRANSFER", n_tr), ("CASH_OUT", n - n_tr)):
        pool = df[df["type"] == t]
        parts.append(pool.iloc[rng.integers(0, len(pool), size=k)])
    return pd.concat(parts).sort_values("step", kind="stable").reset_index(drop=True)


# ----------------------------------------------------------------------------- checks
def psi_status(value: float, d: dict) -> str:
    if value > d["psi_significant"]:
        return "significant"
    if value > d["psi_moderate"]:
        return "moderate"
    return "stable"


def numeric_drift(feats: pd.DataFrame, base: dict, d: dict, rng: np.random.Generator) -> list[dict]:
    rows = []
    for col in NUMERIC_FEATURES:
        b = base["numeric"][col]
        v = feats[col].to_numpy(dtype="float64")
        p = psi(b["proportions"], bin_proportions(v, b["cut_points"]), d["epsilon"])
        # Equal-size samples: with millions of rows KS flags trivially small differences (p ~ 0).
        ref = np.asarray(b["ks_sample"])
        cur = rng.choice(v, size=min(len(ref), len(v)), replace=False)
        ks = ks_2samp(ref, cur)
        rows.append({"feature": col, "psi": p, "psi_status": psi_status(p, d), "ks_stat": float(ks.statistic),
                     "ks_pvalue": float(ks.pvalue), "ks_drift": bool(ks.pvalue < d["p_value_alpha"]),
                     "train_mean": b["mean"], "current_mean": float(v.mean())})
    return rows


def category_drift(feats: pd.DataFrame, base: dict, d: dict) -> dict[str, Any]:
    expected_p = base["categorical"]["type"]
    cats = sorted(expected_p)
    counts = feats["type"].value_counts()
    observed = np.array([counts.get(c, 0) for c in cats], dtype=float)
    expected = np.array([expected_p[c] for c in cats]) * observed.sum()
    chi = chisquare(observed, expected)
    current_p = (observed / observed.sum()).tolist()
    p = psi([expected_p[c] for c in cats], current_p, d["epsilon"])
    return {"feature": "type", "categories": cats, "train_share": [expected_p[c] for c in cats],
            "current_share": current_p, "chi2_stat": float(chi.statistic), "chi2_pvalue": float(chi.pvalue),
            "chi2_drift": bool(chi.pvalue < d["p_value_alpha"]), "psi": p, "psi_status": psi_status(p, d)}


def decision_shares(scores: np.ndarray, thresholds: dict) -> dict[str, float]:
    return {"APPROVE": float((scores < thresholds["review"]).mean()),
            "REVIEW": float(((scores >= thresholds["review"]) & (scores < thresholds["block"])).mean()),
            "BLOCK": float((scores >= thresholds["block"]).mean())}


def prediction_drift(scores: np.ndarray, base: dict, d: dict, thresholds: dict,
                     reference_shares: dict[str, float]) -> dict[str, Any]:
    b = base["score"]
    p = psi(b["proportions"], bin_proportions(scores, b["cut_points"]), d["epsilon"])
    cur = decision_shares(scores, thresholds)
    ratio = cur["BLOCK"] / max(reference_shares["BLOCK"], 1e-12)
    f = d["block_share_alert_factor"]
    return {"psi": p, "psi_status": psi_status(p, d), "train_mean_score": b["mean"],
            "current_mean_score": float(scores.mean()),
            "decision_share": cur, "reference_decision_share": reference_shares,
            "block_share_ratio": ratio, "block_share_alert": bool(ratio >= f or ratio <= 1 / f)}


def performance(y: np.ndarray, scores: np.ndarray, thresholds: dict, reference: dict) -> dict[str, Any]:
    """Needs labels - in production these arrive days later (chargebacks / investigations)."""
    block = scores >= thresholds["block"]
    flagged = scores >= thresholds["review"]
    tp = int((block & (y == 1)).sum())
    return {"pr_auc": float(average_precision_score(y, scores)),
            "recall_at_block": tp / max(int(y.sum()), 1),
            "precision_at_block": tp / max(int(block.sum()), 1),
            "recall_review_or_block": int((flagged & (y == 1)).sum()) / max(int(y.sum()), 1),
            "missed_frauds": int((~flagged & (y == 1)).sum()),
            "reference_recall_at_block": reference["recall_at_block"],
            "reference_precision_at_block": reference["precision_at_block"]}


def run_scenario(name: str, cfg: dict) -> dict[str, Any]:
    seed = set_global_seed(cfg["seed"])
    d = cfg["drift"]
    paths = cfg["paths"]
    base = json.loads(resolve_path(paths["baseline_stats_file"]).read_text(encoding="utf-8"))
    meta = json.loads(resolve_path(paths["metadata_file"]).read_text(encoding="utf-8"))
    pipe = joblib.load(resolve_path(paths["model_file"]))
    val = json.loads((resolve_path(paths["metrics_dir"]) / "validation_metrics.json").read_text(encoding="utf-8"))
    ref_shares = {k: v["share"] for k, v in val["bands"].items()}

    current = temporal_scenario(cfg) if name == "temporal" else synthetic_scenario(cfg, seed)
    feats = FraudFeatureEngineer().transform(current[RAW_INPUT_COLUMNS])
    scores = pipe.predict_proba(current[RAW_INPUT_COLUMNS])[:, 1]
    rng = np.random.default_rng(seed)

    numeric = numeric_drift(feats, base, d, rng)
    cat = category_drift(feats, base, d)
    pred = prediction_drift(scores, base, d, meta["thresholds"], ref_shares)
    perf = performance(current["isFraud"].to_numpy(), scores, meta["thresholds"], meta["validation_metrics"])
    alerts = [f"PSI {x['psi']:.2f} > {d['psi_significant']} on `{x['feature']}`"
              for x in numeric if x["psi_status"] == "significant"]
    if cat["psi_status"] == "significant":
        alerts.append(f"category mix PSI {cat['psi']:.2f} > {d['psi_significant']} (`type`)")
    if pred["psi_status"] != "stable":
        alerts.append(f"score PSI {pred['psi']:.2f} ({pred['psi_status']})")
    if pred["block_share_alert"]:
        alerts.append(f"BLOCK share x{pred['block_share_ratio']:.2f} vs validation "
                      f"({pred['reference_decision_share']['BLOCK']:.2%} -> {pred['decision_share']['BLOCK']:.2%})")
    if perf["recall_at_block"] < perf["reference_recall_at_block"] - d["recall_drop_alert"]:
        alerts.append(f"recall at BLOCK dropped {perf['reference_recall_at_block']:.2f} -> {perf['recall_at_block']:.2f} "
                      "(delayed labels)")
    out = {
        "scenario": name,
        "rows": len(current),
        "thresholds": {"psi_moderate": d["psi_moderate"], "psi_significant": d["psi_significant"],
                       "p_value_alpha": d["p_value_alpha"]},
        "numeric": numeric,
        "categorical": cat,
        "prediction": pred,
        "performance": perf,
        # Label/prior drift: only computable once (delayed) labels exist - available here offline.
        "label": {"train_fraud_rate": meta["train_frauds"] / meta["train_rows"],
                  "current_fraud_rate": float(current["isFraud"].mean())},
        "summary": {
            "n_features_significant": sum(r["psi_status"] == "significant" for r in numeric),
            "n_features_moderate": sum(r["psi_status"] == "moderate" for r in numeric),
            "n_features_ks_drift": sum(r["ks_drift"] for r in numeric),
        },
        "alerts": alerts,
    }
    if name == "synthetic":
        out["injected"] = cfg["drift"]["synthetic"]
    return out


# ----------------------------------------------------------------------------- outputs
def write_markdown(r: dict, path: Path) -> None:
    t = r["thresholds"]
    c, p, lab = r["categorical"], r["prediction"], r["label"]
    title = {"temporal": "Temporal drift - TRAIN (steps 1-500) vs TEST (steps 601-743)",
             "synthetic": "Synthetic drift - TEST with injected shift vs TRAIN"}[r["scenario"]]
    lines = [f"# {title}", "",
             f"Rows scored: {r['rows']:,}. PSI: < {t['psi_moderate']} stable, {t['psi_moderate']}-{t['psi_significant']} "
             f"moderate, > {t['psi_significant']} significant. KS / chi-square drift if p < {t['p_value_alpha']}.", ""]
    if "injected" in r:
        inj = r["injected"]
        lines += [f"Injected: `amount × {inj['amount_multiplier']}`, TRANSFER share set to {inj['transfer_share']:.0%}.", ""]
    lines += ["## Data drift - numeric features", "",
              "| Feature | PSI | Status | KS stat | KS p-value | KS drift | Train mean | Current mean |",
              "|---|---:|---|---:|---:|---|---:|---:|"]
    for x in sorted(r["numeric"], key=lambda x: -x["psi"]):
        lines.append(f"| {x['feature']} | {x['psi']:.4f} | {x['psi_status']} | {x['ks_stat']:.4f} | {x['ks_pvalue']:.2e} "
                     f"| {'yes' if x['ks_drift'] else 'no'} | {x['train_mean']:,.2f} | {x['current_mean']:,.2f} |")
    lines += ["", "## Data drift - category mix (`type`)", "",
              "| Category | Train share | Current share |", "|---|---:|---:|"]
    lines += [f"| {k} | {a:.2%} | {b:.2%} |" for k, a, b in zip(c["categories"], c["train_share"], c["current_share"])]
    lines += ["", f"Chi-square = {c['chi2_stat']:,.1f}, p = {c['chi2_pvalue']:.2e} -> "
                  f"{'**drift**' if c['chi2_drift'] else 'no drift'}; PSI = {c['psi']:.4f} ({c['psi_status']}).",
              "", "## Prediction drift (no labels needed)", "",
              f"Score PSI = **{p['psi']:.4f} ({p['psi_status']})**. Mean score: train {p['train_mean_score']:.5f} -> "
              f"current {p['current_mean_score']:.5f}.", "",
              "| Decision | Validation (reference) | Current |", "|---|---:|---:|"]
    lines += [f"| {k} | {p['reference_decision_share'][k]:.2%} | {v:.2%} |" for k, v in p["decision_share"].items()]
    lines += ["", f"BLOCK share ratio ×{p['block_share_ratio']:.2f} -> "
                  f"{'**ALERT**' if p['block_share_alert'] else 'ok'} (alert if ≥ ×2 or ≤ ×0.5)."]
    perf = r["performance"]
    lines += ["", "## Performance (needs delayed labels)", "",
              "| Metric | Validation (reference) | Current |", "|---|---:|---:|",
              f"| Recall at BLOCK | {perf['reference_recall_at_block']:.4f} | {perf['recall_at_block']:.4f} |",
              f"| Precision at BLOCK | {perf['reference_precision_at_block']:.4f} | {perf['precision_at_block']:.4f} |",
              f"| Recall at REVIEW or BLOCK | – | {perf['recall_review_or_block']:.4f} |",
              f"| Frauds APPROVED (missed) | – | {perf['missed_frauds']:,} |",
              f"| PR-AUC | – | {perf['pr_auc']:.4f} |"]
    lines += ["", "## Label / prior drift (needs delayed labels)", "",
              f"Fraud rate: train {lab['train_fraud_rate']:.3%} -> current {lab['current_fraud_rate']:.3%} "
              f"(×{lab['current_fraud_rate'] / lab['train_fraud_rate']:.1f}).", "",
              "## Summary", "",
              f"Numeric features with significant PSI: {r['summary']['n_features_significant']}, moderate: "
              f"{r['summary']['n_features_moderate']}, KS drift: {r['summary']['n_features_ks_drift']} "
              f"of {len(r['numeric'])}.", "", "### Alerts", ""]
    lines += [f"- {a}" for a in r["alerts"]] or ["- none"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_psi(r: dict, path: Path) -> None:
    """Horizontal bars of PSI per feature (+ type mix and score), with the two threshold lines."""
    items = [(x["feature"], x["psi"]) for x in r["numeric"]]
    items += [("type (category mix)", r["categorical"]["psi"]), ("fraud_score (prediction)", r["prediction"]["psi"])]
    items.sort(key=lambda x: x[1])
    names, vals = zip(*items)
    t = r["thresholds"]
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    colors = ["#6a4ce2" if n.startswith("fraud_score") else "#257de0" for n in names]
    ax.barh(names, vals, color=colors, height=0.65)
    # Symlog x when one feature explodes (PSI ~11): keeps the 0.1 / 0.25 lines readable next to it.
    big = max(vals) > 1.5
    if big:
        ax.set_xscale("symlog", linthresh=0.1)
    ax.set_xlim(0, max(vals) * (3 if big else 1.25) if max(vals) > t["psi_significant"] else t["psi_significant"] * 1.5)
    for v, y in zip(vals, range(len(vals))):
        ax.annotate(f"{v:.3f}", (v, y), xytext=(4, 0), textcoords="offset points", va="center", fontsize=8,
                    color="#191919")
    for thr, label, ls in ((t["psi_moderate"], "moderate", "--"), (t["psi_significant"], "significant", "-")):
        ax.axvline(thr, color="#191919", lw=1, ls=ls, label=f"{label} drift ≥ {thr}")
    ax.legend(loc="lower right", fontsize=8, frameon=False)
    ax.set_title(f"PSI per feature - {r['scenario']} scenario", loc="left", fontsize=12)
    ax.set_xlabel("Population Stability Index vs TRAIN" + (" (symlog scale)" if big else ""), color="#666666")
    ax.grid(True, axis="x", color="#e5e5e5"); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout(); path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150); plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute PSI / KS / chi-square / score-PSI drift reports.")
    parser.add_argument("--scenario", choices=["temporal", "synthetic", "all"], default="all")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = load_config()
    metrics_dir = resolve_path(cfg["paths"]["metrics_dir"]); figures_dir = resolve_path(cfg["paths"]["figures_dir"])
    for name in (["temporal", "synthetic"] if args.scenario == "all" else [args.scenario]):
        r = run_scenario(name, cfg)
        (metrics_dir / f"drift_report_{name}.json").write_text(json.dumps(r, indent=2), encoding="utf-8")
        write_markdown(r, metrics_dir / f"drift_report_{name}.md")
        plot_psi(r, figures_dir / f"psi_{name}.png")
        print(f"\n[{name}] {r['rows']:,} rows")
        for x in sorted(r["numeric"], key=lambda x: -x["psi"]):
            print(f"  {x['feature']:18s} PSI {x['psi']:.4f} ({x['psi_status']:11s}) KS {x['ks_stat']:.3f} p={x['ks_pvalue']:.1e}")
        c, p = r["categorical"], r["prediction"]
        print(f"  type mix           PSI {c['psi']:.4f} ({c['psi_status']}) chi2 p={c['chi2_pvalue']:.1e}")
        print(f"  fraud_score        PSI {p['psi']:.4f} ({p['psi_status']}) decisions {p['decision_share']}")
        print(f"  fraud rate         train {r['label']['train_fraud_rate']:.3%} -> {r['label']['current_fraud_rate']:.3%}")
        pf = r["performance"]
        print(f"  performance        recall@BLOCK {pf['recall_at_block']:.3f}  precision@BLOCK {pf['precision_at_block']:.3f}  "
              f"missed {pf['missed_frauds']}  PR-AUC {pf['pr_auc']:.4f}")
        print(f"  ALERTS: {r['alerts'] or 'none'}")
    print("\nWrote reports/metrics/drift_report_*.json/.md and reports/figures/psi_*.png")


if __name__ == "__main__":
    main()

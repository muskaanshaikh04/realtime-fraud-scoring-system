"""Metrics, threshold selection, plots - and the ONE-TIME final evaluation on the TEST split.
Why PR-AUC is primary: with ~0.2-4% fraud, ROC-AUC is inflated by the huge number of easy true
negatives (the false-positive *rate* stays tiny even when false alarms outnumber frauds).
PR-AUC only looks at how clean the flagged set is (precision) vs how much fraud is caught (recall).
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")  # headless: write PNGs without a display
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, LogNorm  # noqa: E402
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score  # noqa: E402

from src.config import load_config, resolve_path  # noqa: E402
from src.rules import heuristic_flag_df, is_flagged_fraud  # noqa: E402

logger = logging.getLogger(__name__)

# Fixed categorical order (validated CVD-safe palette): colour follows the model, never its rank.
MODEL_COLORS = {
    "lightgbm": "#257de0",
    "logreg": "#f47230",
    "rule_heuristic": "#00b894",
    "rule_isFlaggedFraud": "#f2a600",
    "lightgbm_no_errorBalance": "#6a4ce2",
}
MODEL_LABELS = {
    "lightgbm": "LightGBM",
    "logreg": "Logistic Regression",
    "rule_heuristic": "Rule B: drained account & amount > X",
    "rule_isFlaggedFraud": "Rule A: isFlaggedFraud",
    "lightgbm_no_errorBalance": "LightGBM (no errorBalance*) - ablation",
}
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e5e5e5"


# ----------------------------------------------------------------------------- metrics
def ranking_metrics(y: np.ndarray, score: np.ndarray, precision_target: float) -> dict[str, float]:
    """Threshold-free metrics: PR-AUC (primary), ROC-AUC, best recall with precision >= target."""
    precision, recall, _ = precision_recall_curve(y, score)
    ok = precision >= precision_target
    return {
        "pr_auc": float(average_precision_score(y, score)),
        "roc_auc": float(roc_auc_score(y, score)),
        f"recall_at_precision_{precision_target:.2f}": float(recall[ok].max()) if ok.any() else 0.0,
    }


def threshold_metrics(y: np.ndarray, score: np.ndarray, amount: np.ndarray,
                      threshold: float, review_cost: float) -> dict[str, Any]:
    """Confusion matrix, precision/recall/F1 and business cost when flagging score >= threshold."""
    pred = score >= threshold
    yb = y.astype(bool)
    tp = int(np.sum(pred & yb)); fp = int(np.sum(pred & ~yb))
    fn = int(np.sum(~pred & yb)); tn = int(np.sum(~pred & ~yb))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    missed_amount = float(amount[~pred & yb].sum())
    return {
        "threshold": float(threshold),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": precision, "recall": recall, "f1": f1,
        "missed_fraud_amount": missed_amount,
        "false_alarm_cost": fp * review_cost,
        "total_cost": missed_amount + fp * review_cost,
        "flag_rate": float(pred.mean()),
    }


def cost_curve(y: np.ndarray, score: np.ndarray, amount: np.ndarray, review_cost: float) -> pd.DataFrame:
    """Total cost at every distinct score threshold, computed in one pass with cumulative sums.

    cost(t) = sum(amount of fraud with score < t) + review_cost * #(legit with score >= t)
    Rows are ordered from the highest threshold (flag almost nothing) to the lowest (flag everything).
    """
    order = np.argsort(-score, kind="mergesort")
    s, yy, amt = score[order], y[order].astype("int64"), amount[order]
    tp = np.cumsum(yy)
    fp = np.cumsum(1 - yy)
    caught = np.cumsum(amt * yy)
    # Last index of each group of equal scores -> "flag everything with score >= s".
    last = np.r_[np.nonzero(np.diff(s))[0], len(s) - 1]
    total_fraud_amount = float((amt * yy).sum())
    n_pos = max(int(yy.sum()), 1)
    missed = total_fraud_amount - caught[last]
    return pd.DataFrame({
        "threshold": s[last],
        "tp": tp[last],
        "fp": fp[last],
        "recall": tp[last] / n_pos,
        "precision": tp[last] / (tp[last] + fp[last]),
        "missed_fraud_amount": missed,
        "false_alarm_cost": fp[last] * review_cost,
        "total_cost": missed + fp[last] * review_cost,
    })


def select_thresholds(curve: pd.DataFrame, review_target_recall: float,
                      review_band_share: float) -> dict[str, Any]:
    """BLOCK = cost-minimising threshold. REVIEW = a lower threshold that opens a human-review band.

    REVIEW rule (configurable in config.yaml -> thresholds):
      1. Highest threshold whose recall >= `review_target_recall`, if that is strictly below BLOCK.
      2. Otherwise BLOCK alone already reaches the recall target (a very separable model), so rule 1
         would give an empty band. Then REVIEW = the threshold that sends the next
         `review_band_share` of traffic (ranked just below BLOCK) to analysts - a review-capacity
         rule. This band is the safety net for near-miss frauds once the data drifts.
    Bands: score < REVIEW -> APPROVE; REVIEW <= score < BLOCK -> REVIEW; score >= BLOCK -> BLOCK.
    """
    i_block = int(curve["total_cost"].to_numpy().argmin())
    block = float(curve["threshold"].iloc[i_block])
    reach = curve[curve["recall"] >= review_target_recall]
    # Rows run high -> low threshold, so the first row reaching the target is the highest threshold.
    review = float(reach["threshold"].iloc[0]) if len(reach) else float(curve["threshold"].iloc[-1])
    rule = "recall_target"
    if review >= block:
        flagged = (curve["tp"] + curve["fp"]).to_numpy()
        n_total = int(flagged[-1])
        target = flagged[i_block] + review_band_share * n_total
        j = min(int(np.searchsorted(flagged, target, side="left")), len(curve) - 1)
        review = float(curve["threshold"].iloc[j])
        rule = "review_band_share"
        logger.info("BLOCK already reaches recall %.2f; REVIEW set by capacity rule (%.2f%% of traffic) -> %.6g",
                    review_target_recall, 100 * review_band_share, review)
    return {"block": block, "review": review, "review_rule": rule}


def band_summary(y: np.ndarray, score: np.ndarray, review: float, block: float) -> dict[str, dict[str, Any]]:
    """How many transactions (and frauds) land in each decision band."""
    bands = np.where(score >= block, "BLOCK", np.where(score >= review, "REVIEW", "APPROVE"))
    out = {}
    for b in ("APPROVE", "REVIEW", "BLOCK"):
        m = bands == b
        out[b] = {"count": int(m.sum()), "share": float(m.mean()), "frauds": int(y[m].sum()),
                  "fraud_rate": float(y[m].mean()) if m.any() else 0.0}
    return out


def rule_metrics(name: str, df: pd.DataFrame, heuristic_x: float, review_cost: float,
                 precision_target: float) -> dict[str, Any]:
    """Evaluate a rule baseline. Its 0/1 output is treated as a score with a single threshold of 1."""
    y = df["isFraud"].to_numpy()
    pred = is_flagged_fraud(df) if name == "rule_isFlaggedFraud" else heuristic_flag_df(df, heuristic_x)
    return {**ranking_metrics(y, pred.astype(float), precision_target),
            "at_threshold": threshold_metrics(y, pred.astype(float), df["amount"].to_numpy(), 1.0, review_cost)}


# ----------------------------------------------------------------------------- plots
def _style(ax: plt.Axes, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title, loc="left", fontsize=12, color=TEXT)
    ax.set_xlabel(xlabel, color=TEXT_2)
    ax.set_ylabel(ylabel, color=TEXT_2)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bbbbbb")
    ax.tick_params(colors=TEXT_2)


def plot_pr_curves(y: np.ndarray, scores: dict[str, np.ndarray], rule_points: dict[str, tuple[float, float]],
                   pr_aucs: dict[str, float], title: str, path: Path) -> None:
    """All models' PR curves on one plot; rule baselines are single operating points."""
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    for name, s in scores.items():
        p, r, _ = precision_recall_curve(y, s)
        ax.plot(r, p, lw=2, color=MODEL_COLORS[name], label=f"{MODEL_LABELS[name]} (PR-AUC {pr_aucs[name]:.3f})")
    for name, (rec, prec) in rule_points.items():
        ax.scatter([rec], [prec], s=70, color=MODEL_COLORS[name], edgecolor="white", linewidth=2, zorder=5,
                   label=f"{MODEL_LABELS[name]} (P={prec:.3f}, R={rec:.3f})")
    base = y.mean()
    ax.axhline(base, color=TEXT_2, lw=1, ls="--")
    ax.annotate(f"random classifier = fraud rate ({base:.2%})", (0.01, base), xytext=(0, 4),
                textcoords="offset points", fontsize=8, color=TEXT_2)
    ax.set_xlim(0, 1.01); ax.set_ylim(0, 1.03)
    _style(ax, title, "Recall (share of fraud caught)", "Precision (share of flags that are fraud)")
    ax.legend(loc="center left", bbox_to_anchor=(0.02, 0.4), fontsize=8, frameon=False)
    fig.tight_layout(); path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150); plt.close(fig)


def plot_confusion(cm: dict[str, int], title: str, path: Path) -> None:
    """2x2 confusion matrix (log colour scale - counts span ~5 orders of magnitude)."""
    mat = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
    cmap = LinearSegmentedColormap.from_list("blue_seq", ["#cce3fd", "#0e3d7e"])
    fig, ax = plt.subplots(figsize=(5, 4.3))
    ax.imshow(np.maximum(mat, 1), cmap=cmap, norm=LogNorm(vmin=1, vmax=max(mat.max(), 10)))
    names = [["True negative", "False positive"], ["False negative", "True positive"]]
    for i in range(2):
        for j in range(2):
            dark = np.log10(max(mat[i, j], 1)) > 0.55 * np.log10(max(mat.max(), 10))
            ax.text(j, i, f"{mat[i, j]:,}\n{names[i][j]}", ha="center", va="center", fontsize=10,
                    color="white" if dark else TEXT)
    ax.set_xticks([0, 1], ["Predicted legit", "Predicted fraud"])
    ax.set_yticks([0, 1], ["Actual legit", "Actual fraud"])
    ax.set_title(title, loc="left", fontsize=11, color=TEXT)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.tight_layout(); path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150); plt.close(fig)


def plot_cost_curve(curve: pd.DataFrame, thresholds: dict[str, float], currency: str, title: str, path: Path) -> None:
    """Total cost and its two components vs threshold, with the chosen REVIEW/BLOCK lines."""
    # Log x-axis: with a well-separated model the interesting thresholds sit far below 0.01.
    c = curve[curve["threshold"] >= 1e-8]
    fig, ax = plt.subplots(figsize=(7.5, 5))
    m = 1e6
    ax.plot(c["threshold"], c["total_cost"] / m, lw=3.5, color="#257de0", alpha=0.6, label="Total cost")
    ax.plot(c["threshold"], c["missed_fraud_amount"] / m, lw=2, color="#f47230", label="Missed fraud amount")
    ax.plot(c["threshold"], c["false_alarm_cost"] / m, lw=2, color="#00b894", label="False-alarm review cost")
    ax.set_xscale("log")
    ax.set_xlim(1e-8, 1)
    ax.set_yscale("symlog", linthresh=0.1)  # costs span ~0.1M to >1000M
    ax.set_ylim(bottom=0)
    for name, ls, dx, ha in (("block", "-", 4, "left"), ("review", "--", -4, "right")):
        t = thresholds[name]
        ax.axvline(t, color=TEXT, lw=1, ls=ls)
        ax.annotate(f"{name.upper()} = {t:.3g}", (t, 0.97), xycoords=ax.get_xaxis_transform(), xytext=(dx, 0), ha=ha, va="top",
                    textcoords="offset points", fontsize=8, color=TEXT)
    _style(ax, title, "Decision threshold, log scale (flag if score >= threshold)", f"Cost (million {currency}, symlog)")
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.88), fontsize=8, frameon=False)
    fig.tight_layout(); path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150); plt.close(fig)


# ----------------------------------------------------------------------------- report tables
def _fmt_row(name: str, m: dict[str, Any], prec_key: str) -> str:
    t = m["at_threshold"]
    return (f"| {MODEL_LABELS.get(name, name)} | {m['pr_auc']:.4f} | {m['roc_auc']:.4f} | {m[prec_key]:.4f} "
            f"| {t['threshold']:.3g} | {t['precision']:.4f} | {t['recall']:.4f} | {t['f1']:.4f} "
            f"| {t['fp']:,} | {t['fn']:,} | {t['total_cost']:,.0f} |")


def comparison_table(results: dict[str, dict[str, Any]], precision_target: float) -> list[str]:
    key = f"recall_at_precision_{precision_target:.2f}"
    lines = [
        f"| Model | PR-AUC | ROC-AUC | Recall @ P>={precision_target:.2f} | Threshold | Precision | Recall | F1 "
        "| False alarms | Missed frauds | Total cost |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    return lines + [_fmt_row(n, m, key) for n, m in results.items()]


def write_model_comparison(metrics_dir: Path) -> None:
    """(Re)build model_comparison.md from validation_metrics.json and, if present, test_metrics.json."""
    cfg = load_config()
    pt = cfg["thresholds"]["precision_target"]
    cur = cfg["cost"]["currency"]
    val = json.loads((metrics_dir / "validation_metrics.json").read_text(encoding="utf-8"))
    lines = [
        "# Model comparison",
        "",
        f"Costs in {cur}: missed fraud = transaction amount; false alarm = {cfg['cost']['review_cost']} per review.",
        "Model thresholds = cost-minimising BLOCK threshold chosen on validation. Rules have a fixed 0/1 output.",
        "",
        f"## Validation (steps {val['split_bounds']['validation'][0]}-{val['split_bounds']['validation'][1]}, "
        f"fraud rate {val['fraud_rate']:.2%})",
        "",
        *comparison_table(val["models"], pt),
        "",
        f"Champion: **{val['champion']}** - chosen on validation PR-AUC.",
        f"Frozen thresholds: REVIEW = {val['thresholds']['review']:.3g}, BLOCK = {val['thresholds']['block']:.3g} (REVIEW rule: {val['thresholds'].get('review_rule', 'recall_target')})",
    ]
    test_path = metrics_dir / "test_metrics.json"
    if test_path.exists():
        test = json.loads(test_path.read_text(encoding="utf-8"))
        lines += [
            "",
            f"## Final TEST evaluation - run once with frozen thresholds (fraud rate {test['fraud_rate']:.2%})",
            "",
            *comparison_table(test["models"], pt),
            "",
            "Decision bands on TEST (champion):",
            "",
            "| Band | Transactions | Share | Frauds | Fraud rate in band |",
            "|---|---:|---:|---:|---:|",
            *[f"| {b} | {v['count']:,} | {v['share']:.2%} | {v['frauds']:,} | {v['fraud_rate']:.2%} |"
              for b, v in test["bands"].items()],
        ]
    (metrics_dir / "model_comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ----------------------------------------------------------------------------- final TEST evaluation
def evaluate_test(force: bool = False) -> dict[str, Any]:
    """Score the TEST split ONCE using the pipeline and thresholds frozen on validation."""
    cfg = load_config()
    paths = cfg["paths"]
    meta_path = resolve_path(paths["metadata_file"])
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("test_metrics") and not force:
        raise SystemExit("TEST was already evaluated for this model (see metadata.json). Evaluating it again "
                         "invites tuning on test. Re-train, or pass --force if you only want to regenerate files.")

    pipe = joblib.load(resolve_path(paths["model_file"]))
    test = pd.read_parquet(resolve_path(paths["processed_dir"]) / "test.parquet")
    y, amount = test["isFraud"].to_numpy(), test["amount"].to_numpy()
    rc, pt = cfg["cost"]["review_cost"], cfg["thresholds"]["precision_target"]
    thr = meta["thresholds"]
    champion = meta["model_name"]

    score = pipe.predict_proba(test)[:, 1]
    results = {champion: {**ranking_metrics(y, score, pt),
                          "at_threshold": threshold_metrics(y, score, amount, thr["block"], rc),
                          "at_review_threshold": threshold_metrics(y, score, amount, thr["review"], rc)}}
    hx = cfg["baselines"]["heuristic_amount_threshold"]
    for rule in ("rule_heuristic", "rule_isFlaggedFraud"):
        results[rule] = rule_metrics(rule, test, hx, rc, pt)

    out = {
        "split": "test", "rows": len(test), "frauds": int(y.sum()), "fraud_rate": float(y.mean()),
        "thresholds": thr, "models": results, "bands": band_summary(y, score, thr["review"], thr["block"]),
    }
    metrics_dir = resolve_path(paths["metrics_dir"]); figures_dir = resolve_path(paths["figures_dir"])
    (metrics_dir / "test_metrics.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    rule_pts = {r: (results[r]["at_threshold"]["recall"], results[r]["at_threshold"]["precision"])
                for r in ("rule_heuristic", "rule_isFlaggedFraud")}
    plot_pr_curves(y, {champion: score}, rule_pts, {champion: results[champion]["pr_auc"]},
                   "Precision-recall on TEST (final, frozen model)", figures_dir / "pr_curves_test.png")
    plot_confusion(results[champion]["at_threshold"], f"TEST confusion matrix at BLOCK >= {thr['block']:.3g}",
                   figures_dir / "confusion_matrix_test.png")

    c = results[champion]
    meta["test_metrics"] = {"pr_auc": c["pr_auc"], "roc_auc": c["roc_auc"],
                            "precision_at_block": c["at_threshold"]["precision"],
                            "recall_at_block": c["at_threshold"]["recall"],
                            "total_cost_at_block": c["at_threshold"]["total_cost"]}
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    write_model_comparison(metrics_dir)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Final one-time evaluation of the frozen model on TEST.")
    parser.add_argument("--force", action="store_true", help="Allow re-running after TEST was already scored.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    out = evaluate_test(args.force)
    c = out["models"][next(iter(out["models"]))]
    print(f"\nTEST ({out['rows']:,} rows, {out['frauds']:,} frauds, rate {out['fraud_rate']:.2%})")
    print(f"PR-AUC {c['pr_auc']:.4f} | ROC-AUC {c['roc_auc']:.4f}")
    t = c["at_threshold"]
    print(f"At BLOCK {t['threshold']:.3g}: precision {t['precision']:.4f}, recall {t['recall']:.4f}, "
          f"FP {t['fp']}, FN {t['fn']}, total cost {t['total_cost']:,.0f}")
    print("Bands:", {b: v["count"] for b, v in out["bands"].items()})
    print("Wrote reports/metrics/test_metrics.json and model_comparison.md")


if __name__ == "__main__":
    main()

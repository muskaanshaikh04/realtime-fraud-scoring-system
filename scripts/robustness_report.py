"""Run the robustness cases (robustness checklist) against the real app and record ACTUAL results."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Callable

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib  # noqa: E402
import pandas as pd  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from serving.app import ModelState, app  # noqa: E402
from src.config import load_config, resolve_path  # noqa: E402

VALID = {
    "transaction_id": "rob-1", "step": 650, "type": "TRANSFER", "amount": 181000.0,
    "oldbalanceOrg": 181000.0, "newbalanceOrig": 0.0, "oldbalanceDest": 0.0, "newbalanceDest": 0.0,
}


class BrokenPipeline:
    def predict_proba(self, X):
        raise RuntimeError("simulated model failure")


def case(name: str, expected: str, call: Callable[[TestClient], Any], check: Callable[[Any], bool],
         setup: Callable[[TestClient], Any] | None = None) -> dict:
    return {"name": name, "expected": expected, "call": call, "check": check, "setup": setup}


def post(payload: dict) -> Callable[[TestClient], Any]:
    return lambda c: c.post("/predict", json=payload)


def no_body_error(r) -> str:
    """Short, readable summary of the response for the table."""
    if r.status_code == 422:
        errs = r.json()["detail"]
        return "; ".join(f"{'.'.join(str(x) for x in e['loc'][1:])}: {e['msg']}" for e in errs)[:110]
    b = r.json()
    keys = ["decision", "fallback_used", "warnings"] if "decision" in b else list(b)
    return ", ".join(f"{k}={b[k]}" for k in keys)


def main() -> None:
    cases = [
        case("Missing field (`amount`)", "422", post({k: v for k, v in VALID.items() if k != "amount"}),
             lambda r: r.status_code == 422),
        case("Missing value (`oldbalanceDest = null`)", "422", post({**VALID, "oldbalanceDest": None}),
             lambda r: r.status_code == 422),
        case("`amount = -500`", "422", post({**VALID, "amount": -500}), lambda r: r.status_code == 422),
        case("`type = \"PAYMENT\"`", "422", post({**VALID, "type": "PAYMENT"}), lambda r: r.status_code == 422),
        case("Unknown type string (`\"BITCOIN\"`)", "422", post({**VALID, "type": "BITCOIN"}),
             lambda r: r.status_code == 422),
        case("String where number expected (`amount = \"lots\"`)", "422", post({**VALID, "amount": "lots"}),
             lambda r: r.status_code == 422),
        case("Numeric string (`amount = \"500\"`, strict mode)", "422", post({**VALID, "amount": "500"}),
             lambda r: r.status_code == 422),
        case("Extra unexpected field (`isFlaggedFraud`)", "422", post({**VALID, "isFlaggedFraud": 1}),
             lambda r: r.status_code == 422),
        case("Malformed JSON body", "422",
             lambda c: c.post("/predict", content=b"{not json", headers={"Content-Type": "application/json"}),
             lambda r: r.status_code == 422),
        case("`amount = 1e12` (extreme outlier)", "200, scored, warning `amount_out_of_training_range`",
             post({**VALID, "amount": 1e12, "oldbalanceOrg": 1e12}),
             lambda r: r.status_code == 200 and not r.json()["fallback_used"]
             and "amount_out_of_training_range" in r.json()["warnings"]),
        case("Model raises inside `predict_proba`", "200, `fallback_used: true`, decision REVIEW", post(VALID),
             lambda r: r.status_code == 200 and r.json()["fallback_used"] and r.json()["decision"] == "REVIEW",
             setup=lambda c: setattr(c.app.state.model, "pipeline", BrokenPipeline())),
        case("Model missing at startup", "200, `fallback_used: true`, decision REVIEW",
             post({**VALID, "amount": 10.0, "oldbalanceOrg": 10.0}),
             lambda r: r.status_code == 200 and r.json()["fallback_used"] and r.json()["decision"] == "REVIEW",
             setup=lambda c: setattr(c.app.state, "model", ModelState())),
        case("`/health` while model missing", "200, `model_loaded: false`, status degraded",
             lambda c: c.get("/health"),
             lambda r: r.status_code == 200 and r.json()["model_loaded"] is False,
             setup=lambda c: setattr(c.app.state, "model", ModelState())),
        case("`/health` (normal)", "200, `status, model_loaded, model_version, uptime_s`",
             lambda c: c.get("/health"),
             lambda r: r.status_code == 200 and set(r.json()) == {"status", "model_loaded", "model_version", "uptime_s"}),
        case("Valid request", "200, scored by model", post(VALID),
             lambda r: r.status_code == 200 and r.json()["fallback_used"] is False),
    ]

    results = []
    for cs in cases:
        with TestClient(app) as client:  # fresh startup per case -> no state leaks between cases
            if cs["setup"]:
                cs["setup"](client)
            r = cs["call"](client)
            results.append({"case": cs["name"], "expected": cs["expected"], "status_code": r.status_code,
                            "observed": no_body_error(r), "pass": bool(cs["check"](r))})

    # Defence in depth: the schema stops these at the API, but the pipeline itself must also survive them
    # (e.g. a batch job or a future client that bypasses the schema). Called directly, without the API.
    cfg = load_config()
    pipe = joblib.load(resolve_path(cfg["paths"]["model_file"]))
    raw = {k: v for k, v in VALID.items() if k != "transaction_id"}
    pipeline_cases = [
        ("Pipeline: unobserved category (`type = \"PAYMENT\"`, schema bypassed)", {**raw, "type": "PAYMENT"},
         "scored; one-hot encoder ignores the unknown category"),
        ("Pipeline: missing value (`oldbalanceDest = NaN`, schema bypassed)", {**raw, "oldbalanceDest": float("nan")},
         "scored; median imputer fitted on train fills the gap"),
        ("Pipeline: missing value (`amount = NaN`, schema bypassed)", {**raw, "amount": float("nan")},
         "scored; median imputer fitted on train fills the gap"),
    ]
    for name, row, expected in pipeline_cases:
        try:
            s = float(pipe.predict_proba(pd.DataFrame([row]))[0, 1])
            ok, obs = 0.0 <= s <= 1.0, f"no exception, fraud_score={s:.3g}"
        except Exception as exc:  # noqa: BLE001 - recording the failure is the point
            ok, obs = False, f"raised {exc!r}"
        results.append({"case": name, "expected": expected, "status_code": "-", "observed": obs, "pass": ok})

    out_dir = resolve_path(cfg["paths"]["metrics_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "robustness_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    n_pass = sum(r["pass"] for r in results)
    lines = ["# Robustness results", "",
             "Generated by `python scripts/robustness_report.py` against the real FastAPI app "
             "(in-process `TestClient`, trained artifact loaded). Status codes are observed, not assumed. "
             "The `Pipeline:` rows call the saved pipeline directly (no API) to show it also survives inputs "
             "the schema would normally block.", "",
             f"**{n_pass}/{len(results)} cases behave as expected.**", "",
             "| # | Case | Expected | Status | Observed | Result |", "|---:|---|---|---:|---|---|"]
    for i, r in enumerate(results, 1):
        obs = r["observed"].replace("|", "\\|")
        lines.append(f"| {i} | {r['case']} | {r['expected']} | {r['status_code']} | {obs} | "
                     f"{'PASS' if r['pass'] else '**FAIL**'} |")
    (out_dir / "robustness_results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    for r in results:
        print(f"{'PASS' if r['pass'] else 'FAIL'}  {r['status_code']}  {r['case']}")
    print(f"\n{n_pass}/{len(results)} passed -> reports/metrics/robustness_results.md")
    sys.exit(0 if n_pass == len(results) else 1)


if __name__ == "__main__":
    main()

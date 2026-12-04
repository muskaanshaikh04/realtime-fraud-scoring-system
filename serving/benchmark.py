"""Latency / throughput benchmark for the scoring API.
Payloads are real rows from the TEST split (fixed seed). 20 warm-up requests are discarded, then
--n requests are measured. Per request we record:
  * client latency (what a caller experiences: network + HTTP framework + server work)
  * server-side validation / inference / total time from the `Server-Timing` header
Also measures in-process model-only latency (single-row predict_proba, no HTTP) for comparison.

Why tail latency: the SLO is on p95, and a few slow requests (GC pauses, thread contention) dominate
p95/p99 even when the median looks fine. Concurrency usually inflates the tail.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import requests  # noqa: E402

from src.config import load_config, resolve_path  # noqa: E402
from src.features import RAW_INPUT_COLUMNS  # noqa: E402

CFG = load_config()
_local = threading.local()


# ----------------------------------------------------------------------------- payloads
def load_payloads(n: int, seed: int) -> list[dict[str, Any]]:
    """Sample real TEST rows (with replacement if n > rows) and turn them into API payloads."""
    test = pd.read_parquet(resolve_path(CFG["paths"]["processed_dir"]) / "test.parquet", columns=RAW_INPUT_COLUMNS)
    rows = test.sample(n=n, replace=n > len(test), random_state=seed).reset_index(drop=True)
    payloads = []
    for i, r in enumerate(rows.itertuples(index=False)):
        p = {c: getattr(r, c) for c in RAW_INPUT_COLUMNS}
        p["step"] = int(p["step"])
        for c in ("amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"):
            p[c] = float(p[c])
        p["transaction_id"] = f"bench-{i:06d}"
        payloads.append(p)
    return payloads


# ----------------------------------------------------------------------------- HTTP
def _session() -> requests.Session:
    """One keep-alive session per thread (requests.Session is not guaranteed thread-safe)."""
    if not hasattr(_local, "s"):
        _local.s = requests.Session()
    return _local.s


def parse_server_timing(header: str) -> dict[str, float]:
    out = {}
    for part in header.split(","):
        name, _, dur = part.strip().partition(";dur=")
        if dur:
            out[name] = float(dur)
    return out


def send(url: str, payload: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    r = _session().post(f"{url}/predict", json=payload, timeout=10)
    client_ms = (time.perf_counter() - t0) * 1000
    st = parse_server_timing(r.headers.get("Server-Timing", ""))
    body = r.json() if r.status_code == 200 else {}
    return {"status": r.status_code, "client_ms": client_ms,
            "validation_ms": st.get("validation", np.nan), "inference_ms": st.get("inference", np.nan),
            "server_ms": st.get("total", np.nan), "fallback": body.get("fallback_used"),
            "decision": body.get("decision")}


def run_mode(url: str, payloads: list[dict], warmup: int, workers: int) -> tuple[list[dict], float]:
    """Warm up (discarded), then send all payloads; return per-request records and wall time."""
    for p in payloads[:warmup]:
        send(url, p)
    measured = payloads[warmup:]
    t0 = time.perf_counter()
    if workers <= 1:
        records = [send(url, p) for p in measured]
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            records = list(pool.map(lambda p: send(url, p), measured))
    return records, time.perf_counter() - t0


# ----------------------------------------------------------------------------- stats
def pct(values: np.ndarray) -> dict[str, float]:
    v = values[~np.isnan(values)]
    return {"p50": float(np.percentile(v, 50)), "p95": float(np.percentile(v, 95)),
            "p99": float(np.percentile(v, 99)), "mean": float(v.mean()), "max": float(v.max())}


def model_only_latency(payloads: list[dict], n: int) -> dict[str, float]:
    """Single-row predict_proba in-process (no HTTP, no validation) - the model's own share."""
    pipe = joblib.load(resolve_path(CFG["paths"]["model_file"]))
    pipe.named_steps["model"].set_params(n_jobs=1)  # same setting as the API
    frames = [pd.DataFrame([{c: p[c] for c in RAW_INPUT_COLUMNS}]) for p in payloads[:n]]
    pipe.predict_proba(frames[0])  # warm-up
    times = []
    for f in frames:
        t0 = time.perf_counter()
        pipe.predict_proba(f)
        times.append((time.perf_counter() - t0) * 1000)
    return pct(np.array(times))


def summarise(mode: str, records: list[dict], wall_s: float, workers: int, slo: float, slo_pct: int,
              model_only: dict[str, float], server_processes: int | None) -> dict[str, Any]:
    df = pd.DataFrame(records)
    client = pct(df["client_ms"].to_numpy())
    p_slo = float(np.percentile(df["client_ms"], slo_pct))
    return {
        "mode": mode, "workers": workers, "server_processes": server_processes, "n_requests": len(df),
        "status_codes": {str(k): int(v) for k, v in df["status"].value_counts().items()},
        "fallback_count": int((df["fallback"] == True).sum()),  # noqa: E712
        "wall_time_s": wall_s, "throughput_rps": len(df) / wall_s,
        "client_latency_ms": client,
        "server_total_ms": pct(df["server_ms"].to_numpy()),
        "server_validation_ms": pct(df["validation_ms"].to_numpy()),
        "server_inference_ms": pct(df["inference_ms"].to_numpy()),
        "overhead_ms": pct((df["client_ms"] - df["server_ms"]).to_numpy()),
        "model_only_inprocess_ms": model_only,
        "slo": {"target_ms": slo, "percentile": slo_pct, "observed_ms": p_slo, "pass": p_slo < slo},
    }


# ----------------------------------------------------------------------------- outputs
def plot_hist(records: list[dict], summary: dict, path: Path) -> None:
    lat = np.array([r["client_ms"] for r in records])
    c = summary["client_latency_ms"]
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.hist(lat, bins=60, color="#257de0", edgecolor="white", linewidth=0.5)
    for name, ls in (("p50", ":"), ("p95", "--"), ("p99", "-")):
        ax.axvline(c[name], color="#191919", lw=1.2, ls=ls, label=f"{name} = {c[name]:.1f} ms")
    slo = summary["slo"]["target_ms"]
    if slo < lat.max() * 1.2:
        ax.axvline(slo, color="#ec4647", lw=2, label=f"SLO = {slo:.0f} ms (p{summary['slo']['percentile']})")
    ax.legend(loc="upper right", fontsize=8, frameon=False)
    procs = summary.get("server_processes") or 1
    title = (f"Client latency - {summary['mode']} ({summary['n_requests']} requests"
             f"{', ' + str(summary['workers']) + ' client threads' if summary['workers'] > 1 else ''}"
             f"{', ' + str(procs) + ' server processes' if procs > 1 else ''})")
    ax.set_title(title, loc="left", fontsize=12)
    ax.set_xlabel("Latency (ms)", color="#666666"); ax.set_ylabel("Requests", color="#666666")
    ax.grid(True, axis="y", color="#e5e5e5"); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout(); path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150); plt.close(fig)


def write_budget(metrics_dir: Path, slo: float, slo_pct: int) -> None:
    """Latency budget table from whichever benchmark_{mode}.json files exist."""
    lines = [
        "# Latency budget",
        "",
        f"SLO: p{slo_pct} end-to-end < {slo:.0f} ms. Values in ms. Client = measured by the caller; "
        "validation/inference from the API's `Server-Timing` header; overhead = client − server "
        "(HTTP framework, serialisation, network, client).",
        "",
    ]
    files = sorted(metrics_dir.glob("benchmark_*.json"), key=lambda f: (not f.stem.endswith("sequential"), f.stem))
    for f in files:
        s = json.loads(f.read_text(encoding="utf-8"))
        procs = s.get("server_processes")
        mode = s["mode"] + (f", {procs} server process(es)" if procs else "")
        rows = [("Validation + parsing (server)", s["server_validation_ms"]),
                ("Preprocessing + inference (server)", s["server_inference_ms"]),
                ("Framework + network overhead", s["overhead_ms"]),
                ("**Total (client)**", s["client_latency_ms"])]
        lines += [f"## {mode.capitalize()} ({s['n_requests']} requests, {s['workers']} client thread(s), "
                  f"{s['throughput_rps']:.1f} req/s)", "",
                  f"| Component | p50 | p95 | p99 | Share of p{slo_pct} SLO budget |", "|---|---:|---:|---:|---:|"]
        for name, v in rows:
            lines.append(f"| {name} | {v['p50']:.2f} | {v['p95']:.2f} | {v['p99']:.2f} | "
                         f"{100 * v[f'p{slo_pct}'] / slo:.0f}% |")
        m = s["model_only_inprocess_ms"]
        verdict = "PASS" if s["slo"]["pass"] else "FAIL"
        lines += ["", f"In-process model-only (single-row `predict_proba`, no HTTP): p50 {m['p50']:.2f}, "
                      f"p95 {m['p95']:.2f}, p99 {m['p99']:.2f}.",
                  f"SLO check: p{slo_pct} = {s['slo']['observed_ms']:.2f} ms vs {slo:.0f} ms -> **{verdict}**", ""]
    (metrics_dir / "latency_budget.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_sweep(url: str, payloads: list[dict], args, slo: float, slo_pct: int, metrics_dir: Path,
              procs: int | None) -> None:
    """Capacity planning: client latency and throughput at increasing concurrency."""
    levels = [int(x) for x in args.sweep.split(",")]
    rows = []
    for c in levels:
        records, wall = run_mode(url, payloads, args.warmup, c)
        lat = np.array([r["client_ms"] for r in records])
        rows.append({"concurrency": c, "throughput_rps": len(lat) / wall, "p50": float(np.percentile(lat, 50)),
                     "p95": float(np.percentile(lat, 95)), "p99": float(np.percentile(lat, 99)),
                     "slo_pass": bool(np.percentile(lat, slo_pct) < slo)})
        r = rows[-1]
        print(f"  concurrency {c:3d}: {r['throughput_rps']:6.1f} req/s | p50 {r['p50']:6.1f} | p95 {r['p95']:6.1f} "
              f"| p99 {r['p99']:6.1f} ms | SLO {'PASS' if r['slo_pass'] else 'FAIL'}")
    ok = [r["concurrency"] for r in rows if r["slo_pass"]]
    tag = f"{procs or 1}proc"
    lines = [f"# Concurrency sweep ({procs or '?'} server process(es), {len(payloads) - args.warmup} requests per level)",
             "", f"Closed-loop clients with no think time (each sends its next request as soon as the last returns).",
             f"SLO: p{slo_pct} < {slo:.0f} ms. Highest concurrency meeting the SLO: **{max(ok) if ok else 'none'}**.",
             "", "| Concurrent clients | Throughput (req/s) | p50 ms | p95 ms | p99 ms | SLO |",
             "|---:|---:|---:|---:|---:|---|"]
    lines += [f"| {r['concurrency']} | {r['throughput_rps']:.1f} | {r['p50']:.1f} | {r['p95']:.1f} | {r['p99']:.1f} "
              f"| {'PASS' if r['slo_pass'] else 'FAIL'} |" for r in rows]
    (metrics_dir / f"concurrency_sweep_{tag}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (metrics_dir / f"concurrency_sweep_{tag}.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")


# ----------------------------------------------------------------------------- server helper
def wait_until_up(url: str, timeout_s: float = 60) -> bool:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            if requests.get(f"{url}/health", timeout=1).status_code == 200:
                return True
        except requests.RequestException:
            time.sleep(0.5)
    return False


def main() -> None:
    b = CFG["benchmark"]
    parser = argparse.ArgumentParser(description="Benchmark /predict latency and throughput.")
    parser.add_argument("--mode", choices=["sequential", "concurrent", "both"], default="both")
    parser.add_argument("--n", type=int, default=b["n_requests"], help="Measured requests per mode.")
    parser.add_argument("--warmup", type=int, default=b["n_warmup"])
    parser.add_argument("--workers", type=int, default=b["workers"], help="Threads for concurrent mode.")
    parser.add_argument("--url", default=b["url"])
    parser.add_argument("--spawn-server", action="store_true", help="Start uvicorn for the run, stop afterwards.")
    parser.add_argument("--port", type=int, default=8000, help="Port for --spawn-server.")
    parser.add_argument("--sweep", type=str, default=None,
                        help="Comma-separated client concurrency levels, e.g. 1,2,4,6,8,10: finds the highest "
                             "concurrency that still meets the SLO -> reports/metrics/concurrency_sweep_<N>proc.md")
    parser.add_argument("--server-workers", type=int, default=1,
                        help="uvicorn worker PROCESSES for --spawn-server (each loads its own model copy).")
    args = parser.parse_args()

    server = None
    url = args.url
    if args.spawn_server:
        url = f"http://127.0.0.1:{args.port}"
        server = subprocess.Popen([sys.executable, "-m", "uvicorn", "serving.app:app", "--port", str(args.port),
                                   "--workers", str(args.server_workers), "--log-level", "warning"],
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        if not wait_until_up(url, 60 if server else 3):
            sys.exit(f"API not reachable at {url}. Start it with `uvicorn serving.app:app --port 8000` "
                     "or pass --spawn-server.")
        health = requests.get(f"{url}/health", timeout=2).json()
        print(f"API at {url}: {health}")

        slo, slo_pct = CFG["serving"]["latency_slo_ms"], CFG["serving"]["slo_percentile"]
        metrics_dir = resolve_path(CFG["paths"]["metrics_dir"]); figures_dir = resolve_path(CFG["paths"]["figures_dir"])
        metrics_dir.mkdir(parents=True, exist_ok=True)
        payloads = load_payloads(args.n + args.warmup, CFG["seed"])
        model_only = model_only_latency(payloads, min(args.n, 1000))
        print(f"In-process model-only latency: p50 {model_only['p50']:.2f} ms, p95 {model_only['p95']:.2f} ms")

        if args.sweep:
            run_sweep(url, payloads, args, slo, slo_pct, metrics_dir, args.server_workers if server else None)
            return
        modes = ["sequential", "concurrent"] if args.mode == "both" else [args.mode]
        for mode in modes:
            workers = 1 if mode == "sequential" else args.workers
            records, wall = run_mode(url, payloads, args.warmup, workers)
            procs = args.server_workers if server else None  # unknown for an externally started server
            s = summarise(mode, records, wall, workers, slo, slo_pct, model_only, procs)
            # Default file names match the spec; multi-process runs get a suffix so they don't overwrite.
            name = mode if (procs or 1) == 1 else f"{mode}_{procs}proc"
            (metrics_dir / f"benchmark_{name}.json").write_text(json.dumps(s, indent=2), encoding="utf-8")
            plot_hist(records, s, figures_dir / f"latency_hist_{name}.png")
            c = s["client_latency_ms"]
            print(f"\n[{mode}] {s['n_requests']} requests, {workers} worker(s): "
                  f"p50 {c['p50']:.1f} | p95 {c['p95']:.1f} | p99 {c['p99']:.1f} | mean {c['mean']:.1f} | "
                  f"max {c['max']:.1f} ms | {s['throughput_rps']:.1f} req/s | status {s['status_codes']}")
            print(f"  SLO p{slo_pct} < {slo} ms: {'PASS' if s['slo']['pass'] else 'FAIL'}")
        write_budget(metrics_dir, slo, slo_pct)
        print("\nWrote reports/metrics/benchmark_*.json, latency_budget.md and reports/figures/latency_hist_*.png")
    finally:
        if server:
            server.terminate()
            server.wait(timeout=10)


if __name__ == "__main__":
    main()

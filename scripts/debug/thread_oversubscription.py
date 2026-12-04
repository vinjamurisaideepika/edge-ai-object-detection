"""Case study 03: "the 1-core box is 5x slower than expected, and jittery".

`os.cpu_count()` reports the HOST's cores, even when the process may only
use one of them (taskset, cpuset, `docker run --cpus=1`). Sizing the
inference thread pool from it oversubscribes the CPU: ONNX Runtime's
worker threads spin-wait for each other on a core they share.

This script pins itself to N cores (like a small board), then measures
inference latency with the thread count each strategy would choose:

    os.cpu_count()          what the code used to do
    effective_cpu_count()   affinity- and cgroup-quota-aware (the fix)

    python scripts/debug/thread_oversubscription.py --model models/yolo11n_320_fp32.onnx --cores 1
Linux only (needs os.sched_setaffinity).
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from edgevision.backends import load_backend  # noqa: E402
from edgevision.diagnostics import effective_cpu_count  # noqa: E402
from edgevision.preprocess import preprocess  # noqa: E402


def measure(model: str, threads: int, runs: int) -> dict:
    backend = load_backend(model, threads)
    x, _ = preprocess(cv2.imread(str(ROOT / "samples" / "bus.jpg")), backend.input_size, backend.layout)
    for _ in range(5):
        backend.infer(x)
    t = []
    for _ in range(runs):
        t0 = time.perf_counter()
        backend.infer(x)
        t.append((time.perf_counter() - t0) * 1e3)
    t = np.asarray(t)
    return {"threads": threads, "mean_ms": round(t.mean(), 1), "p50_ms": round(np.percentile(t, 50), 1),
            "p95_ms": round(np.percentile(t, 95), 1), "p99_ms": round(np.percentile(t, 99), 1),
            "max_ms": round(t.max(), 1)}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=str(ROOT / "models" / "yolo11n_320_fp32.onnx"))
    p.add_argument("--cores", type=int, nargs="+", default=[1, 2])
    p.add_argument("--runs", type=int, default=100)
    args = p.parse_args()

    host = os.cpu_count()
    all_cores = sorted(os.sched_getaffinity(0))
    rows = []
    for n in args.cores:
        os.sched_setaffinity(0, set(all_cores[:n]))  # behave like an n-core board
        for strategy, threads in (("os.cpu_count()", host), ("effective_cpu_count()", effective_cpu_count())):
            r = {"allowed_cores": n, "strategy": strategy, **measure(args.model, threads, args.runs)}
            rows.append(r)
            print(r, flush=True)
    os.sched_setaffinity(0, set(all_cores))

    print(f"\nmodel: {Path(args.model).name}, host cores: {host}\n")
    print("| Cores allowed | Thread count from | Threads | Mean | p50 | p95 | p99 |")
    print("|---:|---|---:|---:|---:|---:|---:|")
    for r in rows:
        print(f"| {r['allowed_cores']} | `{r['strategy']}` | {r['threads']} | {r['mean_ms']} ms | {r['p50_ms']} ms | "
              f"{r['p95_ms']} ms | {r['p99_ms']} ms |")
    out = ROOT / "results" / "debug" / "thread_oversubscription.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nwritten to {out}")


if __name__ == "__main__":
    main()

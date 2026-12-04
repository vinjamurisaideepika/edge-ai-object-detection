"""Case study 04: "the FPS counter says 12 FPS but the boxes lag by seconds".

A real camera keeps producing frames at its own rate; OpenCV queues them.
If the pipeline is slower than the camera, a naive `cap.read()` loop
processes an ever-older backlog. This script reproduces that with a
simulated 30 FPS camera (so it runs anywhere, also in CI) and measures the
*age* of each frame when its result is ready (capture -> result latency):

  naive         cap.read() in the main loop, driver queue keeps every frame
  latest_frame  edgevision.capture.LatestFrameReader (grab thread, keep newest)

    python scripts/debug/camera_latency.py --infer-ms 80 --seconds 6
"""

from __future__ import annotations

import argparse
import collections
import csv
import sys
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from edgevision.capture import LatestFrameReader  # noqa: E402


class SimulatedCamera:
    """Behaves like cv2.VideoCapture on a live camera: frames are produced at
    `fps` whether or not anyone reads them, and buffered in an unbounded
    queue (worst case; V4L2 buffers a few, GStreamer appsink can buffer many)."""

    def __init__(self, fps: float, seconds: float, buffer: int | None = None):
        self.period = 1.0 / fps
        self.n_frames = int(fps * seconds)
        self.queue: collections.deque = collections.deque(maxlen=buffer)
        self.cond = threading.Condition()
        self.done = False
        threading.Thread(target=self._produce, daemon=True).start()

    def _produce(self):
        t0 = time.perf_counter()
        for i in range(self.n_frames):
            target = t0 + i * self.period
            time.sleep(max(0.0, target - time.perf_counter()))
            with self.cond:
                self.queue.append(time.perf_counter())  # the "frame" is its capture timestamp
                self.cond.notify_all()
        with self.cond:
            self.done = True
            self.cond.notify_all()

    def read(self):
        with self.cond:
            self.cond.wait_for(lambda: self.queue or self.done)
            if not self.queue:
                return False, None
            return True, np.array([self.queue.popleft()])

    def release(self):
        pass


def fake_inference(ms: float) -> None:
    time.sleep(ms / 1000.0)


def run_naive(args) -> list[float]:
    cam, ages = SimulatedCamera(args.fps, args.seconds, args.buffer), []
    while True:
        ok, frame = cam.read()
        if not ok:
            return ages
        fake_inference(args.infer_ms)
        ages.append((time.perf_counter() - float(frame[0])) * 1e3)


def run_latest(args) -> tuple[list[float], int]:
    ages = []
    with LatestFrameReader(SimulatedCamera(args.fps, args.seconds, args.buffer)) as cam:
        while (item := cam.read()) is not None:
            frame, _ = item
            fake_inference(args.infer_ms)
            ages.append((time.perf_counter() - float(frame[0])) * 1e3)
        return ages, cam.dropped


def stats(name: str, ages: list[float], seconds: float, dropped: int | str = "-") -> dict:
    a = np.asarray(ages)
    return {"strategy": name, "processed": len(a), "dropped": dropped,
            "latency_first_ms": round(a[0], 1), "latency_median_ms": round(float(np.median(a)), 1),
            "latency_last_ms": round(a[-1], 1), "latency_max_ms": round(a.max(), 1),
            "result_fps": round(len(a) / seconds, 1)}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--fps", type=float, default=30.0, help="camera frame rate")
    p.add_argument("--infer-ms", type=float, default=80.0, help="simulated pipeline time per frame")
    p.add_argument("--seconds", type=float, default=6.0, help="how long the camera runs")
    p.add_argument("--buffer", type=int, default=None, help="driver queue length (default unbounded)")
    p.add_argument("--no-save", action="store_true", help="do not overwrite results/debug/camera_latency.csv")
    args = p.parse_args()

    t = time.perf_counter()
    naive = run_naive(args)
    naive_s = time.perf_counter() - t
    t = time.perf_counter()
    latest, dropped = run_latest(args)
    latest_s = time.perf_counter() - t
    rows = [stats("naive cap.read()", naive, naive_s), stats("LatestFrameReader", latest, latest_s, dropped)]

    print(f"camera {args.fps:.0f} FPS, pipeline {args.infer_ms:.0f} ms/frame, {args.seconds:.0f} s of video\n")
    print("| Strategy | Frames processed | Dropped | Latency first | median | last | Result FPS |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        print(f"| {r['strategy']} | {r['processed']} | {r['dropped']} | {r['latency_first_ms']} ms | "
              f"{r['latency_median_ms']} ms | {r['latency_last_ms']} ms | {r['result_fps']} |")
    # Regression guard (used in CI): with the fix, a result is never older than
    # roughly one pipeline run + one camera period (+ scheduling slack).
    bound = 2 * args.infer_ms + 1000 / args.fps
    assert rows[1]["latency_median_ms"] < bound, f"LatestFrameReader latency regressed (> {bound:.0f} ms)"
    if args.no_save:
        return
    out = ROOT / "results" / "debug" / "camera_latency.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nwritten to {out}")


if __name__ == "__main__":
    main()

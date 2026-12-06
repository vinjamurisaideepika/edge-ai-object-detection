"""Figures for the README and docs/debugging/ (written to docs/images/).

    python scripts/make_figures.py

Needs the exported models (models/*.onnx, models/debug/*.onnx from
scripts/debug/int8_study.py) and the CSVs in results/debug/.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "debug"))

from edgevision.backends import load_backend  # noqa: E402
from edgevision.pipeline import DetectionPipeline  # noqa: E402
from edgevision.visualize import draw  # noqa: E402

OUT = ROOT / "docs" / "images"
DEBUG = ROOT / "results" / "debug"


def read_csv(path: Path) -> list[dict]:
    with path.open() as fh:
        return list(csv.DictReader(fh))


def caption(img: np.ndarray, text: str) -> np.ndarray:
    bar = np.full((44, img.shape[1], 3), 255, np.uint8)
    cv2.putText(bar, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
    return np.vstack([bar, img])


def run(model: str, frame: np.ndarray, **kw):
    pipe = DetectionPipeline(load_backend(ROOT / model), **kw)
    dets = pipe(frame)
    ms = pipe.times.total_ms()[-1]
    return draw(frame, dets), dets, ms


def side_by_side(panels: list[np.ndarray], height: int = 480) -> np.ndarray:
    resized = [cv2.resize(p, (int(p.shape[1] * height / p.shape[0]), height)) for p in panels]
    gap = np.full((height, 8, 3), 255, np.uint8)
    out = resized[0]
    for p in resized[1:]:
        out = np.hstack([out, gap, p])
    return out


def detection_examples() -> None:
    panels = []
    for name in ("bus.jpg", "zidane.jpg"):
        frame = cv2.imread(str(ROOT / "samples" / name))
        vis, dets, _ = run("models/yolo11n_320_int8.onnx", frame)
        panels.append(caption(vis, f"{name}: {len(dets)} objects (320 INT8 ONNX)"))
    h = 560
    cv2.imwrite(str(OUT / "detections.jpg"), side_by_side(panels, h), [cv2.IMWRITE_JPEG_QUALITY, 85])


def int8_bug_figure() -> None:
    frame = cv2.imread(str(ROOT / "samples" / "bus.jpg"))
    variants = [("models/yolo11n_640_fp32.onnx", "FP32"),
                ("models/debug/yolo11n_640_int8_all_int8.onnx", "all INT8 (bug)"),
                ("models/yolo11n_640_int8.onnx", "INT8, decode in float (fix)")]
    panels = []
    for model, label in variants:
        vis, dets, _ = run(model, frame)
        panels.append(caption(vis, f"{label}: {len(dets)} detections"))
    cv2.imwrite(str(OUT / "int8_zero_detections.jpg"), side_by_side(panels), [cv2.IMWRITE_JPEG_QUALITY, 85])


def bgr_bug_figure() -> None:
    from preprocess_bugs import bgr_not_rgb

    frame = cv2.imread(str(ROOT / "samples" / "zidane.jpg"))
    good, d1, _ = run("models/yolo11n_640_fp32.onnx", frame)
    bad, d2, _ = run("models/yolo11n_640_fp32.onnx", frame, preprocess_fn=bgr_not_rgb)
    panels = [caption(good, f"RGB input (correct): {len(d1)} detections"),
              caption(bad, f"BGR input (bug): {len(d2)} detections")]
    cv2.imwrite(str(OUT / "bgr_vs_rgb.jpg"), side_by_side(panels, 400), [cv2.IMWRITE_JPEG_QUALITY, 85])


def bar(ax, labels, values, color="#4C72B0", fmt="{:.3f}", highlight=None):
    colors = [("#C44E52" if highlight and highlight(lbl, v) else color) for lbl, v in zip(labels, values)]
    bars = ax.barh(labels, values, color=colors)
    for b, v in zip(bars, values):
        ax.text(b.get_width(), b.get_y() + b.get_height() / 2, " " + fmt.format(v), va="center", fontsize=8)
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.3)


def plots() -> None:
    # preprocessing bugs
    rows = read_csv(DEBUG / "preprocess_bugs.csv")
    fig, ax = plt.subplots(figsize=(7, 3.2))
    bar(ax, [r["bug"] for r in rows], [float(r["mAP50_95"]) for r in rows],
        highlight=lambda lbl, v: lbl != "correct")
    ax.set_xlabel("mAP50-95 on COCO128 (640 FP32, our pipeline)")
    ax.set_title("Preprocessing mistakes: none of them crashes")
    fig.tight_layout()
    fig.savefig(OUT / "preprocess_bugs.png", dpi=130)
    plt.close(fig)

    # INT8 study
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2), sharey=True)
    for ax, size in zip(axes, (640, 320)):
        rows = read_csv(DEBUG / f"int8_study_{size}.csv")
        bar(ax, [r["variant"] for r in rows], [float(r["mAP50_95"]) for r in rows],
            highlight=lambda lbl, v: lbl == "all_int8")
        ax.set_title(f"{size} px")
        ax.set_xlabel("mAP50-95 (held-out COCO128[8:64])")
    fig.suptitle("INT8 variants vs FP32")
    fig.tight_layout()
    fig.savefig(OUT / "int8_study.png", dpi=130)
    plt.close(fig)

    # thread oversubscription
    rows = read_csv(DEBUG / "thread_oversubscription.csv")
    cores = sorted({int(r["allowed_cores"]) for r in rows})
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    w = 0.38
    for k, (strategy, color) in enumerate((("os.cpu_count()", "#C44E52"), ("effective_cpu_count()", "#55A868"))):
        sel = [r for r in rows if r["strategy"] == strategy]
        x = np.arange(len(cores)) + (k - 0.5) * w
        mean = [float(r["mean_ms"]) for r in sel]
        p95 = [float(r["p95_ms"]) for r in sel]
        ax.bar(x, mean, w, color=color, label=f"threads from {strategy}")
        ax.errorbar(x, mean, yerr=[np.zeros(len(mean)), np.subtract(p95, mean)], fmt="none", ecolor="k", capsize=3)
    ax.set_xticks(np.arange(len(cores)), [f"{c} core(s)" for c in cores])
    ax.set_ylabel("inference latency (ms)\nbar = mean, whisker = p95")
    ax.set_title("320 FP32 ONNX Runtime, process pinned to N cores")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "thread_oversubscription.png", dpi=130)
    plt.close(fig)


def camera_latency_plot() -> None:
    import argparse

    import camera_latency as cl

    args = argparse.Namespace(fps=30.0, infer_ms=80.0, seconds=6.0, buffer=None)
    naive = cl.run_naive(args)
    latest, _ = cl.run_latest(args)
    args.buffer = 4
    bounded = cl.run_naive(args)
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    for ages, label, color in ((naive, "naive cap.read(), unbounded queue", "#C44E52"),
                               (bounded, "naive cap.read(), 4-frame queue", "#DD8452"),
                               (latest, "LatestFrameReader", "#55A868")):
        ax.plot(np.arange(len(ages)), np.asarray(ages) / 1000, label=label, color=color)
    ax.set_xlabel("processed frame #")
    ax.set_ylabel("frame age when result is ready (s)")
    ax.set_title("30 FPS camera, 80 ms pipeline (simulated)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "camera_latency.png", dpi=130)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    detection_examples()
    int8_bug_figure()
    bgr_bug_figure()
    plots()
    camera_latency_plot()
    for p in sorted(OUT.iterdir()):
        print(p.relative_to(ROOT), f"{p.stat().st_size / 1e3:.0f} kB")


if __name__ == "__main__":
    main()

"""Case study 01: where does INT8 accuracy go?

Builds several INT8 variants of the same FP32 ONNX model, then measures
each one THROUGH OUR OWN PIPELINE (not Ultralytics' validator):

  * mAP on COCO128 images 8..63 (56 images). Images 0..7 are COCO8 (the
    default calibration set), images 64..127 are the second calibration
    set, so no variant is ever tested on an image it was calibrated on.
  * numeric diff of the raw output vs FP32 on samples/bus.jpg,
    split into box channels and class-score channels
  * single-thread inference latency on samples/bus.jpg

Variants (float_nodes = what stays in float32):
  all_int8              nothing in float, coco8           (reproduces the bug)
  coco8                 decode in float, coco8 (8 images) (default export)
  c64                   decode in float, 64 images
  coco8_head_float      whole detection head in float, coco8
  c64_percentile/_entropy  histogram calibration (--histogram; needs a lot of RAM at 640)

    python scripts/debug/int8_study.py --imgsz 640
Writes results/debug/int8_study_<imgsz>.csv and prints a Markdown table.
Needs requirements-export.txt (onnx, onnxruntime.quantization, ultralytics for the dataset).
"""

from __future__ import annotations

import argparse
import csv
import shutil
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from export_models import export_onnx, prepare_calibration_dir, quantize_int8  # noqa: E402

from edgevision.backends import load_backend  # noqa: E402
from edgevision.diagnostics import compare_outputs  # noqa: E402
from edgevision.evaluation import evaluate  # noqa: E402
from edgevision.pipeline import DetectionPipeline  # noqa: E402

SKIP, N_EVAL = 8, 56  # test = COCO128[8:64]; COCO8 == COCO128[0:8]; second calib set = COCO128[64:]


def single_thread_latency_ms(model: Path, frame, runs: int = 30) -> float:
    import time

    import numpy as np

    from edgevision.preprocess import preprocess

    b = load_backend(model, threads=1)
    x, _ = preprocess(frame, b.input_size, b.layout)
    for _ in range(3):
        b.infer(x)
    t = []
    for _ in range(runs):
        t0 = time.perf_counter()
        b.infer(x)
        t.append((time.perf_counter() - t0) * 1e3)
    return round(float(np.median(t)), 1)


def coco128_root() -> Path:
    from ultralytics.data.utils import check_det_dataset

    return Path(check_det_dataset("coco128.yaml")["path"])


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--weights", default="yolo11n.pt")
    p.add_argument("--threads", type=int, default=None)
    p.add_argument("--histogram", action="store_true", help="also percentile/entropy calibration (RAM hungry)")
    args = p.parse_args()

    out_dir = ROOT / "models" / "debug"
    out_dir.mkdir(parents=True, exist_ok=True)
    data = coco128_root()
    images = sorted((data / "images" / "train2017").glob("*.jpg"))
    calib64 = ROOT / "calib" / "coco128_64_127"
    if calib64.exists():
        shutil.rmtree(calib64)
    calib64.mkdir(parents=True)
    for img in images[SKIP + N_EVAL:]:
        shutil.copy(img, calib64 / img.name)
    coco8 = prepare_calibration_dir("coco8")

    fp32 = ROOT / "models" / f"yolo11n_{args.imgsz}_fp32.onnx"
    if not fp32.exists():
        export_onnx(args.weights, args.imgsz, fp32)

    c64 = str(calib64)
    variants = {  # name: (calibration dir, n images, float_nodes, method)
        "fp32 (reference)": (None, None, None, None),
        "all_int8": (coco8, 8, "none", "minmax"),
        "coco8": (coco8, 8, "decode", "minmax"),
        "c64": (c64, 64, "decode", "minmax"),
        "coco8_head_float": (coco8, 8, "head_block", "minmax"),
    }
    if args.histogram:
        variants["c64_percentile"] = (c64, 64, "decode", "percentile")
        variants["c64_entropy"] = (c64, 64, "decode", "entropy")

    bus = cv2.imread(str(ROOT / "samples" / "bus.jpg"))
    ref_pipe = DetectionPipeline(load_backend(fp32, args.threads))
    ref_pipe(bus)
    ref_raw = ref_pipe.last_raw

    rows = []
    for name, (calib, n, float_nodes, method) in variants.items():
        if calib is None:
            model = fp32
        else:
            model = out_dir / f"yolo11n_{args.imgsz}_int8_{name}.onnx"
            quantize_int8(fp32, args.imgsz, calib, n, model, float_nodes=float_nodes, method=method)
        backend = load_backend(model, args.threads)
        acc = evaluate(DetectionPipeline(backend, conf=0.001, iou=0.7, max_det=300), data, limit=N_EVAL, skip=SKIP)
        pipe = DetectionPipeline(backend)
        dets = pipe(bus)
        diff = compare_outputs(ref_raw, pipe.last_raw)
        lat = single_thread_latency_ms(model, bus)
        row = {"variant": name, "size_mb": round(model.stat().st_size / 1e6, 2), "latency_1t_ms": lat,
               "mAP50": round(acc["mAP50"], 4), "mAP50_95": round(acc["mAP50_95"], 4),
               "bus_detections": len(dets),
               "score_max_abs_err": round(diff["score_max_abs_err"], 4),
               "score_cosine": round(diff["score_cosine"], 4),
               "box_mean_abs_err_px": round(diff["box_mean_abs_err"], 3),
               "distinct_score_values": diff["test_distinct_score_values"]}
        rows.append(row)
        print(row, flush=True)

    res = ROOT / "results" / "debug"
    res.mkdir(parents=True, exist_ok=True)
    out = res / f"int8_study_{args.imgsz}.csv"
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("\n| Variant | Size (MB) | mAP50-95 | mAP50 | Score cosine vs FP32 | Distinct score values | Box err (px) |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        print(f"| {r['variant']} | {r['size_mb']} | {r['mAP50_95']:.3f} | {r['mAP50']:.3f} | {r['score_cosine']:.4f} "
              f"| {r['distinct_score_values']} | {r['box_mean_abs_err_px']:.2f} |")
    print(f"\nwritten to {out}")


if __name__ == "__main__":
    main()

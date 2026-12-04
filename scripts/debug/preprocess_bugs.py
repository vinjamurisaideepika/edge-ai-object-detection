"""Case study 02: "the model runs, but detections are bad".

Each entry below is a preprocessing mistake I have made or seen. None of
them crashes: the tensor still has the right shape and dtype, so the only
symptom is worse accuracy. This script injects each mistake into the real
pipeline and measures the damage on COCO128 (mAP, our own evaluator).

    python scripts/debug/preprocess_bugs.py --model models/yolo11n_640_fp32.onnx
"""

from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from edgevision.backends import load_backend  # noqa: E402
from edgevision.evaluation import evaluate  # noqa: E402
from edgevision.pipeline import DetectionPipeline  # noqa: E402
from edgevision.preprocess import LetterboxInfo, letterbox, preprocess  # noqa: E402


def bgr_not_rgb(frame, size, layout="NCHW"):
    """Forgot cv2.cvtColor: OpenCV frames are BGR, the model was trained on RGB."""
    img, info = letterbox(frame, size)
    img = img.astype(np.float32) / 255.0
    return np.ascontiguousarray(img.transpose(2, 0, 1)[None]), info


def reshape_not_transpose(frame, size, layout="NCHW"):
    """HWC -> CHW with reshape() instead of transpose(): same shape, scrambled pixels."""
    img, info = letterbox(frame, size)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return np.ascontiguousarray(img.reshape(1, 3, size, size)), info


def no_normalisation(frame, size, layout="NCHW"):
    """Forgot / 255: values 0..255 instead of 0..1."""
    tensor, info = preprocess(frame, size, layout)
    return tensor * 255.0, info


def padding_not_undone(frame, size, layout="NCHW"):
    """Correct tensor, but boxes are mapped back without subtracting the letterbox padding."""
    tensor, info = preprocess(frame, size, layout)
    return tensor, replace(info, pad_x=0, pad_y=0)


def stretch_resize(frame, size, layout="NCHW"):
    """Plain cv2.resize to a square (aspect ratio distorted). Boxes are mapped
    back correctly by StretchPipeline, so only the distortion is measured."""
    img = cv2.resize(frame, (size, size), interpolation=cv2.INTER_LINEAR)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    # identity mapping: boxes stay in network pixels, rescaled per axis below
    return np.ascontiguousarray(img.transpose(2, 0, 1)[None]), LetterboxInfo(1.0, 0, 0, size, size)


class StretchPipeline(DetectionPipeline):
    def __call__(self, frame):
        dets = super().__call__(frame)
        h, w = frame.shape[:2]
        s = self.backend.input_size
        for d in dets:
            d.x1, d.x2 = d.x1 * w / s, d.x2 * w / s
            d.y1, d.y2 = d.y1 * h / s, d.y2 * h / s
        return dets


BUGS = {
    "correct": (preprocess, "-"),
    "bgr_not_rgb": (bgr_not_rgb, "colour channels swapped"),
    "stretch_resize": (stretch_resize, "aspect ratio distorted (boxes mapped back correctly)"),
    "padding_not_undone": (padding_not_undone, "boxes shifted by the letterbox bar"),
    "no_normalisation": (no_normalisation, "input range 0..255 instead of 0..1"),
    "reshape_not_transpose": (reshape_not_transpose, "HWC->CHW by reshape: pixels scrambled"),
}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=str(ROOT / "models" / "yolo11n_640_fp32.onnx"))
    p.add_argument("--data", default=None, help="YOLO dataset folder (default: COCO128 via ultralytics)")
    args = p.parse_args()
    if args.data is None:
        from ultralytics.data.utils import check_det_dataset

        args.data = check_det_dataset("coco128.yaml")["path"]

    backend = load_backend(args.model)
    rows = []
    for name, (fn, symptom) in BUGS.items():
        cls = StretchPipeline if name == "stretch_resize" else DetectionPipeline
        acc = evaluate(cls(backend, conf=0.001, iou=0.7, max_det=300, preprocess_fn=fn), args.data)
        rows.append({"bug": name, "what_happens": symptom, "mAP50": round(acc["mAP50"], 4),
                     "mAP50_95": round(acc["mAP50_95"], 4)})
        print(rows[-1], flush=True)

    out = ROOT / "results" / "debug" / "preprocess_bugs.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    base = rows[0]["mAP50_95"]
    print(f"\nmodel: {Path(args.model).name}\n\n| Mistake | Effect | mAP50-95 | vs correct |\n|---|---|---:|---:|")
    for r in rows:
        print(f"| `{r['bug']}` | {r['what_happens']} | {r['mAP50_95']:.3f} | {r['mAP50_95'] - base:+.3f} |")
    print(f"\nwritten to {out}")


if __name__ == "__main__":
    main()

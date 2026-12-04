"""Detection accuracy (mAP) computed with *our own* pipeline.

Why not just use Ultralytics' validator? Because it runs its own
preprocessing and NMS. A bug in *our* letterbox, colour conversion or
decode would never show up in its numbers. Evaluating through
`DetectionPipeline` measures exactly the code that runs on the device,
and only needs numpy (no torch / ultralytics on the edge board).

Metric: COCO-style mAP50-95 = mean over classes and over IoU thresholds
0.50:0.05:0.95 of the area under the precision/recall curve
(101-point interpolation, like pycocotools).

Dataset format: YOLO txt labels (`class cx cy w h`, normalised 0..1),
i.e. `images/<split>/x.jpg` + `labels/<split>/x.txt` (COCO128, COCO8, ...).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .postprocess import Detection

IOU_THRESHOLDS = np.linspace(0.5, 0.95, 10)


def box_iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise IoU between boxes a (N,4) and b (M,4), xyxy -> (N, M)."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float64)
    tl = np.maximum(a[:, None, :2], b[None, :, :2])
    br = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.clip(br - tl, 0, None), axis=2)
    area_a = np.prod(a[:, 2:] - a[:, :2], axis=1)
    area_b = np.prod(b[:, 2:] - b[:, :2], axis=1)
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def load_yolo_labels(label_file: Path, img_w: int, img_h: int) -> tuple[np.ndarray, np.ndarray]:
    """Read a YOLO txt label file -> (boxes xyxy in pixels, class ids)."""
    if not label_file.exists():
        return np.zeros((0, 4)), np.zeros((0,), dtype=int)
    rows = [line.split() for line in label_file.read_text().splitlines() if line.strip()]
    if not rows:
        return np.zeros((0, 4)), np.zeros((0,), dtype=int)
    arr = np.array(rows, dtype=np.float64)
    cls = arr[:, 0].astype(int)
    cx, cy, w, h = arr[:, 1] * img_w, arr[:, 2] * img_h, arr[:, 3] * img_w, arr[:, 4] * img_h
    return np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1), cls


@dataclass
class _ImageResult:
    scores: np.ndarray       # (P,)
    pred_cls: np.ndarray     # (P,)
    tp: np.ndarray           # (P, T) bool: prediction is a true positive at IoU threshold t
    gt_cls: np.ndarray       # (G,)


def match_image(dets: list[Detection], gt_boxes: np.ndarray, gt_cls: np.ndarray) -> _ImageResult:
    """Greedy COCO matching: best-scoring prediction first, each GT used once
    per IoU threshold, classes must agree."""
    order = np.argsort([-d.score for d in dets], kind="stable")
    dets = [dets[i] for i in order]
    p_boxes = np.array([[d.x1, d.y1, d.x2, d.y2] for d in dets], dtype=np.float64).reshape(-1, 4)
    p_cls = np.array([d.class_id for d in dets], dtype=int)
    scores = np.array([d.score for d in dets], dtype=np.float64)
    tp = np.zeros((len(dets), len(IOU_THRESHOLDS)), dtype=bool)
    ious = box_iou_matrix(p_boxes, gt_boxes)
    if len(gt_boxes):
        ious[p_cls[:, None] != gt_cls[None, :]] = 0.0  # wrong class never matches
    for t, thr in enumerate(IOU_THRESHOLDS):
        used = np.zeros(len(gt_boxes), dtype=bool)
        for i in range(len(dets)):
            if not len(gt_boxes):
                break
            cand = np.where(~used & (ious[i] >= thr), ious[i], -1.0)
            j = int(cand.argmax())
            if cand[j] >= 0:
                used[j] = True
                tp[i, t] = True
    return _ImageResult(scores, p_cls, tp, np.asarray(gt_cls, dtype=int))


def average_precision(recall: np.ndarray, precision: np.ndarray) -> float:
    """101-point interpolated AP (pycocotools convention)."""
    mpre = np.concatenate([[0.0], precision, [0.0]])
    mrec = np.concatenate([[0.0], recall, [1.0]])
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))  # precision envelope
    points = np.linspace(0, 1, 101)
    idx = np.searchsorted(mrec, points, side="left")
    return float(np.mean([mpre[i] if i < len(mpre) else 0.0 for i in idx]))


def mean_average_precision(results: list[_ImageResult]) -> dict[str, float]:
    """Aggregate per-image matches into mAP50 and mAP50-95 (classes present in GT)."""
    scores = np.concatenate([r.scores for r in results]) if results else np.zeros(0)
    pred_cls = np.concatenate([r.pred_cls for r in results]) if results else np.zeros(0, int)
    tp = np.concatenate([r.tp for r in results]) if results else np.zeros((0, len(IOU_THRESHOLDS)), bool)
    gt_cls = np.concatenate([r.gt_cls for r in results]) if results else np.zeros(0, int)

    order = np.argsort(-scores, kind="stable")
    scores, pred_cls, tp = scores[order], pred_cls[order], tp[order]
    aps = []  # (C, T)
    for c in np.unique(gt_cls):
        n_gt = int((gt_cls == c).sum())
        sel = pred_cls == c
        if not sel.any():
            aps.append(np.zeros(len(IOU_THRESHOLDS)))
            continue
        tpc = np.cumsum(tp[sel], axis=0)
        fpc = np.cumsum(~tp[sel], axis=0)
        recall = tpc / n_gt
        precision = tpc / (tpc + fpc)
        aps.append([average_precision(recall[:, t], precision[:, t]) for t in range(len(IOU_THRESHOLDS))])
    if not aps:
        return {"mAP50": 0.0, "mAP50_95": 0.0, "classes": 0}
    ap = np.asarray(aps)
    return {"mAP50": float(ap[:, 0].mean()), "mAP50_95": float(ap.mean()), "classes": int(len(ap))}


def dataset_pairs(root: str | Path) -> list[tuple[Path, Path]]:
    """(image, label) pairs for a YOLO-format dataset folder."""
    root = Path(root)
    images = sorted(p for p in root.glob("images/**/*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"})
    if not images:
        raise FileNotFoundError(f"no images under {root}/images/")
    pairs = []
    for img in images:
        rel = img.relative_to(root / "images").with_suffix(".txt")
        pairs.append((img, root / "labels" / rel))
    return pairs

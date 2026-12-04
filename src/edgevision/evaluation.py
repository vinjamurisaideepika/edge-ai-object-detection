"""Run the real DetectionPipeline over a labelled dataset and compute mAP."""

from __future__ import annotations

from pathlib import Path

import cv2

from .metrics import dataset_pairs, load_yolo_labels, match_image, mean_average_precision
from .pipeline import DetectionPipeline


def evaluate(pipe: DetectionPipeline, dataset: str | Path, limit: int = 0, skip: int = 0) -> dict[str, float]:
    """mAP of `pipe` on a YOLO-format dataset (images sorted by name).

    skip/limit select images [skip, skip + limit). COCO128's first 8 images
    are the COCO8 images used for INT8 calibration, so `skip=8` keeps the
    calibration data out of the test set (docs/debugging/01-int8-accuracy.md).

    Use a low confidence threshold on the pipeline (conf=0.001, max_det=300)
    so the whole precision/recall curve is measured, as COCO tools do.
    """
    pairs = dataset_pairs(dataset)[skip:]
    if limit:
        pairs = pairs[:limit]
    results = []
    for img_path, label_path in pairs:
        frame = cv2.imread(str(img_path))
        if frame is None:
            raise RuntimeError(f"could not read {img_path}")
        h, w = frame.shape[:2]
        gt_boxes, gt_cls = load_yolo_labels(label_path, w, h)
        results.append(match_image(pipe(frame), gt_boxes, gt_cls))
    out = mean_average_precision(results)
    out["images"] = len(pairs)
    return out

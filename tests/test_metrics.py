"""mAP evaluator: checked on hand-made cases where the answer is known."""

import numpy as np
import pytest

from edgevision.metrics import average_precision, box_iou_matrix, load_yolo_labels, match_image, mean_average_precision
from edgevision.postprocess import Detection


def det(x1, y1, x2, y2, score=0.9, cls=0):
    return Detection(x1, y1, x2, y2, score, cls)


def test_iou_matrix_shape_and_values():
    a = np.array([[0, 0, 10, 10]], float)
    b = np.array([[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]], float)
    np.testing.assert_allclose(box_iou_matrix(a, b), [[1.0, 1 / 3, 0.0]], atol=1e-6)
    assert box_iou_matrix(np.zeros((0, 4)), b).shape == (0, 3)


def test_perfect_predictions_give_map_1():
    gt = np.array([[10, 10, 50, 50], [60, 60, 100, 120]], float)
    r = match_image([det(*gt[0]), det(*gt[1], cls=3)], gt, np.array([0, 3]))
    m = mean_average_precision([r])
    assert m["mAP50"] == pytest.approx(1.0) and m["mAP50_95"] == pytest.approx(1.0)


def test_wrong_class_is_never_a_match():
    gt = np.array([[10, 10, 50, 50]], float)
    r = match_image([det(10, 10, 50, 50, cls=1)], gt, np.array([0]))
    assert not r.tp.any()
    assert mean_average_precision([r])["mAP50"] == 0.0


def test_iou_threshold_sweep():
    # box shifted by s px: IoU = (100-s)/(100+s); s=20 -> 0.667
    # -> true positive at IoU 0.50, 0.55, 0.60, 0.65 (4 of 10 thresholds)
    gt = np.array([[0, 0, 100, 100]], float)
    r = match_image([det(20, 0, 120, 100)], gt, np.array([0]))
    assert r.tp[0].tolist() == [True] * 4 + [False] * 6
    m = mean_average_precision([r])
    assert m["mAP50"] == pytest.approx(1.0)
    assert m["mAP50_95"] == pytest.approx(0.4)


def test_duplicate_detection_counts_as_false_positive():
    gt = np.array([[0, 0, 100, 100]], float)
    r = match_image([det(0, 0, 100, 100, 0.9), det(1, 1, 100, 100, 0.8)], gt, np.array([0]))
    assert r.tp[:, 0].tolist() == [True, False]  # the GT box can only be matched once


def test_average_precision_known_curve():
    # recall reaches 0.5 at precision 1, never more -> AP ~ 0.5 (51 of 101 points)
    ap = average_precision(np.array([0.5]), np.array([1.0]))
    assert ap == pytest.approx(51 / 101)


def test_load_yolo_labels(tmp_path):
    f = tmp_path / "x.txt"
    f.write_text("0 0.5 0.5 0.5 0.25\n16 0.25 0.25 0.1 0.1\n")
    boxes, cls = load_yolo_labels(f, 200, 100)
    assert cls.tolist() == [0, 16]
    np.testing.assert_allclose(boxes[0], [50, 37.5, 150, 62.5])
    assert load_yolo_labels(tmp_path / "missing.txt", 10, 10)[0].shape == (0, 4)

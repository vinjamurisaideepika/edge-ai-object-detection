import numpy as np
import pytest

from edgevision.diagnostics import compare_detections, compare_outputs, effective_cpu_count
from edgevision.postprocess import Detection


def test_effective_cpu_count_respects_cgroup_quota(tmp_path):
    (tmp_path / "cpu.max").write_text("150000 100000\n")  # docker --cpus=1.5
    assert effective_cpu_count(tmp_path) <= 2
    (tmp_path / "cpu.max").write_text("50000 100000\n")  # --cpus=0.5 -> still 1 thread
    assert effective_cpu_count(tmp_path) == 1


def test_effective_cpu_count_unlimited(tmp_path):
    (tmp_path / "cpu.max").write_text("max 100000\n")
    assert effective_cpu_count(tmp_path) >= 1
    assert effective_cpu_count(tmp_path / "does-not-exist") >= 1


def test_compare_outputs_detects_collapsed_scores():
    rng = np.random.default_rng(0)
    ref = rng.random((1, 84, 200)).astype(np.float32)
    broken = ref.copy()
    broken[0, 4:, :] = 0.0  # what a fully-quantized head produced (one distinct score value)
    d = compare_outputs(ref, broken)
    assert d["box_max_abs_err"] == 0.0
    assert d["test_distinct_score_values"] == 1
    assert d["score_cosine"] == pytest.approx(0.0, abs=1e-6)
    assert compare_outputs(ref, ref)["score_cosine"] == pytest.approx(1.0)


def test_compare_outputs_rejects_shape_mismatch():
    with pytest.raises(ValueError):
        compare_outputs(np.zeros((1, 84, 10)), np.zeros((1, 84, 20)))


def test_compare_detections():
    a = [Detection(0, 0, 10, 10, 0.9, 0), Detection(50, 50, 60, 60, 0.8, 2)]
    b = [Detection(0, 0, 10, 11, 0.7, 0), Detection(50, 50, 60, 60, 0.8, 5)]  # 2nd: wrong class
    r = compare_detections(a, b)
    assert r["matched"] == 1 and r["recall_vs_ref"] == 0.5

"""Debugging helpers: the tools I reach for when an edge model "works on the
laptop but not on the board".

* effective_cpu_count()  how many cores can this process REALLY use?
* inspect_model()        input/output shapes, dtypes, quantization params, op mix
* compare_outputs()      numeric diff between two raw model outputs
* compare_detections()   do two models find the same objects?
"""

from __future__ import annotations

import math
import os
from collections import Counter
from pathlib import Path

import numpy as np

from .postprocess import Detection


def effective_cpu_count(cgroup_root: str | Path = "/sys/fs/cgroup") -> int:
    """CPUs this process may actually run on.

    os.cpu_count() returns the number of cores of the *host*. Inside a
    container started with `--cpus=1`, or a process pinned with `taskset`,
    that is wrong, and giving ONNX Runtime / TFLite that many threads makes
    them fight over too few cores (see docs/debugging/03-thread-oversubscription.md).

    Takes the minimum of
      * the CPU affinity mask (taskset, cpusets)
      * the cgroup v2 CPU quota (docker --cpus), rounded up
    """
    try:
        n = len(os.sched_getaffinity(0))
    except AttributeError:  # macOS / Windows
        n = os.cpu_count() or 1
    try:
        quota, period = (Path(cgroup_root) / "cpu.max").read_text().split()
        if quota != "max":
            n = min(n, max(1, math.ceil(int(quota) / int(period))))
    except (OSError, ValueError):
        pass
    return max(1, n)


# --------------------------------------------------------------------- inspect
def inspect_model(model_path: str | Path) -> dict:
    """Describe a model file without running it on real data."""
    path = Path(model_path)
    info: dict = {"file": path.name, "size_mb": round(path.stat().st_size / 1e6, 2)}
    if path.suffix == ".onnx":
        import onnxruntime as ort

        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        info["inputs"] = [{"name": i.name, "shape": i.shape, "dtype": i.type} for i in sess.get_inputs()]
        info["outputs"] = [{"name": o.name, "shape": o.shape, "dtype": o.type} for o in sess.get_outputs()]
        try:
            import onnx

            ops = Counter(n.op_type for n in onnx.load(str(path), load_external_data=False).graph.node)
            info["ops"] = dict(ops.most_common())
            q = ops.get("QuantizeLinear", 0)
            info["quantized"] = q > 0
            info["quant_nodes"] = q
        except ImportError:
            info["ops"] = "install onnx to list operators"
    elif path.suffix == ".tflite":
        from .backends import _load_tflite_interpreter

        interp = _load_tflite_interpreter()(model_path=str(path))
        interp.allocate_tensors()

        def describe(d):
            scale, zero = d["quantization"]
            return {"name": d["name"], "shape": d["shape"].tolist(), "dtype": np.dtype(d["dtype"]).name,
                    "scale": float(scale), "zero_point": int(zero)}

        info["inputs"] = [describe(d) for d in interp.get_input_details()]
        info["outputs"] = [describe(d) for d in interp.get_output_details()]
        # A model can take float input/output and still run int8 inside
        # (the converter inserts quantize/dequantize at the edges).
        dtypes = Counter(np.dtype(t["dtype"]).name for t in interp.get_tensor_details())
        info["tensor_dtypes"] = dict(dtypes)
        info["quantized"] = dtypes.get("int8", 0) + dtypes.get("uint8", 0) > 0
    else:
        raise ValueError(f"cannot inspect {path.suffix} files")
    return info


# --------------------------------------------------------------------- compare
def _to_candidates_first(raw: np.ndarray) -> np.ndarray:
    pred = np.asarray(raw, dtype=np.float32)
    if pred.ndim == 3:
        pred = pred[0]
    return pred.T if pred.shape[0] < pred.shape[1] else pred  # (N, 4 + C)


def compare_outputs(ref: np.ndarray, test: np.ndarray, num_box: int = 4) -> dict[str, float]:
    """Numeric diff of two YOLO raw outputs, split into box and score channels.

    Splitting matters: box coordinates are 0..640, class scores 0..1. A
    max-abs-error of 2.0 is harmless for a box and catastrophic for a score.
    """
    a, b = _to_candidates_first(ref), _to_candidates_first(test)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch {a.shape} vs {b.shape}")

    def cos(x, y):
        x, y = x.ravel().astype(np.float64), y.ravel().astype(np.float64)
        return float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-12))

    box_a, box_b = a[:, :num_box], b[:, :num_box]
    sc_a, sc_b = a[:, num_box:], b[:, num_box:]
    return {
        "box_max_abs_err": float(np.abs(box_a - box_b).max()),
        "box_mean_abs_err": float(np.abs(box_a - box_b).mean()),
        "score_max_abs_err": float(np.abs(sc_a - sc_b).max()),
        "score_mean_abs_err": float(np.abs(sc_a - sc_b).mean()),
        "score_cosine": cos(sc_a, sc_b),
        "ref_max_score": float(sc_a.max()),
        "test_max_score": float(sc_b.max()),
        "test_distinct_score_values": int(np.unique(sc_b).size),
    }


def compare_detections(ref: list[Detection], test: list[Detection], iou_threshold: float = 0.5) -> dict:
    """Match detections of two models (same class, IoU >= threshold)."""
    from .metrics import box_iou_matrix

    if not ref and not test:
        return {"ref": 0, "test": 0, "matched": 0, "recall_vs_ref": 1.0, "mean_iou": 1.0}
    rb = np.array([[d.x1, d.y1, d.x2, d.y2] for d in ref]).reshape(-1, 4)
    tb = np.array([[d.x1, d.y1, d.x2, d.y2] for d in test]).reshape(-1, 4)
    ious = box_iou_matrix(rb, tb)
    if ious.size:
        same = np.array([[r.class_id == t.class_id for t in test] for r in ref]).reshape(ious.shape)
        ious = np.where(same, ious, 0.0)
    matched, used, iou_sum = 0, set(), 0.0
    for i in range(len(ref)):
        if not len(test):
            break
        j = int(np.argmax([ious[i, k] if k not in used else -1 for k in range(len(test))]))
        if j not in used and ious[i, j] >= iou_threshold:
            used.add(j)
            matched += 1
            iou_sum += ious[i, j]
    return {"ref": len(ref), "test": len(test), "matched": matched,
            "recall_vs_ref": matched / len(ref) if ref else 1.0,
            "mean_iou": iou_sum / matched if matched else 0.0}

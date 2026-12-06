# 01 - INT8 quantization: zero detections, a leaky test set, and the real accuracy cost

**Reproduce:** `python scripts/debug/int8_study.py --imgsz 640` (and `--imgsz 320 --histogram`)
**Raw data:** [`results/debug/int8_study_640.csv`](../../results/debug/int8_study_640.csv),
[`results/debug/int8_study_320.csv`](../../results/debug/int8_study_320.csv)
**Tools:** `edgevision compare`, `edgevision inspect`, `edgevision eval`

Static INT8 quantization (ONNX Runtime, QDQ format, per-channel weights) makes
YOLO11n **3.3x smaller** (10.7 MB to 3.3 MB). This page covers three problems
found while doing it.

---

## Part A - The quantized model detects nothing

### Symptom
The first fully quantized model loaded and ran without errors, and was even the
fastest variant. But it returned **0 detections** on every image, at every
confidence threshold.

### How it was found
`edgevision compare` runs the same frame through FP32 and INT8 and diffs the
raw output tensor, **split into box channels and class-score channels**:

```
$ python -m edgevision compare --ref models/yolo11n_640_fp32.onnx \
      --test models/debug/yolo11n_640_int8_all_int8.onnx --source samples/bus.jpg
frame 0: {"ref": 5, "test": 0, "matched": 0, "box_mean_abs_err": 5.3703,
          "score_cosine": 0.0, "ref_max_score": 0.9392, "test_max_score": 0.0,
          "test_distinct_score_values": 1}
```

The boxes were roughly right (5 px mean error), but **every class score was
exactly 0.0**. There was only one distinct value among 672,000 scores (80 classes x 8400 candidates). So the
network itself was fine, and something at the very end destroyed the scores.

### Root cause
Reading the scale and zero point of the last `QuantizeLinear` node
(`output0_QuantizeLinear`, fed by `/model.23/Concat_3`):

```
scale = 2.567554, zero_point = 4   ->  representable range about -10 ... 644
```

YOLO's head **concatenates box coordinates (0...640 px) and class
probabilities (0...1) into one tensor**, and INT8 gives that tensor *one*
scale. One quantization step is 2.57, so every probability rounds to the zero
point: `round(0.94 / 2.57) + 4 = 4`, which dequantizes to `0.0`.

### Fix
Keep the decode part of the head (the DFL, the box arithmetic, the sigmoid, the
concat) in float32 with `nodes_to_exclude` (`--float-nodes decode`, the default in
`scripts/export_models.py`). The convolutions, about 99 % of the compute,
stay INT8. Model size: 3.27 MB instead of 3.22 MB.

![FP32 vs broken INT8 vs fixed INT8](../images/int8_zero_detections.jpg)

| 640 px, COCO128 test split | mAP50-95 | detections on bus.jpg | distinct score values |
|---|---:|---:|---:|
| FP32 | 0.505 | 5 | 6225 |
| everything INT8 | **0.000** | 0 | 1 |
| INT8, decode in float | 0.485 | 5 | 295 |

---

## Part B - The calibration images were also test images

### Symptom
No symptom in the numbers, which is what makes it dangerous. The export
script calibrated on **COCO8** and evaluated on **COCO128**, and its docstring
claimed they were disjoint.

### How it was found
When a second calibration set was built from COCO128 itself, the file names
of COCO8 (`000000000009.jpg`, `...025`, `...030`, ...) turned out to be
**exactly the first 8 file names of COCO128**. The files are not byte-identical
(different JPEG encoding, so a hash check would say "different"), but they
have the same resolution and a mean pixel difference of only 3 to 13 grey
levels. They are the same photos.

### Measured effect
The INT8 model barely loses anything on the images it was calibrated on, but
it does on unseen images:

| 640 px model | FP32 mAP50-95 | INT8 mAP50-95 | INT8 loss |
|---|---:|---:|---:|
| the 8 calibration images | 0.825 | 0.823 | -0.002 |
| the other 120 COCO128 images | 0.495 | 0.463 | **-0.032** |

Here the overlap was only 8 of 128 images, so the headline number moved by
only 0.1 point (-3.1 with the leak, -3.2 without). With a bigger overlap the
same mistake would hide a real accuracy loss.

### Fix
- `edgevision eval --skip 8` excludes the calibration images. All INT8 numbers
  in this repository use held-out images only.
- The study uses three disjoint splits: COCO128[0:8] = COCO8 (calibration A),
  COCO128[8:64] (test), COCO128[64:128] (calibration B).
- The false claim in `export_models.py` was corrected.

---

## Part C - Where the remaining ~2 points go, and what helps

All variants below keep at least the decode in float. They are tested on
COCO128[8:64] (56 images, never used for calibration) through the deployed
pipeline. Latency: ONNX Runtime with 1 thread, median of 30 runs, cloud x86
VM. Differences of about 5 ms between INT8 variants with the same graph are
noise.

![INT8 variants](../images/int8_study.png)

**640 x 640**

| Variant | Size | 1-thread latency | mAP50-95 | Score cosine vs FP32 |
|---|---:|---:|---:|---:|
| FP32 | 10.74 MB | 72.5 ms | **0.505** | 1.000 |
| INT8, 8 calibration images (COCO8) | 3.27 MB | 48.0 ms | 0.485 | 0.989 |
| INT8, 64 calibration images | 3.27 MB | 42.5 ms | 0.484 | 0.975 |
| INT8, whole detection head in float | 4.57 MB | 50.5 ms | **0.489** | 0.988 |

**320 x 320**

| Variant | Size | 1-thread latency | mAP50-95 | Score cosine vs FP32 |
|---|---:|---:|---:|---:|
| FP32 | 10.62 MB | 14.1 ms | **0.372** | 1.000 |
| INT8, 8 calibration images (COCO8) | 3.14 MB | 10.6 ms | 0.362 | 0.991 |
| INT8, 64 calibration images | 3.14 MB | 9.6 ms | 0.356 | 0.994 |
| INT8, 64 images, Percentile calibration | 3.14 MB | 10.9 ms | 0.359 | 0.993 |
| INT8, 64 images, Entropy calibration | 3.14 MB | 9.6 ms | 0.356 | 0.994 |
| INT8, whole detection head in float | 4.44 MB | 10.8 ms | **0.372** | 0.991 |

### Findings
1. **More calibration images did not help.** 64 images were no better than 8,
   and slightly worse at 320 (0.356 vs 0.362; with only 56 test images that is
   within noise). With MinMax calibration, more images can only widen the
   ranges, which makes the quantization steps coarser.
2. **The detection head is the sensitive part.** Keeping the whole head
   (`model.23`) in float recovers *all* the lost accuracy at 320
   (0.372 = FP32), and about a fifth of it at 640. It costs 1.3 MB; the latency difference
   (0.2 to 2.5 ms) is within the measurement noise. At 640 the remaining loss sits in the backbone/neck, so the next
   step would be a per-layer sensitivity sweep (quantize one block at a time).
3. **Percentile calibration was worse**, not better (0.359 vs 0.362). At
   640 px with 64 images it was **OOM-killed at about 14 GB RSS** (kernel log:
   `Memory cgroup out of memory: Killed process ... anon-rss:13938120kB`):
   ONNX Runtime's histogram calibrator keeps every intermediate activation in RAM.
   Calibration belongs on a workstation, never on the device.
4. **Open question:** in ONNX Runtime 1.32, Entropy calibration produced a model
   that is **byte-identical** (same MD5) to MinMax, although the log says the
   entropy thresholds were computed. Not investigated further yet. It is noted
   here rather than presented as a result.

### Decision
- **Default:** INT8 with the decode in float. It is the smallest (3.3 MB) and
  fastest ONNX variant, at about -2 to -3 mAP points.
- **When accuracy matters at 320 px:** `--float-nodes head_block` (4.4 MB, no
  measurable accuracy loss).

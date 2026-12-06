# 02 - Preprocessing mismatch: "it runs, but detections are worse"

**Reproduce:** `python scripts/debug/preprocess_bugs.py --model models/yolo11n_640_fp32.onnx`
**Raw data:** [`results/debug/preprocess_bugs.csv`](../../results/debug/preprocess_bugs.csv)

## Symptom

A preprocessing mistake almost never crashes. The tensor still has shape
`(1, 3, 640, 640)` and dtype `float32`, ONNX Runtime accepts it, and boxes
still appear on the screen. The only symptom is that the detector is
*somewhat* worse, which is easy to blame on the model, the camera or the
lighting.

## How it was found

Two tools in this repo make these bugs visible:

1. **A tensor-level reference check.** `preprocess()` is compared pixel for pixel
   against the Ultralytics `LetterBox` reference: max abs difference `0.0`
   on all 20 COCO128 images that were checked.
2. **mAP through the deployed pipeline** (`edgevision eval`). The
   Ultralytics validator runs *its own* preprocessing, so it can never
   detect a bug in *ours*. `scripts/debug/preprocess_bugs.py` injects each
   mistake into the real `DetectionPipeline` (the `preprocess_fn`
   argument) and measures the damage.

## Measurements

YOLO11n 640 FP32 (ONNX Runtime), COCO128 (128 images), conf 0.001, NMS IoU 0.7:

| Mistake | What goes wrong | mAP50-95 | vs correct |
|---|---|---:|---:|
| `correct` | - | 0.503 | - |
| `bgr_not_rgb` | `cv2.cvtColor` forgotten, OpenCV frames are BGR | 0.428 | -0.075 |
| `stretch_resize` | `cv2.resize` to a square, aspect ratio distorted (boxes mapped back correctly) | 0.449 | -0.054 |
| `padding_not_undone` | boxes not shifted back by the letterbox bar | 0.056 | -0.447 |
| `no_normalisation` | input 0..255 instead of 0..1 | 0.000 | -0.503 |
| `reshape_not_transpose` | HWC to CHW with `reshape` instead of `transpose` | 0.001 | -0.503 |

![preprocessing bugs](../images/preprocess_bugs.png)

The same image through the same model, with correct RGB input and with the BGR bug:

![RGB vs BGR](../images/bgr_vs_rgb.jpg)

## Root cause and lessons

- The **dangerous** bugs are the *small* ones. Swapping BGR/RGB costs 15 % of
  the accuracy (0.503 to 0.428), but the demo still looks fine: people are
  still found, just with lower confidence and more misses on colour-dependent
  classes. Without a number I would not have noticed.
- The catastrophic ones (no normalisation, reshape instead of transpose)
  are easy to spot, *if* I look at the scores instead of just the frame rate.
- `padding_not_undone` is a postprocessing bug that looks like a model bug:
  every box is shifted down by the letterbox bar (80 px for a 640x480 frame), so
  IoU with the ground truth drops below 0.5 for most objects.

## Fix / guard rails

- One `preprocess()` function, used by inference, calibration (INT8) and
  evaluation, so the three can never disagree.
- Unit tests for the letterbox geometry and the box un-mapping
  (`tests/test_pipeline.py`, `tests/test_end_to_end.py`).
- `edgevision eval` gives the accuracy of the code that really runs on
  the device, not of a reference implementation.

# Reference results: cloud x86_64 VM (not the target hardware)

Measured on a cloud VM with **4 vCPUs (Intel Xeon @ 2.3 GHz), x86_64, Python 3.13,
ONNX Runtime 1.32, ai-edge-litert 2.4**, with the code in this repository.
They are here so the pipeline's numbers can be compared with something. The
**target** numbers come from the ARM64 container and go in [`results/`](../../results).

- `benchmark.csv`: `edgevision benchmark --runs 100` (default threads = 4)
- `benchmark_1thread.csv`: the same with `--threads 1`
- `accuracy.csv`: `edgevision eval --skip 8` (our pipeline, COCO128 without the
  8 COCO8 calibration images = 120 images)
- `accuracy_ultralytics_val.csv`: `scripts/evaluate.py` (Ultralytics validator, all 128 images)
- `tradeoff.png`, `REPORT.md`: `python scripts/make_report.py --dir docs/reference-x86`

| Model | Runtime | Size (MB) | Inference 4 threads (ms) | p95 (ms) | Inference 1 thread (ms) | End-to-end FPS (4 thr.) | mAP50-95 |
|---|---|---:|---:|---:|---:|---:|---:|
| yolo11n_320_int8.tflite | LiteRT | 3.2 | **3.8** | 4.5 | **7.0** | **209.9** | 0.364 |
| yolo11n_320_fp32.tflite | LiteRT | 10.7 | 7.9 | 9.8 | 19.4 | 111.0 | 0.371 |
| yolo11n_320_int8.onnx | ONNX Runtime | 3.1 | 9.3 | 11.3 | 10.0 | 92.2 | 0.368 |
| yolo11n_320_fp32.onnx | ONNX Runtime | 10.6 | 10.6 | 12.1 | 14.9 | 82.6 | 0.371 |
| yolo11n_640_int8.onnx | ONNX Runtime | 3.3 | 27.5 | 30.9 | 48.4 | 31.5 | 0.463 |
| yolo11n_640_fp32.onnx | ONNX Runtime | 10.7 | 30.8 | 38.9 | 69.7 | 28.1 | **0.495** |

![trade-offs](tradeoff.png)

Observations (x86, so treat them as hypotheses to check on ARM64):
- **LiteRT INT8 is the fastest by far** (3.8 ms, 2.4x faster than ONNX Runtime
  INT8 at the same resolution). LiteRT runs it through its XNNPACK delegate,
  which has optimised int8 kernels.
- **ONNX Runtime INT8 hardly helps with 4 threads** (27.5 vs 30.8 ms at 640) but
  clearly helps with 1 thread (48.4 vs 69.7 ms, 1.44x). The QDQ int8 kernels
  scale worse across threads than the fp32 ones.
- **Halving the resolution** is the biggest lever: about 3x faster, at a cost of
  12 mAP points (small objects disappear).
- For the fastest model, pre- and postprocessing take 0.9 ms of the 4.8 ms
  end-to-end time (about 20 %, see `pre_mean_ms` and `post_mean_ms` in the CSV).
  At this speed they are no longer negligible.

Cross-check of the evaluator: for 640 FP32 on all 128 images, `edgevision eval`
gives mAP50-95 **0.503** and the Ultralytics validator **0.508**. The remaining
difference is expected: Ultralytics' validator uses multi-label NMS (one box can
count for several classes) and its own AP interpolation. Our evaluator measures
the single-label NMS that the deployed pipeline actually uses.

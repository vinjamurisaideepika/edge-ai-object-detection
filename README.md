# Edge AI Object Detection on an Embedded Linux Platform

[![tests](https://github.com/vinjamurisaideepika/edge-ai-object-detection/actions/workflows/tests.yml/badge.svg)](https://github.com/vinjamurisaideepika/edge-ai-object-detection/actions/workflows/tests.yml)
![python](https://img.shields.io/badge/python-3.10%E2%80%933.12-blue)
![target](https://img.shields.io/badge/target-ARM64%20Linux%20(Raspberry%20Pi%20class)-informational)

A real-time **object detection pipeline for resource-constrained ARM64 Linux
devices**. It uses YOLO11n, exported to **ONNX Runtime** and **LiteRT (TFLite)**,
with **INT8 quantization**. The repository is built around measuring and
debugging the model, not just running it: every stage is timed, accuracy is
measured through the code that runs on the device, and each problem found is
written up as a reproducible case study.

**Highlights**

- Modular pipeline: capture, preprocess, inference backend, postprocess, visualize. Each stage is unit-tested and timed separately.
- Three interchangeable backends (ONNX Runtime, LiteRT/TFLite, PyTorch reference) behind one API. The device only needs `numpy`, `opencv` and the runtimes.
- Its own **mAP evaluator** (numpy only) that tests the *deployed* pipeline, not a reference implementation. It agrees with the Ultralytics validator within 0.005 mAP on FP32.
- **Debugging toolkit**: `edgevision compare` (diff two models tensor by tensor), `inspect` (I/O, dtypes, quantization params), `eval`, and a CPU-quota-aware thread count.
- **Four debugging case studies with measured numbers**, each with a script that reproduces it (see below).
- CI on x86 **and native ARM64** runners, plus a Docker check that the container respects its CPU quota.

---

## Debugging case studies

Every row below links to a write-up with the symptom, how it was found, the
root cause, the fix and how the fix was verified, plus the script that
reproduces the numbers.

| # | Symptom | Root cause | Fix | Measured |
|---|---|---|---|---|
| [01](docs/debugging/01-int8-accuracy.md) | INT8 model runs, fastest variant, **0 detections** | Box coords (0..640) and class scores (0..1) share one INT8 scale (2.57), so every score rounds to 0 | Keep the decode part of the head in float (`--float-nodes decode`) | mAP 0.000 → 0.485 (FP32: 0.505) |
| [01](docs/debugging/01-int8-accuracy.md#part-b---the-calibration-images-were-also-test-images) | None visible: the INT8 accuracy looked fine | COCO8 calibration images = first 8 COCO128 test images, re-encoded, so a hash check misses it | Disjoint splits, `eval --skip 8` | INT8 loss −0.002 on calibration images vs −0.032 on unseen ones |
| [01](docs/debugging/01-int8-accuracy.md#part-c---where-the-remaining-2-points-go-and-what-helps) | INT8 still ~2 mAP points behind FP32 | The detection head is the most sensitive part; more calibration data did not help | Head in float: `--float-nodes head_block` | 320 px: 0.362 → **0.372 (= FP32)** for +1.3 MB |
| [02](docs/debugging/02-preprocessing-mismatch.md) | "Runs fine", but detections are worse | 5 classic preprocessing bugs, none of which crash | One shared `preprocess()`, tensor-level reference check, mAP via own pipeline | BGR/RGB swap: −0.075 mAP, a silent 15 % loss |
| [03](docs/debugging/03-thread-oversubscription.md) | 1-core box 4x slower than expected, high jitter | `os.cpu_count()` ignores `docker --cpus` and `taskset`, so ONNX Runtime threads oversubscribe the core | `effective_cpu_count()` (affinity mask + cgroup `cpu.max`) | 1 core: 69.4 → **15.8 ms** mean, p95 94.7 → 16.1 ms |
| [04](docs/debugging/04-camera-latency.md) | 12 FPS, but boxes lag seconds behind reality | Camera queues frames faster than the model consumes them, so the backlog grows | `LatestFrameReader`: grab thread keeps only the newest frame | Latency after 6 s: **8468 ms → 126 ms**, same FPS |

The general approach: **measure first**. Use the per-stage timers, the
environment recorded in every benchmark row, raw-tensor diffs split by
channel type, and accuracy measured through the deployed code. Then change one
thing at a time and keep the reproduction as a script or CI check, so the bug
cannot come back unnoticed.

---

## Architecture

```mermaid
flowchart LR
    A["capture.py<br/>camera / video / images<br/>LatestFrameReader"] --> B["preprocess.py<br/>letterbox, BGR→RGB,<br/>NCHW / NHWC, 0..1"]
    B --> C{"backends.py"}
    C -->|.onnx| D[ONNX Runtime]
    C -->|.tflite| E["LiteRT / TFLite<br/>(int8 I/O aware)"]
    C -->|.pt| F[PyTorch reference]
    D & E & F --> G["postprocess.py<br/>decode YOLO, class-aware NMS,<br/>undo letterbox"]
    G --> H["visualize.py<br/>boxes + FPS"]
    P["pipeline.py: per-stage timers (pre / infer / post)"] -.-> B & C & G
```

| Module | Responsibility | Notes |
|---|---|---|
| `capture.py` | `FrameSource` (webcam / video / image / folder), `LatestFrameReader` | Live sources drop stale frames instead of queueing them ([04](docs/debugging/04-camera-latency.md)) |
| `preprocess.py` | Letterbox to a square input, BGR to RGB, layout, scaling | Pixel-identical to the Ultralytics reference (max diff 0.0) |
| `backends.py` | One class per runtime, all with the same `infer()` | Reads input size and layout from the model; quantizes int8 inputs with the model's own scale and zero point |
| `postprocess.py` | Decode `(1, 84, N)`, threshold, class-aware NMS, map boxes back | NMS stops early at `max_det` (matters at conf = 0.001) |
| `pipeline.py` | Glue + `StageTimes` (mean / p50 / p95 per stage) | `preprocess_fn` is injectable, so debug scripts can inject bugs |
| `metrics.py`, `evaluation.py` | COCO-style mAP50 / mAP50-95 (101-point AP) | numpy only, runs on the device |
| `diagnostics.py` | `effective_cpu_count`, `inspect_model`, `compare_outputs`, `compare_detections` | The debugging toolkit |

## Results

### Target platform (ARM64 container)

The pipeline runs in an **ARM64 (aarch64) Debian container**, the same CPU
architecture and OS family as a Raspberry Pi 4/5. Docker CPU and memory limits
emulate small boards: `pi4` = 4 cores / 4 GB, `tiny` = 1 core / 1 GB.

<!-- TODO: run the commands in "Quick start" on your Mac, then paste results/REPORT.md here
     and uncomment the chart. Do not copy numbers from the x86 reference below. -->

| Model | Profile | Inference (ms) | p95 (ms) | End-to-end FPS | mAP50-95 |
|---|---|---:|---:|---:|---:|
| yolo11n_320_int8.tflite | pi4 | _TODO_ | _TODO_ | _TODO_ | 0.364 |
| yolo11n_320_int8.onnx | pi4 | _TODO_ | _TODO_ | _TODO_ | 0.368 |
| yolo11n_640_fp32.onnx | pi4 | _TODO_ | _TODO_ | _TODO_ | 0.495 |
| yolo11n_320_int8.tflite | tiny | _TODO_ | _TODO_ | _TODO_ | 0.364 |

<!-- ![ARM64 trade-offs](results/tradeoff.png) -->

mAP does not depend on the hardware, so that column is already measured
(`edgevision eval --skip 8`, 120 COCO128 images).

### Reference (cloud x86_64 VM, 4 vCPUs)

Full table, CSVs and notes: [docs/reference-x86](docs/reference-x86/README.md).

| Model | Size | Inference (4 threads) | Inference (1 thread) | mAP50-95 |
|---|---:|---:|---:|---:|
| 320 INT8, LiteRT | 3.2 MB | **3.8 ms** | **7.0 ms** | 0.364 |
| 320 FP32, ONNX Runtime | 10.6 MB | 10.6 ms | 14.9 ms | 0.371 |
| 640 INT8, ONNX Runtime | 3.3 MB | 27.5 ms | 48.4 ms | 0.463 |
| 640 FP32, ONNX Runtime | 10.7 MB | 30.8 ms | 69.7 ms | **0.495** |

![x86 reference trade-offs](docs/reference-x86/tradeoff.png)

Trade-offs, briefly: INT8 makes the model **3.3x smaller**. Whether it is also
faster depends on the runtime: it is 2.1x faster with LiteRT/XNNPACK but barely
faster with multi-threaded ONNX Runtime. Halving the input resolution is the
biggest speed lever (about 3x faster) but costs about 12 mAP points.

## Quick start

```bash
# 1. on the development machine: export + quantize models (heavier tools, not needed on the device)
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements-export.txt && pip install -e .
python scripts/export_models.py --tflite            # models/yolo11n_{640,320}_{fp32,int8}.{onnx,tflite}

# 2. accuracy through the deployed pipeline (COCO128 minus the 8 calibration images)
python -m edgevision eval --model models/yolo11n_320_int8.onnx --data datasets/coco128 --skip 8

# 3. inside the ARM64 "edge device" container
docker compose build
docker compose run --rm pi4  detect    --model models/yolo11n_320_int8.tflite --source samples
docker compose run --rm pi4  benchmark --models models/*.onnx models/*.tflite --source samples
docker compose run --rm tiny benchmark --models models/*.onnx models/*.tflite --source samples --output results/benchmark_tiny.csv

# 4. table + chart
python scripts/make_report.py
```

Live webcam (run natively, because Docker on macOS cannot access cameras):
`python -m edgevision detect --model models/yolo11n_320_int8.onnx --source 0 --show`
(prints the age of every frame. `--no-drop` turns off the stale-frame dropping, for comparison).

## Debugging toolkit

```bash
# What is inside this model? Shapes, dtypes, quantization scale/zero point, op histogram
python -m edgevision inspect models/yolo11n_640_int8.onnx models/yolo11n_320_int8.tflite

# Where do two models diverge? Detection matching + raw-tensor diff, boxes and scores separately
python -m edgevision compare --ref models/yolo11n_640_fp32.onnx --test models/yolo11n_640_int8.onnx --source samples

# Reproduce the case studies
python scripts/debug/int8_study.py --imgsz 320 --histogram
python scripts/debug/preprocess_bugs.py
python scripts/debug/thread_oversubscription.py --cores 1 2 4
python scripts/debug/camera_latency.py --infer-ms 80
```

## Tests and CI

```bash
pip install -r requirements-dev.txt
python -m pytest -q      # 27 tests, no model download needed
ruff check .
```

- Unit tests: letterbox geometry, IoU/NMS, YOLO decoding, mAP on hand-made cases
  (perfect, wrong class, duplicate, IoU-threshold sweep), the cgroup quota parser,
  and `LatestFrameReader` ordering and dropping.
- End-to-end tests: a **synthetic ONNX model** built in the test (no download)
  checks backend, decode, box un-mapping and the CLI commands (`detect`,
  `benchmark`, `compare`, `eval`).
- GitHub Actions: ruff, pytest on Python 3.10 and 3.12 (x86) and 3.11 on a **native
  ARM64 runner**, the camera-latency regression check, and an ARM64 Docker build
  started with `--cpus=1` to check that the quota is detected.

## Project layout

```
src/edgevision/    capture  preprocess  backends  postprocess  pipeline  visualize
                   metrics  evaluation  diagnostics  cli
scripts/           export_models.py  evaluate.py (Ultralytics cross-check)  make_report.py
scripts/debug/     int8_study.py  preprocess_bugs.py  thread_oversubscription.py  camera_latency.py
docs/debugging/    01-04 case studies
docs/reference-x86 reference measurements (CSV + chart)
results/           target (ARM64) results; results/debug/ = case-study data
docker/            Dockerfile (python:3.11-slim, linux/arm64)
tests/             pytest suite
```

## What I learned

<!-- TODO: 3-5 bullets in your own words, e.g. which result surprised you and what you would do next on a real Raspberry Pi -->

---

*Model weights: YOLO11n by Ultralytics (AGPL-3.0). The export script downloads them; they are not stored in this repository.
COCO8/COCO128 are subsets of the COCO dataset (CC BY 4.0).*

# Beginner guide: Edge AI Object Detection

This guide explains the project in plain words. Every technical word is
explained the first time it appears. After reading it you should be able to
run it on your Mac, find your way around the code, debug it step by step,
and explain it to an interviewer.

The README and the four write-ups in `docs/debugging/` are the detailed
technical versions. Read this first.

---

## 1. The project in one minute

**What it does:** you give it a picture (or a video, or a webcam). It draws
boxes around the objects it recognises, e.g. "person 0.91", "bus 0.87".

**What "edge" means:** the detection runs **on the small device itself**
(a camera box, a robot, a car computer), not on a big server in the cloud.
Small devices have few CPU cores, little memory and no big graphics card. So
the project is about making a detector **small and fast enough**, and
proving that it is still **accurate**.

**The detector:** YOLO11n, a small, popular neural network for object
detection ("n" = nano, the smallest size). It knows 80 kinds of objects.

**What makes this project stand out:** it measures everything (speed of
each step, accuracy) and documents four real problems that were found and
fixed, each with a script that reproduces it.

**Two-sentence interview answer:**
> "I built an object-detection pipeline for ARM64 edge devices with YOLO11n,
> exported to ONNX Runtime and TensorFlow Lite and quantized to INT8. I
> measured speed and accuracy under CPU and memory limits and documented four
> debugging cases, for example an INT8 model that found nothing at all,
> and a camera pipeline whose boxes lagged eight seconds behind reality."

---

## 2. Words you will meet (the mini dictionary)

| Word | Plain meaning |
|---|---|
| **Neural network / model** | A big formula with millions of numbers ("weights") learned from example images. Input: image. Output: lots of numbers that describe possible boxes. |
| **Inference** | Running the model once on one image. |
| **ONNX / ONNX Runtime** | A standard file format for models, and a fast program that runs it. |
| **TFLite / LiteRT** | Google's format and runtime for small devices (new name: LiteRT). |
| **FP32** | Numbers stored as normal 32-bit decimals. Accurate, but big and slower. |
| **INT8 / quantization** | Storing the numbers as 8-bit whole numbers (−128..127) plus a scale factor. 4x smaller, often faster, slightly less accurate. |
| **Calibration images** | Example images used to choose the INT8 scale factors. |
| **Preprocessing** | Preparing the image for the model: resize, colour order, scale values to 0..1. |
| **Letterbox** | Resize without stretching, then fill the empty border with grey, so the image becomes square. |
| **Postprocessing** | Turning the model's raw numbers into boxes. |
| **Confidence** | How sure the model is (0..1). Boxes below 0.25 are dropped. |
| **NMS** (non-maximum suppression) | The model often proposes several boxes for one object. NMS keeps the best one and removes the overlapping copies. |
| **IoU** (intersection over union) | How much two boxes overlap: 0 = not at all, 1 = identical. |
| **mAP** (mean average precision) | The standard accuracy score for detection, 0..1. Higher is better. Measured on images with known correct boxes. |
| **COCO128 / COCO8** | Small test image sets with correct boxes. COCO8 = the first 8 images of COCO128. |
| **ARM64** | The type of processor in phones, Raspberry Pi-class boards, and your MacBook Air M4. |
| **Docker / container** | A sealed box that runs a small Linux with exactly the right software. Can be limited to e.g. 1 CPU and 1 GB RAM to behave like a small board. |
| **Latency** | How old the result is when you see it. Different from FPS (how many results per second). |
| **Thread** | One "worker" inside a program. More threads than CPU cores means they fight for the cores. |

---

## 3. What you need

Only your **MacBook Air M4**. This project needs **no wiring, no logic
analyser and no microcontroller**.

- The M4 is an **ARM64** processor, the same family as edge boards, so
  Docker on your Mac runs the ARM64 Linux image natively.
- Docker can limit the container to 1 or 4 CPUs and 1 or 4 GB RAM to
  imitate small boards.
- For a live camera you can use the **MacBook's built-in camera**, but only
  when running directly on macOS (Docker on a Mac cannot access cameras).

Be honest about one thing: your Mac's cores are much faster than a small
board's. The numbers are good for **comparing models with each other**, not
as "this is what a Raspberry Pi would do". The README says the same about
its ARM64 server results.

The ESP32, Nucleo and logic analyser are **not used** in this project.

---

## 4. How to run it on your Mac

```bash
# once: a Python environment and the tools to export models
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements-export.txt && pip install -e .
python scripts/export_models.py --tflite   # creates the model files in models/

# run the tests (no model needed)
pip install -r requirements-dev.txt
python -m pytest -q

# detect objects in the sample images
python -m edgevision detect --model models/yolo11n_320_int8.onnx --source samples

# live with the built-in camera (press q to quit; macOS asks for camera permission)
python -m edgevision detect --model models/yolo11n_320_int8.onnx --source 0 --show

# the "small board" test inside Docker (install Docker Desktop first)
docker compose build
docker compose run --rm tiny benchmark --models models/*.onnx models/*.tflite --source samples
```

`edge` = a box with 4 CPUs / 4 GB, `tiny` = 1 CPU / 1 GB (see
`docker-compose.yml`).

---

## 5. The folders, and what lives where

```
edge-ai-object-detection/
├── src/edgevision/        the actual program (the "pipeline"), explained in section 6
├── scripts/
│   ├── export_models.py   turns the downloaded YOLO model into ONNX / TFLite, FP32 and INT8
│   ├── evaluate.py        cross-checks accuracy with the official Ultralytics tool
│   ├── make_report.py     builds the results table and the chart
│   ├── make_figures.py    builds the pictures in docs/images
│   └── debug/             one script per debugging case study (reproduces the numbers)
├── tests/                 automatic tests (pytest)
├── docker/Dockerfile      recipe for the ARM64 Linux "edge device" container
├── docker-compose.yml     the two device profiles: edge (4 CPU) and tiny (1 CPU)
├── models/                model files are created here (not stored in Git, too big)
├── samples/               two test pictures
├── results/               measured numbers (CSV, text) – these ARE in Git
├── docs/
│   ├── debugging/         the 4 case studies (01..04)
│   ├── images/            detection examples and charts
│   ├── reference-x86/     the same measurements on a normal PC processor
│   └── BEGINNER_GUIDE.md  this file
├── requirements.txt       what the device needs (numpy, opencv, runtimes)
├── requirements-export.txt  heavier tools only needed on the PC (to export models)
└── requirements-dev.txt   test tools
```

**Why two requirement files?** The device should only carry what it needs
to *run* the model. The heavy tools (PyTorch, Ultralytics) are only needed
once, on the PC, to *create* the model files.

---

## 6. The code, file by file, in plain words

The program is a **pipeline**: five stations, one after the other, like an
assembly line.

```
camera / picture → capture → preprocess → backend (the model) → postprocess → visualize
                    get it    prepare it    run the network     make boxes    draw them
```

### `capture.py` – getting images
- `FrameSource` gives you frames one by one, whether the source is a
  camera (`0`), a video file, one picture or a folder of pictures.
- `LatestFrameReader` fixes a real problem (case study 04): a camera
  delivers 30 pictures per second. If the model needs 80 ms per picture, the
  camera's queue keeps growing, and you end up looking at pictures from
  seconds ago, while the FPS counter still looks fine. This class reads the
  camera in a background thread and **keeps only the newest picture**,
  throwing old ones away. Result: the boxes match what is happening now.

### `preprocess.py` – preparing the image
1. `letterbox()`: shrink the image to fit a square (e.g. 320×320) without
   stretching, and fill the gaps with grey. It remembers how much it shrank
   and where the grey borders are, so the boxes can be put back later.
2. Swap colour order **BGR → RGB**. (OpenCV loads images as blue-green-red,
   but the model was trained with red-green-blue.)
3. Divide by 255 so pixel values are 0..1.
4. Rearrange the numbers into the shape the model wants (`NCHW` for ONNX,
   `NHWC` for TFLite: same data, different order).

None of these mistakes would crash the program. They just make the results
quietly worse. That is case study 02.

### `backends.py` – running the model
- One class per runtime: `OnnxBackend`, `TFLiteBackend`, `TorchBackend`.
  All of them have the same `infer(tensor)` function, so the rest of the
  code doesn't care which one is used.
- `load_backend()` picks the class from the file ending (`.onnx`,
  `.tflite`, `.pt`).
- The TFLite backend also handles INT8 inputs: it converts the 0..1 values to
  8-bit numbers using the model's own scale.

### `postprocess.py` – turning numbers into boxes
- The model outputs 8,400 candidate boxes (at 640 px). For each: centre x,
  centre y, width, height, and 80 scores (one per object type).
- `decode_yolo()`:
  1. for each candidate take the best class and its score,
  2. drop everything below the confidence threshold (0.25),
  3. turn centre/width/height into corner coordinates,
  4. run **NMS** to remove duplicate boxes (separately per class: a trick
     shifts each class far apart so a "person" box never removes a "bike" box),
  5. undo the letterbox: remove the grey border and scale back to the
     original picture size.

### `pipeline.py` – the assembly line
`DetectionPipeline` connects the stations and **times each one**
(preprocess / inference / postprocess in milliseconds). It keeps the last raw
model output for debugging. The preprocessing function can be swapped, so the
debug scripts can inject a bug on purpose and measure its effect.

### `visualize.py` – drawing
Draws coloured boxes with class names and the FPS onto the picture.

### `metrics.py` + `evaluation.py` – measuring accuracy
Runs the **same pipeline that the device uses** on test images with known
correct boxes, and computes mAP. Why write our own instead of using the
official tool? Because the official tool uses its own preprocessing, so it
would not notice a bug in *our* preprocessing.

### `diagnostics.py` – the debugging toolkit
- `effective_cpu_count()`: how many CPUs this program is *really* allowed to
  use. `os.cpu_count()` returns the cores of the whole machine, even inside a
  container limited to 1 CPU. That mistake is case study 03.
- `inspect_model()`: what's inside a model file (input/output shapes, INT8
  scale factors, list of operations).
- `compare_outputs()` / `compare_detections()`: compare two models (e.g.
  FP32 vs INT8) number by number and box by box, to find **where** they
  differ.

### `cli.py` – the commands
`detect`, `benchmark`, `eval`, `inspect`, `compare`. Start any of them with
`python -m edgevision <command> --help`.

---

## 7. The four debugging stories (in plain words)

| # | What went wrong | Why | Fix | Result (measured, see the write-ups) |
|---|---|---|---|---|
| 01 | The INT8 model was the fastest and found **nothing at all** | Box coordinates (0..640) and class scores (0..1) shared one INT8 scale. The step size was 2.57, so every score (below 1) rounded to 0 | keep the last decoding step in float | mAP 0.000 → 0.485 (FP32: 0.505) |
| 01b | INT8 accuracy looked *too* good | the calibration images were also in the test set | separate the images (`--skip 8`) | honest loss: −0.032 instead of −0.002 |
| 02 | "Works", but detections are worse | preprocessing bugs like BGR/RGB swapped | one shared `preprocess()`, compare tensors with a reference | BGR/RGB swap alone cost 0.075 mAP |
| 03 | 1-CPU box 4x slower than expected | the runtime started one thread per *host* core on one allowed core; they fought | `effective_cpu_count()` | 69.4 → 15.8 ms per image |
| 04 | 12 FPS, but boxes lagged seconds behind | camera queue kept growing | keep only the newest frame | 8468 ms → 126 ms latency |

The pattern to tell an interviewer: **measure first, change one thing at a
time, keep a script that reproduces the bug so it can't come back.**

---

## 8. Debugging, step by step

| Symptom | First check | Tool |
|---|---|---|
| Crash when loading a model | does the file exist, right ending, right runtime installed? | `python -m edgevision inspect models/<file>` |
| Runs, but **no boxes** | is it INT8? Compare with the FP32 model | `python -m edgevision compare --ref <fp32> --test <int8> --source samples` |
| Boxes in the wrong place | letterbox undo, image size vs model size | `inspect` shows the model's input size; look at the picture with `--show` |
| Detections worse than expected | preprocessing (colour order, 0..1 scaling, layout) | `python scripts/debug/preprocess_bugs.py` shows what each mistake costs |
| Slow in the container | how many threads vs allowed CPUs | `python scripts/debug/thread_oversubscription.py --cores 1 2 4` |
| Live view lags behind | camera queue | run `detect --source 0 --show` with and without `--no-drop` and compare the frame age |
| Accuracy number looks too good | are test images also calibration images? | always `eval ... --skip 8` |
| Anything changed | run the tests | `python -m pytest -q` |

General method: look at the **per-stage times** first (which station is
slow?), then at **raw numbers** (where do two models start to differ?), and
only then change code.

---

## 9. What is real, what is simulated (be honest in interviews)

| Result | Status |
|---|---|
| ARM64 speed numbers in the README | real, measured on a GitHub ARM64 **server** runner inside Docker with CPU limits. Server cores are faster than a small board's, so compare models relative to each other |
| x86 reference numbers | real, measured on a cloud PC |
| mAP numbers | real, measured with this repo's own evaluator on COCO128 (minus the 8 calibration images) |
| Numbers on a real edge board (e.g. a Raspberry Pi) | **not measured**: you don't own one. Say so |
| Numbers on your Mac | you can measure them yourself with the commands in section 4 and add them, clearly labelled "MacBook Air M4, Docker, N CPUs" |

---

## 10. Likely interview questions, with simple answers

- **Why INT8?** 4x smaller and on ARM up to about 2x faster, for a small
  accuracy loss. I measured both instead of assuming.
- **Why did your INT8 model find nothing?** One scale for numbers of very
  different size: box coordinates up to 640 and scores below 1. The scores
  rounded to zero. Keeping that small last part in float fixed it.
- **What is NMS?** Removing duplicate boxes for the same object: keep the
  highest score, delete boxes that overlap it too much (IoU above 0.45).
- **How did you make sure your accuracy number is honest?** I evaluate the
  exact pipeline that runs on the device, and test images never overlap with
  calibration images.
- **Why is the camera latency different from FPS?** FPS says how many
  results per second; latency says how old each result is. A growing queue
  keeps FPS the same but makes every result older.
- **How do you emulate an edge device?** An ARM64 Docker container limited to
  1 CPU / 1 GB, and a CPU count that respects those limits.

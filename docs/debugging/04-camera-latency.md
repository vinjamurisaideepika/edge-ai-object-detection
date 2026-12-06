# 04 - Camera latency: "12 FPS, but the boxes lag by seconds"

**Reproduce:** `python scripts/debug/camera_latency.py --infer-ms 80 --seconds 6`
**Raw data:** [`results/debug/camera_latency.csv`](../../results/debug/camera_latency.csv)
**Fix:** `edgevision.capture.LatestFrameReader`, used by `edgevision detect --source 0`

## Symptom

With a live webcam and a slow model, the FPS counter looked healthy, but a
hand waved in front of the camera appeared on screen seconds later. The delay
kept *growing* the longer the program ran.

## How it was found

FPS measures **throughput**. The user sees **latency**: the time from the
photons hitting the sensor to the box being drawn. So the pipeline now
timestamps each frame when it is captured and prints its *age* when the result
is ready (`detect` shows `age ... ms` per frame for camera sources).

To make the problem reproducible without hardware (and testable in CI),
`scripts/debug/camera_latency.py` simulates a 30 FPS camera that produces frames
whether or not anyone reads them, like a real sensor, and a pipeline that
needs 80 ms per frame.

## Measurements

![frame age over time](../images/camera_latency.png)

30 FPS camera, 80 ms per frame (about 12.5 FPS), 6 s of video:

| Strategy | Frames processed | Dropped | Latency first | median | last |
|---|---:|---:|---:|---:|---:|
| naive `cap.read()`, unbounded queue | 180 | - | 80 ms | 4275 ms | **8468 ms** |
| naive `cap.read()`, driver keeps 4 frames | 79 | - | 80 ms | 197 ms | 370 ms |
| `LatestFrameReader` | 76 | 104 | 80 ms | **97 ms** | 126 ms |

The throughput is the same in all three cases (12.5 results per second). Only
the latency differs.

## Root cause

The camera produces frames at 30 FPS and the pipeline consumes them at 12.5 FPS.
Every second, 17.5 frames pile up in the capture queue. `cap.read()` returns the
**oldest** queued frame, so the backlog, and the latency with it, grows
linearly (8.5 s after only 6 s of video). With a bounded driver queue (V4L2
usually keeps a few buffers) the latency stops growing, but every result is
still several frames old.

## Fix

`LatestFrameReader` runs `cap.read()` in a background thread and keeps only the
newest frame (a one-slot buffer protected by a condition variable). The
pipeline always gets the most recent frame. Frames it cannot process in time
are dropped and counted, never queued. Worst-case latency is about one
pipeline run plus one camera period (80 + 33 ms).

## Verification

- `tests/test_capture.py`: frames are never repeated, the order is kept, the
  last frame is not lost, and nothing is dropped when the consumer is fast enough.
- CI runs the simulation on every push and fails if the median latency
  with the fix rises above `2 x pipeline time + 1 camera period`.
- Validation with a real USB camera on the target board is in progress. All
  numbers above come from the simulation. With a real camera, `edgevision detect
  --source 0` prints the age of every frame (`--no-drop` gives the naive behaviour
  for comparison).

# 03 - Thread oversubscription: 4.4x slower on a 1-core box

**Reproduce:** `python scripts/debug/thread_oversubscription.py --cores 1 2 4` (Linux)
**Raw data:** [`results/debug/thread_oversubscription.csv`](../../results/debug/thread_oversubscription.csv)

## Symptom

In the `tiny` Docker profile (`cpus: 1`) inference was far slower than
"4x slower than with 4 cores" would predict, and the latency jittered a lot
(p95 much higher than the median).

## How it was found

1. The benchmark CSV records the environment next to every result. It showed
   `cpu_count = 4` while `cpu_quota = 1.00 CPUs`, so the code thought it
   had 4 cores.
2. The backends sized ONNX Runtime's intra-op thread pool with
   `os.cpu_count()`. That returns the **host's** core count. A cgroup CPU quota
   (`docker --cpus`) or an affinity mask (`taskset`) does not change it.
3. Experiment: pin the process to N cores and compare the thread count
   chosen by `os.cpu_count()` with the number of cores really available.

## Measurements

YOLO11n 320 FP32, ONNX Runtime 1.32, `samples/bus.jpg`, 100 runs, cloud x86_64 VM
with 4 vCPUs (Intel Xeon @ 2.3 GHz), process pinned with `sched_setaffinity`:

| Cores allowed | Threads from | Threads | Mean | p50 | p95 | p99 |
|---:|---|---:|---:|---:|---:|---:|
| 1 | `os.cpu_count()` | 4 | 69.4 ms | 64.9 ms | 94.7 ms | 96.1 ms |
| 1 | `effective_cpu_count()` | 1 | **15.8 ms** | 15.8 ms | 16.1 ms | 16.6 ms |
| 2 | `os.cpu_count()` | 4 | 24.8 ms | 23.4 ms | 37.3 ms | 41.4 ms |
| 2 | `effective_cpu_count()` | 2 | **10.9 ms** | 10.1 ms | 14.1 ms | 16.8 ms |
| 4 | `os.cpu_count()` | 4 | 8.2 ms | 8.1 ms | 9.2 ms | 10.2 ms |
| 4 | `effective_cpu_count()` | 4 | 8.6 ms | 8.2 ms | 9.3 ms | 12.9 ms |

![latency vs thread count](../images/thread_oversubscription.png)

With one core, 4 threads made inference **4.4x slower** and the p95 **5.9x worse**.

## Root cause

ONNX Runtime's worker threads split each operator into chunks and then
spin-wait for each other at the end of the operator. With 4 threads on 1 core,
a thread that is waiting burns the time slice the working thread needs. The
work does not get done in parallel, and the threads add scheduler overhead
and jitter on top.

## Fix

`edgevision.diagnostics.effective_cpu_count()` takes the minimum of

- the CPU affinity mask (`os.sched_getaffinity`, covers `taskset`/cpusets), and
- the cgroup v2 quota from `/sys/fs/cgroup/cpu.max` (covers `docker --cpus`), rounded up.

All backends use it as the default thread count. The benchmark CSV now
records both `cpu_count` and `usable_cpus`.

## Verification

- Unit tests with fake `cpu.max` files (`tests/test_diagnostics.py`).
- CI job `docker-arm64` starts the image with `--cpus=1` on a native ARM64
  runner and asserts `effective_cpu_count() == 1`.
- Confirmed on ARM64: the [`arm64-benchmark`](../../.github/workflows/arm64-benchmark.yml) workflow
  runs the 1-CPU `tiny` container on a native ARM64 runner (Arm Neoverse-N2), once with the
  default thread count and once with `--threads 4` forced
  ([raw output](../../results/arm64_benchmark.txt)):

| ARM64 container, `cpus: 1` | Threads | Mean | p95 |
|---|---:|---:|---:|
| 320 FP32 ONNX, default (fixed) | 1 | **46.5 ms** | **46.8 ms** |
| 320 FP32 ONNX, `--threads 4` | 4 | 69.7 ms | 93.5 ms |
| 320 INT8 ONNX, default (fixed) | 1 | **19.6 ms** | **19.8 ms** |
| 320 INT8 ONNX, `--threads 4` | 4 | 48.5 ms | 87.9 ms |

The effect is the same on ARM64: 1.5x to 2.5x slower on average, and the p95 roughly doubles or more.

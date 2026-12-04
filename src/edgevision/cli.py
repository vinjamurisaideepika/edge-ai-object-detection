"""Command-line interface.

  python -m edgevision detect    --model models/yolo11n.onnx --source samples/
  python -m edgevision benchmark --models models/*.onnx models/*.tflite --source samples/
  python -m edgevision eval      --model models/yolo11n_320_int8.onnx --data datasets/coco128
  python -m edgevision inspect   models/yolo11n_640_int8.onnx
  python -m edgevision compare   --ref models/yolo11n_640_fp32.onnx --test models/yolo11n_640_int8.onnx
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import sys
import time
from pathlib import Path

import cv2

from .backends import load_backend
from .capture import FrameSource, LatestFrameReader
from .diagnostics import compare_detections, compare_outputs, effective_cpu_count, inspect_model
from .labels import class_name
from .pipeline import DetectionPipeline
from .visualize import draw


def cmd_detect(args: argparse.Namespace) -> None:
    backend = load_backend(args.model, args.threads)
    pipe = DetectionPipeline(backend, args.conf, args.iou)
    out_dir = Path(args.save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"model={args.model} backend={backend.name} input={backend.input_size} threads={backend.threads}")

    writer = None
    t_start = time.perf_counter()
    for i, (frame, t_cap) in enumerate(_frames(args)):
        dets = pipe(frame)
        fps = 1000.0 / pipe.times.total_ms()[-1]
        names = ", ".join(f"{class_name(d.class_id)} {d.score:.2f}" for d in dets[:6])
        age = f" | age {(time.perf_counter() - t_cap) * 1e3:6.1f} ms" if t_cap is not None else ""
        print(f"frame {i:4d}: {len(dets):2d} objects | {pipe.times.total_ms()[-1]:6.1f} ms{age} | {names}")

        vis = draw(frame, dets, fps)
        if args.show:
            cv2.imshow("edgevision", vis)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        if args.save_video:
            if writer is None:
                h, w = vis.shape[:2]
                writer = cv2.VideoWriter(str(out_dir / "output.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 15, (w, h))
            writer.write(vis)
        else:
            cv2.imwrite(str(out_dir / f"frame_{i:04d}.jpg"), vis)
        if args.max_frames and i + 1 >= args.max_frames:
            break

    if writer is not None:
        writer.release()
    s = pipe.times.summary()
    print(f"\n{len(pipe.times.inference_ms)} frames in {time.perf_counter() - t_start:.1f} s")
    print(f"pre {s['pre_mean_ms']:.1f} ms | inference {s['infer_mean_ms']:.1f} ms | "
          f"post {s['post_mean_ms']:.1f} ms | total {s['total_mean_ms']:.1f} ms = {s['fps']:.1f} FPS")
    print(f"annotated output in {out_dir}/")


def _frames(args: argparse.Namespace):
    """(frame, capture_time) pairs. Live cameras go through LatestFrameReader
    so results never lag behind reality (docs/debugging/04-camera-latency.md)."""
    if args.source.isdigit() and not args.no_drop:
        reader = LatestFrameReader(cv2.VideoCapture(int(args.source)))
        try:
            while (item := reader.read()) is not None:
                yield item
        finally:
            print(f"(dropped {reader.dropped} stale camera frames)")
            reader.close()
    else:
        for frame in FrameSource(args.source):
            yield frame, None


def environment() -> dict[str, str]:
    """Where did this benchmark run? Results mean nothing without this."""
    cpu_quota = "unlimited"
    try:  # cgroup v2 CPU limit, set by `docker run --cpus=...`
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if quota != "max":
            cpu_quota = f"{int(quota) / int(period):.2f} CPUs"
    except (OSError, ValueError):
        pass
    return {"machine": platform.machine(), "system": platform.system(), "python": platform.python_version(),
            "cpu_count": str(os.cpu_count()), "usable_cpus": str(effective_cpu_count()), "cpu_quota": cpu_quota}


def cmd_benchmark(args: argparse.Namespace) -> None:
    frames = list(FrameSource(args.source))
    env = environment()
    print("environment:", json.dumps(env))
    rows = []
    for model in args.models:
        backend = load_backend(model, args.threads)
        pipe = DetectionPipeline(backend, args.conf, args.iou)
        for f in frames[: args.warmup]:  # warm-up: caches, lazy allocations
            pipe(f)
        pipe.reset_times()
        n_dets = 0
        for i in range(args.runs):
            n_dets += len(pipe(frames[i % len(frames)]))
        s = pipe.times.summary()
        row = {"model": Path(model).name, "backend": backend.name, "size_mb": round(backend.model_size_mb, 2),
               "input": backend.input_size, "threads": backend.threads,
               **{k: round(v, 2) for k, v in s.items()}, "avg_detections": round(n_dets / args.runs, 2), **env}
        rows.append(row)
        print(f"{row['model']:<32} {row['size_mb']:>6.2f} MB  infer {row['infer_mean_ms']:7.1f} ms "
              f"(p95 {row['infer_p95_ms']:7.1f})  total {row['total_mean_ms']:7.1f} ms  {row['fps']:6.1f} FPS")

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nresults written to {out}")


def cmd_eval(args: argparse.Namespace) -> None:
    from .evaluation import evaluate

    backend = load_backend(args.model, args.threads)
    pipe = DetectionPipeline(backend, conf=args.conf, iou=args.iou, max_det=300)
    res = evaluate(pipe, args.data, args.limit, args.skip)
    print(json.dumps({"model": Path(args.model).name, **{k: round(v, 4) if isinstance(v, float) else v
                                                          for k, v in res.items()}}))


def cmd_inspect(args: argparse.Namespace) -> None:
    for m in args.models:
        print(json.dumps(inspect_model(m), indent=2, default=str))


def cmd_compare(args: argparse.Namespace) -> None:
    """Same frames through two models: where do their outputs diverge?"""
    ref = DetectionPipeline(load_backend(args.ref, args.threads), args.conf, args.iou)
    test = DetectionPipeline(load_backend(args.test, args.threads), args.conf, args.iou)
    if ref.backend.input_size != test.backend.input_size:
        print("note: different input sizes, comparing detections only")
    for i, frame in enumerate(FrameSource(args.source)):
        dr, dt = ref(frame), test(frame)
        line = compare_detections(dr, dt)
        if ref.backend.input_size == test.backend.input_size:
            line.update({k: round(v, 4) for k, v in compare_outputs(ref.last_raw, test.last_raw).items()})
        print(f"frame {i}: " + json.dumps(line))


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="edgevision", description="Edge object detection pipeline")
    sub = p.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--source", default="samples", help="webcam index, video, image or folder")
    common.add_argument("--conf", type=float, default=0.25, help="confidence threshold")
    common.add_argument("--iou", type=float, default=0.45, help="NMS IoU threshold")
    common.add_argument("--threads", type=int, default=None, help="CPU threads for inference")

    d = sub.add_parser("detect", parents=[common], help="run detection and save annotated frames")
    d.add_argument("--model", required=True)
    d.add_argument("--save-dir", default="results/detect")
    d.add_argument("--save-video", action="store_true", help="write output.mp4 instead of JPEGs")
    d.add_argument("--show", action="store_true", help="open a preview window (not in Docker)")
    d.add_argument("--max-frames", type=int, default=0)
    d.add_argument("--no-drop", action="store_true", help="camera: process every frame (lags if slow)")
    d.set_defaults(func=cmd_detect)

    b = sub.add_parser("benchmark", parents=[common], help="compare models: size, latency, FPS")
    b.add_argument("--models", nargs="+", required=True)
    b.add_argument("--runs", type=int, default=50)
    b.add_argument("--warmup", type=int, default=5)
    b.add_argument("--output", default="results/benchmark.csv")
    b.set_defaults(func=cmd_benchmark)

    e = sub.add_parser("eval", help="mAP of the full pipeline on a YOLO-format dataset")
    e.add_argument("--model", required=True)
    e.add_argument("--data", required=True, help="folder with images/ and labels/")
    e.add_argument("--skip", type=int, default=0,
                   help="skip the first N images (COCO128: 8 = the COCO8 calibration images)")
    e.add_argument("--limit", type=int, default=0, help="only N images")
    e.add_argument("--threads", type=int, default=None)
    e.add_argument("--conf", type=float, default=0.001)
    e.add_argument("--iou", type=float, default=0.7)
    e.set_defaults(func=cmd_eval)

    i = sub.add_parser("inspect", help="print model inputs, outputs, dtypes, quantization")
    i.add_argument("models", nargs="+")
    i.set_defaults(func=cmd_inspect)

    c = sub.add_parser("compare", parents=[common], help="diff two models on the same frames")
    c.add_argument("--ref", required=True)
    c.add_argument("--test", required=True)
    c.set_defaults(func=cmd_compare)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    sys.exit(main())

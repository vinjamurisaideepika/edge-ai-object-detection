"""Image acquisition: webcam, video file, single image or a folder of images.

Every source is exposed the same way: iterate over it to get BGR frames
(numpy arrays of shape HxWx3, uint8), exactly what OpenCV produces.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class FrameSource:
    """Open `source` and yield frames.

    source can be:
      * "0", "1", ...   -> webcam index (works natively on macOS / a Pi,
                           not inside Docker on a Mac)
      * path/video.mp4  -> video file
      * path/image.jpg  -> single image
      * path/folder/    -> every image in the folder, sorted by name
    """

    def __init__(self, source: str | int, loop_images: int = 1):
        self.source = str(source)
        self.loop_images = max(1, loop_images)  # repeat stills (useful for benchmarks)

    def _is_camera(self) -> bool:
        return self.source.isdigit()

    def __iter__(self) -> Iterator[np.ndarray]:
        path = Path(self.source)
        if self._is_camera() or (path.is_file() and path.suffix.lower() not in IMAGE_SUFFIXES):
            yield from self._iter_video()
        elif path.is_file():
            yield from self._iter_images([path])
        elif path.is_dir():
            files = sorted(p for p in path.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
            if not files:
                raise FileNotFoundError(f"no images found in {path}")
            yield from self._iter_images(files)
        else:
            raise FileNotFoundError(f"source not found: {self.source}")

    def _iter_video(self) -> Iterator[np.ndarray]:
        cap = cv2.VideoCapture(int(self.source) if self._is_camera() else self.source)
        if not cap.isOpened():
            raise RuntimeError(f"could not open video source {self.source}")
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                yield frame
        finally:
            cap.release()

    def _iter_images(self, files: list[Path]) -> Iterator[np.ndarray]:
        for _ in range(self.loop_images):
            for f in files:
                img = cv2.imread(str(f))
                if img is None:
                    raise RuntimeError(f"could not read image {f}")
                yield img


class LatestFrameReader:
    """Read a live source in a background thread and keep only the NEWEST frame.

    Problem it fixes (docs/debugging/04-camera-latency.md): OpenCV's
    VideoCapture queues frames. If inference (say 80 ms) is slower than the
    camera (33 ms at 30 FPS), `cap.read()` keeps returning older and older
    frames, and the boxes on screen lag reality by seconds although the
    FPS counter looks fine.

    This reader drops frames the pipeline cannot keep up with, so every
    processed frame is at most one camera period old.

        with LatestFrameReader(cv2.VideoCapture(0)) as cam:
            while (item := cam.read()) is not None:
                frame, t_captured = item
    """

    def __init__(self, cap, timeout_s: float = 2.0):
        import threading

        self._cap = cap
        self._timeout = timeout_s
        self._cond = threading.Condition()
        self._frame = None
        self._t = 0.0
        self._seq = 0
        self._read_seq = 0
        self._stopped = False
        self.dropped = 0
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        import time

        while not self._stopped:
            ok, frame = self._cap.read()
            with self._cond:
                if not ok:
                    self._stopped = True
                else:
                    if self._seq > self._read_seq:  # previous frame never consumed
                        self.dropped += 1
                    self._frame, self._t = frame, time.perf_counter()
                    self._seq += 1
                self._cond.notify_all()

    def read(self):
        """Block until a frame newer than the last one returned is available.
        Returns (frame, capture_timestamp) or None when the source ended."""
        with self._cond:
            ok = self._cond.wait_for(lambda: self._seq > self._read_seq or self._stopped, self._timeout)
            if not ok or self._seq == self._read_seq:
                return None
            self._read_seq = self._seq
            return self._frame, self._t

    def close(self) -> None:
        self._stopped = True
        self._thread.join(timeout=1.0)
        if hasattr(self._cap, "release"):
            self._cap.release()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

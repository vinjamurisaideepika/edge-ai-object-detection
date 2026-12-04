import time

import cv2
import numpy as np

from edgevision.capture import FrameSource, LatestFrameReader


class FakeCamera:
    """Produces numbered frames every `period` s, like a live camera."""

    def __init__(self, n, period):
        self.n, self.period, self.i = n, period, 0

    def read(self):
        if self.i >= self.n:
            return False, None
        time.sleep(self.period)
        self.i += 1
        return True, np.full((2, 2, 3), self.i, np.uint8)

    def release(self):
        pass


def test_latest_frame_reader_drops_stale_frames():
    with LatestFrameReader(FakeCamera(n=30, period=0.005)) as cam:
        seen = []
        while (item := cam.read()) is not None:
            seen.append(int(item[0][0, 0, 0]))
            time.sleep(0.03)  # consumer 6x slower than the camera
    assert seen == sorted(seen) and len(set(seen)) == len(seen)  # newest first, never repeats
    assert seen[-1] == 30                                         # the last frame is not lost
    assert len(seen) < 30 and cam.dropped > 0


def test_latest_frame_reader_keeps_everything_when_fast_enough():
    with LatestFrameReader(FakeCamera(n=10, period=0.01)) as cam:
        seen = [int(item[0][0, 0, 0]) for item in iter(cam.read, None)]
    assert seen == list(range(1, 11))


def test_frame_source_folder(tmp_path):
    for i in range(3):
        cv2.imwrite(str(tmp_path / f"{i}.png"), np.full((8, 8, 3), i * 50, np.uint8))
    frames = list(FrameSource(str(tmp_path), loop_images=2))
    assert len(frames) == 6 and frames[1][0, 0, 0] == 50


def test_frame_source_missing():
    import pytest

    with pytest.raises(FileNotFoundError):
        list(FrameSource("does/not/exist"))

"""Frame sources: video file / webcam (OpenCV), image folder, Raspberry Pi camera (picamera2).

On the Pi, `PiCameraSource` asks the ISP for two streams at once: a low-res `lores` stream
sized for the detector, and a full-res `main` stream kept for high-res crops (species
classification, ROADMAP S4). The ISP does the scaling, so it costs no CPU.
"""

from __future__ import annotations

import queue
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


@dataclass
class Frame:
    image: np.ndarray             # BGR frame handed to the detector
    index: int                    # source frame index (0-based)
    t: float                      # seconds since start (video time for files, wall time for live)
    hires: np.ndarray | None = None  # full-res frame (Pi main stream), if available


class VideoSource:
    """Video file or webcam index. `stride` skips frames deterministically (files only)."""

    def __init__(self, spec: str | int, stride: int = 1, max_frames: int | None = None):
        self.spec = int(spec) if str(spec).isdigit() else str(spec)
        self.live = isinstance(self.spec, int)
        self.cap = cv2.VideoCapture(self.spec)
        if not self.cap.isOpened():
            raise FileNotFoundError(f"cannot open video source {spec!r}")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.stride = max(1, stride)
        self.max_frames = max_frames
        self.size = (int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))

    def __iter__(self) -> Iterator[Frame]:
        idx, t0, emitted = -1, time.monotonic(), 0
        while True:
            if self.stride > 1 and not self.live:
                for _ in range(self.stride - 1):
                    if not self.cap.grab():
                        return
                    idx += 1
            ok, img = self.cap.read()
            if not ok:
                return
            idx += 1
            t = (time.monotonic() - t0) if self.live else idx / self.fps
            yield Frame(img, idx, t)
            emitted += 1
            if self.max_frames and emitted >= self.max_frames:
                return

    def close(self) -> None:
        self.cap.release()


class ImageFolderSource:
    """A folder of images treated as a sequence (sorted by name)."""

    def __init__(self, folder: str, fps: float = 5.0, max_frames: int | None = None):
        self.files = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in IMG_EXT)
        if max_frames:
            self.files = self.files[:max_frames]
        if not self.files:
            raise FileNotFoundError(f"no images in {folder}")
        self.fps, self.live = fps, False
        first = cv2.imread(str(self.files[0]))
        self.size = (first.shape[1], first.shape[0])

    def __iter__(self) -> Iterator[Frame]:
        for i, p in enumerate(self.files):
            yield Frame(cv2.imread(str(p)), i, i / self.fps)

    def close(self) -> None:
        pass


class PiCameraSource:
    """Raspberry Pi camera via picamera2 (only importable on a Pi).

    `controls` is passed to the camera, e.g. fixed white balance and exposure so the colour of
    each species stays stable as aquarium lighting drifts:
        {"AwbEnable": False, "ColourGains": [1.9, 1.6], "AeEnable": False,
         "ExposureTime": 8000, "AnalogueGain": 2.0}
    """

    def __init__(self, lores_size=(1280, 720), main_size=(2304, 1296), fps: float = 30.0,
                 keep_hires: bool = False, controls: dict | None = None, max_frames: int | None = None):
        from picamera2 import Picamera2  # noqa: PLC0415 — Pi-only dependency

        self.cam = Picamera2()
        # "RGB888" in picamera2 is BGR byte order in memory, i.e. what OpenCV expects
        config = self.cam.create_video_configuration(
            main={"size": tuple(main_size), "format": "RGB888"},
            lores={"size": tuple(lores_size), "format": "RGB888"},
            controls={"FrameRate": fps, **(controls or {})},
            buffer_count=4,
        )
        self.cam.configure(config)
        self.fps, self.live, self.keep_hires = fps, True, keep_hires
        self.size = tuple(lores_size)
        self.max_frames = max_frames

    def __iter__(self) -> Iterator[Frame]:
        self.cam.start()
        t0, i = time.monotonic(), 0
        try:
            while not self.max_frames or i < self.max_frames:
                req = self.cam.capture_request()
                try:
                    lores = req.make_array("lores")
                    hires = req.make_array("main") if self.keep_hires else None
                finally:
                    req.release()
                yield Frame(lores, i, time.monotonic() - t0, hires)
                i += 1
        finally:
            self.cam.stop()

    def close(self) -> None:
        self.cam.close()


class LatestFrameReader:
    """Reads a source in a background thread and always hands out the newest frame.

    For live sources the pipeline must never fall behind real time: if inference is slower
    than the camera, stale frames are dropped (and counted) instead of queueing up latency.
    `pace=True` replays a file at its native frame rate to simulate a live camera.
    """

    def __init__(self, source, pace: bool = False):
        self.source, self.pace = source, pace
        self.fps = source.fps
        self.dropped = 0
        self._slot: queue.Queue = queue.Queue(maxsize=1)
        self._done = object()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        t0 = time.monotonic()
        for f in self.source:
            if self.pace:
                delay = f.t - (time.monotonic() - t0)
                if delay > 0:
                    time.sleep(delay)
            try:
                self._slot.get_nowait()
                self.dropped += 1
            except queue.Empty:
                pass
            self._slot.put(f)
        self._slot.put(self._done)

    def __iter__(self) -> Iterator[Frame]:
        self._thread.start()
        while (f := self._slot.get()) is not self._done:
            yield f

    def close(self) -> None:
        self.source.close()


def open_source(spec: str, stride: int = 1, max_frames: int | None = None, image_fps: float = 5.0, **pi_kwargs):
    """'picam' → PiCameraSource, a folder → ImageFolderSource, else a video file / webcam index."""
    if spec == "picam":
        return PiCameraSource(max_frames=max_frames, **pi_kwargs)
    if Path(spec).is_dir():
        return ImageFolderSource(spec, fps=image_fps, max_frames=max_frames)
    return VideoSource(spec, stride=stride, max_frames=max_frames)

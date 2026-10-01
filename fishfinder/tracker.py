"""Standalone adapter around Ultralytics' trackers (ByteTrack, OC-SORT, BoT-SORT, ...).

`model.track()` couples detection and tracking inside the predictor. Driving the tracker
ourselves lets it consume *any* detections — tiled, merged, or produced by a Hailo HEF —
and keeps the track → detection index so outlines and classes stay attached.
"""

from __future__ import annotations

import numpy as np

from .detector import Detections

# Trackers that need hooks into the Ultralytics predictor (ReID features, raw predictions)
_NEEDS_PREDICTOR = {"tracktrack", "deepocsort"}


class Tracker:
    def __init__(self, config_path: str, fps: float, track_buffer_s: float | None = None):
        from ultralytics.trackers.track import TRACKER_MAP
        from ultralytics.utils import YAML, IterableSimpleNamespace

        args = IterableSimpleNamespace(**YAML.load(config_path))
        if args.tracker_type in _NEEDS_PREDICTOR or getattr(args, "with_reid", False):
            raise ValueError(f"{args.tracker_type} with ReID needs the Ultralytics predictor; "
                             "use bytetrack / ocsort / botsort (with_reid: False) in standalone mode")
        if track_buffer_s is not None:
            # Ultralytics counts track_buffer in *processed* frames, so convert seconds with the effective FPS
            args.track_buffer = max(1, round(track_buffer_s * fps))
        self.args = args
        self.type = args.tracker_type
        # Buffered IoU (C-BIoU, Yang et al. 2023): enlarge boxes for association only. A 26-px fish that
        # moves more than its own width between processed frames has IoU 0 with its previous box, so plain
        # IoU matching starts a new ID. Buffering restores overlap without changing the reported boxes.
        self.buffer = float(getattr(args, "iou_buffer", 0.0) or 0.0)
        self.buffer_min_px = float(getattr(args, "iou_buffer_min_px", 0.0) or 0.0)
        self._tracker = TRACKER_MAP[args.tracker_type](args=args)

    @classmethod
    def from_config(cls, cfg, fps: float, config_path: str | None = None) -> Tracker:
        t = cfg.tracker
        return cls(config_path or cfg.resolve(t.get("config", "trackers/ocsort_fish_buffered.yaml")), fps,
                   t.get("track_buffer_s"))

    def reset(self) -> None:
        self._tracker.reset()

    def update(self, dets: Detections, image: np.ndarray) -> tuple[Detections, np.ndarray]:
        """Returns (tracked detections with the tracker's smoothed boxes, track ids)."""
        from ultralytics.engine.results import Boxes

        xyxy = dets.xyxy
        if self.buffer or self.buffer_min_px:
            w, h = xyxy[:, 2] - xyxy[:, 0], xyxy[:, 3] - xyxy[:, 1]
            px = np.maximum(self.buffer * w, self.buffer_min_px)
            py = np.maximum(self.buffer * h, self.buffer_min_px)
            xyxy = xyxy + np.column_stack([-px, -py, px, py])
        data = np.concatenate([xyxy, dets.conf[:, None], dets.cls[:, None]], 1).astype(np.float32)
        out = self._tracker.update(Boxes(data, image.shape[:2]), image)
        if len(out) == 0:
            return Detections.empty(), np.zeros(0, int)
        # rows: x1, y1, x2, y2, track_id, score, cls, det_index
        tracked = dets.select(out[:, -1].astype(int))
        if not (self.buffer or self.buffer_min_px):
            tracked.xyxy = out[:, :4].astype(np.float32)  # Kalman-smoothed box; with buffering keep the raw box
        return tracked, out[:, 4].astype(int)

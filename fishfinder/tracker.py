"""Standalone adapter around Ultralytics' trackers (ByteTrack, OC-SORT, BoT-SORT, ...).

`model.track()` couples detection and tracking inside the predictor. Driving the tracker
ourselves lets it consume *any* detections — tiled, merged, or produced by a Hailo HEF —
and keeps the track → detection index so outlines and classes stay attached.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .detector import Detections

# Trackers that need hooks into the Ultralytics predictor (ReID features, raw predictions)
_NEEDS_PREDICTOR = {"tracktrack", "deepocsort"}


def _xyxy_to_cwh(box: np.ndarray) -> np.ndarray:
    w = max(2.0, float(box[2] - box[0]))
    h = max(2.0, float(box[3] - box[1]))
    return np.array([(box[0] + box[2]) * 0.5, (box[1] + box[3]) * 0.5, w, h], dtype=np.float32)


def _cwh_to_xyxy(cwh: np.ndarray, w: int, h: int) -> np.ndarray:
    cx, cy, bw, bh = float(cwh[0]), float(cwh[1]), float(cwh[2]), float(cwh[3])
    x1 = float(np.clip(cx - bw * 0.5, 0.0, w))
    y1 = float(np.clip(cy - bh * 0.5, 0.0, h))
    x2 = float(np.clip(cx + bw * 0.5, 0.0, w))
    y2 = float(np.clip(cy + bh * 0.5, 0.0, h))
    return np.array([x1, y1, max(x1 + 1.0, x2), max(y1 + 1.0, y2)], dtype=np.float32)


def _shift_poly(poly: np.ndarray | None, dx: float, dy: float, w: int, h: int) -> np.ndarray | None:
    if poly is None or len(poly) == 0:
        return None
    shifted = poly.astype(np.float32) + np.array([dx, dy], dtype=np.float32)
    shifted[:, 0] = np.clip(shifted[:, 0], 0.0, float(w))
    shifted[:, 1] = np.clip(shifted[:, 1], 0.0, float(h))
    return shifted


@dataclass
class _SmoothTrack:
    cwh: np.ndarray              # smoothed [cx, cy, w, h]
    vel: np.ndarray              # smoothed [vx, vy] in px / processed frame
    last_raw_c: np.ndarray       # raw detection [cx, cy] of last matched frame
    cls: int
    conf: float
    polygon: np.ndarray | None
    edge_cut: bool
    hits: int = 1
    missed: int = 0


class TrackSmoother:
    """Zero-lag alpha-beta box smoothing + short-gap damped-velocity track coasting.

    Ultralytics' trackers keep unmatched tracks alive internally in `lost_stracks`, but `update()`
    only emits tracks matched on the current frame. When a moving fish flickers out of the detector
    for 2–10 frames, it vanishes from overlays and jumps when re-acquired. Additionally, buffered IoU
    bypasses Ultralytics' Kalman box because the tracker's box is inflated.

    TrackSmoother runs on the *unbuffered* boxes:
      * Smooths position (alpha-beta predictor-corrector, zero lag on steady swimming) and box size.
      * Coasts confirmed tracks (`hits >= coast_min_hits`) for up to `max_coast_frames` missed
        frames using exponentially damped velocity, stopping immediately if a fish exits the frame.
      * Marks coasted entries with `predicted=True` so species voting ignores synthetic frames.
    """

    def __init__(
        self,
        max_coast_frames: int = 0,
        coast_min_hits: int = 3,
        coast_damping: float = 0.88,
        smooth_alpha: float = 1.0,
        vel_alpha: float = 0.4,
        forget_frames: int = 60,
        edge_margin_px: float = 8.0,
    ):
        self.max_coast_frames = max(0, int(max_coast_frames))
        self.coast_min_hits = max(1, int(coast_min_hits))
        self.coast_damping = float(np.clip(coast_damping, 0.0, 1.0))
        self.smooth_alpha = float(np.clip(smooth_alpha, 0.05, 1.0))
        self.vel_alpha = float(np.clip(vel_alpha, 0.05, 1.0))
        self.forget_frames = max(int(forget_frames), self.max_coast_frames)
        self.edge_margin_px = float(edge_margin_px)
        self._states: dict[int, _SmoothTrack] = {}

    @property
    def enabled(self) -> bool:
        return self.max_coast_frames > 0 or self.smooth_alpha < 1.0

    def reset(self) -> None:
        self._states.clear()

    def update(self, tracked: Detections, ids: np.ndarray, frame_shape: tuple[int, int]) -> tuple[Detections, np.ndarray]:
        if not self.enabled:
            return tracked, ids

        h, w = int(frame_shape[0]), int(frame_shape[1])
        size_alpha = min(self.smooth_alpha, 0.5)
        matched_ids: set[int] = set()

        out_xyxy: list[np.ndarray] = []
        out_conf: list[float] = []
        out_cls: list[int] = []
        out_polys: list = []
        out_edge: list[bool] = []
        out_pred: list[bool] = []
        out_ids: list[int] = []

        # 1. Update matched tracks (real detections)
        for i, tid_raw in enumerate(ids):
            tid = int(tid_raw)
            matched_ids.add(tid)
            raw_cwh = _xyxy_to_cwh(tracked.xyxy[i])
            raw_c = raw_cwh[:2].copy()
            poly = tracked.polygons[i]
            cls_i = int(tracked.cls[i])
            conf_i = float(tracked.conf[i])
            edge_i = bool(tracked.edge_cut[i])

            st = self._states.get(tid)
            if st is None:
                st = self._states[tid] = _SmoothTrack(
                    cwh=raw_cwh.copy(),
                    vel=np.zeros(2, dtype=np.float32),
                    last_raw_c=raw_c,
                    cls=cls_i,
                    conf=conf_i,
                    polygon=None if poly is None else poly.astype(np.float32).copy(),
                    edge_cut=edge_i,
                )
            else:
                dt = st.missed + 1
                inst_v = (raw_c - st.last_raw_c) / float(dt)
                if st.hits == 1:
                    vel = inst_v
                else:
                    vel = self.vel_alpha * inst_v + (1.0 - self.vel_alpha) * st.vel

                if self.smooth_alpha < 1.0:
                    pred_c = st.cwh[:2] + st.vel
                    err = float(np.linalg.norm(raw_c - pred_c))
                    snap_dist = 2.0 * max(float(raw_cwh[2]), float(raw_cwh[3]), 20.0)
                    if err > snap_dist:
                        new_c = raw_c.copy()
                        new_wh = raw_cwh[2:].copy()
                    else:
                        new_c = pred_c + self.smooth_alpha * (raw_c - pred_c)
                        new_wh = size_alpha * raw_cwh[2:] + (1.0 - size_alpha) * st.cwh[2:]
                    cwh = np.array([new_c[0], new_c[1], max(2.0, new_wh[0]), max(2.0, new_wh[1])], dtype=np.float32)
                    shift = new_c - raw_c
                    poly = _shift_poly(poly, float(shift[0]), float(shift[1]), w, h)
                else:
                    cwh = raw_cwh.copy()

                st.cwh = cwh
                st.vel = vel.astype(np.float32)
                st.last_raw_c = raw_c
                st.cls = cls_i
                st.conf = conf_i
                st.polygon = None if poly is None else poly.astype(np.float32).copy()
                st.edge_cut = edge_i
                st.hits += 1
                st.missed = 0

            out_xyxy.append(_cwh_to_xyxy(st.cwh, w, h))
            out_conf.append(st.conf)
            out_cls.append(st.cls)
            out_polys.append(st.polygon)
            out_edge.append(st.edge_cut)
            out_pred.append(False)
            out_ids.append(tid)

        # 2. Coast confirmed unmatched tracks across short detector dropouts
        stale: list[int] = []
        for tid, st in self._states.items():
            if tid in matched_ids:
                continue
            st.missed += 1
            if st.missed > self.forget_frames:
                stale.append(tid)
                continue
            if self.max_coast_frames <= 0 or st.hits < self.coast_min_hits or st.missed > self.max_coast_frames:
                continue

            dx, dy = float(st.vel[0]), float(st.vel[1])
            new_cx = float(st.cwh[0]) + dx
            new_cy = float(st.cwh[1]) + dy
            if (new_cx < self.edge_margin_px or new_cx > w - self.edge_margin_px
                    or new_cy < self.edge_margin_px or new_cy > h - self.edge_margin_px):
                st.missed = self.max_coast_frames + 1  # exited view: stop coasting
                continue

            st.cwh[0] = new_cx
            st.cwh[1] = new_cy
            st.vel *= self.coast_damping
            st.polygon = _shift_poly(st.polygon, dx, dy, w, h)

            out_xyxy.append(_cwh_to_xyxy(st.cwh, w, h))
            out_conf.append(float(st.conf * (0.95 ** st.missed)))
            out_cls.append(st.cls)
            out_polys.append(st.polygon)
            out_edge.append(st.edge_cut)
            out_pred.append(True)
            out_ids.append(tid)

        for tid in stale:
            del self._states[tid]

        if not out_ids:
            return Detections.empty(), np.zeros(0, int)
        return (
            Detections(
                np.stack(out_xyxy).astype(np.float32),
                np.asarray(out_conf, dtype=np.float32),
                np.asarray(out_cls, dtype=int),
                out_polys,
                np.asarray(out_edge, dtype=bool),
                np.asarray(out_pred, dtype=bool),
            ),
            np.asarray(out_ids, dtype=int),
        )


class Tracker:
    def __init__(
        self,
        config_path: str,
        fps: float,
        track_buffer_s: float | None = None,
        coast_s: float | None = None,
        coast_min_hits: int | None = None,
        coast_damping: float | None = None,
        smooth_alpha: float | None = None,
        vel_alpha: float | None = None,
    ):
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
        self.fps = float(fps)
        self.type = args.tracker_type
        # Buffered IoU (C-BIoU, Yang et al. 2023): enlarge boxes for association only. A 26-px fish that
        # moves more than its own width between processed frames has IoU 0 with its previous box, so plain
        # IoU matching starts a new ID. Buffering restores overlap without changing the reported boxes.
        self.buffer = float(getattr(args, "iou_buffer", 0.0) or 0.0)
        self.buffer_min_px = float(getattr(args, "iou_buffer_min_px", 0.0) or 0.0)
        self._tracker = TRACKER_MAP[args.tracker_type](args=args)

        eff_coast_s = float(coast_s if coast_s is not None else getattr(args, "coast_s", 0.0) or 0.0)
        eff_smooth = float(smooth_alpha if smooth_alpha is not None else getattr(args, "smooth_alpha", 1.0) or 1.0)
        eff_min_hits = int(coast_min_hits if coast_min_hits is not None else getattr(args, "coast_min_hits", 3) or 3)
        eff_damping = float(coast_damping if coast_damping is not None else getattr(args, "coast_damping", 0.88) or 0.88)
        eff_vel_alpha = float(vel_alpha if vel_alpha is not None else getattr(args, "vel_alpha", 0.4) or 0.4)
        max_coast = max(0, round(eff_coast_s * fps)) if eff_coast_s > 0 else 0
        self.smoother = TrackSmoother(
            max_coast_frames=max_coast,
            coast_min_hits=eff_min_hits,
            coast_damping=eff_damping,
            smooth_alpha=eff_smooth,
            vel_alpha=eff_vel_alpha,
            forget_frames=int(getattr(args, "track_buffer", 60)),
        )

    @classmethod
    def from_config(cls, cfg, fps: float, config_path: str | None = None, **overrides) -> Tracker:
        t = dict(cfg.tracker)
        t.update({k: v for k, v in overrides.items() if v is not None})
        return cls(
            config_path or cfg.resolve(t.get("config", "trackers/ocsort_fish_buffered.yaml")),
            fps,
            track_buffer_s=t.get("track_buffer_s"),
            coast_s=t.get("coast_s"),
            coast_min_hits=t.get("coast_min_hits"),
            coast_damping=t.get("coast_damping"),
            smooth_alpha=t.get("smooth_alpha"),
            vel_alpha=t.get("vel_alpha"),
        )

    def reset(self) -> None:
        self._tracker.reset()
        self.smoother.reset()

    def update(self, dets: Detections, image: np.ndarray) -> tuple[Detections, np.ndarray]:
        """Returns (tracked detections with smoothed/coasted boxes, track ids)."""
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
            tracked, ids = Detections.empty(), np.zeros(0, int)
        else:
            # rows: x1, y1, x2, y2, track_id, score, cls, det_index
            tracked = dets.select(out[:, -1].astype(int))
            if not (self.buffer or self.buffer_min_px):
                tracked.xyxy = out[:, :4].astype(np.float32)  # Kalman-smoothed box; with buffering keep the raw box
            ids = out[:, 4].astype(int)
        return self.smoother.update(tracked, ids, image.shape[:2])

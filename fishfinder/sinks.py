"""Outputs: track log (Parquet/CSV), MOTChallenge file, and optional annotated video / live window.

On the Pi the default is to log tracks as data and render nothing: the Pi 5 has no hardware
H.264 encoder, so burning overlays into a 1080p video costs CPU cores that the pipeline needs.
Overlays can be rendered afterwards from the track log.
"""

from __future__ import annotations

from collections import defaultdict, deque
from pathlib import Path

import cv2
import numpy as np

from .config import PENDING_COLOR, TankConfig

LOG_COLUMNS = ["frame", "t", "track_id", "raw_class", "conf", "species", "species_p", "is_group",
               "x1", "y1", "x2", "y2", "cx", "cy", "area", "frame_w", "frame_h", "predicted"]


class TrackLogger:
    """Collects one row per tracked fish per processed frame; written on close."""

    def __init__(self, path: str):
        self.path = Path(path)
        self.rows: list[tuple] = []

    def write(self, frame, tracked, ids, labels, names) -> None:
        h, w = frame.image.shape[:2]
        cents, areas = tracked.centroids(), tracked.areas()
        pred = tracked.predicted
        for i, tid in enumerate(ids):
            lab = labels[i]
            x1, y1, x2, y2 = tracked.xyxy[i]
            is_pred = bool(pred[i]) if pred is not None else False
            self.rows.append((frame.index, round(frame.t, 4), int(tid), names[int(tracked.cls[i])],
                              round(float(tracked.conf[i]), 4), lab.name, round(lab.posterior, 4), lab.is_group,
                              round(float(x1), 1), round(float(y1), 1), round(float(x2), 1), round(float(y2), 1),
                              round(float(cents[i, 0]), 1), round(float(cents[i, 1]), 1), round(float(areas[i]), 1),
                              w, h, is_pred))

    def close(self) -> None:
        import pandas as pd

        self.path.parent.mkdir(parents=True, exist_ok=True)
        df = pd.DataFrame(self.rows, columns=LOG_COLUMNS)
        if self.path.suffix == ".parquet":
            df.to_parquet(self.path, index=False)
        else:
            df.to_csv(self.path, index=False)


class MOTWriter:
    """MOTChallenge format (frame, id, x, y, w, h, conf, -1, -1, -1), 1-based frames — for eval/track_eval.py."""

    def __init__(self, path: str):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.f = self.path.open("w")

    def write(self, frame, tracked, ids, labels, names) -> None:
        for i, tid in enumerate(ids):
            x1, y1, x2, y2 = tracked.xyxy[i]
            self.f.write(f"{frame.index + 1},{int(tid)},{x1:.1f},{y1:.1f},{x2 - x1:.1f},{y2 - y1:.1f},"
                         f"{tracked.conf[i]:.4f},-1,-1,-1\n")

    def close(self) -> None:
        self.f.close()


class Annotator:
    """Draws trails, labels and outlines (style ported from fishfinder.py's draw_ui)."""

    def __init__(self, cfg: TankConfig, trail: int = 30, outlines: bool = True):
        self.cfg, self.outlines = cfg, outlines
        self.trails: dict[int, deque] = defaultdict(lambda: deque(maxlen=trail))

    def draw(self, image, tracked, ids, labels, hud: str | None = None) -> np.ndarray:
        out = image.copy()
        cents = tracked.centroids().astype(int)
        live = set()
        for i, tid in enumerate(ids):
            tid = int(tid)
            live.add(tid)
            lab = labels[i]
            cx, cy = int(cents[i, 0]), int(cents[i, 1])
            self.trails[tid].append((cx, cy))
            if lab.name is None:
                cv2.circle(out, (cx, cy), 4, PENDING_COLOR, -1)
                continue
            if lab.is_group:
                color, text = (180, 180, 180), f"{lab.name} #{tid}"
            else:
                info = self.cfg.info(lab.name)
                color, text = info.color, f"{info.alias} #{tid}"
            poly = tracked.polygons[i]
            if self.outlines and poly is not None and len(poly) >= 3:
                cv2.polylines(out, [poly.astype(np.int32)], True, color, 1, cv2.LINE_AA)
            pts = self.trails[tid]
            for j in range(1, len(pts)):
                a = j / len(pts)
                cv2.line(out, pts[j - 1], pts[j], tuple(int(c * a) for c in color), 2)
            cv2.circle(out, (cx, cy), 7, color, -1)
            cv2.circle(out, (cx, cy), 4, (255, 255, 255), -1)
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(out, (cx + 10, cy - th - 5), (cx + 12 + tw, cy + 5), (0, 0, 0), -1)
            cv2.putText(out, text, (cx + 11, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
        for tid in list(self.trails):
            if tid not in live:
                self.trails[tid].popleft()  # shrink trails of fish that left
                if not self.trails[tid]:
                    del self.trails[tid]
        if hud:
            cv2.putText(out, hud, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)
        return out


class VideoSink:
    """Annotated video file. Written at the *effective* processing rate so playback speed is right."""

    def __init__(self, path: str, annotator: Annotator, fps: float):
        self.path, self.annotator, self.fps = Path(path), annotator, fps
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.writer = None
        self.hud = None

    def write(self, frame, tracked, ids, labels, names) -> None:
        img = self.annotator.draw(frame.image, tracked, ids, labels, self.hud)
        if self.writer is None:
            h, w = img.shape[:2]
            self.writer = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (w, h))
        self.writer.write(img)

    def close(self) -> None:
        if self.writer is not None:
            self.writer.release()


class DisplaySink:
    def __init__(self, annotator: Annotator, window: str = "FishFinder edge"):
        self.annotator, self.window = annotator, window
        self.hud = None
        self.quit = False

    def write(self, frame, tracked, ids, labels, names) -> None:
        cv2.imshow(self.window, self.annotator.draw(frame.image, tracked, ids, labels, self.hud))
        if cv2.waitKey(1) & 0xFF == ord("q"):
            self.quit = True

    def close(self) -> None:
        cv2.destroyAllWindows()

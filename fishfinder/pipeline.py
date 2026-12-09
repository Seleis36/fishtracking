"""detect → track → vote → sinks, with honest per-stage timing.

The prior scripts reported "Avg Accuracy" = mean detector confidence, and FPS measured
around `imshow`. Here every stage is timed separately and throughput is frames processed per
wall-clock second, including capture and output.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .species import SpeciesLabel


@dataclass
class RunStats:
    frames: int = 0
    detections: int = 0
    coasted: int = 0
    wall_s: float = 0.0
    stage_ms: dict[str, list] = field(default_factory=lambda: {"detect": [], "track": [], "vote": [], "sinks": []})
    confs: list = field(default_factory=list)
    track_ids: set = field(default_factory=set)
    dropped: int = 0

    def summary(self) -> dict:
        s = {"frames": self.frames, "throughput_fps": round(self.frames / self.wall_s, 2) if self.wall_s else 0.0,
             "detections_per_frame": round(self.detections / max(self.frames, 1), 2),
             "coasted_per_frame": round(self.coasted / max(self.frames, 1), 2),
             "unique_track_ids": len(self.track_ids),
             "mean_detection_conf": round(float(np.mean(self.confs)), 3) if self.confs else None,
             "dropped_frames": self.dropped}
        for k, v in self.stage_ms.items():
            if v:
                s[f"{k}_ms_p50"] = round(float(np.percentile(v, 50)), 2)
                s[f"{k}_ms_p95"] = round(float(np.percentile(v, 95)), 2)
        return s


class Pipeline:
    def __init__(self, detector, tracker, voter, sinks: list, hud_sinks: list | None = None):
        self.detector, self.tracker, self.voter = detector, tracker, voter
        self.sinks = sinks
        self.hud_sinks = hud_sinks or []  # sinks with a `hud` attribute to show live FPS
        self.names = [detector.names[i] for i in sorted(detector.names)]

    def run(self, frames, stop=lambda: False) -> RunStats:
        st = RunStats()
        t_start = time.perf_counter()
        for frame in frames:
            t0 = time.perf_counter()
            dets = (self.detector.for_frame(frame) if hasattr(self.detector, "for_frame")
                    else self.detector(frame.image))
            t1 = time.perf_counter()
            tracked, ids = self.tracker.update(dets, frame.image)
            t2 = time.perf_counter()
            labels: list[SpeciesLabel] = []
            pred = tracked.predicted
            for i, tid in enumerate(ids):
                if pred is not None and bool(pred[i]):
                    if hasattr(self.voter, "touch"):
                        self.voter.touch(int(tid), frame.index)
                else:
                    self.voter.update(int(tid), self.names[int(tracked.cls[i])], float(tracked.conf[i]), frame.index)
                labels.append(self.voter.label(int(tid), frame.index))
            self.voter.prune(frame.index)
            t3 = time.perf_counter()
            if self.hud_sinks and st.frames:
                hud = f"{st.frames / (t3 - t_start):.1f} FPS | det {1000 * (t1 - t0):.0f} ms | fish {len(ids)}"
                for s in self.hud_sinks:
                    s.hud = hud
            for s in self.sinks:
                s.write(frame, tracked, ids, labels, self.names)
            t4 = time.perf_counter()

            st.frames += 1
            st.detections += len(dets)
            st.coasted += int(pred.sum()) if pred is not None and len(pred) else 0
            st.confs.extend(dets.conf.tolist())
            st.track_ids.update(int(i) for i in ids)
            for k, a, b in (("detect", t0, t1), ("track", t1, t2), ("vote", t2, t3), ("sinks", t3, t4)):
                st.stage_ms[k].append(1000 * (b - a))
            if stop() or any(getattr(s, "quit", False) for s in self.sinks):
                break
        st.wall_s = time.perf_counter() - t_start
        st.dropped = getattr(frames, "dropped", 0)
        for s in self.sinks:
            s.close()
        if hasattr(self.detector, "save"):
            self.detector.save()
        return st

#!/usr/bin/env python3
"""Render overlays offline from a track log (the Pi logs tracks instead of encoding annotated video).

  python tools/render_tracks.py --video data/videos/shark_test2.mp4 --tracks runs/track/test2.parquet \
      --out runs/test2_render.mp4
"""

import argparse
import sys
from collections import defaultdict, deque
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fishfinder.config import PENDING_COLOR, load_config  # noqa: E402


def interpolate_gaps(df: pd.DataFrame, max_gap_steps: int = 15) -> pd.DataFrame:
    """Linearly interpolate short missing-frame gaps within each track_id (offline smoothing)."""
    if df.empty or max_gap_steps <= 0:
        return df
    all_frames = np.sort(df["frame"].unique())
    if len(all_frames) < 2:
        return df
    frame_pos = {int(f): i for i, f in enumerate(all_frames)}
    extra = []
    interp_cols = [c for c in ("t", "x1", "y1", "x2", "y2", "cx", "cy", "area") if c in df.columns]
    for tid, g in df.groupby("track_id", sort=False):
        g = g.sort_values("frame")
        rows = g.to_dict("records")
        for a, b in zip(rows, rows[1:]):
            pa, pb = frame_pos[int(a["frame"])], frame_pos[int(b["frame"])]
            gap = pb - pa - 1
            if 1 <= gap <= max_gap_steps:
                for step in range(1, gap + 1):
                    frac = step / (gap + 1)
                    rec = dict(a)
                    rec["frame"] = int(all_frames[pa + step])
                    for c in interp_cols:
                        rec[c] = float(a[c]) + frac * (float(b[c]) - float(a[c]))
                    if "predicted" in df.columns:
                        rec["predicted"] = True
                    extra.append(rec)
    if not extra:
        return df
    return pd.concat([df, pd.DataFrame(extra)], ignore_index=True).sort_values(["frame", "track_id"]).reset_index(drop=True)


def smooth_tracks(df: pd.DataFrame, alpha: float = 0.7) -> pd.DataFrame:
    """Zero-phase (forward-backward) EMA smoothing of box & centroid trajectories per track."""
    if df.empty or alpha >= 1.0:
        return df
    out = df.copy()
    cols = [c for c in ("x1", "y1", "x2", "y2", "cx", "cy") if c in out.columns]
    for _, idx in out.groupby("track_id", sort=False).groups.items():
        sub = out.loc[idx].sort_values("frame")
        if len(sub) < 3:
            continue
        for c in cols:
            vals = sub[c].to_numpy(dtype=float)
            fwd = vals.copy()
            for i in range(1, len(fwd)):
                fwd[i] = alpha * vals[i] + (1.0 - alpha) * fwd[i - 1]
            bwd = fwd.copy()
            for i in range(len(bwd) - 2, -1, -1):
                bwd[i] = alpha * fwd[i] + (1.0 - alpha) * bwd[i + 1]
            out.loc[sub.index, c] = bwd
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True)
    ap.add_argument("--tracks", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default=str(ROOT / "configs/shark_tank.yaml"))
    ap.add_argument("--boxes", action="store_true", help="draw boxes too")
    ap.add_argument("--max-gap-s", type=float, default=0.5,
                    help="interpolate internal track gaps up to this many seconds (0 to disable)")
    ap.add_argument("--smooth", type=float, default=0.7,
                    help="zero-phase trajectory EMA alpha (1.0 to disable, lower = smoother)")
    a = ap.parse_args()

    cfg = load_config(a.config)
    df = pd.read_parquet(a.tracks) if a.tracks.endswith(".parquet") else pd.read_csv(a.tracks)
    frames = sorted(df["frame"].unique()) if not df.empty else []
    if not frames:
        sys.exit("empty track log")
    stride = int(pd.Series(frames).diff().median()) if len(frames) > 1 else 1
    cap = cv2.VideoCapture(a.video)
    fps = (cap.get(cv2.CAP_PROP_FPS) or 30) / stride
    if a.max_gap_s > 0:
        df = interpolate_gaps(df, max_gap_steps=max(1, round(a.max_gap_s * fps)))
    if a.smooth < 1.0:
        df = smooth_tracks(df, alpha=a.smooth)
    by_frame = {f: g for f, g in df.groupby("frame")}
    trails: dict[int, deque] = defaultdict(lambda: deque(maxlen=30))
    writer, idx = None, -1
    while True:
        ok, img = cap.read()
        if not ok:
            break
        idx += 1
        if (idx - frames[0]) % stride or idx < frames[0] or idx > frames[-1]:
            continue  # only frames the pipeline processed (it may start at an offset, e.g. 1, 3, 5, ...)
        live = set()
        for r in by_frame.get(idx, pd.DataFrame()).itertuples():
            live.add(r.track_id)
            cx, cy = int(r.cx), int(r.cy)
            trails[r.track_id].append((cx, cy))
            if not isinstance(r.species, str) or not r.species:
                cv2.circle(img, (cx, cy), 4, PENDING_COLOR, -1)
                continue
            info = cfg.info(r.species)
            color = (180, 180, 180) if r.is_group else info.color
            text = f"{r.species if r.is_group else info.alias} #{r.track_id}"
            pts = trails[r.track_id]
            for j in range(1, len(pts)):
                cv2.line(img, pts[j - 1], pts[j], tuple(int(c * j / len(pts)) for c in color), 2)
            if a.boxes:
                cv2.rectangle(img, (int(r.x1), int(r.y1)), (int(r.x2), int(r.y2)), color, 1)
            cv2.circle(img, (cx, cy), 7, color, -1)
            cv2.circle(img, (cx, cy), 4, (255, 255, 255), -1)
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(img, (cx + 10, cy - th - 5), (cx + 12 + tw, cy + 5), (0, 0, 0), -1)
            cv2.putText(img, text, (cx + 11, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
        for tid in list(trails):
            if tid not in live:
                trails[tid].popleft()
                if not trails[tid]:
                    del trails[tid]
        if writer is None:
            Path(a.out).parent.mkdir(parents=True, exist_ok=True)
            writer = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (img.shape[1], img.shape[0]))
        writer.write(img)
    if writer:
        writer.release()
    print(f"wrote {a.out} ({fps:.1f} FPS)")


if __name__ == "__main__":
    main()

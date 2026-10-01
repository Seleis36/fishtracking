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
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fishfinder.config import PENDING_COLOR, load_config  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True)
    ap.add_argument("--tracks", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default=str(ROOT / "configs/shark_tank.yaml"))
    ap.add_argument("--boxes", action="store_true", help="draw boxes too")
    a = ap.parse_args()

    cfg = load_config(a.config)
    df = pd.read_parquet(a.tracks) if a.tracks.endswith(".parquet") else pd.read_csv(a.tracks)
    by_frame = {f: g for f, g in df.groupby("frame")}
    frames = sorted(by_frame)
    if not frames:
        sys.exit("empty track log")
    stride = int(pd.Series(frames).diff().median()) if len(frames) > 1 else 1
    cap = cv2.VideoCapture(a.video)
    fps = (cap.get(cv2.CAP_PROP_FPS) or 30) / stride
    trails: dict[int, deque] = defaultdict(lambda: deque(maxlen=30))
    writer, idx = None, -1
    while True:
        ok, img = cap.read()
        if not ok:
            break
        idx += 1
        if (idx - frames[0]) % stride or idx < frames[0] or idx > frames[-1]:
            continue  # only frames the pipeline processed (it may start at an offset, e.g. 1, 3, 5, ...)
        for r in by_frame.get(idx, pd.DataFrame()).itertuples():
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
        if writer is None:
            Path(a.out).parent.mkdir(parents=True, exist_ok=True)
            writer = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (img.shape[1], img.shape[0]))
        writer.write(img)
    if writer:
        writer.release()
    print(f"wrote {a.out} ({fps:.1f} FPS)")


if __name__ == "__main__":
    main()

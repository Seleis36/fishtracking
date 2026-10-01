#!/usr/bin/env python3
"""Tracking metrics against a ground-truth clip (MOTChallenge format): IDF1, MOTA, ID switches.

Making the ground truth (about an hour for a 60 s clip):
  1. Cut 30–60 s of a representative, unseen clip at the deployment frame rate, e.g.
       ffmpeg -ss 00:01:00 -t 60 -i IMG_7102.MOV -vf fps=15,scale=1280:-2 gt_clip.mp4
  2. Annotate in CVAT (https://www.cvat.ai) as a *video task* with rectangle **tracks**
     (keyframes every ~10 frames + interpolation); one track per fish, kept across occlusions.
  3. Export as "MOT 1.1" → gt/gt.txt.
  4. Run the pipeline on the same clip with the same frame rate and size:
       python run.py --source gt_clip.mp4 --mot runs/gt_clip_bytetrack.txt
  5. python eval/track_eval.py --gt gt/gt.txt --pred runs/gt_clip_bytetrack.txt runs/gt_clip_ocsort.txt --fps 15

Matching uses IoU ≥ 0.5, the MOTChallenge default. HOTA can be added via TrackEval later.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

COLS = ["frame", "id", "x", "y", "w", "h", "conf", "a", "b", "c"]


def read_mot(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, header=None)
    df = df.iloc[:, :10]
    df.columns = COLS[: df.shape[1]]
    if "conf" in df and path.endswith("gt.txt"):
        df = df[df["conf"] != 0]  # MOT GT: conf 0 = ignore
    return df


def iou_distance(a: np.ndarray, b: np.ndarray, iou_min: float) -> np.ndarray:
    """1 - IoU for xywh boxes, NaN where IoU < iou_min (= no match). Replaces motmetrics' iou_matrix,
    which calls np.asfarray and breaks on NumPy 2."""
    if not len(a) or not len(b):
        return np.full((len(a), len(b)), np.nan)
    a, b = a.astype(float), b.astype(float)
    ax2, ay2, bx2, by2 = a[:, 0] + a[:, 2], a[:, 1] + a[:, 3], b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]
    iw = np.clip(np.minimum(ax2[:, None], bx2) - np.maximum(a[:, None, 0], b[:, 0]), 0, None)
    ih = np.clip(np.minimum(ay2[:, None], by2) - np.maximum(a[:, None, 1], b[:, 1]), 0, None)
    inter = iw * ih
    iou = inter / (a[:, None, 2] * a[:, None, 3] + b[:, 2] * b[:, 3] - inter + 1e-9)
    d = 1 - iou
    d[iou < iou_min] = np.nan
    return d


def evaluate(gt: pd.DataFrame, pred: pd.DataFrame, iou_min: float = 0.5):
    import motmetrics as mm

    acc = mm.MOTAccumulator(auto_id=False)
    for f in sorted(set(gt["frame"]) | set(pred["frame"])):
        g = gt[gt["frame"] == f]
        p = pred[pred["frame"] == f]
        dist = iou_distance(g[["x", "y", "w", "h"]].values, p[["x", "y", "w", "h"]].values, iou_min)
        acc.update(g["id"].values, p["id"].values, dist, frameid=int(f))
    mh = mm.metrics.create()
    m = mh.compute(acc, metrics=["idf1", "mota", "motp", "num_switches", "num_fragmentations", "precision",
                                 "recall", "mostly_tracked", "mostly_lost", "num_unique_objects"], name="run")
    return m.iloc[0].to_dict()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--pred", nargs="+", required=True)
    ap.add_argument("--fps", type=float, required=True, help="frame rate of the MOT files (for ID switches / min)")
    ap.add_argument("--json")
    a = ap.parse_args()
    gt = read_mot(a.gt)
    minutes = (gt["frame"].max() - gt["frame"].min() + 1) / a.fps / 60
    out = {}
    for p in a.pred:
        m = evaluate(gt, read_mot(p))
        m["id_switches_per_min"] = m["num_switches"] / minutes if minutes else np.nan
        out[Path(p).stem] = {k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else int(v))
                             for k, v in m.items()}
    keys = list(next(iter(out.values())))
    w = max(len(n) for n in out) + 2
    print(f"{'':22s}" + "".join(f"{n:>{w}s}" for n in out))
    for k in keys:
        print(f"{k:22s}" + "".join(f"{out[n][k]:>{w}}" for n in out))
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

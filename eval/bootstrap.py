#!/usr/bin/env python3
"""Confidence intervals and pairwise win rates for COCO AP, by two-level (cluster) bootstrap.

Test frames from the same video are near-duplicates, so frames are not independent samples. Each resample
  1. draws the test *videos* with replacement (as many draws as there are videos), then
  2. inside each drawn video, draws its *frames* with replacement (as many as the video has),
and recomputes AP from the per-image match results that eval/coco_eval.py --dump saved (exactly pycocotools'
accumulate: same matching, 101-point interpolated precision, maxDet 100), so nothing is re-run.
All models are scored on the same resamples, so a comparison is paired: "A beats B in 97% of resamples".

  python eval/bootstrap.py --data datasets/shark_tank_v4/data.yaml runs/eval_v4/*__test__agn.pkl
"""

from __future__ import annotations

import argparse
import json
import pickle
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


def ap_from(per: dict, cat_ids, area: str, img_weights: dict, iou_thrs, rec_thrs, max_det: int = 100) -> float:
    """pycocotools COCOeval.accumulate() for one area range, on a multiset of images (img_id → multiplicity).
    Returns the mean precision over IoU thresholds × recall thresholds × categories with ground truth."""
    T, R = len(iou_thrs), len(rec_thrs)
    vals = []
    for cat in cat_ids:
        E = []
        for img, m in img_weights.items():
            e = per.get((cat, area, img))
            if e is not None:
                E += [e] * m
        if not E:
            continue
        gt_ig = np.concatenate([e["gtIgnore"] for e in E]) if E else np.zeros(0)
        npig = int(np.count_nonzero(gt_ig == 0))
        if npig == 0:
            continue
        scores = np.concatenate([e["dtScores"][:max_det] for e in E])
        inds = np.argsort(-scores, kind="mergesort")
        dtm = np.concatenate([e["dtMatches"][:, :max_det] for e in E], axis=1)[:, inds]
        dtig = np.concatenate([e["dtIgnore"][:, :max_det] for e in E], axis=1)[:, inds]
        tps = np.logical_and(dtm, np.logical_not(dtig))
        fps = np.logical_and(np.logical_not(dtm), np.logical_not(dtig))
        tp_sum = np.cumsum(tps, axis=1).astype(float)
        fp_sum = np.cumsum(fps, axis=1).astype(float)
        prec = np.zeros((T, R))
        for t in range(T):
            tp, fp = tp_sum[t], fp_sum[t]
            nd = len(tp)
            q = np.zeros(R)
            if nd:
                rc = tp / npig
                pr = (tp / (fp + tp + np.spacing(1))).tolist()
                for i in range(nd - 1, 0, -1):
                    if pr[i] > pr[i - 1]:
                        pr[i - 1] = pr[i]
                idx = np.searchsorted(rc, rec_thrs, side="left")
                for ri, pi in enumerate(idx):
                    if pi < nd:
                        q[ri] = pr[pi]
            prec[t] = q
        vals.append(prec)
    return float(np.mean(vals)) if vals else float("nan")


def video_of(name: str, manifest: dict) -> str:
    if name in manifest and manifest[name].get("video"):
        return manifest[name]["video"]
    m = re.match(r"(.+?)_(?:mp4|MOV|mov)-\d+", name)
    return m.group(1) if m else name


def resamples(groups: dict[str, list], n: int, seed: int):
    rng = np.random.default_rng(seed)
    keys = sorted(groups)
    for _ in range(n):
        w = defaultdict(int)
        for g in rng.choice(len(keys), size=len(keys), replace=True):
            frames = groups[keys[g]]
            for f in rng.choice(len(frames), size=len(frames), replace=True):
                w[frames[f]] += 1
        yield dict(w)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dumps", nargs="+", help="coco_eval.py --dump files, same split and data")
    ap.add_argument("--data", help="data.yaml (its manifest.json gives each image's video)")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--area", default="all", choices=["all", "small"])
    ap.add_argument("--json", help="write results here")
    a = ap.parse_args()

    D = {Path(p).stem: pickle.loads(Path(p).read_bytes()) for p in a.dumps}
    first = next(iter(D.values()))
    for k, d in D.items():
        if d["images"] != first["images"]:
            sys.exit(f"{k}: different image set than the others")
    manifest = {}
    if a.data and (Path(a.data).parent / "manifest.json").exists():
        manifest = {m["image"]: m for m in json.loads((Path(a.data).parent / "manifest.json").read_text())}
    groups = defaultdict(list)
    for img_id, name in first["images"].items():
        groups[video_of(name, manifest)].append(img_id)

    full = {i: 1 for i in first["images"]}
    point = {k: ap_from(d["eval"], d["cat_ids"], a.area, full, d["iou_thrs"], d["rec_thrs"]) for k, d in D.items()}
    samples = defaultdict(list)
    for w in resamples(groups, a.n, a.seed):
        for k, d in D.items():
            samples[k].append(ap_from(d["eval"], d["cat_ids"], a.area, w, d["iou_thrs"], d["rec_thrs"]))
    S = {k: np.array(v) for k, v in samples.items()}

    names = sorted(D, key=lambda k: -point[k])
    print(f"{len(groups)} videos, {len(full)} frames, {a.n} two-level resamples, area={a.area}\n")
    print(f"{'model':58s} {'AP':>6s}  95% CI")
    out = {"videos": {g: len(v) for g, v in groups.items()}, "n": a.n, "area": a.area, "models": {}, "pairs": {}}
    for k in names:
        lo, hi = np.nanpercentile(S[k], [2.5, 97.5])
        print(f"{k:58s} {point[k]:6.3f}  [{lo:.3f}, {hi:.3f}]")
        out["models"][k] = {"AP": point[k], "ci95": [float(lo), float(hi)]}
    print("\npairwise (row beats column in % of resamples; mean AP difference)")
    for i, k1 in enumerate(names):
        for k2 in names[i + 1:]:
            diff = S[k1] - S[k2]
            win = float(np.mean(diff > 0))
            lo, hi = np.nanpercentile(diff, [2.5, 97.5])
            print(f"  {k1[:40]:40s} > {k2[:40]:40s} {100 * win:5.1f}%   Δ {np.nanmean(diff):+.3f} [{lo:+.3f}, {hi:+.3f}]")
            out["pairs"][f"{k1} > {k2}"] = {"win": win, "diff_mean": float(np.nanmean(diff)), "diff_ci95": [float(lo), float(hi)]}
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Pseudo-label unlabelled tank videos with a teacher model, using tracks to clean the labels.

A slow, accurate teacher (e.g. the Roboflow RF-DETR-Seg checkpoint) labels frames that a fast
student (YOLO11n/s-seg) then trains on. Per-frame teacher output is noisy in two ways that matter
for a student: borderline fish flicker in and out (a fish missing from a label is a false
*negative* the student is trained to ignore), and the species of one fish flips between frames.
So the teacher runs densely (``--proc-fps``) through the project's tracker, and each track gets
  * a species vote: confidence-weighted over the whole track, applied to every frame of it,
  * a track score: the median confidence of its best half, so a fish seen clearly for a second
    is labelled even in the frames where the teacher hesitated.
Only keyframes (``--key-every`` seconds apart, near-duplicates of the previous keyframe skipped)
are written; with ``--key-tiles`` the teacher also runs on tiles of each keyframe, and small fish
that only the tiles find are added (judged on their own confidence: no track). Per detection, score = max(own conf, track score) when the track is long enough:
  score ≥ --hi            → label (voted class, teacher outline)
  --lo ≤ score < --hi     → uncertain: painted over with the surrounding water colour, so the
                            student is told neither "fish" nor "background" there
  score < --lo            → dropped
Writes a YOLO-seg dataset (train split only) with the class list of ``--data``; teacher classes
are matched by name. Videos in the val/test splits of ``--data`` (its manifest.json) are skipped,
so pseudo-labels never leak evaluation footage.

  python tools/pseudo_label.py --teacher weights/rfdetr/rfdetr_seg_medium_v2.pt \\
      --videos "data/new_fish_data/Vidéos/requins/*" --data datasets/shark_tank_v2/data.yaml \\
      --out datasets/pseudo_rfdetr_m
"""

from __future__ import annotations

import argparse
import glob
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fishfinder.detector import Detections, Detector  # noqa: E402
from fishfinder.tracker import Tracker  # noqa: E402


def eval_videos(data_yaml: Path) -> set[str]:
    """Video names in the val/test splits of a dataset built by tools/build_dataset.py."""
    man = data_yaml.parent / "manifest.json"
    if not man.exists():
        return set()
    return {m["video"] for m in json.loads(man.read_text()) if m["video"] and m["split"] != "train"}


def track_summary(obs: list[tuple[float, int]], n_cls: int) -> tuple[int, float, int]:
    """(voted class, track score, length) from per-frame (conf, cls) observations."""
    votes = np.zeros(n_cls)
    for c, k in obs:
        votes[k] += c
    confs = np.sort([c for c, _ in obs])[::-1]
    top = confs[: max(1, (len(confs) + 1) // 2)]
    return int(votes.argmax()), float(np.median(top)), len(obs)


def fill_uncertain(img: np.ndarray, box: np.ndarray, pad: int = 4) -> None:
    """Paint a box with the median colour of a ring around it (in place)."""
    h, w = img.shape[:2]
    x0, y0, x1, y1 = box.astype(int)
    x0, y0, x1, y1 = max(0, x0 - pad), max(0, y0 - pad), min(w, x1 + pad), min(h, y1 + pad)
    if x1 <= x0 or y1 <= y0:
        return
    r = 6
    X0, Y0, X1, Y1 = max(0, x0 - r), max(0, y0 - r), min(w, x1 + r), min(h, y1 + r)
    ring = img[Y0:Y1, X0:X1].copy()
    mask = np.ones(ring.shape[:2], bool)
    mask[y0 - Y0:y1 - Y0, x0 - X0:x1 - X0] = False
    colour = np.median(ring[mask], 0) if mask.any() else img.reshape(-1, 3).mean(0)
    img[y0:y1, x0:x1] = colour.astype(np.uint8)


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ix = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    iy = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    inter = ix * iy
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    bb = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + bb[None, :] - inter + 1e-9)


def polygon_line(cls: int, poly, box: np.ndarray, w: int, h: int) -> str:
    if poly is not None and len(poly) >= 3:
        p = cv2.approxPolyDP(poly.astype(np.float32).reshape(-1, 1, 2), 1.0, True).reshape(-1, 2)
        if len(p) < 3:
            p = poly.reshape(-1, 2)
    else:
        x0, y0, x1, y1 = box
        p = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float32)
    p = np.clip(p / [w, h], 0, 1)
    return f"{cls} " + " ".join(f"{v:.5f}" for v in p.ravel())


def remap(d, name_map: dict[int, int]):
    """Keep teacher classes that exist in the target list, renumbered to it."""
    d = d.select(np.flatnonzero([name_map.get(int(c), -1) >= 0 for c in d.cls]))
    d.cls = np.array([name_map[int(c)] for c in d.cls], int)
    return d


def small_fish_from_tiles(d, frame: np.ndarray, det_tiles: Detector, name_map: dict[int, int], max_obj: float):
    """Detections only the tiled pass finds: small (≤ max_obj of a tile side), not touching a tile seam, and
    not inside a full-frame detection. Returned with track id -1 (no track: judged on their own confidence)."""
    t = remap(det_tiles(frame), name_map)
    if not len(t):
        return t
    nx, ny = det_tiles.tiles
    h, w = frame.shape[:2]
    bw, bh = t.xyxy[:, 2] - t.xyxy[:, 0], t.xyxy[:, 3] - t.xyxy[:, 1]
    ok = (bw <= max_obj * w / nx * 1.15) & (bh <= max_obj * h / ny * 1.15) & ~t.edge_cut
    if len(d):
        ix = np.clip(np.minimum(t.xyxy[:, None, 2], d.xyxy[None, :, 2]) - np.maximum(t.xyxy[:, None, 0], d.xyxy[None, :, 0]), 0, None)
        iy = np.clip(np.minimum(t.xyxy[:, None, 3], d.xyxy[None, :, 3]) - np.maximum(t.xyxy[:, None, 1], d.xyxy[None, :, 1]), 0, None)
        covered = (ix * iy / (bw * bh + 1e-9)[:, None]).max(1) > 0.3
        ok &= ~covered
    return t.select(np.flatnonzero(ok))


def process_video(path: Path, det: Detector, tracker_cfg: str, a, name_map: dict[int, int], n_cls: int,
                  out: Path, stats: dict, det_tiles: Detector | None = None) -> None:
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(1, round(fps / a.proc_fps))
    key_step = max(step, round(a.key_every * fps / step) * step)
    tracker = Tracker(tracker_cfg, fps=fps / step, track_buffer_s=2.0)
    tracks: dict[int, list] = defaultdict(list)
    keyframes = []  # (frame index, image, raw detections, track id per detection)
    last_thumb = None
    t0 = time.time()
    for fi in range(0, n_frames, 1):
        if fi % step:
            if not cap.grab():
                break
            continue
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        s = a.max_side / max(h, w)
        if s < 1:
            frame = cv2.resize(frame, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
        d = remap(det(frame), name_map)
        tracked, ids = tracker.update(d, frame) if len(d) else (d, np.zeros(0, int))
        tid = np.full(len(d), -1)
        if len(tracked) and len(d):
            iou = box_iou(tracked.xyxy, d.xyxy)
            for j, t in enumerate(ids):
                i = int(iou[j].argmax())
                if iou[j, i] > 0.9:
                    tid[i] = t
        for i in range(len(d)):
            if tid[i] >= 0:
                tracks[int(tid[i])].append((float(d.conf[i]), int(d.cls[i])))
        if fi % key_step == 0:
            thumb = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (64, 36), interpolation=cv2.INTER_AREA)
            if last_thumb is None or float(np.abs(thumb.astype(np.int16) - last_thumb).mean()) >= a.dedupe:
                if det_tiles is not None:
                    extra = small_fish_from_tiles(d, frame, det_tiles, name_map, a.tile_max_obj)
                    stats["from_tiles"] += len(extra)
                    if len(extra):
                        d = Detections.concat([d, extra])
                        tid = np.concatenate([tid, np.full(len(extra), -1)])
                keyframes.append((fi, frame, d, tid))
                last_thumb = thumb.astype(np.int16)
            else:
                stats["skipped_duplicate"] += 1
    cap.release()

    summary = {t: track_summary(o, n_cls) for t, o in tracks.items()}
    for fi, frame, d, tid in keyframes:
        h, w = frame.shape[:2]
        score, cls = d.conf.copy(), d.cls.copy()
        for i, t in enumerate(tid):
            if t >= 0 and summary[t][2] >= a.min_track:
                vcls, tscore, _ = summary[t]
                if vcls != cls[i]:
                    stats["class_revoted"] += 1
                cls[i] = vcls
                if tscore > score[i] and score[i] < a.hi <= tscore:
                    stats["rescued_by_track"] += 1
                score[i] = max(score[i], tscore)
        pos = np.flatnonzero(score >= a.hi)
        unc = np.flatnonzero((score >= a.lo) & (score < a.hi))
        if len(unc) and len(pos):
            # never paint over a labelled fish: skip uncertain boxes that overlap a positive one
            ov = box_iou(d.xyxy[unc], d.xyxy[pos]).max(1)
            unc = unc[ov < 0.2]
        img = frame.copy()
        for i in unc:
            fill_uncertain(img, d.xyxy[i])
        stem = f"{path.stem}_f{fi:05d}"
        cv2.imwrite(str(out / "train/images" / f"{stem}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        lines = [polygon_line(int(cls[i]), d.polygons[i], d.xyxy[i], w, h) for i in pos]
        (out / "train/labels" / f"{stem}.txt").write_text("".join(l + "\n" for l in lines))
        stats["images"] += 1
        stats["labels"] += len(pos)
        stats["uncertain_painted"] += len(unc)
        for i in pos:
            stats["per_class"][int(cls[i])] += 1
    dt = time.time() - t0
    print(f"{path.name}: {len(keyframes)} keyframes, {len(tracks)} tracks, {n_frames / fps:.0f}s of video in {dt:.0f}s",
          flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--teacher", required=True, help="teacher weights (.pt + sidecar .yaml for RF-DETR, or YOLO)")
    ap.add_argument("--teacher-imgsz", default=None, help="teacher input size (default: its training resolution)")
    ap.add_argument("--videos", nargs="+", required=True, help="video files or globs")
    ap.add_argument("--data", required=True, help="target data.yaml: class list, and its val/test videos are skipped")
    ap.add_argument("--exclude", default=None, help="regex on the video file name: skip matches as well")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tracker", default=str(ROOT / "configs/trackers/ocsort_fish_buffered.yaml"))
    ap.add_argument("--proc-fps", type=float, default=5.0, help="teacher frames per second of video")
    ap.add_argument("--key-every", type=float, default=1.0, help="seconds between written keyframes")
    ap.add_argument("--dedupe", type=float, default=3.0, help="min mean abs grey diff (64×36) to the previous keyframe")
    ap.add_argument("--max-side", type=int, default=1280, help="downscale frames to this long side")
    ap.add_argument("--conf", type=float, default=0.10, help="teacher threshold (low: the tracker needs weak boxes)")
    ap.add_argument("--hi", type=float, default=0.50)
    ap.add_argument("--lo", type=float, default=0.25)
    ap.add_argument("--min-track", type=int, default=3, help="track length (processed frames) to trust its vote")
    ap.add_argument("--key-tiles", default=None, help="e.g. 2x2: on keyframes, also run the teacher on tiles "
                                                        "and add the small fish only the tiles find")
    ap.add_argument("--tile-max-obj", type=float, default=0.25, help="tile additions: max size, fraction of a tile")
    ap.add_argument("--device", default=None)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    data_yaml = Path(a.data)
    names = yaml.safe_load(data_yaml.read_text())["names"]
    names = [names[i] for i in sorted(names)] if isinstance(names, dict) else list(names)
    out = Path(a.out)
    if out.exists() and any(out.iterdir()) and not a.force:
        sys.exit(f"{out} exists (use --force)")
    (out / "train/images").mkdir(parents=True, exist_ok=True)
    (out / "train/labels").mkdir(parents=True, exist_ok=True)

    det = Detector(a.teacher, imgsz=a.teacher_imgsz, conf=a.conf, device=a.device)
    det_tiles = None
    if a.key_tiles:
        det_tiles = Detector(a.teacher, imgsz=a.teacher_imgsz, conf=a.lo, device=a.device, tiles=a.key_tiles,
                             global_pass=False)
    lower = {n.lower(): i for i, n in enumerate(names)}
    name_map = {k: lower[v.lower()] for k, v in det.names.items() if v.lower() in lower}
    unmapped = [v for k, v in det.names.items() if k not in name_map]
    print(f"teacher {a.teacher}: {len(name_map)} classes mapped, ignored: {unmapped}", flush=True)

    skip_videos = eval_videos(data_yaml)
    vids = sorted({Path(p) for g in a.videos for p in glob.glob(g)})
    todo = []
    for v in vids:
        if v.stem in skip_videos or (a.exclude and re.search(a.exclude, v.name)):
            print(f"skip {v.name} (evaluation footage)", flush=True)
            continue
        todo.append(v)

    stats = {"images": 0, "labels": 0, "uncertain_painted": 0, "rescued_by_track": 0, "class_revoted": 0,
             "skipped_duplicate": 0, "from_tiles": 0, "per_class": defaultdict(int)}
    for v in todo:
        process_video(v, det, a.tracker, a, name_map, len(names), out, stats, det_tiles)

    stats["per_class"] = {names[k]: n for k, n in sorted(stats["per_class"].items())}
    stats["videos"] = [v.name for v in todo]
    stats["args"] = vars(a)
    (out / "pseudo_stats.json").write_text(json.dumps(stats, indent=1, ensure_ascii=False))
    (out / "data.yaml").write_text(yaml.safe_dump({"path": str(out.resolve()), "train": "train/images",
                                                   "val": "train/images", "names": dict(enumerate(names))},
                                                  sort_keys=False, allow_unicode=True))
    print(json.dumps({k: v for k, v in stats.items() if k != "args"}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()

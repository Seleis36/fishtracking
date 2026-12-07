#!/usr/bin/env python3
"""COCO-style box evaluation of the *deployment* detector on a YOLO-format split.

Unlike `yolo val`, this runs the exact Detector used at runtime (preprocess mode, tiling,
any backend: .pt / .onnx / NCNN / Hailo), and reports what matters for this tank:
  AP@[.5:.95], AP50, AP_small / medium / large (the prior report measured AP_small = 0.011),
  and per-class AP. Model classes are matched to dataset classes by *name*, so a model with a
  different class list (e.g. the 14-class Projex OBB model) is scored on the shared classes.

Size buckets are COCO's (small < 32², large > 96² pixels) measured in the evaluated image's pixels.

  python eval/coco_eval.py --model runs/seg/y11n/weights/best.pt --split test
  python eval/coco_eval.py --model ... --split test --tiles 2x2 --json runs/eval/tiles.json
"""

import argparse
import contextlib
import io
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fishfinder.detector import Detector  # noqa: E402


def load_split(data_yaml: Path, split: str, exclude: str | None = None):
    d = yaml.safe_load(data_yaml.read_text())
    base = Path(d.get("path") or data_yaml.parent)
    names = d["names"]
    names = [names[i] for i in sorted(names)] if isinstance(names, dict) else list(names)
    img_dir = base / d[split]
    images, anns = [], []
    files = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if exclude:
        import re

        files = [p for p in files if not re.search(exclude, p.name)]
    for i, img in enumerate(files):
        h, w = cv2.imread(str(img)).shape[:2]
        images.append({"id": i, "file_name": str(img), "width": w, "height": h})
        lbl = img_dir.parent / "labels" / (img.stem + ".txt")
        for line in (lbl.read_text().splitlines() if lbl.exists() else []):
            v = line.split()
            if not v:
                continue
            c, xy = int(v[0]), np.array(v[1:], float)
            if len(xy) == 4:  # cx cy w h
                cx, cy, bw, bh = xy * [w, h, w, h]
                x0, y0 = cx - bw / 2, cy - bh / 2
            else:
                pts = xy.reshape(-1, 2) * [w, h]
                x0, y0 = pts.min(0)
                bw, bh = pts.max(0) - (x0, y0)
            anns.append({"id": len(anns) + 1, "image_id": i, "category_id": c + 1, "bbox": [x0, y0, bw, bh],
                         "area": float(bw * bh), "iscrowd": 0})
    return names, images, anns


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", default=str(ROOT / "datasets/shark_tank_v1/data.yaml"))
    ap.add_argument("--split", default="test", help="any split key of the data.yaml (train, val, test, test_legacy, ...)")
    ap.add_argument("--imgsz", default=None,
                    help="640 (square) or HxW for a rectangular export, e.g. 384x640 (default: 640; RF-DETR: its training resolution)")
    ap.add_argument("--preprocess", default="letterbox", choices=["letterbox", "stretch"])
    ap.add_argument("--tiles", default=None, help="e.g. 2x2")
    ap.add_argument("--no-global", action="store_true", help="tiles only, no full-frame pass")
    ap.add_argument("--tile-max-obj", type=float, default=0.25,
                    help="with a global pass, keep tile detections smaller than this fraction of the tile")
    ap.add_argument("--conf", type=float, default=0.001, help="low threshold: AP integrates over all scores")
    ap.add_argument("--agnostic", action="store_true",
                    help="class-agnostic: score 'is it a fish' only (localisation, ignoring species)")
    ap.add_argument("--exclude", help="regex on image file names to leave out (e.g. frames a model trained on)")
    ap.add_argument("--ignore-class", nargs="+", default=[], metavar="NAME",
                    help="class-aware only: fish of these classes (e.g. 'Non identifiee', species unknown) become "
                         "ignore regions for every class, so no species prediction on them is a hit or a false positive")
    ap.add_argument("--device", default=None, help="cpu, 0, cuda ...")
    ap.add_argument("--json", help="write metrics JSON here")
    ap.add_argument("--dump", help="write per-image COCO match results here (.pkl) for eval/bootstrap.py")
    a = ap.parse_args()

    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    names, images, anns = load_split(Path(a.data), a.split, a.exclude)
    if a.agnostic:
        for x in anns:
            x["category_id"] = 1
    elif a.ignore_class:
        ign = {i + 1 for i, n in enumerate(names) if n.lower() in {c.lower() for c in a.ignore_class}}
        keep, crowd = [], []
        for x in anns:
            if x["category_id"] in ign:
                # pycocotools ignores detections matched to iscrowd GT; one copy per class covers any species guess
                crowd += [dict(x, category_id=k + 1, iscrowd=1) for k in range(len(names))]
            else:
                keep.append(x)
        anns = [dict(x, id=i + 1) for i, x in enumerate(keep + crowd)]
    det = Detector(a.model, imgsz=a.imgsz, conf=a.conf, preprocess=a.preprocess, tiles=a.tiles,
                   global_pass=not a.no_global, tile_max_obj=a.tile_max_obj, device=a.device)
    lower = [n.lower() for n in names]  # "Requin corail" (Roboflow seg project) == "Requin Corail" (shark_tank_v1)
    model_to_ds = {mi: lower.index(n.lower()) for mi, n in det.names.items() if n.lower() in lower}
    dropped = sorted(n for n in det.names.values() if n.lower() not in lower)

    preds, t = [], []
    det.warmup(shape=(images[0]["height"], images[0]["width"], 3))
    for im in images:
        img = cv2.imread(im["file_name"])
        t0 = time.perf_counter()
        d = det(img)
        t.append(time.perf_counter() - t0)
        for (x1, y1, x2, y2), s, c in zip(d.xyxy, d.conf, d.cls):
            if a.agnostic or int(c) in model_to_ds:
                preds.append({"image_id": im["id"], "category_id": 1 if a.agnostic else model_to_ds[int(c)] + 1,
                              "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)], "score": float(s)})

    gt = COCO()
    gt.dataset = {"images": images, "annotations": anns,
                  "categories": [{"id": 1, "name": "fish"}] if a.agnostic else
                      [{"id": i + 1, "name": n} for i, n in enumerate(names)]}
    with contextlib.redirect_stdout(io.StringIO()):
        gt.createIndex()
    keys = ["AP", "AP50", "AP75", "AP_small", "AP_medium", "AP_large",
            "AR1", "AR10", "AR100", "AR_small", "AR_medium", "AR_large"]
    if not preds:
        print("no predictions on the shared classes")
        stats = dict.fromkeys(keys, 0.0)
        per_class = {}
    else:
        dt = gt.loadRes(preds)
        ev = COCOeval(gt, dt, "bbox")
        with contextlib.redirect_stdout(io.StringIO()):
            ev.evaluate()
            ev.accumulate()
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            ev.summarize()
        stats = dict(zip(keys, (round(float(x), 4) for x in ev.stats)))
        if a.dump:
            # per-image match results (areas all + small, maxDet 100) for eval/bootstrap.py
            import pickle

            n_area, n_img = len(ev.params.areaRng), len(ev.params.imgIds)
            keep = ("dtScores", "dtMatches", "dtIgnore", "gtIgnore")
            per = {}
            for k, cat in enumerate(ev.params.catIds):
                for ai, area in ((0, "all"), (1, "small")):
                    for ii, img_id in enumerate(ev.params.imgIds):
                        e = ev.evalImgs[k * n_area * n_img + ai * n_img + ii]
                        if e is not None:
                            per[(cat, area, img_id)] = {f: np.asarray(e[f]) for f in keep}
            Path(a.dump).parent.mkdir(parents=True, exist_ok=True)
            Path(a.dump).write_bytes(pickle.dumps({
                "cat_ids": list(ev.params.catIds), "img_ids": list(ev.params.imgIds),
                "iou_thrs": ev.params.iouThrs, "rec_thrs": ev.params.recThrs,
                "images": {im["id"]: Path(im["file_name"]).name for im in images},
                "data": str(a.data), "split": a.split, "agnostic": a.agnostic, "eval": per, "stats": stats}))
        # precision: [T iou, R recall, K class, A area, M maxdet]
        prec = ev.eval["precision"]
        per_class = {}
        for k, cat in enumerate(ev.params.catIds):
            n_gt = sum(1 for x in anns if x["category_id"] == cat and not x["iscrowd"])
            if n_gt == 0:
                continue
            p = prec[:, :, k, 0, -1]
            p50 = prec[0, :, k, 0, -1]
            per_class["fish" if a.agnostic else names[cat - 1]] = {
                "n_gt": n_gt,
                "AP": round(float(p[p > -1].mean()), 4) if (p > -1).any() else 0.0,
                "AP50": round(float(p50[p50 > -1].mean()), 4) if (p50 > -1).any() else 0.0,
            }

    n_ignored = sum(1 for x in anns if x["iscrowd"]) // max(len(names), 1)
    anns = [x for x in anns if not x["iscrowd"]]
    small = sum(1 for x in anns if x["area"] < 32 ** 2)
    out = {
        "model": a.model, "split": a.split, "exclude": a.exclude, "agnostic": a.agnostic, "images": len(images), "gt_instances": len(anns), "gt_ignored": n_ignored,
        "gt_small_frac": round(small / max(len(anns), 1), 3),
        "imgsz": det.imgsz, "preprocess": det.preprocess, "tiles": a.tiles, "global_pass": not a.no_global,
        "tile_max_obj": a.tile_max_obj if a.tiles else None,
        "passes_per_frame": det.passes_per_frame,
        "detect_ms_mean": round(1000 * float(np.mean(t)), 1),
        "model_classes_not_in_dataset": dropped,
        **stats, "per_class": per_class,
    }
    print(f"\n{a.model}  [{a.split}: {len(images)} images, {len(anns)} fish, {out['gt_small_frac']:.0%} small]  "
          f"imgsz={det.imgsz} {det.preprocess} tiles={a.tiles or '-'}{' AGNOSTIC' if a.agnostic else ''}  {out['detect_ms_mean']} ms/frame (this machine)")
    print("  " + "  ".join(f"{k}={stats[k]:.3f}" for k in ("AP", "AP50", "AP_small", "AP_medium", "AP_large",
                                                         "AR100", "AR_small")))
    if per_class:
        print(f"  {'class':32s} {'n_gt':>5s} {'AP':>6s} {'AP50':>6s}")
        for n, v in sorted(per_class.items(), key=lambda kv: -kv[1]["n_gt"]):
            print(f"  {n:32s} {v['n_gt']:5d} {v['AP']:6.3f} {v['AP50']:6.3f}")
    if dropped:
        print(f"  (model classes absent from dataset, predictions ignored: {dropped})")
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

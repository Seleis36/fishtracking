#!/usr/bin/env python3
"""Training recipes for the shark tank (run on Colab / a GPU box; CPU works only for smoke tests).

Recipes are chosen by what the Pi 5 + AI HAT+ can run (Ultralytics Hailo export):
  yolo11n-seg, yolo11s-seg   instance segmentation — Hailo-compatible (YOLO26-seg is not)
  yolo11n-obb                oriented boxes — Hailo-compatible; labels derived from the polygons
  yolo26n-det                detection — Hailo-compatible, NMS-free; ~93% INT8 mAP50 retention vs ~96% for YOLO11n
  yolo26n-seg                for comparison on CPU/NCNN only

Augmentation is fixed-camera aware: no vertical flips or 90° rotations (sharks do not swim
upside down in front of a fixed camera, unlike the prior Roboflow offline augmentation),
mild rotation, strong scale jitter (teaches zoomed-in views, which tiling produces), and
copy-paste from the polygon masks to oversample rare species (segmentation only).

Note on imgsz: un-stretched images are 1138×640. At imgsz=640 they are letterboxed to
640×360, i.e. *fewer* pixels per fish than the stretched originals. Use --imgsz 960 or
1152 when targeting the AI HAT+ (a fixed rectangular input is fine for Hailo).

  python train/train.py --recipe yolo11n-seg --device 0                       # Colab
  python train/train.py --recipe yolo11n-seg --epochs 1 --fraction 0.2 --device cpu --batch 4   # smoke test
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]

RECIPES = {
    "yolo11n-seg": {"model": "yolo11n-seg.pt", "copy_paste": 0.3},
    "yolo11s-seg": {"model": "yolo11s-seg.pt", "copy_paste": 0.3},
    "yolo11m-seg": {"model": "yolo11m-seg.pt", "copy_paste": 0.3},
    "yolo11n-obb": {"model": "yolo11n-obb.pt", "derive": "obb"},
    "yolo26n-det": {"model": "yolo26n.pt"},
    "yolo26n-seg": {"model": "yolo26n-seg.pt", "copy_paste": 0.3},
    "yolo26s-seg": {"model": "yolo26s-seg.pt", "copy_paste": 0.3},
}

COMMON = dict(
    epochs=150, patience=40, batch=16, imgsz=640, cos_lr=True, close_mosaic=10,
    fliplr=0.5, flipud=0.0, degrees=5.0, shear=0.0, perspective=0.0,
    translate=0.1, scale=0.6, mosaic=1.0, mixup=0.0,
    hsv_h=0.015, hsv_s=0.5, hsv_v=0.4,
    plots=True, seed=0, deterministic=True,
)


def derive_obb_dataset(data_yaml: Path) -> Path:
    """Sibling dataset whose labels are polygon → minimum-area rotated rectangle (4 corners)."""
    d = yaml.safe_load(data_yaml.read_text())
    src = Path(d.get("path") or data_yaml.parent)
    dst = src.with_name(src.name + "_obb")
    for split in ("train", "val", "test"):
        if split not in d:
            continue
        img_src = src / d[split]
        img_dst = dst / d[split]
        lbl_dst = img_dst.parent / "labels"
        img_dst.mkdir(parents=True, exist_ok=True)
        lbl_dst.mkdir(parents=True, exist_ok=True)
        for img in img_src.iterdir():
            link = img_dst / img.name
            if not link.exists():
                link.symlink_to(img.resolve())
            h, w = cv2.imread(str(img)).shape[:2]
            lines = []
            lbl = img_src.parent / "labels" / (img.stem + ".txt")
            for line in (lbl.read_text().splitlines() if lbl.exists() else []):
                v = line.split()
                if not v:
                    continue
                xy = np.array(v[1:], float)
                if len(xy) == 4:
                    cx, cy, bw, bh = xy
                    pts = np.array([[cx - bw / 2, cy - bh / 2], [cx + bw / 2, cy - bh / 2],
                                    [cx + bw / 2, cy + bh / 2], [cx - bw / 2, cy + bh / 2]])
                else:
                    px = (xy.reshape(-1, 2) * [w, h]).astype(np.float32)
                    pts = cv2.boxPoints(cv2.minAreaRect(px)) / [w, h]
                pts = np.clip(pts, 0, 1)
                lines.append(v[0] + " " + " ".join(f"{x:.6f}" for x in pts.ravel()))
            (lbl_dst / (img.stem + ".txt")).write_text("\n".join(lines) + ("\n" if lines else ""))
    d["path"] = str(dst.resolve())
    out = dst / "data.yaml"
    out.write_text(yaml.safe_dump(d, sort_keys=False, allow_unicode=True))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--recipe", required=True, choices=sorted(RECIPES))
    ap.add_argument("--data", default=str(ROOT / "datasets/shark_tank_v1/data.yaml"))
    ap.add_argument("--project", default=str(ROOT / "runs/train"))
    ap.add_argument("--name", help="run name (default: recipe-imgsz)")
    ap.add_argument("--device", default=None, help="0 for the first GPU, cpu for CPU")
    ap.add_argument("--no-eval", action="store_true", help="skip eval/coco_eval.py on the test split afterwards")
    # any COMMON key can be overridden: --epochs 1 --imgsz 960 --fraction 0.2 ...
    for k, v in COMMON.items():
        ap.add_argument(f"--{k}", type=type(v) if not isinstance(v, bool) else lambda s: s.lower() == "true",
                        default=None)
    ap.add_argument("--fraction", type=float, default=None, help="train on a fraction of the train split")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--weights", help="start from these weights instead of the recipe's pretrained model "
                                      "(e.g. a pseudo-label pretrain run's best.pt, for fine-tuning)")
    ap.add_argument("--set", nargs="+", default=[], metavar="KEY=VALUE",
                    help="any other Ultralytics train argument, e.g. lr0=0.002 warmup_epochs=0 freeze=10")
    a = ap.parse_args()

    from ultralytics import YOLO

    recipe = dict(RECIPES[a.recipe])
    data = Path(a.data)
    if recipe.pop("derive", None) == "obb":
        data = derive_obb_dataset(data)
    args = dict(COMMON)
    args.update(recipe)
    for k in list(COMMON) + ["fraction", "workers"]:
        if getattr(a, k, None) is not None:
            args[k] = getattr(a, k)
    for kv in a.set:
        k, v = kv.split("=", 1)
        args[k] = yaml.safe_load(v)
    model_name = args.pop("model")
    if a.weights:
        model_name = a.weights
    name = a.name or f"{a.recipe}-{args['imgsz']}"

    model = YOLO(model_name)
    model.train(data=str(data), project=a.project, name=name, exist_ok=True, device=a.device, **args)
    best = Path(model.trainer.best)
    info = {"recipe": a.recipe, "init": model_name, "weights": str(best), "data": str(data), "args": args}
    (best.parents[1] / "fishfinder_recipe.json").write_text(json.dumps(info, indent=2))
    print(f"\nbest weights: {best}", flush=True)

    if not a.no_eval and best.exists():
        # models trained on --unstretch datasets see aspect-preserved images → letterbox at inference
        cmd = [sys.executable, str(ROOT / "eval/coco_eval.py"), "--model", str(best), "--data", str(a.data),
               "--split", "test", "--imgsz", str(args["imgsz"]), "--json", str(best.parents[1] / "coco_test.json")]
        subprocess.run(cmd, check=False)


if __name__ == "__main__":
    main()

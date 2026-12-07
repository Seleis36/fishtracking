#!/usr/bin/env python3
"""Would a second-stage crop classifier name species better than the detector does?

Crops every labelled fish of a tools/build_dataset.py dataset (box + padding, squared), embeds the crops with
pretrained backbones, fits a linear head on train crops (regularisation picked on val), and scores test crops:
  * BioCLIP (Tree-of-Life CLIP; also tried zero-shot from scientific names), OpenAI CLIP ViT-B/16, DINOv2-B
  * head-to-head with detectors: for every test fish a detector finds (IoU ≥ 0.5, any class), is the
    detector's own species right, and is the crop classifier right on the *detector's* box?
"Non identifiee" fish are left out of training and scoring (unknown species); the best head's guesses for them
are written to <out>/non_identifiee_suggestions.csv for review.

  python eval/crop_classifier.py --data datasets/shark_tank_v4/data.yaml --out runs/crops_v4 \\
      --detectors runs/train/v3-y11n-960-s2/weights/best.pt@960 runs/rfdetr/seg_m_v3/rfdetr_seg_medium_shark_tank_v3.pt
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

UNKNOWN = "non identifiee"
# Scientific names for zero-shot BioCLIP. Best guesses from the French common names; "Lippu rondeau" is the least
# certain (sweetlips genus).
SCIENTIFIC = {
    "Carang a grosse tete": "Caranx ignobilis", "Lippu rondeau": "Plectorhinchus", "Merou": "Epinephelus",
    "Platax a longues nageoires": "Platax teira", "Poisson papillon a nez noir": "Johnrandallia nigrirostris",
    "Poisson papillon raton laveur": "Chaetodon lunula", "Poisson-cocher gregaire": "Heniochus diphreutes",
    "Requin a nez noir": "Carcharhinus acronotus", "Requin a pointes noires": "Carcharhinus melanopterus",
    "Requin corail": "Triaenodon obesus", "Requin gris": "Carcharhinus plumbeus",
    "Requin gris de recif": "Carcharhinus amblyrhynchos", "Requin nourrice": "Ginglymostoma cirratum",
    "Requin zebre": "Stegostoma tigrinum",
}


def box_of(coords: list[float], w: int, h: int) -> np.ndarray:
    xy = np.asarray(coords, float)
    if len(xy) == 4:
        cx, cy, bw, bh = xy * [w, h, w, h]
        return np.array([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2])
    pts = xy.reshape(-1, 2) * [w, h]
    return np.concatenate([pts.min(0), pts.max(0)])


def crop(img: np.ndarray, box: np.ndarray, pad: float = 0.15) -> np.ndarray:
    """Square crop around the box (+pad each side), edge-replicated where it leaves the frame. RGB."""
    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    s = max(x1 - x0, y1 - y0) * (1 + 2 * pad)
    s = max(s, 8)
    X0, Y0 = int(round(cx - s / 2)), int(round(cy - s / 2))
    S = int(round(s))
    h, w = img.shape[:2]
    padded = cv2.copyMakeBorder(img, S, S, S, S, cv2.BORDER_REPLICATE)
    c = padded[Y0 + S:Y0 + 2 * S, X0 + S:X0 + 2 * S]
    return np.ascontiguousarray(c[:, :, ::-1])


def collect(data_yaml: Path, splits: list[str]):
    d = yaml.safe_load(data_yaml.read_text())
    base = Path(d.get("path") or data_yaml.parent)
    names = d["names"]
    names = [names[i] for i in sorted(names)] if isinstance(names, dict) else list(names)
    man = {}
    if (data_yaml.parent / "manifest.json").exists():
        man = {m["image"]: m for m in json.loads((data_yaml.parent / "manifest.json").read_text())}
    rows = []
    for split in splits:
        img_dir = base / d[split]
        for p in sorted(img_dir.iterdir()):
            img = cv2.imread(str(p))
            h, w = img.shape[:2]
            lbl = img_dir.parent / "labels" / (p.stem + ".txt")
            for i, line in enumerate(lbl.read_text().splitlines() if lbl.exists() else []):
                v = line.split()
                if not v:
                    continue
                b = box_of([float(x) for x in v[1:]], w, h)
                rows.append({"split": split, "image": str(p), "video": man.get(p.name, {}).get("video"),
                             "idx": i, "cls": names[int(v[0])], "box": b, "size": float(max(b[2] - b[0], b[3] - b[1])),
                             "crop": crop(img, b)})
    return names, rows


class Backbone:
    def __init__(self, name: str, device: str = "cpu"):
        import torch

        self.name, self.device, self.torch = name, device, torch
        self.tokenizer = None
        if name in ("bioclip", "clip-b16"):
            import open_clip

            spec = ("hf-hub:imageomics/bioclip", None) if name == "bioclip" else ("ViT-B-16", "openai")
            self.model, _, self.pre = open_clip.create_model_and_transforms(spec[0], pretrained=spec[1])
            self.tokenizer = open_clip.get_tokenizer(spec[0])
        elif name == "dinov2-b":
            from transformers import AutoImageProcessor, AutoModel

            self.proc = AutoImageProcessor.from_pretrained("facebook/dinov2-base")
            self.model = AutoModel.from_pretrained("facebook/dinov2-base")
        else:
            raise ValueError(name)
        self.model.eval().to(device)

    def embed(self, crops: list[np.ndarray], bs: int = 64) -> np.ndarray:
        from PIL import Image

        out = []
        with self.torch.no_grad():
            for i in range(0, len(crops), bs):
                ims = [Image.fromarray(c) for c in crops[i:i + bs]]
                if self.name == "dinov2-b":
                    x = self.proc(images=ims, return_tensors="pt")["pixel_values"].to(self.device)
                    o = self.model(pixel_values=x)
                    f = self.torch.cat([o.last_hidden_state[:, 0], o.last_hidden_state[:, 1:].mean(1)], 1)
                else:
                    x = self.torch.stack([self.pre(im) for im in ims]).to(self.device)
                    f = self.model.encode_image(x)
                out.append(self.torch.nn.functional.normalize(f.float(), dim=-1).cpu().numpy())
        return np.concatenate(out)

    def text(self, prompts: list[str]) -> np.ndarray:
        with self.torch.no_grad():
            t = self.model.encode_text(self.tokenizer(prompts).to(self.device))
            return self.torch.nn.functional.normalize(t.float(), dim=-1).cpu().numpy()


def fit_head(Xtr, ytr, Xva, yva):
    from sklearn.linear_model import LogisticRegression

    best = None
    for C in (0.3, 1, 3, 10, 30):
        clf = LogisticRegression(C=C, max_iter=3000, class_weight="balanced")
        clf.fit(Xtr, ytr)
        acc = (clf.predict(Xva) == yva).mean() if len(yva) else 0
        if best is None or acc > best[0]:
            best = (acc, C, clf)
    return best


def scores(y, p, classes) -> dict:
    y, p = np.asarray(y), np.asarray(p)
    per = {c: float((p[y == c] == c).mean()) for c in classes if (y == c).any()}
    return {"n": int(len(y)), "acc": float((y == p).mean()) if len(y) else 0.0,
            "macro_acc": float(np.mean(list(per.values()))) if per else 0.0, "per_class": per}


def match_detections(det, rows_img, img) -> list:
    """For each GT row of one image: (detector class name, detector box) of the best IoU ≥ 0.5 detection, or None."""
    d = det(img)
    out = []
    for r in rows_img:
        if not len(d):
            out.append(None)
            continue
        b = r["box"]
        ix = np.clip(np.minimum(b[2], d.xyxy[:, 2]) - np.maximum(b[0], d.xyxy[:, 0]), 0, None)
        iy = np.clip(np.minimum(b[3], d.xyxy[:, 3]) - np.maximum(b[1], d.xyxy[:, 1]), 0, None)
        inter = ix * iy
        iou = inter / ((b[2] - b[0]) * (b[3] - b[1]) + (d.xyxy[:, 2] - d.xyxy[:, 0]) * (d.xyxy[:, 3] - d.xyxy[:, 1]) - inter)
        j = int(iou.argmax())
        out.append((det.names[int(d.cls[j])], d.xyxy[j].copy()) if iou[j] >= 0.5 else None)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(ROOT / "datasets/shark_tank_v4/data.yaml"))
    ap.add_argument("--out", default=str(ROOT / "runs/crops_v4"))
    ap.add_argument("--backbones", nargs="+", default=["bioclip", "dinov2-b", "clip-b16"])
    ap.add_argument("--detectors", nargs="*", default=[], help="model[@imgsz] to compare against on test fish")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    names, rows = collect(Path(a.data), ["train", "val", "test"])
    print(f"{len(rows)} crops: " + ", ".join(f"{s} {sum(r['split'] == s for r in rows)}" for s in ("train", "val", "test")),
          flush=True)
    known = [r for r in rows if r["cls"].lower() != UNKNOWN]
    classes = sorted({r["cls"] for r in known})
    report = {"crops": {s: sum(r["split"] == s for r in known) for s in ("train", "val", "test")}, "backbones": {}}

    heads = {}
    for bb in a.backbones:
        cache = out / f"emb_{bb}.npy"
        model = Backbone(bb, a.device)
        if cache.exists() and len(np.load(cache)) == len(rows):
            E = np.load(cache)
        else:
            E = model.embed([r["crop"] for r in rows])
            np.save(cache, E)
        idx = {s: [i for i, r in enumerate(rows) if r["split"] == s and r["cls"].lower() != UNKNOWN] for s in ("train", "val", "test")}
        y = np.array([r["cls"] for r in rows])
        acc_va, C, clf = fit_head(E[idx["train"]], y[idx["train"]], E[idx["val"]], y[idx["val"]])
        pred = clf.predict(E[idx["test"]])
        res = {"C": C, "val_acc": float(acc_va), "test": scores(y[idx["test"]], pred, classes)}
        sizes = np.array([rows[i]["size"] for i in idx["test"]])
        res["test_by_size"] = {lab: scores(y[idx["test"]][m], pred[m], classes)["acc"]
                               for lab, m in (("<32px", sizes < 32), ("32-96px", (sizes >= 32) & (sizes < 96)), (">=96px", sizes >= 96))
                               if m.any()}
        if model.tokenizer is not None:
            cls_zs = [c for c in classes if c in SCIENTIFIC]
            prompts = [f"a photo of {SCIENTIFIC[c]}." if bb == "bioclip" else f"a photo of a {c}, a type of fish." for c in cls_zs]
            T = model.text(prompts)
            zs = np.array(cls_zs)[(E[idx["test"]] @ T.T).argmax(1)]
            res["zero_shot_test"] = scores(y[idx["test"]], zs, classes)
        report["backbones"][bb] = res
        heads[bb] = (model, clf, res["test"]["macro_acc"])
        print(f"{bb:10s} linear head: test acc {res['test']['acc']:.3f}  macro {res['test']['macro_acc']:.3f}  (val {acc_va:.3f}, C={C})"
              + (f"  | zero-shot acc {res['zero_shot_test']['acc']:.3f} macro {res['zero_shot_test']['macro_acc']:.3f}"
                 if "zero_shot_test" in res else "") + f"  by size {res['test_by_size']}", flush=True)

    best_bb = max(heads, key=lambda k: heads[k][2])
    model, clf, _ = heads[best_bb]
    report["best_backbone"] = best_bb

    # suggestions for the unknown-species fish (all splits)
    E = np.load(out / f"emb_{best_bb}.npy")
    unk = [i for i, r in enumerate(rows) if r["cls"].lower() == UNKNOWN]
    if unk:
        P = clf.predict_proba(E[unk])
        with open(out / "non_identifiee_suggestions.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["image", "label_line", "split", "box_px", "suggested", "prob"])
            for i, p in zip(unk, P):
                k = int(p.argmax())
                w.writerow([rows[i]["image"], rows[i]["idx"], rows[i]["split"], int(rows[i]["size"]), clf.classes_[k], f"{p[k]:.3f}"])

    # head-to-head with detectors on the fish each detector finds
    if a.detectors:
        from fishfinder.detector import Detector

        test = [r for r in rows if r["split"] == "test" and r["cls"].lower() != UNKNOWN]
        by_img = defaultdict(list)
        for r in test:
            by_img[r["image"]].append(r)
        report["detectors"] = {}
        for spec in a.detectors:
            path, _, sz = spec.partition("@")
            det = Detector(path, imgsz=sz or None, conf=0.05, device=a.device if a.device != "cpu" else "cpu")
            y, pd, pc, found = [], [], [], 0
            crops = []
            for im_path, rs in by_img.items():
                img = cv2.imread(im_path)
                for r, m in zip(rs, match_detections(det, rs, img)):
                    if m is None:
                        continue
                    found += 1
                    y.append(r["cls"])
                    pd.append(m[0])
                    crops.append(crop(img, m[1]))
            pc = list(clf.predict(model.embed(crops))) if crops else []
            r_det, r_crop = scores(y, pd, classes), scores(y, pc, classes)
            report["detectors"][spec] = {"found": found, "of": len(test), "detector": r_det, f"crop_{best_bb}": r_crop}
            print(f"{Path(path).parent.parent.name or Path(path).stem:28s} finds {found}/{len(test)} test fish | species acc: "
                  f"detector {r_det['acc']:.3f} (macro {r_det['macro_acc']:.3f})  vs  {best_bb} crop head {r_crop['acc']:.3f} "
                  f"(macro {r_crop['macro_acc']:.3f})", flush=True)

    (out / "report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False))
    print(f"report: {out / 'report.json'}")


if __name__ == "__main__":
    main()

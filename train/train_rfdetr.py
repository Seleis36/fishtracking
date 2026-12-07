#!/usr/bin/env python3
"""Train an RF-DETR-Seg teacher locally on a leak-free YOLO-seg dataset (tools/build_dataset.py output).

The Roboflow-trained RF-DETR checkpoints were trained on a random frame split, so they have seen
frames of every recording session, including the ones we test on. This trains the same architecture
on our train/val split only, so teacher, pseudo-labels and students are all clean w.r.t. the test
sessions. The run writes <out>/checkpoint_best_total.pth (Roboflow-format) and a sidecar copy
<out>/<name>.pt + <name>.yaml that fishfinder.detector.Detector loads directly.

  train/train_rfdetr_rocm.sh --data datasets/shark_tank_v3 --out runs/rfdetr/seg_m_v3 --epochs 40
"""

import argparse
import shutil
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = {"seg-nano": "RFDETRSegNano", "seg-small": "RFDETRSegSmall", "seg-medium": "RFDETRSegMedium",
            "seg-large": "RFDETRSegLarge"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="dataset dir with data.yaml, train/ and val/ (images + labels)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--variant", default="seg-medium", choices=sorted(VARIANTS))
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=2, help="2 fits a 10 GB RX 6700 with multi-scale up to 552 px")
    ap.add_argument("--accum", type=int, default=8, help="gradient accumulation (effective batch = batch × accum)")
    ap.add_argument("--amp", default="fp16", choices=["fp16", "bf16", "none"],
                    help="fp16: RDNA2 has no bf16 units (rfdetr's 'auto' picks bf16 there and it is slow)")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--resolution", type=int, default=None, help="default: the variant's (432 for seg-medium)")
    ap.add_argument("--patience", type=int, default=12)
    ap.add_argument("--weights", default=None, help="start from this checkpoint (e.g. a stage-1 run's .pt) instead "
                                                    "of the COCO-pretrained weights")
    ap.add_argument("--resume", default=None, help="continue an interrupted run from its last.ckpt (written every "
                                                   "epoch); same --out and settings as the original run")
    a = ap.parse_args()

    import rfdetr

    data = Path(a.data).resolve()
    names = yaml.safe_load((data / "data.yaml").read_text())["names"]
    names = [names[i] for i in sorted(names)] if isinstance(names, dict) else list(names)
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    kw = {"resolution": a.resolution} if a.resolution else {}
    if a.weights:
        kw["pretrain_weights"] = str(Path(a.weights).resolve())
    model = getattr(rfdetr, VARIANTS[a.variant])(**kw)
    t0 = time.time()
    if a.resume:
        print(f"resuming from {a.resume}", flush=True)
    model.train(resume=str(Path(a.resume).resolve()) if a.resume else None,dataset_dir=str(data), dataset_file="yolo", output_dir=str(out), epochs=a.epochs,
                batch_size=a.batch, grad_accum_steps=a.accum, lr=a.lr, num_workers=a.workers,
                early_stopping=True, early_stopping_patience=a.patience, class_names=names,
                tensorboard=False, progress_bar=None, amp_dtype=None if a.amp == "none" else a.amp)
    print(f"training took {(time.time() - t0) / 60:.1f} min", flush=True)

    best = next((out / f for f in ("checkpoint_best_total.pth", "checkpoint_best_ema.pth", "checkpoint_best_regular.pth")
                 if (out / f).exists()), None)
    if best is None:
        raise SystemExit(f"no best checkpoint in {out}")
    stem = f"rfdetr_{a.variant.replace('-', '_')}_{data.name}"
    shutil.copy2(best, out / f"{stem}.pt")
    res = a.resolution or model.model_config.resolution
    # Detector sidecar. Roboflow checkpoints put an unused superclass at id 0; a local YOLO-format run
    # uses the dataset ids directly, so names are the dataset's (verify with eval/coco_eval.py).
    (out / f"{stem}.yaml").write_text(yaml.safe_dump(
        {"arch": f"rfdetr-{a.variant}", "num_classes": len(names), "resolution": res, "names": names,
         "trained_on": str(data), "source_checkpoint": best.name}, sort_keys=False, allow_unicode=True))
    print(f"teacher: {out / (stem + '.pt')} (+ .yaml)", flush=True)


if __name__ == "__main__":
    main()

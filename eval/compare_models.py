#!/usr/bin/env python3
"""Score several detectors on the held-out splits and print one markdown table.

For each model × split it runs eval/coco_eval.py twice:
  * class-agnostic ("is it a fish": what the tracker needs), every labelled fish counts;
  * species-aware, with "Non identifiee" fish as ignore regions (their species is unknown, so a
    species guess on them is neither a hit nor a false positive).

  python eval/compare_models.py --data datasets/shark_tank_v2/data.yaml --splits test test_legacy \\
      --models runs/train/v2-y11n-640-real/weights/best.pt weights/rfdetr/rfdetr_seg_medium_v2.pt \\
      --out docs/eval_v2.md
A model can carry eval options after a '@': 'best.pt@imgsz=960' or 'best.pt@imgsz=960,tiles=2x2'.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(model: str, opts: dict, data: str, split: str, agnostic: bool, out_json: Path, device: str | None) -> dict:
    if out_json.exists() and out_json.with_suffix(".pkl").exists():
        return json.loads(out_json.read_text())
    cmd = [sys.executable, str(ROOT / "eval/coco_eval.py"), "--model", model, "--data", data, "--split", split,
           "--json", str(out_json), "--dump", str(out_json.with_suffix(".pkl"))]
    cmd += ["--agnostic"] if agnostic else ["--ignore-class", "Non identifiee"]
    if device:
        cmd += ["--device", device]
    for k, v in opts.items():
        cmd += [f"--{k.replace('_', '-')}", v]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode or not out_json.exists():
        print(r.stdout[-2000:], r.stderr[-4000:], file=sys.stderr)
        raise SystemExit(f"coco_eval failed for {model} {split}")
    return json.loads(out_json.read_text())


def label(model: str) -> str:
    p = Path(model)
    if p.parent.name == "weights" and p.parents[1].parent.name == "train":
        return p.parents[1].name
    return p.stem


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--data", default=str(ROOT / "datasets/shark_tank_v2/data.yaml"))
    ap.add_argument("--splits", nargs="+", default=["test", "test_legacy"])
    ap.add_argument("--cache", default=str(ROOT / "runs/eval"), help="per-run JSON cache (delete to recompute)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", help="also write the table to this markdown file")
    ap.add_argument("--bootstrap", type=int, default=0, metavar="N",
                    help="also run eval/bootstrap.py with N two-level resamples per split × mode (e.g. 1000)")
    a = ap.parse_args()

    cache = Path(a.cache)
    cache.mkdir(parents=True, exist_ok=True)
    rows = []
    for spec in a.models:
        model, _, optstr = spec.partition("@")
        opts = dict(kv.split("=", 1) for kv in optstr.split(",") if kv)
        tag = label(model) + ("" if not opts else "@" + ",".join(f"{k}={v}" for k, v in opts.items()))
        row = {"model": tag}
        for split in a.splits:
            for agn in (True, False):
                key = f"{tag}__{split}__{'agn' if agn else 'cls'}".replace("/", "_")
                r = run(model, opts, a.data, split, agn, cache / f"{key}.json", a.device)
                row[(split, agn)] = r
                print(f"{tag:40s} {split:12s} {'agnostic' if agn else 'species ':8s} AP={r['AP']:.3f} "
                      f"AP50={r['AP50']:.3f} AR100={r['AR100']:.3f} APs={r['AP_small']:.3f}  "
                      f"{r['detect_ms_mean']} ms", flush=True)
        rows.append(row)

    lines = []
    for split in a.splits:
        r0 = rows[0][(split, True)]
        lines += [f"### {split} — {r0['images']} images, {r0['gt_instances']} fish ({r0['gt_small_frac']:.0%} small)", "",
                  "| model | fish AP | fish AP50 | fish AR100 | fish AP_small | species mAP | species mAP50 | ms/img* |",
                  "|---|---|---|---|---|---|---|---|"]
        for row in rows:
            g, c = row[(split, True)], row[(split, False)]
            lines.append(f"| {row['model']} | {g['AP']:.3f} | {g['AP50']:.3f} | {g['AR100']:.3f} | {g['AP_small']:.3f} "
                         f"| {c['AP']:.3f} | {c['AP50']:.3f} | {g['detect_ms_mean']} |")
        lines.append("")
    lines.append("*ms/img: this machine, eval process (GPU if --device), not a deployment latency; "
                 "use eval/bench_latency.py for that.")
    if a.bootstrap:
        for split in a.splits:
            for mode in ("agn", "cls"):
                dumps = [str(cache / f"{row['model']}__{split}__{mode}.pkl".replace("/", "_")) for row in rows]
                r = subprocess.run([sys.executable, str(ROOT / "eval/bootstrap.py"), "--data", a.data, "--n",
                                    str(a.bootstrap), *dumps], capture_output=True, text=True)
                title = "fish (class-agnostic)" if mode == "agn" else "species"
                lines += ["", f"#### {split}: bootstrap, {title} AP", "", "```", r.stdout.strip() or r.stderr[-1500:], "```"]
    table = "\n".join(lines)
    print("\n" + table)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(table + "\n")


if __name__ == "__main__":
    main()

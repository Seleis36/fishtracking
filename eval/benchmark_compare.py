#!/usr/bin/env python3
"""End-to-end benchmark comparing old vs new models and raw vs smooth tracking.

Runs four honest measurements on the same dataset and videos:
  1. COCO detection accuracy (class-agnostic fish AP + species mAP, AP_small, AR100) via eval/coco_eval.py
  2. Real-video tracking stability & smoothness (before vs after coasting/smoothing) via run.py + eval/track_stats.py
  3. End-to-end detector latency & FPS via eval/bench_latency.py
  4. Optional side-by-side preview video (runs/benchmark/*.mp4)

Example:
  .venv/Scripts/python.exe eval/benchmark_compare.py \\
      --models old_projex_obb=models/projex_yolo11_obb_v13.pt new_y11n_seg=weights/seg/y11nseg_cpu60.pt \\
      --data datasets/shark_tank_v1/data.yaml --videos data/videos/shark_part0.mp4 data/videos/shark_test2.mp4 \\
      --out runs/benchmark
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run_cmd(cmd: list[str], label: str) -> str:
    print(f"\n>>> [{label}] {' '.join(cmd)}", flush=True)
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout[-2000:], r.stderr[-3000:], file=sys.stderr)
        raise SystemExit(f"Step failed: {label}")
    return r.stdout


def parse_model_spec(spec: str) -> tuple[str, str, dict[str, str]]:
    """'tag=path/to/model.pt@imgsz=960' -> (tag, path, {'imgsz': '960'})."""
    if "=" in spec.split("@", 1)[0]:
        tag, rest = spec.split("=", 1)
    else:
        rest = spec
        tag = Path(rest.split("@", 1)[0]).stem
    path, _, optstr = rest.partition("@")
    opts = dict(kv.split("=", 1) for kv in optstr.split(",") if kv)
    return tag, path, opts


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", required=True,
                    help="model specs: tag=path[@imgsz=640,preprocess=letterbox]")
    ap.add_argument("--data", default=str(ROOT / "datasets/shark_tank_v1/data.yaml"))
    ap.add_argument("--split", default="test")
    ap.add_argument("--exclude", default="^IMG_7100",
                    help="optional leak-free exclusion regex for a secondary clean eval ('' to skip)")
    ap.add_argument("--videos", nargs="+", default=[str(ROOT / "data/videos/shark_part0.mp4"),
                                                    str(ROOT / "data/videos/shark_test2.mp4")])
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--latency-frames", type=int, default=40)
    ap.add_argument("--out", default=str(ROOT / "runs/benchmark"))
    a = ap.parse_args()

    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    models = [parse_model_spec(s) for s in a.models]
    py = sys.executable

    results = {"detection": {}, "tracking": {}, "latency": {}}

    # 1. Detection evaluation (full test + optional leak-free subset, agnostic + species)
    splits_to_eval = [(a.split, None)]
    if a.exclude:
        splits_to_eval.append((f"{a.split}_clean", a.exclude))

    for tag, path, opts in models:
        results["detection"][tag] = {}
        for split_label, excl in splits_to_eval:
            results["detection"][tag][split_label] = {}
            for mode, agn in (("agnostic", True), ("species", False)):
                out_json = out_dir / "coco" / f"{tag}__{split_label}__{mode}.json"
                if not out_json.exists():
                    cmd = [py, str(ROOT / "eval/coco_eval.py"), "--model", path, "--data", a.data,
                           "--split", a.split, "--json", str(out_json)]
                    if agn:
                        cmd.append("--agnostic")
                    if excl:
                        cmd += ["--exclude", excl]
                    for k, v in opts.items():
                        cmd += [f"--{k.replace('_', '-')}", v]
                    run_cmd(cmd, f"coco {tag} {split_label} {mode}")
                results["detection"][tag][split_label][mode] = json.loads(out_json.read_text())

    # 2. Tracking evaluation on real videos: raw (before) vs smooth (after)
    for vid in a.videos:
        vname = Path(vid).stem
        results["tracking"][vname] = {}
        for tag, path, opts in models:
            results["tracking"][vname][tag] = {}
            for variant, extra in (
                ("raw", ["--no-smooth", "--no-low-conf-recovery"]),
                ("smooth", []),
            ):
                pq = out_dir / "track" / f"{vname}__{tag}__{variant}.parquet"
                summ = out_dir / "track" / f"{vname}__{tag}__{variant}_summary.json"
                stat_json = out_dir / "track" / f"{vname}__{tag}__{variant}_stats.json"
                if not pq.exists():
                    cmd = [py, str(ROOT / "run.py"), "--source", vid, "--model", path,
                           "--stride", str(a.stride), "--tracks", str(pq), "--summary", str(summ), *extra]
                    for k, v in opts.items():
                        cmd += [f"--{k.replace('_', '-')}", v]
                    run_cmd(cmd, f"track {vname} {tag} {variant}")
                if not stat_json.exists():
                    run_cmd([py, str(ROOT / "eval/track_stats.py"), str(pq), "--json", str(stat_json)],
                            f"stats {vname} {tag} {variant}")
                results["tracking"][vname][tag][variant] = {
                    "stats": json.loads(stat_json.read_text()),
                    "run": json.loads(summ.read_text()) if summ.exists() else {},
                }

    # 3. Latency benchmark on first video (1280x720)
    lat_json = out_dir / "latency.json"
    if not lat_json.exists():
        # Group by imgsz/preprocess so each model is timed with its own settings
        all_lat = []
        host = ""
        frame_size = []
        for tag, path, opts in models:
            sub_json = out_dir / f"latency_{tag}.json"
            if not sub_json.exists():
                cmd = [py, str(ROOT / "eval/bench_latency.py"), "--models", path,
                       "--imgsz", opts.get("imgsz", "640"),
                       "--preprocess", opts.get("preprocess", "letterbox"),
                       "--source", a.videos[0], "--resize", "1280", "720",
                       "--n", str(a.latency_frames), "--json", str(sub_json)]
                run_cmd(cmd, f"latency {tag}")
            blob = json.loads(sub_json.read_text())
            host = blob["host"]
            frame_size = blob["frame_size"]
            for r in blob["results"]:
                r["tag"] = tag
                all_lat.append(r)
        lat_json.write_text(json.dumps({"host": host, "frame_size": frame_size, "results": all_lat}, indent=2))
    results["latency"] = json.loads(lat_json.read_text())

    summary_path = out_dir / "benchmark_results.json"
    summary_path.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"\nSaved complete benchmark results to {summary_path}")


if __name__ == "__main__":
    main()

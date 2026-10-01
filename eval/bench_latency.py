#!/usr/bin/env python3
"""End-to-end detector latency per backend × input size × tiling, on real tank frames.

Times the full Detector call (resize/letterbox, inference, decoding, tile merging), unlike the
"inference only" numbers usually quoted. Frames are decoded up front so video decoding is not
counted. Run it on the desktop now and on the Pi later with the same arguments.

  python eval/bench_latency.py --models models/projex_yolo11_obb_v13.pt weights/x_ncnn_model \
      --imgsz 640 --tiles none 2x2 --source data/videos/shark_test2.mp4
"""

import argparse
import json
import platform
import sys
import time
from itertools import product
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fishfinder.detector import Detector  # noqa: E402


def backend_of(model: str) -> str:
    p = model.rstrip("/")
    for suffix, name in (("_ncnn_model", "ncnn"), ("_hailo_model", "hailo"), ("_openvino_model", "openvino"),
                         (".onnx", "onnx"), (".pt", "pytorch"), (".engine", "tensorrt")):
        if p.endswith(suffix):
            return name
    return "?"


def load_frames(source: str, n: int, skip_s: float = 1.0) -> list[np.ndarray]:
    src = Path(source)
    if src.is_dir():
        files = sorted(p for p in src.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        frames = [cv2.imread(str(f)) for f in files[:n]]
    else:
        cap = cv2.VideoCapture(source)
        cap.set(cv2.CAP_PROP_POS_MSEC, skip_s * 1000)
        frames = []
        while len(frames) < n:
            ok, img = cap.read()
            if not ok:
                break
            frames.append(img)
        cap.release()
    if not frames:
        sys.exit(f"no frames read from {source}")
    while len(frames) < n:  # short sources: loop
        frames += frames[: n - len(frames)]
    return frames


def host_info() -> str:
    cpu = platform.processor() or platform.machine()
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith(("model name", "Model")):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    return f"{platform.node()} | {cpu} | {platform.machine()} | python {platform.python_version()}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--imgsz", nargs="+", default=["640"], help="640 (square) or HxW, e.g. 384x640")
    ap.add_argument("--tiles", nargs="+", default=["none"])
    ap.add_argument("--preprocess", default="letterbox", choices=["letterbox", "stretch"])
    ap.add_argument("--source", default=str(ROOT / "data/videos/shark_test2.mp4"))
    ap.add_argument("--n", type=int, default=60, help="timed frames per configuration")
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--resize", type=int, nargs=2, metavar=("W", "H"),
                    help="resize frames first, e.g. 1280 720 to mimic the Pi camera lores stream")
    ap.add_argument("--json")
    a = ap.parse_args()

    frames = load_frames(a.source, a.n + a.warmup)
    if a.resize:
        frames = [cv2.resize(f, tuple(a.resize), interpolation=cv2.INTER_AREA) for f in frames]
    h, w = frames[0].shape[:2]
    print(f"host: {host_info()}\nframes: {w}×{h} from {a.source}\n")
    print(f"{'model':42s} {'backend':8s} {'imgsz':>7s} {'tiles':>5s} {'passes':>6s} {'p50 ms':>7s} {'p95 ms':>7s} "
          f"{'FPS':>6s} {'det/frame':>9s}")
    results = []
    for model, imgsz, tiles in product(a.models, a.imgsz, a.tiles):
        det = Detector(model, imgsz=imgsz, preprocess=a.preprocess, tiles=tiles)
        for f in frames[: a.warmup]:
            det(f)
        t, n_det = [], 0
        for f in frames[a.warmup:]:
            t0 = time.perf_counter()
            d = det(f)
            t.append(1000 * (time.perf_counter() - t0))
            n_det += len(d)
        r = {"model": model, "backend": backend_of(model), "imgsz": str(imgsz), "tiles": tiles,
             "passes": det.passes_per_frame, "p50_ms": round(float(np.percentile(t, 50)), 1),
             "p95_ms": round(float(np.percentile(t, 95)), 1), "fps": round(1000 / float(np.mean(t)), 1),
             "det_per_frame": round(n_det / len(t), 1)}
        results.append(r)
        print(f"{Path(model).name[:42]:42s} {r['backend']:8s} {str(imgsz):>7s} {tiles:>5s} {r['passes']:6d} "
              f"{r['p50_ms']:7.1f} {r['p95_ms']:7.1f} {r['fps']:6.1f} {r['det_per_frame']:9.1f}")
    print(f"\nOn the Pi: python eval/bench_latency.py --models <exported models> --imgsz {' '.join(map(str, a.imgsz))} "
          f"--tiles {' '.join(a.tiles)} --source {a.source}")
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps({"host": host_info(), "frame_size": [w, h], "results": results}, indent=2))


if __name__ == "__main__":
    main()

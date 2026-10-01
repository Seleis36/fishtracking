#!/usr/bin/env python3
"""Compare tracker configs on one clip: the detector runs once (cached), each tracker replays it.

  python eval/sweep_trackers.py --source data/videos/shark_part0.mp4 --stride 2
  python eval/sweep_trackers.py --source clip.mp4 --trackers configs/trackers/bytetrack_fish.yaml my.yaml

Prints eval/track_stats.py proxies side by side. With a CVAT ground truth for the clip, also pass
the MOT outputs (runs/sweep/<clip>/<tracker>.txt) to eval/track_eval.py.
"""

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True)
    ap.add_argument("--trackers", nargs="+", default=sorted(str(p) for p in (ROOT / "configs/trackers").glob("*.yaml")))
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--model", help="override the config's detector model")
    ap.add_argument("--out", default=str(ROOT / "runs/sweep"))
    a, extra = ap.parse_known_args()  # extra args go to run.py (e.g. --tiles 2x2 --imgsz 960)

    clip = Path(a.source).stem + (f"_s{a.stride}" if a.stride > 1 else "") + ("".join(extra).replace("-", "_") or "")
    out = Path(a.out) / clip
    out.mkdir(parents=True, exist_ok=True)
    cache = out / "detections.pkl"
    logs = []
    for t in a.trackers:
        name = Path(t).stem
        cmd = [sys.executable, str(ROOT / "run.py"), "--source", a.source, "--stride", str(a.stride),
               "--det-cache", str(cache), "--tracker", t, "--tracks", str(out / f"{name}.parquet"),
               "--mot", str(out / f"{name}.txt"), "--summary", str(out / f"{name}.json"), *extra]
        if a.model:
            cmd += ["--model", a.model]
        print(f"· {name}{' (running detector, filling cache)' if not cache.exists() else ''}", flush=True)
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode:
            print(r.stdout[-2000:], r.stderr[-2000:])
            sys.exit(f"{name} failed")
        logs.append(str(out / f"{name}.parquet"))
    subprocess.run([sys.executable, str(ROOT / "eval/track_stats.py"), *logs, "--json", str(out / "compare.json")])


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Run the FishFinder pipeline on a video, a folder of images, a webcam, or the Pi camera.

Examples
  python run.py --source clip.mp4 --tracks runs/clip.parquet                  # desktop, log only
  python run.py --source clip.mp4 --tiles 2x2 --video runs/clip_tiled.mp4    # small-fish tiling
  python run.py --source picam --model models/fish_hailo_model --tracks /data/tracks.parquet   # Pi + AI HAT+
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from fishfinder.config import load_config  # noqa: E402
from fishfinder.detector import CachedDetector, Detector  # noqa: E402
from fishfinder.pipeline import Pipeline  # noqa: E402
from fishfinder.sinks import Annotator, DisplaySink, MOTWriter, TrackLogger, VideoSink  # noqa: E402
from fishfinder.sources import LatestFrameReader, open_source  # noqa: E402
from fishfinder.species import TrackSpeciesVoter  # noqa: E402
from fishfinder.tracker import Tracker  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(Path(__file__).parent / "configs/shark_tank.yaml"))
    ap.add_argument("--source", required=True, help="video file, image folder, webcam index, or 'picam'")
    ap.add_argument("--model", help="override detector.model (.pt, .onnx, *_ncnn_model/, *_hailo_model/)")
    ap.add_argument("--imgsz", help="640 or HxW (e.g. 384x640 for a 16:9 rectangular export)")
    ap.add_argument("--conf", type=float)
    ap.add_argument("--preprocess", choices=["letterbox", "stretch"])
    ap.add_argument("--tiles", help="e.g. 2x2 (SAHI-style tiling); 'none' to disable")
    ap.add_argument("--tracker", help="tracker yaml (default from config)")
    ap.add_argument("--stride", type=int, default=1, help="process every Nth frame of a file")
    ap.add_argument("--max-frames", type=int)
    ap.add_argument("--realtime", action="store_true",
                    help="latest-frame mode: replay files at native speed and drop frames we can't keep up with")
    ap.add_argument("--tracks", help="track log output (.parquet or .csv)")
    ap.add_argument("--mot", help="MOTChallenge output (.txt) for eval/track_eval.py")
    ap.add_argument("--video", help="annotated video output (.mp4); avoid on the Pi (no HW H.264 encoder)")
    ap.add_argument("--show", action="store_true", help="live window")
    ap.add_argument("--summary", help="write the run summary JSON here")
    ap.add_argument("--det-cache", help="memoise detections per frame in this file (fast tracker/vote sweeps; "
                                        "detect timings are then meaningless)")
    a = ap.parse_args()

    cfg = load_config(a.config)
    det = Detector.from_config(cfg, model=a.model, imgsz=a.imgsz, conf=a.conf, preprocess=a.preprocess,
                               tiles=a.tiles)
    if a.det_cache:
        det = CachedDetector(det, a.det_cache)
    src = open_source(a.source, stride=a.stride, max_frames=a.max_frames)
    fps = src.fps / (a.stride if not src.live else 1)
    frames = LatestFrameReader(src, pace=not src.live) if (a.realtime or src.live) else src

    tracker = Tracker.from_config(cfg, fps=fps, config_path=a.tracker)
    names = [det.names[i] for i in sorted(det.names)]
    voter = TrackSpeciesVoter.from_config(cfg, names, fps=fps)

    sinks, hud = [], []
    if a.tracks:
        sinks.append(TrackLogger(a.tracks))
    if a.mot:
        sinks.append(MOTWriter(a.mot))
    if a.video:
        sinks.append(VideoSink(a.video, Annotator(cfg), fps))
        hud.append(sinks[-1])
    if a.show:
        sinks.append(DisplaySink(Annotator(cfg)))
        hud.append(sinks[-1])

    unknown = [n for n in names if n not in cfg.species]
    if unknown:
        print(f"note: model classes without config metadata (shown by raw name): {unknown}")
    print(f"model={det.model.ckpt_path or a.model} task={det.task} imgsz={det.imgsz} preprocess={det.preprocess} "
          f"tiles={det.tiles} passes/frame={det.passes_per_frame} tracker={tracker.type} "
          f"(buffer {tracker.args.track_buffer} frames @ {fps:.1f} FPS)")
    w, h = src.size
    if not (a.det_cache and Path(a.det_cache).exists()):
        det.warmup(shape=(h, w, 3))  # first calls include model fusing / graph setup; keep them out of the timings
    try:
        stats = Pipeline(det, tracker, voter, sinks, hud).run(frames)
    finally:
        frames.close() if hasattr(frames, "close") else src.close()
    summary = stats.summary() | {"source": a.source, "source_fps": src.fps, "stride": a.stride,
                                 "passes_per_frame": det.passes_per_frame, "tracker": tracker.type,
                                 "tracker_config": a.tracker or cfg.tracker.get("config")}
    if a.det_cache:
        summary["det_cache"] = {"hits": det.hits, "misses": det.misses}
    print(json.dumps(summary, indent=2))
    if a.summary:
        Path(a.summary).parent.mkdir(parents=True, exist_ok=True)
        Path(a.summary).write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

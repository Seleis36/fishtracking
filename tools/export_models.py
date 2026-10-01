#!/usr/bin/env python3
"""Export a trained model for the Pi 5.

  ncnn   Pi 5 CPU (fastest CPU backend: ~67 ms for YOLO26n @640, inference only, per Ultralytics)
  onnx   generic / onnxruntime
  hailo  Pi 5 + AI HAT+ (Hailo-8 / 8L) or AI HAT+ 2 (Hailo-10H). INT8, fixed input size.

Hailo notes
  * Compilation runs on x86_64 Linux only and needs the Hailo Dataflow Compiler (DFC 3.x for
    hailo8/hailo8l, DFC 5.x for hailo10h) — typically inside Hailo's Ubuntu Docker image, with
    this repo mounted. The Pi only needs HailoRT to *run* the resulting *_hailo_model/ folder
    (run.py --model path/to/best_hailo_model).
  * Supported by Ultralytics' exporter: detect (YOLOv8/11/26), segment/OBB/pose (YOLOv8/11 only).
  * INT8 calibration quality depends on the images: use ≥1024 frames from *this tank*.
    --calib-videos extracts evenly spaced frames from unlabelled tank video into a calibration
    set (labels are not needed). Keep the test session's videos out of it.
  * A HEF compiled for hailo8l runs on a Hailo-8, not the other way around.

  python tools/export_models.py --model runs/train/.../best.pt --format ncnn
  python tools/export_models.py --model best.pt --format hailo --arch hailo8 --imgsz 640 \
      --calib-videos data/videos/shark_part0.mp4 data/videos/shark_test2.mp4 --calib-frames 1024
"""

import argparse
import shutil
import sys
from pathlib import Path

import cv2
import yaml

ROOT = Path(__file__).resolve().parents[1]


def build_calibration_set(videos: list[str], n: int, out: Path, names: dict) -> Path:
    """Evenly spaced frames from each video → out/images + a data.yaml whose 'val' is that folder."""
    img_dir = out / "images"
    if out.exists():
        shutil.rmtree(out)
    img_dir.mkdir(parents=True)
    per_video = max(1, n // len(videos))
    k = 0
    for v in videos:
        cap = cv2.VideoCapture(v)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        step = max(1, total // per_video)
        for i in range(0, total, step):
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ok, img = cap.read()
            if not ok:
                break
            cv2.imwrite(str(img_dir / f"{Path(v).stem}_{i:06d}.jpg"), img)
            k += 1
        cap.release()
    data = out / "data.yaml"
    data.write_text(yaml.safe_dump({"path": str(out.resolve()), "train": "images", "val": "images",
                                    "names": names}, sort_keys=False, allow_unicode=True))
    print(f"calibration set: {k} frames from {len(videos)} videos → {out}")
    return data


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help=".pt weights")
    ap.add_argument("--format", required=True, choices=["ncnn", "onnx", "hailo"])
    ap.add_argument("--imgsz", type=int, nargs="+", default=[640], help="one value (square) or H W, e.g. 640 1152")
    ap.add_argument("--arch", default="hailo8", choices=["hailo8", "hailo8l", "hailo10h"])
    ap.add_argument("--calib-data", default=str(ROOT / "datasets/shark_tank_v1/data.yaml"),
                    help="dataset yaml; its 'val' images are used for INT8 calibration")
    ap.add_argument("--calib-videos", nargs="*", help="build a calibration set from these videos instead")
    ap.add_argument("--calib-frames", type=int, default=1024)
    a = ap.parse_args()

    from ultralytics import YOLO

    model = YOLO(a.model)
    imgsz = a.imgsz[0] if len(a.imgsz) == 1 else a.imgsz
    if a.format == "hailo":
        try:
            import hailo_sdk_client  # noqa: F401
        except ImportError:
            sys.exit("Hailo export needs the Hailo Dataflow Compiler (hailo_sdk_client) on x86_64 Linux.\n"
                     "Run this command inside Hailo's AI Software Suite Docker image (DFC 3.x for hailo8/8l,\n"
                     "5.x for hailo10h), then copy the *_hailo_model/ folder to the Pi (needs HailoRT).\n"
                     "See https://docs.ultralytics.com/integrations/hailo")
        data = a.calib_data
        if a.calib_videos:
            data = str(build_calibration_set(a.calib_videos, a.calib_frames, ROOT / "datasets/calib",
                                             dict(model.names)))
        out = model.export(format="hailo", name=a.arch, imgsz=imgsz, data=data)
    else:
        out = model.export(format=a.format, imgsz=imgsz)
    print(f"\nexported: {out}\nrun it with: python run.py --model {out} --source <video|picam>")


if __name__ == "__main__":
    main()

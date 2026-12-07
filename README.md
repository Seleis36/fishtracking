# FishFinder edge

Fish detection, tracking and species identification for the aquarium shark tank, built to run on a
**Raspberry Pi 5 + AI HAT+ (Hailo-8)**, with a CPU/NCNN fallback. This is sprint 1 of the upgrade
roadmap in [`docs/ROADMAP.md`](docs/ROADMAP.md): read that first for the why.

## Layout

```
configs/shark_tank.yaml        classes → alias / colour / taxonomic group, detector + tracker + vote settings
configs/trackers/*.yaml        ByteTrack, OC-SORT, BoT-SORT (GMC off), and *_buffered = buffered IoU for small fish
fishfinder/                    the pipeline
  detector.py                  one Detector for .pt / .onnx / *_ncnn_model / *_hailo_model / RF-DETR .pt + sidecar .yaml; tiling
  tracker.py                   standalone adapter over Ultralytics' trackers (works with tiled/merged detections)
  species.py                   per-track Bayesian species vote, pending state, hysteresis, group fallback
  sources.py                   video/webcam, image folder, Pi camera (lores + main dual stream), latest-frame reader
  sinks.py                     Parquet/CSV track log, MOTChallenge writer, optional video / window
  pipeline.py                  detect → track → vote → sinks, per-stage timing
run.py                         CLI
tools/build_dataset.py         leak-free split (by session/video), un-stretch, split report
tools/export_models.py         NCNN / ONNX / Hailo (with tank-frame INT8 calibration)
tools/render_tracks.py         draw overlays afterwards from a track log (the Pi logs data, not video)
train/train.py                 Colab/GPU recipes (yolo11n/s-seg, yolo11n-obb, yolo26n-det, yolo26n-seg)
eval/coco_eval.py              AP / AP_small / per-class AP of the deployment detector
eval/track_stats.py            ground-truth-free tracking proxies (ID churn, species flips, MaxN)
eval/track_eval.py             IDF1 / MOTA / ID switches against a CVAT ground-truth clip
eval/bench_latency.py          end-to-end latency per backend × imgsz × tiling
eval/sweep_trackers.py         tracker comparison on one clip (detector runs once, cached; others replay)
tests/test_core.py             unit tests: voter, tiling/merge, session grouping (pytest)
models/                        projex_yolo11_obb_v13.pt (the prior Projex best-obb.pt)
data/videos/                   symlinks to the shark-tank clips from PFA_Fish2DTrack (shark_part*, shark_test*)
```

## Setup (desktop, x86_64)

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python torch torchvision --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv/bin/python -r requirements.txt
```

## Workflow

```bash
# 1. leak-free dataset from the Roboflow InstantSeg export (writes datasets/shark_tank_v1/split_report.md)
.venv/bin/python tools/build_dataset.py --unstretch

# 2. train (Colab / GPU). Evaluates on the held-out test session automatically.
python train/train.py --recipe yolo11n-seg --device 0                  # 640 baseline
python train/train.py --recipe yolo11s-seg --device 0 --imgsz 1152     # AI HAT+ target: keeps all pixel rows

# 3. evaluate any model / backend / tiling the way it will be deployed
.venv/bin/python eval/coco_eval.py --model runs/train/yolo11n-seg-640/weights/best.pt --split test
.venv/bin/python eval/coco_eval.py --model ... --split test --tiles 2x2

# 4. run on a clip, log tracks, compare trackers (shark_part0/1 are static-camera clips, like the Pi)
.venv/bin/python run.py --source data/videos/shark_part0.mp4 --tracks runs/track/part0.parquet
.venv/bin/python eval/sweep_trackers.py --source data/videos/shark_part0.mp4 --stride 2   # all tracker configs
.venv/bin/python tools/render_tracks.py --video data/videos/shark_part0.mp4 --tracks runs/track/part0.parquet \
    --out runs/render/part0.mp4                                                          # visual check

# 5. export for the Pi
.venv/bin/python tools/export_models.py --model best.pt --format ncnn                          # Pi CPU
python tools/export_models.py --model best.pt --format hailo --arch hailo8 \
    --calib-videos data/videos/shark_part0.mp4 data/videos/shark_test2.mp4                      # in Hailo DFC Docker

# 6. latency, same command on the desktop and on the Pi
.venv/bin/python eval/bench_latency.py --models best.pt best_ncnn_model --tiles none 2x2
```

**RF-DETR (Roboflow-trained).** Put the checkpoint at `weights/rfdetr/<name>.pt` next to a `<name>.yaml` sidecar
(`arch`, `num_classes`, `resolution`, `names`; see `weights/rfdetr/rfdetr_seg_small_v1.yaml`) and pass it as `--model`.
Download the weights with the Roboflow MCP / API (`models_weights_download_url`). Results vs the YOLO models:
[`docs/RFDETR_COMPARISON.md`](docs/RFDETR_COMPARISON.md).

**`preprocess` must match the training images.** Models trained on `--unstretch` datasets, or on
Roboflow "Fit within" exports like v13 / `best-obb.pt`, use `letterbox`. Models trained on raw Roboflow
"Stretch" exports use `stretch`. Set it in `configs/shark_tank.yaml` or pass `--preprocess`.

## On the Raspberry Pi 5

```bash
sudo apt install -y python3-picamera2 hailo-all          # hailo-all: HailoRT for the AI HAT+ (Hailo-8/8L)
python3 -m venv --system-site-packages .venv && .venv/bin/pip install -r requirements-pi.txt
.venv/bin/python run.py --source picam --model models/best_hailo_model --tracks /mnt/ssd/tracks.parquet
```

`--source picam` configures two ISP streams. `lores` is sized for the detector; `main` is kept for
high-res species crops (ROADMAP S4). Fixed white balance and exposure can be passed via
`PiCameraSource(controls=...)`. Live sources use latest-frame mode, so frames are dropped rather than
lagging. Avoid `--video` on the Pi (it has no H.264 hardware encoder); log tracks and render later.

**Not yet verified on hardware:** the Pi camera source and Hailo inference are written against the
picamera2 / Ultralytics Hailo APIs but have not run on a Pi or an AI HAT+ yet (sprint 2).

# FishFinder edge — upgrade roadmap (shark tank → Raspberry Pi 5)

*September 2026 · follows the Projex (Sep–Dec 2025) and PFA v2 (Apr 2026) projects · target: the 13-class shark tank*

## TL;DR

1. **The reported accuracy is inflated by data leakage.** Frames of the same videos were in train and val/test. On a held-out recording session, the prior Projex model scores **AP50 0.28 / AP 0.13** (reported: mAP50 0.69 / mAP 0.50). Sprint 1 rebuilds the split and measures honestly.
2. **Small fish are the main accuracy problem.** 60–75% of labelled fish are smaller than 32 px after resizing to 640. Every accuracy upgrade below is about giving the model more pixels per fish: native resolution, tiling, and crops from the full-resolution stream.
3. **Buy a Raspberry Pi 5 + AI HAT+ 26 TOPS (Hailo-8).** The CPU alone can barely run a nano model at 640. The Hailo-8 runs nano and small models an order of magnitude faster, which frees the compute for higher resolution, tiling and a second-stage species classifier.
4. **Separate "where is a fish" from "which species".** Use a detector at low resolution, then a species classifier on high-res crops, run per *track* rather than per frame. Allow an honest "unknown fish" / "grey shark sp." output instead of guessing.
5. **Build a data flywheel.** Use SAM 3 to label *tracks* instead of frames, a teacher model to pseudo-label the hours of unlabelled video, and on-device active learning. This is how the dataset grows from 191 frames to thousands.

---

## 1. Where the project stands (audit, Sep 2026)

| Finding | Evidence | Consequence |
|---|---|---|
| Train/val/test share videos | v13: 9 of 14 val videos also in train; InstantSeg: 10 of 13 | Reported mAP measures memorisation. Held-out: **AP50 0.28, AP 0.13** for `best-obb.pt` |
| Small objects dominate | Median box ≈ 26×26 px at 640. Projex logs: AP_small **0.011** vs AP_large 0.415 | Resolution is the #1 accuracy lever |
| Stretch vs letterbox mismatch | InstantSeg is *stretched* 16:9→640×640. `fishfinder.py` letterboxes at `imgsz=416`. Projex `detect.py` stretched frames for a model trained on aspect-preserved v13 | Train and inference see differently shaped (and smaller) fish |
| v13 ⊂ InstantSeg | All 154 v13 source frames are in InstantSeg's 191. v13 only adds offline aug (90° rotations, vertical flips, 30% crops) | InstantSeg is the canonical base. The offline aug teaches poses a fixed camera never sees |
| Class imbalance | Lippu rondeau is 46% of instances. Merou 19, Requin Corail 11 train instances | Rare species can't be learned or evaluated yet |
| Test session is box-labelled | IMG_7102 (36 of 39 test frames) has rectangle "polygons" and misses some visible fish | Box metrics valid but pessimistic. Mask metrics invalid on test |
| No background images | 0 empty frames | False positives on reflections and rocks go unpunished in training |
| Track fragmentation | Static 76 s clip: 178 IDs for ~6 fish on screen (ByteTrack); 42% of tracks last under 1 s | Small fish are detected intermittently and move more than their own width per frame. Fixed partly by buffered IoU + OC-SORT (§6.3), mostly by a better detector |
| Most test clips are handheld | Measured camera motion: `test0`, `test1`, `test2` pan; only `part0` and `part1` are static | Evaluate tracking for the fixed Pi camera on static clips only |
| Code | Species aliases/colours hardcoded for the *other* tank. Graveyard in wall-clock seconds. "Avg Accuracy" is mean confidence. Duplicated functions and globals in `detect_enhanced.py` | Replaced by the `fishfinder/` package (sprint 1) |

## 2. Hardware

**Recommended kit:**
- Raspberry Pi 5 (8 GB)
- **AI HAT+ 26 TOPS (Hailo-8)**, ~110 USD
- Active Cooler
- 27 W USB-C PSU
- **Camera Module 3** (or the HQ Camera with a fixed 6–8 mm lens if the mount distance needs a specific field of view)
- USB3 SSD for logs: the HAT uses the Pi 5's only PCIe lane, so there is no NVMe
- A black hood / rubber cowl pressed against the glass, plus a circular polariser: kills reflections of visitors and lights

| Option | Vision speed | Fit for this project |
|---|---|---|
| Pi 5 CPU only (NCNN) | YOLO26n @640 ≈ 67 ms *inference only* (Ultralytics' Pi 5 benchmark). Prior team measured ~6–10 FPS end to end | Prototyping only. No budget for resolution or a second model |
| **AI HAT+ 26 TOPS (Hailo-8)** | Hailo's own Pi 5 figures: hundreds of FPS for YOLOv8n/s at 640 (community end-to-end numbers are lower) | **Recommended.** Spare compute buys resolution and tiling |
| AI HAT+ 13 TOPS (Hailo-8L) | About half of Hailo-8 | OK for a single nano/small model, tight for tiling plus a classifier |
| AI HAT+ 2 (Hailo-10H, 8 GB) | *Same* vision speed as Hailo-8 (Raspberry Pi, CNX review) | Only worth it for on-device vision-language models (S6). Uses DFC 5.x, a separate toolchain |
| AI Camera (IMX500) | On-sensor nano models only (YOLOv8n/YOLO11n) | Poor for small fish. Possible cheap second camera or motion trigger |

**Toolchain facts that shape model choice:**
- Ultralytics exports `format="hailo"` on **x86_64 Linux** with the Hailo Dataflow Compiler (run it in Hailo's Docker image on the laptop). The Pi only needs HailoRT, and `run.py --model x_hailo_model/` loads it.
- On Hailo, **YOLO26 supports detection and classification only**. Instance segmentation, OBB and pose need **YOLO11/YOLOv8**.
- INT8 retention (mAP50): YOLOv8n ~100%, YOLO11n ~96%, YOLO26n ~93%.
- Calibrate with **≥1,024 frames from this tank** (`tools/export_models.py --calib-videos`), not COCO.
- A HEF is compiled for one fixed input size and one chip (a hailo8l HEF runs on Hailo-8, not the reverse).
- The Pi 5 has **no hardware H.264 encoder**. Continuously burning overlays into 1080p video wastes CPU. Log tracks as data and render on demand.

## 3. Target architecture

```
 Camera Module 3 ──ISP──┬─ lores 1280×720 ──► Hailo-8: YOLO11s-seg / YOLO11-OBB (global + tiles)
   (fixed AWB/exp)      │                         │
                        │                         ▼
                        │                    tracker (ByteTrack / OC-SORT, GMC off)
                        │                         │ per-track: best crops every ~1 s
                        └─ main 2304×1296 ──► crop ──► Hailo-8: species classifier + embedding
                                                  │
                                    Bayesian per-track vote · open-set "unknown" · group fallback
                                                  │
                      Parquet/SQLite track log ── analytics (MaxN, heatmaps, activity) ── dashboard
                                                  └─ uncertain crops → active-learning queue (nightly upload)
```

## 4. Roadmap

Effort: S = days, M = 1–2 weeks, L = a month or more. **KPIs:**
- detection: AP, **AP_small** and per-class AP on the leak-free test split (`eval/coco_eval.py`);
- tracking: ID switches per minute and IDF1 once a ground-truth clip exists (`eval/track_eval.py`), with proxies until then (`eval/track_stats.py`);
- system: end-to-end FPS and p95 latency on the Pi (`eval/bench_latency.py`, `run.py --summary`).

### S1 — Foundations *(this sprint, done — see §6)*
- Leak-free dataset (`tools/build_dataset.py`). Frames are grouped by recording session and video. Test is a whole session never seen in training. Images are un-stretched to their true 16:9. It writes a split report.
- An evaluation harness that scores the deployment detector (any backend, tiling, preprocess): COCO AP by size and class, tracking proxies, MOT metrics, latency.
- A modular pipeline (`fishfinder/`):
  - one detector class for .pt, ONNX, NCNN and Hailo;
  - a standalone tracker adapter (ByteTrack / OC-SORT / BoT-SORT);
  - a Bayesian species voter with taxonomic fallback;
  - a Parquet track log and a MOT writer;
  - a picamera2 dual-stream source;
  - latest-frame (drop-don't-lag) capture.
- Training recipes that respect the fixed camera, plus NCNN and Hailo export.

### S2 — Hailo bring-up and the small-fish attack *(M, when the hardware arrives)*

**Hailo bring-up:**
- Set up the DFC Docker image on the laptop.
- Compile YOLO11n-seg, YOLO11s-seg, YOLO11n-OBB and YOLO26n-det at 640 and at 1152×640 (rectangular input is fine for Hailo).
- Measure INT8 retention with `coco_eval.py` and end-to-end FPS on the Pi.

**Native resolution:** train at `--imgsz 960/1152` so the un-stretched 16:9 frames keep all their rows.

**Export with a rectangular input** matching the camera aspect, e.g. `--imgsz 384 640` for 16:9. Exports default to a square input, which spends ~40% of every inference on letterbox padding. S1 measured the same accuracy (AP 0.130 = PyTorch) at 1.67× the speed on NCNN, and the saving carries over to the Hailo.

**Tiling (built in S1: `--tiles 2x2`):**
- Scale-aware fusion: large fish come from the global pass, small fish from the tiles.
- S1 finding: on today's 640-px exports tiling only raises small-fish *recall* (AR_small 0.136 → 0.152). There is no extra detail to find in upscaled pixels. It pays off on native 1080p/4K frames with a model trained with zoom augmentation.

**Temporal tiling (creative, cheap):**
- Run the global view every frame plus **one** tile per frame, round-robin.
- Each region is refreshed at 30/4 = 7.5 Hz, and the tracker bridges the gaps.
- Cost: 2 passes per frame instead of 5.
- The tank's fish mostly cruise slowly and the nurse sharks rest, so 7.5 Hz per region is plenty.

**Motion-guided tile priority:**
- The camera is static, so a cheap background subtractor on the lores stream ranks tiles by activity.
- Periodic full sweeps catch resting fish.

**P2 head** (stride-4 detection layer) as an experiment for tiny fish. Check that it still compiles for Hailo.

### S3 — Data flywheel *(M–L)*

**Re-export from Roboflow at native resolution**, with no resize, no stretch and no offline augmentation. Augment online in training instead. This unlocks S2's resolution gains.

**"Label tracks, not frames":**
- Run SAM 3 (Meta, Nov 2025, built into Ultralytics ≥ 8.3.237) with text prompts "shark", "fish" and "ray" on the existing videos. It segments and *tracks* every instance.
- A person then assigns the species **once per track**: minutes of video yield hundreds of labelled frames.
- Box-prompted SAM also converts IMG_7102's rectangle labels into real outlines.

**Teacher → student:**
- Train a large teacher (YOLO11x-seg, or RF-DETR on the GPU) on labels plus SAM 3 tracks.
- The teacher pseudo-labels every frame of the unlabelled footage.
- Distil into the nano/small model that fits the Hailo.

**Rare species:**
- Film targeted sessions for Merou, Requin Corail and Papillon nez noir.
- Use **copy-paste augmentation** from the polygon masks (already on in the recipes).

**Negatives:** add ~10% empty and reflection-only frames. The current dataset has none.

**Stable colour at the source:** fix white balance and exposure in the camera ISP (`PiCameraSource(controls=...)`). Aquarium lighting drifts, and species ID leans on colour.

**Gravity-aware augmentation:** no vertical flips or 90° rotations, only mild rotation and strong scale jitter (done in S1 recipes).

### S4 — Separate "where" from "who" *(M)*

**Coarse detector:** shark / ray / bony fish, or a single "fish" class. It is easier to learn, more data-efficient, and robust to new species.

**Species classifier on high-res crops** from the Pi camera's *main* stream:
- A 26-px fish in the 640 input is ~80 px in a 2304-px frame.
- Crops are classified **per track, a few times** (sharpest, largest, side-on), not every frame, so the cost is negligible.
- Runs on the Hailo; YOLO11/26-cls are both supported.

**Bayesian fusion per track:** already in `fishfinder/species.py`, with a pending state, hysteresis and a taxonomic fallback ("Requin sp. (gris)").

**Open-set "unknown fish":**
- Classify with an embedding head plus species prototypes (e.g. a DINOv2/BioCLIP-style embedding distilled into a small CNN).
- A crop far from every prototype is labelled *unknown* instead of misnamed.
- Adding a species means dropping ~20 crops into a gallery folder: no retraining.

**Tracker ablation** (Ultralytics 8.4 now ships all of these; S1 started it, see §6):
- ByteTrack vs **OC-SORT** (robust to the sudden turns fish make) vs BoT-SORT with **GMC off**. GMC defaults to optical flow, which is useless and costly for a fixed camera.
- S1 added **buffered IoU** (C-BIoU): boxes are enlarged for matching only, because a small fish moves more than its own width between frames. OC-SORT + buffered IoU cut unique IDs by about 19% on both clips and is now the default.
- Next steps:
  - appearance ReID for the sharks (distinct enough to re-identify after occlusion);
  - running at full frame rate instead of stride 2, which the Hailo makes affordable;
  - a 60 s CVAT ground-truth clip to replace the proxies with IDF1 (`eval/track_eval.py` explains how).

**Occluder map:** learn where tracks die and reappear (the rock pillar, the wreck) and allow longer buffers and re-association there.

**Offline tracklet stitching** at night, for analytics.

### S5 — Analytics, product and privacy *(M)*

**MaxN per species per time window:** the standard fish-ecology abundance count. It is robust to re-counting the same fish after it leaves the view (`track_stats.py` already prints MaxN).

**Behaviour metrics:**
- occupancy heatmaps per species;
- activity budgets (swimming vs resting from speed);
- daily rhythm and response to feeding times.

**Welfare alerts** against *per-species* baselines. A resting nurse shark is normal; a normally active species stationary for 30 min is not.

**Dashboard** (FastAPI + WebSocket on the Pi): live counts, heatmaps, low-fps preview, CSV export.

**On-device active learning:** the Pi queues crops where the track posterior stays uncertain, the detector and classifier disagree, or a track never commits. They upload nightly to Roboflow, get labelled, retrained and redeployed.

**GDPR:**
- Visitors are reflected in the glass of a Paris aquarium.
- Process on the device, store tracks and fish crops only, and keep no raw video by default.
- Mask the reflection zone, and record event-triggered clips only.

**Operations:** systemd service with watchdog, thermal logging, log rotation, NTP time.

### S6 — Research stretch *(L)*

**Stereo 3D and fish length** (the original multi-view goal):
- The Pi 5 has **two camera ports**, and the Global Shutter camera has an **external trigger**. That solves the synchronisation blocker documented in PFA v2.
- Calibrate *through the glass* with a checkerboard in the water.
- Outputs: 3D trajectories and body length, i.e. growth monitoring for the vets.

**Keypoints for free:**
- Derive snout and tail-fork points from the polygon masks automatically (principal axis endpoints).
- Train YOLO11-pose (Hailo-compatible) on them.
- Outputs: heading, body bend and **tail-beat frequency**, an activity and welfare signal.

**Individual shark photo-ID:**
- Zebra shark spot patterns and dorsal-fin notch profiles are individually unique; wild-shark photo-ID studies use exactly these.
- Gives per-individual activity logs for the keepers.

**Visitor "who's who" kiosk** next to the tank. Optionally, on AI HAT+ 2, a small on-device vision-language model answers "what is that shark doing?"

## 5. Open questions and risks
- **Requin zèbre vs Requin léopard.** *Stegostoma* is called "zebra shark" (striped juvenile) but spotted adults are often called "leopard shark". The Projex class list had both. Confirm with the aquarium whether this is one species; if so, merge the classes.
- **The test session is small** (39 frames, dominated by Lippu rondeau). Per-class AP for rare species is noise until S3 adds sessions. Quote AP / AP50 / AP_small, not rare-class AP.
- **YOLO26 on Hailo** is detection only. If segmentation or OBB is required on the Hailo, use YOLO11.
- **Absolute sizes** (fish length) are impossible from a single camera without a depth reference. That needs stereo (S6).

## 6. Sprint 1 results

All numbers were produced by the tools in this repo; the JSON files are under `runs/`.

### 6.1 Leak-free dataset (`datasets/shark_tank_v1/split_report.md`)

| split | images | fish | small (<32 px) | source |
|---|---|---|---|---|
| train | 129 | 1788 | 60% | 7 videos (4 sessions) + 17 web stills |
| val | 23 | 193 | 50% | 2 videos; shares 2 sessions with train (used only for early stopping) |
| **test** | 39 | 301 | 75% | the **IMG_7100/7102 session**, never in train or val |

- Images were un-stretched to 1138×640 (true 16:9).
- 90% of test labels are rectangles, and some visible fish are unlabelled. Test AP is therefore *pessimistic*, and mask metrics are not valid on test.

### 6.2 Honest detection baseline (test split, box AP, `eval/coco_eval.py`)

| model / setting | AP | AP50 | AP_small | AP_medium | AP_large | AR_small |
|---|---|---|---|---|---|---|
| Projex `best-obb.pt` (reported: mAP50 0.69, mAP 0.50 on the leaky split) | **0.130** | **0.283** | 0.074 | 0.158 | 0.222 | 0.136 |
| same, NCNN export (square 640) | 0.131 | 0.288 | 0.075 | 0.151 | 0.229 | 0.143 |
| same, NCNN export **384×640 rectangular** | 0.130 | 0.283 | 0.074 | 0.158 | 0.222 | 0.136 |
| same, imgsz 1024 | 0.110 | 0.262 | 0.070 | 0.172 | 0.145 | 0.159 |
| same, 2×2 tiles + global pass (scale-aware fusion) | 0.112 | 0.249 | 0.079 | 0.153 | 0.167 | 0.152 |
| **new**: YOLO11n-seg, leak-free train split, 60 epochs on CPU, 640 (≈640×360 effective) | 0.118 | 0.172 | 0.057 | **0.260** | 0.198 | **0.167** |

**Readings:**
- The leak-free test cuts the old model's score by more than half.
- The quick CPU-trained YOLO11n-seg is *not* the real new baseline: it is under-trained and sees only 640×360 pixels.
  - It already matches the old model's AP (0.118 vs 0.130) with higher recall (AR100 0.36 vs 0.21) and much better medium-sized fish.
  - It is weaker at IoU 0.5 and on the rare sharks (zebra and grey reef sharks have 2–4 test instances, so these are single-fish swings).
  - The old model also saw 3 frames of the test session during training.
  - The real baseline is `train/train.py --recipe yolo11n-seg --device 0` (and `--imgsz 1152`) on a GPU.
- Exports match PyTorch, so the harness can compare backends.
- Tiling and a larger input raise small-fish *recall* but not precision. The test images are 640 px tall with no hidden detail to find, and the model was never trained on zoomed views. Tiling becomes worth re-testing once native-resolution frames exist (S3) and a model is trained at 960–1152.

### 6.3 Tracking (proxies, `eval/sweep_trackers.py`, stride 2)

The trackers ran on the same cached detections (old OBB model).
- `part0` is a *static* 76 s clip, like the Pi's fixed camera, with about 6 fish on screen.
- `test2` is a *handheld* 56 s clip with about 15 fish on screen. Camera motion was measured: `test0`, `test1` and `test2` are handheld, `part0` and `part1` are static.

| tracker | part0 IDs | part0 ID churn | part0 short tracks | test2 IDs | test2 ID churn |
|---|---|---|---|---|---|
| ByteTrack (tuned) | 178 | 22.6 | 42% | 319 | 22.3 |
| BoT-SORT, GMC off | 169 | 21.3 | 39% | 321 | 22.3 |
| OC-SORT | 161 | 20.2 | 39% | 294 | 20.3 |
| ByteTrack + buffered IoU | 153 | 18.9 | 38% | 274 | 18.4 |
| **OC-SORT + buffered IoU** (new default) | **144** | **17.6** | **35%** | **264** | **17.6** |

**Readings:**
- Buffered IoU plus OC-SORT removes about 20% of spurious IDs on both clips.
- Species labels are already stable: 2–7% of tracks ever flip, and 3% of frames flicker in raw class. The remaining ~150 IDs for ~6 fish come from **intermittent detection** of small fish (see the missed shark in `runs/render/part0_live.mp4`). The next gains come from the detector (S2/S3) and from full frame rate, not from the tracker.

### 6.4 Latency (`eval/bench_latency.py`, 1280×720 frames)

Laptop numbers (i5-13420H, idle). They show *relative* costs; absolute Pi numbers come from the same command on the Pi in S2.

| model | backend | input | tiles | p50 ms | FPS |
|---|---|---|---|---|---|
| Projex OBB (YOLO11n) | PyTorch | 640 (rect letterbox) | – | 26.8 | 37 |
| Projex OBB | NCNN | 640×640 square | – | 62.7 | 16 |
| Projex OBB | NCNN | **384×640 rect** | – | **35.1** | 27 |
| Projex OBB | NCNN | 384×640 | 2×2 + global | 190.0 | 5 |
| YOLO11n-seg (CPU60) | NCNN | 384×640 | – | 55.0 | 18 |
| YOLO11n-seg (CPU60) | NCNN | 384×640 | 2×2 + global | 258.8 | 4 |

**Readings:**
- A rectangular export is **1.8× faster** than the default square one, at identical accuracy.
- Segmentation costs ~1.6× OBB, mostly host-side mask decoding (this also applies with Hailo, since the mask assembly runs on the Pi CPU).
- Full 2×2 tiling costs 5–7×. That is affordable on the Hailo, not on the Pi CPU, which is why temporal tiling (1 tile per frame) is in S2.
- NCNN is slower than PyTorch on x86 because it is tuned for ARM. Ultralytics measures NCNN as the fastest Pi 5 CPU backend.

### 6.5 What was not verified
- **Pi camera source and Hailo inference:** written against the picamera2 and Ultralytics Hailo APIs, but not yet run on hardware.
- **Hailo export:** needs the DFC on x86, which is not installed here. `tools/export_models.py` stops with instructions.
- **Real training:** only a CPU smoke/baseline run. GPU training at 640 and 1152 is the first S2 task.
- **Tracking with ground truth:** only proxies so far. IDF1 needs a CVAT-annotated clip; `eval/track_eval.py` is tested on synthetic self-comparison only.

## Sources
- Ultralytics Hailo export — https://docs.ultralytics.com/integrations/hailo
- Ultralytics Raspberry Pi 5 benchmarks — https://docs.ultralytics.com/guides/raspberry-pi
- Raspberry Pi AI HAT+ 2 announcement — https://www.raspberrypi.com/news/introducing-the-raspberry-pi-ai-hat-plus-2-generative-ai-on-raspberry-pi-5/
- CNX Software AI HAT+ 2 review — https://www.cnx-software.com/2026/01/20/raspberry-pi-ai-hat-2-review-a-40-tops-ai-accelerator-tested-with-computer-vision-llm-and-vlm-workloads/
- Hailo community, Pi 5 + Hailo-8 FPS — https://community.hailo.ai/t/official-fps-benchmark-on-hailo-8-using-raspberry-pi-5/18873
- YOLO26n on Hailo-8L case study — https://danieldubinsky.github.io/personal-site/case-studies/yolo26n-hailo-L8/
- Ultralytics IMX500 export — https://docs.ultralytics.com/integrations/sony-imx500
- SAM 3 in Ultralytics — https://docs.ultralytics.com/models/sam-3

# Distilling a local RF-DETR-Seg teacher into YOLO11n-seg — 2026-11-19

> **Correction 2026-11-27.** The Roboflow project contains offline-augmented copies of many frames (rotated with
> black wedges, salt-and-pepper noise, brightness/hue shifts). `--dedupe` broke label-count ties by file size, and
> noise inflates JPEG size, so v3 kept an augmented copy for 33 frames that also exist clean (6 of the 56 test
> frames, 25 train, 2 val). Fixed in tools/build_dataset.py (prefer the least-processed copy); `shark_tank_v4` =
> same frames and split, clean copies. Re-scored on the v4 test (`docs/eval_v4.md`), every model gains and the
> ranking is unchanged:
>
> | model | fish AP | fish AP50 | fish AP_small | species mAP |
> |---|---|---|---|---|
> | YOLO11n-seg real labels @640 | 0.320 | 0.533 | 0.190 | 0.220 |
> | YOLO11n-seg distilled s2 @640 | 0.416 | 0.656 | 0.257 | 0.301 |
> | YOLO11n-seg distilled 960-s2 @960×544 | 0.462 | 0.689 | 0.330 | 0.321 |
> | teacher RF-DETR-Seg M | 0.485 | 0.738 | 0.325 | 0.360 |
> | teacher + 2×2 tiles | 0.552 | 0.795 | 0.450 | 0.377 |
>
> The numbers below are the original v3 ones.

## Data and test set
- Source: Roboflow `quentin-dumont/underwater-fish-detection-segmentation` **v2** (786 images → 578 unique frames after
  dropping re-uploaded duplicates; all polygon labels; `UNKNOWN` merged into `Non identifiee`).
  Roboflow's own split is random by frame (27 of 36 videos straddle splits), so it is not used.
- `datasets/shark_tank_v3` (tools/build_dataset.py `--test-sessions IMG_8119 IMG_7100 IMG_6725 --dedupe`):
  **test = 3 whole recording sessions** (videos IMG_6725/6726, IMG_7100, IMG_8119/8120): 56 frames, 762 fish, 43% small.
  train 446 / val 76 frames (val = whole videos, used for early stopping only).
- Nothing from the test sessions is used anywhere: not by the teacher, not in pseudo-labels (clips IMG_67xx, IMG_71xx,
  IMG_81xx are excluded), not by the students.

## Pipeline (`train/pipeline_v3.sh`)
1. **Teacher**: RF-DETR-Seg Medium (COCO-pretrained) trained locally on v3 train/val
   (`train/train_rfdetr_rocm.sh`, RX 6700, fp16, batch 2×8, 69 min, early-stopped, best epoch 23).
2. **Pseudo-labels** (`tools/pseudo_label.py`) on 39 unlabelled tank clips (~43 min of video): the teacher runs at
   5 fps through the OC-SORT tracker; each track gets a confidence-weighted species vote and a track score, so a fish
   seen clearly for a second is labelled even where the teacher hesitated. Keyframes 1 s apart (near-duplicates
   skipped) also get a 2×2 tiled teacher pass for small fish. score ≥ 0.5 → label, 0.25–0.5 → painted over
   (neither fish nor background), < 0.25 → dropped. → 1749 images.
3. **Students** YOLO11n-seg (Hailo-compatible), AdamW lr 5.3e-4 (Ultralytics' auto value, pinned):
   `real` = v3 train only · `s1` = pseudo + real · `s2` = s1 fine-tuned on real (lr 2e-4) ·
   `960-s2` = s1 fine-tuned on real at imgsz 960.

## Detection, box AP on the held-out test sessions (`eval/compare_models.py`, `docs/eval_v3.md`)
fish = class-agnostic (what the tracker needs); species = class-aware, "Non identifiee" fish ignored.

| model | input | fish AP | fish AP50 | fish AR100 | fish AP_small | species mAP | species mAP50 | CPU p50 ms (i5-10600) |
|---|---|---|---|---|---|---|---|---|
| YOLO11n-seg real labels only | 640 | 0.293 | 0.494 | 0.474 | 0.171 | 0.189 | 0.291 | 38 |
| YOLO11n-seg s1 (pseudo + real) | 640 | 0.375 | 0.611 | 0.523 | 0.209 | 0.255 | 0.374 | same net as s2 |
| **YOLO11n-seg s2 (distilled)** | 640 | **0.385** | **0.614** | 0.525 | 0.228 | **0.262** | 0.380 | **40** |
| YOLO11n-seg s2 | 960×544 | 0.423 | 0.649 | 0.571 | 0.269 | 0.276 | 0.388 | 71 |
| **YOLO11n-seg 960-s2 (distilled, trained at 960)** | 960×544 | **0.430** | 0.645 | **0.587** | **0.294** | **0.286** | **0.407** | **70** |
| YOLO11n-seg s2 + 2×2 tiles | 640 ×5 | 0.439 | 0.692 | 0.583 | 0.285 | 0.261 | 0.385 | ~5× (not measured) |
| teacher RF-DETR-Seg M (local, clean) | 432 | 0.462 | 0.714 | 0.602 | 0.294 | 0.332 | 0.473 | 464 |
| teacher + 2×2 tiles | 432 ×5 | 0.529 | 0.768 | 0.678 | 0.419 | 0.347 | 0.476 | ~5× (not measured) |
| *Roboflow RF-DETR-Seg M v2 (saw the test frames)* | 432 | *0.510* | *0.805* | *0.602* | *0.302* | *0.490* | *0.713* | |

- Same network, same speed: distillation lifts fish AP **+31%** (0.293 → 0.385) and species mAP **+39%** (0.189 → 0.262).
  The student closes ~55% of the gap to the teacher at 1/12 of its CPU cost.
- 960×544 input (16:9 frame, no letterbox waste) adds another +12% fish AP / +29% AP_small for 1.8× the PyTorch CPU
  time (a fixed-shape 544×960 export is 1.27× the pixels of 640×640, so the Hailo/NCNN ratio should be closer to 1.3×).
- Roboflow's checkpoint looks better than the local teacher only because it trained on the test frames.

## Tracking proxies on held-out clips (run.py, OC-SORT buffered, stride 2; eval/track_stats.py; models at 640)
| clip | model | fish on screen | ID churn ↓ | median track life | short tracks <1 s ↓ | tracks with species flip |
|---|---|---|---|---|---|---|
| IMG_8117 (1080p) | real | 9.5 | 13.5 | 2.8 s | 28% | 9% |
| | **s2** | 11.8 | **10.9** | **3.5 s** | **20%** | **7%** |
| | teacher | 15.6 | 9.0 | 5.0 s | 13% | 11% |
| IMG_7101 (4K) | real | 5.1 | 29.7 | 1.4 s | 44% | 6% |
| | **s2** | 11.8 | **20.4** | **1.9 s** | **33%** | 7% |
| | teacher | 10.3 | 13.5 | 2.3 s | 33% | 8% |
| IMG_6727 (4K) | real | 8.2 | 18.3 | 2.1 s | 37% | 4% |
| | **s2** | 12.3 | **16.9** | 2.0 s | **36%** | 7% |
| | teacher | 7.0 | 16.2 | 2.1 s | 30% | 4% |

The distilled student sees 1.2–2.3× more fish than the baseline with less ID churn on all three clips. Species flips
stay in the 4–11% range (slightly up on IMG_6727). Full table + MaxN per species: `runs/track_v3/stats.txt`.

## Reproduce
```bash
.venv/bin/python tools/build_dataset.py --src ~/FishID_Data/rf_seg_v2 --out datasets/shark_tank_v3 \
    --remap "UNKNOWN=Non identifiee" --test-sessions IMG_8119 IMG_7100 IMG_6725 --ratios 0.85 0.15 0.15 --dedupe
train/train_rfdetr_rocm.sh --data datasets/shark_tank_v3 --out runs/rfdetr/seg_m_v3 --epochs 45 --patience 12
train/pipeline_v3.sh        # pseudo-labels, baseline, s1, s2, docs/eval_v3.md
eval/bench_v3.sh            # tracking proxies on the held-out clips
```

## Next
- s1 at 960 too (only s2 was retrained at 960; ~2 h), and YOLO11s-seg as student (~3× n compute on Hailo).
- The tiled teacher (fish AP 0.529) is a better pseudo-labeller than the plain one used for most frames: pseudo-label
  every keyframe with tiles+global and re-run s1/s2.
- Export 960-s2 at 544×960 for NCNN/Hailo and measure on the Pi (`tools/export_models.py`, `eval/bench_latency.py`).

# RF-DETR-Seg Small (Roboflow) vs current models — 2026-11-19

New model: Roboflow `underwater-fish-detection-segmentation` v1, `rfdetr-seg-small` (trained 2026-11-17,
Roboflow-reported mAP50 48.3 on its own *random* split, i.e. leaky). Weights: `weights/rfdetr/rfdetr_seg_small_v1.pt`
+ sidecar `rfdetr_seg_small_v1.yaml` (class names; the checkpoint has none). Native input 384×384.

Baselines: `models/projex_yolo11_obb_v13.pt` (config default) and `weights/seg/y11nseg_cpu60.pt`.

## Leakage
RF-DETR trained on 8 IMG_7100 frames (incl. test frames 0008, 0053) but never on IMG_7102.
`--exclude '^IMG_7100'` gives a 36-frame / 272-fish test set that none of the three models trained on.

## Detection, box AP (eval/coco_eval.py)
| model | test39 AP / AP50 | **clean36 AP / AP50** | clean36 AP_small | clean36 AR100 | clean36 class-agnostic AP / AP50 / AR100 | Lippu (224 gt) AP50 |
|---|---|---|---|---|---|---|
| Projex YOLO11n-OBB @640 | 0.130 / 0.283 | **0.155 / 0.325** | 0.098 | 0.233 | 0.148 / **0.429** / 0.310 | 0.414 |
| YOLO11n-seg CPU60 @640 | 0.118 / 0.172 | 0.134 / 0.184 | 0.065 | **0.377** | **0.179** / 0.294 / **0.497** | 0.367 |
| RF-DETR-Seg S @384 | 0.184 / 0.283 | 0.093 / 0.152 | 0.049 | 0.308 | 0.153 / 0.275 / 0.459 | **0.455** |
| RF-DETR-Seg S @576 | | 0.108 / 0.156 | 0.048 | 0.347 | 0.167 / 0.278 / **0.511** | |

RF-DETR drops 0.184 → 0.093 when its 3 training frames leave the test set: leakage inflated it.
Class-mean AP is dominated by classes with 1–5 test instances; RF-DETR wins the only well-populated class
(Lippu). The test session is 90% rectangle labels with missed fish and 71% small fish → pessimistic, noisy.

## Tracking proxies (run.py, OC-SORT + buffered IoU, stride 2; eval/track_stats.py)
| clip | model | fish on screen | det/frame | IDs | **ID churn** ↓ | median track life | short tracks <1s | tracks w/ species flip |
|---|---|---|---|---|---|---|---|---|
| part0 (static) | Projex OBB | 6.5 | 8.4 | 144 | 17.6 | 1.6 s | 35% | 3% |
| | YOLO11n-seg | 10.0 | 12.7 | 196 | 15.6 | 1.9 s | 33% | 4% |
| | **RF-DETR** | **17.8** | 23.3 | 234 | **10.4** | **3.5 s** | **25%** | 12% |
| test2 (handheld) | Projex OBB | 16.1 | 20.2 | 264 | 17.6 | 2.5 s | 29% | 5% |
| | YOLO11n-seg | 20.8 | 26.1 | 329 | 17.0 | 2.3 s | 30% | 3% |
| | **RF-DETR** | **22.9** | 28.6 | 275 | **12.9** | **2.9 s** | **25%** | 8% |

## Latency (eval/bench_latency.py, i5-13420H CPU, PyTorch, part0 frames)
| model | p50 ms | FPS |
|---|---|---|
| Projex OBB @640 | 59.5 | 15.5 |
| YOLO11n-seg @640 | 40.1 | 22.7 |
| RF-DETR-Seg S @384 | 472 | 2.1 |
~430 ms of RF-DETR is the network forward pass (mask→polygon ≈ 70 ms).

Videos: runs/render/rfdetr_cmp/{part0,test2}_{rfdetr_seg_s,projex_obb,y11nseg_cpu60}.mp4 and *_side_by_side.mp4

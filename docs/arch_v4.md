# Architecture choice, v4 (2026-11-28)

Question: what is the best student architecture we can get with this GPU (RX 6700) and dataset? Portability comes later.

## Setup

- **Teacher:** RF-DETR-Seg Large, trained on the leak-free v4 train split.
- **Pseudo-labels:** tracker-voted and track-rescued, with 2×2 tiles on keyframes; 1,749 images.
- **Student training data:** `mix_v4`, pseudo-labels plus real labels, 2,195 images.
- **Stage 1:** train on `mix_v4`. **Stage 2:** fine-tune on real labels only.
- **Metric:** COCO fish AP (class-agnostic). The 95% CIs come from a two-level cluster bootstrap (videos, then frames), 1,000 resamples.
- **Evaluation sets:** val (6 videos, 76 frames) and test (5 held-out videos, 56 frames).
- **Latency:** median per frame on a real video (IMG_8117.MOV), PyTorch, fp16 on GPU.
- **Cuts:** YOLO26s was stopped at epoch 23 of 40 and is reported as partial. YOLO11m was dropped. The RF-DETR students got stage 1 only.

Full tables: [eval_arch_v4.md](eval_arch_v4.md) (test), [eval_arch_v4_s1s2.md](eval_arch_v4_s1s2.md) (both stages, val and test). Raw latency runs: `runs/latency_arch_v4/`.

## Results (stage 1; stage chosen on val, see below)

| model | val fish AP | test fish AP [95% CI] | test species mAP | GPU p50 ms | CPU p50 ms |
|---|---|---|---|---|---|
| **YOLO11s-seg @960** | **0.515** | **0.505** [0.430, 0.593] | 0.349 | 27 | 171 |
| RF-DETR-Seg L (teacher, 504 px) | 0.505 | 0.503 [0.404, 0.630] | 0.365 | 89 | 713 |
| RF-DETR-Seg M (v3 teacher, 432 px) | — | 0.485 [0.383, 0.612] | 0.360 | 79 | 473 |
| YOLO26n-seg @960 | 0.494 | 0.472 [0.400, 0.564] | 0.335 | 27 | 84 |
| YOLO11n-seg @960 | 0.491 | 0.467 [0.390, 0.555] | 0.324 | 25 | 85 |
| YOLO11n-seg @960 (v3, previous best) | — | 0.462 [0.406, 0.522] | 0.321 | 25 | 79 |
| RF-DETR-Seg S (384 px) | 0.505 | 0.452 [0.352, 0.586] | 0.343 | 64 | 332 |
| YOLO26s-seg @960 (partial, epoch 23 of 40) | 0.488 | 0.448 [0.406, 0.490] | 0.301 | 29 | 173 |
| RF-DETR-Seg N (312 px) | 0.462 | 0.425 [0.318, 0.563] | 0.328 | 59 | 266 |

## Findings

- **YOLO11s matches the Large teacher.**
  - Test: Δ −0.001, wins in 49% of resamples.
  - Val: Δ +0.010, wins in 86%.
  - It is 3.3× faster on GPU and 4.2× faster on CPU.
- **YOLO11s vs the previous best (v3 YOLO11n):** +0.043, wins in 99.7% of resamples. This is the only clearly significant gain over v3.
- **YOLO11s vs YOLO11n trained the same way:**
  - +0.036 on test (98.2%, CI excludes 0).
  - +0.025 on val (92.7%).
  - It costs about 2× on CPU and nothing on GPU.
- **YOLO11n barely gains from the better teacher:** +0.007 over v3, a tie. Nano capacity, not teacher quality, is now the limit.
- **YOLO26 brings no advantage on this data.**
  - YOLO26n ties YOLO11n (Δ +0.006).
  - YOLO26s is worse than YOLO11s, though its training was cut short.
- **RF-DETR students lose to YOLO at similar or lower speed.**
  - RF-DETR-S ties YOLO11s on val but drops 0.053 on test.
  - Their native resolutions (312–384 px) hurt small fish: test AP_small is 0.25–0.28, against 0.31–0.33 for the YOLOs @960.
  - On GPU they are 2–2.5× slower than YOLO11s.
- **Stage 2 (fine-tune on real labels only) adds nothing.**
  - Val ties for every architecture: YOLO11s Δ 0.000, YOLO11n 0.000, YOLO26n −0.006.
  - Stage 1 is therefore chosen everywhere.
  - Test agrees: YOLO11s stage 1 is ahead of stage 2 by 0.018 (82%).
  - Drop stage 2 from the recipe.
- **Species:** the teachers stay slightly ahead (0.365 vs 0.349). All species CIs overlap heavily, because there are few instances per class.

## Recommendation

**YOLO11s-seg @960, stage 1 only** (`runs/train/a4-y11s-960-s1/weights/best.pt`, 20 MB). It matches the teacher at a quarter of the cost.

- If CPU speed matters (Pi/portability phase), the fallback is **YOLO11n @960** (85 ms on CPU) at −0.036 fish AP.
- For more accuracy on this GPU, the next levers are better data, more labels and a tile ablation, not a bigger architecture.

## Open caveats

- **Small test set.** It has 5 videos. Differences under about 0.04 are within noise unless the paired win rate is above 95%.
- **Tiles in the pseudo-labels.** Tiling hurt teacher fish AP on val (0.479 vs 0.505) but helped on test. A pseudo-labels-without-tiles ablation is still worth running.
- **Partial run.** YOLO26s is under-trained, so it is not a fair verdict on the architecture.
- **Latency scope.** These are PyTorch eval numbers on this PC. Deployment latency (ONNX/NCNN, Pi) is for the portability phase.

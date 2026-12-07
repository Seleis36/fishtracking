### test — 56 images, 762 fish (42% small)

| model | fish AP | fish AP50 | fish AR100 | fish AP_small | species mAP | species mAP50 | ms/img* |
|---|---|---|---|---|---|---|---|
| v3-y11n-640-real | 0.320 | 0.533 | 0.505 | 0.190 | 0.220 | 0.333 | 623.9 |
| v3-y11n-640-s2 | 0.416 | 0.656 | 0.560 | 0.257 | 0.301 | 0.436 | 1368.7 |
| v3-y11n-960-s2@imgsz=960 | 0.462 | 0.689 | 0.623 | 0.330 | 0.321 | 0.454 | 1572.1 |
| rfdetr_seg_medium_shark_tank_v3 | 0.485 | 0.737 | 0.625 | 0.325 | 0.359 | 0.504 | 2232.1 |
| rfdetr_seg_medium_shark_tank_v3@tiles=2x2 | 0.552 | 0.795 | 0.699 | 0.450 | 0.377 | 0.520 | 10772.1 |

*ms/img: this machine, eval process (GPU if --device), not a deployment latency; use eval/bench_latency.py for that.

#### test: bootstrap, fish (class-agnostic) AP

```
5 videos, 56 frames, 1000 two-level resamples, area=all

model                                                          AP  95% CI
rfdetr_seg_medium_shark_tank_v3@tiles=2x2__test__agn        0.552  [0.481, 0.627]
rfdetr_seg_medium_shark_tank_v3__test__agn                  0.485  [0.383, 0.612]
v3-y11n-960-s2@imgsz=960__test__agn                         0.462  [0.406, 0.522]
v3-y11n-640-s2__test__agn                                   0.416  [0.329, 0.523]
v3-y11n-640-real__test__agn                                 0.320  [0.238, 0.420]

pairwise (row beats column in % of resamples; mean AP difference)
  rfdetr_seg_medium_shark_tank_v3@tiles=2x > rfdetr_seg_medium_shark_tank_v3__test__a  98.9%   Δ +0.064 [+0.003, +0.121]
  rfdetr_seg_medium_shark_tank_v3@tiles=2x > v3-y11n-960-s2@imgsz=960__test__agn      100.0%   Δ +0.090 [+0.056, +0.119]
  rfdetr_seg_medium_shark_tank_v3@tiles=2x > v3-y11n-640-s2__test__agn                100.0%   Δ +0.133 [+0.079, +0.179]
  rfdetr_seg_medium_shark_tank_v3@tiles=2x > v3-y11n-640-real__test__agn              100.0%   Δ +0.230 [+0.176, +0.286]
  rfdetr_seg_medium_shark_tank_v3__test__a > v3-y11n-960-s2@imgsz=960__test__agn       71.6%   Δ +0.026 [-0.035, +0.102]
  rfdetr_seg_medium_shark_tank_v3__test__a > v3-y11n-640-s2__test__agn                 99.9%   Δ +0.069 [+0.029, +0.104]
  rfdetr_seg_medium_shark_tank_v3__test__a > v3-y11n-640-real__test__agn              100.0%   Δ +0.166 [+0.122, +0.208]
  v3-y11n-960-s2@imgsz=960__test__agn      > v3-y11n-640-s2__test__agn                 92.3%   Δ +0.043 [-0.013, +0.090]
  v3-y11n-960-s2@imgsz=960__test__agn      > v3-y11n-640-real__test__agn              100.0%   Δ +0.140 [+0.089, +0.192]
  v3-y11n-640-s2__test__agn                > v3-y11n-640-real__test__agn              100.0%   Δ +0.097 [+0.071, +0.126]
```

#### test: bootstrap, species AP

```
5 videos, 56 frames, 1000 two-level resamples, area=all

model                                                          AP  95% CI
rfdetr_seg_medium_shark_tank_v3@tiles=2x2__test__cls        0.377  [0.335, 0.492]
rfdetr_seg_medium_shark_tank_v3__test__cls                  0.359  [0.326, 0.475]
v3-y11n-960-s2@imgsz=960__test__cls                         0.321  [0.295, 0.426]
v3-y11n-640-s2__test__cls                                   0.301  [0.239, 0.419]
v3-y11n-640-real__test__cls                                 0.219  [0.199, 0.314]

pairwise (row beats column in % of resamples; mean AP difference)
  rfdetr_seg_medium_shark_tank_v3@tiles=2x > rfdetr_seg_medium_shark_tank_v3__test__c  88.6%   Δ +0.020 [-0.016, +0.058]
  rfdetr_seg_medium_shark_tank_v3@tiles=2x > v3-y11n-960-s2@imgsz=960__test__cls       98.3%   Δ +0.057 [+0.007, +0.106]
  rfdetr_seg_medium_shark_tank_v3@tiles=2x > v3-y11n-640-s2__test__cls                 99.5%   Δ +0.083 [+0.032, +0.145]
  rfdetr_seg_medium_shark_tank_v3@tiles=2x > v3-y11n-640-real__test__cls              100.0%   Δ +0.163 [+0.094, +0.227]
  rfdetr_seg_medium_shark_tank_v3__test__c > v3-y11n-960-s2@imgsz=960__test__cls       95.7%   Δ +0.037 [-0.006, +0.076]
  rfdetr_seg_medium_shark_tank_v3__test__c > v3-y11n-640-s2__test__cls                 99.9%   Δ +0.064 [+0.023, +0.119]
  rfdetr_seg_medium_shark_tank_v3__test__c > v3-y11n-640-real__test__cls              100.0%   Δ +0.144 [+0.089, +0.195]
  v3-y11n-960-s2@imgsz=960__test__cls      > v3-y11n-640-s2__test__cls                 87.7%   Δ +0.027 [-0.016, +0.084]
  v3-y11n-960-s2@imgsz=960__test__cls      > v3-y11n-640-real__test__cls              100.0%   Δ +0.107 [+0.067, +0.151]
  v3-y11n-640-s2__test__cls                > v3-y11n-640-real__test__cls               99.3%   Δ +0.080 [+0.014, +0.139]
```

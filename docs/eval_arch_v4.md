### test — 56 images, 762 fish (42% small)

| model | fish AP | fish AP50 | fish AR100 | fish AP_small | species mAP | species mAP50 | ms/img* |
|---|---|---|---|---|---|---|---|
| a4-y11n-960-s1@imgsz=960 | 0.467 | 0.692 | 0.619 | 0.310 | 0.324 | 0.457 | 73.8 |
| a4-y11s-960-s1@imgsz=960 | 0.505 | 0.735 | 0.640 | 0.329 | 0.349 | 0.466 | 46.3 |
| a4-y26n-960-s1@imgsz=960 | 0.472 | 0.724 | 0.618 | 0.318 | 0.335 | 0.482 | 91.8 |
| a4-y26s-960-s1@imgsz=960 | 0.448 | 0.695 | 0.618 | 0.342 | 0.301 | 0.446 | 70.7 |
| rfdetr_seg_nano_mix_v4 | 0.425 | 0.704 | 0.539 | 0.253 | 0.328 | 0.486 | 69.2 |
| rfdetr_seg_small_mix_v4 | 0.452 | 0.721 | 0.581 | 0.282 | 0.343 | 0.482 | 72.6 |
| v3-y11n-960-s2@imgsz=960 | 0.462 | 0.689 | 0.623 | 0.330 | 0.321 | 0.454 | 71.5 |
| rfdetr_seg_medium_shark_tank_v3 | 0.485 | 0.738 | 0.624 | 0.325 | 0.360 | 0.504 | 101.7 |
| rfdetr_seg_large_shark_tank_v4 | 0.503 | 0.755 | 0.635 | 0.330 | 0.365 | 0.504 | 114.3 |

*ms/img: this machine, eval process (GPU if --device), not a deployment latency; use eval/bench_latency.py for that.

#### test: bootstrap, fish (class-agnostic) AP

```
5 videos, 56 frames, 1000 two-level resamples, area=all

model                                                          AP  95% CI
a4-y11s-960-s1@imgsz=960__test__agn                         0.505  [0.430, 0.593]
rfdetr_seg_large_shark_tank_v4__test__agn                   0.503  [0.404, 0.630]
rfdetr_seg_medium_shark_tank_v3__test__agn                  0.485  [0.383, 0.612]
a4-y26n-960-s1@imgsz=960__test__agn                         0.472  [0.400, 0.564]
a4-y11n-960-s1@imgsz=960__test__agn                         0.467  [0.390, 0.555]
v3-y11n-960-s2@imgsz=960__test__agn                         0.462  [0.406, 0.522]
rfdetr_seg_small_mix_v4__test__agn                          0.452  [0.352, 0.586]
a4-y26s-960-s1@imgsz=960__test__agn                         0.448  [0.406, 0.490]
rfdetr_seg_nano_mix_v4__test__agn                           0.425  [0.318, 0.563]

pairwise (row beats column in % of resamples; mean AP difference)
  a4-y11s-960-s1@imgsz=960__test__agn      > rfdetr_seg_large_shark_tank_v4__test__ag  49.4%   Δ -0.001 [-0.054, +0.051]
  a4-y11s-960-s1@imgsz=960__test__agn      > rfdetr_seg_medium_shark_tank_v3__test__a  73.9%   Δ +0.017 [-0.034, +0.067]
  a4-y11s-960-s1@imgsz=960__test__agn      > a4-y26n-960-s1@imgsz=960__test__agn       95.1%   Δ +0.030 [-0.014, +0.061]
  a4-y11s-960-s1@imgsz=960__test__agn      > a4-y11n-960-s1@imgsz=960__test__agn       98.2%   Δ +0.036 [+0.004, +0.065]
  a4-y11s-960-s1@imgsz=960__test__agn      > v3-y11n-960-s2@imgsz=960__test__agn       99.7%   Δ +0.043 [+0.007, +0.082]
  a4-y11s-960-s1@imgsz=960__test__agn      > rfdetr_seg_small_mix_v4__test__agn        93.4%   Δ +0.048 [-0.017, +0.102]
  a4-y11s-960-s1@imgsz=960__test__agn      > a4-y26s-960-s1@imgsz=960__test__agn       96.8%   Δ +0.059 [-0.001, +0.140]
  a4-y11s-960-s1@imgsz=960__test__agn      > rfdetr_seg_nano_mix_v4__test__agn         99.1%   Δ +0.076 [+0.011, +0.127]
  rfdetr_seg_large_shark_tank_v4__test__ag > rfdetr_seg_medium_shark_tank_v3__test__a  97.1%   Δ +0.018 [-0.001, +0.036]
  rfdetr_seg_large_shark_tank_v4__test__ag > a4-y26n-960-s1@imgsz=960__test__agn       90.5%   Δ +0.031 [-0.008, +0.075]
  rfdetr_seg_large_shark_tank_v4__test__ag > a4-y11n-960-s1@imgsz=960__test__agn       96.3%   Δ +0.037 [-0.004, +0.081]
  rfdetr_seg_large_shark_tank_v4__test__ag > v3-y11n-960-s2@imgsz=960__test__agn       88.1%   Δ +0.044 [-0.018, +0.119]
  rfdetr_seg_large_shark_tank_v4__test__ag > rfdetr_seg_small_mix_v4__test__agn        99.9%   Δ +0.048 [+0.021, +0.069]
  rfdetr_seg_large_shark_tank_v4__test__ag > a4-y26s-960-s1@imgsz=960__test__agn       82.3%   Δ +0.059 [-0.042, +0.185]
  rfdetr_seg_large_shark_tank_v4__test__ag > rfdetr_seg_nano_mix_v4__test__agn        100.0%   Δ +0.076 [+0.049, +0.108]
  rfdetr_seg_medium_shark_tank_v3__test__a > a4-y26n-960-s1@imgsz=960__test__agn       67.8%   Δ +0.013 [-0.026, +0.060]
  rfdetr_seg_medium_shark_tank_v3__test__a > a4-y11n-960-s1@imgsz=960__test__agn       79.1%   Δ +0.019 [-0.021, +0.065]
  rfdetr_seg_medium_shark_tank_v3__test__a > v3-y11n-960-s2@imgsz=960__test__agn       71.7%   Δ +0.026 [-0.035, +0.103]
  rfdetr_seg_medium_shark_tank_v3__test__a > rfdetr_seg_small_mix_v4__test__agn        97.6%   Δ +0.031 [+0.001, +0.054]
  rfdetr_seg_medium_shark_tank_v3__test__a > a4-y26s-960-s1@imgsz=960__test__agn       72.0%   Δ +0.041 [-0.058, +0.169]
  rfdetr_seg_medium_shark_tank_v3__test__a > rfdetr_seg_nano_mix_v4__test__agn        100.0%   Δ +0.058 [+0.033, +0.083]
  a4-y26n-960-s1@imgsz=960__test__agn      > a4-y11n-960-s1@imgsz=960__test__agn       76.4%   Δ +0.006 [-0.008, +0.025]
  a4-y26n-960-s1@imgsz=960__test__agn      > v3-y11n-960-s2@imgsz=960__test__agn       72.8%   Δ +0.013 [-0.022, +0.056]
  a4-y26n-960-s1@imgsz=960__test__agn      > rfdetr_seg_small_mix_v4__test__agn        78.5%   Δ +0.017 [-0.034, +0.056]
  a4-y26n-960-s1@imgsz=960__test__agn      > a4-y26s-960-s1@imgsz=960__test__agn       74.2%   Δ +0.028 [-0.041, +0.117]
  a4-y26n-960-s1@imgsz=960__test__agn      > rfdetr_seg_nano_mix_v4__test__agn         94.4%   Δ +0.045 [-0.010, +0.090]
  a4-y11n-960-s1@imgsz=960__test__agn      > v3-y11n-960-s2@imgsz=960__test__agn       62.7%   Δ +0.007 [-0.025, +0.044]
  a4-y11n-960-s1@imgsz=960__test__agn      > rfdetr_seg_small_mix_v4__test__agn        71.3%   Δ +0.011 [-0.042, +0.051]
  a4-y11n-960-s1@imgsz=960__test__agn      > a4-y26s-960-s1@imgsz=960__test__agn       68.3%   Δ +0.022 [-0.047, +0.107]
  a4-y11n-960-s1@imgsz=960__test__agn      > rfdetr_seg_nano_mix_v4__test__agn         91.6%   Δ +0.039 [-0.018, +0.087]
  v3-y11n-960-s2@imgsz=960__test__agn      > rfdetr_seg_small_mix_v4__test__agn        58.2%   Δ +0.005 [-0.077, +0.071]
  v3-y11n-960-s2@imgsz=960__test__agn      > a4-y26s-960-s1@imgsz=960__test__agn       71.5%   Δ +0.015 [-0.029, +0.065]
  v3-y11n-960-s2@imgsz=960__test__agn      > rfdetr_seg_nano_mix_v4__test__agn         78.0%   Δ +0.033 [-0.054, +0.106]
  rfdetr_seg_small_mix_v4__test__agn       > a4-y26s-960-s1@imgsz=960__test__agn       53.3%   Δ +0.011 [-0.090, +0.146]
  rfdetr_seg_small_mix_v4__test__agn       > rfdetr_seg_nano_mix_v4__test__agn         97.3%   Δ +0.028 [-0.000, +0.059]
  a4-y26s-960-s1@imgsz=960__test__agn      > rfdetr_seg_nano_mix_v4__test__agn         62.3%   Δ +0.017 [-0.121, +0.120]
```

#### test: bootstrap, species AP

```
5 videos, 56 frames, 1000 two-level resamples, area=all

model                                                          AP  95% CI
rfdetr_seg_large_shark_tank_v4__test__cls                   0.365  [0.299, 0.493]
rfdetr_seg_medium_shark_tank_v3__test__cls                  0.360  [0.326, 0.475]
a4-y11s-960-s1@imgsz=960__test__cls                         0.349  [0.282, 0.475]
rfdetr_seg_small_mix_v4__test__cls                          0.343  [0.256, 0.477]
a4-y26n-960-s1@imgsz=960__test__cls                         0.335  [0.264, 0.458]
rfdetr_seg_nano_mix_v4__test__cls                           0.327  [0.253, 0.448]
a4-y11n-960-s1@imgsz=960__test__cls                         0.324  [0.265, 0.452]
v3-y11n-960-s2@imgsz=960__test__cls                         0.321  [0.295, 0.426]
a4-y26s-960-s1@imgsz=960__test__cls                         0.301  [0.275, 0.402]

pairwise (row beats column in % of resamples; mean AP difference)
  rfdetr_seg_large_shark_tank_v4__test__cl > rfdetr_seg_medium_shark_tank_v3__test__c  65.2%   Δ +0.005 [-0.045, +0.040]
  rfdetr_seg_large_shark_tank_v4__test__cl > a4-y11s-960-s1@imgsz=960__test__cls       87.5%   Δ +0.022 [-0.017, +0.062]
  rfdetr_seg_large_shark_tank_v4__test__cl > rfdetr_seg_small_mix_v4__test__cls        88.1%   Δ +0.026 [-0.020, +0.084]
  rfdetr_seg_large_shark_tank_v4__test__cl > a4-y26n-960-s1@imgsz=960__test__cls       97.6%   Δ +0.036 [+0.000, +0.080]
  rfdetr_seg_large_shark_tank_v4__test__cl > rfdetr_seg_nano_mix_v4__test__cls         98.5%   Δ +0.045 [+0.007, +0.098]
  rfdetr_seg_large_shark_tank_v4__test__cl > a4-y11n-960-s1@imgsz=960__test__cls       96.2%   Δ +0.041 [-0.007, +0.090]
  rfdetr_seg_large_shark_tank_v4__test__cl > v3-y11n-960-s2@imgsz=960__test__cls       94.1%   Δ +0.043 [-0.012, +0.091]
  rfdetr_seg_large_shark_tank_v4__test__cl > a4-y26s-960-s1@imgsz=960__test__cls       98.0%   Δ +0.068 [+0.004, +0.119]
  rfdetr_seg_medium_shark_tank_v3__test__c > a4-y11s-960-s1@imgsz=960__test__cls       72.8%   Δ +0.016 [-0.026, +0.071]
  rfdetr_seg_medium_shark_tank_v3__test__c > rfdetr_seg_small_mix_v4__test__cls        76.5%   Δ +0.020 [-0.033, +0.090]
  rfdetr_seg_medium_shark_tank_v3__test__c > a4-y26n-960-s1@imgsz=960__test__cls       88.0%   Δ +0.030 [-0.016, +0.091]
  rfdetr_seg_medium_shark_tank_v3__test__c > rfdetr_seg_nano_mix_v4__test__cls         97.0%   Δ +0.040 [-0.001, +0.102]
  rfdetr_seg_medium_shark_tank_v3__test__c > a4-y11n-960-s1@imgsz=960__test__cls       93.1%   Δ +0.036 [-0.011, +0.094]
  rfdetr_seg_medium_shark_tank_v3__test__c > v3-y11n-960-s2@imgsz=960__test__cls       95.9%   Δ +0.037 [-0.006, +0.077]
  rfdetr_seg_medium_shark_tank_v3__test__c > a4-y26s-960-s1@imgsz=960__test__cls       99.2%   Δ +0.063 [+0.016, +0.103]
  a4-y11s-960-s1@imgsz=960__test__cls      > rfdetr_seg_small_mix_v4__test__cls        57.9%   Δ +0.004 [-0.054, +0.058]
  a4-y11s-960-s1@imgsz=960__test__cls      > a4-y26n-960-s1@imgsz=960__test__cls       76.6%   Δ +0.014 [-0.020, +0.058]
  a4-y11s-960-s1@imgsz=960__test__cls      > rfdetr_seg_nano_mix_v4__test__cls         83.3%   Δ +0.023 [-0.023, +0.075]
  a4-y11s-960-s1@imgsz=960__test__cls      > a4-y11n-960-s1@imgsz=960__test__cls       84.7%   Δ +0.020 [-0.035, +0.066]
  a4-y11s-960-s1@imgsz=960__test__cls      > v3-y11n-960-s2@imgsz=960__test__cls       82.4%   Δ +0.021 [-0.037, +0.063]
  a4-y11s-960-s1@imgsz=960__test__cls      > a4-y26s-960-s1@imgsz=960__test__cls       92.3%   Δ +0.046 [-0.017, +0.098]
  rfdetr_seg_small_mix_v4__test__cls       > a4-y26n-960-s1@imgsz=960__test__cls       64.5%   Δ +0.010 [-0.031, +0.062]
  rfdetr_seg_small_mix_v4__test__cls       > rfdetr_seg_nano_mix_v4__test__cls         89.7%   Δ +0.019 [-0.010, +0.057]
  rfdetr_seg_small_mix_v4__test__cls       > a4-y11n-960-s1@imgsz=960__test__cls       75.2%   Δ +0.015 [-0.027, +0.064]
  rfdetr_seg_small_mix_v4__test__cls       > v3-y11n-960-s2@imgsz=960__test__cls       71.6%   Δ +0.017 [-0.069, +0.085]
  rfdetr_seg_small_mix_v4__test__cls       > a4-y26s-960-s1@imgsz=960__test__cls       86.7%   Δ +0.042 [-0.039, +0.114]
  a4-y26n-960-s1@imgsz=960__test__cls      > rfdetr_seg_nano_mix_v4__test__cls         70.0%   Δ +0.009 [-0.033, +0.045]
  a4-y26n-960-s1@imgsz=960__test__cls      > a4-y11n-960-s1@imgsz=960__test__cls       67.3%   Δ +0.006 [-0.037, +0.037]
  a4-y26n-960-s1@imgsz=960__test__cls      > v3-y11n-960-s2@imgsz=960__test__cls       67.6%   Δ +0.007 [-0.064, +0.053]
  a4-y26n-960-s1@imgsz=960__test__cls      > a4-y26s-960-s1@imgsz=960__test__cls       82.2%   Δ +0.032 [-0.037, +0.086]
  rfdetr_seg_nano_mix_v4__test__cls        > a4-y11n-960-s1@imgsz=960__test__cls       40.5%   Δ -0.004 [-0.039, +0.032]
  rfdetr_seg_nano_mix_v4__test__cls        > v3-y11n-960-s2@imgsz=960__test__cls       55.3%   Δ -0.002 [-0.080, +0.048]
  rfdetr_seg_nano_mix_v4__test__cls        > a4-y26s-960-s1@imgsz=960__test__cls       75.2%   Δ +0.023 [-0.048, +0.088]
  a4-y11n-960-s1@imgsz=960__test__cls      > v3-y11n-960-s2@imgsz=960__test__cls       59.6%   Δ +0.001 [-0.068, +0.048]
  a4-y11n-960-s1@imgsz=960__test__cls      > a4-y26s-960-s1@imgsz=960__test__cls       81.5%   Δ +0.027 [-0.037, +0.081]
  v3-y11n-960-s2@imgsz=960__test__cls      > a4-y26s-960-s1@imgsz=960__test__cls       92.5%   Δ +0.025 [-0.011, +0.061]
```

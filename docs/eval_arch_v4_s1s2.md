### val — 76 images, 945 fish (38% small)

| model | fish AP | fish AP50 | fish AR100 | fish AP_small | species mAP | species mAP50 | ms/img* |
|---|---|---|---|---|---|---|---|
| a4-y11n-960-s1@imgsz=960 | 0.491 | 0.767 | 0.647 | 0.321 | 0.232 | 0.352 | 48.9 |
| a4-y11n-960-s2@imgsz=960 | 0.491 | 0.770 | 0.640 | 0.319 | 0.231 | 0.354 | 63.0 |
| a4-y11s-960-s1@imgsz=960 | 0.515 | 0.799 | 0.652 | 0.344 | 0.239 | 0.365 | 43.3 |
| a4-y11s-960-s2@imgsz=960 | 0.515 | 0.793 | 0.656 | 0.353 | 0.244 | 0.374 | 55.0 |
| a4-y26n-960-s1@imgsz=960 | 0.494 | 0.772 | 0.643 | 0.330 | 0.229 | 0.351 | 70.4 |
| a4-y26n-960-s2@imgsz=960 | 0.488 | 0.784 | 0.638 | 0.329 | 0.237 | 0.373 | 67.9 |
| a4-y26s-960-s1@imgsz=960 | 0.488 | 0.760 | 0.648 | 0.309 | 0.235 | 0.361 | 53.5 |
| rfdetr_seg_nano_mix_v4 | 0.462 | 0.767 | 0.586 | 0.295 | 0.208 | 0.336 | 73.3 |
| rfdetr_seg_small_mix_v4 | 0.505 | 0.786 | 0.640 | 0.342 | 0.246 | 0.366 | 80.5 |
| rfdetr_seg_large_shark_tank_v4 | 0.505 | 0.793 | 0.657 | 0.339 | 0.244 | 0.368 | 123.0 |

### test — 56 images, 762 fish (42% small)

| model | fish AP | fish AP50 | fish AR100 | fish AP_small | species mAP | species mAP50 | ms/img* |
|---|---|---|---|---|---|---|---|
| a4-y11n-960-s1@imgsz=960 | 0.467 | 0.692 | 0.619 | 0.310 | 0.324 | 0.457 | 73.8 |
| a4-y11n-960-s2@imgsz=960 | 0.470 | 0.711 | 0.627 | 0.309 | 0.317 | 0.447 | 78.3 |
| a4-y11s-960-s1@imgsz=960 | 0.505 | 0.735 | 0.640 | 0.329 | 0.349 | 0.466 | 46.3 |
| a4-y11s-960-s2@imgsz=960 | 0.488 | 0.713 | 0.639 | 0.352 | 0.329 | 0.452 | 57.8 |
| a4-y26n-960-s1@imgsz=960 | 0.472 | 0.724 | 0.618 | 0.318 | 0.335 | 0.482 | 91.8 |
| a4-y26n-960-s2@imgsz=960 | 0.473 | 0.705 | 0.638 | 0.324 | 0.335 | 0.469 | 84.5 |
| a4-y26s-960-s1@imgsz=960 | 0.448 | 0.695 | 0.618 | 0.342 | 0.301 | 0.446 | 70.7 |
| rfdetr_seg_nano_mix_v4 | 0.425 | 0.704 | 0.539 | 0.253 | 0.328 | 0.486 | 69.2 |
| rfdetr_seg_small_mix_v4 | 0.452 | 0.721 | 0.581 | 0.282 | 0.343 | 0.482 | 72.6 |
| rfdetr_seg_large_shark_tank_v4 | 0.503 | 0.755 | 0.635 | 0.330 | 0.365 | 0.504 | 114.3 |

*ms/img: this machine, eval process (GPU if --device), not a deployment latency; use eval/bench_latency.py for that.

#### val: bootstrap, fish (class-agnostic) AP

```
6 videos, 76 frames, 1000 two-level resamples, area=all

model                                                          AP  95% CI
a4-y11s-960-s2@imgsz=960__val__agn                          0.515  [0.426, 0.586]
a4-y11s-960-s1@imgsz=960__val__agn                          0.515  [0.449, 0.583]
rfdetr_seg_large_shark_tank_v4__val__agn                    0.505  [0.440, 0.562]
rfdetr_seg_small_mix_v4__val__agn                           0.505  [0.402, 0.563]
a4-y26n-960-s1@imgsz=960__val__agn                          0.494  [0.394, 0.566]
a4-y11n-960-s1@imgsz=960__val__agn                          0.491  [0.395, 0.554]
a4-y11n-960-s2@imgsz=960__val__agn                          0.491  [0.390, 0.552]
a4-y26n-960-s2@imgsz=960__val__agn                          0.488  [0.402, 0.570]
a4-y26s-960-s1@imgsz=960__val__agn                          0.488  [0.360, 0.566]
rfdetr_seg_nano_mix_v4__val__agn                            0.462  [0.369, 0.507]

pairwise (row beats column in % of resamples; mean AP difference)
  a4-y11s-960-s2@imgsz=960__val__agn       > a4-y11s-960-s1@imgsz=960__val__agn        54.1%   Δ -0.000 [-0.025, +0.017]
  a4-y11s-960-s2@imgsz=960__val__agn       > rfdetr_seg_large_shark_tank_v4__val__agn  82.0%   Δ +0.010 [-0.025, +0.037]
  a4-y11s-960-s2@imgsz=960__val__agn       > rfdetr_seg_small_mix_v4__val__agn         69.7%   Δ +0.017 [-0.024, +0.076]
  a4-y11s-960-s2@imgsz=960__val__agn       > a4-y26n-960-s1@imgsz=960__val__agn        99.9%   Δ +0.022 [+0.008, +0.045]
  a4-y11s-960-s2@imgsz=960__val__agn       > a4-y11n-960-s1@imgsz=960__val__agn        98.9%   Δ +0.025 [+0.002, +0.052]
  a4-y11s-960-s2@imgsz=960__val__agn       > a4-y11n-960-s2@imgsz=960__val__agn        99.5%   Δ +0.026 [+0.006, +0.050]
  a4-y11s-960-s2@imgsz=960__val__agn       > a4-y26n-960-s2@imgsz=960__val__agn        99.5%   Δ +0.026 [+0.009, +0.043]
  a4-y11s-960-s2@imgsz=960__val__agn       > a4-y26s-960-s1@imgsz=960__val__agn        99.7%   Δ +0.029 [+0.004, +0.079]
  a4-y11s-960-s2@imgsz=960__val__agn       > rfdetr_seg_nano_mix_v4__val__agn         100.0%   Δ +0.059 [+0.029, +0.113]
  a4-y11s-960-s1@imgsz=960__val__agn       > rfdetr_seg_large_shark_tank_v4__val__agn  86.2%   Δ +0.010 [-0.009, +0.035]
  a4-y11s-960-s1@imgsz=960__val__agn       > rfdetr_seg_small_mix_v4__val__agn         69.6%   Δ +0.018 [-0.030, +0.079]
  a4-y11s-960-s1@imgsz=960__val__agn       > a4-y26n-960-s1@imgsz=960__val__agn        96.8%   Δ +0.022 [-0.001, +0.062]
  a4-y11s-960-s1@imgsz=960__val__agn       > a4-y11n-960-s1@imgsz=960__val__agn        92.7%   Δ +0.025 [-0.005, +0.059]
  a4-y11s-960-s1@imgsz=960__val__agn       > a4-y11n-960-s2@imgsz=960__val__agn        96.7%   Δ +0.027 [-0.002, +0.063]
  a4-y11s-960-s1@imgsz=960__val__agn       > a4-y26n-960-s2@imgsz=960__val__agn        97.1%   Δ +0.026 [-0.001, +0.055]
  a4-y11s-960-s1@imgsz=960__val__agn       > a4-y26s-960-s1@imgsz=960__val__agn        94.1%   Δ +0.030 [-0.003, +0.097]
  a4-y11s-960-s1@imgsz=960__val__agn       > rfdetr_seg_nano_mix_v4__val__agn         100.0%   Δ +0.059 [+0.028, +0.114]
  rfdetr_seg_large_shark_tank_v4__val__agn > rfdetr_seg_small_mix_v4__val__agn         56.3%   Δ +0.007 [-0.034, +0.053]
  rfdetr_seg_large_shark_tank_v4__val__agn > a4-y26n-960-s1@imgsz=960__val__agn        79.7%   Δ +0.012 [-0.015, +0.054]
  rfdetr_seg_large_shark_tank_v4__val__agn > a4-y11n-960-s1@imgsz=960__val__agn        80.6%   Δ +0.015 [-0.014, +0.052]
  rfdetr_seg_large_shark_tank_v4__val__agn > a4-y11n-960-s2@imgsz=960__val__agn        86.5%   Δ +0.016 [-0.013, +0.058]
  rfdetr_seg_large_shark_tank_v4__val__agn > a4-y26n-960-s2@imgsz=960__val__agn        86.6%   Δ +0.016 [-0.019, +0.047]
  rfdetr_seg_large_shark_tank_v4__val__agn > a4-y26s-960-s1@imgsz=960__val__agn        79.0%   Δ +0.019 [-0.015, +0.091]
  rfdetr_seg_large_shark_tank_v4__val__agn > rfdetr_seg_nano_mix_v4__val__agn         100.0%   Δ +0.049 [+0.025, +0.091]
  rfdetr_seg_small_mix_v4__val__agn        > a4-y26n-960-s1@imgsz=960__val__agn        62.2%   Δ +0.005 [-0.052, +0.046]
  rfdetr_seg_small_mix_v4__val__agn        > a4-y11n-960-s1@imgsz=960__val__agn        74.1%   Δ +0.008 [-0.036, +0.034]
  rfdetr_seg_small_mix_v4__val__agn        > a4-y11n-960-s2@imgsz=960__val__agn        74.7%   Δ +0.009 [-0.036, +0.039]
  rfdetr_seg_small_mix_v4__val__agn        > a4-y26n-960-s2@imgsz=960__val__agn        66.0%   Δ +0.008 [-0.057, +0.055]
  rfdetr_seg_small_mix_v4__val__agn        > a4-y26s-960-s1@imgsz=960__val__agn        70.3%   Δ +0.012 [-0.047, +0.063]
  rfdetr_seg_small_mix_v4__val__agn        > rfdetr_seg_nano_mix_v4__val__agn          99.8%   Δ +0.042 [+0.012, +0.071]
  a4-y26n-960-s1@imgsz=960__val__agn       > a4-y11n-960-s1@imgsz=960__val__agn        57.6%   Δ +0.003 [-0.019, +0.028]
  a4-y26n-960-s1@imgsz=960__val__agn       > a4-y11n-960-s2@imgsz=960__val__agn        65.2%   Δ +0.005 [-0.018, +0.028]
  a4-y26n-960-s1@imgsz=960__val__agn       > a4-y26n-960-s2@imgsz=960__val__agn        71.5%   Δ +0.004 [-0.017, +0.018]
  a4-y26n-960-s1@imgsz=960__val__agn       > a4-y26s-960-s1@imgsz=960__val__agn        74.4%   Δ +0.008 [-0.010, +0.039]
  a4-y26n-960-s1@imgsz=960__val__agn       > rfdetr_seg_nano_mix_v4__val__agn          97.5%   Δ +0.037 [+0.000, +0.084]
  a4-y11n-960-s1@imgsz=960__val__agn       > a4-y11n-960-s2@imgsz=960__val__agn        60.8%   Δ +0.001 [-0.013, +0.014]
  a4-y11n-960-s1@imgsz=960__val__agn       > a4-y26n-960-s2@imgsz=960__val__agn        53.1%   Δ +0.001 [-0.035, +0.028]
  a4-y11n-960-s1@imgsz=960__val__agn       > a4-y26s-960-s1@imgsz=960__val__agn        59.0%   Δ +0.004 [-0.026, +0.043]
  a4-y11n-960-s1@imgsz=960__val__agn       > rfdetr_seg_nano_mix_v4__val__agn          99.0%   Δ +0.034 [+0.006, +0.068]
  a4-y11n-960-s2@imgsz=960__val__agn       > a4-y26n-960-s2@imgsz=960__val__agn        53.0%   Δ -0.001 [-0.033, +0.025]
  a4-y11n-960-s2@imgsz=960__val__agn       > a4-y26s-960-s1@imgsz=960__val__agn        54.3%   Δ +0.003 [-0.025, +0.040]
  a4-y11n-960-s2@imgsz=960__val__agn       > rfdetr_seg_nano_mix_v4__val__agn          98.8%   Δ +0.032 [+0.003, +0.072]
  a4-y26n-960-s2@imgsz=960__val__agn       > a4-y26s-960-s1@imgsz=960__val__agn        53.5%   Δ +0.004 [-0.024, +0.050]
  a4-y26n-960-s2@imgsz=960__val__agn       > rfdetr_seg_nano_mix_v4__val__agn          96.7%   Δ +0.033 [-0.003, +0.091]
  a4-y26s-960-s1@imgsz=960__val__agn       > rfdetr_seg_nano_mix_v4__val__agn          89.8%   Δ +0.029 [-0.026, +0.081]
```

#### val: bootstrap, species AP

```
6 videos, 76 frames, 1000 two-level resamples, area=all

model                                                          AP  95% CI
rfdetr_seg_small_mix_v4__val__cls                           0.246  [0.181, 0.362]
a4-y11s-960-s2@imgsz=960__val__cls                          0.244  [0.214, 0.423]
rfdetr_seg_large_shark_tank_v4__val__cls                    0.244  [0.214, 0.386]
a4-y11s-960-s1@imgsz=960__val__cls                          0.239  [0.191, 0.434]
a4-y26n-960-s2@imgsz=960__val__cls                          0.237  [0.186, 0.412]
a4-y26s-960-s1@imgsz=960__val__cls                          0.235  [0.174, 0.380]
a4-y11n-960-s1@imgsz=960__val__cls                          0.232  [0.164, 0.435]
a4-y11n-960-s2@imgsz=960__val__cls                          0.231  [0.150, 0.440]
a4-y26n-960-s1@imgsz=960__val__cls                          0.229  [0.172, 0.415]
rfdetr_seg_nano_mix_v4__val__cls                            0.208  [0.166, 0.311]

pairwise (row beats column in % of resamples; mean AP difference)
  rfdetr_seg_small_mix_v4__val__cls        > a4-y11s-960-s2@imgsz=960__val__cls        24.9%   Δ -0.028 [-0.107, +0.022]
  rfdetr_seg_small_mix_v4__val__cls        > rfdetr_seg_large_shark_tank_v4__val__cls  34.0%   Δ -0.014 [-0.070, +0.033]
  rfdetr_seg_small_mix_v4__val__cls        > a4-y11s-960-s1@imgsz=960__val__cls        36.9%   Δ -0.019 [-0.103, +0.027]
  rfdetr_seg_small_mix_v4__val__cls        > a4-y26n-960-s2@imgsz=960__val__cls        50.2%   Δ -0.010 [-0.089, +0.031]
  rfdetr_seg_small_mix_v4__val__cls        > a4-y26s-960-s1@imgsz=960__val__cls        64.2%   Δ +0.002 [-0.052, +0.038]
  rfdetr_seg_small_mix_v4__val__cls        > a4-y11n-960-s1@imgsz=960__val__cls        60.1%   Δ -0.005 [-0.103, +0.043]
  rfdetr_seg_small_mix_v4__val__cls        > a4-y11n-960-s2@imgsz=960__val__cls        61.1%   Δ -0.003 [-0.108, +0.058]
  rfdetr_seg_small_mix_v4__val__cls        > a4-y26n-960-s1@imgsz=960__val__cls        60.8%   Δ -0.004 [-0.095, +0.042]
  rfdetr_seg_small_mix_v4__val__cls        > rfdetr_seg_nano_mix_v4__val__cls          87.5%   Δ +0.030 [-0.026, +0.073]
  a4-y11s-960-s2@imgsz=960__val__cls       > rfdetr_seg_large_shark_tank_v4__val__cls  63.0%   Δ +0.014 [-0.033, +0.093]
  a4-y11s-960-s2@imgsz=960__val__cls       > a4-y11s-960-s1@imgsz=960__val__cls        61.8%   Δ +0.009 [-0.023, +0.058]
  a4-y11s-960-s2@imgsz=960__val__cls       > a4-y26n-960-s2@imgsz=960__val__cls        88.5%   Δ +0.017 [-0.009, +0.065]
  a4-y11s-960-s2@imgsz=960__val__cls       > a4-y26s-960-s1@imgsz=960__val__cls        90.9%   Δ +0.030 [-0.010, +0.092]
  a4-y11s-960-s2@imgsz=960__val__cls       > a4-y11n-960-s1@imgsz=960__val__cls        78.1%   Δ +0.022 [-0.021, +0.102]
  a4-y11s-960-s2@imgsz=960__val__cls       > a4-y11n-960-s2@imgsz=960__val__cls        75.3%   Δ +0.025 [-0.029, +0.100]
  a4-y11s-960-s2@imgsz=960__val__cls       > a4-y26n-960-s1@imgsz=960__val__cls        83.0%   Δ +0.024 [-0.010, +0.074]
  a4-y11s-960-s2@imgsz=960__val__cls       > rfdetr_seg_nano_mix_v4__val__cls          98.9%   Δ +0.058 [+0.007, +0.146]
  rfdetr_seg_large_shark_tank_v4__val__cls > a4-y11s-960-s1@imgsz=960__val__cls        51.9%   Δ -0.005 [-0.086, +0.049]
  rfdetr_seg_large_shark_tank_v4__val__cls > a4-y26n-960-s2@imgsz=960__val__cls        60.3%   Δ +0.003 [-0.069, +0.068]
  rfdetr_seg_large_shark_tank_v4__val__cls > a4-y26s-960-s1@imgsz=960__val__cls        78.7%   Δ +0.016 [-0.040, +0.067]
  rfdetr_seg_large_shark_tank_v4__val__cls > a4-y11n-960-s1@imgsz=960__val__cls        58.9%   Δ +0.009 [-0.086, +0.085]
  rfdetr_seg_large_shark_tank_v4__val__cls > a4-y11n-960-s2@imgsz=960__val__cls        58.5%   Δ +0.011 [-0.091, +0.101]
  rfdetr_seg_large_shark_tank_v4__val__cls > a4-y26n-960-s1@imgsz=960__val__cls        67.4%   Δ +0.010 [-0.083, +0.073]
  rfdetr_seg_large_shark_tank_v4__val__cls > rfdetr_seg_nano_mix_v4__val__cls          99.5%   Δ +0.044 [+0.009, +0.101]
  a4-y11s-960-s1@imgsz=960__val__cls       > a4-y26n-960-s2@imgsz=960__val__cls        69.8%   Δ +0.008 [-0.034, +0.064]
  a4-y11s-960-s1@imgsz=960__val__cls       > a4-y26s-960-s1@imgsz=960__val__cls        89.7%   Δ +0.021 [-0.005, +0.074]
  a4-y11s-960-s1@imgsz=960__val__cls       > a4-y11n-960-s1@imgsz=960__val__cls        71.5%   Δ +0.014 [-0.024, +0.081]
  a4-y11s-960-s1@imgsz=960__val__cls       > a4-y11n-960-s2@imgsz=960__val__cls        67.7%   Δ +0.016 [-0.029, +0.093]
  a4-y11s-960-s1@imgsz=960__val__cls       > a4-y26n-960-s1@imgsz=960__val__cls        91.4%   Δ +0.015 [-0.007, +0.061]
  a4-y11s-960-s1@imgsz=960__val__cls       > rfdetr_seg_nano_mix_v4__val__cls          94.6%   Δ +0.049 [-0.013, +0.150]
  a4-y26n-960-s2@imgsz=960__val__cls       > a4-y26s-960-s1@imgsz=960__val__cls        69.9%   Δ +0.012 [-0.026, +0.072]
  a4-y26n-960-s2@imgsz=960__val__cls       > a4-y11n-960-s1@imgsz=960__val__cls        59.2%   Δ +0.005 [-0.032, +0.042]
  a4-y26n-960-s2@imgsz=960__val__cls       > a4-y11n-960-s2@imgsz=960__val__cls        59.2%   Δ +0.008 [-0.039, +0.054]
  a4-y26n-960-s2@imgsz=960__val__cls       > a4-y26n-960-s1@imgsz=960__val__cls        66.8%   Δ +0.006 [-0.020, +0.036]
  a4-y26n-960-s2@imgsz=960__val__cls       > rfdetr_seg_nano_mix_v4__val__cls          91.3%   Δ +0.041 [-0.019, +0.129]
  a4-y26s-960-s1@imgsz=960__val__cls       > a4-y11n-960-s1@imgsz=960__val__cls        43.7%   Δ -0.007 [-0.078, +0.036]
  a4-y26s-960-s1@imgsz=960__val__cls       > a4-y11n-960-s2@imgsz=960__val__cls        46.7%   Δ -0.005 [-0.083, +0.054]
  a4-y26s-960-s1@imgsz=960__val__cls       > a4-y26n-960-s1@imgsz=960__val__cls        50.8%   Δ -0.006 [-0.065, +0.025]
  a4-y26s-960-s1@imgsz=960__val__cls       > rfdetr_seg_nano_mix_v4__val__cls          83.5%   Δ +0.028 [-0.027, +0.111]
  a4-y11n-960-s1@imgsz=960__val__cls       > a4-y11n-960-s2@imgsz=960__val__cls        60.6%   Δ +0.002 [-0.025, +0.029]
  a4-y11n-960-s1@imgsz=960__val__cls       > a4-y26n-960-s1@imgsz=960__val__cls        56.7%   Δ +0.001 [-0.034, +0.031]
  a4-y11n-960-s1@imgsz=960__val__cls       > rfdetr_seg_nano_mix_v4__val__cls          81.6%   Δ +0.035 [-0.040, +0.155]
  a4-y11n-960-s2@imgsz=960__val__cls       > a4-y26n-960-s1@imgsz=960__val__cls        52.7%   Δ -0.001 [-0.045, +0.034]
  a4-y11n-960-s2@imgsz=960__val__cls       > rfdetr_seg_nano_mix_v4__val__cls          77.0%   Δ +0.033 [-0.054, +0.164]
  a4-y26n-960-s1@imgsz=960__val__cls       > rfdetr_seg_nano_mix_v4__val__cls          82.0%   Δ +0.034 [-0.029, +0.136]
```

#### test: bootstrap, fish (class-agnostic) AP

```
5 videos, 56 frames, 1000 two-level resamples, area=all

model                                                          AP  95% CI
a4-y11s-960-s1@imgsz=960__test__agn                         0.505  [0.430, 0.593]
rfdetr_seg_large_shark_tank_v4__test__agn                   0.503  [0.404, 0.630]
a4-y11s-960-s2@imgsz=960__test__agn                         0.488  [0.429, 0.551]
a4-y26n-960-s2@imgsz=960__test__agn                         0.473  [0.410, 0.544]
a4-y26n-960-s1@imgsz=960__test__agn                         0.472  [0.400, 0.564]
a4-y11n-960-s2@imgsz=960__test__agn                         0.470  [0.402, 0.546]
a4-y11n-960-s1@imgsz=960__test__agn                         0.467  [0.390, 0.555]
rfdetr_seg_small_mix_v4__test__agn                          0.452  [0.352, 0.586]
a4-y26s-960-s1@imgsz=960__test__agn                         0.448  [0.406, 0.490]
rfdetr_seg_nano_mix_v4__test__agn                           0.425  [0.318, 0.563]

pairwise (row beats column in % of resamples; mean AP difference)
  a4-y11s-960-s1@imgsz=960__test__agn      > rfdetr_seg_large_shark_tank_v4__test__ag  49.4%   Δ -0.001 [-0.054, +0.051]
  a4-y11s-960-s1@imgsz=960__test__agn      > a4-y11s-960-s2@imgsz=960__test__agn       81.7%   Δ +0.018 [-0.013, +0.052]
  a4-y11s-960-s1@imgsz=960__test__agn      > a4-y26n-960-s2@imgsz=960__test__agn       94.9%   Δ +0.031 [-0.006, +0.065]
  a4-y11s-960-s1@imgsz=960__test__agn      > a4-y26n-960-s1@imgsz=960__test__agn       95.1%   Δ +0.030 [-0.014, +0.061]
  a4-y11s-960-s1@imgsz=960__test__agn      > a4-y11n-960-s2@imgsz=960__test__agn       99.7%   Δ +0.034 [+0.009, +0.059]
  a4-y11s-960-s1@imgsz=960__test__agn      > a4-y11n-960-s1@imgsz=960__test__agn       98.2%   Δ +0.036 [+0.004, +0.065]
  a4-y11s-960-s1@imgsz=960__test__agn      > rfdetr_seg_small_mix_v4__test__agn        93.4%   Δ +0.048 [-0.017, +0.102]
  a4-y11s-960-s1@imgsz=960__test__agn      > a4-y26s-960-s1@imgsz=960__test__agn       96.8%   Δ +0.059 [-0.001, +0.140]
  a4-y11s-960-s1@imgsz=960__test__agn      > rfdetr_seg_nano_mix_v4__test__agn         99.1%   Δ +0.076 [+0.011, +0.127]
  rfdetr_seg_large_shark_tank_v4__test__ag > a4-y11s-960-s2@imgsz=960__test__agn       67.7%   Δ +0.018 [-0.045, +0.095]
  rfdetr_seg_large_shark_tank_v4__test__ag > a4-y26n-960-s2@imgsz=960__test__agn       83.0%   Δ +0.031 [-0.024, +0.097]
  rfdetr_seg_large_shark_tank_v4__test__ag > a4-y26n-960-s1@imgsz=960__test__agn       90.5%   Δ +0.031 [-0.008, +0.075]
  rfdetr_seg_large_shark_tank_v4__test__ag > a4-y11n-960-s2@imgsz=960__test__agn       90.8%   Δ +0.035 [-0.015, +0.089]
  rfdetr_seg_large_shark_tank_v4__test__ag > a4-y11n-960-s1@imgsz=960__test__agn       96.3%   Δ +0.037 [-0.004, +0.081]
  rfdetr_seg_large_shark_tank_v4__test__ag > rfdetr_seg_small_mix_v4__test__agn        99.9%   Δ +0.048 [+0.021, +0.069]
  rfdetr_seg_large_shark_tank_v4__test__ag > a4-y26s-960-s1@imgsz=960__test__agn       82.3%   Δ +0.059 [-0.042, +0.185]
  rfdetr_seg_large_shark_tank_v4__test__ag > rfdetr_seg_nano_mix_v4__test__agn        100.0%   Δ +0.076 [+0.049, +0.108]
  a4-y11s-960-s2@imgsz=960__test__agn      > a4-y26n-960-s2@imgsz=960__test__agn       89.4%   Δ +0.013 [-0.010, +0.036]
  a4-y11s-960-s2@imgsz=960__test__agn      > a4-y26n-960-s1@imgsz=960__test__agn       74.1%   Δ +0.013 [-0.034, +0.047]
  a4-y11s-960-s2@imgsz=960__test__agn      > a4-y11n-960-s2@imgsz=960__test__agn       89.5%   Δ +0.017 [-0.012, +0.042]
  a4-y11s-960-s2@imgsz=960__test__agn      > a4-y11n-960-s1@imgsz=960__test__agn       84.1%   Δ +0.019 [-0.020, +0.054]
  a4-y11s-960-s2@imgsz=960__test__agn      > rfdetr_seg_small_mix_v4__test__agn        78.8%   Δ +0.030 [-0.055, +0.095]
  a4-y11s-960-s2@imgsz=960__test__agn      > a4-y26s-960-s1@imgsz=960__test__agn       97.0%   Δ +0.041 [-0.001, +0.093]
  a4-y11s-960-s2@imgsz=960__test__agn      > rfdetr_seg_nano_mix_v4__test__agn         90.8%   Δ +0.058 [-0.031, +0.128]
  a4-y26n-960-s2@imgsz=960__test__agn      > a4-y26n-960-s1@imgsz=960__test__agn       51.8%   Δ -0.001 [-0.029, +0.022]
  a4-y26n-960-s2@imgsz=960__test__agn      > a4-y11n-960-s2@imgsz=960__test__agn       62.4%   Δ +0.003 [-0.018, +0.025]
  a4-y26n-960-s2@imgsz=960__test__agn      > a4-y11n-960-s1@imgsz=960__test__agn       66.0%   Δ +0.006 [-0.020, +0.031]
  a4-y26n-960-s2@imgsz=960__test__agn      > rfdetr_seg_small_mix_v4__test__agn        71.1%   Δ +0.017 [-0.057, +0.072]
  a4-y26n-960-s2@imgsz=960__test__agn      > a4-y26s-960-s1@imgsz=960__test__agn       80.4%   Δ +0.028 [-0.026, +0.091]
  a4-y26n-960-s2@imgsz=960__test__agn      > rfdetr_seg_nano_mix_v4__test__agn         87.9%   Δ +0.045 [-0.035, +0.108]
  a4-y26n-960-s1@imgsz=960__test__agn      > a4-y11n-960-s2@imgsz=960__test__agn       60.0%   Δ +0.004 [-0.017, +0.033]
  a4-y26n-960-s1@imgsz=960__test__agn      > a4-y11n-960-s1@imgsz=960__test__agn       76.4%   Δ +0.006 [-0.008, +0.025]
  a4-y26n-960-s1@imgsz=960__test__agn      > rfdetr_seg_small_mix_v4__test__agn        78.5%   Δ +0.017 [-0.034, +0.056]
  a4-y26n-960-s1@imgsz=960__test__agn      > a4-y26s-960-s1@imgsz=960__test__agn       74.2%   Δ +0.028 [-0.041, +0.117]
  a4-y26n-960-s1@imgsz=960__test__agn      > rfdetr_seg_nano_mix_v4__test__agn         94.4%   Δ +0.045 [-0.010, +0.090]
  a4-y11n-960-s2@imgsz=960__test__agn      > a4-y11n-960-s1@imgsz=960__test__agn       63.3%   Δ +0.002 [-0.017, +0.019]
  a4-y11n-960-s2@imgsz=960__test__agn      > rfdetr_seg_small_mix_v4__test__agn        69.7%   Δ +0.014 [-0.050, +0.063]
  a4-y11n-960-s2@imgsz=960__test__agn      > a4-y26s-960-s1@imgsz=960__test__agn       73.7%   Δ +0.024 [-0.033, +0.097]
  a4-y11n-960-s2@imgsz=960__test__agn      > rfdetr_seg_nano_mix_v4__test__agn         89.2%   Δ +0.041 [-0.024, +0.097]
  a4-y11n-960-s1@imgsz=960__test__agn      > rfdetr_seg_small_mix_v4__test__agn        71.3%   Δ +0.011 [-0.042, +0.051]
  a4-y11n-960-s1@imgsz=960__test__agn      > a4-y26s-960-s1@imgsz=960__test__agn       68.3%   Δ +0.022 [-0.047, +0.107]
  a4-y11n-960-s1@imgsz=960__test__agn      > rfdetr_seg_nano_mix_v4__test__agn         91.6%   Δ +0.039 [-0.018, +0.087]
  rfdetr_seg_small_mix_v4__test__agn       > a4-y26s-960-s1@imgsz=960__test__agn       53.3%   Δ +0.011 [-0.090, +0.146]
  rfdetr_seg_small_mix_v4__test__agn       > rfdetr_seg_nano_mix_v4__test__agn         97.3%   Δ +0.028 [-0.000, +0.059]
  a4-y26s-960-s1@imgsz=960__test__agn      > rfdetr_seg_nano_mix_v4__test__agn         62.3%   Δ +0.017 [-0.121, +0.120]
```

#### test: bootstrap, species AP

```
5 videos, 56 frames, 1000 two-level resamples, area=all

model                                                          AP  95% CI
rfdetr_seg_large_shark_tank_v4__test__cls                   0.365  [0.299, 0.493]
a4-y11s-960-s1@imgsz=960__test__cls                         0.349  [0.282, 0.475]
rfdetr_seg_small_mix_v4__test__cls                          0.343  [0.256, 0.477]
a4-y26n-960-s2@imgsz=960__test__cls                         0.335  [0.268, 0.466]
a4-y26n-960-s1@imgsz=960__test__cls                         0.335  [0.264, 0.458]
a4-y11s-960-s2@imgsz=960__test__cls                         0.329  [0.283, 0.439]
rfdetr_seg_nano_mix_v4__test__cls                           0.327  [0.253, 0.448]
a4-y11n-960-s1@imgsz=960__test__cls                         0.324  [0.265, 0.452]
a4-y11n-960-s2@imgsz=960__test__cls                         0.317  [0.271, 0.432]
a4-y26s-960-s1@imgsz=960__test__cls                         0.301  [0.275, 0.402]

pairwise (row beats column in % of resamples; mean AP difference)
  rfdetr_seg_large_shark_tank_v4__test__cl > a4-y11s-960-s1@imgsz=960__test__cls       87.5%   Δ +0.022 [-0.017, +0.062]
  rfdetr_seg_large_shark_tank_v4__test__cl > rfdetr_seg_small_mix_v4__test__cls        88.1%   Δ +0.026 [-0.020, +0.084]
  rfdetr_seg_large_shark_tank_v4__test__cl > a4-y26n-960-s2@imgsz=960__test__cls       94.6%   Δ +0.031 [-0.007, +0.071]
  rfdetr_seg_large_shark_tank_v4__test__cl > a4-y26n-960-s1@imgsz=960__test__cls       97.6%   Δ +0.036 [+0.000, +0.080]
  rfdetr_seg_large_shark_tank_v4__test__cl > a4-y11s-960-s2@imgsz=960__test__cls       95.6%   Δ +0.043 [-0.006, +0.092]
  rfdetr_seg_large_shark_tank_v4__test__cl > rfdetr_seg_nano_mix_v4__test__cls         98.5%   Δ +0.045 [+0.007, +0.098]
  rfdetr_seg_large_shark_tank_v4__test__cl > a4-y11n-960-s1@imgsz=960__test__cls       96.2%   Δ +0.041 [-0.007, +0.090]
  rfdetr_seg_large_shark_tank_v4__test__cl > a4-y11n-960-s2@imgsz=960__test__cls       98.6%   Δ +0.053 [+0.011, +0.094]
  rfdetr_seg_large_shark_tank_v4__test__cl > a4-y26s-960-s1@imgsz=960__test__cls       98.0%   Δ +0.068 [+0.004, +0.119]
  a4-y11s-960-s1@imgsz=960__test__cls      > rfdetr_seg_small_mix_v4__test__cls        57.9%   Δ +0.004 [-0.054, +0.058]
  a4-y11s-960-s1@imgsz=960__test__cls      > a4-y26n-960-s2@imgsz=960__test__cls       67.9%   Δ +0.010 [-0.034, +0.056]
  a4-y11s-960-s1@imgsz=960__test__cls      > a4-y26n-960-s1@imgsz=960__test__cls       76.6%   Δ +0.014 [-0.020, +0.058]
  a4-y11s-960-s1@imgsz=960__test__cls      > a4-y11s-960-s2@imgsz=960__test__cls       92.5%   Δ +0.022 [-0.011, +0.055]
  a4-y11s-960-s1@imgsz=960__test__cls      > rfdetr_seg_nano_mix_v4__test__cls         83.3%   Δ +0.023 [-0.023, +0.075]
  a4-y11s-960-s1@imgsz=960__test__cls      > a4-y11n-960-s1@imgsz=960__test__cls       84.7%   Δ +0.020 [-0.035, +0.066]
  a4-y11s-960-s1@imgsz=960__test__cls      > a4-y11n-960-s2@imgsz=960__test__cls       96.4%   Δ +0.031 [-0.006, +0.066]
  a4-y11s-960-s1@imgsz=960__test__cls      > a4-y26s-960-s1@imgsz=960__test__cls       92.3%   Δ +0.046 [-0.017, +0.098]
  rfdetr_seg_small_mix_v4__test__cls       > a4-y26n-960-s2@imgsz=960__test__cls       56.8%   Δ +0.006 [-0.045, +0.065]
  rfdetr_seg_small_mix_v4__test__cls       > a4-y26n-960-s1@imgsz=960__test__cls       64.5%   Δ +0.010 [-0.031, +0.062]
  rfdetr_seg_small_mix_v4__test__cls       > a4-y11s-960-s2@imgsz=960__test__cls       68.6%   Δ +0.017 [-0.053, +0.090]
  rfdetr_seg_small_mix_v4__test__cls       > rfdetr_seg_nano_mix_v4__test__cls         89.7%   Δ +0.019 [-0.010, +0.057]
  rfdetr_seg_small_mix_v4__test__cls       > a4-y11n-960-s1@imgsz=960__test__cls       75.2%   Δ +0.015 [-0.027, +0.064]
  rfdetr_seg_small_mix_v4__test__cls       > a4-y11n-960-s2@imgsz=960__test__cls       87.1%   Δ +0.027 [-0.024, +0.077]
  rfdetr_seg_small_mix_v4__test__cls       > a4-y26s-960-s1@imgsz=960__test__cls       86.7%   Δ +0.042 [-0.039, +0.114]
  a4-y26n-960-s2@imgsz=960__test__cls      > a4-y26n-960-s1@imgsz=960__test__cls       59.6%   Δ +0.004 [-0.024, +0.036]
  a4-y26n-960-s2@imgsz=960__test__cls      > a4-y11s-960-s2@imgsz=960__test__cls       66.8%   Δ +0.012 [-0.046, +0.072]
  a4-y26n-960-s2@imgsz=960__test__cls      > rfdetr_seg_nano_mix_v4__test__cls         72.0%   Δ +0.014 [-0.036, +0.064]
  a4-y26n-960-s2@imgsz=960__test__cls      > a4-y11n-960-s1@imgsz=960__test__cls       68.7%   Δ +0.010 [-0.038, +0.051]
  a4-y26n-960-s2@imgsz=960__test__cls      > a4-y11n-960-s2@imgsz=960__test__cls       86.1%   Δ +0.021 [-0.022, +0.059]
  a4-y26n-960-s2@imgsz=960__test__cls      > a4-y26s-960-s1@imgsz=960__test__cls       89.9%   Δ +0.037 [-0.026, +0.087]
  a4-y26n-960-s1@imgsz=960__test__cls      > a4-y11s-960-s2@imgsz=960__test__cls       62.9%   Δ +0.008 [-0.051, +0.056]
  a4-y26n-960-s1@imgsz=960__test__cls      > rfdetr_seg_nano_mix_v4__test__cls         70.0%   Δ +0.009 [-0.033, +0.045]
  a4-y26n-960-s1@imgsz=960__test__cls      > a4-y11n-960-s1@imgsz=960__test__cls       67.3%   Δ +0.006 [-0.037, +0.037]
  a4-y26n-960-s1@imgsz=960__test__cls      > a4-y11n-960-s2@imgsz=960__test__cls       85.0%   Δ +0.017 [-0.022, +0.045]
  a4-y26n-960-s1@imgsz=960__test__cls      > a4-y26s-960-s1@imgsz=960__test__cls       82.2%   Δ +0.032 [-0.037, +0.086]
  a4-y11s-960-s2@imgsz=960__test__cls      > rfdetr_seg_nano_mix_v4__test__cls         50.3%   Δ +0.002 [-0.054, +0.072]
  a4-y11s-960-s2@imgsz=960__test__cls      > a4-y11n-960-s1@imgsz=960__test__cls       46.4%   Δ -0.002 [-0.059, +0.058]
  a4-y11s-960-s2@imgsz=960__test__cls      > a4-y11n-960-s2@imgsz=960__test__cls       66.9%   Δ +0.009 [-0.039, +0.055]
  a4-y11s-960-s2@imgsz=960__test__cls      > a4-y26s-960-s1@imgsz=960__test__cls       80.6%   Δ +0.025 [-0.035, +0.075]
  rfdetr_seg_nano_mix_v4__test__cls        > a4-y11n-960-s1@imgsz=960__test__cls       40.5%   Δ -0.004 [-0.039, +0.032]
  rfdetr_seg_nano_mix_v4__test__cls        > a4-y11n-960-s2@imgsz=960__test__cls       66.3%   Δ +0.008 [-0.035, +0.046]
  rfdetr_seg_nano_mix_v4__test__cls        > a4-y26s-960-s1@imgsz=960__test__cls       75.2%   Δ +0.023 [-0.048, +0.088]
  a4-y11n-960-s1@imgsz=960__test__cls      > a4-y11n-960-s2@imgsz=960__test__cls       79.5%   Δ +0.011 [-0.020, +0.042]
  a4-y11n-960-s1@imgsz=960__test__cls      > a4-y26s-960-s1@imgsz=960__test__cls       81.5%   Δ +0.027 [-0.037, +0.081]
  a4-y11n-960-s2@imgsz=960__test__cls      > a4-y26s-960-s1@imgsz=960__test__cls       71.6%   Δ +0.016 [-0.036, +0.066]
```

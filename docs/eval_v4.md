### test — 56 images, 762 fish (42% small)

| model | fish AP | fish AP50 | fish AR100 | fish AP_small | species mAP | species mAP50 | ms/img* |
|---|---|---|---|---|---|---|---|
| v3-y11n-640-real | 0.320 | 0.533 | 0.505 | 0.190 | 0.220 | 0.333 | 84.0 |
| v3-y11n-640-s2 | 0.416 | 0.656 | 0.560 | 0.257 | 0.301 | 0.436 | 35.8 |
| v3-y11n-960-s2@imgsz=960 | 0.462 | 0.689 | 0.623 | 0.330 | 0.321 | 0.454 | 64.8 |
| rfdetr_seg_medium_shark_tank_v3 | 0.485 | 0.738 | 0.624 | 0.325 | 0.360 | 0.504 | 96.5 |
| rfdetr_seg_medium_shark_tank_v3@tiles=2x2 | 0.552 | 0.795 | 0.699 | 0.450 | 0.377 | 0.520 | 334.6 |

*ms/img: this machine, eval process (GPU if --device), not a deployment latency; use eval/bench_latency.py for that.

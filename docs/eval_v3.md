### test — 56 images, 762 fish (43% small)

| model | fish AP | fish AP50 | fish AR100 | fish AP_small | species mAP | species mAP50 | ms/img* |
|---|---|---|---|---|---|---|---|
| v3-y11n-640-real | 0.293 | 0.494 | 0.474 | 0.171 | 0.189 | 0.291 | 86.0 |
| v3-y11n-640-s1 | 0.375 | 0.611 | 0.523 | 0.209 | 0.255 | 0.374 | 41.1 |
| v3-y11n-640-s2 | 0.385 | 0.614 | 0.525 | 0.228 | 0.262 | 0.380 | 34.4 |
| rfdetr_seg_medium_shark_tank_v3 | 0.462 | 0.714 | 0.602 | 0.294 | 0.332 | 0.473 | 261.9 |
| rfdetr_seg_medium_shark_tank_v3@tiles=2x2 | 0.529 | 0.768 | 0.678 | 0.419 | 0.347 | 0.476 | 329.6 |

*ms/img: this machine, eval process (GPU if --device), not a deployment latency; use eval/bench_latency.py for that.

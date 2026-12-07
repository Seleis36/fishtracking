#!/usr/bin/env bash
# After train/pipeline_arch_v4.sh: score stage 1 AND stage 2 of every student on val and test.
# Stage 2 (real-only fine-tune) did not improve val mAP for y11n at 960 (val curve is noise-level, 0.22-0.24),
# so the stage is chosen per architecture on val, then reported on test.
set -uo pipefail
cd "$(dirname "$0")/.."
export HSA_ENABLE_DXG_DETECTION=1 HSA_OVERRIDE_GFX_VERSION=10.3.0 ROCPROFILER_REGISTER_ENABLED=0 HSA_ENABLE_SDMA=0
export LD_LIBRARY_PATH="$HOME/rocdxg-patched/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
PY=.venv-rocm/bin/python
while [ -d /proc/${WAIT_PID:-0} ]; do sleep 60; done
M=()
for t in y11n y11s y26n y26s y11m; do for s in s1 s2; do
  f=runs/train/a4-$t-960-$s/weights/best.pt; [ -f "$f" ] && M+=("$f@imgsz=960"); done; done
for t in rfn:seg_nano rfs:seg_small; do
  f=runs/rfdetr/a4-${t%%:*}-s1/rfdetr_${t##*:}_mix_v4.pt; [ -f "${f%.pt}.yaml" ] && M+=("$f")
  f=runs/rfdetr/a4-${t%%:*}-s2/rfdetr_${t##*:}_shark_tank_v4.pt; [ -f "${f%.pt}.yaml" ] && M+=("$f")
done
M+=(runs/rfdetr/seg_l_v4/rfdetr_seg_large_shark_tank_v4.pt)
echo "[$(date '+%m-%d %T')] scoring ${#M[@]} models on val + test"
$PY eval/compare_models.py --data datasets/shark_tank_v4/data.yaml --splits val test --device 0 --cache runs/eval_arch_v4 \
    --bootstrap 1000 --out docs/eval_arch_v4_s1s2.md --models "${M[@]}"
echo "[$(date '+%m-%d %T')] done"

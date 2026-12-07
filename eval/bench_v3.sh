#!/usr/bin/env bash
# Tracking proxies + CPU latency for the shark_tank_v3 models, on clips from the held-out test sessions
# (IMG_6725 / IMG_7100 / IMG_8119: no frame of these sessions is in any training set, teacher included).
#   eval/bench_v3.sh            → runs/track_v3/*.parquet, runs/track_v3/stats.json, runs/latency_v3.json
set -uo pipefail
cd "$(dirname "$0")/.."
export HSA_ENABLE_DXG_DETECTION=1 HSA_OVERRIDE_GFX_VERSION=10.3.0 ROCPROFILER_REGISTER_ENABLED=0 HSA_ENABLE_SDMA=0
export LD_LIBRARY_PATH="$HOME/rocdxg-patched/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
GPU=.venv-rocm/bin/python
CPU=.venv/bin/python
V="data/new_fish_data/Vidéos/requins"
CLIPS=(IMG_8117.MOV IMG_7101.MOV IMG_6727.MOV)
declare -A MODELS=(
  [y11n_real]=runs/train/v3-y11n-640-real/weights/best.pt
  [y11n_s1]=runs/train/v3-y11n-640-s1/weights/best.pt
  [y11n_s2]=runs/train/v3-y11n-640-s2/weights/best.pt
  [teacher]=runs/rfdetr/seg_m_v3/rfdetr_seg_medium_shark_tank_v3.pt
)
mkdir -p runs/track_v3
for clip in "${CLIPS[@]}"; do
  for tag in "${!MODELS[@]}"; do
    out="runs/track_v3/${clip%.*}_${tag}.parquet"
    [ -f "$out" ] && continue
    echo "[$(date +%T)] track $clip $tag"
    $GPU run.py --source "$V/$clip" --model "${MODELS[$tag]}" --stride 2 --tracks "$out" \
        --summary "${out%.parquet}.json" > "${out%.parquet}.log" 2>&1 || echo "  failed: ${out%.parquet}.log"
  done
done
$CPU eval/track_stats.py runs/track_v3/*.parquet --json runs/track_v3/stats.json > runs/track_v3/stats.txt 2>&1
# CPU latency (the Pi has no GPU): YOLO students at 640 and the teacher
$CPU eval/bench_latency.py --models runs/train/v3-y11n-640-real/weights/best.pt runs/train/v3-y11n-640-s2/weights/best.pt \
    runs/rfdetr/seg_m_v3/rfdetr_seg_medium_shark_tank_v3.pt --source "$V/IMG_8117.MOV" --n 60 \
    --json runs/latency_v3.json > runs/latency_v3.txt 2>&1
echo "[$(date +%T)] bench done"

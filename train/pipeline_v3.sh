#!/usr/bin/env bash
# Distillation pipeline on shark_tank_v3 (test = sessions IMG_6725, IMG_7100, IMG_8119; nothing from them is
# used by the teacher, the pseudo-labels or the students). Run after the teacher (train/train_rfdetr_rocm.sh
# --data datasets/shark_tank_v3 --out runs/rfdetr/seg_m_v3). Every step is skipped if its output exists.
#
#   1. pseudo-label the unlabelled clips with the clean teacher      ┐ together on the GPU
#   2. baseline: YOLO11n-seg @640 on the real v3 labels only          ┘
#   3. stage 1: YOLO11n-seg @640 on pseudo + real labels
#   4. stage 2: fine-tune stage 1 on the real labels only
#   5. benchmark everything on the v3 test split (eval/compare_models.py)
set -uo pipefail
cd "$(dirname "$0")/.."
export HSA_ENABLE_DXG_DETECTION=1 HSA_OVERRIDE_GFX_VERSION=10.3.0 ROCPROFILER_REGISTER_ENABLED=0 HSA_ENABLE_SDMA=0
export LD_LIBRARY_PATH="$HOME/rocdxg-patched/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
PY=.venv-rocm/bin/python
TEACHER=runs/rfdetr/seg_m_v3/rfdetr_seg_medium_shark_tank_v3.pt
DATA=datasets/shark_tank_v3/data.yaml
PL=datasets/pseudo_rfdetr_m_v3
MIX=datasets/mix_v3_pseudo/data.yaml
# AdamW at Ultralytics' own "auto" lr for 15 classes, pinned so stage 1 (more iterations → auto would pick SGD 0.01)
# trains like the baseline; stage 2 fine-tunes at a lower lr
OPT="optimizer=AdamW lr0=0.000526"
log() { echo "[$(date +%T)] $*"; }

while [ ! -f "${TEACHER%.pt}.yaml" ]; do
  pgrep -f "[t]rain_rfdetr.py" >/dev/null || { log "teacher run ended without $TEACHER"; exit 1; }
  sleep 30
done
log "teacher ready: $TEACHER"

if [ ! -f "$PL/pseudo_stats.json" ]; then
  log "pseudo-labelling → $PL"
  $PY -u tools/pseudo_label.py --teacher "$TEACHER" --videos "data/new_fish_data/Vidéos/requins/*" --data "$DATA" \
      --exclude '^IMG_(67|71|81)' --key-tiles 2x2 --out "$PL" --device cuda --force > runs/pseudo_rfdetr_m_v3.log 2>&1 &
  PL_PID=$!
fi
if [ ! -f runs/train/v3-y11n-640-real/weights/best.pt ]; then
  log "baseline (real labels only)"
  $PY -u train/train.py --recipe yolo11n-seg --data "$DATA" --device 0 --workers 6 --name v3-y11n-640-real --no-eval \
      --set $OPT > runs/train_v3-y11n-640-real.log 2>&1
fi
[ -n "${PL_PID:-}" ] && wait "$PL_PID"
[ -f "$PL/pseudo_stats.json" ] || { log "pseudo-labelling failed, see runs/pseudo_rfdetr_m_v3.log"; exit 1; }
log "pseudo-labels: $(ls $PL/train/images | wc -l) images"

mkdir -p "$(dirname $MIX)"
cat > "$MIX" <<EOF
# stage 1: clean RF-DETR-Seg-M (runs/rfdetr/seg_m_v3) pseudo-labels + real shark_tank_v3 train
path: $(pwd)/datasets/shark_tank_v3
train:
- $(pwd)/$PL/train/images
- $(pwd)/datasets/shark_tank_v3/train/images
val: val/images
test: test/images
EOF
$PY -c "import yaml;d=yaml.safe_load(open('$DATA'));print(yaml.safe_dump({'names':d['names']},allow_unicode=True))" >> "$MIX"

if [ ! -f runs/train/v3-y11n-640-s1/weights/best.pt ]; then
  log "stage 1 (pseudo + real)"
  $PY -u train/train.py --recipe yolo11n-seg --data "$MIX" --device 0 --workers 6 --name v3-y11n-640-s1 --no-eval \
      --epochs 80 --patience 25 --set $OPT > runs/train_v3-y11n-640-s1.log 2>&1
fi
if [ ! -f runs/train/v3-y11n-640-s2/weights/best.pt ]; then
  log "stage 2 (fine-tune on real)"
  $PY -u train/train.py --recipe yolo11n-seg --data "$DATA" --device 0 --workers 6 --name v3-y11n-640-s2 --no-eval \
      --weights runs/train/v3-y11n-640-s1/weights/best.pt --epochs 60 --patience 20 \
      --set optimizer=AdamW lr0=0.0002 warmup_epochs=1 > runs/train_v3-y11n-640-s2.log 2>&1
fi

log "benchmark"
$PY eval/compare_models.py --data "$DATA" --splits test --device 0 --cache runs/eval_v3 --out docs/eval_v3.md \
    --models runs/train/v3-y11n-640-real/weights/best.pt runs/train/v3-y11n-640-s1/weights/best.pt \
             runs/train/v3-y11n-640-s2/weights/best.pt "$TEACHER" "${TEACHER}@tiles=2x2" \
    > runs/eval_v3.log 2>&1
log "done"

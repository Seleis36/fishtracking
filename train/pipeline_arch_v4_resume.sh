#!/usr/bin/env bash
# Restart train/pipeline_arch_v4.sh after the PC was switched off, without losing more than one epoch.
#   * a YOLO run is finished when weights/last.pt has epoch == -1 (Ultralytics strips it at the end);
#     otherwise it is resumed from last.pt (saved every epoch) — the original script's best.pt check
#     would wrongly treat an interrupted run as done;
#   * an RF-DETR run is finished when its .yaml sidecar exists; otherwise it resumes from last.ckpt.
# Then the benchmark, latency, and train/eval_arch_v4_s1s2.sh. Run:  setsid nohup train/pipeline_arch_v4_resume.sh \
#     >> runs/pipeline_arch_v4.log 2>&1 < /dev/null &
# Architecture comparison on shark_tank_v4 (test = sessions IMG_6725, IMG_7100, IMG_8119; never trained on).
#   0. wait for the RF-DETR-Seg Large teacher (runs/rfdetr/seg_l_v4)
#   1. pick the teacher (Medium v3 vs Large v4, both + 2x2 tiles) on the *val* split, by fish AP
#   2. pseudo-labels with that teacher (reuse datasets/pseudo_rfdetr_m_v3 if Medium wins)
#   3. datasets/mix_v4 = pseudo + real train (symlinks), val/test = v4
#   4. every student: stage 1 on mix_v4, stage 2 fine-tune on real v4 (YOLO at 960, RF-DETR at its resolution)
#   5. docs/eval_arch_v4.md: AP + two-level bootstrap on the v4 test; runs/latency_arch_v4/*.txt
# Steps are skipped when their output exists, so the script can be re-run after an interruption.
set -uo pipefail
cd "$(dirname "$0")/.."
export HSA_ENABLE_DXG_DETECTION=1 HSA_OVERRIDE_GFX_VERSION=10.3.0 ROCPROFILER_REGISTER_ENABLED=0 HSA_ENABLE_SDMA=0
export LD_LIBRARY_PATH="$HOME/rocdxg-patched/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
PY=.venv-rocm/bin/python
DATA=datasets/shark_tank_v4/data.yaml
T_M=runs/rfdetr/seg_m_v3/rfdetr_seg_medium_shark_tank_v3.pt
T_L=runs/rfdetr/seg_l_v4/rfdetr_seg_large_shark_tank_v4.pt
MIX=datasets/mix_v4
log() { echo "[$(date '+%m-%d %T')] $*"; }
pgrep -f "[p]ipeline_arch_v4.sh" >/dev/null && { log "pipeline_arch_v4.sh is still running; not starting"; exit 1; }
log "resume script started"

# ---------------------------------------------------------------- 0-1 teacher
while [ ! -f "${T_L%.pt}.yaml" ]; do
  pgrep -f "seg_l_v4" >/dev/null || { log "Large teacher run ended without ${T_L%.pt}.yaml"; exit 1; }
  sleep 60
done
log "Large teacher ready"
$PY eval/compare_models.py --data "$DATA" --splits val --device 0 --cache runs/eval_teacher_v4 \
    --out runs/eval_teacher_v4/val.md --models "$T_M" "$T_M@tiles=2x2" "$T_L" "$T_L@tiles=2x2" > runs/eval_teacher_v4.log 2>&1
TEACHER=$($PY - <<'EOF'
import json
from pathlib import Path
c = Path("runs/eval_teacher_v4")
m = json.loads((c / "rfdetr_seg_medium_shark_tank_v3@tiles=2x2__val__agn.json").read_text())["AP"]
l = json.loads((c / "rfdetr_seg_large_shark_tank_v4@tiles=2x2__val__agn.json").read_text())["AP"]
print("large" if l > m else "medium")
EOF
)
log "teacher: $TEACHER (val fish AP with tiles, see runs/eval_teacher_v4/val.md)"

# ---------------------------------------------------------------- 2 pseudo-labels
if [ "$TEACHER" = large ]; then
  PL=datasets/pseudo_rfdetr_l_v4
  if [ ! -f "$PL/pseudo_stats.json" ]; then
    log "pseudo-labelling with Large → $PL"
    $PY -u tools/pseudo_label.py --teacher "$T_L" --videos "data/new_fish_data/Vidéos/requins/*" --data "$DATA" \
        --exclude '^IMG_(67|71|81)' --key-tiles 2x2 --out "$PL" --device cuda --force > runs/pseudo_rfdetr_l_v4.log 2>&1 \
      || { log "pseudo-labelling failed"; exit 1; }
  fi
else
  PL=datasets/pseudo_rfdetr_m_v3   # made by the Medium teacher, same exclusions (test sessions are identical in v3/v4)
fi
log "pseudo-labels: $PL ($(ls $PL/train/images | wc -l) images)"

# ---------------------------------------------------------------- 3 mixed dataset (YOLO + RF-DETR readable)
if [ ! -f "$MIX/data.yaml" ] || ! grep -q "$PL" "$MIX/source.txt" 2>/dev/null; then
  rm -rf "$MIX" && mkdir -p "$MIX/train/images" "$MIX/train/labels"
  for src in "$PL/train" datasets/shark_tank_v4/train; do
    for f in "$src"/images/*; do ln "$(realpath "$f")" "$MIX/train/images/"; done
    for f in "$src"/labels/*; do ln "$(realpath "$f")" "$MIX/train/labels/"; done
  done
  cp -al "$(realpath datasets/shark_tank_v4/val)" "$MIX/val"   # hard links: rfdetr rejects symlinks
  cp -al "$(realpath datasets/shark_tank_v4/test)" "$MIX/test"
  { echo "path: $(realpath $MIX)"; echo "train: train/images"; echo "val: val/images"; echo "test: test/images";
    $PY -c "import yaml;d=yaml.safe_load(open('$DATA'));print(yaml.safe_dump({'names':d['names']},allow_unicode=True))"; } > "$MIX/data.yaml"
  echo "$PL + datasets/shark_tank_v4/train" > "$MIX/source.txt"
fi
log "mix: $(ls $MIX/train/images | wc -l) train images"

# ---------------------------------------------------------------- 4 students
OPT="optimizer=AdamW lr0=0.000526"
FT="optimizer=AdamW lr0=0.0002 warmup_epochs=1"
yolo_done() { [ -f "$1/weights/last.pt" ] && $PY -c "import sys,torch;sys.exit(0 if torch.load('$1/weights/last.pt',map_location='cpu',weights_only=False).get('epoch')==-1 else 1)" 2>/dev/null; }
yolo_stage() {  # run_dir log -- fresh train.py args...
  local d=$1 lg=$2; shift 3
  if yolo_done "$d"; then return 0; fi
  if [ -f "$d/weights/last.pt" ]; then
    log "  resuming $d"
    $PY -u -c "from ultralytics import YOLO; YOLO('$d/weights/last.pt').train(resume=True)" >> "$lg" 2>&1 || log "  resume of $d failed"
  else
    $PY -u train/train.py "$@" > "$lg" 2>&1 || log "  $d failed"
  fi
}
yolo() {  # recipe tag batch
  local r=$1 t=$2 b=$3 d1=runs/train/a4-$2-960-s1 d2=runs/train/a4-$2-960-s2
  yolo_done $d1 || log "$t stage 1"
  yolo_stage $d1 runs/train_a4-$t-960-s1.log -- --recipe "$r" --data "$MIX/data.yaml" --device 0 --workers 6 \
      --name a4-$t-960-s1 --no-eval --imgsz 960 --batch "$b" --epochs 40 --patience 15 --set $OPT
  yolo_done $d1 || return 0
  yolo_done $d2 || log "$t stage 2"
  yolo_stage $d2 runs/train_a4-$t-960-s2.log -- --recipe "$r" --data "$DATA" --device 0 --workers 6 \
      --name a4-$t-960-s2 --no-eval --imgsz 960 --batch "$b" --weights $d1/weights/best.pt --epochs 30 --patience 10 --set $FT
}
rfdetr() {  # variant tag
  local v=$1 t=$2 stem=rfdetr_${1//-/_} o1=runs/rfdetr/a4-$2-s1 o2=runs/rfdetr/a4-$2-s2 res
  if [ ! -f $o1/${stem}_mix_v4.yaml ]; then
    res=(); [ -f $o1/last.ckpt ] && res=(--resume $o1/last.ckpt) && log "$t stage 1 (resuming)" || log "$t stage 1"
    $PY -u train/train_rfdetr.py --variant "$v" --data "$MIX" --out $o1 --epochs 20 --patience 6 "${res[@]}" \
        >> $o1.log 2>&1 || log "  $t s1 failed"
  fi
  if [ "${S2:-0}" = 1 ] && [ -f $o1/${stem}_mix_v4.pt ] && [ ! -f $o2/${stem}_shark_tank_v4.yaml ]; then
    res=(); [ -f $o2/last.ckpt ] && res=(--resume $o2/last.ckpt) && log "$t stage 2 (resuming)" || log "$t stage 2"
    $PY -u train/train_rfdetr.py --variant "$v" --data datasets/shark_tank_v4 --out $o2 --epochs 15 \
        --patience 6 --lr 5e-5 --weights $o1/${stem}_mix_v4.pt "${res[@]}" >> $o2.log 2>&1 || log "  $t s2 failed"
  fi
}
# Cut plan (user decision 2026-11-27 22:50): stage 2 lowered val mAP for all 3 finished YOLO students, YOLO26 trailed
# YOLO11 at n and s, and YOLO11m could not be told apart from YOLO11s on a 5-video test. So: YOLO26s stopped at
# epoch 21 of 40 (scored as is, "partial"), YOLO11m dropped, RF-DETR students get stage 1 only (S2=1 to re-enable).
rfdetr seg-nano rfn
rfdetr seg-small rfs

# ---------------------------------------------------------------- 5 benchmark
MODELS=()
for t in y11n y11s y26n y26s y11m; do   # stage 1 (stage 2 is scored separately by eval_arch_v4_s1s2.sh)
  [ -f runs/train/a4-$t-960-s1/weights/best.pt ] && MODELS+=("runs/train/a4-$t-960-s1/weights/best.pt@imgsz=960")
done
for t in rfn:seg_nano rfs:seg_small; do
  f=runs/rfdetr/a4-${t%%:*}-s1/rfdetr_${t##*:}_mix_v4.pt
  [ -f "${f%.pt}.yaml" ] && MODELS+=("$f")
done
MODELS+=("runs/train/v3-y11n-960-s2/weights/best.pt@imgsz=960" "$T_M" "$T_L")
log "benchmark: ${#MODELS[@]} models"
$PY eval/compare_models.py --data "$DATA" --splits test --device 0 --cache runs/eval_arch_v4 --bootstrap 1000 \
    --out docs/eval_arch_v4.md --models "${MODELS[@]}" > runs/eval_arch_v4.log 2>&1
mkdir -p runs/latency_arch_v4
for m in "${MODELS[@]}"; do
  f=${m%@*}; sz=960; [[ "$f" == *rfdetr* ]] && sz=$($PY -c "import yaml;print(yaml.safe_load(open('${f%.pt}.yaml'))['resolution'])")
  [[ "$f" == *rfdetr* ]] || sz=544x960
  tag=$(echo "$m" | tr '/@=' '___')
  $PY eval/bench_latency.py --models "$f" --imgsz "$sz" --source data/new_fish_data/Vidéos/requins/IMG_8117.MOV --n 100 \
      > runs/latency_arch_v4/gpu_$tag.txt 2>&1
  .venv/bin/python eval/bench_latency.py --models "$f" --imgsz "$sz" --source data/new_fish_data/Vidéos/requins/IMG_8117.MOV \
      --n 40 > runs/latency_arch_v4/cpu_$tag.txt 2>&1
done
log "benchmark done"
WAIT_PID=0 train/eval_arch_v4_s1s2.sh >> runs/eval_arch_v4_s1s2.log 2>&1
log "done"

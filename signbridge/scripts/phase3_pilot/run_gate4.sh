#!/usr/bin/env bash
# Gate 4 queue, one GPU job at a time: train each config, then evaluate every saved snapshot.
# Cooldown pauses between jobs and a 60 s GPU telemetry log keep sustained thermal load down.
# Usage: scripts/phase3_pilot/run_gate4.sh E0_20k E2_20k
set -u
cd "$(dirname "$0")/../.."
PY=/c/Users/Deep/anaconda3/envs/ml_cuda/python.exe
export PYTHONPATH=. OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
OUT=runs/phase3/pilot
CK=C:/Users/Deep/signbridge_local/runs/pilot
COOL_TRAIN=${COOL_TRAIN:-600}
COOL_EVAL=${COOL_EVAL:-240}
nvidia-smi --query-gpu=timestamp,temperature.gpu,power.draw,utilization.gpu,clocks.sm,memory.used \
  --format=csv -l 60 >> "$OUT/gate4_gpu_telemetry.csv" &
TELEM=$!
trap 'kill $TELEM 2>/dev/null' EXIT
IDS=()
for E in "$@"; do
  ID=$($PY -c "import json;print(json.load(open('scripts/phase3_pilot/configs/$E.json'))['exp_id'])")
  IDS+=("$ID")
  if [ -f "$CK/$ID/final.pt" ]; then echo "SKIP TRAIN $ID (final.pt exists)"; continue; fi
  echo "$(date -Is) TRAIN $ID"
  $PY -m scripts.phase3_pilot.train_pilot --config "scripts/phase3_pilot/configs/$E.json" > "$OUT/$ID.log" 2>&1 || { echo "TRAIN FAILED $ID"; continue; }
  sleep "$COOL_TRAIN"
done
for ID in "${IDS[@]}"; do
  for S in 04000 08000 12000 16000; do
    DST="$OUT/eval_${ID}_step$S"
    [ -f "$DST/report.json" ] && continue
    [ -f "$CK/$ID/step_$S.pt" ] || { echo "MISSING $ID step $S"; continue; }
    echo "$(date -Is) EVAL $ID step $S"
    $PY -m scripts.phase3_pilot.evaluate_pilot --checkpoint "$CK/$ID/step_$S.pt" --out "$DST" \
        --train runs/phase3/pilot_data/train_confirm20k.csv > "$DST.log" 2>&1 || echo "EVAL FAILED $ID $S"
    sleep "$COOL_EVAL"
  done
done
echo "$(date -Is) QUEUE_DONE"

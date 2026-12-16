#!/usr/bin/env bash
# Repeat configs with extra seeds (sequential, one GPU job at a time): run_seeds.sh "43 44" E0 E2
set -u
cd "$(dirname "$0")/../.."
PY=/c/Users/Deep/anaconda3/envs/ml_cuda/python.exe
export PYTHONPATH=.
SEEDS=$1; shift
for S in $SEEDS; do
  for E in "$@"; do
    BASE=$($PY -c "import json;print(json.load(open('scripts/phase3_pilot/configs/$E.json'))['exp_id'])")
    ID=${BASE%_s42}_s$S
    $PY -m scripts.phase3_pilot.train_pilot --config "scripts/phase3_pilot/configs/$E.json" --set seed=$S exp_id=$ID \
        out_dir=runs/phase3/pilot/$ID ckpt_dir=C:/Users/Deep/signbridge_local/runs/pilot/$ID > "runs/phase3/pilot/$ID.log" 2>&1 || { echo "TRAIN FAILED $ID"; continue; }
    $PY -m scripts.phase3_pilot.evaluate_pilot --checkpoint "C:/Users/Deep/signbridge_local/runs/pilot/$ID/final.pt" \
        --out "runs/phase3/pilot/eval_$ID" > "runs/phase3/pilot/eval_$ID.log" 2>&1 || echo "EVAL FAILED $ID"
  done
done
echo SEEDS_DONE

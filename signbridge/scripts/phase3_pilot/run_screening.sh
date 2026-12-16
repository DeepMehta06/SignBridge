#!/usr/bin/env bash
# Sequential screening queue (one GPU job at a time): evaluate E0, then train+evaluate the others.
set -u
cd "$(dirname "$0")/../.."
PY=/c/Users/Deep/anaconda3/envs/ml_cuda/python.exe
export PYTHONPATH=.
evaluate() {
  $PY -m scripts.phase3_pilot.evaluate_pilot --checkpoint "C:/Users/Deep/signbridge_local/runs/pilot/$1/final.pt" \
      --out "runs/phase3/pilot/eval_$1" > "runs/phase3/pilot/eval_$1.log" 2>&1 || echo "EVAL FAILED $1"
}
[ -f runs/phase3/pilot/eval_E0_screen5k_s42/report.json ] || evaluate E0_screen5k_s42
for E in "$@"; do
  ID=$($PY -c "import json;print(json.load(open('scripts/phase3_pilot/configs/$E.json'))['exp_id'])")
  $PY -m scripts.phase3_pilot.train_pilot --config "scripts/phase3_pilot/configs/$E.json" > "runs/phase3/pilot/$ID.log" 2>&1 || { echo "TRAIN FAILED $ID"; continue; }
  evaluate "$ID"
done
echo QUEUE_DONE

#!/usr/bin/env bash
cd "$(dirname "$0")/../.."
PY=/c/Users/Deep/anaconda3/envs/ml_cuda/python.exe
LOG=runs/phase3/pilot/after_gate4.log
echo "$(date -Is) waiting for queue pid 1114" >> $LOG
while ps -p 1114 > /dev/null 2>&1; do sleep 120; done
echo "$(date -Is) queue exited; last lines:" >> $LOG
tail -3 runs/phase3/pilot/gate4_queue.log >> $LOG
for S in 04000 08000 12000 16000; do
  A=runs/phase3/pilot/eval_E0_confirm20k_s42_step$S; B=runs/phase3/pilot/eval_E2_confirm20k_s42_step$S
  if [ -f $A/predictions.csv ] && [ -f $B/predictions.csv ]; then
    PYTHONPATH=. $PY -m scripts.phase3_pilot.analyze_chrf --a $A --b $B --out runs/phase3/pilot/chrf_E0_vs_E2_confirm20k_step$S >> $LOG 2>&1
    echo "$(date -Is) chrF step $S exit $?" >> $LOG
  else
    echo "$(date -Is) chrF step $S skipped (missing predictions)" >> $LOG
  fi
done
echo "$(date -Is) shutting down in 120 s" >> $LOG
sync
shutdown //s //t 120 //c "Gate 4 finished - shutting down"

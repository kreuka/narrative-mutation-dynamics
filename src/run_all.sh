#!/bin/bash
# Usage: run_all.sh <tau_tag>   (tau selected on the training period)
set -u
cd "$(dirname "$0")"
export HF_HOME=$HOME/soi-narrative-mutations/data/cache/hf PYTHONWARNINGS=ignore
PY=../.venv/bin/python
T=$1
L=../results/logs; mkdir -p $L
echo "start $(date)" > $L/run_all.status
$PY factors_experiments.py $T 2023-01-01 > $L/main_${T}_2023.log 2>&1; echo "main done $(date)" >> $L/run_all.status
$PY factors_ablation.py $T 2023-01-01 > $L/ablation_${T}_2023.log 2>&1; echo "ablation done $(date)" >> $L/run_all.status
for o in tau60 tau65 tau70 tau75; do
  [ "$o" = "$T" ] && continue
  $PY factors_experiments.py $o 2023-01-01 notman > $L/main_${o}_2023.log 2>&1; echo "sens $o done $(date)" >> $L/run_all.status
done
$PY factors_experiments.py $T 2022-01-01 > $L/main_${T}_2022.log 2>&1; echo "split2022 done $(date)" >> $L/run_all.status
HF_HOME=$HF_HOME $PY factors_runtime.py > $L/runtime.log 2>&1; echo "runtime done $(date)" >> $L/run_all.status
echo "ALL DONE $(date)" >> $L/run_all.status

#!/bin/bash
# usage: bash adc/submit_sweep.sh <task> <ckpt> <tag> [time] [regex]   (from repo root) -- one GPU job per config
# env (ADC_M, ADC_TLOC, ADC_EST, ...) is exported to the jobs; ADC_SBATCH=gpu_rtx.sbatch runs on the RTX nodes
TASK=$1; CKPT=$2; TAG=$3; TIME=${4:-0-04:00}; RE=${5:-.}
PY=/n/netscratch/ydu_lab/Lab/runhanhuang/cs2243-adaptive-clocks/envs/adc/bin/python
SPECS=$(ADC_LIST=1 PYTHONPATH=$PWD $PY -c "
import importlib; from adc.core import default_configs
t = importlib.import_module('adc.tasks.$TASK')
print(' '.join(f'{n}={p}' for n, _, _, p in getattr(t, 'configs', default_configs)()))")
for spec in $SPECS; do
  [[ $spec =~ $RE ]] || continue
  sbatch -J "${TASK}-${spec}" -t $TIME ${ADC_SBATCH:-gpu.sbatch} $TASK/$TAG -m adc.run_task $TASK $CKPT "${TAG}_${spec}" "$spec" | awk '{printf "%s ", $4}'
  sleep 1
done
echo

#!/bin/bash
#SBATCH -p kempner_cpu
#SBATCH -A kempner_ydu_lab
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 0-02:00
#SBATCH -J adc-cpu
#SBATCH -o /n/netscratch/ydu_lab/Lab/runhanhuang/cs2243-adaptive-clocks/outputs/logs/%x-%j.out
# usage: sbatch -J <name> cpu.sbatch <workdir under outputs> <python args...>   (run from repo root)
set -e
PY=/n/netscratch/ydu_lab/Lab/runhanhuang/cs2243-adaptive-clocks/envs/adc/bin/python
export PYTHONPATH="$SLURM_SUBMIT_DIR"
OUT=/n/netscratch/ydu_lab/Lab/runhanhuang/cs2243-adaptive-clocks/outputs/$1
mkdir -p $OUT && cd $OUT
$PY -u "${@:2}"

#!/bin/bash
#SBATCH -p gpu
#SBATCH -A ydu_lab
#SBATCH -c 8
#SBATCH --gres=gpu:1
#SBATCH --no-requeue
#SBATCH --mem=64G
#SBATCH -t 0-06:00
#SBATCH -J adc-gpu
#SBATCH -o /n/netscratch/ydu_lab/Lab/runhanhuang/cs2243-adaptive-clocks/outputs/logs/%x-%j.out
# usage: sbatch -J <name> cpu.sbatch <workdir under outputs> <python args...>   (run from repo root)
set -e
PY=/n/netscratch/ydu_lab/Lab/runhanhuang/cs2243-adaptive-clocks/envs/adc/bin/python
export PYTHONPATH="$SLURM_SUBMIT_DIR"
OUT=/n/netscratch/ydu_lab/Lab/runhanhuang/cs2243-adaptive-clocks/outputs/$1
mkdir -p $OUT && cd $OUT
nvidia-smi --query-gpu=name --format=csv,noheader
$PY -u "${@:2}"

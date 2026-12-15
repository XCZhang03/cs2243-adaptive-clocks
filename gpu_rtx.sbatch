#!/bin/bash
# RTX PRO 6000 Blackwell (sm_120) nodes: needs the CUDA 12.8 environment envs/adc128
#SBATCH -p kempner_rtx
#SBATCH -A kempner_ydu_lab
#SBATCH -c 8
#SBATCH --gres=gpu:1
#SBATCH --no-requeue
#SBATCH --mem=64G
#SBATCH -t 0-06:00
#SBATCH -J adc-rtx
#SBATCH -o /n/netscratch/ydu_lab/Lab/runhanhuang/cs2243-adaptive-clocks/outputs/logs/%x-%j.out
# usage: sbatch -J <name> cpu.sbatch <workdir under outputs> <python args...>   (run from repo root)
set -e
PY=/n/netscratch/ydu_lab/Lab/runhanhuang/cs2243-adaptive-clocks/envs/adc128/bin/python
export PYTHONPATH="$SLURM_SUBMIT_DIR"
OUT=/n/netscratch/ydu_lab/Lab/runhanhuang/cs2243-adaptive-clocks/outputs/$1
mkdir -p $OUT && cd $OUT
nvidia-smi --query-gpu=name --format=csv,noheader
$PY -u "${@:2}"

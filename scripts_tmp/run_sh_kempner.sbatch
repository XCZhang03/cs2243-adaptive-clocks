#!/bin/bash
#SBATCH -p kempner
#SBATCH -A kempner_ydu_lab
#SBATCH -c 8
#SBATCH --gres=gpu:1
#SBATCH --no-requeue
#SBATCH --mem=64G
#SBATCH -t 0-02:00
#SBATCH -o /n/netscratch/ydu_lab/Lab/runhanhuang/cs2243-adaptive-clocks/outputs/logs/%x-%j.out
set -e
export PY=/n/netscratch/ydu_lab/Lab/runhanhuang/cs2243-adaptive-clocks/envs/adc/bin/python
export PYTHONPATH="$SLURM_SUBMIT_DIR"
cd "$SLURM_SUBMIT_DIR"
bash "$1"

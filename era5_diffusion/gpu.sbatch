#!/bin/bash
#SBATCH -p gpu
#SBATCH -A ydu_lab
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 0-06:00
#SBATCH --no-requeue
#SBATCH -J adc-gpu
#SBATCH -o /n/netscratch/ydu_lab/Lab/runhanhuang/cs2243-adaptive-clocks/outputs/era5_diffusion/logs/%x-%j.out
# usage: sbatch -J <name> gpu.sbatch <workdir-under-outputs> <script.py> [args...]
set -e
PY=/n/lab_storage/ydu_lab/xczhang/miniconda3/envs/wap_env/bin/python
export ADC_CODE="$SLURM_SUBMIT_DIR"
OUT=/n/netscratch/ydu_lab/Lab/runhanhuang/cs2243-adaptive-clocks/outputs/era5_diffusion/$1
mkdir -p $OUT && cd $OUT
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
$PY -u "$ADC_CODE/$2" "${@:3}"

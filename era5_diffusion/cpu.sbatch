#!/bin/bash
#SBATCH -p kempner_cpu
#SBATCH -A kempner_ydu_lab
#SBATCH -c 24
#SBATCH --mem=64G
#SBATCH -t 0-03:00
#SBATCH -J adc-cpu
#SBATCH -o /n/netscratch/ydu_lab/Lab/runhanhuang/cs2243-adaptive-clocks/outputs/era5_diffusion/logs/%x-%j.out
# usage: sbatch -J <name> cpu.sbatch <script.py> [args...]
set -e
PY=/n/lab_storage/ydu_lab/xczhang/miniconda3/envs/wap_env/bin/python
cd "$SLURM_SUBMIT_DIR"
OUT=/n/netscratch/ydu_lab/Lab/runhanhuang/cs2243-adaptive-clocks/outputs/era5_diffusion
export ADC_CODE="$SLURM_SUBMIT_DIR"
mkdir -p $OUT/${ADC_SUB:-.} && cd $OUT/${ADC_SUB:-.}
$PY -u "$ADC_CODE/$1" "${@:2}"

#!/bin/bash
#SBATCH --job-name cs2243-era5
#SBATCH -p test
#SBATCH -c 24
#SBATCH --mem=96g
#SBATCH -t 0-04:00
#SBATCH -o /n/netscratch/ydu_lab/Lab/zhangxiangcheng/cs2243-adaptive-clocks/slurm_logs/era5_%j.out
#SBATCH -e /n/netscratch/ydu_lab/Lab/zhangxiangcheng/cs2243-adaptive-clocks/slurm_logs/era5_%j.err
set -euo pipefail
PY=/n/lab_storage/ydu_lab/xczhang/miniconda3/envs/wap_env/bin/python
export OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=/n/netscratch/ydu_lab/Lab/zhangxiangcheng/cs2243-adaptive-clocks/.cache/mpl
O=/n/netscratch/ydu_lab/Lab/zhangxiangcheng/cs2243-adaptive-clocks/outputs/era5
mkdir -p $O && cd $O
$PY /n/lab_storage/ydu_lab/xczhang/workspace/hw/cs2243-adaptive-clocks/era5/run_era5.py 6 250 ${MODE:-}

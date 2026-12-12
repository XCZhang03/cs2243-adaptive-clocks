#!/bin/bash
#SBATCH --job-name cs2243-wait
#SBATCH -p test
#SBATCH -c 16
#SBATCH --mem=32g
#SBATCH -t 0-01:00
#SBATCH -o /n/netscratch/ydu_lab/Lab/zhangxiangcheng/cs2243-adaptive-clocks/slurm_logs/wait_%j.out
#SBATCH -e /n/netscratch/ydu_lab/Lab/zhangxiangcheng/cs2243-adaptive-clocks/slurm_logs/wait_%j.err
set -euo pipefail
PY=/n/lab_storage/ydu_lab/xczhang/miniconda3/envs/wap_env/bin/python
export OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p /n/netscratch/ydu_lab/Lab/zhangxiangcheng/cs2243-adaptive-clocks/outputs/tier1_wait
cd /n/netscratch/ydu_lab/Lab/zhangxiangcheng/cs2243-adaptive-clocks/outputs/tier1_wait
$PY /n/lab_storage/ydu_lab/xczhang/workspace/hw/cs2243-adaptive-clocks/tier1/run_wait.py ${SEEDS:-10}

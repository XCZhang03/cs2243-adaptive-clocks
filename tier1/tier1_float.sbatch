#!/bin/bash
#SBATCH --job-name cs2243-float
#SBATCH -p test
#SBATCH -c 50
#SBATCH --mem=96g
#SBATCH -t 0-04:00
#SBATCH -o /n/netscratch/ydu_lab/Lab/zhangxiangcheng/cs2243-adaptive-clocks/slurm_logs/float_%j.out
#SBATCH -e /n/netscratch/ydu_lab/Lab/zhangxiangcheng/cs2243-adaptive-clocks/slurm_logs/float_%j.err
set -euo pipefail
PY=/n/lab_storage/ydu_lab/xczhang/miniconda3/envs/wap_env/bin/python
export MPLCONFIGDIR=/n/netscratch/ydu_lab/Lab/zhangxiangcheng/cs2243-adaptive-clocks/.cache/mpl OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
O=/n/netscratch/ydu_lab/Lab/zhangxiangcheng/cs2243-adaptive-clocks/outputs/tier1_float
mkdir -p $O && cd $O
C=/n/lab_storage/ydu_lab/xczhang/workspace/hw/cs2243-adaptive-clocks/tier1
$PY $C/run_float.py ${SEEDS:-10}
$PY $C/plot_float.py > summary.txt
cat summary.txt

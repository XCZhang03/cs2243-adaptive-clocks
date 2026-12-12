#!/bin/bash
#SBATCH --job-name cs2243-tier1
#SBATCH -p test
#SBATCH -c 16
#SBATCH --mem=32g
#SBATCH -t 0-01:00
#SBATCH -o /n/netscratch/ydu_lab/Lab/zhangxiangcheng/cs2243-adaptive-clocks/slurm_logs/tier1_%j.out
#SBATCH -e /n/netscratch/ydu_lab/Lab/zhangxiangcheng/cs2243-adaptive-clocks/slurm_logs/tier1_%j.err
set -euo pipefail
PY=/n/lab_storage/ydu_lab/xczhang/miniconda3/envs/wap_env/bin/python
export MPLCONFIGDIR=/n/netscratch/ydu_lab/Lab/zhangxiangcheng/cs2243-adaptive-clocks/.cache/mpl XDG_CACHE_HOME=/n/netscratch/ydu_lab/Lab/zhangxiangcheng/cs2243-adaptive-clocks/.cache OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
cd /n/netscratch/ydu_lab/Lab/zhangxiangcheng/cs2243-adaptive-clocks/outputs/tier1
echo "== sanity"; $PY /n/lab_storage/ydu_lab/xczhang/workspace/hw/cs2243-adaptive-clocks/tier1/sanity.py
echo "== sweep";  $PY /n/lab_storage/ydu_lab/xczhang/workspace/hw/cs2243-adaptive-clocks/tier1/run_tier1.py ${SEEDS:-10}
echo "== plots";  $PY /n/lab_storage/ydu_lab/xczhang/workspace/hw/cs2243-adaptive-clocks/tier1/plot_tier1.py

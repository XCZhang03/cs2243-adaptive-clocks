#!/bin/bash
#SBATCH --job-name cs2243-t2budget
#SBATCH -p gpu_test
#SBATCH --gres=gpu:nvidia_a100_3g.20gb:1
#SBATCH -c 8
#SBATCH --mem=32g
#SBATCH -t 0-06:00
#SBATCH -o /n/netscratch/ydu_lab/Lab/zhangxiangcheng/cs2243-adaptive-clocks/slurm_logs/t2budget_%j.out
#SBATCH -e /n/netscratch/ydu_lab/Lab/zhangxiangcheng/cs2243-adaptive-clocks/slurm_logs/t2budget_%j.err
# budget-only Tier 2 pass, reusing the trained denoiser in outputs/tier2/main
set -euo pipefail
PY=/n/lab_storage/ydu_lab/xczhang/miniconda3/envs/wap_env/bin/python
export MPLCONFIGDIR=/n/netscratch/ydu_lab/Lab/zhangxiangcheng/cs2243-adaptive-clocks/.cache/mpl XDG_CACHE_HOME=/n/netscratch/ydu_lab/Lab/zhangxiangcheng/cs2243-adaptive-clocks/.cache OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 RUN_SET=budget
mkdir -p /n/netscratch/ydu_lab/Lab/zhangxiangcheng/cs2243-adaptive-clocks/outputs/tier2/main/budget && cd /n/netscratch/ydu_lab/Lab/zhangxiangcheng/cs2243-adaptive-clocks/outputs/tier2/main/budget
nvidia-smi -L
$PY /n/lab_storage/ydu_lab/xczhang/workspace/hw/cs2243-adaptive-clocks/tier2/run_tier2.py ${SEEDS:-5} /n/netscratch/ydu_lab/Lab/zhangxiangcheng/cs2243-adaptive-clocks/outputs/tier2/main/denoiser.pt

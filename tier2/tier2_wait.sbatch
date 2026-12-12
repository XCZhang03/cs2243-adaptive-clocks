#!/bin/bash
#SBATCH --job-name cs2243-t2wait
#SBATCH -p gpu_test
#SBATCH --gres=gpu:nvidia_a100_3g.20gb:1
#SBATCH -c 8
#SBATCH --mem=32g
#SBATCH -t 0-08:00
#SBATCH -o /n/netscratch/ydu_lab/Lab/zhangxiangcheng/cs2243-adaptive-clocks/slurm_logs/t2wait_%j.out
#SBATCH -e /n/netscratch/ydu_lab/Lab/zhangxiangcheng/cs2243-adaptive-clocks/slurm_logs/t2wait_%j.err
# clocks-off ablation on the trained white-noise denoiser (outputs/tier2/main)
set -euo pipefail
PY=/n/lab_storage/ydu_lab/xczhang/miniconda3/envs/wap_env/bin/python
export OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 RUN_SET=wait
O=/n/netscratch/ydu_lab/Lab/zhangxiangcheng/cs2243-adaptive-clocks/outputs/tier2
mkdir -p $O/wait && cd $O/wait
nvidia-smi -L
$PY /n/lab_storage/ydu_lab/xczhang/workspace/hw/cs2243-adaptive-clocks/tier2/run_tier2.py ${SEEDS:-5} $O/main/denoiser.pt

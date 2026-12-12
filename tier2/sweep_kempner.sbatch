#!/bin/bash
#SBATCH --job-name cs2243-t2sweep
#SBATCH -p kempner
#SBATCH -A kempner_ydu_lab
#SBATCH --gres=gpu:nvidia_a100-sxm4-40gb:1
#SBATCH -c 8
#SBATCH --mem=32g
#SBATCH -t 0-03:00
#SBATCH -o /n/netscratch/ydu_lab/Lab/zhangxiangcheng/cs2243-adaptive-clocks/slurm_logs/t2sweep_%x_%j.out
#SBATCH -e /n/netscratch/ydu_lab/Lab/zhangxiangcheng/cs2243-adaptive-clocks/slurm_logs/t2sweep_%x_%j.err
# usage: sbatch --export=ALL,PATTERNS=P1,SEEDS=5,RUN=main sweep_kempner.sbatch
set -euo pipefail
PY=/n/lab_storage/ydu_lab/xczhang/miniconda3/envs/wap_env/bin/python
export MPLCONFIGDIR=/n/netscratch/ydu_lab/Lab/zhangxiangcheng/cs2243-adaptive-clocks/.cache/mpl XDG_CACHE_HOME=/n/netscratch/ydu_lab/Lab/zhangxiangcheng/cs2243-adaptive-clocks/.cache OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
D=/n/netscratch/ydu_lab/Lab/zhangxiangcheng/cs2243-adaptive-clocks/outputs/tier2/${RUN:-main}
mkdir -p $D/$PATTERNS && cd $D/$PATTERNS
nvidia-smi -L
$PY /n/lab_storage/ydu_lab/xczhang/workspace/hw/cs2243-adaptive-clocks/tier2/run_tier2.py ${SEEDS:-5} $D/denoiser.pt

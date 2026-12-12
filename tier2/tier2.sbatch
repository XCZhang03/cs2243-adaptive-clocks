#!/bin/bash
#SBATCH --job-name cs2243-tier2
#SBATCH -p gpu_test
#SBATCH --gres=gpu:nvidia_a100_3g.20gb:1
#SBATCH -c 8
#SBATCH --mem=32g
#SBATCH -t 0-08:00
#SBATCH -o /n/netscratch/ydu_lab/Lab/zhangxiangcheng/cs2243-adaptive-clocks/slurm_logs/tier2_%j.out
#SBATCH -e /n/netscratch/ydu_lab/Lab/zhangxiangcheng/cs2243-adaptive-clocks/slurm_logs/tier2_%j.err
# usage: sbatch --export=ALL,STEPS=15000,SEEDS=5,OUT=main tier2.sbatch
# trains (if no denoiser.pt yet), runs the diagnostic, then the full sweep (base + budget)
set -euo pipefail
PY=/n/lab_storage/ydu_lab/xczhang/miniconda3/envs/wap_env/bin/python
export MPLCONFIGDIR=/n/netscratch/ydu_lab/Lab/zhangxiangcheng/cs2243-adaptive-clocks/.cache/mpl XDG_CACHE_HOME=/n/netscratch/ydu_lab/Lab/zhangxiangcheng/cs2243-adaptive-clocks/.cache OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
D=/n/netscratch/ydu_lab/Lab/zhangxiangcheng/cs2243-adaptive-clocks/outputs/tier2/${OUT:-main}
mkdir -p $D && cd $D
nvidia-smi -L
if [ ! -f denoiser.pt ]; then echo "== train"; $PY /n/lab_storage/ydu_lab/xczhang/workspace/hw/cs2243-adaptive-clocks/tier2/train.py ${STEPS:-15000}; fi
echo "== debug"; $PY /n/lab_storage/ydu_lab/xczhang/workspace/hw/cs2243-adaptive-clocks/tier2/debug_tier2.py 1 $D/denoiser.pt
echo "== sweep"; $PY /n/lab_storage/ydu_lab/xczhang/workspace/hw/cs2243-adaptive-clocks/tier2/run_tier2.py ${SEEDS:-5} $D/denoiser.pt
echo "== plot";  $PY /n/lab_storage/ydu_lab/xczhang/workspace/hw/cs2243-adaptive-clocks/tier2/plot_tier2.py results.json

#!/bin/bash
#SBATCH -p kempner_cpu
#SBATCH -A kempner_ydu_lab
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 0-01:00
#SBATCH -J mk-env128
#SBATCH -o /n/netscratch/ydu_lab/Lab/runhanhuang/cs2243-adaptive-clocks/outputs/logs/%x-%j.out
# Blackwell (sm_120) environment: same base and extras as envs/adc, PyTorch built for CUDA 12.8
set -e
R=/n/netscratch/ydu_lab/Lab/runhanhuang/cs2243-adaptive-clocks
export PIP_CACHE_DIR=$R/cache/pip TMPDIR=$R/cache/tmp
mkdir -p $PIP_CACHE_DIR $TMPDIR
[ -x $R/envs/adc128/bin/python ] || /n/lab_storage/ydu_lab/xczhang/miniconda3/envs/wap_env/bin/python -m venv --system-site-packages $R/envs/adc128
P=$R/envs/adc128/bin/python
$P -m pip install -q --upgrade pip
$P -m pip install -q --ignore-installed torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
$P -m pip install -q -r $SLURM_SUBMIT_DIR/scripts_tmp/adc_extra_reqs.txt
$P -c "import torch; print(torch.__version__, torch.version.cuda, torch._C._cuda_getArchFlags())"

set -e
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
$PY -u -m adc.ssh_offline tweedie /n/netscratch/ydu_lab/Lab/runhanhuang/cs2243-adaptive-clocks/outputs/ssh/v2/denoiser_ema.pt 12

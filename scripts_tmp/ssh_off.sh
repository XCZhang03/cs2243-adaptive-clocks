set -e
O=/n/netscratch/ydu_lab/Lab/runhanhuang/cs2243-adaptive-clocks/outputs/ssh
for c in $O/v1/denoiser_ema.pt $O/v2/denoiser_ema.pt $O/v3/snap_it6000.pt; do echo $c; $PY -u -m adc.ssh_offline tweedie $c 4,8,12,16; done
$PY -u -m adc.ssh_offline oi
$PY -u -m adc.ssh_offline oi 0.5 5 0.05

set -e
for D in 21 150 300; do
  ADC_DAY0=$D $PY -u -m adc.ssh_offline oi
  ADC_DAY0=$D $PY -u -m adc.ssh_offline tweedie /n/netscratch/ydu_lab/Lab/runhanhuang/cs2243-adaptive-clocks/outputs/ssh/v3/snap_latest.pt 12
  ADC_DAY0=$D $PY -u -m adc.ssh_offline tweedie /n/netscratch/ydu_lab/Lab/runhanhuang/cs2243-adaptive-clocks/outputs/ssh/v2/denoiser_ema.pt 12
done

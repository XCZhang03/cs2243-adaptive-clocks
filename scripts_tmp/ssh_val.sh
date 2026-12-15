set -e
export ADC_DAY0=63 ADC_NDAYS=30
for c in /n/netscratch/ydu_lab/Lab/runhanhuang/cs2243-adaptive-clocks/outputs/ssh/v3/snap_it6000.pt /n/netscratch/ydu_lab/Lab/runhanhuang/cs2243-adaptive-clocks/outputs/ssh/ft_aug0/denoiser_ema.pt /n/netscratch/ydu_lab/Lab/runhanhuang/cs2243-adaptive-clocks/outputs/ssh/ft_aug0.2/denoiser_ema.pt /n/netscratch/ydu_lab/Lab/runhanhuang/cs2243-adaptive-clocks/outputs/ssh/ft_aug0.4/denoiser_ema.pt; do
  echo "CKPT $c"; $PY -u -m adc.ssh_offline tweedie $c 12,16
done
$PY -u -m adc.ssh_offline oi

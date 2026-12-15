set -e
for t in $TASKS; do
  mkdir -p /n/netscratch/ydu_lab/Lab/runhanhuang/cs2243-adaptive-clocks/outputs/$t/wiener; cd /n/netscratch/ydu_lab/Lab/runhanhuang/cs2243-adaptive-clocks/outputs/$t/wiener
  PYTHONPATH=/n/home03/runhanhuang/cs2243-adaptive-clocks $PY -u -m adc.baselines wiener $t wiener $LAGS
done

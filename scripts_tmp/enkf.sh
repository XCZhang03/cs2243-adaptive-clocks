set -e
mkdir -p /n/netscratch/ydu_lab/Lab/runhanhuang/cs2243-adaptive-clocks/outputs/kolmogorov/enkf; cd /n/netscratch/ydu_lab/Lab/runhanhuang/cs2243-adaptive-clocks/outputs/kolmogorov/enkf
PYTHONPATH=/n/home03/runhanhuang/cs2243-adaptive-clocks $PY -u -m adc.enkf_kol enkf $N $LOCS $RTPS

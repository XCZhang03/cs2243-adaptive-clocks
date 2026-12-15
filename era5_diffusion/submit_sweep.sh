#!/bin/bash
# usage: bash submit_sweep.sh <ckpt> <tag> [main|b3]   -- one GPU job per config
CKPT=$1; TAG=$2; WHICH=${3:-main}
cd "$(dirname "$0")"
PY=/n/lab_storage/ydu_lab/xczhang/miniconda3/envs/wap_env/bin/python
for spec in $(ADC_CODE=$PWD $PY - <<PY
import sys; sys.path.insert(0, '.')
from common import configs
out = [c for c in configs('$WHICH') if c[0] in ('lag', 'deadline_b4', 'deadline_b3')]
B = 3 if '$WHICH' == 'b3' else 4
for clk in ('ens_oracle', 'ens_expected'):
    out += [(f'adaptive_b{B}_{clk}', None, None, e) for e in (0.01, 0.03, 0.1, 0.3, 1.0)]
print(' '.join(f'{n}={p}' for n, _, _, p in out))
PY
); do
  sbatch -J "e6-${spec}" -t 0-03:00 gpu.sbatch $TAG run_diff.py $CKPT "${TAG}_${spec}" $WHICH "$spec" | awk '{print $4}' | tr '\n' ' '
  sleep 1
done
echo

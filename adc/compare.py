"""Clock schedules against the best fixed schedule at the same mean wait.

For every observing system, the reference curve is the lower envelope of all fixed-lag
and wait-then-descend points (metric vs mean per-cell wait), linearly interpolated.
Each clock point is reported as its percentage change against that envelope at its
own wait (negative = better). Points outside the envelope's wait range are skipped.
Usage: python -m adc.compare <metric> <unit_per_step> <dir> [<dir> ...] [--label=dir:name ...]
<metric> may be a comma list (e.g. rmse,rmse_rb): every method point then uses whichever
estimator has the lower mean, so each schedule and clock is scored with its best estimator.
"""
import glob
import json
import os
import sys
from collections import defaultdict
import numpy as np

args = [a for a in sys.argv[1:] if not a.startswith("--")]
metric, unit, dirs = args[0], float(args[1]), args[2:]
metrics = metric.split(",")


def is_schedule(m):
    return m == "lag" or m.startswith("deadline")


rows = []
for d in dirs:
    for f in sorted(glob.glob(f"{d}/**/results_*.json", recursive=True)):
        for r in json.load(open(f)):
            r["_src"] = os.path.basename(os.path.normpath(d))
            rows.append(r)
agg = defaultdict(list)
for r in rows:
    if all(m in r for m in metrics):
        key = (r["pattern"], r["method"], r["param"], "" if is_schedule(r["method"]) else r["_src"])
        agg[key].append(r)
pts = {k: (unit * np.mean([r["cell_latency"] for r in v]), min(np.mean([r[m] for r in v]) for m in metrics)) for k, v in agg.items()}


def envelope(pat):
    xy = sorted(v for k, v in pts.items() if k[0] == pat and is_schedule(k[1]))
    xs, ys = [], []
    for x, y in xy:                       # lower envelope: keep running minimum in wait order
        if ys and y >= ys[-1]:
            continue
        xs.append(x); ys.append(y)
    return np.array(xs), np.array(ys)


for pat in sorted({k[0] for k in pts}):
    ex, ey = envelope(pat)
    print(f"== {pat}  (best schedule envelope: " +
          ", ".join(f"{x:.0f}:{y:.3f}" for x, y in zip(ex, ey)) + ")")
    for k in sorted((k for k in pts if k[0] == pat and not is_schedule(k[1])), key=lambda k: (k[3], k[1], k[2])):
        x, y = pts[k]
        if len(ex) < 2 or x < ex[0] or x > ex[-1]:
            ref = np.nan
        else:
            ref = float(np.interp(x, ex, ey))
        d = 100 * (y / ref - 1) if np.isfinite(ref) else np.nan
        print(f"  {k[3]:22s} {k[1]:28s} {k[2]!s:>7}  wait {x:6.1f}  {metric} {y:.4f}  ref {ref:.4f}  {d:+6.1f}%")

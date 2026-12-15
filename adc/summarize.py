"""Summarise sweep results (all results_*.json under the given directories).
For every (method, param, pattern): mean metric over groups with standard error, mean
per-cell wait; for clock runs, the change against the best no-clock schedule (fixed lag
or wait-then-descend, same prior) at the same mean wait (lower envelope, linear
interpolation), and a paired per-group comparison against the schedule run closest in
wait. Usage: python -m adc.summarize <metric> <dir> [<dir> ...] [--unit h_per_step]"""
import glob
import json
import sys
from collections import defaultdict
import numpy as np

args = [a for a in sys.argv[1:] if not a.startswith("--")]
unit = float(next((a.split("=")[1] for a in sys.argv[1:] if a.startswith("--unit=")), 1.0))
metric, dirs = args[0], args[1:]
rows = []
for d in dirs:
    for f in sorted(glob.glob(f"{d}/**/results_*.json", recursive=True)):
        rows += json.load(open(f))
BASE = lambda m: m == "lag" or m.startswith("deadline")
agg = defaultdict(list)
for r in rows:
    if metric in r:
        agg[(r["method"], r["param"], r["pattern"])].append(r)
pats = sorted({k[2] for k in agg})
for pat in pats:
    print(f"\n=== {pat}")
    keys = sorted({(m, p) for (m, p, q) in agg if q == pat}, key=lambda k: (not BASE(k[0]), k[0], float(k[1])))
    stats = {}
    for m, p in keys:
        rs = sorted(agg[(m, p, pat)], key=lambda r: str(r.get("group", r.get("seg"))))
        v = np.array([r[metric] for r in rs])
        stats[(m, p)] = dict(v=v, mean=v.mean(), se=v.std() / np.sqrt(len(v)), n=len(v),
                             wait=unit * np.mean([r["cell_latency"] for r in rs]),
                             crps=np.mean([r.get("crps", r.get("crps_K", np.nan)) for r in rs]))
    env_pts = sorted((s["wait"], s["mean"], k) for k, s in stats.items() if BASE(k[0]))
    env, best = [], np.inf
    for w, e, k in env_pts:
        if e < best:
            env.append((w, e, k)); best = e
    for (m, p), s in stats.items():
        extra = ""
        if not BASE(m) and len(env) > 1 and env[0][0] <= s["wait"] <= env[-1][0]:
            ref = np.interp(s["wait"], [e[0] for e in env], [e[1] for e in env])
            near = min(env, key=lambda e: abs(e[0] - s["wait"]))[2]
            d = 100 * (s["v"] / stats[near]["v"] - 1) if stats[near]["n"] == s["n"] else np.array([np.nan])
            extra = (f"  vs envelope {100 * (s['mean'] / ref - 1):+5.1f}%   paired vs {near[0]} {near[1]} "
                     f"(wait {stats[near]['wait']:.1f}) {d.mean():+5.1f}% ± {d.std() / np.sqrt(len(d)):.1f}")
        print(f"{m:26s} {str(p):6s} {metric} {s['mean']:.4f} ± {s['se']:.4f}  crps {s['crps']:.4f}  "
              f"wait {s['wait']:6.2f}  n={s['n']}{extra}")

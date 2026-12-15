"""Text summary: mean over the 6 test periods per (prior, method, param, observing
system): RMSE (K), CRPS (K), mean per-cell wait (h). For every clock run, the gap to
the best no-clock schedule (fixed lag or wait-then-descend, same prior) at the same
mean wait, by linear interpolation of that schedule's lower envelope.
Usage: python summarize.py results_a.json[:label] [results_b.json[:label] ...]"""
import json
import sys
from collections import defaultdict
import numpy as np

PATTERNS = ["stations", "sat1", "sat3", "mix"]
BASE = ("lag", "deadline_b4", "deadline_b3")


def load(spec):
    fn, _, label = spec.partition(":")
    rows = json.load(open(fn))
    agg = defaultdict(list)
    for r in rows:
        agg[(r["method"], r["param"], r["pattern"])].append(r)
    out = {}
    for (m, p, pat), rs in agg.items():
        out[(m, p, pat)] = dict(n=len(rs), rmse=np.mean([r["rmse_K"] for r in rs]),
                                se=np.std([r["rmse_K"] for r in rs]) / np.sqrt(len(rs)),
                                crps=np.mean([r["crps_K"] for r in rs]),
                                wait=6 * np.mean([r["cell_latency"] for r in rs]),
                                rk=np.array([r["rmse_K"] for r in sorted(rs, key=lambda r: r["seg"])]))
    return label or fn, out


def envelope(res, pat):
    pts = sorted((v["wait"], v["rmse"]) for (m, p, q), v in res.items() if q == pat and m in BASE)
    env, best = [], np.inf
    for w, e in pts:
        if e < best:
            env.append((w, e)); best = e
    return np.array(env)


if __name__ == "__main__":
    for spec in sys.argv[1:]:
        label, res = load(spec)
        print(f"\n===== {label}")
        for pat in PATTERNS:
            print(f"--- {pat}")
            env = envelope(res, pat)
            keys = sorted({(m, p) for (m, p, q) in res if q == pat}, key=lambda k: (k[0], float(k[1])))
            for m, p in keys:
                v = res[(m, p, pat)]
                gap = ""
                if m not in BASE and len(env) > 1 and env[0, 0] <= v["wait"] <= env[-1, 0]:
                    ref = np.interp(v["wait"], env[:, 0], env[:, 1])
                    gap = f"  vs best schedule at same wait: {100 * (v['rmse'] / ref - 1):+.1f}%"
                print(f"{m:16s} {str(p):6s} rmse {v['rmse']:.3f}±{v['se']:.3f}  crps {v['crps']:.3f}  "
                      f"wait {v['wait']:5.1f} h{gap}")
    if len(sys.argv) > 2:   # paired comparison of the first two files, same config
        (la, a), (lb, b) = load(sys.argv[1]), load(sys.argv[2])
        print(f"\n===== {lb} vs {la}: RMSE change (mean over periods, paired)")
        for k in sorted(set(a) & set(b), key=lambda k: (k[2], k[0], float(k[1]))):
            if len(a[k]["rk"]) == len(b[k]["rk"]):
                d = 100 * (b[k]["rk"] / a[k]["rk"] - 1)
                print(f"{k[2]:9s} {k[0]:16s} {str(k[1]):6s} {la} {a[k]['rmse']:.3f}  {lb} {b[k]['rmse']:.3f}  "
                      f"{d.mean():+.1f}% ± {d.std() / np.sqrt(len(d)):.1f}")

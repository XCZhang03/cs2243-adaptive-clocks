import json, glob, sys
import numpy as np
from collections import defaultdict
def load(dirs, metrics):
    agg = defaultdict(list)
    for d in dirs:
        for f in glob.glob(f"{d}/**/results_*.json", recursive=True):
            for r in json.load(open(f)):
                if all(m in r for m in metrics): agg[(r["pattern"], r["method"], r["param"])].append(r)
    return {k: (np.mean([r["cell_latency"] for r in v]), min(np.mean([r[m] for r in v]) for m in metrics), len(v)) for k, v in agg.items()}
def env(pts, pat):
    xy = sorted((w, e) for (p, m, _), (w, e, n) in pts.items() if p == pat and (m == "lag" or m.startswith("deadline")))
    xs, ys = [], []
    for x, y in xy:
        if ys and y >= ys[-1]: continue
        xs.append(x); ys.append(y)
    return np.array(xs), np.array(ys)
name, metrics, gate, dirs = sys.argv[1], sys.argv[2].split(","), sys.argv[3], sys.argv[4:]
pts = load(dirs, metrics)
for pat in sorted({k[0] for k in pts}):
    ex, ey = env(pts, pat)
    out = []
    for (p, m, prm), (w, e, n) in sorted(pts.items(), key=lambda kv: kv[1][0]):
        if p != pat or m != gate or w < ex[0] or w > ex[-1]: continue
        ref = np.interp(w, ex, ey); out.append((prm, w, e, ref, 100 * (e / ref - 1)))
    best = min(out, key=lambda o: o[4]) if out else None
    print(name, pat, "n", n, " ".join(f"[eps {o[0]} w {o[1]:.1f} {o[2]:.3f} vs {o[3]:.3f} {o[4]:+.1f}%]" for o in out))

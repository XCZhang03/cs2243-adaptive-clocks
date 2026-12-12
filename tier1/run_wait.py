"""Ablation: is the adaptive gain per-variable timing, or just the wait-then-descend shape?
eps = 0 makes every cell wait for the deadline, then fall B levels per step (no per-cell clocks).
Every method sees the same data and the same sampling noise (common random numbers)."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import json
import sys as _sys
from multiprocessing import Pool
import numpy as np
from lg import System, make_pattern, clock_variances, run_sampler, crps_ens

T, BURN, TAIL, M, H, WMAX = 250, 50, 10, 32, 8, 8
SEEDS = int(_sys.argv[1]) if len(_sys.argv) > 1 else 10
PATTERNS = ["P1", "P2", "P3", "P4", "P5"]


def one(args):
    pattern, seed = args
    rng = np.random.default_rng(1000 * seed + PATTERNS.index(pattern))
    sys = System()
    x = sys.simulate(T, rng)
    mask = make_pattern(pattern, T, sys.N, rng)
    y = x + sys.r * rng.standard_normal(x.shape)
    ev = slice(BURN, T - TAIL)
    PF, PS = clock_variances(sys, mask, H, WMAX)
    runs = [("lag", dict(lag=7), 7)]
    for B in (2, 3, 4):
        for e in (0.0, 0.001, 0.01):
            runs.append(("adaptive_b%d" % B, dict(eps=e, PF=PF, PS=PS, budget=B), e))
    res = []
    for i, (rule, kw, param) in enumerate(runs):
        r2 = np.random.default_rng([seed, PATTERNS.index(pattern), 7])  # same noise for every method
        out, lat, cost, clat = run_sampler(sys, mask, y, rule.split("_b")[0], M, r2, Wmax=WMAX, **kw)
        res.append(dict(method=rule, param=param, pattern=pattern, seed=seed,
                        rmse=float(np.sqrt(np.mean((out.mean(-1)[ev] - x[ev]) ** 2))),
                        crps=float(crps_ens(out[ev], x[ev])),
                        cell_latency=float(np.nanmean(clat[ev])), cost=float(np.mean(cost[ev]))))
    print(pattern, seed, "done", flush=True)
    return res


if __name__ == "__main__":
    jobs = [(p, s) for p in PATTERNS for s in range(SEEDS)]
    with Pool(int(os.environ.get("SLURM_CPUS_PER_TASK", 8))) as pool:
        allres = [r for rs in pool.map(one, jobs) for r in rs]
    json.dump(allres, open("results_wait.json", "w"), indent=1)
    # table: mean over seeds, plus paired difference vs eps=0 with standard error
    import collections
    g = collections.defaultdict(list)
    for r in allres:
        g[(r["pattern"], r["method"], r["param"])].append(r)
    print("%-4s %-12s %6s %7s %7s %6s %6s" % ("pat", "method", "eps", "rmse", "crps", "lat", "cost"))
    for (p, m, e), rs in sorted(g.items()):
        print("%-4s %-12s %6s %7.3f %7.3f %6.2f %6.1f" % (p, m, e, np.mean([r["rmse"] for r in rs]),
              np.mean([r["crps"] for r in rs]), np.mean([r["cell_latency"] for r in rs]), np.mean([r["cost"] for r in rs])))
    print("\npaired rmse difference (eps - eps0), mean +- s.e. over seeds")
    for p in PATTERNS:
        for B in (2, 3, 4):
            base = {r["seed"]: r["rmse"] for r in g[(p, "adaptive_b%d" % B, 0.0)]}
            for e in (0.001, 0.01):
                d = np.array([r["rmse"] - base[r["seed"]] for r in g[(p, "adaptive_b%d" % B, e)]])
                print("%s B=%d eps=%-6s %+.4f +- %.4f" % (p, B, e, d.mean(), d.std(ddof=1) / np.sqrt(len(d))))

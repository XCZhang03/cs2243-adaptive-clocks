"""Tier 1 sweep: every clock rule x every observation pattern x seeds.
Writes results.json; plot_tier1.py turns it into figures."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
import json
import sys as _sys
from multiprocessing import Pool
import numpy as np
from lg import System, make_pattern, kalman, rts_from, clock_variances, run_sampler, crps_ens

T, BURN, TAIL, M, H, WMAX = 250, 50, 10, 32, 8, 8
SEEDS = int(_sys.argv[1]) if len(_sys.argv) > 1 else 10
PATTERNS = ["P1", "P2", "P3", "P4", "P5"]
LAGS = [0, 1, 2, 4, 7]
EPS = [0.001, 0.003, 0.01, 0.03, 0.06, 0.1, 0.2, 0.3, 0.6, 1.0]
BUDGETS = [2, 3, 4]  # max grid levels per cell per step; 2 x 8 frames = filtering cost, 3 x 8 = lag-7 cost
EPS_B = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0]


def one(args):
    pattern, seed = args
    rng = np.random.default_rng(1000 * seed + PATTERNS.index(pattern))
    sys = System()
    x = sys.simulate(T, rng)
    mask = make_pattern(pattern, T, sys.N, rng)
    y = x + sys.r * rng.standard_normal(x.shape)
    ev = slice(BURN, T - TAIL)

    def score(est):
        return float(np.sqrt(np.mean((est[ev] - x[ev]) ** 2)))

    res = []
    # exact references
    mp, Pp, mf, Pf = kalman(sys, mask, y)
    res.append(dict(method="kalman_filter", rmse=score(mf), latency=0.0))
    sm = rts_from(sys, mp, Pp, mf, Pf, T - 1, 0)
    res.append(dict(method="rts_smoother", rmse=score(np.array([sm[t][0] for t in range(T)])), latency=np.nan))
    for L in LAGS[1:]:
        est = np.array([rts_from(sys, mp, Pp, mf, Pf, min(T - 1, t + L), t)[t][0] for t in range(T)])
        res.append(dict(method="kalman_lag", param=L, rmse=score(est), latency=float(L)))

    PF, PS = clock_variances(sys, mask, H, WMAX)
    runs = [("lag", dict(lag=L), L) for L in LAGS]
    runs += [("adaptive", dict(eps=e, PF=PF, PS=PS), e) for e in EPS]
    runs += [("adaptive_b%d" % B, dict(eps=e, PF=PF, PS=PS, budget=B), e)
             for B in BUDGETS for e in EPS_B]
    runs += [("resmooth", dict(), WMAX - 1)]
    for rule, kw, param in runs:
        out, lat, cost, clat = run_sampler(sys, mask, y, rule.split("_b")[0], M, rng, Wmax=WMAX, **kw)
        res.append(dict(method=rule, param=param, rmse=score(out.mean(-1)),
                        crps=float(crps_ens(out[ev], x[ev])),
                        latency=float(np.nanmean(lat[ev])),
                        cell_latency=float(np.nanmean(clat[ev])), cost=float(np.mean(cost[ev]))))
    for r in res:
        r.update(pattern=pattern, seed=seed)
    print(pattern, seed, "done", flush=True)
    return res


if __name__ == "__main__":
    jobs = [(p, s) for p in PATTERNS for s in range(SEEDS)]
    with Pool(int(os.environ.get("SLURM_CPUS_PER_TASK", 8))) as pool:
        allres = [r for rs in pool.map(one, jobs) for r in rs]
    json.dump(allres, open("results.json", "w"), indent=1)
    print("wrote results.json with", len(allres), "rows")

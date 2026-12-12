"""Floating-window sweep: frames leave the window as soon as every cell has
committed, up to a generous cap (WCAP frames). This gives the clock room to
decide: committing early shrinks the window (cheaper, lower latency), holding
cells open grows it. Methods trace accuracy-cost-latency frontiers:
  lag L        fixed lag, window L+1
  deadline D   clocks off (eps = 0): wait, then fall B levels per step to finish at age D
  adaptive     Rule 2 clock with step limit B, window cap WCAP, swept over eps
Every method sees the same data and the same sampling noise (common random numbers).
Cost = denoiser calls x open frames per step (whole-frame network);
cell cost = grid levels crossed per step, summed over cells / N (network that skips committed cells)."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import json
import sys as _sys
from multiprocessing import Pool
import numpy as np
from lg import System, make_pattern, kalman, rts_from, clock_variances, run_sampler, crps_ens

T, BURN, TAIL, M, H, WCAP = 250, 50, 20, 32, 8, 16
SEEDS = int(_sys.argv[1]) if len(_sys.argv) > 1 else 10
PATTERNS = ["P1", "P2", "P3", "P4", "P5"]
LAGS = [0, 1, 2, 4, 7, 10, 15]
DEADLINES = [2, 4, 7, 10, 15]
BUDGETS = [2, 3, 4]
EPS = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0]


def one(args):
    pattern, seed = args
    rng = np.random.default_rng(1000 * seed + PATTERNS.index(pattern))
    sys = System()
    x = sys.simulate(T, rng)
    mask = make_pattern(pattern, T, sys.N, rng)
    y = x + sys.r * rng.standard_normal(x.shape)
    ev = slice(BURN, T - TAIL)
    mp, Pp, mf, Pf = kalman(sys, mask, y)
    sm = rts_from(sys, mp, Pp, mf, Pf, T - 1, 0)
    res = [dict(method="rts_smoother", param=None,
                rmse=float(np.sqrt(np.mean((np.array([sm[t][0] for t in range(T)])[ev] - x[ev]) ** 2))))]
    PF, PS = clock_variances(sys, mask, H, WCAP)
    runs = [("lag", dict(lag=L, Wmax=max(L + 1, 2)), L) for L in LAGS]
    runs += [("deadline", dict(eps=0.0, PF=PF, PS=PS, budget=3, Wmax=D + 1), D) for D in DEADLINES]
    runs += [("adaptive_b%d" % B, dict(eps=e, PF=PF, PS=PS, budget=B, Wmax=WCAP), e)
             for B in BUDGETS for e in EPS]
    for rule, kw, param in runs:
        r2 = np.random.default_rng([seed, PATTERNS.index(pattern), 11])
        name = "adaptive" if rule in ("deadline",) or rule.startswith("adaptive") else rule
        out, lat, cost, clat, ccost = run_sampler(sys, mask, y, name, M, r2, cell_cost=True, **kw)
        res.append(dict(method=rule, param=param,
                        rmse=float(np.sqrt(np.mean((out.mean(-1)[ev] - x[ev]) ** 2))),
                        crps=float(crps_ens(out[ev], x[ev])),
                        cell_latency=float(np.nanmean(clat[ev])), frame_latency=float(np.nanmean(lat[ev])),
                        cost=float(np.mean(cost[ev])), cell_cost=float(np.mean(ccost[ev]))))
    for r in res:
        r.update(pattern=pattern, seed=seed)
    print(pattern, seed, "done", flush=True)
    return res


if __name__ == "__main__":
    jobs = [(p, s) for p in PATTERNS for s in range(SEEDS)]
    with Pool(int(os.environ.get("SLURM_CPUS_PER_TASK", 8))) as pool:
        allres = [r for rs in pool.map(one, jobs) for r in rs]
    json.dump(allres, open("results_float.json", "w"), indent=1)
    print("wrote results_float.json with", len(allres), "rows")
